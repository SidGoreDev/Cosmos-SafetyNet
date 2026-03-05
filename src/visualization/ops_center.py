from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


_KNOWN_MODES = {
    "forklift",
    "load",
    "safety",
    "security",
    "timeline",
    "full",
}


def _clip_and_mode_from_json_filename(name: str) -> Optional[Tuple[str, str]]:
    # "<clip>.mp4__<mode>.json"
    if not name.endswith(".json"):
        return None
    if "__" not in name:
        return None
    clip, rest = name.split("__", 1)
    mode = rest[: -len(".json")]
    if not clip or not mode:
        return None
    # Keep unknown modes (for forward compat), but they won't get special rendering.
    return clip, mode


def _is_archived_path(path: Path) -> bool:
    # Treat any folder component starting with "_archive" as historical.
    for part in path.parts:
        if str(part).lower().startswith("_archive"):
            return True
    return False


def discover_videos_for_dashboard(*, videos_dir: str, exclude_archives: bool = True) -> list[dict[str, Any]]:
    root = Path(videos_dir)
    if not root.exists():
        raise RuntimeError(f"videos_dir does not exist: {root.as_posix()}")
    if not root.is_dir():
        raise RuntimeError(f"videos_dir is not a directory: {root.as_posix()}")

    exts = {".mp4", ".mov", ".mkv", ".webm"}
    seen: dict[str, list[str]] = {}
    videos: list[dict[str, Any]] = []

    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if fp.suffix.lower() not in exts:
            continue
        if exclude_archives and _is_archived_path(fp):
            continue

        clip = fp.name
        seen.setdefault(clip, []).append(fp.as_posix())

        rel = fp.relative_to(root)
        group = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        videos.append(
            {
                "clip": clip,
                "video": {
                    "path": fp.as_posix(),
                    "group": group,
                    "size_bytes": fp.stat().st_size,
                },
            }
        )

    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups:
        clip, paths = sorted(dups.items(), key=lambda kv: kv[0].lower())[0]
        raise RuntimeError(
            "Duplicate video filenames found under videos_dir. "
            "Filenames must be unique so outputs ('<clip>__<mode>.json') can be mapped unambiguously. "
            f"Example duplicate: {clip} at {paths[:3]}"
        )

    return videos


def _normalize_clip_for_matching(clip: str) -> str:
    """
    Normalize common local filename prefixes so existing outputs can still match
    after renames.

    Example: "VID3 Forklift near miss.mp4" -> "Forklift near miss.mp4"
    """
    m = re.match(r"^vid\d+\s+(?P<rest>.+)$", clip, flags=re.IGNORECASE)
    if not m:
        return clip
    rest = str(m.group("rest")).strip()
    return rest if rest else clip


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to parse JSON: {path.as_posix()}") from e


def _read_text_if_exists(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").strip()


def collect_results_for_dashboard(*, results_dir: str) -> Dict[str, Any]:
    """
    Collect saved inference artifacts into a single JSON blob suitable for embedding
    in a self-contained HTML dashboard.
    """
    root = Path(results_dir)
    if not root.exists():
        raise RuntimeError(f"results_dir does not exist: {root.as_posix()}")
    if not root.is_dir():
        raise RuntimeError(f"results_dir is not a directory: {root.as_posix()}")

    clips: Dict[str, Dict[str, Dict[str, Any]]] = {}
    n_json = 0

    for fp in sorted(root.rglob("*.json")):
        parsed = _clip_and_mode_from_json_filename(fp.name)
        if parsed is None:
            continue
        clip, mode = parsed
        data = _read_json(fp)
        think_path = fp.with_name(f"{clip}__{mode}.think.txt")
        raw_path = fp.with_name(f"{clip}__{mode}.raw.txt")
        clips.setdefault(clip, {})[mode] = {
            "json": data,
            "paths": {
                "json": fp.as_posix(),
                "think": think_path.as_posix() if think_path.exists() else None,
                "raw": raw_path.as_posix() if raw_path.exists() else None,
            },
            "think": _read_text_if_exists(think_path),
        }
        n_json += 1

    if not clips:
        raise RuntimeError(
            "No analysis JSON files found under results_dir. "
            "Expected files like '<clip>__<mode>.json' (e.g., 'clip.mp4__forklift.json')."
        )

    return {
        "generated_at": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "results_dir": root.as_posix(),
        "clips": [
            {"clip": clip, "modes": modes}
            for clip, modes in sorted(clips.items(), key=lambda kv: kv[0].lower())
        ],
        "meta": {
            "num_clips": len(clips),
            "num_json_files": n_json,
            "known_modes": sorted(_KNOWN_MODES),
        },
    }


def _collect_results_by_clip(
    *,
    results_dir: str,
    allowed_clips: Optional[set[str]],
    exclude_archives: bool,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    root = Path(results_dir)
    if not root.exists():
        raise RuntimeError(f"results_dir does not exist: {root.as_posix()}")
    if not root.is_dir():
        raise RuntimeError(f"results_dir is not a directory: {root.as_posix()}")

    best: dict[tuple[str, str], Path] = {}

    for fp in root.rglob("*.json"):
        if exclude_archives and _is_archived_path(fp):
            continue
        parsed = _clip_and_mode_from_json_filename(fp.name)
        if parsed is None:
            continue
        clip, mode = parsed
        if allowed_clips is not None and clip not in allowed_clips:
            continue

        key = (clip, mode)
        cur = best.get(key)
        if cur is None or fp.stat().st_mtime > cur.stat().st_mtime:
            best[key] = fp

    clips: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (clip, mode), fp in sorted(best.items(), key=lambda kv: (kv[0][0].lower(), kv[0][1].lower())):
        data = _read_json(fp)
        think_path = fp.with_name(f"{clip}__{mode}.think.txt")
        raw_path = fp.with_name(f"{clip}__{mode}.raw.txt")
        clips.setdefault(clip, {})[mode] = {
            "json": data,
            "paths": {
                "json": fp.as_posix(),
                "think": think_path.as_posix() if think_path.exists() else None,
                "raw": raw_path.as_posix() if raw_path.exists() else None,
            },
            "think": _read_text_if_exists(think_path),
        }

    return clips


def collect_results_for_dashboard_videos(
    *,
    results_dir: str,
    videos_dir: str,
    exclude_archives: bool = True,
) -> Dict[str, Any]:
    videos = discover_videos_for_dashboard(videos_dir=videos_dir, exclude_archives=exclude_archives)
    if not videos:
        raise RuntimeError(
            "No video files found under videos_dir. "
            "Expected video files like '*.mp4' under 'data/videos/'."
        )

    video_to_aliases: dict[str, list[str]] = {}
    alias_to_video: dict[str, str] = {}
    for v in videos:
        clip = str(v["clip"])
        aliases = [clip]
        norm = _normalize_clip_for_matching(clip)
        if norm != clip:
            aliases.append(norm)
        video_to_aliases[clip] = aliases
        for a in aliases:
            prev = alias_to_video.get(a)
            if prev is not None and prev != clip:
                raise RuntimeError(
                    "videos_dir contains ambiguous filenames that normalize to the same clip name. "
                    f"Conflicting videos: {prev} vs {clip} (alias={a}). "
                    "Rename files to make them unambiguous."
                )
            alias_to_video[a] = clip

    allowed = set(alias_to_video.keys())
    clip_to_modes = _collect_results_by_clip(
        results_dir=results_dir,
        allowed_clips=allowed,
        exclude_archives=exclude_archives,
    )

    clips: list[dict[str, Any]] = []
    n_json = 0
    n_with_outputs = 0

    def _mtime_for_mode_payload(payload: dict[str, Any]) -> float:
        json_path = (payload.get("paths") or {}).get("json")
        if not json_path:
            return 0.0
        try:
            return float(Path(str(json_path)).stat().st_mtime)
        except Exception:
            return 0.0

    for v in videos:
        clip = str(v["clip"])
        aliases = video_to_aliases.get(clip, [clip])
        merged: dict[str, dict[str, Any]] = {}
        merged_mtime: dict[str, float] = {}
        for a in aliases:
            a_modes = clip_to_modes.get(a, {})
            for mode_key, payload in a_modes.items():
                mt = _mtime_for_mode_payload(payload)
                if mode_key not in merged or mt > merged_mtime.get(mode_key, -1.0):
                    merged[mode_key] = payload
                    merged_mtime[mode_key] = mt

        n_json += len(merged)
        if merged:
            n_with_outputs += 1
        clips.append({"clip": clip, "video": v.get("video"), "modes": merged})

    return {
        "generated_at": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "results_dir": Path(results_dir).as_posix(),
        "videos_dir": Path(videos_dir).as_posix(),
        "clips": clips,
        "meta": {
            "num_clips": len(clips),
            "num_with_outputs": n_with_outputs,
            "num_json_files": n_json,
            "known_modes": sorted(_KNOWN_MODES),
        },
    }


def render_ops_center_dashboard_html(
    *,
    results_dir: str,
    title: str = "Cosmos SafetyNet — Viewer",
    videos_dir: str | None = None,
    exclude_archives: bool = True,
) -> str:
    if videos_dir:
        data = collect_results_for_dashboard_videos(
            results_dir=results_dir,
            videos_dir=videos_dir,
            exclude_archives=exclude_archives,
        )
    else:
        data = collect_results_for_dashboard(results_dir=results_dir)

    # Ensure embedded JSON can't terminate the <script> tag.
    data_json = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")

    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{title}</title>
    <style>
      :root {{
        --bg: #0b1220;
        --panel: #111a2e;
        --panel2: #0e1729;
        --border: #23304a;
        --text: #e7eefc;
        --muted: #9fb1d1;
        --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
        --sans: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
        --ok: #27d17f;
        --warn: #f4c430;
        --high: #ff8c42;
        --crit: #ff4d4f;
        --accent: #6ea8fe;
      }}

      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        font-family: var(--sans);
        background: radial-gradient(1200px 800px at 20% 0%, #132042 0%, var(--bg) 55%);
        color: var(--text);
      }}

      header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 14px 18px;
        border-bottom: 1px solid var(--border);
        background: rgba(17, 26, 46, 0.75);
        backdrop-filter: blur(8px);
        position: sticky;
        top: 0;
        z-index: 5;
      }}

      .header-left {{
        display: flex;
        align-items: center;
        gap: 12px;
        min-width: 0;
      }}

      .title {{
        font-weight: 800;
        letter-spacing: 0.2px;
        line-height: 1.1;
      }}

      header .meta {{
        font-size: 12px;
        color: var(--muted);
        font-family: var(--mono);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}

      #sidebar-btn {{
        display: none;
      }}

      .icon-btn {{
        border: 1px solid var(--border);
        background: rgba(14, 23, 41, 0.85);
        color: var(--text);
        border-radius: 12px;
        padding: 8px 10px;
        font-family: var(--mono);
        font-size: 13px;
        cursor: pointer;
      }}
      .icon-btn:hover {{
        border-color: rgba(110, 168, 254, 0.55);
      }}

      .layout {{
        display: grid;
        grid-template-columns: 360px 1fr;
        min-height: calc(100vh - 58px);
      }}

      aside {{
        border-right: 1px solid var(--border);
        background: linear-gradient(180deg, rgba(17, 26, 46, 0.7), rgba(14, 23, 41, 0.7));
      }}

      .sidebar-inner {{
        padding: 14px 12px 18px 12px;
      }}

      .filters {{
        display: flex;
        gap: 10px;
        align-items: center;
        margin-bottom: 10px;
        flex-wrap: wrap;
      }}

      .select {{
        border: 1px solid var(--border);
        background: rgba(14, 23, 41, 0.85);
        color: var(--text);
        padding: 8px 10px;
        border-radius: 10px;
        font-size: 13px;
        font-family: var(--mono);
      }}

      .toggle {{
        display: inline-flex;
        gap: 8px;
        align-items: center;
        font-size: 12px;
        color: var(--muted);
        font-family: var(--mono);
      }}

      .search {{
        width: 100%;
        border: 1px solid var(--border);
        background: rgba(14, 23, 41, 0.85);
        color: var(--text);
        padding: 10px 10px;
        border-radius: 10px;
        font-size: 14px;
      }}

      .clip-list {{
        margin-top: 12px;
        display: flex;
        flex-direction: column;
        gap: 8px;
      }}

      .clip-item {{
        border: 1px solid var(--border);
        background: rgba(17, 26, 46, 0.6);
        border-radius: 12px;
        padding: 10px 10px;
        cursor: pointer;
      }}

      .clip-item:hover {{
        border-color: rgba(110, 168, 254, 0.55);
      }}

      .clip-item.selected {{
        border-color: rgba(110, 168, 254, 0.95);
        box-shadow: 0 0 0 1px rgba(110, 168, 254, 0.35) inset;
      }}

      .clip-name {{
        font-size: 13px;
        font-family: var(--mono);
        line-height: 1.2;
        word-break: break-word;
      }}

      .badges {{
        margin-top: 8px;
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
      }}

      .badge {{
        font-size: 11px;
        padding: 3px 8px;
        border-radius: 999px;
        border: 1px solid var(--border);
        background: rgba(14, 23, 41, 0.9);
        color: var(--muted);
        font-family: var(--mono);
      }}

      .badge.ok {{ color: #04160d; border-color: rgba(39, 209, 127, 0.4); background: rgba(39, 209, 127, 0.9); }}
      .badge.warn {{ color: #1c1300; border-color: rgba(244, 196, 48, 0.4); background: rgba(244, 196, 48, 0.95); }}
      .badge.high {{ color: #1a0b00; border-color: rgba(255, 140, 66, 0.4); background: rgba(255, 140, 66, 0.95); }}
      .badge.crit {{ color: #1b0000; border-color: rgba(255, 77, 79, 0.4); background: rgba(255, 77, 79, 0.95); }}

      main {{
        padding: 16px 18px 28px 18px;
      }}

      .panel {{
        border: 1px solid var(--border);
        background: rgba(17, 26, 46, 0.62);
        border-radius: 14px;
        padding: 14px 14px;
        margin-bottom: 14px;
      }}

      .row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
      }}

      .h1 {{
        font-size: 16px;
        font-weight: 700;
        font-family: var(--mono);
      }}

      .subtle {{
        font-size: 12px;
        color: var(--muted);
        font-family: var(--mono);
      }}

      details {{
        border-top: 1px solid rgba(35, 48, 74, 0.8);
        padding-top: 10px;
        margin-top: 10px;
      }}
      summary {{
        cursor: pointer;
        color: var(--accent);
        font-family: var(--mono);
        font-size: 13px;
      }}

      pre {{
        white-space: pre-wrap;
        word-break: break-word;
        background: rgba(14, 23, 41, 0.85);
        border: 1px solid rgba(35, 48, 74, 0.8);
        border-radius: 12px;
        padding: 10px 12px;
        color: #d6e3ff;
        font-family: var(--mono);
        font-size: 12px;
        line-height: 1.35;
      }}

      table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
      }}
      th, td {{
        border-bottom: 1px solid rgba(35, 48, 74, 0.75);
        padding: 8px 8px;
        vertical-align: top;
      }}
      th {{
        color: var(--muted);
        font-weight: 600;
        text-align: left;
        font-family: var(--mono);
        font-size: 12px;
      }}

      .table-wrap {{
        overflow-x: auto;
        border-radius: 12px;
        border: 1px solid rgba(35, 48, 74, 0.8);
      }}

      .table-wrap table {{
        border: none;
      }}

      .timeline {{
        margin-top: 10px;
        border: 1px solid rgba(35, 48, 74, 0.8);
        border-radius: 12px;
        background: rgba(14, 23, 41, 0.85);
        padding: 10px 10px;
      }}

      .lane {{
        position: relative;
        height: 22px;
        border-radius: 10px;
        background: rgba(17, 26, 46, 0.6);
        overflow: hidden;
      }}

      .bar {{
        position: absolute;
        top: 3px;
        height: 16px;
        border-radius: 10px;
        cursor: pointer;
        opacity: 0.92;
      }}
      .bar:hover {{
        opacity: 1;
        outline: 1px solid rgba(231, 238, 252, 0.55);
      }}

      .video {{
        display: grid;
        grid-template-columns: 1fr;
        gap: 10px;
      }}

      video {{
        width: 100%;
        max-height: 360px;
        background: #000;
        border-radius: 14px;
        border: 1px solid rgba(35, 48, 74, 0.8);
      }}

      .pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        border-radius: 999px;
        border: 1px solid rgba(35, 48, 74, 0.8);
        background: rgba(14, 23, 41, 0.85);
        font-family: var(--mono);
        font-size: 12px;
        color: var(--muted);
      }}

      .pill input[type="file"] {{
        color: var(--muted);
        font-family: var(--mono);
        font-size: 12px;
      }}

      .grid2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }}

      @media (max-width: 1024px) {{
        .layout {{ grid-template-columns: 1fr; }}
        aside {{ border-right: none; border-bottom: 1px solid var(--border); }}
        .grid2 {{ grid-template-columns: 1fr; }}
        header .meta {{ max-width: 55vw; }}
      }}

      @media (max-width: 720px) {{
        #sidebar-btn {{ display: inline-flex; }}
        .col-actors, .col-why, .col-action {{ display: none; }}
        header {{ padding: 12px 12px; }}
        main {{ padding: 14px 12px 22px 12px; }}
      }}

      /* Off-canvas sidebar for phones */
      .overlay {{
        position: fixed;
        inset: 0;
        background: rgba(0, 0, 0, 0.55);
        opacity: 0;
        pointer-events: none;
        transition: opacity 140ms ease;
        z-index: 8;
      }}

      @media (max-width: 720px) {{
        aside {{
          position: fixed;
          left: 0;
          top: 58px;
          bottom: 0;
          width: min(92vw, 420px);
          transform: translateX(-110%);
          transition: transform 160ms ease;
          z-index: 9;
          border-right: 1px solid var(--border);
        }}
        body.sidebar-open aside {{
          transform: translateX(0);
        }}
        body.sidebar-open .overlay {{
          opacity: 1;
          pointer-events: auto;
        }}
      }}
    </style>
  </head>
  <body>
    <header>
      <div class="header-left">
        <button class="icon-btn" id="sidebar-btn" type="button">Clips</button>
        <div style="min-width: 0;">
          <div class="title">{title}</div>
          <div class="meta" id="meta"></div>
        </div>
      </div>
    </header>

    <div class="layout">
      <aside>
        <div class="sidebar-inner">
          <div class="filters">
            <select id="group" class="select"></select>
            <label class="toggle"><input id="only-outputs" type="checkbox" /> with outputs</label>
          </div>
          <input id="search" class="search" placeholder="Filter clips (type to search)…" />
          <div class="clip-list" id="clip-list"></div>
        </div>
      </aside>
      <div class="overlay" id="overlay"></div>
      <main>
        <div id="main"></div>
      </main>
    </div>

    <script id="ops-data" type="application/json">{data_json}</script>
    <script>
      const data = JSON.parse(document.getElementById("ops-data").textContent);
      const metaEl = document.getElementById("meta");
      const metaParts = [];
      if (data.results_dir) metaParts.push(`results=${{data.results_dir}}`);
      if (data.videos_dir) metaParts.push(`videos=${{data.videos_dir}}`);
      if (data.meta && typeof data.meta.num_clips === "number") metaParts.push(`clips=${{data.meta.num_clips}}`);
      if (data.meta && typeof data.meta.num_with_outputs === "number") metaParts.push(`with_outputs=${{data.meta.num_with_outputs}}`);
      if (data.generated_at) metaParts.push(`generated_at=${{data.generated_at}}`);
      metaEl.textContent = metaParts.join("  ");

      const clips = data.clips || [];
      const clipListEl = document.getElementById("clip-list");
      const mainEl = document.getElementById("main");
      const searchEl = document.getElementById("search");
      const groupEl = document.getElementById("group");
      const onlyOutputsEl = document.getElementById("only-outputs");
      const sidebarBtn = document.getElementById("sidebar-btn");
      const overlayEl = document.getElementById("overlay");

      function openSidebar() {{ document.body.classList.add("sidebar-open"); }}
      function closeSidebar() {{ document.body.classList.remove("sidebar-open"); }}
      sidebarBtn.addEventListener("click", () => {{
        if (document.body.classList.contains("sidebar-open")) closeSidebar();
        else openSidebar();
      }});
      overlayEl.addEventListener("click", closeSidebar);

      function escapeHtml(s) {{
        return String(s)
          .replaceAll("&", "&amp;")
          .replaceAll("<", "&lt;")
          .replaceAll(">", "&gt;")
          .replaceAll('"', "&quot;")
          .replaceAll("'", "&#039;");
      }}

      function mmssffToSeconds(ts) {{
        const m = String(ts || "").trim().match(/^(\\d{{1,2}}):(\\d{{2}})\\.(\\d{{1,3}})$/);
        if (!m) return null;
        const mm = parseInt(m[1], 10);
        const ss = parseInt(m[2], 10);
        const ff = parseInt(m[3], 10);
        const denom = (m[3].length === 1) ? 10 : (m[3].length === 2) ? 100 : 1000;
        return mm * 60 + ss + (ff / denom);
      }}

      function severityClass(sev) {{
        const s = String(sev || "").toLowerCase();
        if (s === "low") return "ok";
        if (s === "medium") return "warn";
        if (s === "high") return "high";
        if (s === "critical") return "crit";
        return "";
      }}

      function overallRiskClass(risk) {{
        const r = String(risk || "").toUpperCase();
        if (r === "SAFE" || r === "CLEAR" || r === "COMPLIANT" || r === "NORMAL") return "ok";
        if (r === "WARNING" || r === "ALERT" || r === "PARTIAL" || r === "ELEVATED_RISK") return "warn";
        if (r === "CRITICAL" || r === "BREACH" || r === "NON-COMPLIANT" || r === "UNSAFE") return "crit";
        return "";
      }}

      function pickLabelForSidebar(modes) {{
        if (!modes) return "";
        const fk = modes.forklift && modes.forklift.json;
        if (fk && fk.overall_risk) return `forklift:${{fk.overall_risk}}`;
        const load = modes.load && modes.load.json;
        if (load && load.overall_risk) return `load:${{load.overall_risk}}`;
        const safety = modes.safety && modes.safety.json;
        if (safety && safety.overall_compliance) return `safety:${{safety.overall_compliance}}`;
        const sec = modes.security && modes.security.json;
        if (sec && sec.overall_security) return `security:${{sec.overall_security}}`;
        return "";
      }}

      function buildBadge(text, cls) {{
        const span = document.createElement("span");
        span.className = `badge ${{cls || ""}}`;
        span.textContent = text;
        return span;
      }}

      function formatBytes(n) {{
        const v = Number(n);
        if (!Number.isFinite(v) || v < 0) return "";
        const units = ["B", "KB", "MB", "GB"];
        let x = v;
        let i = 0;
        while (x >= 1024 && i < units.length - 1) {{
          x /= 1024;
          i += 1;
        }}
        const s = (i === 0) ? String(Math.round(x)) : x.toFixed(x >= 10 ? 1 : 2);
        return `${{s}} ${{units[i]}}`;
      }}

      function guessRepoBase() {{
        try {{
          return new URL("../../", window.location.href);
        }} catch (_e) {{
          return null;
        }}
      }}
      const REPO_BASE = guessRepoBase();

      function repoUrl(relPath) {{
        if (!relPath) return null;
        if (!REPO_BASE) return null;
        try {{
          return new URL(relPath, REPO_BASE).href;
        }} catch (_e) {{
          return null;
        }}
      }}

      function tryAutoloadVideo(videoEl, relPath) {{
        const url = repoUrl(relPath);
        if (!url) return false;
        videoEl.src = url;
        return true;
      }}

      function buildTimeline(events, videoEl) {{
        const container = document.createElement("div");
        container.className = "timeline";

        const lane = document.createElement("div");
        lane.className = "lane";
        container.appendChild(lane);

        const segs = (events || [])
          .map((e) => {{
            const start = mmssffToSeconds(e.start);
            const end = mmssffToSeconds(e.end);
            return {{
              e,
              start: (start === null) ? null : start,
              end: (end === null) ? null : end,
            }};
          }})
          .filter((x) => x.start !== null && x.end !== null && x.end >= x.start);

        if (segs.length === 0) {{
          const note = document.createElement("div");
          note.className = "subtle";
          note.textContent = "No timestamped events to render.";
          container.appendChild(note);
          return container;
        }}

        const t0 = Math.min(...segs.map((s) => s.start));
        const t1 = Math.max(...segs.map((s) => s.end));
        const dur = Math.max(0.001, t1 - t0);

        for (const seg of segs) {{
          const left = ((seg.start - t0) / dur) * 100;
          const width = ((seg.end - seg.start) / dur) * 100;
          const bar = document.createElement("div");
          bar.className = `bar ${{severityClass(seg.e.severity)}}`;
          bar.style.left = `${{left}}%`;
          bar.style.width = `${{Math.max(0.8, width)}}%`;
          bar.style.background = {{
            "ok": "rgba(39, 209, 127, 0.95)",
            "warn": "rgba(244, 196, 48, 0.95)",
            "high": "rgba(255, 140, 66, 0.95)",
            "crit": "rgba(255, 77, 79, 0.95)",
          }}[severityClass(seg.e.severity)] || "rgba(110, 168, 254, 0.95)";

          const title = `${{seg.e.start}}-${{seg.e.end}}  ${{seg.e.hazard_type || seg.e.event_type || ""}}  ${{seg.e.severity || ""}}`;
          bar.title = title.trim();
          bar.addEventListener("click", () => {{
            if (videoEl && videoEl.readyState >= 1) {{
              videoEl.currentTime = seg.start;
              videoEl.play().catch(() => {{}});
            }}
          }});
          lane.appendChild(bar);
        }}
        return container;
      }}

      function renderClip(clipObj) {{
        mainEl.innerHTML = "";
        if (!clipObj) return;

        const modes = clipObj.modes || {{}};
        const videoInfo = clipObj.video || {{}};
        const videoPath = videoInfo.path || null;

        const header = document.createElement("div");
        header.className = "panel";
        header.innerHTML = `
          <div class="row">
            <div>
              <div class="h1">${{escapeHtml(clipObj.clip)}}</div>
              <div class="subtle">
                group: ${{escapeHtml(videoInfo.group || "(unknown)")}} ·
                size: ${{escapeHtml(formatBytes(videoInfo.size_bytes)) || "?"}} ·
                modes: ${{Object.keys(modes).sort().join(", ") || "(none)"}}
              </div>
            </div>
            <div class="badges" id="risk-badges"></div>
          </div>
        `;
        mainEl.appendChild(header);

        const riskBadgesEl = header.querySelector("#risk-badges");
        function maybeBadge(label, value) {{
          if (!value) return;
          riskBadgesEl.appendChild(buildBadge(`${{label}}:${{value}}`, overallRiskClass(value)));
        }}
        if (modes.forklift && modes.forklift.json) maybeBadge("forklift", modes.forklift.json.overall_risk);
        if (modes.load && modes.load.json) maybeBadge("load", modes.load.json.overall_risk);
        if (modes.safety && modes.safety.json) maybeBadge("safety", modes.safety.json.overall_compliance);
        if (modes.security && modes.security.json) maybeBadge("security", modes.security.json.overall_security);
        if (modes.full && modes.full.json) maybeBadge("shift", modes.full.json.shift_status);

        const videoPanel = document.createElement("div");
        videoPanel.className = "panel";
        const videoEl = document.createElement("video");
        videoEl.controls = true;
        videoEl.preload = "metadata";

        const videoInfoRow = document.createElement("div");
        videoInfoRow.className = "row";
        videoInfoRow.style.marginBottom = "10px";
        const hint = document.createElement("div");
        hint.className = "subtle";
        hint.textContent = videoPath ? `video: ${{videoPath}}` : "video: (path unavailable)";
        videoInfoRow.appendChild(hint);

        const btns = document.createElement("div");
        btns.className = "badges";
        if (videoPath) {{
          const autoBtn = document.createElement("button");
          autoBtn.className = "icon-btn";
          autoBtn.type = "button";
          autoBtn.textContent = "Auto-load";
          autoBtn.addEventListener("click", () => {{
            const ok = tryAutoloadVideo(videoEl, videoPath);
            if (!ok) alert("Could not auto-load video from repo path. Use the file picker instead.");
          }});
          btns.appendChild(autoBtn);
        }}
        videoInfoRow.appendChild(btns);
        const picker = document.createElement("div");
        picker.className = "pill";
        picker.innerHTML = `<span>Load local video for this clip:</span>`;
        const input = document.createElement("input");
        input.type = "file";
        input.accept = "video/*";
        input.addEventListener("change", () => {{
          const f = input.files && input.files[0];
          if (!f) return;
          videoEl.src = URL.createObjectURL(f);
        }});
        picker.appendChild(input);

        videoPanel.appendChild(videoInfoRow);
        videoPanel.appendChild(picker);
        videoPanel.appendChild(videoEl);
        mainEl.appendChild(videoPanel);

        const artifactPanel = document.createElement("div");
        artifactPanel.className = "panel";
        artifactPanel.innerHTML = `<div class="h1">Artifacts</div><div class="subtle">Click a path to open (best-effort for local files).</div>`;
        const artList = document.createElement("div");
        artList.style.marginTop = "10px";
        artList.style.display = "flex";
        artList.style.flexDirection = "column";
        artList.style.gap = "8px";
        for (const modeKey of Object.keys(modes).sort()) {{
          const m = modes[modeKey];
          const paths = (m && m.paths) ? m.paths : {{}};
          const jsonPath = paths.json || "";
          const url = repoUrl(jsonPath);
          const line = document.createElement("div");
          line.className = "subtle";
          if (url) {{
            line.innerHTML = `<span class="badge">${{escapeHtml(modeKey)}}</span> <a href="${{escapeHtml(url)}}" target="_blank" rel="noopener" style="color: var(--accent); font-family: var(--mono); text-decoration: none;">${{escapeHtml(jsonPath)}}</a>`;
          }} else {{
            line.innerHTML = `<span class="badge">${{escapeHtml(modeKey)}}</span> <span style="font-family: var(--mono); color: var(--muted);">${{escapeHtml(jsonPath || "(no json path)")}}</span>`;
          }}
          artList.appendChild(line);
        }}
        if (artList.childNodes.length === 0) {{
          const empty = document.createElement("div");
          empty.className = "subtle";
          empty.textContent = "No outputs found for this clip under results_dir.";
          artList.appendChild(empty);
        }}
        artifactPanel.appendChild(artList);
        mainEl.appendChild(artifactPanel);

        // Forklift
        if (modes.forklift && modes.forklift.json) {{
          const fk = modes.forklift.json;
          const panel = document.createElement("div");
          panel.className = "panel";
          const summary = fk.summary ? `<div class="subtle">${{escapeHtml(fk.summary)}}</div>` : "";
          panel.innerHTML = `
            <div class="row">
              <div class="h1">Forklift hazard reasoning</div>
              <div class="badges"></div>
            </div>
            ${{summary}}
          `;
          panel.querySelector(".badges").appendChild(buildBadge(`overall_risk:${{fk.overall_risk || "?"}}`, overallRiskClass(fk.overall_risk)));
          const events = Array.isArray(fk.events) ? fk.events : [];
          panel.appendChild(buildTimeline(events, videoEl));

          const table = document.createElement("table");
          table.innerHTML = `
            <thead>
              <tr>
                <th>start</th><th>end</th><th>hazard</th><th>sev</th><th class="col-actors">actors</th><th>what</th><th class="col-why">why</th><th class="col-action">action</th>
              </tr>
            </thead>
            <tbody></tbody>
          `;
          const tbody = table.querySelector("tbody");
          for (const e of events) {{
            const tr = document.createElement("tr");
            tr.innerHTML = `
              <td>${{escapeHtml(e.start || "")}}</td>
              <td>${{escapeHtml(e.end || "")}}</td>
              <td>${{escapeHtml(e.hazard_type || "")}}</td>
              <td><span class="badge ${{severityClass(e.severity)}}">${{escapeHtml(e.severity || "")}}</span></td>
              <td class="col-actors">${{escapeHtml((e.actors || []).join(", "))}}</td>
              <td>${{escapeHtml(e.what_happened || "")}}</td>
              <td class="col-why">${{escapeHtml(e.why_it_was_risky || "")}}</td>
              <td class="col-action">${{escapeHtml(e.recommended_action || "")}}</td>
            `;
            tr.addEventListener("click", () => {{
              const s = mmssffToSeconds(e.start);
              if (s !== null && videoEl.readyState >= 1) {{
                videoEl.currentTime = s;
                videoEl.play().catch(() => {{}});
              }}
            }});
            tbody.appendChild(tr);
          }}
          const tableWrap = document.createElement("div");
          tableWrap.className = "table-wrap";
          tableWrap.appendChild(table);
          panel.appendChild(tableWrap);

          const details = document.createElement("details");
          details.innerHTML = `<summary>Raw JSON + &lt;think&gt;</summary>`;
          const pre1 = document.createElement("pre");
          pre1.textContent = JSON.stringify(fk, null, 2);
          details.appendChild(pre1);
          if (modes.forklift.think) {{
            const pre2 = document.createElement("pre");
            pre2.textContent = modes.forklift.think;
            details.appendChild(pre2);
          }}
          panel.appendChild(details);

          mainEl.appendChild(panel);
        }}

        // Timeline
        if (modes.timeline && modes.timeline.json) {{
          const tl = modes.timeline.json;
          const items = Array.isArray(tl) ? tl : [];
          const panel = document.createElement("div");
          panel.className = "panel";
          panel.innerHTML = `<div class="h1">Incident timeline</div>`;
          panel.appendChild(buildTimeline(items, videoEl));

          const table = document.createElement("table");
          table.innerHTML = `
            <thead>
              <tr>
                <th>start</th><th>end</th><th>type</th><th>sev</th><th>caption</th><th class="col-action">action</th>
              </tr>
            </thead>
            <tbody></tbody>
          `;
          const tbody = table.querySelector("tbody");
          for (const e of items) {{
            const tr = document.createElement("tr");
            tr.innerHTML = `
              <td>${{escapeHtml(e.start || "")}}</td>
              <td>${{escapeHtml(e.end || "")}}</td>
              <td>${{escapeHtml(e.event_type || "")}}</td>
              <td><span class="badge ${{severityClass(e.severity)}}">${{escapeHtml(e.severity || "")}}</span></td>
              <td>${{escapeHtml(e.caption || "")}}</td>
              <td class="col-action">${{escapeHtml(e.recommended_action || "")}}</td>
            `;
            tr.addEventListener("click", () => {{
              const s = mmssffToSeconds(e.start);
              if (s !== null && videoEl.readyState >= 1) {{
                videoEl.currentTime = s;
                videoEl.play().catch(() => {{}});
              }}
            }});
            tbody.appendChild(tr);
          }}
          const tableWrap = document.createElement("div");
          tableWrap.className = "table-wrap";
          tableWrap.appendChild(table);
          panel.appendChild(tableWrap);

          const details = document.createElement("details");
          details.innerHTML = `<summary>Raw JSON + &lt;think&gt;</summary>`;
          const pre1 = document.createElement("pre");
          pre1.textContent = JSON.stringify(items, null, 2);
          details.appendChild(pre1);
          if (modes.timeline.think) {{
            const pre2 = document.createElement("pre");
            pre2.textContent = modes.timeline.think;
            details.appendChild(pre2);
          }}
          panel.appendChild(details);

          mainEl.appendChild(panel);
        }}

        // Load / Safety / Security / Full (compact cards)
        const cards = document.createElement("div");
        cards.className = "grid2";

        function addJsonCard(title, modeKey, summaryKeys) {{
          const m = modes[modeKey];
          if (!m || !m.json) return;
          const panel = document.createElement("div");
          panel.className = "panel";
          panel.innerHTML = `<div class="row"><div class="h1">${{escapeHtml(title)}}</div><div class="badges"></div></div>`;

          const badgeHost = panel.querySelector(".badges");
          for (const k of (summaryKeys || [])) {{
            if (m.json && m.json[k]) {{
              badgeHost.appendChild(buildBadge(`${{k}}:${{m.json[k]}}`, overallRiskClass(m.json[k])));
            }}
          }}

          const details = document.createElement("details");
          details.innerHTML = `<summary>Details</summary>`;
          const pre1 = document.createElement("pre");
          pre1.textContent = JSON.stringify(m.json, null, 2);
          details.appendChild(pre1);
          if (m.think) {{
            const pre2 = document.createElement("pre");
            pre2.textContent = m.think;
            details.appendChild(pre2);
          }}
          panel.appendChild(details);
          cards.appendChild(panel);
        }}

        addJsonCard("Load / physics", "load", ["overall_risk"]);
        addJsonCard("PPE / safety", "safety", ["overall_compliance"]);
        addJsonCard("Security", "security", ["overall_security"]);
        addJsonCard("Composite report", "full", ["shift_status", "safety_score"]);

        if (cards.childNodes.length > 0) {{
          mainEl.appendChild(cards);
        }}
      }}

      let selectedIndex = 0;

      function buildGroupOptions() {{
        const groups = new Set();
        for (const c of clips) {{
          const g = (c.video && c.video.group) ? c.video.group : "(unknown)";
          groups.add(g);
        }}
        const sorted = Array.from(groups).sort((a, b) => a.localeCompare(b));
        groupEl.innerHTML = "";
        const optAll = document.createElement("option");
        optAll.value = "";
        optAll.textContent = "All groups";
        groupEl.appendChild(optAll);
        for (const g of sorted) {{
          const opt = document.createElement("option");
          opt.value = g;
          opt.textContent = g;
          groupEl.appendChild(opt);
        }}
      }}

      function renderSidebar(filterText) {{
        clipListEl.innerHTML = "";
        const ft = String(filterText || "").toLowerCase().trim();
        const groupFilter = String(groupEl.value || "");
        const onlyOutputs = Boolean(onlyOutputsEl.checked);
        const filtered = clips
          .map((c, idx) => ({{ c, idx }}))
          .filter((x) => {{
            if (groupFilter) {{
              const g = (x.c.video && x.c.video.group) ? x.c.video.group : "(unknown)";
              if (g !== groupFilter) return false;
            }}
            if (onlyOutputs) {{
              const m = x.c.modes || {{}};
              if (Object.keys(m).length === 0) return false;
            }}
            if (ft === "") return true;
            const hay = `${{x.c.clip}} ${{(x.c.video && x.c.video.path) ? x.c.video.path : ""}}`.toLowerCase();
            return hay.includes(ft);
          }});

        if (filtered.length === 0) {{
          const empty = document.createElement("div");
          empty.className = "subtle";
          empty.textContent = "No clips match your filter.";
          clipListEl.appendChild(empty);
          mainEl.innerHTML = "";
          return;
        }}

        // Preserve selection if still visible; otherwise select first.
        const stillThere = filtered.some((x) => x.idx === selectedIndex);
        if (!stillThere) selectedIndex = filtered[0].idx;

        for (const x of filtered) {{
          const item = document.createElement("div");
          item.className = "clip-item" + (x.idx === selectedIndex ? " selected" : "");

          const name = document.createElement("div");
          name.className = "clip-name";
          name.textContent = x.c.clip;
          item.appendChild(name);

          const badges = document.createElement("div");
          badges.className = "badges";
          const label = pickLabelForSidebar(x.c.modes);
          if (label) {{
            const risk = label.split(":")[1] || "";
            badges.appendChild(buildBadge(label, overallRiskClass(risk)));
          }} else {{
            const hasAny = x.c.modes && Object.keys(x.c.modes).length > 0;
            badges.appendChild(buildBadge(hasAny ? "outputs" : "no-outputs", hasAny ? "ok" : "warn"));
          }}
          const g = (x.c.video && x.c.video.group) ? x.c.video.group : "(unknown)";
          badges.appendChild(buildBadge(g, ""));
          const keys = Object.keys(x.c.modes || {{}}).sort();
          for (const k of keys.slice(0, 6)) {{
            badges.appendChild(buildBadge(k, ""));
          }}
          item.appendChild(badges);

          item.addEventListener("click", () => {{
            selectedIndex = x.idx;
            renderSidebar(searchEl.value);
            renderClip(clips[selectedIndex]);
            closeSidebar();
          }});
          clipListEl.appendChild(item);
        }}

        renderClip(clips[selectedIndex]);
      }}

      buildGroupOptions();
      searchEl.addEventListener("input", () => renderSidebar(searchEl.value));
      groupEl.addEventListener("change", () => renderSidebar(searchEl.value));
      onlyOutputsEl.addEventListener("change", () => renderSidebar(searchEl.value));
      renderSidebar("");
    </script>
  </body>
</html>
"""
