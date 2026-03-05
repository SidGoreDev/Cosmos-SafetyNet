from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _short(s: Optional[str], *, max_len: int = 140) -> str:
    if not s:
        return ""
    s = " ".join(str(s).split())
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _markdown_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
    )


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _first_n_sentences(text: Optional[str], *, n: int) -> str:
    if not text:
        return ""
    s = " ".join(str(text).split())
    parts = [p for p in _SENTENCE_SPLIT_RE.split(s) if p.strip()]
    if not parts:
        return ""
    return " ".join(parts[:n]).strip()


def render_markdown_report(*, results_dir: str) -> str:
    """
    Create a human-readable Markdown report from saved outputs (offline).

    This is designed for judge/demo ergonomics: one page that summarizes the
    forklift-focused outputs without requiring a UI.
    """
    res_dir = Path(results_dir)
    forklift_files = sorted(res_dir.rglob("*__forklift.json"))

    lines: List[str] = []
    lines.append("# Forklift Safety Demo Report")
    lines.append("")
    lines.append(f"- Results dir: `{res_dir.as_posix()}`")
    lines.append("")

    if not forklift_files:
        lines.append("No `__forklift.json` files found.")
        lines.append("")
        lines.append("Run inference first, then point `src.cli report` at the output directory.")
        return "\n".join(lines).rstrip() + "\n"

    for fp in forklift_files:
        name = fp.name
        if "__" not in name:
            continue
        video, _rest = name.split("__", 1)

        base = video  # base name used by our output conventions
        think_path = fp.with_name(f"{base}__forklift.think.txt")
        timeline_path = fp.with_name(f"{base}__timeline.json")
        timeline_think_path = fp.with_name(f"{base}__timeline.think.txt")

        forklift = _read_json(fp)
        overall = str(forklift.get("overall_risk", "UNKNOWN"))
        summary = str(forklift.get("summary", ""))
        events = forklift.get("events", [])
        if not isinstance(events, list):
            events = []

        lines.append(f"## {_markdown_escape(video)}")
        lines.append("")
        lines.append(f"- Overall risk: **{_markdown_escape(overall)}**")
        if summary:
            lines.append(f"- Summary: {_markdown_escape(summary)}")

        if think_path.exists():
            think = think_path.read_text(encoding="utf-8").strip()
            if think:
                lines.append(f"- Forklift `<think>` excerpt: {_markdown_escape(_short(think, max_len=220))}")

        lines.append("")
        lines.append("### Forklift events")
        lines.append("")
        if not events:
            lines.append("_No events reported._")
        else:
            lines.append("| start | end | hazard_type | severity | what_happened |")
            lines.append("|---:|---:|---|---|---|")
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                start = _markdown_escape(str(ev.get("start", "")))
                end = _markdown_escape(str(ev.get("end", "")))
                hazard = _markdown_escape(str(ev.get("hazard_type", "")))
                sev = _markdown_escape(str(ev.get("severity", "")))
                what = _markdown_escape(_short(ev.get("what_happened"), max_len=160))
                lines.append(f"| {start} | {end} | {hazard} | {sev} | {what} |")

        if timeline_path.exists():
            try:
                tl = _read_json(timeline_path)
            except Exception:  # noqa: BLE001
                tl = None

            lines.append("")
            lines.append("### Timeline cross-check")
            lines.append("")

            if isinstance(tl, list):
                lines.append(f"- Timeline events: {len(tl)}")
                if timeline_think_path.exists():
                    tthink = timeline_think_path.read_text(encoding="utf-8").strip()
                    if tthink:
                        lines.append(f"- Timeline `<think>` excerpt: {_markdown_escape(_short(tthink, max_len=220))}")
            else:
                lines.append("- Timeline output present but not parseable as a JSON array.")

        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def forklift_output_passes_gate(parsed: Any) -> bool:
    """
    Gate for per-video near-miss report generation.

    For submission ergonomics we treat a clip as "passed" if the forklift mode
    produced at least one event we can report on.
    """
    if not isinstance(parsed, dict):
        return False
    events = parsed.get("events")
    return isinstance(events, list) and len(events) > 0


def render_near_miss_report_for_clip(
    *,
    clip: str,
    results_dir: str,
    forklift: Dict[str, Any],
    timeline: Optional[Any] = None,
    forklift_think: Optional[str] = None,
    timeline_think: Optional[str] = None,
    artifact_paths: Optional[Dict[str, Optional[str]]] = None,
) -> str:
    """
    Render a single-clip "near-miss" report focused on forklift hazards.

    Intended for submissions where each video is paired with a detailed report.
    """
    overall = str(forklift.get("overall_risk", "UNKNOWN"))
    summary = str(forklift.get("summary", "")).strip()
    events = forklift.get("events", [])
    if not isinstance(events, list):
        events = []

    lines: List[str] = []
    lines.append("# Forklift Near-Miss Report")
    lines.append("")
    lines.append(f"- Clip: `{clip}`")
    lines.append(f"- Results dir: `{Path(results_dir).as_posix()}`")
    lines.append(f"- Overall risk: **{_markdown_escape(overall)}**")
    lines.append(f"- Forklift events: `{len(events)}`")
    lines.append("")

    lines.append("## Executive Summary")
    lines.append("")
    if summary:
        lines.append(_markdown_escape(summary))
    else:
        lines.append("_No summary provided in forklift output._")
    lines.append("")

    lines.append("## Forklift Events")
    lines.append("")
    if not events:
        lines.append("_No events reported. (This clip did not pass the near-miss gate.)_")
        lines.append("")
    else:
        for idx, ev in enumerate(events, start=1):
            if not isinstance(ev, dict):
                continue
            start = str(ev.get("start", "")).strip()
            end = str(ev.get("end", "")).strip()
            hazard = str(ev.get("hazard_type", "")).strip()
            sev = str(ev.get("severity", "")).strip()
            lines.append(
                f"### Event {idx} — {_markdown_escape(hazard)} ({_markdown_escape(sev)}) — {_markdown_escape(start)}–{_markdown_escape(end)}"
            )
            lines.append("")

            actors = ev.get("actors", [])
            if not isinstance(actors, list):
                actors = []
            actors_s = ", ".join(str(a).strip() for a in actors if str(a).strip())
            if actors_s:
                lines.append(f"- Actors: `{_markdown_escape(actors_s)}`")

            what = str(ev.get("what_happened", "")).strip()
            why = str(ev.get("why_it_was_risky", "")).strip()
            rec = str(ev.get("recommended_action", "")).strip()

            what_short = _first_n_sentences(what, n=2) or what
            why_short = _first_n_sentences(why, n=2) or why
            rec_short = _first_n_sentences(rec, n=2) or rec

            if what_short:
                lines.append(f"- What happened: {_markdown_escape(what_short)}")
            if why_short:
                lines.append(f"- Why risky: {_markdown_escape(why_short)}")
            if rec_short:
                lines.append(f"- Recommended action: {_markdown_escape(rec_short)}")
            lines.append("")

    lines.append("## Timeline Cross-Check")
    lines.append("")
    if isinstance(timeline, list):
        lines.append(f"- Timeline events: `{len(timeline)}`")
        for ev in timeline[:10]:
            if not isinstance(ev, dict):
                continue
            start = str(ev.get("start", "")).strip()
            end = str(ev.get("end", "")).strip()
            et = str(ev.get("event_type", "")).strip()
            sev = str(ev.get("severity", "")).strip()
            cap = str(ev.get("caption", "")).strip()
            cap_short = _first_n_sentences(cap, n=1) or cap
            lines.append(f"- `{start}–{end}` `{et}` `{sev}`: {_markdown_escape(_short(cap_short, max_len=220))}")
    elif timeline is None:
        lines.append("_No timeline output found for this clip._")
    else:
        lines.append("_Timeline output present but not parseable as a JSON array._")
    lines.append("")

    if artifact_paths:
        lines.append("## Artifacts")
        lines.append("")
        for k in sorted(artifact_paths.keys()):
            v = artifact_paths.get(k)
            if not v:
                continue
            vp = Path(v)
            missing = "" if vp.exists() else " (missing)"
            lines.append(f"- `{k}`: `{vp.as_posix()}`{missing}")
        lines.append("")

    lines.append("## Raw Outputs")
    lines.append("")
    lines.append("<details>")
    lines.append("<summary>Forklift JSON + &lt;think&gt;</summary>")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(forklift, indent=2, ensure_ascii=False))
    lines.append("```")
    if forklift_think:
        lines.append("")
        lines.append("```text")
        lines.append(forklift_think.strip())
        lines.append("```")
    lines.append("</details>")
    lines.append("")

    if timeline is not None:
        lines.append("<details>")
        lines.append("<summary>Timeline JSON + &lt;think&gt;</summary>")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(timeline, indent=2, ensure_ascii=False))
        lines.append("```")
        if timeline_think:
            lines.append("")
            lines.append("```text")
            lines.append(timeline_think.strip())
            lines.append("```")
        lines.append("</details>")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
