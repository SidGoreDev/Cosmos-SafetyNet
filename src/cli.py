from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import yaml

from .client import NebiusVllmClient, build_messages_for_video, build_messages_text_only
from .config import AppConfig
from .evaluation.evaluator import evaluate_results
from .media import is_probably_url, video_arg_to_video_url
from .parsing import parse_model_output
from .reporting import forklift_output_passes_gate, render_markdown_report, render_near_miss_report_for_clip
from .visualization.ops_center import render_ops_center_dashboard_html
from .correlation.stream_registry import StreamRegistry
from .pipeline import MODE_BUILDERS, run_correlate, run_full, run_mode
from .prompts import composite_report


def _cmd_analyze(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(require_endpoint=True)
    client = NebiusVllmClient(cfg)

    out_dir = args.out
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    if args.mode == "full":
        out = run_full(client=client, video=args.video, out_dir=out_dir, force=args.force)
    else:
        out = run_mode(client=client, mode=args.mode, video=args.video, out_dir=out_dir, force=args.force)

    # Avoid UnicodeEncodeError on Windows consoles (e.g., CP1252).
    print(json.dumps(out, indent=2, ensure_ascii=True))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(require_endpoint=True)
    client = NebiusVllmClient(cfg)

    manifest_path = Path(args.manifest)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    jobs = manifest.get("jobs", [])
    if not isinstance(jobs, list):
        raise RuntimeError("batch manifest: 'jobs' must be a list")

    for job in jobs:
        jtype = job.get("type")
        if jtype == "per_stream":
            mode = job["mode"]
            clips = job["clips"]
            out_dir = job["output_dir"]
            for clip in clips:
                path = clip["path"]
                try:
                    run_mode(client=client, mode=mode, video=path, out_dir=out_dir, force=args.force)
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(f"Batch per_stream failed (mode={mode}, video={path})") from e
        elif jtype == "evaluation":
            results_dir = job["results_dir"]
            gt_dir = job["ground_truth_dir"]
            out_path = job.get("output", str(Path(results_dir) / "eval_report.json"))
            report = evaluate_results(results_dir=results_dir, ground_truth_dir=gt_dir)
            Path(out_path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        elif jtype == "correlate":
            registry_path = Path(job["registry"])
            reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
            registry = StreamRegistry.from_json(reg_data)
            corr_modes = job.get("modes", ["security", "timeline"])
            corr_out = job.get("output_dir", str(Path(manifest_path).parent / "correlation"))
            run_correlate(
                client=client,
                registry=registry,
                modes=corr_modes,
                out_dir=corr_out,
                force=args.force,
            )
        else:
            raise RuntimeError(f"Unsupported job type: {jtype}")
    return 0


def _cmd_correlate(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(require_endpoint=True)
    client = NebiusVllmClient(cfg)

    registry_path = Path(args.registry)
    reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
    registry = StreamRegistry.from_json(reg_data)

    modes = [m.strip() for m in args.modes.split(",")]
    result = run_correlate(
        client=client,
        registry=registry,
        modes=modes,
        out_dir=args.out,
        force=args.force,
    )
    print(json.dumps({"correlations": result.correlations, "meta": result.meta}, indent=2, ensure_ascii=True))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    report = evaluate_results(results_dir=args.results, ground_truth_dir=args.ground_truth)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(require_endpoint=False)

    def mk_body(*, messages: list[dict], include_mm: bool) -> dict:
        body: dict = {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "presence_penalty": cfg.presence_penalty,
            "repetition_penalty": cfg.repetition_penalty,
            "max_tokens": cfg.max_tokens,
        }
        if cfg.seed is not None:
            body["seed"] = cfg.seed
        if include_mm:
            body["mm_processor_kwargs"] = {"fps": cfg.mm_fps, "do_sample_frames": cfg.mm_do_sample_frames}
        return body

    out: dict = {
        "note": "This command does not call Nebius. It prints the request payload(s) you will send.",
        "base_url": cfg.base_url,
        "endpoint": f"{cfg.base_url}/v1/chat/completions",
        "auth_header": "Authorization: Bearer <redacted>",
        "requests": [],
    }

    if args.mode != "full":
        prompt = MODE_BUILDERS[args.mode]()
        video_url = video_arg_to_video_url(args.video, embed=args.embed_video)
        msgs = build_messages_for_video(prompt_text=prompt, video_url=video_url)
        out["requests"].append({"mode": args.mode, "body": mk_body(messages=msgs, include_mm=True)})
    else:
        video_url = video_arg_to_video_url(args.video, embed=args.embed_video)
        for mode in ("load", "safety", "security", "timeline"):
            prompt = MODE_BUILDERS[mode]()
            msgs = build_messages_for_video(prompt_text=prompt, video_url=video_url)
            out["requests"].append({"mode": mode, "body": mk_body(messages=msgs, include_mm=True)})

        composite_prompt = composite_report.build_prompt(
            load_json={"...": "load_json_here"},
            safety_json={"...": "safety_json_here"},
            security_json={"...": "security_json_here"},
            timeline_json=[{"...": "timeline_json_here"}],
        )
        msgs = build_messages_text_only(prompt_text=composite_prompt)
        out["requests"].append({"mode": "composite_report", "body": mk_body(messages=msgs, include_mm=False)})

    print(json.dumps(out, indent=2, ensure_ascii=True))
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    raw_path = Path(args.raw)
    text = raw_path.read_text(encoding="utf-8")
    think, parsed, _json_text = parse_model_output(text)

    out_dir = Path(args.out_dir) if args.out_dir else raw_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    base = raw_path.name
    if base.endswith(".raw.txt"):
        base = base[: -len(".raw.txt")]
    else:
        base = raw_path.stem

    think_path = out_dir / f"{base}.think.txt"
    json_path = out_dir / f"{base}.json"

    if think is not None:
        if args.force or not think_path.exists():
            think_path.write_text(think + "\n", encoding="utf-8")
    if args.force or not json_path.exists():
        json_path.write_text(json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"think_path": str(think_path), "json_path": str(json_path)}, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    md = render_markdown_report(results_dir=args.results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(json.dumps({"out": str(out_path)}, indent=2, ensure_ascii=True))
    return 0


def _cmd_near_miss(args: argparse.Namespace) -> int:
    results_dir = Path(args.results)
    if not results_dir.exists():
        raise RuntimeError(f"--results directory not found: {results_dir.as_posix()}")
    if not results_dir.is_dir():
        raise RuntimeError(f"--results is not a directory: {results_dir.as_posix()}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forklift_files = sorted(results_dir.rglob("*__forklift.json"), key=lambda p: p.name.lower())
    if not forklift_files:
        raise RuntimeError(
            "No '*__forklift.json' files found under --results. "
            "Run inference first (e.g., `python -m src.cli batch --manifest ...`)."
        )

    def _safe_stem(name: str) -> str:
        return name.replace(":", "_").replace("/", "_").replace("\\", "_")

    manifest: Dict[str, Any] = {
        "results_dir": results_dir.as_posix(),
        "out_dir": out_dir.as_posix(),
        "min_passed": int(args.min_passed),
        "pass_criteria": "forklift.events length > 0",
        "clips": [],
        "num_total": 0,
        "num_passed": 0,
        "num_errors": 0,
    }

    errors: list[dict] = []

    for fp in forklift_files:
        clip = fp.name[: -len("__forklift.json")]
        entry: Dict[str, Any] = {
            "clip": clip,
            "passed": False,
            "overall_risk": None,
            "num_events": None,
            "report_md": None,
            "paths": {
                "forklift_json": fp.as_posix(),
                "forklift_raw": fp.with_name(f"{clip}__forklift.raw.txt").as_posix(),
                "forklift_think": fp.with_name(f"{clip}__forklift.think.txt").as_posix(),
                "timeline_json": fp.with_name(f"{clip}__timeline.json").as_posix(),
                "timeline_raw": fp.with_name(f"{clip}__timeline.raw.txt").as_posix(),
                "timeline_think": fp.with_name(f"{clip}__timeline.think.txt").as_posix(),
            },
            "error": None,
        }

        manifest["num_total"] += 1

        try:
            forklift = json.loads(fp.read_text(encoding="utf-8"))
            entry["overall_risk"] = forklift.get("overall_risk") if isinstance(forklift, dict) else None
            events = forklift.get("events", []) if isinstance(forklift, dict) else []
            entry["num_events"] = len(events) if isinstance(events, list) else None
            passed = forklift_output_passes_gate(forklift)
            entry["passed"] = bool(passed)
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"Failed to read/parse forklift output: {e}"
            errors.append({"clip": clip, "path": fp.as_posix(), "error": entry["error"]})
            manifest["num_errors"] += 1
            manifest["clips"].append(entry)
            continue

        if not entry["passed"]:
            manifest["clips"].append(entry)
            continue

        timeline_path = fp.with_name(f"{clip}__timeline.json")
        timeline: Any = None
        if timeline_path.exists():
            try:
                timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                timeline = f"<failed to parse timeline JSON: {e}>"

        forklift_think_path = fp.with_name(f"{clip}__forklift.think.txt")
        timeline_think_path = fp.with_name(f"{clip}__timeline.think.txt")
        forklift_think = forklift_think_path.read_text(encoding="utf-8").strip() if forklift_think_path.exists() else None
        timeline_think = timeline_think_path.read_text(encoding="utf-8").strip() if timeline_think_path.exists() else None

        report_name = _safe_stem(f"{clip}__near_miss_report.md")
        report_path = out_dir / report_name

        artifact_paths = dict(entry.get("paths", {}))

        md = render_near_miss_report_for_clip(
            clip=clip,
            results_dir=str(results_dir),
            forklift=forklift,
            timeline=timeline,
            forklift_think=forklift_think,
            timeline_think=timeline_think,
            artifact_paths=artifact_paths,
        )

        if args.force or not report_path.exists():
            report_path.write_text(md, encoding="utf-8")

        entry["report_md"] = report_path.as_posix()
        manifest["num_passed"] += 1
        manifest["clips"].append(entry)

    if errors:
        # Include a compact error list at the top-level to make failures obvious.
        manifest["errors"] = errors[:50]

    manifest_path = Path(args.manifest) if args.manifest else (out_dir / "near_miss_manifest.json")
    if args.force or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if int(args.min_passed) < 0:
        raise RuntimeError(f"--min-passed must be >= 0; got {args.min_passed}")
    if manifest["num_passed"] < int(args.min_passed):
        raise RuntimeError(
            f"Near-miss gate failed: only {manifest['num_passed']} clip(s) passed, "
            f"but --min-passed={args.min_passed}. See manifest: {manifest_path.as_posix()}"
        )

    print(
        json.dumps(
            {
                "out_dir": out_dir.as_posix(),
                "manifest": manifest_path.as_posix(),
                "num_total": manifest["num_total"],
                "num_passed": manifest["num_passed"],
                "num_errors": manifest["num_errors"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    videos_dir = args.videos_dir.strip() if isinstance(args.videos_dir, str) else ""
    html = render_ops_center_dashboard_html(
        results_dir=args.results,
        title=args.title,
        videos_dir=videos_dir or None,
        exclude_archives=not bool(args.include_archives),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(json.dumps({"out": str(out_path), "results": args.results}, indent=2, ensure_ascii=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cosmos-safetynet")
    sp = p.add_subparsers(dest="cmd", required=True)

    pa = sp.add_parser("analyze", help="Run a single analysis mode on a single video.")
    pa.add_argument("--mode", required=True, choices=["forklift", "load", "safety", "security", "timeline", "full"])
    pa.add_argument("--video", required=True, help="Path to local video or a URL/data: URI")
    pa.add_argument("--out", default="outputs", help="Output directory (default: outputs/)")
    pa.add_argument("--force", action="store_true", help="Re-run even if output files already exist")
    pa.set_defaults(func=_cmd_analyze)

    pb = sp.add_parser("batch", help="Run a batch manifest (YAML).")
    pb.add_argument("--manifest", required=True, help="Path to batch manifest YAML")
    pb.add_argument("--force", action="store_true", help="Re-run even if outputs already exist")
    pb.set_defaults(func=_cmd_batch)

    pe = sp.add_parser("eval", help="Evaluate saved results against ground truth.")
    pe.add_argument("--results", required=True, help="Directory of saved *.json outputs")
    pe.add_argument("--ground-truth", required=True, help="Ground truth directory")
    pe.add_argument("--out", required=True, help="Path to write eval report JSON")
    pe.set_defaults(func=_cmd_eval)

    pr = sp.add_parser("render", help="Print the exact vLLM request payload (offline).")
    pr.add_argument("--mode", required=True, choices=["forklift", "load", "safety", "security", "timeline", "full"])
    pr.add_argument("--video", required=True, help="Path to local video or a URL/data: URI")
    pr.add_argument(
        "--embed-video",
        action="store_true",
        help="Embed local video as a base64 data: URI in the printed payload (can be very large).",
    )
    pr.set_defaults(func=_cmd_render)

    pc = sp.add_parser("correlate", help="Run multi-camera cross-correlation analysis.")
    pc.add_argument("--registry", required=True, help="Path to stream registry JSON")
    pc.add_argument("--modes", default="security,timeline", help="Comma-separated analysis modes (default: security,timeline)")
    pc.add_argument("--out", default="outputs/correlation", help="Output directory (default: outputs/correlation/)")
    pc.add_argument("--force", action="store_true", help="Re-run even if outputs already exist")
    pc.set_defaults(func=_cmd_correlate)

    pp = sp.add_parser("parse", help="Parse a saved *.raw.txt model output into JSON + think files (offline).")
    pp.add_argument("--raw", required=True, help="Path to a saved raw output (e.g., outputs/clip__load.raw.txt)")
    pp.add_argument("--out-dir", default="", help="Output directory (default: same as raw file)")
    pp.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    pp.set_defaults(func=_cmd_parse)

    prp = sp.add_parser("report", help="Generate a Markdown report from saved outputs (offline).")
    prp.add_argument("--results", required=True, help="Directory containing saved *.__<mode>.json outputs")
    prp.add_argument("--out", default="reports/runs/forklift_demo_report.md", help="Path to write the report Markdown")
    prp.set_defaults(func=_cmd_report)

    pnm = sp.add_parser("near-miss", help="Generate per-clip forklift near-miss reports from saved outputs (offline).")
    pnm.add_argument("--results", required=True, help="Directory containing saved *.__<mode>.json outputs")
    pnm.add_argument("--out-dir", default="reports/runs/near_miss", help="Directory to write per-clip reports + manifest JSON")
    pnm.add_argument("--manifest", default="", help="Path to write the manifest JSON (default: <out-dir>/near_miss_manifest.json)")
    pnm.add_argument("--min-passed", type=int, default=1, help="Minimum number of clips that must pass (default: 1)")
    pnm.add_argument("--force", action="store_true", help="Overwrite existing reports/manifest")
    pnm.set_defaults(func=_cmd_near_miss)

    pd = sp.add_parser("dashboard", help="Generate a self-contained HTML viewer from saved outputs (offline).")
    pd.add_argument("--results", required=True, help="Directory containing saved *.__<mode>.json outputs")
    pd.add_argument("--out", default="reports/runs/ops_center_view.html", help="Path to write the HTML dashboard")
    pd.add_argument("--title", default="Cosmos SafetyNet — Viewer", help="HTML page title")
    pd.add_argument(
        "--videos-dir",
        default="",
        help="Optional directory of local videos to drive the dashboard and filter out historical outputs.",
    )
    pd.add_argument(
        "--include-archives",
        action="store_true",
        help="Include folders starting with '_archive' when scanning videos/results.",
    )
    pd.set_defaults(func=_cmd_dashboard)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
