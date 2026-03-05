from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .client import NebiusVllmClient, build_messages_for_video, build_messages_text_only
from .correlation.correlator import CorrelationResult, correlate
from .correlation.stream_registry import StreamRegistry
from .media import file_to_data_uri_guarded, is_probably_url
from .parsing import parse_model_output
from .prompts import composite_report, forklift_safety, incident_timeline, load_physics, ppe_safety, security_access
from .prompts.common import format_camera_context
from .validation import validate_mode_output


MODE_BUILDERS = {
    "forklift": forklift_safety.build_prompt,
    "load": load_physics.build_prompt,
    "safety": ppe_safety.build_prompt,
    "security": security_access.build_prompt,
    "timeline": incident_timeline.build_prompt,
}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_mode(
    *,
    client: NebiusVllmClient,
    mode: str,
    video: str,
    out_dir: str,
    force: bool = False,
    prior_camera_context: Optional[str] = None,
) -> Dict[str, Any]:
    if mode not in MODE_BUILDERS:
        raise ValueError(f"Unknown mode: {mode}")

    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    base = Path(video).name.replace(":", "_").replace("/", "_").replace("\\", "_")
    stem = base

    raw_path = outp / f"{stem}__{mode}.raw.txt"
    think_path = outp / f"{stem}__{mode}.think.txt"
    json_path = outp / f"{stem}__{mode}.json"

    if json_path.exists() and not force:
        return json.loads(json_path.read_text(encoding="utf-8"))

    if is_probably_url(video):
        video_url = video
    else:
        video_url = file_to_data_uri_guarded(video)

    def _call_model(messages: list[dict], *, extra_body: Optional[dict] = None) -> Any:
        # Some Nebius/vLLM deployments reject certain `mm_processor_kwargs` even though they are
        # recommended in the NVIDIA guide. Try with kwargs first, then retry without.
        try:
            return client.chat_completions(messages=messages, extra_body=extra_body)
        except RuntimeError as e:
            msg = str(e)
            if "Qwen3VLProcessor" in msg and "kwargs=" in msg and extra_body and "mm_processor_kwargs" in extra_body:
                eb = dict(extra_body)
                eb.pop("mm_processor_kwargs", None)
                if not eb:
                    eb = None
                return client.chat_completions(messages=messages, extra_body=eb)
            raise

    prompt = MODE_BUILDERS[mode](prior_camera_context=prior_camera_context)
    messages = build_messages_for_video(prompt_text=prompt, video_url=video_url)
    extra_body = {"mm_processor_kwargs": client.mm_processor_kwargs()}

    def _repair_schema_text_only(bad: Any) -> Any:
        if mode != "forklift":
            raise ValueError("schema repair is only implemented for mode=forklift")
        if not isinstance(bad, dict):
            raise ValueError("schema repair requires a JSON object")

        schema = (
            "{\n"
            '  "overall_risk": "SAFE | WARNING | CRITICAL",\n'
            '  "summary": "string",\n'
            '  "events": [\n'
            "    {\n"
            '      "start": "mm:ss.ff",\n'
            '      "end": "mm:ss.ff",\n'
            '      "hazard_type": "pedestrian_near_miss | blind_spot | right_of_way | unsafe_reversing | excessive_speed | unstable_load | tip_over_risk | other",\n'
            '      "severity": "low | medium | high | critical",\n'
            '      "actors": ["string"],\n'
            '      "what_happened": "string",\n'
            '      "why_it_was_risky": "string",\n'
            '      "recommended_action": "string"\n'
            "    }\n"
            "  ]\n"
            "}\n"
        )

        def _attempt_repair(*, attempt_id: int, extra_rules: str, temperature: float) -> Any:
            repair_prompt = (
                "You are a strict JSON schema completion tool.\n\n"
                "Rewrite the Input JSON so it matches the Required schema EXACTLY.\n"
                "- Keep existing events (do NOT add or remove events).\n"
                "- Keep start/end/hazard_type/severity/actors values unless they are missing.\n"
                "- Add ALL missing required keys for every event.\n"
                "- All required string fields must be non-empty; use a best-effort generic sentence if needed.\n"
                f"{extra_rules}\n\n"
                "Required schema:\n"
                f"{schema}\n"
                "Output ONLY valid JSON (no <think>, no markdown fences). Use double quotes and commas.\n\n"
                "Input JSON:\n"
                f"{json.dumps(bad, ensure_ascii=False)}"
            )
            repair_messages = build_messages_text_only(prompt_text=repair_prompt)
            repair_extra = {"temperature": temperature, "top_p": 0.9, "repetition_penalty": 1.1}
            resp_repair = client.chat_completions(messages=repair_messages, extra_body=repair_extra)
            repair_raw_path = outp / f"{stem}__{mode}.repair{attempt_id}.raw.txt"
            _write_text(repair_raw_path, resp_repair.content_text)
            _t, repaired, _jt = parse_model_output(resp_repair.content_text)
            validate_mode_output(mode=mode, parsed=repaired)
            return repaired

        try:
            return _attempt_repair(
                attempt_id=1,
                extra_rules="",
                temperature=0.1,
            )
        except Exception:  # noqa: BLE001
            return _attempt_repair(
                attempt_id=2,
                extra_rules=(
                    "- Every event MUST include both `why_it_was_risky` and `recommended_action`.\n"
                    "- If `recommended_action` is missing, add a concrete safety action (e.g., stop/slow, add spotter, separate lanes, lower load).\n"
                ),
                temperature=0.05,
            )

    resp = _call_model(messages, extra_body=extra_body)
    _write_text(raw_path, resp.content_text)

    try:
        think, parsed, _json_text = parse_model_output(resp.content_text)
    except ValueError:
        # Occasionally the model gets stuck in <think> and never emits JSON. Retry once with a
        # "JSON-only" instruction and tighter sampling to reduce rambling.
        retry_prompt = prompt.rstrip() + "\n\nIMPORTANT: Output ONLY valid JSON. Do NOT output <think> tags. No markdown fences."
        retry_messages = build_messages_for_video(prompt_text=retry_prompt, video_url=video_url)
        retry_extra = {
            "mm_processor_kwargs": client.mm_processor_kwargs(),
            "temperature": 0.2,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
        }
        resp2 = _call_model(retry_messages, extra_body=retry_extra)
        retry_raw_path = outp / f"{stem}__{mode}.retry1.raw.txt"
        _write_text(retry_raw_path, resp2.content_text)
        try:
            think, parsed, _json_text = parse_model_output(resp2.content_text)
        except ValueError:
            # One more attempt with an even stricter "single JSON" instruction.
            retry_prompt2 = (
                prompt.rstrip()
                + "\n\nIMPORTANT: Output ONLY a single valid JSON object/array. "
                "Do NOT output <think> tags. No markdown fences. "
                "Ensure the JSON is syntactically correct (commas between fields, double quotes)."
            )
            retry_messages2 = build_messages_for_video(prompt_text=retry_prompt2, video_url=video_url)
            retry_extra2 = {
                "mm_processor_kwargs": client.mm_processor_kwargs(),
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
            }
            resp2b = _call_model(retry_messages2, extra_body=retry_extra2)
            retry_raw_path_b = outp / f"{stem}__{mode}.retry2.raw.txt"
            _write_text(retry_raw_path_b, resp2b.content_text)
            think, parsed, _json_text = parse_model_output(resp2b.content_text)

    # Schema validation (mode-specific). If invalid, retry once with a schema reminder.
    try:
        validate_mode_output(mode=mode, parsed=parsed)
    except ValueError:
        # First attempt: text-only schema repair (cheaper than re-sending video) for forklift mode.
        if mode == "forklift":
            try:
                parsed = _repair_schema_text_only(parsed)
                validate_mode_output(mode=mode, parsed=parsed)
            except Exception:  # noqa: BLE001
                pass
            else:
                if think is not None:
                    _write_text(think_path, think + "\n")
                _write_json(json_path, parsed)
                return parsed

        schema_retry_prompt = (
            prompt.rstrip()
            + "\n\nIMPORTANT: The output JSON must match the schema EXACTLY. "
            "Do not omit any required keys. Do not add markdown fences."
        )
        schema_retry_messages = build_messages_for_video(prompt_text=schema_retry_prompt, video_url=video_url)
        schema_retry_extra = {
            "mm_processor_kwargs": client.mm_processor_kwargs(),
            "temperature": 0.2,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
        }
        resp3 = _call_model(schema_retry_messages, extra_body=schema_retry_extra)
        retry_raw_path2 = outp / f"{stem}__{mode}.retry_schema.raw.txt"
        _write_text(retry_raw_path2, resp3.content_text)
        try:
            think, parsed, _json_text = parse_model_output(resp3.content_text)
        except ValueError:
            # If the model still produced invalid JSON, fall back to a strict JSON-only retry.
            json_only_retry_prompt = (
                prompt.rstrip()
                + "\n\nIMPORTANT: Output ONLY a single valid JSON object/array. Do NOT output <think> tags. No markdown fences. "
                "Ensure the JSON is syntactically correct (commas between fields, double quotes). "
                "The JSON must match the schema EXACTLY (include all required keys)."
            )
            json_only_retry_messages = build_messages_for_video(prompt_text=json_only_retry_prompt, video_url=video_url)
            json_only_retry_extra = {
                "mm_processor_kwargs": client.mm_processor_kwargs(),
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
            }
            resp4 = _call_model(json_only_retry_messages, extra_body=json_only_retry_extra)
            retry_raw_path3 = outp / f"{stem}__{mode}.retry_json_only.raw.txt"
            _write_text(retry_raw_path3, resp4.content_text)
            think, parsed, _json_text = parse_model_output(resp4.content_text)
        try:
            validate_mode_output(mode=mode, parsed=parsed)
        except ValueError:
            # If JSON parses but still fails schema requirements, force a strict JSON-only, schema-locked retry.
            strict_prompt = (
                prompt.rstrip()
                + "\n\nIMPORTANT: Output ONLY a single valid JSON object/array. Do NOT output <think> tags. No markdown fences. "
                "Ensure the JSON is syntactically correct (commas between fields, double quotes). "
                "The JSON must match the schema EXACTLY (include all required keys)."
            )
            strict_messages = build_messages_for_video(prompt_text=strict_prompt, video_url=video_url)
            strict_extra = {
                "mm_processor_kwargs": client.mm_processor_kwargs(),
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
            }
            resp5 = _call_model(strict_messages, extra_body=strict_extra)
            retry_raw_path4 = outp / f"{stem}__{mode}.retry_strict_schema.raw.txt"
            _write_text(retry_raw_path4, resp5.content_text)
            try:
                think, parsed, _json_text = parse_model_output(resp5.content_text)
            except ValueError:
                # Last attempt: force an extra-strict single-JSON output.
                strict_prompt2 = (
                    prompt.rstrip()
                    + "\n\nIMPORTANT: Output ONLY a single valid JSON object/array. "
                    "Do NOT output <think> tags. No markdown fences. "
                    "Use double quotes and include commas between every field. "
                    "The JSON must match the schema EXACTLY (include all required keys)."
                )
                strict_messages2 = build_messages_for_video(prompt_text=strict_prompt2, video_url=video_url)
                strict_extra2 = {
                    "mm_processor_kwargs": client.mm_processor_kwargs(),
                    "temperature": 0.05,
                    "top_p": 0.9,
                    "repetition_penalty": 1.1,
                }
                resp6 = _call_model(strict_messages2, extra_body=strict_extra2)
                retry_raw_path5 = outp / f"{stem}__{mode}.retry_strict_schema2.raw.txt"
                _write_text(retry_raw_path5, resp6.content_text)
                think, parsed, _json_text = parse_model_output(resp6.content_text)
            validate_mode_output(mode=mode, parsed=parsed)

    if think is not None:
        _write_text(think_path, think + "\n")
    _write_json(json_path, parsed)
    return parsed


def run_full(
    *,
    client: NebiusVllmClient,
    video: str,
    out_dir: str,
    force: bool = False,
) -> Dict[str, Any]:
    load_out = run_mode(client=client, mode="load", video=video, out_dir=out_dir, force=force)
    safety_out = run_mode(client=client, mode="safety", video=video, out_dir=out_dir, force=force)
    security_out = run_mode(client=client, mode="security", video=video, out_dir=out_dir, force=force)
    timeline_out = run_mode(client=client, mode="timeline", video=video, out_dir=out_dir, force=force)

    prompt = composite_report.build_prompt(
        load_json=load_out,
        safety_json=safety_out,
        security_json=security_out,
        timeline_json=timeline_out,
    )

    # Composite is a second-pass CR2 call using structured outputs (text-only).
    messages = build_messages_text_only(prompt_text=prompt)

    resp = client.chat_completions(messages=messages)
    outp = Path(out_dir)
    base = Path(video).name.replace(":", "_").replace("/", "_").replace("\\", "_")

    raw_path = outp / f"{base}__full.raw.txt"
    think_path = outp / f"{base}__full.think.txt"
    json_path = outp / f"{base}__full.json"

    _write_text(raw_path, resp.content_text)
    think, parsed, _json_text = parse_model_output(resp.content_text)
    if think is not None:
        _write_text(think_path, think + "\n")
    _write_json(json_path, parsed)
    return parsed


def extract_flagged_events(mode: str, parsed: Any, stream_id: str) -> List[Dict[str, Any]]:
    """Pull alert-worthy events from a parsed mode output for cross-camera context."""
    events: List[Dict[str, Any]] = []

    if mode == "security":
        for p in (parsed.get("persons") or []) if isinstance(parsed, dict) else []:
            if p.get("authorization_assessment") in ("suspicious", "unauthorized"):
                events.append({
                    "stream_id": stream_id,
                    "mode": "security",
                    "severity": "high" if p.get("authorization_assessment") == "unauthorized" else "medium",
                    "summary": p.get("reasoning", p.get("person_id", "Unknown person")),
                })

    elif mode == "timeline":
        items = parsed if isinstance(parsed, list) else []
        for ev in items:
            if ev.get("severity") in ("high", "critical"):
                events.append({
                    "stream_id": stream_id,
                    "mode": "timeline",
                    "severity": ev.get("severity", "medium"),
                    "summary": ev.get("caption", "Unknown event"),
                })

    elif mode == "safety":
        for w in (parsed.get("workers") or []) if isinstance(parsed, dict) else []:
            if not w.get("compliant", True):
                events.append({
                    "stream_id": stream_id,
                    "mode": "safety",
                    "severity": "medium",
                    "summary": w.get("violation_description") or f"{w.get('worker_id', 'Worker')} non-compliant",
                })

    elif mode == "load":
        if isinstance(parsed, dict) and parsed.get("overall_risk") == "CRITICAL":
            events.append({
                "stream_id": stream_id,
                "mode": "load",
                "severity": "high",
                "summary": parsed.get("risk_reasoning", "Critical load risk detected"),
            })

    return events


def run_correlate(
    *,
    client: NebiusVllmClient,
    registry: StreamRegistry,
    modes: List[str],
    out_dir: str,
    force: bool = False,
) -> CorrelationResult:
    """Orchestrate multi-camera analysis with cross-camera context accumulation."""
    outp = Path(out_dir)
    per_stream_dir = outp / "per_stream"

    # Phase 1: Run each stream through requested modes, accumulating flagged events
    all_flagged: List[Dict[str, Any]] = []
    per_stream_results: Dict[str, Dict[str, Any]] = {}

    for stream in registry.streams:
        stream_modes = stream.analysis_modes or modes
        camera_context = format_camera_context(all_flagged) if all_flagged else None
        stream_results: Dict[str, Any] = {}

        for mode in stream_modes:
            if mode not in MODE_BUILDERS:
                continue
            parsed = run_mode(
                client=client,
                mode=mode,
                video=stream.video_path,
                out_dir=str(per_stream_dir),
                force=force,
                prior_camera_context=camera_context,
            )
            stream_results[mode] = parsed
            all_flagged.extend(extract_flagged_events(mode, parsed, stream.stream_id))

        per_stream_results[stream.stream_id] = stream_results

    # Phase 2: Cross-camera correlation via text-only CR2 call
    result = correlate(
        client=client,
        registry=registry,
        per_stream_results=per_stream_results,
        modes=modes,
        out_dir=str(outp / "correlation"),
    )
    return result
