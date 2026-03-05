from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.client import build_messages_text_only
from src.parsing import parse_model_output
from src.prompts import correlation as correlation_prompt

from .candidate_filter import candidate_pairs as find_candidate_pairs
from .temporal_align import align_streams


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class CorrelationResult:
    correlations: List[dict]
    meta: Dict[str, Any]


def _extract_timeline_events(
    per_stream_results: Dict[str, Dict[str, Any]],
    modes: List[str],
) -> Dict[str, List[dict]]:
    """Pull timeline event lists from per-stream analysis results.

    Looks for modes whose results are lists of event dicts (i.e. timeline mode).
    Also checks for 'events' key inside dict results.
    """
    per_stream_events: Dict[str, List[dict]] = {}
    for sid, mode_results in per_stream_results.items():
        events: List[dict] = []
        for mode in modes:
            data = mode_results.get(mode)
            if data is None:
                continue
            if isinstance(data, list):
                events.extend(data)
            elif isinstance(data, dict) and "events" in data:
                events.extend(data["events"])
        per_stream_events[sid] = events
    return per_stream_events


def _build_stream_summaries(
    per_stream_results: Dict[str, Dict[str, Any]],
    modes: List[str],
) -> Dict[str, str]:
    """Build a short text summary per stream from analysis results."""
    summaries: Dict[str, str] = {}
    for sid, mode_results in per_stream_results.items():
        parts: List[str] = []
        for mode in modes:
            data = mode_results.get(mode)
            if data is None:
                continue
            if isinstance(data, list):
                parts.append(f"{mode}: {len(data)} events")
            elif isinstance(data, dict):
                summary = data.get("executive_summary") or data.get("summary")
                if summary:
                    parts.append(f"{mode}: {summary}")
                else:
                    parts.append(f"{mode}: analysis complete")
        summaries[sid] = "; ".join(parts) if parts else "no analysis data"
    return summaries


def _format_candidate_pair(pair: tuple) -> dict:
    """Convert a candidate pair tuple to a dict suitable for the prompt."""
    (sid_a, ev_a), (sid_b, ev_b) = pair
    return {
        "stream_a": sid_a,
        "stream_b": sid_b,
        "event_a": ev_a,
        "event_b": ev_b,
    }


def correlate(
    *,
    client: Any,
    registry: Any,
    per_stream_results: Dict[str, Dict[str, Any]],
    modes: List[str],
    out_dir: Optional[str] = None,
) -> CorrelationResult:
    """Run cross-camera correlation pipeline.

    1. Extract timeline events from per-stream results
    2. Align timestamps using per-stream offsets from registry
    3. Filter candidate pairs by time window and zone adjacency
    4. Call CR2 (text-only) for correlation reasoning
    5. Parse and return results
    """
    # 1. Extract timeline events
    per_stream_events = _extract_timeline_events(per_stream_results, modes)

    # 2. Build offsets from registry
    offsets: Dict[str, float] = {}
    for stream in registry.streams:
        offsets[stream.stream_id] = stream.time_offset_seconds

    # 3. Align streams
    aligned = align_streams(per_stream_events, offsets)

    # 4. Build stream_zones from registry
    stream_zones: Dict[str, str] = {}
    for stream in registry.streams:
        stream_zones[stream.stream_id] = stream.zone

    zone_adjacency = registry.facility_layout.zone_adjacency

    # 5. Find candidate pairs
    pairs = find_candidate_pairs(
        aligned,
        max_dt_seconds=30.0,
        zone_adjacency=zone_adjacency,
        stream_zones=stream_zones,
    )

    if not pairs:
        return CorrelationResult(
            correlations=[],
            meta={"num_candidate_pairs": 0, "skipped": "no candidate pairs found"},
        )

    # 6. Build prompt
    candidate_dicts = [_format_candidate_pair(p) for p in pairs]
    stream_summaries = _build_stream_summaries(per_stream_results, modes)

    prompt = correlation_prompt.build_prompt(
        zone_adjacency=zone_adjacency,
        candidate_pairs=candidate_dicts,
        stream_summaries=stream_summaries,
    )

    # 7. Call CR2 text-only
    messages = build_messages_text_only(prompt_text=prompt)
    resp = client.chat_completions(messages=messages)

    # 8. Parse output
    think, parsed, json_text = parse_model_output(resp.content_text)

    # 9. Write outputs if out_dir provided
    if out_dir:
        outp = Path(out_dir)
        _write_text(outp / "correlation.raw.txt", resp.content_text)
        if think is not None:
            _write_text(outp / "correlation.think.txt", think + "\n")
        _write_json(outp / "correlation.json", parsed)

    # 10. Build result
    correlations: List[dict] = []
    if isinstance(parsed, list):
        correlations = parsed
    elif isinstance(parsed, dict):
        correlations = parsed.get("correlations", [])

    return CorrelationResult(
        correlations=correlations,
        meta={
            "num_candidate_pairs": len(pairs),
            "num_correlations": len(correlations),
            "parsed": parsed,
        },
    )
