from __future__ import annotations

import copy
from typing import Dict, List

from src.parsing import parse_mmssff_to_seconds


def seconds_to_mmssff(s: float) -> str:
    """Convert seconds to mm:ss.ff format (2-digit centiseconds)."""
    if s < 0:
        s = 0.0
    total_seconds = int(s)
    centiseconds = round((s - total_seconds) * 100)
    if centiseconds >= 100:
        total_seconds += 1
        centiseconds = 0
    mm = total_seconds // 60
    ss = total_seconds % 60
    return f"{mm:02d}:{ss:02d}.{centiseconds:02d}"


def apply_time_offset(events: List[dict], offset_seconds: float) -> List[dict]:
    """Shift timeline event timestamps by a known per-camera offset.

    Each event dict is expected to have "start" and "end" fields in mm:ss.ff format.
    Returns new dicts with abs_start_s, abs_end_s floats and updated start/end strings.
    """
    result: List[dict] = []
    for ev in events:
        new_ev = copy.deepcopy(ev)
        start_str = ev.get("start")
        end_str = ev.get("end")
        if start_str is not None:
            abs_start = parse_mmssff_to_seconds(start_str) + offset_seconds
            new_ev["abs_start_s"] = abs_start
            new_ev["start"] = seconds_to_mmssff(abs_start)
        if end_str is not None:
            abs_end = parse_mmssff_to_seconds(end_str) + offset_seconds
            new_ev["abs_end_s"] = abs_end
            new_ev["end"] = seconds_to_mmssff(abs_end)
        result.append(new_ev)
    return result


def align_streams(per_stream: Dict[str, List[dict]], offsets: Dict[str, float]) -> Dict[str, List[dict]]:
    aligned: Dict[str, List[dict]] = {}
    for sid, events in per_stream.items():
        aligned[sid] = apply_time_offset(events, offsets.get(sid, 0.0))
    return aligned
