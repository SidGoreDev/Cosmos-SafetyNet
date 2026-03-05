from __future__ import annotations

from typing import Any, Iterable

from .parsing import parse_mmssff_to_seconds


_FORKLIFT_HAZARD_TYPES = {
    "pedestrian_near_miss",
    "blind_spot",
    "right_of_way",
    "unsafe_reversing",
    "excessive_speed",
    "unstable_load",
    "tip_over_risk",
    "other",
}

_SEVERITIES = {"low", "medium", "high", "critical"}

_TIMELINE_EVENT_TYPES = {
    "near_miss",
    "ppe_violation",
    "improper_handling",
    "ergonomic_risk",
    "equipment_misuse",
}


def _require_dict(obj: Any, *, ctx: str) -> dict:
    if not isinstance(obj, dict):
        raise ValueError(f"{ctx}: expected object/dict, got {type(obj).__name__}")
    return obj


def _require_list(obj: Any, *, ctx: str) -> list:
    if not isinstance(obj, list):
        raise ValueError(f"{ctx}: expected array/list, got {type(obj).__name__}")
    return obj


def _require_str(obj: Any, *, ctx: str) -> str:
    if not isinstance(obj, str) or obj.strip() == "":
        raise ValueError(f"{ctx}: expected non-empty string")
    return obj


def _require_one_of(value: str, *, allowed: Iterable[str], ctx: str) -> None:
    v = value.strip()
    if v not in allowed:
        allowed_s = ", ".join(sorted(allowed))
        raise ValueError(f"{ctx}: unexpected value {value!r}; allowed: {allowed_s}")


def validate_mode_output(*, mode: str, parsed: Any) -> None:
    if mode == "forklift":
        validate_forklift_output(parsed)
    if mode == "timeline":
        validate_timeline_output(parsed)


def validate_forklift_output(parsed: Any) -> None:
    d = _require_dict(parsed, ctx="forklift")

    overall_risk = _require_str(d.get("overall_risk"), ctx="forklift.overall_risk").upper()
    if overall_risk not in ("SAFE", "WARNING", "CRITICAL"):
        raise ValueError(f"forklift.overall_risk: unexpected value {overall_risk!r}")

    _require_str(d.get("summary"), ctx="forklift.summary")

    events = _require_list(d.get("events"), ctx="forklift.events")
    required_event_keys = {
        "start",
        "end",
        "hazard_type",
        "severity",
        "actors",
        "what_happened",
        "why_it_was_risky",
        "recommended_action",
    }

    for i, ev in enumerate(events):
        e = _require_dict(ev, ctx=f"forklift.events[{i}]")
        missing = sorted(k for k in required_event_keys if k not in e)
        if missing:
            raise ValueError(f"forklift.events[{i}]: missing keys: {', '.join(missing)}")

        start = _require_str(e.get("start"), ctx=f"forklift.events[{i}].start")
        end = _require_str(e.get("end"), ctx=f"forklift.events[{i}].end")
        # Validate timestamp format early for stable eval and report rendering.
        parse_mmssff_to_seconds(start)
        parse_mmssff_to_seconds(end)

        hazard_type = _require_str(e.get("hazard_type"), ctx=f"forklift.events[{i}].hazard_type")
        _require_one_of(hazard_type, allowed=_FORKLIFT_HAZARD_TYPES, ctx=f"forklift.events[{i}].hazard_type")

        severity = _require_str(e.get("severity"), ctx=f"forklift.events[{i}].severity")
        _require_one_of(severity, allowed=_SEVERITIES, ctx=f"forklift.events[{i}].severity")

        actors = _require_list(e.get("actors"), ctx=f"forklift.events[{i}].actors")
        for j, a in enumerate(actors):
            _require_str(a, ctx=f"forklift.events[{i}].actors[{j}]")

        _require_str(e.get("what_happened"), ctx=f"forklift.events[{i}].what_happened")
        _require_str(e.get("why_it_was_risky"), ctx=f"forklift.events[{i}].why_it_was_risky")
        _require_str(e.get("recommended_action"), ctx=f"forklift.events[{i}].recommended_action")


def validate_timeline_output(parsed: Any) -> None:
    items = _require_list(parsed, ctx="timeline")

    required_keys = {
        "start",
        "end",
        "caption",
        "event_type",
        "severity",
        "recommended_action",
    }

    for i, ev in enumerate(items):
        e = _require_dict(ev, ctx=f"timeline[{i}]")
        missing = sorted(k for k in required_keys if k not in e)
        if missing:
            raise ValueError(f"timeline[{i}]: missing keys: {', '.join(missing)}")

        start = _require_str(e.get("start"), ctx=f"timeline[{i}].start")
        end = _require_str(e.get("end"), ctx=f"timeline[{i}].end")
        parse_mmssff_to_seconds(start)
        parse_mmssff_to_seconds(end)

        _require_str(e.get("caption"), ctx=f"timeline[{i}].caption")
        event_type = _require_str(e.get("event_type"), ctx=f"timeline[{i}].event_type")
        _require_one_of(event_type, allowed=_TIMELINE_EVENT_TYPES, ctx=f"timeline[{i}].event_type")

        severity = _require_str(e.get("severity"), ctx=f"timeline[{i}].severity")
        _require_one_of(severity, allowed=_SEVERITIES, ctx=f"timeline[{i}].severity")
        _require_str(e.get("recommended_action"), ctx=f"timeline[{i}].recommended_action")
