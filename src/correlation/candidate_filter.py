from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .facility_layout import are_zones_adjacent


def candidate_pairs(
    per_stream_events: Dict[str, List[dict]],
    *,
    max_dt_seconds: float = 30.0,
    zone_adjacency: Optional[Dict[str, List[str]]] = None,
    stream_zones: Optional[Dict[str, str]] = None,
) -> List[Tuple[Tuple[str, dict], Tuple[str, dict]]]:
    """Produce candidate cross-stream event pairs filtered by time window and zone adjacency."""
    sids = sorted(per_stream_events.keys())
    pairs: List[Tuple[Tuple[str, dict], Tuple[str, dict]]] = []

    use_zones = zone_adjacency is not None and stream_zones is not None

    for i in range(len(sids)):
        sid_a = sids[i]
        # Zone filter: skip stream pair if zones are not adjacent
        if use_zones:
            zone_a = stream_zones.get(sid_a, "unknown")  # type: ignore[union-attr]

        for j in range(i + 1, len(sids)):
            sid_b = sids[j]

            if use_zones:
                zone_b = stream_zones.get(sid_b, "unknown")  # type: ignore[union-attr]
                if not are_zones_adjacent(zone_adjacency, zone_a, zone_b):  # type: ignore[arg-type]
                    continue

            for e1 in per_stream_events[sid_a]:
                abs1 = e1.get("abs_start_s")
                if abs1 is None:
                    continue
                for e2 in per_stream_events[sid_b]:
                    abs2 = e2.get("abs_start_s")
                    if abs2 is None:
                        continue
                    if abs(abs1 - abs2) <= max_dt_seconds:
                        pairs.append(((sid_a, e1), (sid_b, e2)))

    return pairs
