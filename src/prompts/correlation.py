from __future__ import annotations

import json

from .common import with_reasoning_suffix


def build_prompt(
    *,
    zone_adjacency: dict,
    candidate_pairs: list[dict],
    stream_summaries: dict[str, str],
) -> str:
    prompt = f"""You are a cross-camera correlation analyst for a warehouse facility.

You have access to analysis results from multiple camera streams covering the same time window.
Your job is to identify causal relationships, movement patterns, and correlated events across cameras.

ZONE ADJACENCY MAP:
{json.dumps(zone_adjacency, ensure_ascii=False, indent=2)}

PER-STREAM SUMMARIES:
{json.dumps(stream_summaries, ensure_ascii=False, indent=2)}

CANDIDATE EVENT PAIRS (flagged for potential correlation):
{json.dumps(candidate_pairs, ensure_ascii=False, indent=2)}

Analyze the data above and:
1. Determine which candidate event pairs are genuinely correlated (same person, same vehicle, cause-and-effect, or temporal coincidence).
2. Identify movement patterns or hotspots — zones where multiple cameras flag activity.
3. Generate a unified narrative timeline that weaves together events from all cameras.
4. Assess the overall threat level for the facility during this time window.

Return results as JSON:
{{
  "correlations": [
    {{
      "stream_a": "string",
      "stream_b": "string",
      "event_a": "string",
      "event_b": "string",
      "relationship": "string describing the causal or temporal link",
      "confidence": "high | medium | low"
    }}
  ],
  "hotspots": [
    {{
      "zone": "string",
      "description": "string",
      "severity": "low | medium | high | critical"
    }}
  ],
  "narrative": "A coherent multi-camera narrative timeline as a single string.",
  "overall_threat_level": "CLEAR | ELEVATED | CRITICAL"
}}

If no meaningful correlations exist, return empty arrays for "correlations" and "hotspots",
provide a brief narrative stating no cross-camera patterns were detected,
and set "overall_threat_level" to "CLEAR".

Return ONLY valid JSON after the </think> tag. Do not use markdown fences."""
    return with_reasoning_suffix(prompt)
