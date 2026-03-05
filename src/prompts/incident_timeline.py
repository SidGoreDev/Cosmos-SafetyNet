from __future__ import annotations

from typing import Optional

from .common import with_reasoning_suffix


def build_prompt(*, prior_camera_context: Optional[str] = None) -> str:
    prompt = """Analyze this warehouse video and generate a timestamped incident report of all safety-relevant events.

Safety-relevant events include:
- Near-misses (forklift near pedestrian, falling objects narrowly avoided)
- PPE violations (removal of equipment, entering zone without required gear)
- Improper material handling (overloaded pallets, unsafe stacking, dragging loads)
- Ergonomic risks (improper lifting posture, repetitive strain movements)
- Equipment misuse (speeding forklifts, blocked emergency exits)

Detail requirement (demo quality):
- Make each caption specific: who/what/where + why it is hazardous (2–3 sentences).
- Recommended actions should be operational and concrete (e.g., "stop forklift, sound horn, use a spotter, enforce pedestrian exclusion zone"), not generic platitudes.
- If a key detail is unclear, explicitly say "unclear" and base the event on observable cues.

Provide timestamps in mm:ss.ff format. Return as JSON (an array):
[
  {
    "start": "mm:ss.ff",
    "end": "mm:ss.ff",
    "caption": "string",
    "event_type": "near_miss | ppe_violation | improper_handling | ergonomic_risk | equipment_misuse",
    "severity": "low | medium | high | critical",
    "recommended_action": "string"
  }
]

If there are no safety-relevant events, return an empty array: [].

Return ONLY valid JSON after the </think> tag. Do not use markdown fences."""
    if prior_camera_context:
        prompt = prompt.rstrip() + "\n\n" + prior_camera_context
    return with_reasoning_suffix(prompt, max_sentences=6)
