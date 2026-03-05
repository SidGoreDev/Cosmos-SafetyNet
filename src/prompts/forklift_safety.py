from __future__ import annotations

from typing import Optional

from .common import with_reasoning_suffix


def build_prompt(*, prior_camera_context: Optional[str] = None) -> str:
    prompt = """You are an expert industrial safety inspector specializing in forklift operations.

Analyze this video for forklift stability/tipping risk and pedestrian near-miss hazards. Focus on what physically happens and why it is risky.

Detail requirement (demo quality):
- Be concrete and situation-specific. Describe relative positions (in front/behind/alongside), direction of travel, visibility/occlusions, any warnings (horn/lights/spotter), and how the interaction resolves (stop, brake, evasive move).
- Keep each string compact but explanatory (2–3 sentences when needed). Prefer observable cues over generic statements.
- The top-level summary should be 2–4 sentences: what happened + why it's risky + the most important operational fix.
- Do not duplicate content across fields:
  - `what_happened`: observable actions only (max 3 sentences; no recommendations).
  - `why_it_was_risky`: causal mechanism only (max 2 sentences; no recommendations).
  - `recommended_action`: fixes only (max 3 short sentences; do not re-describe the scene).

Use ONLY these hazard_type labels:
- pedestrian_near_miss: A pedestrian enters or remains in the forklift's path/operating envelope with insufficient separation distance or reaction time.
- blind_spot: The operator's line-of-sight is obstructed (load, mast, racks, corners) and travel continues without adequate mitigation (spotter, horn, slow speed).
- right_of_way: The forklift fails to yield / a pedestrian fails to yield in a marked or implied shared zone, creating conflict.
- unsafe_reversing: Forklift reverses into/through a shared area without clear rear visibility or a spotter.
- excessive_speed: Forklift speed appears too high for visibility, proximity to pedestrians, or turning radius.
- unstable_load: Load is raised too high, unbalanced, shifting, unsecured, or otherwise unstable during travel/handling.
- tip_over_risk: Forklift reaches/approaches a stability limit (e.g., forward or lateral tipping), wheels lift, or the truck pitches due to load/geometry/acceleration.
- other: Safety-relevant hazard that does not fit the above; describe clearly.

Negative constraints:
- Do NOT guess exact speeds, weights, or manufacturer specs; use qualitative estimates (e.g., "fast for the space").
- Do NOT invent signage, rules, or PPE that is not visible.
- If a detail is unclear, say it is unclear and base your assessment on observable cues.
- Only use `tip_over_risk` when there is clear visual evidence (e.g., wheels lifting, the truck leaning significantly, sudden pitching, or an actual tip/load drop). If unsure, do NOT include `tip_over_risk`.

Near-miss sensitivity (to avoid false "all clear" outputs):
- If a moving forklift and a pedestrian are in the same aisle/lane/operating area within this short clip, include at least one event (even if you rate it low severity).
- If a pedestrian is visible in the same camera view while the forklift is moving, assume a shared risk zone unless there is a clearly visible physical separation (e.g., fence/wall/guardrail or a protected walkway). In ambiguous cases, include a low-severity event and note what is unclear.
- If a pedestrian crosses directly in front of or behind a moving forklift with limited time/distance to react, classify as `pedestrian_near_miss` with severity `high` or `critical`.
- If visibility is obstructed by the mast/load/racks and travel continues, classify as `blind_spot` (and also add `pedestrian_near_miss` if the pedestrian enters the conflict zone).

Severity guidance (use consistently):
- low: clear separation; no realistic collision/tip risk.
- medium: shared zone or proximity, but ample separation and slow/controlled motion.
- high: close pass, pedestrian enters forklift path, or limited reaction time/distance.
- critical: actual contact, pedestrian forced into evasive action to avoid impact, or a real tip/load drop.

Overall risk mapping:
- CRITICAL if any event is `high` or `critical`
- WARNING if any event is `medium`
- SAFE if `events` is empty
- Do NOT return SAFE if a pedestrian is visible at any time while the forklift is moving; in that case include at least one event (even if low severity).

Return JSON with this exact structure:
{
  "overall_risk": "SAFE | WARNING | CRITICAL",
  "summary": "string",
  "events": [
    {
      "start": "mm:ss.ff",
      "end": "mm:ss.ff",
      "hazard_type": "pedestrian_near_miss | blind_spot | right_of_way | unsafe_reversing | excessive_speed | unstable_load | tip_over_risk | other",
      "severity": "low | medium | high | critical",
      "actors": ["string"],
      "what_happened": "string",
      "why_it_was_risky": "string",
      "recommended_action": "string"
    }
  ]
}

Guidance:
- Prefer fewer, higher-signal events over many micro-events.
- Timestamps must be in mm:ss.ff (e.g., 00:04.50).
- If there are no safety-relevant hazards, return overall_risk SAFE and events [].
- Every event object MUST include ALL keys shown in the schema (including `recommended_action`).
- Use stable actor labels in `actors` (e.g., "forklift", "forklift_operator", "pedestrian_1", "spotter") rather than vague terms like "someone".

Return ONLY valid JSON after the </think> tag. Do not use markdown fences."""

    if prior_camera_context:
        prompt = prompt.rstrip() + "\n\n" + prior_camera_context

    # Forklift mode is our "proof of comprehension" demo; allow a slightly longer think trace.
    return with_reasoning_suffix(prompt, max_sentences=12)
