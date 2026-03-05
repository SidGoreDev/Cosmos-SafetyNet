from __future__ import annotations

from typing import Optional

from .common import with_reasoning_suffix


def build_prompt(*, prior_camera_context: Optional[str] = None) -> str:
    prompt = """You are a warehouse safety auditor. Analyze this video for PPE (Personal Protective Equipment) compliance.

For each worker visible in the video:
1. Identify what safety equipment they are wearing (hard hat, hi-vis vest, safety glasses, steel-toe boots, gloves).
2. Identify what safety equipment they SHOULD be wearing based on the activities observed.
3. Flag any compliance gaps.

Return results as JSON:
{
  "workers": [
    {
      "worker_id": "Worker N",
      "observed_ppe": ["list of equipment"],
      "required_ppe": ["list based on activity"],
      "compliant": boolean,
      "violation_description": "string or null"
    }
  ],
  "overall_compliance": "COMPLIANT | PARTIAL | NON-COMPLIANT",
  "summary": "string"
}

If you cannot see any workers clearly, return:
- "workers": []
- "overall_compliance": "COMPLIANT"
- and set "summary" to "No workers visible."

Return ONLY valid JSON after the </think> tag. Do not use markdown fences."""
    if prior_camera_context:
        prompt = prompt.rstrip() + "\n\n" + prior_camera_context
    return with_reasoning_suffix(prompt)
