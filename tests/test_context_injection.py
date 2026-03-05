import unittest

from src.prompts import load_physics, ppe_safety, security_access, incident_timeline
from src.prompts.common import format_camera_context


class TestContextInjection(unittest.TestCase):
    def test_no_arg_calls_unchanged(self) -> None:
        """Regression: calling build_prompt() with no args still works."""
        for mod in [load_physics, ppe_safety, security_access, incident_timeline]:
            prompt = mod.build_prompt()
            self.assertIn("</think>", prompt)
            # Should NOT contain cross-camera text when no context given
            self.assertNotIn("CROSS-CAMERA INTELLIGENCE", prompt)

    def test_with_context_includes_intelligence(self) -> None:
        """When prior_camera_context is provided, it appears in the prompt."""
        ctx = format_camera_context([
            {"stream_id": "bus_G340", "mode": "security", "severity": "high", "summary": "Unidentified person near dock"}
        ])
        self.assertIn("CROSS-CAMERA INTELLIGENCE", ctx)
        self.assertIn("bus_G340", ctx)

        for mod in [load_physics, ppe_safety, security_access, incident_timeline]:
            prompt = mod.build_prompt(prior_camera_context=ctx)
            self.assertIn("CROSS-CAMERA INTELLIGENCE", prompt)
            self.assertIn("bus_G340", prompt)
            # Reasoning suffix should still be at the end
            self.assertIn("</think>", prompt)

    def test_empty_events_returns_empty(self) -> None:
        """format_camera_context with empty list returns empty string."""
        self.assertEqual(format_camera_context([]), "")

    def test_none_context_same_as_no_arg(self) -> None:
        """Passing prior_camera_context=None gives same result as no arg."""
        for mod in [load_physics, ppe_safety, security_access, incident_timeline]:
            p1 = mod.build_prompt()
            p2 = mod.build_prompt(prior_camera_context=None)
            self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
