import json
import tempfile
import unittest
from pathlib import Path

from src.visualization.ops_center import (
    collect_results_for_dashboard,
    discover_videos_for_dashboard,
    render_ops_center_dashboard_html,
)


class TestOpsCenterDashboard(unittest.TestCase):
    def test_collect_results_raises_when_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError):
                collect_results_for_dashboard(results_dir=td)

    def test_render_html_embeds_clip_and_escapes_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            clip = "clip.mp4"

            (d / f"{clip}__forklift.json").write_text(
                json.dumps(
                    {
                        "overall_risk": "CRITICAL",
                        "summary": "Test clip",
                        "events": [
                            {
                                "start": "00:01.00",
                                "end": "00:02.00",
                                "hazard_type": "pedestrian_near_miss",
                                "severity": "high",
                                "actors": ["Worker 1", "Forklift 1"],
                                "what_happened": "Forklift passes close to pedestrian.",
                                "why_it_was_risky": "Limited reaction time.",
                                "recommended_action": "Slow down and use horn.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (d / f"{clip}__forklift.think.txt").write_text(
                "Reasoning...\n</script><h1>pwn</h1>\nMore.",
                encoding="utf-8",
            )

            blob = collect_results_for_dashboard(results_dir=str(d))
            self.assertEqual(blob["meta"]["num_clips"], 1)
            self.assertEqual(blob["clips"][0]["clip"], clip)
            self.assertIn("forklift", blob["clips"][0]["modes"])

            html = render_ops_center_dashboard_html(results_dir=str(d))
            self.assertIn("<!doctype html>", html.lower())
            self.assertIn(clip, html)
            self.assertIn("\\u003c/script>", html)
            self.assertNotIn("</script><h1>pwn</h1>", html)

    def test_dashboard_can_be_driven_by_videos_dir_and_filters_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td_out, tempfile.TemporaryDirectory() as td_vid:
            out_dir = Path(td_out)
            vid_dir = Path(td_vid)

            (vid_dir / "clip.mp4").write_bytes(b"0")
            (vid_dir / "empty.mp4").write_bytes(b"0")

            (out_dir / "clip.mp4__forklift.json").write_text(json.dumps({"overall_risk": "SAFE"}), encoding="utf-8")
            (out_dir / "other.mp4__forklift.json").write_text(json.dumps({"overall_risk": "CRITICAL"}), encoding="utf-8")

            html = render_ops_center_dashboard_html(results_dir=str(out_dir), videos_dir=str(vid_dir))
            self.assertIn("clip.mp4", html)
            self.assertIn("empty.mp4", html)
            self.assertNotIn("other.mp4", html)

    def test_discover_videos_rejects_duplicate_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a").mkdir(parents=True, exist_ok=True)
            (root / "b").mkdir(parents=True, exist_ok=True)
            (root / "a" / "dup.mp4").write_bytes(b"0")
            (root / "b" / "dup.mp4").write_bytes(b"0")
            with self.assertRaises(RuntimeError):
                discover_videos_for_dashboard(videos_dir=str(root))

    def test_dashboard_matches_vid_prefix_videos_to_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td_out, tempfile.TemporaryDirectory() as td_vid:
            out_dir = Path(td_out)
            vid_dir = Path(td_vid)

            (vid_dir / "VID1 clip.mp4").write_bytes(b"0")
            (out_dir / "clip.mp4__forklift.json").write_text(json.dumps({"overall_risk": "SAFE"}), encoding="utf-8")

            html = render_ops_center_dashboard_html(results_dir=str(out_dir), videos_dir=str(vid_dir))
            self.assertIn("VID1 clip.mp4", html)
            self.assertIn("clip.mp4__forklift.json", html)


if __name__ == "__main__":
    unittest.main()
