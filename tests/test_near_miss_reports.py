import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.cli import main


class TestNearMissReports(unittest.TestCase):
    def test_near_miss_generates_per_clip_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            results_dir = Path(td) / "results"
            out_dir = Path(td) / "out"
            results_dir.mkdir(parents=True, exist_ok=True)

            passing_clip = "clip_pass.mp4"
            failing_clip = "clip_fail.mp4"

            (results_dir / f"{passing_clip}__forklift.json").write_text(
                json.dumps(
                    {
                        "overall_risk": "CRITICAL",
                        "summary": "A pedestrian enters the forklift path.",
                        "events": [
                            {
                                "start": "00:01.00",
                                "end": "00:02.00",
                                "hazard_type": "pedestrian_near_miss",
                                "severity": "high",
                                "actors": ["forklift", "pedestrian_1"],
                                "what_happened": "Forklift passes close to the pedestrian. The pedestrian stops abruptly.",
                                "why_it_was_risky": "Insufficient reaction time. Collision risk is high.",
                                "recommended_action": "Stop the forklift and establish a pedestrian exclusion zone. Use a spotter.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (results_dir / f"{passing_clip}__timeline.json").write_text(
                json.dumps(
                    [
                        {
                            "start": "00:01.00",
                            "end": "00:02.00",
                            "caption": "Pedestrian steps into forklift travel lane.",
                            "event_type": "near_miss",
                            "severity": "high",
                            "recommended_action": "Separate pedestrians from forklifts.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            (results_dir / f"{failing_clip}__forklift.json").write_text(
                json.dumps({"overall_risk": "SAFE", "summary": "No issues.", "events": []}),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(
                    [
                        "near-miss",
                        "--results",
                        str(results_dir),
                        "--out-dir",
                        str(out_dir),
                        "--min-passed",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)

            report_path = out_dir / f"{passing_clip}__near_miss_report.md"
            self.assertTrue(report_path.exists())
            self.assertFalse((out_dir / f"{failing_clip}__near_miss_report.md").exists())

            md = report_path.read_text(encoding="utf-8")
            self.assertIn("Forklift Near-Miss Report", md)
            self.assertIn(passing_clip, md)
            self.assertIn("pedestrian_near_miss", md)
            self.assertIn("Recommended action", md)

            manifest_path = out_dir / "near_miss_manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["num_total"], 2)
            self.assertEqual(manifest["num_passed"], 1)

    def test_near_miss_requires_min_passed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            results_dir = Path(td) / "results"
            out_dir = Path(td) / "out"
            results_dir.mkdir(parents=True, exist_ok=True)

            clip = "clip_fail.mp4"
            (results_dir / f"{clip}__forklift.json").write_text(
                json.dumps({"overall_risk": "SAFE", "summary": "No issues.", "events": []}),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with self.assertRaises(RuntimeError):
                with contextlib.redirect_stdout(buf):
                    main(["near-miss", "--results", str(results_dir), "--out-dir", str(out_dir), "--min-passed", "1"])


if __name__ == "__main__":
    unittest.main()
