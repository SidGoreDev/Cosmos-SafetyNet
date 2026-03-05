import json
import tempfile
import unittest
from pathlib import Path

from src.reporting import render_markdown_report


class TestReporting(unittest.TestCase):
    def test_report_includes_video_and_event(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            video = "clip.mp4"

            (d / f"{video}__forklift.json").write_text(
                json.dumps(
                    {
                        "overall_risk": "CRITICAL",
                        "summary": "Test",
                        "events": [
                            {
                                "start": "00:01.00",
                                "end": "00:02.00",
                                "hazard_type": "pedestrian_near_miss",
                                "severity": "high",
                                "what_happened": "Forklift passes close to pedestrian.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            md = render_markdown_report(results_dir=str(d))
            self.assertIn("Forklift Safety Demo Report", md)
            self.assertIn(video, md)
            self.assertIn("pedestrian_near_miss", md)


if __name__ == "__main__":
    unittest.main()

