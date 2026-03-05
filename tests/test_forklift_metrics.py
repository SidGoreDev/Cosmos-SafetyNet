import unittest

from src.evaluation.metrics import forklift_event_metrics, forklift_overall_risk_accuracy


class TestForkliftMetrics(unittest.TestCase):
    def test_overall_risk_accuracy(self) -> None:
        pred = {"overall_risk": "CRITICAL", "events": []}
        gt = {"overall_risk": "critical", "events": []}
        self.assertEqual(forklift_overall_risk_accuracy(pred, gt), 1.0)

    def test_event_metrics_perfect_match(self) -> None:
        pred = {
            "events": [
                {"start": "00:04.00", "end": "00:06.50", "hazard_type": "pedestrian_near_miss", "severity": "high"}
            ]
        }
        gt = {
            "events": [
                {"start": "00:04.50", "end": "00:06.00", "hazard_type": "pedestrian_near_miss", "severity": "high"}
            ]
        }
        m = forklift_event_metrics(pred, gt, tol_s=2.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)

    def test_event_metrics_mismatch(self) -> None:
        pred = {
            "events": [
                {"start": "00:01.00", "end": "00:02.00", "hazard_type": "blind_spot", "severity": "high"}
            ]
        }
        gt = {
            "events": [
                {"start": "00:01.00", "end": "00:02.00", "hazard_type": "pedestrian_near_miss", "severity": "high"}
            ]
        }
        m = forklift_event_metrics(pred, gt, tol_s=2.0)
        self.assertAlmostEqual(m["precision"], 0.0)
        self.assertAlmostEqual(m["recall"], 0.0)
        self.assertAlmostEqual(m["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()

