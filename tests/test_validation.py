import unittest

from src.validation import validate_mode_output


class TestValidation(unittest.TestCase):
    def test_forklift_valid_output(self) -> None:
        parsed = {
            "overall_risk": "WARNING",
            "summary": "x",
            "events": [
                {
                    "start": "00:01.00",
                    "end": "00:02.00",
                    "hazard_type": "pedestrian_near_miss",
                    "severity": "high",
                    "actors": ["forklift", "pedestrian_1"],
                    "what_happened": "x",
                    "why_it_was_risky": "x",
                    "recommended_action": "x",
                }
            ],
        }
        validate_mode_output(mode="forklift", parsed=parsed)

    def test_forklift_missing_required_key_raises(self) -> None:
        parsed = {
            "overall_risk": "WARNING",
            "summary": "x",
            "events": [
                {
                    "start": "00:01.00",
                    "end": "00:02.00",
                    "hazard_type": "pedestrian_near_miss",
                    "severity": "high",
                    "actors": ["forklift"],
                    "what_happened": "x",
                    "why_it_was_risky": "x",
                    # missing recommended_action
                }
            ],
        }
        with self.assertRaises(ValueError):
            validate_mode_output(mode="forklift", parsed=parsed)


if __name__ == "__main__":
    unittest.main()

