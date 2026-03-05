import unittest

from src.correlation.temporal_align import apply_time_offset, seconds_to_mmssff, align_streams


class TestTemporalAlign(unittest.TestCase):
    def test_seconds_to_mmssff_basic(self) -> None:
        self.assertEqual(seconds_to_mmssff(62.5), "01:02.50")

    def test_seconds_to_mmssff_zero(self) -> None:
        self.assertEqual(seconds_to_mmssff(0.0), "00:00.00")

    def test_seconds_to_mmssff_large(self) -> None:
        # 5 minutes 30.25 seconds
        self.assertEqual(seconds_to_mmssff(330.25), "05:30.25")

    def test_apply_time_offset_adds_fields(self) -> None:
        events = [{"start": "00:10.00", "end": "00:15.00", "caption": "test"}]
        result = apply_time_offset(events, 5.0)
        self.assertEqual(len(result), 1)
        self.assertIn("abs_start_s", result[0])
        self.assertIn("abs_end_s", result[0])
        self.assertAlmostEqual(result[0]["abs_start_s"], 15.0)
        self.assertAlmostEqual(result[0]["abs_end_s"], 20.0)

    def test_apply_time_offset_zero(self) -> None:
        events = [{"start": "01:00.00", "end": "01:05.00", "caption": "test"}]
        result = apply_time_offset(events, 0.0)
        self.assertAlmostEqual(result[0]["abs_start_s"], 60.0)
        self.assertAlmostEqual(result[0]["abs_end_s"], 65.0)

    def test_apply_time_offset_does_not_mutate(self) -> None:
        events = [{"start": "00:10.00", "end": "00:15.00"}]
        _ = apply_time_offset(events, 5.0)
        self.assertNotIn("abs_start_s", events[0])

    def test_align_streams(self) -> None:
        per_stream = {
            "cam1": [{"start": "00:05.00", "end": "00:10.00"}],
            "cam2": [{"start": "00:03.00", "end": "00:08.00"}],
        }
        offsets = {"cam1": 0.0, "cam2": 2.0}
        aligned = align_streams(per_stream, offsets)
        self.assertAlmostEqual(aligned["cam1"][0]["abs_start_s"], 5.0)
        self.assertAlmostEqual(aligned["cam2"][0]["abs_start_s"], 5.0)  # 3 + 2 offset


if __name__ == "__main__":
    unittest.main()
