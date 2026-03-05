import unittest

from src.correlation.candidate_filter import candidate_pairs


class TestCandidateFilter(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = candidate_pairs({})
        self.assertEqual(result, [])

    def test_single_stream_no_pairs(self) -> None:
        result = candidate_pairs({"cam1": [{"abs_start_s": 5.0}]})
        self.assertEqual(result, [])

    def test_time_window_filtering(self) -> None:
        events = {
            "cam1": [{"abs_start_s": 10.0, "caption": "e1"}],
            "cam2": [
                {"abs_start_s": 15.0, "caption": "close"},
                {"abs_start_s": 100.0, "caption": "far"},
            ],
        }
        result = candidate_pairs(events, max_dt_seconds=30.0)
        # Should include (cam1/e1, cam2/close) but NOT (cam1/e1, cam2/far)
        self.assertEqual(len(result), 1)

    def test_zone_adjacency_filtering(self) -> None:
        events = {
            "cam1": [{"abs_start_s": 10.0}],
            "cam2": [{"abs_start_s": 12.0}],
            "cam3": [{"abs_start_s": 11.0}],
        }
        zone_adj = {"zone_a": ["zone_b"]}
        stream_zones = {"cam1": "zone_a", "cam2": "zone_b", "cam3": "zone_c"}
        result = candidate_pairs(
            events, max_dt_seconds=30.0,
            zone_adjacency=zone_adj, stream_zones=stream_zones
        )
        # cam1(zone_a) adjacent to cam2(zone_b) -> paired
        # cam1(zone_a) NOT adjacent to cam3(zone_c) -> not paired
        # cam2(zone_b) NOT adjacent to cam3(zone_c) -> not paired
        self.assertEqual(len(result), 1)

    def test_events_without_abs_start_s_skipped(self) -> None:
        events = {
            "cam1": [{"caption": "no abs field"}],
            "cam2": [{"abs_start_s": 10.0}],
        }
        result = candidate_pairs(events, max_dt_seconds=30.0)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
