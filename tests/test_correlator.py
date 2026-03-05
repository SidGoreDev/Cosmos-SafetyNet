import unittest

from src.correlation.correlator import CorrelationResult, correlate
from src.correlation.stream_registry import StreamRegistry


class TestCorrelator(unittest.TestCase):
    def test_empty_input(self) -> None:
        registry = StreamRegistry.from_json({"streams": [], "facility_layout": {"zone_adjacency": {}}})
        result = correlate(
            client=None,
            registry=registry,
            per_stream_results={},
            modes=["timeline"],
        )
        self.assertIsInstance(result, CorrelationResult)
        self.assertEqual(result.correlations, [])

    def test_no_timeline_events_returns_empty(self) -> None:
        reg_data = {
            "streams": [
                {"stream_id": "cam1", "zone": "zone_a", "video_path": "x.mp4"},
                {"stream_id": "cam2", "zone": "zone_b", "video_path": "y.mp4"},
            ],
            "facility_layout": {"zone_adjacency": {"zone_a": ["zone_b"]}}
        }
        registry = StreamRegistry.from_json(reg_data)
        # Per-stream results have no timeline events (empty lists)
        per_stream = {
            "cam1": {"timeline": []},
            "cam2": {"timeline": []},
        }
        result = correlate(
            client=None,
            registry=registry,
            per_stream_results=per_stream,
            modes=["timeline"],
        )
        self.assertEqual(result.correlations, [])


if __name__ == "__main__":
    unittest.main()
