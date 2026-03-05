import os
import tempfile
import unittest

from src.media import file_to_data_uri_guarded


class TestMedia(unittest.TestCase):
    def test_file_to_data_uri_guarded_raises_when_over_limit(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            path = f.name
            f.truncate(2 * 1024 * 1024)  # 2MB
        try:
            with self.assertRaises(RuntimeError):
                file_to_data_uri_guarded(path, max_video_mb=1)
        finally:
            os.remove(path)

    def test_file_to_data_uri_guarded_allows_small_file(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            path = f.name
            f.write(b"\x00\x01\x02")
        try:
            uri = file_to_data_uri_guarded(path, max_video_mb=1)
            self.assertTrue(uri.startswith("data:video/mp4;base64,"))
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()

