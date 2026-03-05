from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path


DEFAULT_MAX_VIDEO_MB = 25


def _get_int_env(name: str) -> int | None:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return None
    try:
        return int(v)
    except ValueError as e:
        raise RuntimeError(f"Invalid {name}={v!r}; expected an integer.") from e


def max_video_mb_from_env(*, default: int = DEFAULT_MAX_VIDEO_MB) -> int:
    v = _get_int_env("NEBIUS_VLLM_MAX_VIDEO_MB")
    if v is None:
        return default
    if v <= 0:
        raise RuntimeError(f"NEBIUS_VLLM_MAX_VIDEO_MB must be > 0; got {v}.")
    return v


def file_to_data_uri(path: str) -> str:
    p = Path(path)
    data = p.read_bytes()
    mime, _ = mimetypes.guess_type(p.name)
    if mime is None:
        # vLLM accepts data URIs; default to mp4 since that's our expected format.
        mime = "video/mp4"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def file_to_data_uri_guarded(path: str, *, max_video_mb: int | None = None) -> str:
    """
    Convert a local video file to a base64 data: URI, with a size guard.

    vLLM deployments often have practical request size limits. By default we refuse to
    embed very large videos and instead require clipping/excerpts.

    Override via:
      - env `NEBIUS_VLLM_MAX_VIDEO_MB`
      - or the `max_video_mb` argument
    """
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"Video path not found: {path}")

    limit_mb = max_video_mb if max_video_mb is not None else max_video_mb_from_env()
    limit_bytes = int(limit_mb) * 1024 * 1024
    size_bytes = p.stat().st_size
    if size_bytes > limit_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise RuntimeError(
            f"Video too large to embed ({size_mb:.1f}MB > {limit_mb}MB): {path}\n"
            "Clip it first (example):\n"
            "  ffmpeg -ss 00:00:10 -t 00:00:30 -i input.mp4 -c copy clipped.mp4\n"
            "Or override with NEBIUS_VLLM_MAX_VIDEO_MB."
        )

    return file_to_data_uri(path)


def is_probably_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://") or s.startswith("data:")


def video_arg_to_video_url(video: str, *, embed: bool) -> str:
    """
    Convert a CLI `--video` argument into a `video_url` payload.

    If `embed=False` and `video` is a local path, return a placeholder data URI
    to avoid dumping multi-MB base64 into terminals/logs.
    """
    if is_probably_url(video):
        return video
    if embed:
        return file_to_data_uri(video)
    return "data:video/mp4;base64,<omitted>"
