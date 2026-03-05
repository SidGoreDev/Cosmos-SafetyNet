from __future__ import annotations

def reasoning_suffix(*, max_sentences: int = 3) -> str:
    if max_sentences < 1:
        raise ValueError(f"max_sentences must be >= 1; got {max_sentences}")

    return f"""Answer the question using the following format:

<think>
Briefly explain your reasoning (max {max_sentences} sentences).
</think>

Write your final answer immediately after the </think> tag.
"""


REASONING_SUFFIX = reasoning_suffix(max_sentences=3)


def with_reasoning_suffix(prompt: str, *, max_sentences: int = 3) -> str:
    prompt = prompt.rstrip() + "\n\n" + reasoning_suffix(max_sentences=max_sentences)
    return prompt


def format_camera_context(flagged_events: list[dict]) -> str:
    """Format flagged events from other cameras into a cross-camera context block.

    Each event dict should have keys: stream_id, mode, event_type, severity, summary.
    Returns empty string if no events are provided.
    """
    if not flagged_events:
        return ""

    lines: list[str] = []
    for evt in flagged_events:
        stream = evt.get("stream_id", "UNKNOWN")
        mode = evt.get("mode", "unknown")
        event_type = evt.get("event_type", "EVENT")
        severity = evt.get("severity", "unknown")
        summary = evt.get("summary", "No details")
        lines.append(f"[{stream} / {mode}] {event_type.upper()} ({severity}): {summary}")

    body = "\n".join(lines)
    return (
        "--- CROSS-CAMERA INTELLIGENCE ---\n"
        "The following alerts have been flagged by other cameras in this facility:\n"
        "\n"
        f"{body}\n"
        "\n"
        "Use this context to inform your analysis. "
        "If you observe related activity, note the cross-camera correlation.\n"
        "--- END CROSS-CAMERA INTELLIGENCE ---"
    )
