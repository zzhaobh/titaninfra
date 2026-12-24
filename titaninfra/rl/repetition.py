"""Identify terminal vLLM responses for the configured repetition detector."""

import titaninfra.config.repetition as repetition


def valid_finish(finish: str, stop: int | str | None, detector: repetition.RepetitionDetectionConfig | None) -> bool:
    """Only the exact vLLM detector pair can identify a repetition stop."""
    if finish == "repetition" or stop == "repetition_detected":
        return detector is not None and (finish, stop) == ("repetition", "repetition_detected")
    return finish in ("stop", "length")
