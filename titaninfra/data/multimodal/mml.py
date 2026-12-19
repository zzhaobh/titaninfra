"""Parse image insertion points in interleaved MML documents."""

import re

_IMG_MARKER_RE = re.compile(r"\[IMG_(\d+)\]")


def parse_mml_text(mml_text: str) -> tuple[list[str], list[int]]:
    """Split [IMG_i] markers into text_segments and image_positions.

    Position p inserts before segment p; position N appends after the last
    segment. Empty fragments do not increment segment count, so adjacent
    markers can share a position and order stays nondecreasing.
    """
    parts = _IMG_MARKER_RE.split(mml_text)
    # Capturing split yields alternating text fragments and marker indices.
    text_segments: list[str] = []
    image_positions: list[int] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:  # Text fragment
            if part:  # Empty fragments produce no segment.
                text_segments.append(part)
        else:  # Marker position is the current segment count.
            image_positions.append(len(text_segments))
    return text_segments, image_positions
