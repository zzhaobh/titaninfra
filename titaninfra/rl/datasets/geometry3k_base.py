"""Serve the original question and image from the ordered Geometry3K training split."""

from collections.abc import Iterator
from dataclasses import replace

from titaninfra.rl.datasets import geometry3k
from titaninfra.rl.types import Sample


def tasks(*, path: str, split: str, train_ids: list[str] | tuple[str, ...]) -> Iterator[Sample]:
    """Use the pinned split reader and undo only its appended instruction."""
    if split != "train" or not train_ids:
        raise ValueError("Base image GRPO requires a nonempty training selection")
    for sample in geometry3k.split_tasks(path=path, split=split, train_ids=train_ids):
        (user,) = sample.messages
        blocks = list(user["blocks"])
        if (
            user["role"] != "user"
            or not blocks
            or blocks[-1]["type"] != "text"
            or not blocks[-1]["text"].endswith(geometry3k._INSTRUCTION)
            or sum(block["type"] == "image" for block in blocks) != 1
        ):
            raise ValueError(f"{sample.sample_id}: invalid Geometry3K source message")
        after = blocks.pop()["text"].removesuffix(geometry3k._INSTRUCTION)
        if after:
            blocks.append({"type": "text", "text": after})
        yield replace(sample, messages=({**user, "blocks": blocks},))
