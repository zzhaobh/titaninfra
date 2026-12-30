"""Shared two-turn GRPO draw for the image tool and Lance round-trip checks."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path

from tests.rl.test_vlm_rl import Tokenizer
from titaninfra.config import GRPOConfig, MessageEnvironmentConfig
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.gym.image_harness import ImageToolEnv, image_tool_dataset
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.training import TrainingSample, rollout_to_training_sample
from titaninfra.rl.types import Completion, RolloutGroup

LEFT = '{"name":"left","arguments":{}}'
RIGHT = '{"name":"right","arguments":{}}'
VERSION = 3


def environment_config() -> MessageEnvironmentConfig:
    return MessageEnvironmentConfig(
        dataset="titaninfra.rl.gym.image_harness:image_tool_dataset",
        factory="titaninfra.rl.gym.image_harness:ImageToolEnv",
        max_turns=2,
        max_context_tokens=2048,
        require_session_score=True,
    )


def classify(group: RolloutGroup):
    algorithm = GRPOConfig(
        group_size=len(group.rollouts),
        num_prompts_per_step=1,
        kl_coef=0,
        clip_epsilon=0.2,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    return SyncController(None, None, None, algorithm)._classify((group,))


def completion(renderer, key: str, text: str, *, length: bool = False) -> Completion:
    stop = renderer.stop_token_ids[0]
    ids = tuple(Tokenizer().encode(text)) + (() if length else (stop,))
    return Completion(
        ids,
        tuple(-0.125 - 0.03125 * i for i in range(len(ids))),
        "length" if length else "stop",
        VERSION,
        {"role": "assistant", "content": text},
        key,
        weight_version_spans=((0, len(ids), VERSION),),
        stop_reason=None if length else stop,
    )


@dataclass(frozen=True)
class HarnessCase:
    group: RolloutGroup
    samples: tuple[TrainingSample, ...]
    source_dir: Path


async def make_harness_case(tmp_path: Path, *, repeat_left: bool = False) -> HarnessCase:
    source_dir = tmp_path / "input-grids"
    source_dir.mkdir(parents=True)
    sample = next(image_tool_dataset(1))
    inputs = {"prompt": sample.messages[0]["blocks"][0]}
    if repeat_left:
        # With the same answers, grids (4, 5) instead of (5, 6) reverse the reward order.
        tools = sample.metadata["tools"]
        tools["right"] = tools["left"]
        tools["left"] = {"grid": inputs["prompt"], "answer": sample.metadata["first"]}
    inputs.update({name: decision["grid"] for name, decision in sample.metadata["tools"].items()})
    for name, image in inputs.items():
        path = source_dir / f"{name}.png"
        path.write_bytes(base64.b64decode(image["source"]["data"], validate=True))
        image["source"]["data"] = base64.b64encode(path.read_bytes()).decode("ascii")

    renderer = KimiVLRenderer(Tokenizer())

    class Generator:
        async def generate(self, key, token_ids, *, images):
            await asyncio.sleep(0)
            # Use the same final answer. Only the selected image changes the private target.
            sibling = int(key.split("-")[1])
            if key.endswith("-turn-1"):
                name = ("left", "right")[sibling]
                assert f"Tool {name} returned this grid" in Tokenizer().decode(token_ids)
                assert [image.png for image in images] == [inputs[src]["source"]["data"] for src in ("prompt", name)]
            action = (LEFT, RIGHT)[sibling] if key.endswith("-turn-0") else "9"
            return completion(renderer, key, action)

    service = RolloutService(
        renderer,
        Generator(),
        config=environment_config(),
        max_concurrent_rollouts=2,
        environment_factory=ImageToolEnv,
    )
    try:
        drawn = await service.run_group(sample, "g1" if repeat_left else "g0", 2, VERSION)
    finally:
        await service.close()
    selection = classify(drawn)
    assert selection.accepted == 2, drawn
    (group,) = selection.admitted
    assert group.advantages is not None
    samples = tuple(
        rollout_to_training_sample(rollout, group.advantages[index], group_index=0, rollout_index=index)
        for index, rollout in enumerate(group.rollouts)
    )
    return HarnessCase(group, samples, source_dir)
