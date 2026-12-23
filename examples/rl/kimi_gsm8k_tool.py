"""Downloaded GSM8K calculator-annotation tasks over the two-turn tool recipe."""

from __future__ import annotations

from collections.abc import Iterator

from examples.rl.kimi_tool_math import REWARD_FN_PATH, make_kimi_tool_math_config, tool_math_messages
from titaninfra.rl import RLConfig
from titaninfra.rl.datasets.gsm8k_tool import GSM8KToolDataset
from titaninfra.rl.task_pair import ToolTaskPair
from titaninfra.rl.types import Sample

DATASET_PATH = "examples.rl.kimi_gsm8k_tool:gsm8k_tool_dataset"
FACTORY_PATH = "examples.rl.kimi_tool_math:make_environment"

TASK_PAIR = ToolTaskPair(
    dataset=DATASET_PATH, factory=FACTORY_PATH, rubric=REWARD_FN_PATH, tool="calculator", dataset_seed=0
)


def gsm8k_tool_dataset() -> Iterator[Sample]:
    """Select two non-integral, single-calculation GSM8K train tasks."""
    samples = GSM8KToolDataset.Config(
        split="train",
        seed=TASK_PAIR.dataset_seed,
        max_samples=2,
        max_prompt_chars=1024,
        require_non_integer=True,
        target="annotation",
    ).build()
    for sample in samples:
        original_question = sample.messages[0]["content"]
        question = (
            f"{original_question}\n\n"
            "Your task is only to evaluate this annotated intermediate "
            f"expression: {sample.metadata['expression']}. "
            "Do not answer the original question."
        )
        yield Sample(
            sample_id=sample.sample_id,
            messages=tool_math_messages(question),
            metadata=sample.metadata,
        )


def make_kimi_gsm8k_tool_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
) -> RLConfig:
    """Reuse the validated calculator recipe with downloaded GSM8K tasks."""
    base = make_kimi_tool_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    environment = base.environment.model_copy(update={"dataset": DATASET_PATH})
    data = base.model_dump(mode="python")
    data["environment"] = environment.model_dump(mode="python")
    return RLConfig(**data, task_pair=TASK_PAIR)


__all__ = [
    "gsm8k_tool_dataset",
    "make_kimi_gsm8k_tool_config",
]
