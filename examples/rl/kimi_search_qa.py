"""Two-turn SQuAD QA with deterministic local lexical retrieval.

The first assistant turn issues one strict JSON ``search`` call. The recipe
re-exports :func:`titaninfra.rl.gym.tools.make_search_tool`, which uses
only the small pinned sample corpus; no external search service or answer field
is consulted. The second turn returns the final answer text, without a boxed
wrapper, and the canonical QA outcome rubric scores that original completion.
"""

from __future__ import annotations

from collections.abc import Iterator

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl import RLConfig
from titaninfra.rl.datasets.squad_search import SQuADSearchDataset
from titaninfra.rl.environments import LocalToolEnv, MessageEnv
from titaninfra.rl.gym.tools import SEARCH_SYSTEM_PROMPT, make_search_tool, search_qa_messages
from titaninfra.rl.task_pair import ToolTaskPair
from titaninfra.rl.types import Sample

DATASET_PATH = "examples.rl.kimi_search_qa:search_qa_dataset"
FACTORY_PATH = "examples.rl.kimi_search_qa:make_environment"
REWARD_FN_PATH = "titaninfra.rl.rubrics.qa:qa_reward"
TOOL_NAME = "search"

SYSTEM_PROMPT = SEARCH_SYSTEM_PROMPT

TASK_PAIR = ToolTaskPair(
    dataset=DATASET_PATH, factory=FACTORY_PATH, rubric=REWARD_FN_PATH, tool="search", dataset_seed=0
)


def search_qa_dataset() -> Iterator[Sample]:
    """Download two bounded, answerable SQuAD train samples and render prompts."""
    samples = SQuADSearchDataset.Config(split="train", max_samples=2, seed=TASK_PAIR.dataset_seed).build()
    for sample in samples:
        yield Sample(
            sample_id=sample.sample_id,
            messages=search_qa_messages(sample.messages[0]["content"]),
            metadata=sample.metadata,
        )


def make_environment() -> MessageEnv:
    """Create a fresh two-turn search environment over the pinned sample corpus."""
    samples = tuple(search_qa_dataset())
    return LocalToolEnv(TOOL_NAME, make_search_tool(samples))


def make_kimi_search_qa_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
) -> RLConfig:
    """Reuse the two-turn GRPO topology with SQuAD search and QA outcome reward."""
    base = make_kimi_tool_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    environment = base.environment.model_copy(update={"dataset": DATASET_PATH, "factory": FACTORY_PATH})
    rubric = base.rubric.model_copy(update={"fn": REWARD_FN_PATH})
    data = base.model_dump(mode="python")
    data["environment"] = environment.model_dump(mode="python")
    data["rubric"] = rubric.model_dump(mode="python")
    return RLConfig(**data, task_pair=TASK_PAIR)


__all__ = [
    "make_environment",
    "make_kimi_search_qa_config",
    "make_search_tool",
    "search_qa_dataset",
    "search_qa_messages",
]
