"""Real P2 Kimi extractive-QA recipe: upstream Kimi-VL-A3B + pinned SQuAD train split.

The QA twin of :mod:`examples.rl.kimi_math`: the SAME model/train/algorithm/
sampling/Monarch/weights/stability blocks are reused verbatim from
``make_kimi_math_config`` — only the environment and the rubric switch to the
trusted examples QA functions over the pinned-revision SQuAD ``train`` split
(short-context budget: rows whose rendered prompt exceeds 512 characters are
filtered out deterministically). Default data is 4 seeded train samples; the
optional ``smoke_sample_id`` swaps only the environment to the trusted
:func:`smoke_dataset` (one real pinned train row repeated ``SMOKE_REPEAT``
times, unknown ids fail loud) for live two-update smoke runs. The SQuAD
``validation`` split never feeds training.
"""

from __future__ import annotations

from collections.abc import Iterator

from examples.rl.kimi_math import _ROLLOUT_TIMEOUT_SECONDS, make_kimi_math_config
from titaninfra.rl import FunctionEnvConfig, FunctionRubricConfig, RLConfig
from titaninfra.rl.datasets.squad import SQUAD_REVISION, SQuADDataset
from titaninfra.rl.types import Sample

# Trusted import paths: the pinned-revision SQuAD dataset config and the
# examples QA rollout/reward functions.
SQUAD_DATASET_PATH = "titaninfra.rl.datasets.squad:SQuADDataset.Config"
ROLLOUT_FN_PATH = "examples.rl.qa_env:rollout"
REWARD_FN_PATH = "examples.rl.qa_env:reward"

# Trusted import path of the real smoke dataset below, selected by the recipe
# factory when ``smoke_sample_id`` is given.
SMOKE_DATASET_PATH = "examples.rl.kimi_qa:smoke_dataset"

# Fixed SQuAD construction arguments: train split only (the validation split
# must never feed training) at the pinned revision, deterministic seed,
# 4 samples, 512-char prompt cap (short-context QA).
DATASET_KWARGS = {
    "split": "train",
    "revision": SQUAD_REVISION,
    "seed": 0,
    "max_samples": 4,
    "max_prompt_chars": 512,
}

# Smoke-mode invariants: one real pinned SQuAD train row (SQuAD rows carry
# stable string ids), repeated 16 times (two updates x one prompt per step,
# with headroom).
SMOKE_SAMPLE_ID = "56e7b45837bdd419002c43ad"
SMOKE_REPEAT = 16


def smoke_dataset(
    sample_id: str = SMOKE_SAMPLE_ID,
    repeat: int = SMOKE_REPEAT,
) -> Iterator[Sample]:
    """Real smoke dataset: one pinned SQuAD train sample, repeated in order.

    The sample is looked up by ``sample_id`` in the full fixed pinned-revision
    SQuAD **train** split (source order: no seed shuffle, no subsampling, and
    the trusted dataset config cannot even represent the validation split as
    training data), then yielded ``repeat`` times as fresh copies in order. An
    unknown id fails loud — the smoke run must come from a real pinned train
    sample, never from a synthetic stand-in or a relaxed source. Only the
    trusted conversion (``squad_sample`` via ``SQuADDataset.Config.build()``)
    touches the rows, so the repeated samples carry the real ``references``
    plus ``source`` / ``revision`` / ``split`` provenance in their metadata.
    """
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"smoke sample_id must be a nonempty string, got {sample_id!r}")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"smoke repeat must be an integer >= 1, got {repeat!r}")
    sample = _find_smoke_sample(sample_id)
    for _ in range(repeat):
        yield Sample(
            sample_id=sample.sample_id,
            messages=sample.messages,
            metadata=dict(sample.metadata),
        )


def _find_smoke_sample(sample_id: str) -> Sample:
    """Scan the full fixed SQuAD train split in source order for ``sample_id``."""
    for sample in SQuADDataset.Config(split="train").build():
        if sample.sample_id == sample_id:
            return sample
    raise ValueError(
        f"smoke sample {sample_id!r} was not found in the fixed SQuAD train "
        f"split (rajpurkar/squad@{SQUAD_REVISION}); the smoke dataset must "
        "resolve a real pinned train sample"
    )


def make_kimi_qa_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    smoke_sample_id: str | None = None,
) -> RLConfig:
    """Build the real P2 Kimi extractive-QA RL recipe.

    Reuses :func:`examples.rl.kimi_math.make_kimi_math_config` for every
    model/train/algorithm/sampling/resource/weight/stability field and swaps
    only the environment (trusted SQuAD config or smoke dataset plus the QA
    rollout function) and the rubric (the QA reward).

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        smoke_sample_id: optional fixed SQuAD train sample id. When given, the
            environment switches from the pinned 4-sample SQuAD train config to
            the trusted :func:`smoke_dataset` over that single real sample
            (repeated ``SMOKE_REPEAT`` times). ``None`` keeps the default
            SQuAD recipe.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe.
    """
    if smoke_sample_id is not None and (
        not isinstance(smoke_sample_id, str) or not smoke_sample_id
    ):
        raise ValueError(
            f"smoke_sample_id must be a nonempty string or None, got {smoke_sample_id!r}"
        )
    base = make_kimi_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    environment = FunctionEnvConfig(
        dataset=(
            SQUAD_DATASET_PATH if smoke_sample_id is None else SMOKE_DATASET_PATH
        ),
        rollout_fn=ROLLOUT_FN_PATH,
        max_turns=1,
        # The QA recipe shares the math recipe's response budget, so it
        # needs the same rollout timeout.
        timeout_seconds=_ROLLOUT_TIMEOUT_SECONDS,
        dataset_kwargs=(
            dict(DATASET_KWARGS)
            if smoke_sample_id is None
            else {"sample_id": smoke_sample_id, "repeat": SMOKE_REPEAT}
        ),
    )
    return base.model_copy(
        update={
            "environment": environment,
            "rubric": FunctionRubricConfig(fn=REWARD_FN_PATH),
        }
    )
