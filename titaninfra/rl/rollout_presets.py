"""Typed rollout presets shared by frozen tuning and real-training acceptance.

A preset changes only rollout execution and, when explicitly requested, the
prompt batch needed to exercise that concurrency in a real optimizer step.
The adapter rebuilds RLConfig so every root invariant is revalidated; it never
silently changes sampling parameters, model weights, evaluation or diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.rl.config import RLConfig

__all__ = [
    "ROLLOUT_VARIANTS",
    "RolloutVariant",
    "apply_rollout_variant",
    "get_rollout_variant",
]


@dataclass(frozen=True, slots=True)
class RolloutVariant:
    """One reproducible rollout execution configuration."""

    name: str
    max_concurrent_rollout_groups: int
    max_concurrent_rollouts: int
    enforce_eager: bool
    async_scheduling: bool
    enable_prefix_caching: bool
    max_num_seqs: int | None
    max_num_batched_tokens: int | None = None


ROLLOUT_VARIANTS: dict[str, RolloutVariant] = {
    "baseline": RolloutVariant(
        name="baseline",
        max_concurrent_rollout_groups=2,
        max_concurrent_rollouts=32,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "slots32": RolloutVariant(
        name="slots32",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "cuda-graph": RolloutVariant(
        name="cuda-graph",
        max_concurrent_rollout_groups=2,
        max_concurrent_rollouts=32,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "cuda-graph-async": RolloutVariant(
        name="cuda-graph-async",
        max_concurrent_rollout_groups=2,
        max_concurrent_rollouts=32,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "combined": RolloutVariant(
        name="combined",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "combined-async": RolloutVariant(
        name="combined-async",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "combined64": RolloutVariant(
        name="combined64",
        max_concurrent_rollout_groups=16,
        max_concurrent_rollouts=256,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
    ),
    "combined-prefix": RolloutVariant(
        name="combined-prefix",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=True,
        max_num_seqs=None,
    ),
    "combined-batched4k": RolloutVariant(
        name="combined-batched4k",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
        max_num_batched_tokens=4096,
    ),
    "combined-batched16k": RolloutVariant(
        name="combined-batched16k",
        max_concurrent_rollout_groups=8,
        max_concurrent_rollouts=128,
        enforce_eager=False,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_num_seqs=None,
        max_num_batched_tokens=16384,
    ),
}


def get_rollout_variant(name: str) -> RolloutVariant:
    spec = ROLLOUT_VARIANTS.get(name)
    if spec is None:
        raise ValueError(f"unknown variant {name!r}; expected one of {sorted(ROLLOUT_VARIANTS)}")
    return spec


def apply_rollout_variant(
    config: RLConfig,
    spec: RolloutVariant,
    *,
    align_prompt_batch: bool = False,
) -> RLConfig:
    """Apply a preset and revalidate the complete RLConfig.

    ``align_prompt_batch`` is reserved for real-training acceptance: each
    concurrent group is backed by one prompt and group_size trajectories.
    Frozen tuning leaves the existing prompt/global batch untouched.
    """
    data = config.model_dump(mode="python")
    if align_prompt_batch:
        data["algorithm"]["num_prompts_per_step"] = spec.max_concurrent_rollout_groups
        data["train"]["global_batch_size"] = (
            spec.max_concurrent_rollout_groups * data["algorithm"]["group_size"]
        )
    data["resources"]["max_concurrent_rollout_groups"] = spec.max_concurrent_rollout_groups
    data["resources"]["max_concurrent_rollouts"] = spec.max_concurrent_rollouts
    generator = data["generator"]
    generator["enforce_eager"] = spec.enforce_eager
    generator["async_scheduling"] = spec.async_scheduling
    generator["enable_prefix_caching"] = spec.enable_prefix_caching
    generator["max_num_seqs"] = spec.max_num_seqs
    generator["max_num_batched_tokens"] = spec.max_num_batched_tokens
    return type(config)(**data)
