"""Synchronous critic-free PPO recipe over the instruction-following gym.

The recipe reuses :func:`examples.rl.kimi_ppo.make_kimi_ppo_config` — the
upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW numerics, the
critic-free ``batch_mean`` PPO arm, the controlled sampling point, the
Monarch 2-trainer + 2-generator topology, the nccl weight transfer, the
synchronous schedule and every budget/diagnostic field — and swaps exactly
what the instruction-following run needs:

* the environment becomes the fixed-batch
  :class:`~titaninfra.rl.config.IFEnvironmentConfig`: the trusted
  ``titaninfra.rl.if_gym`` dataset/factory paths, the serialized
  :class:`~titaninfra.rl.if_gym.IFGymConfig` as the sole dataset-kwargs
  source and ``max_turns`` derived from the gym source (1 for
  ``builtin_single``/``ifeval``, 3 for ``builtin_multi``/``multi_if``);
* the rubric becomes the group-only
  :class:`~titaninfra.rl.config.CompositeRubricConfig` —
  ``CompositeRubricConfig(terms=(), group=GroupTermConfig(
  fn="titaninfra.rl.if_gym:if_turn_rewards", weight=1.0),
  normalize="weight_sum")`` — so every assistant turn is scored against its
  own cumulative constraints instead of only the final completion;
* the batch shape follows the gym: ``num_prompts_per_step = gym.size`` and
  ``global_batch_size = group_size * gym.size`` (the root validator pins
  ``gym.size == num_prompts_per_step``).

The default gym is external-independent: original builtin single-turn
fixtures (BSD-3-Clause). External sources (pinned IFEval / Multi-IF
revisions) are selected only through an explicit typed ``gym`` argument; no
external data is vendored. The three-turn budgets (512-token prompt,
256-token response per turn, 1536-token per-sibling context, 90-second
rollout timeout) fit the 2048-token training sequence and served context:
1536 context + 256 next response = 1792 <= 2048. Evaluation and expert
replay (R3) stay disabled; the schedule stays synchronous.
"""

from __future__ import annotations

from examples.rl.kimi_ppo import make_kimi_ppo_config
from titaninfra.rl import CompositeRubricConfig, GroupTermConfig, RLConfig
from titaninfra.rl.config import IFEnvironmentConfig
from titaninfra.rl.if_gym import IFGymConfig, if_gym_dataset, make_environment

# Three-turn token budgets: a 512-token prompt, a 256-token response per turn
# and a 1536-token per-sibling context; both the training sequence and the
# served context stay at 2048 (1536 context + 256 next response fits both).
_MAX_CONTEXT_TOKENS = 1536
# Three generations share the per-rollout timeout; 90s mirrors the tool-math
# recipe's 30s-per-turn budget.
_TIMEOUT_SECONDS = 90.0


def make_kimi_if_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    gym: IFGymConfig | None = None,
) -> RLConfig:
    """Build the synchronous critic-free PPO instruction-following recipe.

    Every field except the environment, rubric and batch shape is the trusted
    :func:`examples.rl.kimi_ppo.make_kimi_ppo_config` recipe reused by
    identity. The returned config is a fresh root construction, so every root
    recipe invariant (batch shape, gym-size/prompts match, context budgets,
    sampling mirror, kl_coef=0, token_mean) is revalidated on the assembled
    object.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        gym: typed task selection; ``None`` uses the default
            :class:`IFGymConfig` (builtin single-turn train fixtures).

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe with the
        critic-free ``batch_mean`` PPO arm and the group-only cumulative
        per-turn rubric at weight 1.0.
    """
    gym = gym if gym is not None else IFGymConfig()
    base = make_kimi_ppo_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    return RLConfig(
        model=base.model,
        train=base.train.model_copy(update={"global_batch_size": base.algorithm.group_size * gym.size}),
        renderer=base.renderer,
        algorithm=base.algorithm.model_copy(update={"num_prompts_per_step": gym.size}),
        environment=IFEnvironmentConfig(
            gym=gym,
            timeout_seconds=_TIMEOUT_SECONDS,
            max_context_tokens=_MAX_CONTEXT_TOKENS,
        ),
        rubric=CompositeRubricConfig(
            terms=(),
            group=GroupTermConfig(fn="titaninfra.rl.if_gym:if_turn_rewards", weight=1.0),
            normalize="weight_sum",
        ),
        rollout=base.rollout,
        resources=base.resources,
        generator=base.generator,
        weights=base.weights,
        schedule=base.schedule,
        stability=base.stability,
        rollout_test=base.rollout_test,
        evaluation=base.evaluation,
        diagnostics=base.diagnostics,
    )


__all__ = ["if_gym_dataset", "make_environment", "make_kimi_if_config"]
