"""Synchronous critic-free PPO recipe over the instruction-following gym.

The recipe reuses :func:`examples.rl.kimi_ppo.make_kimi_ppo_config` — the
upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW numerics, the
critic-free ``batch_mean`` PPO arm, the controlled sampling point, the
Monarch 2-trainer + 2-generator topology, the nccl weight transfer, the
synchronous schedule and every budget/diagnostic field — and swaps exactly
what the instruction-following run needs:

* the environment becomes the fixed-batch
  :class:`~titaninfra.rl.config.IFEnvironmentConfig`: the trusted
  ``titaninfra.rl.gym`` dataset/factory paths, the serialized
  :class:`~titaninfra.rl.gym.IFGymConfig` as the sole dataset-kwargs
  source and ``max_turns`` derived from the gym source (1 for
  ``builtin_single``/``ifeval``, 3 for ``builtin_multi``/``multi_if``);
* the rubric becomes the group-only
  :class:`~titaninfra.rl.config.CompositeRubricConfig` —
  ``CompositeRubricConfig(terms=(), group=GroupTermConfig(
  fn="titaninfra.rl.gym:if_turn_rewards", weight=1.0),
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
1536 context + 256 next response = 1792 <= 2048. Fixed held-out evaluation
stays off by default; ``held_out_evaluation=True`` enables a frozen-policy
evaluation over the gym's disjoint ``heldout`` split through an independent
serialized ``IFGymConfig(split="heldout")`` — the training kwargs never
change. Expert replay (R3) stays disabled; the schedule stays synchronous.
"""

from __future__ import annotations

from examples.rl.kimi_ppo import make_kimi_ppo_config
from titaninfra.rl import CompositeRubricConfig, EvaluationConfig, GroupTermConfig, RLConfig
from titaninfra.rl.config import IFEnvironmentConfig
from titaninfra.rl.gym import IFGymConfig, if_gym_dataset, make_if_environment
from titaninfra.rl.gym.config import IF_DATASET_PATH

# Three-turn token budgets: a 512-token prompt, a 256-token response per turn
# and a 1536-token per-sibling context; both the training sequence and the
# served context stay at 2048 (1536 context + 256 next response fits both).
_MAX_CONTEXT_TOKENS = 1536
# Three generations share the per-rollout timeout; 90s mirrors the tool-math
# recipe's 30s-per-turn budget.
_TIMEOUT_SECONDS = 90.0


def _strict_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def make_kimi_if_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
    gym: IFGymConfig | None = None,
    held_out_evaluation: bool = False,
    evaluation_size: int | None = None,
    evaluation_interval: int = 8,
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
        held_out_evaluation: when True, enable a fixed frozen-policy
            evaluation over the gym's disjoint ``heldout`` split. The
            evaluation kwargs are an independent
            ``IFGymConfig(source=gym.source, split="heldout", ...)``
            serialization — the training gym kwargs never change, and
            train/held-out content stays digest-disjoint by construction.
        evaluation_size: held-out prompt count; defaults to ``gym.size`` and
            must stay divisible by ``num_prompts_per_step`` (the root config
            enforces it). Only meaningful with ``held_out_evaluation=True``.
        evaluation_interval: committed optimizer updates between two
            frozen-policy evaluations. Only meaningful with
            ``held_out_evaluation=True``.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe with the
        critic-free ``batch_mean`` PPO arm and the group-only cumulative
        per-turn rubric at weight 1.0.
    """
    gym = gym if gym is not None else IFGymConfig()
    if not held_out_evaluation:
        if evaluation_size is not None:
            raise ValueError(
                "evaluation_size requires held_out_evaluation=True; a "
                "silently ignored evaluation knob is a configuration error"
            )
        if (
            isinstance(evaluation_interval, bool)
            or not isinstance(evaluation_interval, int)
            or evaluation_interval != 8
        ):
            raise ValueError(
                "evaluation_interval requires held_out_evaluation=True and "
                "must be a strict int; got "
                f"{evaluation_interval!r} without held-out evaluation — a "
                "forged value equal to the default (8.0, True) is still a "
                "configuration error, never silently ignored"
            )
    evaluation = None
    if held_out_evaluation:
        eval_size = (
            gym.size
            if evaluation_size is None
            else _strict_positive_int("evaluation_size", evaluation_size)
        )
        eval_gym = IFGymConfig(
            source=gym.source, split="heldout", size=eval_size, seed=gym.seed
        )
        evaluation = EvaluationConfig(
            dataset=IF_DATASET_PATH,
            dataset_kwargs=eval_gym.model_dump(mode="json"),
            sample_count=eval_size,
            interval=_strict_positive_int("evaluation_interval", evaluation_interval),
            before_training=True,
        )
    base = make_kimi_ppo_config(
        expert_replay=expert_replay,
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
            group=GroupTermConfig(fn="titaninfra.rl.gym:if_turn_rewards", weight=1.0),
            normalize="weight_sum",
        ),
        rollout=base.rollout,
        resources=base.resources,
        generator=base.generator,
        weights=base.weights,
        schedule=base.schedule,
        stability=base.stability,
        rollout_test=base.rollout_test,
        evaluation=evaluation,
        diagnostics=base.diagnostics,
    )


__all__ = ["if_gym_dataset", "make_if_environment", "make_kimi_if_config"]
