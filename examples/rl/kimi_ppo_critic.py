"""Actor-critic PPO variant of the two-turn tool-math recipe.

The recipe reuses :func:`examples.rl.kimi_tool_math.make_kimi_tool_math_config`
— the upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW numerics, the
two-turn calculator message environment, the math rubric, the controlled
sampling point, the Monarch 2-trainer + 2-generator topology, the nccl weight
transfer and every budget/diagnostic field — and swaps exactly the algorithm
arm: a :class:`~titaninfra.rl.config.PPOConfig` with
``advantage_estimator="gae"`` and an explicit immutable
:class:`~titaninfra.rl.config.CriticConfig`, whose numeric fields (group
shape, clip, KL, normalization, epsilon, loss reduction, loss chunks, expert
replay) are copied one to one from the base algorithm, so the batch shape and
every root recipe invariant are identical.

The actor-critic arm trains a shared-backbone value head with token-level
GAE: a no-grad value pre-pass computes the behavior values over the exact
training inputs, ``compute_gae`` turns them plus the episode reward into
per-token advantages/returns, and one backward + one optimizer step updates
the policy and the zero-initialized value head together. The normalization
switch and epsilon stay on the PPO config (``normalize_advantage`` /
``advantage_epsilon``); ``CriticConfig`` carries only the estimator and loss
knobs. The arm is synchronous-only: pipelined schedules and PP/CP/TP/MTP
configurations are loud configuration errors, and the value head is never
published to the inference side. R3 expert replay composes with the
synchronous arm (the value pre-pass replays the identical routed experts as
the training forward, reported separately); this recipe keeps it disabled.

The model name appears only here, in the public example; every core RL API
stays model-neutral. Construction is pure: no factory call, no filesystem
access, no torch — the returned frozen config is the only artifact.
"""

from __future__ import annotations

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl import CriticConfig, PPOConfig, RLConfig


def make_kimi_ppo_critic_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
    gae_gamma: float = 0.99,
    gae_lambda: float = 0.95,
    value_coef: float = 0.5,
    value_clip_eps: float | None = None,
    value_lr_multiplier: float | None = None,
) -> RLConfig:
    """Build the actor-critic (GAE) PPO tool-math recipe.

    Every field except ``algorithm`` is the trusted
    :func:`make_kimi_tool_math_config` recipe reused by identity; the
    ``PPOConfig`` copies the base algorithm's numerics and batch shape one to
    one and adds the ``gae`` estimator with an explicit ``CriticConfig``. The
    returned config is a fresh root construction, so every root recipe
    invariant (batch shape, budgets, sampling mirror, kl_coef=0, token_mean,
    the critic arm's sync-only gates) is revalidated on the assembled object.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        gae_gamma: GAE discount in ``[0, 1]``.
        gae_lambda: GAE lambda in ``[0, 1]``.
        value_coef: positive weight of the value loss in the total loss.
        value_clip_eps: optional PPO value-clip range around the behavior
            values; ``None`` keeps the unclipped value loss.
        value_lr_multiplier: optional value-head learning-rate multiplier;
            ``None`` shares the actor's learning rate.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe with the
        actor-critic ``gae`` PPO algorithm arm.
    """
    base = make_kimi_tool_math_config(
        expert_replay=expert_replay,
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    return RLConfig(
        model=base.model,
        train=base.train,
        renderer=base.renderer,
        algorithm=PPOConfig(
            advantage_estimator="gae",
            critic=CriticConfig(
                gae_gamma=gae_gamma,
                gae_lambda=gae_lambda,
                value_coef=value_coef,
                value_clip_eps=value_clip_eps,
                lr_multiplier=value_lr_multiplier,
            ),
            group_size=base.algorithm.group_size,
            num_prompts_per_step=base.algorithm.num_prompts_per_step,
            clip_epsilon=base.algorithm.clip_epsilon,
            kl_coef=base.algorithm.kl_coef,
            normalize_advantage=base.algorithm.normalize_advantage,
            advantage_epsilon=base.algorithm.advantage_epsilon,
            loss_reduction=base.algorithm.loss_reduction,
            num_loss_chunks=base.algorithm.num_loss_chunks,
            expert_replay=base.algorithm.expert_replay,
        ),
        environment=base.environment,
        rubric=base.rubric,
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
