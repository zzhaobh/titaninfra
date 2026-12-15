"""Critic-free PPO variant of the two-turn tool-math recipe.

The recipe reuses :func:`examples.rl.kimi_tool_math.make_kimi_tool_math_config`
— the upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW numerics, the
two-turn calculator message environment, the math rubric, the controlled
sampling point, the Monarch 2-trainer + 2-generator topology, the nccl weight
transfer and every budget/diagnostic field — and swaps exactly the algorithm
arm: :class:`~titaninfra.rl.config.GRPOConfig` becomes a
:class:`~titaninfra.rl.config.PPOConfig` whose numeric fields (group shape,
clip, KL, normalization, epsilon, loss reduction, loss chunks, expert replay)
are copied one to one, so the batch shape and every root recipe invariant are
identical.

The PPO arm is critic-free: one ``batch_mean`` baseline — a population mean
and, with normalization on, a population standard deviation over the whole
pre-DP train batch — replaces the per-group GRPO baseline. There is no value
model, no GAE, no value loss and no KL reference policy; a group-locally flat
group stays trainable whenever the global batch has variance, and a globally
flat batch takes the existing empty-step path.
"""

from __future__ import annotations

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl import PPOConfig, RLConfig


def make_kimi_ppo_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    expert_replay: bool = True,
) -> RLConfig:
    """Build the critic-free PPO tool-math recipe.

    Every field except ``algorithm`` is the trusted
    :func:`make_kimi_tool_math_config` recipe reused by identity; the
    ``PPOConfig`` copies the base algorithm's numerics and batch shape one to
    one. The returned config is a fresh root construction, so every root
    recipe invariant (batch shape, budgets, sampling mirror, kl_coef=0,
    token_mean) is revalidated on the assembled object.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe with the
        critic-free ``batch_mean`` PPO algorithm arm.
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
