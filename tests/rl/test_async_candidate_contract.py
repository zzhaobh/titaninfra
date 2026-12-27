"""Async-group integration coverage for sparse candidate slots and policy age."""

from tests.rl.test_pipelined_controller import _SAMPLES, _run, _services
from titaninfra.config import AsyncConfig, GRPOConfig, PPOConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn


def _rollout(sample_id, group_id, index, version, reward, *, status=RolloutStatus.COMPLETED, turns=1):
    records = []
    for turn_index in range(turns):
        completion = Completion(
            token_ids=(100 + index, 200 + turn_index),
            behavior_logprobs=(-0.2, -0.3),
            finish_reason="length" if status is RolloutStatus.TRUNCATED_MAX_LENGTH else "stop",
            policy_version=version,
            request_id=f"{group_id}-s{index}-t{turn_index}",
            message={"role": "assistant", "content": f"answer-{index}-{turn_index}"},
        )
        records.append(Turn(completion=completion, prompt_token_ids=(1, 2, 3)))
    return Rollout(
        sample_id=sample_id,
        policy_version=version,
        status=status,
        turns=tuple(records),
        reward=None if reward is None else RubricOutput(reward=reward),
    )


class _CandidateRolloutService:
    async def run_group(self, sample, group_id, group_size, policy_version):
        position = int(group_id.removeprefix("g1-"))
        if position == 0:
            rollouts = (
                _rollout(sample.sample_id, group_id, 0, policy_version, 1.0),
                _rollout(sample.sample_id, group_id, 1, policy_version, 0.0, status=RolloutStatus.ERROR_PARSE),
                _rollout(
                    sample.sample_id,
                    group_id,
                    2,
                    policy_version,
                    None,
                    status=RolloutStatus.TRUNCATED_MAX_LENGTH,
                ),
            )
        else:
            rewards = (0.0, 1.0, 2.0) if position == 1 else (2.0, 1.0, 0.0)
            rollouts = tuple(
                _rollout(
                    sample.sample_id,
                    group_id,
                    index,
                    policy_version,
                    reward,
                    turns=2 if position >= 2 else 1,
                )
                for index, reward in enumerate(rewards)
            )
        return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=rollouts)


def test_async_group_sparse_candidates_preserve_slots_then_commit_age_one_two_turn_groups():
    async def scenario():
        services = _services()
        services.rollout = _CandidateRolloutService()
        controller = AsyncController(
            services.rollout,
            services.trainer,
            services.generator,
            GRPOConfig(
                group_size=3,
                num_prompts_per_step=2,
                kl_coef=0,
                off_policy_correction="ppo_clip",
                clip_epsilon=0.2,
                normalize_advantage=True,
                advantage_epsilon=1e-6,
            ),
            config=AsyncConfig(
                group_mode=True,
                stale_policy="drop",
                max_policy_age=1,
                max_lookahead_groups=2,
            ),
            max_concurrent_rollout_groups=4,
        )
        try:
            for sample in _SAMPLES * 2:
                await controller.submit_group(sample, include_groups=True)

            age_zero = await controller.commit_next(wait_for_group_progress=True)
            assert age_zero is not None and age_zero.optimizer_updated
            assert age_zero.policy_age == 0
            mixed = next(group for group in services.trainer.received_groups[0] if group.group_id == "g1-0")
            assert mixed.candidate_indices == (0, 1)
            assert mixed.advantages == (1.0, -1.0, None)
            assert mixed.rollouts[2].status is RolloutStatus.TRUNCATED_MAX_LENGTH
            assert mixed.rollouts[2].has_length_finish

            age_one = await controller.commit_next(wait_for_group_progress=True)
            assert age_one is not None and age_one.optimizer_updated
            assert age_one.policy_age == 1
            assert age_one.training_metrics["async/age_1_groups"] == 2
            assert age_one.source_positions == (2, 3)
            for group in services.trainer.received_groups[1]:
                assert len(group.rollouts) == 3
                assert all(len(rollout.turns) == 2 for rollout in group.rollouts)
                assert group.candidate_indices == (0, 1, 2)
                assert group.advantages is not None
                assert all(value is not None for value in group.advantages)
            assert controller._algorithm.off_policy_correction == "ppo_clip"
            assert len(services.trainer.received_groups) == 2
        finally:
            await controller.aclose()

    _run(scenario())


def test_ppo_batch_mean_denominator_excludes_cutoff_but_keeps_task_failure():
    services = _services()
    algorithm = PPOConfig(
        group_size=3,
        num_prompts_per_step=2,
        kl_coef=0,
        clip_epsilon=0.2,
        normalize_advantage=False,
        advantage_epsilon=1e-6,
        advantage_estimator="batch_mean",
    )
    controller = SyncController(
        services.rollout,
        services.trainer,
        services.generator,
        algorithm,
        max_concurrent_rollout_groups=4,
    )
    mixed = RolloutGroup(
        group_id="mixed",
        sample_id="s1",
        rollouts=(
            _rollout("s1", "mixed", 0, 0, 1.0),
            _rollout("s1", "mixed", 1, 0, 0.0, status=RolloutStatus.ERROR_PARSE),
            _rollout("s1", "mixed", 2, 0, 50.0, status=RolloutStatus.TRUNCATED_MAX_LENGTH),
        ),
    )
    complete = RolloutGroup(
        group_id="complete",
        sample_id="s2",
        rollouts=tuple(_rollout("s2", "complete", index, 0, 0.0) for index in range(3)),
    )

    selection = controller._classify((mixed, complete))

    assert mixed.candidate_indices == (0, 1)
    assert len(selection.admitted) == 2
    first, second = selection.admitted
    assert first.advantages == (0.8, -0.2, None)
    assert second.advantages == (-0.2, -0.2, -0.2)
