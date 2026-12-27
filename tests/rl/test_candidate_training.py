"""Check bounded GRPO draws at the public config and synchronous trainer boundary."""

import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

from tests.rl import test_rl_trainer as facade
from titaninfra.config import (
    AsyncConfig,
    ClusterConfig,
    CompositeRubricConfig,
    DAPOConfig,
    LengthPenaltyConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    PipelinedConfig,
    RewardTermConfig,
    RLConfig,
    RLDiagnosticsConfig,
    SyncConfig,
    preflight,
)


@pytest.mark.parametrize("cap", [True, False, "3", 3.0, -1, 0, 1, 2, 5])
def test_candidate_limit_is_a_strict_total_in_the_one_refill_range(tmp_path, cap):
    config = facade._make_config(tmp_path)
    with pytest.raises(ValidationError, match="max_candidate_groups"):
        config.model_copy(update={"algorithm": {"max_candidate_groups": cap}})
    fields = config.model_dump(mode="json")
    fields["algorithm"]["max_candidate_groups"] = cap
    with pytest.raises(ValidationError, match="max_candidate_groups"):
        RLConfig.model_validate_json(json.dumps(fields))
    assert config.algorithm.max_candidate_groups is None


@pytest.mark.parametrize("cap", [None, 3, 4])
def test_preflight_separates_training_capacity_raw_candidates_and_active_credits(tmp_path, cap):
    config = facade._make_config(
        tmp_path,
        algorithm=facade._algorithm(max_candidate_groups=cap),
        resources=facade._resources(global_rollout_pool=True, max_concurrent_rollouts=2),
    )
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert restored.algorithm.max_candidate_groups == cap
    if cap is None:
        assert "max_candidate_groups" not in restored.algorithm.model_dump()
    plan = preflight(rl=restored, cluster=ClusterConfig(gpus_per_node=3))
    inputs = plan.require_valid().inputs
    assert (inputs.prompt_groups, inputs.group_size, inputs.rollout_slots) == (2, 2, 4)
    assert restored.train.global_batch_size == 4
    assert (inputs.max_candidate_groups, inputs.max_candidate_requests) == (cap or 2, 2 * (cap or 2))
    assert inputs.rollout_capacity.global_credits == inputs.rollout_capacity.request_limit == 2
    if cap is not None:
        assert f"max_candidate_requests={2 * cap}" in plan.summary()


@pytest.mark.parametrize(
    "override",
    [
        {"schedule": AsyncConfig()},
        {"schedule": PipelinedConfig()},
        {"environment": facade._environment(dataset_mode="fixed_batch")},
        {"environment": facade._environment(max_turns=2)},
        {
            "environment": MessageEnvironmentConfig(
                dataset=facade._DATASET_PATH, factory=facade._ROLLOUT_FN_PATH, max_turns=1, max_context_tokens=1024
            )
        },
        {
            "rubric": CompositeRubricConfig(
                terms=(RewardTermConfig(fn=facade._REWARD_FN_PATH, weight=1.0),), normalize="weight_sum"
            )
        },
    ],
)
def test_refill_only_supports_synchronous_single_turn_function_streams(tmp_path, override):
    with pytest.raises(ValidationError, match="max_candidate_groups"):
        facade._make_config(tmp_path, algorithm=facade._algorithm(max_candidate_groups=3), **override)


def test_refill_requires_unshaped_grpo_rewards():
    with pytest.raises(ValidationError, match="length_penalty"):
        facade._algorithm(max_candidate_groups=3, length_penalty=LengthPenaltyConfig())
    with pytest.raises(ValidationError, match="max_candidate_groups"):
        DAPOConfig.model_validate(dict(name="dapo", group_size=2, num_prompts_per_step=2, max_candidate_groups=3))


@pytest.fixture
def pulls(monkeypatch):
    seen = []
    monkeypatch.setattr(facade, "_RECORDED_PULLS", seen)
    return seen


def _recipe(tmp_path, *, cap=4, count=16, steps=1, **options):
    return facade._make_config(
        tmp_path,
        train=facade._train(tmp_path, steps=steps),
        algorithm=facade._algorithm(max_candidate_groups=cap),
        environment=facade._environment(
            f"{facade.__name__}:_RecordingDataset.Config", dataset_kwargs={"num_samples": count}
        ),
        **options,
    )


def _ids(start, stop):
    return [f"arith-0-{i}" for i in range(start, stop)]


def _manifest(tmp_path):
    return json.loads((facade._only_run_dir(tmp_path) / "manifest.json").read_text())


class _Runtime(facade._FakeRuntime):
    """Ask for extra prompts only at the point where the controller knows its gap."""

    def __init__(self, requests, results, **kwargs):
        super().__init__(results, **kwargs)
        self.requests = iter(requests)
        self.initial = []

    def run_step(self, samples, *, refill):
        assert callable(refill)
        batch = tuple(samples)
        self.initial.append(([s.sample_id for s in batch], len(facade._RECORDED_PULLS)))
        for count in next(self.requests):
            batch += tuple(refill(count))
        return super().run_step(batch)


def test_disabled_refill_preserves_call_signature_and_fixed_draw(tmp_path, pulls):
    # The original runtime rejects even an explicit refill=None.
    runtime = facade._FakeRuntime([facade._committed(1)])
    config = facade._make_config(
        tmp_path, dataset_path=f"{facade.__name__}:_RecordingDataset.Config", train=facade._train(tmp_path, steps=1)
    )
    facade._run_trainer(config, runtime)
    assert pulls == _ids(0, 2)
    (row,) = _manifest(tmp_path)["step_results"]
    assert {"candidate_groups", "refill_groups", "candidate_budget_exhausted"}.isdisjoint(row)
    assert runtime.close_calls == 1


@pytest.mark.parametrize("record", [False, True])
def test_monarch_bridge_forwards_refill_with_checkpoint_and_optional_rollout_records(tmp_path, pulls, record):
    from titaninfra.rl import RLTrainer
    from titaninfra.rl.runtime.monarch import MonarchRuntime

    logging = LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=record))
    config = facade._make_config(
        tmp_path,
        dataset_path=f"{facade.__name__}:_RecordingDataset.Config",
        algorithm=facade._algorithm(max_candidate_groups=3),
        train=facade._train(tmp_path, steps=1, ckpt_interval=2, logging=logging),
    )
    policy = facade._FakeRuntime(
        [replace(facade._committed(1), excluded=2)],
        reward_pattern=lambda sample, version, sibling: float(sample != "arith-0-0" and sibling == 0),
    )

    class Controller:
        async def run_step(self, samples, *, refill, force_checkpoint, include_groups=False):
            assert force_checkpoint is True and include_groups is record
            assert pulls == _ids(0, 2)
            return policy.run_step((*samples, *refill(1)), include_groups=include_groups)

    class Runtime(MonarchRuntime):
        async def _start(self):
            self._initial_state = dict(facade._FRESH_STATE)
            self._controller = Controller()

    RLTrainer(config, runtime_factory=Runtime).run()
    (batch,) = policy.received_sample_batches
    assert [s.sample_id for s in batch] == pulls == _ids(0, 3)
    path = facade._only_run_dir(tmp_path) / "rollouts.jsonl"
    assert path.exists() is record
    if record:
        assert [json.loads(line)["sample_id"] for line in path.read_text().splitlines()] == [
            sample for sample in pulls for _ in range(2)
        ]


def test_each_step_starts_at_target_and_consumes_only_requested_extra_prompts(tmp_path, pulls):
    runtime = _Runtime(
        [(), (1,), (2,)],
        [facade._committed(1), replace(facade._committed(2), excluded=2), replace(facade._committed(3), excluded=4)],
    )
    result, _ = facade._run_trainer(_recipe(tmp_path, steps=3), runtime)
    assert runtime.initial == [(_ids(0, 2), 2), (_ids(2, 4), 4), (_ids(5, 7), 7)]
    assert pulls == _ids(0, 9)
    manifest = _manifest(tmp_path)
    delivered = [[s.sample_id for s in batch] for batch in runtime.received_sample_batches]
    assert delivered == [_ids(0, 2), _ids(2, 5), _ids(5, 9)]
    assert [row["sample_ids"] for row in manifest["step_results"]] == delivered
    assert [
        (s["candidate_groups"], s["refill_groups"], s["candidate_budget_exhausted"]) for s in manifest["step_results"]
    ] == [(2, 0, False), (3, 1, False), (4, 2, True)]
    assert manifest["totals"] == {"accepted": 12, "excluded": 6, "pending": 0}
    assert result.steps == result.final_policy_version == 3
    assert runtime.close_calls == 1


@pytest.mark.parametrize(("count", "requested"), [(2, 1), (3, 2)])
def test_refill_accepts_a_short_or_empty_tail_without_wrapping(tmp_path, pulls, count, requested):
    step = replace(facade._committed(1), accepted=2, excluded=2 * count - 2)
    runtime = _Runtime([(requested,)], [step])
    result, _ = facade._run_trainer(_recipe(tmp_path, count=count), runtime)
    assert result.steps == 1 and runtime.close_calls == 1
    assert [s.sample_id for s in runtime.received_sample_batches[0]] == _ids(0, count)
    assert pulls == _manifest(tmp_path)["step_results"][0]["sample_ids"] == _ids(0, count)


def test_initial_draw_still_requires_the_full_target(tmp_path, pulls):
    runtime = _Runtime([], [])
    with pytest.raises(RuntimeError, match="exhausted"):
        facade._run_trainer(_recipe(tmp_path, count=1), runtime)
    assert pulls == _ids(0, 1)
    assert runtime.initial == [] and runtime.close_calls == 1


@pytest.mark.parametrize(("cap", "requests", "consumed"), [(3, (2,), 2), (4, (1, 1), 3), (3, (True,), 2), (3, (0,), 2)])
def test_illegal_or_repeated_refill_fails_before_pulling_more_samples(tmp_path, pulls, cap, requests, consumed):
    runtime = _Runtime([requests], [])
    with pytest.raises(ValueError, match="refill"):
        facade._run_trainer(_recipe(tmp_path, cap=cap), runtime)
    assert pulls == _ids(0, consumed)
    assert runtime.close_calls == 1


def test_count_closure_uses_consumed_groups_even_if_runtime_claims_the_target(tmp_path, pulls):
    runtime = _Runtime([(1,)], [facade._committed(1)])
    with pytest.raises(ValueError, match="closure.*expected 6"):
        facade._run_trainer(_recipe(tmp_path), runtime)
    manifest = _manifest(tmp_path)
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert manifest["final_policy_version"] == 0
    assert manifest["step_results"][0]["sample_ids"] == pulls == _ids(0, 3)
    assert runtime.close_calls == 1


def test_interrupt_after_refill_keeps_attempted_ids_without_claiming_a_commit(tmp_path, pulls):
    interrupt = KeyboardInterrupt("cancelled after refill")
    runtime = _Runtime([(1,)], [], step_error=interrupt)
    with pytest.raises(KeyboardInterrupt) as raised:
        facade._run_trainer(_recipe(tmp_path), runtime)
    assert raised.value is interrupt
    manifest = _manifest(tmp_path)
    (record,) = manifest["step_results"]
    assert record["state"] == "failed" and not record["optimizer_updated"]
    assert record["sample_ids"] == pulls == _ids(0, 3)
    assert manifest["final_policy_version"] == 0
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert runtime.close_calls == 1 and runtime.events[-1] == ("close",)


def test_second_refill_read_failure_preserves_the_first_extra_id(tmp_path, pulls, monkeypatch):
    failure = OSError("second refill sample unreadable")
    build = facade._RecordingDataset.Config.build

    def broken_stream(self):
        yield from build(self)
        raise failure

    monkeypatch.setattr(facade._RecordingDataset.Config, "build", broken_stream)
    runtime = _Runtime([(2,)], [])
    with pytest.raises(OSError) as raised:
        facade._run_trainer(_recipe(tmp_path, count=3), runtime)
    assert raised.value is failure
    assert runtime.initial == [(_ids(0, 2), 2)]
    manifest = _manifest(tmp_path)
    (record,) = manifest["step_results"]
    assert record["sample_ids"] == pulls == _ids(0, 3)
    assert record["state"] == "failed" and not record["optimizer_updated"]
    assert manifest["final_policy_version"] == 0
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert runtime.close_calls == 1


def test_empty_budget_counts_whole_steps_including_all_rejected_refills(tmp_path, pulls, caplog):
    config = _recipe(
        tmp_path, cap=3, schedule=SyncConfig(max_consecutive_empty_steps=1, zero_variance_warning_threshold=1)
    )
    empty = replace(
        facade._empty_step(),
        excluded=6,
        rewards={f"preflight-{i}": (1.0, 1.0) for i in range(3)},
        rollout_metrics=facade._summarize_with_truncation(0, (1.0,) * 6),
    )
    runtime = _Runtime([(1,), (1,)], [empty, empty])
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="max_consecutive_empty_steps"):
        facade._run_trainer(config, runtime)
    (warning,) = [r.message for r in caplog.records if "zero-variance" in r.message]
    assert "6 eligible siblings" in warning
    manifest = _manifest(tmp_path)
    assert [s["sample_ids"] for s in manifest["step_results"]] == [_ids(0, 3), _ids(3, 6)]
    assert manifest["totals"] == {"accepted": 0, "excluded": 12, "pending": 0}
    assert manifest["final_policy_version"] == 0 and manifest["failures"][0]["index"] == 1
    assert pulls == _ids(0, 6) and runtime.close_calls == 1


def test_resume_uses_consumed_cursor_including_rejects_instead_of_fixed_draw_width(tmp_path, pulls):
    initial = dict(policy_version=1, step_serial=1, data_cursor=3, totals=dict(accepted=4, excluded=2, pending=0))
    runtime = _Runtime([(1,)], [replace(facade._committed(2), excluded=2)], initial_state=initial)
    result, _ = facade._run_trainer(_recipe(tmp_path, steps=2), runtime)
    assert result.steps == 1 and result.final_policy_version == 2
    assert runtime.initial == [(_ids(3, 5), 5)]
    manifest = _manifest(tmp_path)
    assert manifest["initial_data_cursor"] == 3
    (record,) = manifest["step_results"]
    assert record["index"] == 1 and record["sample_ids"] == _ids(3, 6)
    assert manifest["totals"] == {"accepted": 8, "excluded": 4, "pending": 0}
    assert pulls == _ids(0, 6) and runtime.close_calls == 1


def test_resume_preserves_the_consecutive_empty_budget_across_refilled_steps(tmp_path, pulls):
    # One effective step and one empty step had each consumed three prompts.
    initial = dict(
        policy_version=1,
        step_serial=2,
        data_cursor=6,
        totals=dict(accepted=4, excluded=8, pending=0),
        consecutive_empty=1,
    )
    config = _recipe(tmp_path, cap=3, steps=2, schedule=SyncConfig(max_consecutive_empty_steps=1))
    runtime = _Runtime([(1,)], [replace(facade._empty_step(1), excluded=6)], initial_state=initial)
    with pytest.raises(RuntimeError, match="max_consecutive_empty_steps"):
        facade._run_trainer(config, runtime)
    assert runtime.initial == [(_ids(6, 8), 8)]
    manifest = _manifest(tmp_path)
    (record,) = manifest["step_results"]
    assert record["index"] == 2 and record["sample_ids"] == _ids(6, 9)
    assert not record["optimizer_updated"] and manifest["final_policy_version"] == 1
    assert manifest["totals"] == {"accepted": 4, "excluded": 14, "pending": 0}
    assert pulls == _ids(0, 9) and runtime.close_calls == 1


def test_complete_resume_never_opens_the_training_stream(tmp_path, pulls):
    initial = dict(policy_version=1, step_serial=1, data_cursor=3, totals=dict(accepted=4, excluded=2, pending=0))
    runtime = _Runtime([], [], initial_state=initial)
    result, _ = facade._run_trainer(_recipe(tmp_path), runtime)
    assert result.steps == 0 and result.final_policy_version == 1
    assert pulls == runtime.initial == [] and runtime.close_calls == 1
