"""Validate pipeline sizing before launch and check the pinned engine's split."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ModelConfig
from titaninfra.config._pipeline import validate_pipeline_batch, validate_pipeline_stages


def _model(**fields):
    return make_test_model_config(name="qwen3/8B", **fields)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("num_pp_microbatches", True),
        ("num_pp_microbatches", 0),
        ("num_pp_microbatches", -1),
        ("num_pp_microbatches", 2),
        ("pipeline_parallel_layers_per_stage", 0),
        ("pipeline_parallel_layers_per_stage", 1),
        ("pipeline_parallel_first_stage_less_layers", -1),
        ("pipeline_parallel_last_stage_less_layers", 0),
        ("pipeline_parallel_schedule", "GPipe"),
        ("pipeline_parallel_schedule", "PipelineScheduleMulti"),
        ("pipeline_parallel_schedule", "custom"),
        ("pipeline_parallel_max_outstanding_sends", 1),
        ("pp_max_unsharded_active_stages", 2),
        ("pp_num_unshard_lookahead_factor", "full"),
    ],
)
def test_pipeline_assignments_and_copies_are_atomic(field, bad):
    model = _model()
    before = model.model_dump_json()
    with pytest.raises(ValidationError, match=field):
        setattr(model, field, bad)
    with pytest.raises(ValidationError, match=field):
        model.model_copy(update={field: bad})
    assert model.model_dump_json() == before
    assert ModelConfig.model_validate_json(before) == model


def test_slot_divisor_uses_each_microbatch_before_sharding():
    model = _model(pp=2, num_pp_microbatches=4, tp=4, cp=2)
    train = make_test_train_config(data_loading="full_preload", seq_len=16)
    validate_pipeline_batch(model, train)
    odd = train.model_copy(update={"seq_len": 18})
    with pytest.raises(ValueError, match="18 tokens.*divisible by 8.*model.cp=2.*model.tp=4"):
        validate_pipeline_batch(model, odd)
    no_sp = model.model_copy(update={"enable_sequence_parallel": False})
    validate_pipeline_batch(no_sp, odd)
    with pytest.raises(ValueError, match="divisible by 2"):
        validate_pipeline_batch(no_sp, train.model_copy(update={"seq_len": 17}))
    # Two short sequences still form one microbatch with 16 physical slots.
    validate_pipeline_batch(model, train.model_copy(update={"local_batch_size": 2, "seq_len": 8}))


def test_in_memory_global_budget_uses_actual_dp_and_schedule_width():
    model = _model(pp=2, num_pp_microbatches=4)
    train = make_test_train_config(data_loading="full_preload", local_batch_size=2, global_batch_size=24)
    validate_pipeline_batch(model, train, dp_degree=3)
    with pytest.raises(ValueError, match="train.global_batch_size=24.*model.num_pp_microbatches.*16"):
        validate_pipeline_batch(model, train, dp_degree=2)
    with pytest.raises(ValueError, match="train.global_batch_size"):
        validate_pipeline_batch(model.model_copy(update={"dp_shard": 2}), train)
    validate_pipeline_batch(model, train.model_copy(update={"global_batch_size": -1}), dp_degree=2)
    # Grain accounts for valid tokens and RL counts rollouts, both with variable padding.
    plain = _model(dp_shard=4)
    dynamic = make_test_train_config(local_batch_size=2, global_batch_size=3)
    validate_pipeline_batch(plain, dynamic)
    rollout = _make_config().train.model_copy(update={"local_batch_size": 2, "global_batch_size": 3})
    assert rollout.receives_rollouts and not rollout.uses_grain
    validate_pipeline_batch(plain, rollout, stage="rl")


def test_grain_rejects_incomplete_pipeline_before_opening_a_loader(monkeypatch):
    from titaninfra.engine import grain, pretrain

    monkeypatch.setattr(pretrain, "check_grain_runtime", lambda: pytest.fail("ran runtime setup"))
    with pytest.raises(ValueError, match="1F1B.*num_pp_microbatches >= 2"):
        pretrain.run_train(_model(pp=2), make_test_train_config(), [])
    # A modified upstream config must still fail before constructing the trainer.
    for overrides in (dict(pipeline_parallel_degree=2), dict(num_pp_microbatches=2)):
        config = SimpleNamespace(parallelism=SimpleNamespace(**overrides))
        with pytest.raises(ValueError, match="Grain requires model.pp=1.*num_pp_microbatches=1"):
            grain.build(config, None, None)


@pytest.mark.parametrize("schedule", ["Interleaved1F1B", "InterleavedZeroBubble"])
def test_interleaved_rounds_follow_torch_216(schedule):
    model = _model(pp=4, pipeline_parallel_schedule=schedule, num_pp_microbatches=10)
    validate_pipeline_batch(model, make_test_train_config())
    with pytest.raises(ValidationError, match="num_pp_microbatches=11.*2 rounds"):
        model.num_pp_microbatches = 11
    assert model.num_pp_microbatches == 10


def test_schedule_requirements_apply_when_binding_a_recipe():
    train = make_test_train_config()
    model = _model(pp=2)
    assert ModelConfig.model_validate_json(model.model_dump_json()) == model
    with pytest.raises(ValueError, match="1F1B.*num_pp_microbatches >= 2"):
        validate_pipeline_batch(model, train)
    validate_pipeline_batch(model.model_copy(update={"pipeline_parallel_schedule": "GPipe"}), train)
    with pytest.raises(ValidationError, match="Kimi K3.*loop-style"):
        make_test_model_config(name="kimi_k3/Kimi-K3", pp=2, pipeline_parallel_schedule="ZBVZeroBubble")
    with pytest.raises(ValidationError, match="inkling2_loop.*pp=1"):
        make_test_model_config(name="inkling2_loop/Mini", pp=2)


def test_valid_dualpipev_width_does_not_admit_grain_moe_pipeline():
    dual = make_test_model_config(
        name="deepseek_v3/16B", pp=2, ep=2, ep_backend="deepep", pipeline_parallel_schedule="DualPipeV"
    )
    legacy = make_test_train_config(data_loading="full_preload")
    with pytest.raises(ValueError, match="DualPipeV.*num_pp_microbatches >= 4"):
        validate_pipeline_batch(dual, legacy)
    ready = dual.model_copy(update={"num_pp_microbatches": 4})
    validate_pipeline_batch(ready, legacy)
    with pytest.raises(ValueError, match=r"streaming.*model\.pp=1.*dense AdamW"):
        validate_pipeline_batch(ready, make_test_train_config())


@pytest.mark.parametrize(
    ("schedule", "width", "stages"),
    [("1F1B", None, 2), ("GPipe", 6, 2), ("Interleaved1F1B", 3, 4), ("LoopedBFS", 2, 6), ("ZBVZeroBubble", None, 4)],
)
def test_pipeline_partition_matches_the_pinned_engine(schedule, width, stages):
    from torchtitan.distributed.pipeline_parallel import _generate_llm_fqn_per_model_part, _get_pipeline_metadata

    model = _model(
        pp=2,
        num_pp_microbatches=4,
        pipeline_parallel_schedule=schedule,
        pipeline_parallel_layers_per_stage=width,
        pipeline_parallel_first_stage_less_layers=2,
        pipeline_parallel_last_stage_less_layers=0,
    )
    restored = ModelConfig.model_validate_json(model.model_dump_json())
    spec = SimpleNamespace(layers=range(10))
    validate_pipeline_stages(restored, spec)
    parallelism = restored.to_torchtitan_parallelism_config()
    assert parallelism.num_pp_microbatches == 4
    assert parallelism.pipeline_parallel_schedule == schedule
    assert parallelism.pipeline_parallel_layers_per_stage == width
    metadata = _get_pipeline_metadata(SimpleNamespace(pp=2), parallelism, spec)
    assert metadata == (stages, 10, 2, 0)
    parts = _generate_llm_fqn_per_model_part(*metadata)
    assert parts[0][0] == "tok_embeddings" and parts[-1][-2:] == ["norm", "lm_head"]
    assert [name for part in parts for name in part if name.startswith("layers.")] == [f"layers.{i}" for i in range(10)]


@pytest.mark.parametrize(
    ("schedule", "width"), [("GPipe", 4), ("1F1B", 3), ("Interleaved1F1B", 6), ("ZBVZeroBubble", 2)]
)
def test_impossible_pipeline_splits_are_rejected_before_engine_setup(schedule, width):
    model = _model(
        pp=2, num_pp_microbatches=4, pipeline_parallel_schedule=schedule, pipeline_parallel_layers_per_stage=width
    )
    with pytest.raises(ValueError, match="layers_per_stage.*model.pp.*model.pipeline_parallel_schedule"):
        validate_pipeline_stages(model, SimpleNamespace(layers=range(10)))


@pytest.mark.parametrize(
    ("features", "reason"), [({"enable_weight_tying": True}, "tied input"), ({"mtp_layers": [1]}, "MTP layers")]
)
def test_unsupported_decoder_features_require_single_stage(features, reason):
    spec = SimpleNamespace(layers=range(4), **features)
    validate_pipeline_stages(_model(), spec)
    with pytest.raises(ValueError, match=f"model.pp=1.*{reason}"):
        validate_pipeline_stages(_model(pp=2, num_pp_microbatches=2), spec)


def test_empty_or_overweighted_pipeline_partitions():
    model = _model(pp=2, num_pp_microbatches=2, pipeline_parallel_first_stage_less_layers=4)
    with pytest.raises(ValueError, match="decoder with layers"):
        validate_pipeline_stages(model, SimpleNamespace())
    with pytest.raises(ValueError, match="first_stage_less_layers"):
        validate_pipeline_stages(model, SimpleNamespace(layers=range(2)))


def _looped(**fields):
    return _model(pp=2, num_pp_microbatches=2, pipeline_parallel_schedule="LoopedBFS", **fields)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("pipeline_parallel_max_outstanding_sends", 0),
        ("pipeline_parallel_max_outstanding_sends", True),
        ("pp_max_unsharded_active_stages", 0),
        ("pp_max_unsharded_active_stages", 1.5),
        ("pp_num_unshard_lookahead_factor", "dynamic"),
        ("pp_num_unshard_lookahead_factor", (1,)),
        ("pp_num_unshard_lookahead_factor", (True, 2)),
        ("pp_num_unshard_lookahead_factor", (0, 2)),
        ("pp_num_unshard_lookahead_factor", (1, 3)),
    ],
)
def test_multistage_options_reject_invalid_edits(field, bad):
    model = _looped()
    before = model.model_dump_json()
    with pytest.raises(ValidationError, match=field):
        setattr(model, field, bad)
    with pytest.raises(ValidationError, match=field):
        model.model_copy(update={field: bad})
    assert model.model_dump_json() == before


@pytest.mark.parametrize(
    "control",
    [
        {"pipeline_parallel_max_outstanding_sends": 1},
        {"pp_max_unsharded_active_stages": 2},
        {"pp_num_unshard_lookahead_factor": "full"},
        {"pp_num_unshard_lookahead_factor": (1, 2)},
    ],
)
def test_single_stage_schedule_does_not_ignore_multistage_options(control):
    for schedule in ("GPipe", "1F1B"):
        with pytest.raises(ValidationError, match="multi-stage.*model.pipeline_parallel_schedule"):
            _model(pp=2, num_pp_microbatches=2, pipeline_parallel_schedule=schedule, **control)


def test_unshard_distances_use_explicit_or_inferred_residency():
    model = _looped(pipeline_parallel_layers_per_stage=2, pp_num_unshard_lookahead_factor=(1, 3))
    validate_pipeline_stages(model, SimpleNamespace(layers=range(10)))  # Three stages per rank
    with pytest.raises(ValueError, match="pp_num_unshard_lookahead_factor.*pp_max_unsharded_active_stages=2"):
        validate_pipeline_stages(model, SimpleNamespace(layers=range(6)))
    with pytest.raises(ValidationError, match="pp_num_unshard_lookahead_factor.*pp_max_unsharded_active_stages=1"):
        model.pp_max_unsharded_active_stages = 1
    assert model.pp_max_unsharded_active_stages is None
    with pytest.raises(ValidationError, match="DualPipeV.*pp_max_unsharded_active_stages"):
        make_test_model_config(
            name="deepseek_v3/16B",
            pp=2,
            ep=2,
            ep_backend="deepep",
            pipeline_parallel_schedule="DualPipeV",
            num_pp_microbatches=4,
            pp_max_unsharded_active_stages=1,
        )


def _build_looped_schedule(parallelism):
    """Lower a real six-stage schedule on CPU without creating a process group."""
    from torchtitan.distributed.pipeline_parallel import _build_pipeline_schedule

    stages = [SimpleNamespace(group_rank=0, group_size=2, num_stages=6, stage_index=i, submod=None) for i in (0, 2, 4)]
    return _build_pipeline_schedule(
        parallelism=parallelism, num_microbatches=parallelism.num_pp_microbatches, stages=stages, loss_fn=lambda: None
    )


@pytest.mark.parametrize(
    ("controls", "initial_unshards"),
    [
        ({}, (2, 3)),
        ({"pp_num_unshard_lookahead_factor": "full"}, (3, 3)),
        ({"pp_max_unsharded_active_stages": 1}, (1, 1)),
        (
            {
                "pp_max_unsharded_active_stages": 2,
                "pp_num_unshard_lookahead_factor": (1, 2),
                "pipeline_parallel_max_outstanding_sends": 2,
            },
            (1, 2),
        ),
    ],
)
def test_pinned_schedule_issues_rank_specific_prefetches_and_bounds_sends(controls, initial_unshards):
    from torch.distributed.pipelining import schedules

    model = _looped(pipeline_parallel_layers_per_stage=2).model_copy(update=controls)
    restored = ModelConfig.model_validate_json(model.model_dump_json())
    assert restored == model
    validate_pipeline_stages(restored, SimpleNamespace(layers=range(10)))
    schedule = _build_looped_schedule(restored.to_torchtitan_parallelism_config())
    assert schedule._max_active_stages == (model.pp_max_unsharded_active_stages or 3)
    assert schedule._max_outstanding_sends == model.pipeline_parallel_max_outstanding_sends
    for rank, expected in enumerate(initial_unshards):
        actions = schedule.pipeline_order_with_comms[rank]
        first_compute = next(i for i, action in enumerate(actions) if action.is_compute_op)
        assert sum(a.computation_type == schedules.UNSHARD for a in actions[:first_compute]) == expected
        pending = 0
        for action in actions:
            if action.computation_type in (schedules.SEND_F, schedules.SEND_B):
                pending += 1
            elif action.computation_type in (schedules.WAIT_SEND_F, schedules.WAIT_SEND_B):
                pending -= 1
            if schedule._max_outstanding_sends is not None:
                assert 0 <= pending <= schedule._max_outstanding_sends
        assert pending == 0


def test_zero_send_limit_cannot_lower_the_first_inter_rank_send():
    from dataclasses import replace

    # TorchTitan's config accepts zero, but Torch 2.16 cannot post even the first send.
    raw = _looped(pipeline_parallel_layers_per_stage=2).to_torchtitan_parallelism_config()
    with pytest.raises(ValueError, match="Cannot satisfy max_outstanding_sends=0"):
        _build_looped_schedule(replace(raw, pipeline_parallel_max_outstanding_sends=0))
