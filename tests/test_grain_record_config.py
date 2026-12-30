"""Ordered finite message batches are opt-in through the existing Grain fields."""

from types import SimpleNamespace

import pytest

from recipes.inkling2_mini import sft
from tests.grain_train_support import recipe
from titaninfra.config import DSparkConfig, ResolutionPolicy, StreamConfig, TrainConfig, preflight
from titaninfra.config._grain import (
    validate_dist_muon_stream,
    validate_grain_decoder,
    validate_grain_record_batch,
)
from titaninfra.config.data import is_finite_record_stream, validate_scheduling_combination
from titaninfra.config.mtp import validate_mtp


def _train(**edits):
    options = {k: getattr(sft.train, k) for k in sft.train.model_fields_set if k != "steps"}
    return TrainConfig(**(options | {"grain_end_policy": "strict", "seq_len": 3840} | edits))


def _stream(**edits):
    return sft.streams[0].model_copy(update={"pack_strategy": "no_pack", "choose": 1392, **edits})


@pytest.mark.parametrize("quota", [{"choose": 1392}, {"choose": None, "repeat": 1}])
@pytest.mark.parametrize("width", [1920, 2048, 2112, 2176, 3840, 3968])
def test_loop_record_profile_and_reload(quota, width):
    train = _train(seq_len=width)
    stream = _stream(**quota)
    # The static plan has no streams. The loader must bind the layout again.
    candidate = preflight(model=sft.model, train=train, cluster=sft.cluster).require_valid()
    assert candidate.inputs.token_target == 16 * width
    for _ in range(2):
        assert "steps" not in train.model_fields_set
        assert stream.resolution_policy == sft.streams[0].resolution_policy
        assert is_finite_record_stream(stream)
        validate_scheduling_combination([stream], train, saved_mix_unit="row")
        validate_grain_record_batch(sft.model, train, [stream], dp=8)
        validate_dist_muon_stream(sft.model, train, stream)
        stream = StreamConfig.model_validate_json(stream.model_dump_json())
        train = TrainConfig.model_validate_json(train.model_dump_json())


@pytest.mark.parametrize("pp,dp", [(2, 8), (1, 3), (1, 16)])
def test_record_updates_require_pp1_and_complete_groups(pp, dp):
    with pytest.raises(ValueError, match="PP=1.*global_batch_size" if pp != 1 else "global_batch_size divisible"):
        validate_grain_record_batch(SimpleNamespace(pp=pp), _train(), [_stream()], dp=dp)


@pytest.mark.parametrize("dp,global_batch", [(4, 16), (8, 16), (8, 32)])
def test_ordered_records_accept_complete_accumulation_groups(dp, global_batch):
    train = _train(global_batch_size=global_batch, speculative=DSparkConfig(raw_model_path="/models/draft"))
    stream = _stream(choose=None, repeat=4)
    validate_grain_record_batch(sft.model, train, [stream], dp=dp)
    if dp == 8:
        plan = preflight(model=sft.model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
        assert plan.inputs.token_target == global_batch * train.seq_len
        assert "steps" not in train.model_fields_set
        validate_scheduling_combination([stream], train)
        validate_mtp(sft.model, train, train.speculative, streams=[stream])
        validate_dist_muon_stream(sft.model, train, stream)


@pytest.mark.parametrize(
    "edit,error",
    [
        ({"steps": 87}, "automatic steps"),
        ({"grain_end_policy": "infinite"}, "strict"),
        ({"shuffle": True}, "shuffle"),
        ({"moe_bias_schedule": {"calibration_steps": 1}}, "calibration"),
        ({"global_batch_size": -1}, "global_batch_size"),
        ({"local_batch_size": 3, "global_batch_size": 8}, "global_batch_size"),
    ],
)
def test_ordered_records_do_not_inherit_other_schedules(edit, error):
    train = recipe(grain_budget_policy="cumulative", **edit)
    with pytest.raises(ValueError, match=error):
        validate_scheduling_combination([_stream()], train)


def test_record_layout_does_not_expand_media_or_legacy_readers():
    with pytest.raises(ValueError, match="resolution_policy"):
        _stream(choose=None)
    with pytest.raises(ValueError, match="resolution_policy"):
        StreamConfig(local="text", pack_strategy="no_pack", choose=16, resolution_policy=ResolutionPolicy())
    image = _stream()
    for loading in ("streaming", "full_preload"):
        with pytest.raises(ValueError, match="image no_pack"):
            validate_scheduling_combination([image], recipe(data_loading=loading))
    with pytest.raises(ValueError, match="image no_pack"):
        validate_scheduling_combination([image, image.model_copy(update={"stream_id": "other"})], _train())
    with pytest.raises(ValueError, match="image no_pack"):
        validate_scheduling_combination(
            [image], recipe(grain_budget_policy="cumulative", val_streams=[image], eval_steps=1)
        )
    plain = _stream(resolution_policy=None)
    exact = recipe(shuffle=True)
    validate_scheduling_combination([plain], exact)
    validate_grain_record_batch(SimpleNamespace(pp=2), exact, [plain], dp=4)
    with pytest.raises(ValueError, match="one no_pack"):
        validate_scheduling_combination([plain, plain.model_copy(update={"stream_id": "other"})], _train())
    # The scheduler supports repeating text. Mini's DistMuon stream
    # contract still requires full_sample for a fixed-step SFT run.
    repeating = plain.model_copy(update={"choose": None})
    validate_scheduling_combination([repeating], sft.train)
    with pytest.raises(ValueError, match="full_sample"):
        validate_dist_muon_stream(sft.model, sft.train, repeating)
    with pytest.raises(ValueError, match="one no_pack"):
        validate_scheduling_combination([repeating], sft.train.model_copy(update={"grain_end_policy": "strict"}))


def test_original_full_sample_profiles_are_distinct_from_ordered_records():
    for train, stream in (
        (sft.train, sft.streams[0]),
        (_train(seq_len=2048), _stream(pack_strategy="full_sample")),
        (_train(), _stream(pack_strategy="full_sample")),
    ):
        assert not is_finite_record_stream(stream)
        validate_scheduling_combination([stream], train)
        validate_grain_record_batch(sft.model, train, [stream], dp=4)
        validate_dist_muon_stream(sft.model, train, stream)
    with pytest.raises(ValueError, match="native image resolution"):
        validate_dist_muon_stream(sft.model, _train(), _stream(resolution_policy=ResolutionPolicy()))


@pytest.mark.parametrize("depth", [None, 1, 64])
def test_loop_full_sample_image_draft_preserves_delivery_and_budget(depth):
    options = {} if depth is None else {"prefetch_depth": depth}
    train = _train(seq_len=16_384, speculative=DSparkConfig(raw_model_path="/models/draft"), **options)
    stream = _stream(pack_strategy="full_sample")
    model = sft.model
    candidate = preflight(model=model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    assert candidate.mesh.dp == candidate.mesh.ep == 8
    assert candidate.inputs.token_target == 16 * 16_384
    assert train.prefetch_depth == (2 if depth is None else depth)
    assert ("prefetch_depth" in train.model_fields_set) == (depth is not None)
    assert not train.shuffle and train.deterministic_training
    assert "steps" not in train.model_fields_set and stream.choose == 1392
    assert stream.resolution_policy == sft.streams[0].resolution_policy
    assert train.speculative.detached and not train.speculative.draft_only
    assert validate_grain_decoder(model, train, world_size=8, streams=[stream]) == "mini"
    validate_scheduling_combination([stream], train)
    validate_mtp(model, train, train.speculative, streams=[stream])
    validate_dist_muon_stream(model, train, stream)


def test_loop_full_sample_allows_seeded_shuffle_and_accumulation_but_records_keep_their_order():
    train = _train(
        seq_len=4096, global_batch_size=32, loss_num_chunks=4,
        deterministic_training=False, shuffle=True, shuffle_seed=271,
    )
    packed = _stream(pack_strategy="full_sample")
    plan = preflight(model=sft.model, train=train, streams=[packed], cluster=sft.cluster).require_valid()
    assert plan.inputs.token_target == train.global_batch_size * train.seq_len
    assert validate_grain_decoder(sft.model, train, world_size=8, streams=[packed]) == "mini"
    validate_scheduling_combination([packed], train)
    assert (train.shuffle, train.shuffle_seed, train.deterministic_training) == (True, 271, False)
    with pytest.raises(ValueError, match="shuffle"):
        validate_scheduling_combination([_stream()], train)
    validate_grain_record_batch(sft.model, train.model_copy(update={"shuffle": False}), [_stream()], dp=8)


@pytest.mark.parametrize("local,global_rows", [(1, 8), (2, 16)])
def test_record_delivery_is_independent_of_valid_full_matrix_layout(local, global_rows):
    model = sft.model.model_copy(update={"dp_replicate": 2, "dp_shard": 4, "ep": 4})
    train = _train(local_batch_size=local, global_batch_size=global_rows, loss_num_chunks=4)
    stream = _stream()
    plan = preflight(model=model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    assert plan.mesh.ep == 4 and plan.mesh.dp == 8
    assert validate_grain_decoder(model, train, world_size=8, streams=[stream]) == "mini"
    validate_grain_record_batch(model, train, [stream], dp=plan.mesh.dp)


@pytest.mark.parametrize(
    "edit,stream_edit,error",
    [
        ({"freeze_params": None}, {}, "freeze_params"),
        ({"grain_end_policy": "infinite"}, {}, "strict"),
        ({}, {"resolution_policy": ResolutionPolicy()}, "native image resolution"),
        ({}, {"tokenizer_name": None}, "explicit family and tokenizer_name"),
    ],
)
def test_dist_muon_image_contract_checked_at_preflight_and_launch(edit, stream_edit, error):
    train = _train(**edit)
    stream = _stream(pack_strategy="full_sample", **stream_edit)
    with pytest.raises(ValueError, match=error):
        preflight(model=sft.model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    with pytest.raises(ValueError, match=error):
        validate_grain_decoder(sft.model, train, world_size=8, streams=[stream])


def test_loop_finite_quota_does_not_accept_manual_steps():
    train = _train(steps=87)
    stream = _stream()
    with pytest.raises(ValueError, match="automatic steps"):
        preflight(model=sft.model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    with pytest.raises(ValueError, match="automatic steps"):
        validate_scheduling_combination([stream], train)


def test_other_vision_matrix_layouts_retain_full_sample():
    from recipes.kimi_vl import sft_dist_muon as kimi

    (native,) = kimi.streams
    validate_dist_muon_stream(kimi.model, kimi.train, native)
    with pytest.raises(ValueError, match="full_sample"):
        validate_dist_muon_stream(kimi.model, kimi.train, native.model_copy(update={"pack_strategy": "no_pack"}))
