"""Keep Mini's native loader, storage and rollout settings when enabling a detached draft."""

import pytest

from recipes.inkling2_mini import pretrain, sft
from titaninfra.config import DistMuonConfig, MTPConfig, SyncConfig, TrainConfig, preflight
from titaninfra.config._grain import validate_dist_muon_stream, validate_grain_record_batch
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.config.mtp import validate_mtp

_DRAFT = MTPConfig(raw_model_path="/models/mini")


@pytest.mark.parametrize(
    "recipe,packing",
    [(pretrain, "hard_truncate"), (sft, "full_sample"), (sft, "no_pack")],
)
def test_detached_mtp_at_native_grain_size(recipe, packing):
    model, train = recipe.model, recipe.train
    (stream,) = recipe.streams
    finite = packing == "no_pack"
    if finite:
        # The finite record schedule derives steps from the quota. Setting
        # steps=87 explicitly would exercise an unrelated admission failure.
        fields = {k: getattr(train, k) for k in train.model_fields_set - {"steps"}}
        train = TrainConfig(**(fields | {"grain_end_policy": "strict", "seq_len": 3840}))
        stream = stream.model_copy(update={"pack_strategy": "no_pack", "choose": 1392})
        assert "steps" not in train.model_fields_set
        assert divmod(stream.choose, train.global_batch_size) == (87, 0)

    assert train.mtp is None and train.uses_grain
    assert (train.local_batch_size, train.global_batch_size) == (2, 16)
    assert isinstance(train.optimizer, DistMuonConfig)
    assert stream.pack_strategy.value == packing
    assert (stream.resolution_policy is not None) == (recipe is sft)
    baseline = preflight(model=model, train=train, cluster=recipe.cluster).require_valid()
    assert baseline.mesh.dp == model.ep == 8
    assert train.seq_len == (3840 if finite else 2048)
    assert baseline.inputs.token_target == train.global_batch_size * train.seq_len
    validate_scheduling_combination([stream], train)
    validate_grain_record_batch(model, train, [stream], dp=baseline.mesh.dp)
    validate_dist_muon_stream(model, train, stream)

    original = train.model_dump_json()
    disabled = train.model_copy(update={"mtp": None})
    enabled = train.model_copy(update={"mtp": _DRAFT})
    # A filtered TrainConfig dump serializes sparse logging inputs. Compare
    # full resolved schedules on both sides, including inherited defaults.
    assert disabled.model_dump() == train.model_dump()
    assert enabled.model_dump() == disabled.model_dump() | {"mtp": _DRAFT.model_dump()}
    assert enabled.model_fields_set == disabled.model_fields_set == train.model_fields_set | {"mtp"}
    validate_scheduling_combination([stream], enabled)
    validate_grain_record_batch(model, enabled, [stream], dp=baseline.mesh.dp)
    plan = preflight(model=model, train=enabled, cluster=recipe.cluster).require_valid()
    assert plan.mesh == baseline.mesh and plan.inputs == baseline.inputs
    validate_mtp(model, enabled, enabled.mtp, streams=[stream])
    validate_dist_muon_stream(model, enabled, stream)
    with pytest.raises(ValueError, match="local_batch_size"):
        validate_mtp(model, enabled.model_copy(update={"local_batch_size": 4}), enabled.mtp, streams=[stream])
    assert train.model_dump_json() == original


def test_text_grpo_accepts_the_draft_without_speculation_or_optimizer_changes():
    from recipes.inkling2_mini import grpo

    original = grpo.config
    before = original.model_dump_json()
    enabled = original.model_copy(update={"mtp": _DRAFT})
    assert enabled.mtp == _DRAFT and enabled.train.mtp is None
    assert enabled.model_dump(exclude={"mtp"}) == original.model_dump()
    assert enabled.generator.inkling2_dspark is None
    assert isinstance(enabled.train.optimizer, DistMuonConfig)
    assert enabled.algorithm.expert_replay.num_route_layers == 48
    preflight(rl=enabled, cluster=grpo.cluster).require_valid()
    with pytest.raises(ValueError, match="RLConfig.mtp"):
        enabled.model_copy(update={"train": {"mtp": _DRAFT}})
    assert original.model_dump_json() == before


def test_text_grpo_isolates_the_draft_trim_guard_from_the_image_guard():
    from recipes.inkling2_mini import grpo

    trimmed = grpo.config.model_copy(update={"max_num_documents": None, "packed_trim_alignment": 128})
    preflight(rl=trimmed, cluster=grpo.cluster).require_valid()
    with pytest.raises(ValueError, match="mtp requires single-turn.*packed trimming"):
        trimmed.model_copy(update={"mtp": _DRAFT})
    assert trimmed.packed_trim_alignment == 128 and trimmed.max_num_documents is None


@pytest.mark.parametrize("pack_trim", [False, True])
def test_image_grpo_can_train_detached_draft_without_enabling_serving(tmp_path, pack_trim):
    from recipes.inkling2_mini import grpo

    ids = [f"geometry3k:train:{i}" for i in (5, 2, 0, 8)]
    recipe = grpo.geometry3k_config(path="/training", train_ids=ids, output=str(tmp_path))
    if pack_trim:
        recipe = recipe.model_copy(update={"max_num_documents": None, "packed_trim_alignment": 128})
    assert recipe.mtp is recipe.train.mtp is recipe.generator.inkling2_dspark is None
    assert recipe.generator.image_inputs and recipe.generator.stop_token_ids == (199999,)
    assert recipe.environment.dataset_kwargs["train_ids"] == ids
    assert isinstance(recipe.schedule, SyncConfig) and recipe.environment.max_turns == 1
    assert isinstance(recipe.train.optimizer, DistMuonConfig)
    assert recipe.algorithm.expert_replay.enabled and recipe.algorithm.expert_replay.num_route_layers == 48
    preflight(rl=recipe, cluster=grpo.cluster).require_valid()
    before = recipe.model_dump_json()
    validate_mtp(recipe.model, recipe.train, _DRAFT, rl=True)
    if pack_trim:
        with pytest.raises(ValueError, match="packed trimming"):
            recipe.model_copy(update={"mtp": _DRAFT})
    else:
        enabled = recipe.model_copy(update={"mtp": _DRAFT})
        assert enabled.model_dump(exclude={"mtp"}) == recipe.model_dump()
        assert enabled.generator.inkling2_dspark is None
        assert enabled.algorithm.expert_replay.num_route_layers == 48
        preflight(rl=enabled, cluster=grpo.cluster).require_valid()
        with pytest.raises(ValueError, match="Mini Base requires EOS 199999"):
            enabled.model_copy(update={"generator": {"inkling2_dspark": "factory"}})
    assert recipe.model_dump_json() == before
