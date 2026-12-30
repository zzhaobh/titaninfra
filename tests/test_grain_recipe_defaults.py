"""Compare omitted Grain choices with explicit recipes through planning and delivery."""

import json
import runpy
import sys
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import ClusterConfig, StreamConfig, TrainConfig, preflight
from titaninfra.config.data import resolve_mix_unit, validate_scheduling_combination, validate_streams_mixing_mode
from titaninfra.planning.inputs import InputPlan, resolve_grain_training


def _message(local="chat.jsonl", **options):
    return StreamConfig(local=local, data_type="messages", add_bos_eos=False, **options)


def _prepared_bytes(stream, **overrides):
    schedule = dict(source_records=4, seq_len=64, steps=8, target=64, mode="infinite", shuffle=False, streams=[stream])
    return InputPlan.prepared_row_bytes(stream, **(schedule | overrides))


@pytest.mark.parametrize("packing", ["no_pack", "full_sample"])
def test_materialization_reserves_one_pass_without_reading_or_changing_the_recipe(packing):
    stream = _message("unopened.jsonl", pack_strategy=packing, thinking_scale=0.25)
    before = stream.replay_options(mode="json")
    one_pass = 4 * (4096 + 64 * 64)
    assert _prepared_bytes(stream, steps=4) is None
    assert _prepared_bytes(stream, steps=4, target=128) == _prepared_bytes(stream, steps=100) == one_pass
    assert _prepared_bytes(stream, source_records=8, seq_len=128, steps=32, target=128) == 8 * (4096 + 64 * 128)
    assert stream.replay_options(mode="json") == before

    finite = _message(pack_strategy=packing, repeat=3)
    assert _prepared_bytes(finite, mode="strict", steps=None) == one_pass
    assert _prepared_bytes(finite, mode="strict", steps=None, shuffle=True) is None
    assert _prepared_bytes(finite, mode="strict") is None
    assert _prepared_bytes(finite) is None
    assert _prepared_bytes(finite, mode="strict", steps=None, streams=[finite, _message("b", choose=4)]) is None


def test_materialization_uses_normalized_per_stream_demand():
    high = _message("a", proportion=0.375)
    low = _message("b", proportion=0.125)
    disabled = _message("c", proportion=0)
    mixed = [low, high, disabled]
    assert _prepared_bytes(high, streams=mixed) == _prepared_bytes(_message())
    assert _prepared_bytes(low, streams=mixed) is None
    assert _prepared_bytes(disabled, streams=mixed) is None
    assert _prepared_bytes(high, streams=[low]) is None
    assert _prepared_bytes(high, streams=[high, _message("other")]) is None


def test_unknown_or_live_inputs_remain_streaming():
    stream = _message()
    for schedule in (
        {"source_records": None}, {"source_records": 0}, {"target": None}, {"steps": None},
        {"shuffle": True}, {"mode": "strict"}, {"mode": "drop_last"},
    ):
        assert _prepared_bytes(stream, **schedule) is None
    for quota in ({"choose": 4}, {"repeat": 1}, {"repeat": 2.5}):
        assert _prepared_bytes(_message(**quota), mode="strict", steps=None) is None
    for live in (
        StreamConfig(local="text.jsonl"), _message(resolution_policy={}),
        _message(validate_template_alignment=True), _message("cache", remote="s3://bucket/source"),
    ):
        assert _prepared_bytes(live) is None


@pytest.mark.parametrize("quota", [{"choose": 3}, {"repeat": 1.5}])
@pytest.mark.parametrize("images", [False, True])
def test_finite_sft_omission_matches_explicit_without_mutating_recipe(quota, images):
    from titaninfra.engine.pretrain import _infer_stage

    streams = [_message(resolution_policy={} if images else None, **quota)]
    train = recipe()
    before = train.model_dump_json(), train.model_fields_set.copy(), streams[0].model_dump_json()
    resolved = resolve_grain_training(train, streams)
    explicit = recipe(grain_budget_policy="cumulative", grain_end_policy="strict")
    assert _infer_stage(streams) == "sft" and streams[0].pack_strategy == "full_sample"
    assert resolved == explicit and "steps" not in resolved.model_fields_set
    assert resolve_grain_training(resolved, streams) is resolved
    assert resolve_mix_unit(streams, resolved.mix_unit) == "row"
    validate_scheduling_combination(streams, resolved)
    assert before == (train.model_dump_json(), train.model_fields_set, streams[0].model_dump_json())


def test_grain_budget_roundtrip_and_preflight_with_or_without_streams():
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    cluster = ClusterConfig(gpus_per_node=1)
    train = recipe()
    streams = [_message(choose=3), _message("extra.jsonl", choose=7)]
    plain = preflight(model=model, train=train, cluster=cluster).require_valid()
    assert plain.inputs.budget_policy == "exact"
    assert any("stream metadata" in reason for reason in plain.inputs.pending)
    explicit = train.model_copy(update={"grain_budget_policy": "cumulative"})
    reference = preflight(model=model, train=explicit, cluster=cluster)
    for request in (train, TrainConfig.model_validate_json(train.model_dump_json())):
        assert "grain_budget_policy" not in request.model_fields_set
        inferred = preflight(model=model, train=request, streams=streams, cluster=cluster)
        assert inferred.require_valid().inputs == reference.require_valid().inputs
        assert inferred.recipe_sha256 == reference.recipe_sha256
        assert inferred.require_valid().inputs.budget_policy == "cumulative"
    old = TrainConfig.from_manifest(train.model_dump() | {"grain_budget_policy": "exact"})
    assert resolve_grain_training(old, streams) is old
    assert preflight(model=model, train=old, cluster=cluster, streams=streams).require_valid().inputs == plain.inputs


def test_direct_and_admitted_training_bind_the_same_sft_budget(tmp_path, monkeypatch):
    from titaninfra import OfflineTrainer
    from titaninfra.engine import pretrain

    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = recipe()
    streams = [_message(str(tmp_path / "messages.jsonl"), repeat=1)]
    plan = preflight(cluster=ClusterConfig(gpus_per_node=1), model=model, train=train, streams=streams)
    candidate = plan.require_valid()
    assert plan.explain(model=model, train=train, streams=streams).global_batch_size.resolved == candidate.inputs.token_target
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    launch = Mock()
    monkeypatch.setattr(pretrain, "run_train", launch)
    OfflineTrainer(model, train, streams).run()
    direct = launch.call_args.args[1]
    assert direct.grain_budget_policy == "cumulative" and "_binding" not in launch.call_args.kwargs
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    OfflineTrainer(model, train, streams).run()
    assert launch.call_args.args[1] == direct
    assert launch.call_args.kwargs["_binding"][0] == candidate
    assert "grain_budget_policy" not in train.model_fields_set


def test_rollout_inputs_do_not_create_a_grain_request():
    from tests.rl.public_config_fixtures import _make_config

    rl = _make_config()
    streams = [_message(choose=2)]
    assert not rl.train.uses_grain and resolve_grain_training(rl.train, streams) is rl.train
    with pytest.raises(ValueError, match="streams"):
        preflight(cluster=ClusterConfig(gpus_per_node=3), rl=rl, streams=streams)


@pytest.mark.parametrize(
    "settings",
    [
        {"grain_budget_policy": "exact"}, {"steps": 100}, {"grain_end_policy": "drop_last"},
        {"grain_end_policy": "infinite"}, {"resume_from": "step-2"}, {"initial_load_path": "run/checkpoints"},
        {"data_loading": "full_preload"},
    ],
)
def test_budget_never_overrides_explicit_choices_or_full_restarts(settings):
    train = recipe(**settings)
    assert resolve_grain_training(train, [_message(repeat=1)]) is train


def test_model_only_load_starts_a_new_quota_and_invalid_mixes_are_not_repaired():
    train = recipe(initial_load_path="base", initial_load_in_hf=True)
    message = _message(repeat=1)
    assert resolve_grain_training(train, [message]).grain_budget_policy == "cumulative"
    conflict = [message, _message("extra.jsonl", choose=2)]
    assert resolve_grain_training(train, conflict) is train
    with pytest.raises(ValueError, match="proportion / repeat / choose"):
        validate_streams_mixing_mode(conflict)
    for streams in ([], [_message()], [_message(pack_strategy="no_pack", repeat=1)], [StreamConfig(local="x", choose=3)]):
        assert resolve_grain_training(train, streams) is train
    with pytest.raises(ValueError, match="hard_truncate"):
        _message(pack_strategy="hard_truncate", repeat=1)


def test_fixed_steps_keep_stage_packing_and_saved_mixing_unit():
    from titaninfra.engine.pretrain import _infer_stage

    train = recipe(steps=4)
    text = StreamConfig(local="text", proportion=0.75)
    chat = _message(proportion=0.25)
    assert (text.pack_strategy, chat.pack_strategy) == ("hard_truncate", "full_sample")
    for streams, stage in (([text], "pretrain"), ([chat], "sft"), ([text, chat], "cpt")):
        assert _infer_stage(streams) == stage
        assert resolve_grain_training(train, streams) is train
        assert train.grain_end_policy == "strict" and train.grain_budget_policy == "exact"
    assert resolve_mix_unit([text, chat], train.mix_unit) == "input_tokens"
    assert resolve_mix_unit([text, chat], "row") == "row"
    assert resolve_mix_unit([text, chat], train.mix_unit, saved="row") == "row"
    with pytest.raises(ValueError, match="saved mix_unit"):
        resolve_mix_unit([text, chat], "input_tokens", saved="row")


def test_finite_delivery_and_next_update_match_explicit_reference(tmp_path, caplog):
    from tests.test_grain_loader_cumulative import build, consume
    from tests.test_grain_unified_mix import ASSETS
    from titaninfra.engine.grain import data_loaders

    path = tmp_path / "chat.jsonl"
    rows = [
        {"id": i, "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": " yes" * n}]}
        for i, n in enumerate((25, 512, 23, 24, 25, 22, 24))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = recipe(seq_len=64, global_batch_size=1)
    stream = _message(str(path), family="qwen3", tokenizer_name="qwen3", repeat=1)
    spec = SimpleNamespace(vocab_size=152064)
    resolved = resolve_grain_training(train, [stream])
    cfg, _ = data_loaders([stream], resolved, model, ASSETS, spec)
    explicit = train.model_copy(update={"grain_budget_policy": "cumulative", "grain_end_policy": "strict"})
    full = stream.model_copy(update={"pack_strategy": "full_sample"})
    reference, _ = data_loaders([full], explicit, model, ASSETS, spec)
    with build(cfg) as actual, build(reference) as expected:
        assert actual.main_steps == expected.main_steps > 1
        assert "dropping overlength SFT" in caplog.text
        first = consume(actual)
        assert first == consume(expected)
        actual.commit(0)
        expected.commit(0)
        assert actual.state_dict() == expected.state_dict()
        with build(cfg) as resumed:
            resumed.load_state_dict(actual.state_dict())
            seen = first.global_trajectories
            for step in range(1, expected.main_steps):
                update = consume(resumed)
                assert update == consume(expected)
                assert 0 < update.global_loss_tokens < update.global_input_tokens
                seen += update.global_trajectories
                resumed.commit(step)
                expected.commit(step)
                assert resumed.state_dict() == expected.state_dict()
            assert seen == len(rows) - 1 and resumed.prepare_step() is None


def _check_recipe_mask(model, **options):
    assert model.attn_mask_type == "block_causal"
    default = preflight(model=model, **options)
    explicit = preflight(model=model.model_copy(update={"attn_mask_type": "block_causal"}), **options)
    assert default.require_valid() == explicit.require_valid()
    assert default.recipe_sha256 == explicit.recipe_sha256


@pytest.mark.parametrize(
    "module",
    [
        "recipes.inkling2_mini.pretrain",
        "recipes.inkling2_mini.pretrain_adamw",
        "recipes.inkling2_mini.sft",
        "recipes.inkling2_mini.sft_adamw",
        "recipes.kimi_vl.sft_dist_muon",
    ],
)
def test_recipe_mask_matches_explicit_document_isolation(module, monkeypatch):
    import titaninfra

    cfg = import_module(module)
    options = dict(train=cfg.train, streams=cfg.streams, cluster=cfg.cluster)
    _check_recipe_mask(cfg.model, **options)
    with pytest.raises(ValueError, match="block[_-]causal"):
        preflight(model=cfg.model.model_copy(update={"attn_mask_type": "causal"}), **options).require_valid()

    # Exercise the script's own preflight with the same streams it hands to the trainer.
    check, trainer = Mock(wraps=preflight), Mock()
    monkeypatch.setattr(titaninfra.config, "preflight", check)
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", trainer)
    monkeypatch.setattr(sys, "argv", [cfg.__file__])
    monkeypatch.setenv("WORLD_SIZE", str(cfg.cluster.nodes * cfg.cluster.gpus_per_node))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(cfg.cluster.gpus_per_node))
    runpy.run_path(cfg.__file__, run_name="__main__")
    check.assert_called_once_with(model=cfg.model, **options)
    trainer.assert_called_once_with(model=cfg.model, train=cfg.train, streams=cfg.streams)


@pytest.mark.parametrize("module", ["examples.pretrain", "examples.sft"])
def test_qwen_recipe_mask_preserves_explicit_causal_for_separate_rows(module):
    model, train, streams = import_module(module).build_config()
    options = dict(train=train, cluster=ClusterConfig(gpus_per_node=1))
    _check_recipe_mask(model, streams=streams, **options)
    causal = model.model_copy(update={"attn_mask_type": "causal"})
    with pytest.raises(ValueError, match="causal requires explicit no_pack"):
        preflight(model=causal, streams=streams, **options).require_valid()
    rows = [stream.model_copy(update={"pack_strategy": "no_pack"}) for stream in streams]
    saved = type(model).model_validate_json(causal.model_dump_json())
    assert saved.attn_mask_type == "causal"
    restored = preflight(model=saved, streams=rows, **options)
    restored.require_valid()
    assert restored.recipe_sha256 == preflight(model=causal, streams=rows, **options).recipe_sha256
    assert restored.recipe_sha256 != preflight(model=model, streams=rows, **options).recipe_sha256
