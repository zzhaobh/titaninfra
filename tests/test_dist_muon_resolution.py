"""Model-dependent DistMuon choices shared by recipes, checkpoint headers and workers."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import TrainConfig
from titaninfra.config import _decoder as decoder
from titaninfra.config._dist_muon import (
    ResolvedDistMuon,
    kimi_vl_dist_muon_recipe,
    muon_recipe,
    resolve_dist_muon,
    resolve_dist_muon_ctas,
    validate_muon_layout,
)

_THRESHOLD = {
    "muon_lr": 5e-6,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_weight_decay": 0.01,
    "muon_min_ndim_size": 4096,
    "muon_scale_factor": 0.2,
    "muon_ns_dtype": "bf16",
}


def _pair(layout, *, ep=8, **options):
    if layout == "mla_kda":
        return make_test_model_config(name="kimi_k3/debugmodel"), make_test_train_config(
            data_loading="full_preload", optimizer={"name": "DistMuon", **options}
        )
    loop = layout == "loop"
    size = ep if loop else 2
    model = make_test_model_config(
        name="inkling2_loop/Mini" if loop else "kimi_k2_7/Kimi-VL-A3B",
        dp_replicate=8 // size if loop else 2,
        dp_shard=size,
        ep=size,
        ep_backend="standard",
        freeze_expert_bias=True,
        attn_mask_type="block_causal",
        ac_mode="full",
    )
    train = make_test_train_config(
        data_loading="streaming",
        freeze_params=["vision_encoder"],
        optimizer={"name": "DistMuon", "state_dtype": "bf16" if loop else "fp32", **_THRESHOLD, **options},
        chunked_loss=True,
        loss_num_chunks=8,
        seq_len=2048,
        global_batch_size=8,
        steps=20,
        scheduler={"warmup_steps": 0},
        seed=42,
        shuffle=False,
        deterministic_training=True,
    )
    return model, train


@pytest.mark.parametrize("layout", ["mla_kda", "loop", "kimi_vl"])
def test_layout_selects_roles_and_communication_independent_of_eager_setting(layout):
    model, train = _pair(layout)
    eager = train.model_copy(update={"optimizer": {"dist_muon_compile_ns": False}})
    named = layout == "mla_kda"
    expected = ResolvedDistMuon(layout, False, "titaninfra", 8 if named else 0, named)
    assert resolve_dist_muon(train, model) == resolve_dist_muon(eager, model) == expected
    assert validate_muon_layout(train, model) == expected
    assert resolve_dist_muon_ctas(eager, model) == expected.max_nccl_ctas_for_comms
    assert muon_recipe(train)["muon_include_router"] is named
    assert muon_recipe(train)["muon_gather_mode"] is not named
    if layout == "kimi_vl":
        assert kimi_vl_dist_muon_recipe(train) == kimi_vl_dist_muon_recipe(eager)
    for limit in (0, 5):
        changed = train.model_copy(update={"optimizer": {"max_nccl_ctas_for_comms": limit}})
        assert resolve_dist_muon(changed, model) == replace(expected, max_nccl_ctas_for_comms=limit)
    with pytest.raises(FrozenInstanceError):
        expected.compile_ns = True


@pytest.mark.parametrize("layout", ["mla_kda", "loop", "kimi_vl"])
@pytest.mark.parametrize("options", [{}, {"exclude_defaults": True}, {"exclude_unset": True}])
def test_sparse_exports_retain_unambiguous_backend_and_recipe(layout, options):
    model, train = _pair(layout)
    original = train.optimizer.model_fields_set.copy()
    raw = json.loads(train.model_dump_json(**options))
    assert raw["optimizer"]["dist_muon_ns_backend"] == "titaninfra"
    assert not {"muon_gather_mode", "muon_include_router"} & original
    assert "dist_muon_compile_ns" not in raw["optimizer"]
    for read in (TrainConfig.model_validate, TrainConfig.from_manifest):
        restored = read(raw)
        assert resolve_dist_muon(restored, model) == resolve_dist_muon(train, model)
        assert muon_recipe(restored) == muon_recipe(train)
    assert train.optimizer.model_fields_set == original


def test_only_manifest_migration_recovers_omitted_native_k3_backend():
    model, train = _pair("mla_kda")
    raw = train.model_dump(mode="json", exclude_unset=True)
    del raw["optimizer"]["dist_muon_ns_backend"]
    before = json.dumps(raw)
    assert resolve_dist_muon(TrainConfig.model_validate(raw), model).ns_backend == "titaninfra"
    legacy = TrainConfig.from_manifest(raw)
    assert json.dumps(raw) == before
    for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
        exported = legacy.model_dump(mode="json", **options)
        assert exported["optimizer"]["dist_muon_ns_backend"] == "torchtitan"
        assert resolve_dist_muon(TrainConfig.from_manifest(exported), model).ns_backend == "torchtitan"


def test_old_threshold_recipe_must_identify_its_execution_and_original_roles():
    model, train = _pair("loop", muon_include_router=False, muon_gather_mode=True, dist_muon_compile_ns=False)
    raw = train.model_dump(mode="json", exclude_defaults=True)
    del raw["optimizer"]["dist_muon_ns_backend"]
    assert resolve_dist_muon(TrainConfig.from_manifest(raw), model).ns_backend == "titaninfra"
    for field in ("muon_include_router", "muon_gather_mode", "dist_muon_compile_ns"):
        truncated = {key: value for key, value in raw["optimizer"].items() if key != field}
        with pytest.raises(ValidationError, match="ambiguous|explicit Muon settings"):
            TrainConfig.from_manifest({**raw, "optimizer": truncated})


@pytest.mark.parametrize("layout", ["loop", "kimi_vl", "mla_kda"])
def test_compilation_outside_loop_ep4_fails_without_changing_the_recipe(layout):
    model, train = _pair(layout)
    before = train.model_dump_json()
    unsupported = train.model_copy(update={"optimizer": {"dist_muon_compile_ns": True}})
    with pytest.raises(ValueError, match="eager BF16"):
        validate_muon_layout(unsupported, model)
    assert train.model_dump_json() == before


def test_loop_ep4_compilation_and_native_math_are_independent_choices():
    model, train = _pair("loop", ep=4)
    base = resolve_dist_muon(train, model)
    compiled = train.model_copy(
        update={"optimizer": {"dist_muon_compile_ns": True, "muon_ns_inductor_deterministic": True}}
    )
    assert resolve_dist_muon(compiled, model) == replace(base, compile_ns=True)
    native = train.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    assert resolve_dist_muon(native, model) == replace(base, ns_backend="torchtitan")
    with pytest.raises(ValidationError, match="eager BF16"):
        native.optimizer.dist_muon_compile_ns = True
    assert native.optimizer.dist_muon_compile_ns is None
    with pytest.raises(ValueError, match="EP4 on 2x4"):
        resolve_dist_muon(native, model, dp_shard=8)


def test_unsupported_adapter_and_backend_fail_before_loading():
    model, train = _pair("kimi_vl")
    native = train.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    with pytest.raises(ValueError, match="TitanInfra eager BF16"):
        resolve_dist_muon(native, model)
    with pytest.raises(ValueError, match="complete-matrix"):
        resolve_dist_muon(train, make_test_model_config(name="qwen3_5/0.8B"))
    with pytest.raises(ValueError, match="DistMuon"):
        resolve_dist_muon(make_test_train_config(), model)


@pytest.mark.parametrize("layout", ["loop", "kimi_vl", "mla_kda"])
def test_equivalent_adapter_under_another_name_retains_all_layout_checks(monkeypatch, layout):
    model, train = _pair(layout)
    expected = resolve_dist_muon(train, model)
    renamed = type(model).model_construct(**{**vars(model), "name": "fixture/renamed"})
    assert decoder.dist_muon_layout(renamed) is None
    # The test adapter declares the same logical parameter roles. Neither
    # the optimizer nor loader may use the display name as a second gate.
    monkeypatch.setattr(decoder, "dist_muon_layout", lambda _: layout)
    assert resolve_dist_muon(train, renamed) == expected
    if layout != "mla_kda":
        from titaninfra.config import _grain, _grain_inputs
        from titaninfra.config.data import StreamConfig

        with pytest.raises(ValueError, match="native input adapter"):
            _grain.validate_grain_decoder(renamed, train)
        # Admission resolves the adapter in _grain_inputs. The worker uses
        # the same function imported into _grain. Bind the alias in both.
        native = _grain_inputs.grain_inputs
        inputs = native(model)

        def alias_inputs(candidate):
            return inputs if candidate is renamed else native(candidate)

        monkeypatch.setattr(_grain_inputs, "grain_inputs", alias_inputs)
        monkeypatch.setattr(_grain, "grain_inputs", alias_inputs)
        stream = StreamConfig(
            local="/test/source",
            family=inputs.family,
            tokenizer_name=inputs.family,
            data_type="text",
            pack_strategy="hard_truncate",
            add_bos_eos=True,
        )
        profile = _grain.validate_grain_decoder(model, train, streams=[stream])
        assert _grain.validate_grain_decoder(renamed, train, streams=[stream]) == profile
        _grain.validate_dist_muon_stream(renamed, train, stream)
        wrong = stream.model_copy(update={"tokenizer_name": "qwen3"})
        with pytest.raises(ValueError, match="tokenizer_name"):
            _grain.validate_dist_muon_stream(renamed, train, wrong)
    mismatched = type(model).model_construct(**{**vars(renamed), "tp": 2})
    with pytest.raises(ValueError, match="DistMuon"):
        resolve_dist_muon(train, mismatched)
