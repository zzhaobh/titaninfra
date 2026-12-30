"""Shared transformation and ownership checks on unsharded CPU and meta tensors."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.config.transform import AsyncTensorParallelTransform, transform_model_config_
from torchtitan.config.transform.lora import LoRATransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from titaninfra.config import LoRAConfig
from titaninfra.engine import pretrain
from titaninfra.engine._pretrain_helpers import _build_lora_checkpoint_type_map
from titaninfra.lora import (
    apply_lora_transform,
    audit_lora_engine,
    audit_lora_parameters,
    build_lora_transform,
    inspect_lora,
)


class _Tokens(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass

    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(8, 4))


class _Decoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        query: Linear.Config
        predictor: Linear.Config
        output: Linear.Config
        tok_embeddings: _Tokens.Config
        lm_head: Linear.Config
        enable_weight_tying: bool = True

    def __init__(self, config):
        super().__init__()
        self.query = config.query.build()
        self.predictor = self.query if config.predictor is config.query else config.predictor.build()
        self.output = config.output.build()
        self.tok_embeddings = config.tok_embeddings.build()
        self.lm_head = config.lm_head.build()
        self.enable_weight_tying = config.enable_weight_tying
        if self.enable_weight_tying:
            self.tok_embeddings.weight = self.lm_head.weight


def _linear(out=4):
    return Linear.Config(in_features=4, out_features=out, inplace_wgrad_accum=False)


def _decoder(*, shared=False):
    query = _linear()
    return _Decoder.Config(
        query=query,
        predictor=query if shared else _linear(),
        output=_linear(),
        tok_embeddings=_Tokens.Config(),
        lm_head=_linear(8),
    )


def test_omitted_lora_retains_full_training_and_default_checkpoint_views():
    config = SimpleNamespace(lora=None)
    assert _build_lora_checkpoint_type_map(config) is None
    pretrain._verify_lora(None, config, None, None)


@pytest.fixture
def native_lora_calls(monkeypatch):
    """Count tree rewrites, including any accidental rewrite during checkpoint setup."""
    calls = []
    transform = LoRATransform.transform

    def counted(self, model):
        calls.append(self)
        return transform(self, model)

    monkeypatch.setattr(LoRATransform, "transform", counted)
    return calls


def test_native_lora_runs_once_only_on_the_requested_model(native_lora_calls):
    from tests.conftest import make_test_model_config, make_test_train_config

    plain = make_test_model_config(name="qwen3/debugmodel")
    train = make_test_train_config()
    original = pretrain.build_model_spec(plain, train)
    with torch.device("meta"):
        base = original.build()
    assert not any(hasattr(module, "_lora_scaling") for module in base.modules())
    assert _build_lora_checkpoint_type_map(plain) is None
    assert not native_lora_calls

    request = LoRAConfig(rank=8, target_modules=["wqkv"])
    recipe = plain.model_copy(update={"lora": request})
    spec = pretrain.build_model_spec(recipe, train)
    (applied,) = native_lora_calls
    assert applied.target_modules == ["wqkv"]
    with torch.device("meta"):
        model = spec.build()
    checkpoint = _build_lora_checkpoint_type_map(recipe)
    report = audit_lora_parameters(model, request)
    assert len(report["resolved_paths"]) == len(spec.layers) > 0
    for path in report["resolved_paths"]:
        assert path.endswith(".wqkv")
        assert checkpoint.fn(f"{path}.weight") is ParamCheckpointType.BASE
        for factor in ("lora_a", "lora_b"):
            assert checkpoint.fn(f"{path}.{factor}.weight") is ParamCheckpointType.NEW
    assert len(native_lora_calls) == 1


@pytest.mark.parametrize("conflict", ["duplicate", "async_tp"])
def test_native_transform_conflicts_fail_before_rewriting(native_lora_calls, conflict):
    spec = _decoder()
    query = spec.query
    request = LoRAConfig(rank=2, target_modules=["query"])
    adapter = build_lora_transform(request)
    other = (
        build_lora_transform(request)
        if conflict == "duplicate"
        else AsyncTensorParallelTransform(enable_sequence_parallel=True)
    )
    with pytest.raises(ValueError, match=rf"LoRATransform and {type(other).__name__} cannot be combined"):
        transform_model_config_(spec, [adapter, other])
    assert not native_lora_calls
    assert spec.query is query and type(query) is Linear.Config


def test_builtin_prediction_layer_is_resolved_after_it_is_attached():
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config import MTPConfig

    request = LoRAConfig(rank=3, target_modules=["mtp_layers.0.eh_proj"])
    recipe = make_test_model_config(
        name="deepseek_v3/debugmodel_titaninfra", attn_mask_type="block_causal", lora=request
    )
    train = make_test_train_config(data_loading="full_preload")
    with pytest.raises(ValueError, match="mtp_layers.0.eh_proj"):
        pretrain.build_model_spec(recipe, train)
    spec = pretrain.build_model_spec(recipe, train.model_copy(update={"mtp": MTPConfig()}))
    with torch.device("meta"):
        model = spec.build()
    report = audit_lora_parameters(model, request)
    assert report["resolved_paths"] == ["mtp_layers.0.eh_proj"]
    assert report["trainable_parameters"] == 3 * (2 * spec.dim + spec.dim)


def test_parameter_roles_use_the_same_native_mapping_and_detach_from_mutable_recipe():
    request = LoRAConfig(rank=2, alpha=3, target_modules=["query"], trainable_modules=["output"])
    config = SimpleNamespace(lora=request)
    native = build_lora_transform(request)
    assert isinstance(native, LoRATransform)
    assert (native.rank, native.alpha, native.expert_adapter_layout) == (2, 3.0, "per_expert")
    model = pretrain._apply_lora_transform(_decoder(), config).build()
    type_map = _build_lora_checkpoint_type_map(config)
    request.trainable_modules.append("predictor")
    request.target_modules.append("query")
    assert native.trainable_modules == ["output"] and native.target_modules == ["query"]
    assert type_map.fn("predictor.weight") is ParamCheckpointType.BASE
    assert type_map.fn("query.weight") is ParamCheckpointType.BASE
    assert type_map.fn("query.lora_b.weight") is ParamCheckpointType.NEW
    assert type_map.fn("output.weight") is ParamCheckpointType.CHECKPOINT
    for name, param in model.named_parameters():
        assert (type_map.fn(name) is not ParamCheckpointType.BASE) == param.requires_grad
    with pytest.raises(ValueError, match="duplicate"):
        build_lora_transform(request)


def test_auto_targets_skip_tied_head_and_fully_trainable_subtree_and_count_unique_parameters():
    spec = _decoder(shared=True)
    request = LoRAConfig(rank=2, trainable_modules=["output"])
    report = inspect_lora(spec, request)
    assert json.loads(json.dumps(report)) == report
    assert report["resolved_paths"] == ["predictor", "query"]
    assert report["skipped"] == {"lm_head": "tied embedding", "output": "fully trainable"}
    assert report["factors"]["query"] == {"lora_a": [2, 4], "lora_b": [4, 2]}
    assert report["trainable_parameters"] == 32
    assert report["total_parameters"] == 80
    assert report["trainable_fraction"] == pytest.approx(0.4)
    assert report["aliases"]["tok_embeddings.weight"] == ["lm_head.weight"]
    assert report["aliases"]["query.lora_a.weight"] == ["predictor.lora_a.weight"]
    assert len(report["trainable_paths"]) == 5 and report["unresolved"]
    assert spec.query is spec.predictor and type(spec.query) is Linear.Config
    assert request.target_modules is None
    assert all(p.requires_grad for p in spec.build().parameters())


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"target_modules": ["query", "unknown"]}, "unknown"),
        ({"target_modules": ["ery"]}, "ery"),
        ({"target_modules": ["tok_embeddings"]}, "tok_embeddings"),
        ({"target_modules": ["lm_head"]}, "weight tying"),
        ({"target_modules": ["query"], "trainable_modules": ["query"]}, "fully trainable"),
        ({"target_modules": ["query"], "trainable_modules": ["unbound"]}, "unbound"),
        ({"target_modules": ["query"], "trainable_modules": ["lm_head"]}, "share a weight"),
        ({"expert_adapter_layout": "shared_outer"}, "shared_outer"),
    ],
)
def test_reject_invalid_ownership_and_unsupported_targets_before_rewriting(fields, reason):
    spec = _decoder()
    with pytest.raises(ValueError, match=reason):
        apply_lora_transform(spec, LoRAConfig(rank=2, **fields))
    assert type(spec.query) is Linear.Config
    assert type(spec.tok_embeddings) is _Tokens.Config


def test_grouped_rank_constraints_apply_only_to_selected_projections():
    grouped = GroupedLinear.Config(group_size=3, in_features=8, out_features=8)
    spec = replace(_decoder(), output=grouped)
    with pytest.raises(ValueError, match="output.*divisible by 8"):
        apply_lora_transform(spec, LoRAConfig(rank=3))
    report = inspect_lora(spec, LoRAConfig(rank=3, target_modules=["query"]))
    assert report["skipped"]["output"] == "not targeted"
    assert report["factors"]["query"]["lora_a"] == [3, 4]


def test_freeze_patterns_use_actual_names_and_include_aliases():
    spec = _decoder(shared=True)
    request = LoRAConfig(rank=2, trainable_modules=["output"])
    report = inspect_lora(spec, request, freeze_params=[r"^query\.weight$", "^tok_embeddings"])
    assert report["trainable_parameters"] == 32
    for regex in ("output", r"^predictor\.lora_a\.weight$", ".*"):
        with pytest.raises(ValueError, match="freeze_params"):
            inspect_lora(spec, request, freeze_params=[regex])


def test_reject_unexpected_or_missing_actual_factors_and_base_aliases():
    request = LoRAConfig(rank=2, target_modules=["query", "predictor"])
    transformed = apply_lora_transform(_decoder(), request)
    with pytest.raises(ValueError, match="already adapted"):
        apply_lora_transform(transformed, request)
    model = transformed.build()
    model.query.weight = model.predictor.weight
    with pytest.raises(ValueError, match="shared parameter"):
        audit_lora_parameters(model, request)
    model = transformed.build()
    model.predictor = _linear().build().requires_grad_(False)
    with pytest.raises(ValueError, match="missing factors.*predictor"):
        audit_lora_parameters(model, request)
    model = transformed.build()
    model.query.lora_a.weight = nn.Parameter(torch.zeros(3, 4))
    with pytest.raises(ValueError, match="query.lora_a.weight"):
        audit_lora_parameters(model, request)
    model = transformed.build()
    with pytest.raises(ValueError, match="unexpected projection"):
        audit_lora_parameters(model, LoRAConfig(rank=2, target_modules=["query"]))
    with pytest.raises(ValueError, match="scale mismatch"):
        audit_lora_parameters(model, request.model_copy(update={"alpha": 1.0}))


def test_bound_engine_requires_one_optimizer_owner_and_no_frozen_state():
    request = LoRAConfig(rank=2, target_modules=["query"], trainable_modules=["output"])
    model = apply_lora_transform(_decoder(), request).build()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable)
    engine = SimpleNamespace(
        model_parts=[model],
        optim=SimpleNamespace(optimizers=SimpleNamespace(optimizers=[optimizer])),
        parallelism_context=SimpleNamespace(pp_enabled=False),
    )
    report = audit_lora_engine(engine, request)
    assert not report["unresolved"]
    with pytest.raises(ValueError, match="freeze_params"):
        audit_lora_engine(engine, request, freeze_params=["query"])
    assert set(report["trainable_paths"]) == {"query.lora_a.weight", "query.lora_b.weight", "output.weight"}
    with pytest.raises(ValueError, match="multiple optimizer owners"):
        audit_lora_parameters(model, request, optimizers=[optimizer, optimizer])
    with pytest.raises(ValueError, match="no optimizer owner"):
        audit_lora_parameters(model, request, optimizers=torch.optim.AdamW(trainable[:-1]))
    with pytest.raises(ValueError, match="frozen or unrelated"):
        audit_lora_parameters(model, request, optimizers=torch.optim.AdamW(model.parameters()))
    optimizer.state[model.query.weight] = {"step": 1}
    with pytest.raises(ValueError, match="state for a frozen"):
        audit_lora_engine(engine, request)
    model.query.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="checkpoint ownership"):
        audit_lora_parameters(model, request)
