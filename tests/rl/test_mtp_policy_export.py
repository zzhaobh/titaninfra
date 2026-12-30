"""Ordinary policy receivers never own the trainer's prediction layers."""

import json
from dataclasses import replace

import pytest
import torch

from titaninfra.models import deepseek_v3, deepseek_v4, qwen3_5
from titaninfra.rl.weights.channel_plan import transfer_plan_payload
from titaninfra.rl.weights.hf_source import KimiHFWeightSource
from titaninfra.rl.weights.policy import policy_export


def _source(export):
    state, adapter, scope, expected = export
    return KimiHFWeightSource(
        state_dict=state,
        adapter=adapter,
        transfer_dtype=torch.bfloat16,
        scope=scope,
        expected_hf_keys=expected,
        collect_ulp_metrics=False,
    )


@pytest.mark.parametrize(
    ("family", "models", "flavor"),
    [
        ("deepseek_v3", deepseek_v3, "debugmodel"),
        ("deepseek_v4", deepseek_v4, "debugmodel"),
        ("qwen3_5", qwen3_5, "debugmodel"),
        ("qwen3_5", qwen3_5, "debugmodel_moe"),
    ],
)
def test_policy_plan_and_wire_exclude_only_predictor_and_frozen_vision(family, models, flavor):
    spec = models.model_registry(flavor)
    if family == "deepseek_v4":
        spec = replace(spec, num_nextn_predict_layers=2)
    spec = models.enable_mtp(spec, flavor=flavor)
    adapter = spec._owner.state_dict_adapter_cls(spec, None)
    qwen = family == "qwen3_5"
    prefix = "model.language_model." if qwen else "model."
    state = {
        "tok_embeddings.weight": torch.ones(4, 2),
        "layers.0.attention_norm.weight": torch.ones(2),
        "norm.weight": torch.ones(2),
        "lm_head.weight": torch.ones(4, 2),
    }
    wire = {prefix + name for name in ("embed_tokens.weight", "layers.0.input_layernorm.weight", "norm.weight")}
    if not getattr(spec, "enable_weight_tying", False):
        wire.add("lm_head.weight")
    frozen = ()
    if qwen:
        state["vision_encoder.pos_embed"] = torch.ones(4, 2)
        frozen = ("model.visual.pos_embed.weight",)
    trunk = state.copy()
    if family == "deepseek_v4":
        extras = {"mtp.0.e_proj.weight", "mtp.1.e_proj.weight"}
        for key in extras:
            state[key] = torch.empty(1, device="meta")
    else:
        state["mtp_layers.0.eh_proj.weight"] = torch.empty(1, device="meta")
        if qwen:
            extras = {"mtp.fc.weight", "mtp.layers.0.input_layernorm.weight"}
        else:
            layer = f"model.layers.{len(spec.layers)}."
            extras = {layer + name for name in ("eh_proj.weight", "embed_tokens.weight", "shared_head.head.weight")}
            assert layer + "embed_tokens.weight" in adapter.to_hf(trunk)

    index = sorted(wire | set(frozen) | extras)
    export = policy_export(family, state, adapter, index, "checkpoint", expected_enabled=True)
    policy, serving, scope, expected = export
    assert set(policy) == set(trunk) and all(policy[k] is v for k, v in trunk.items())
    assert set(expected) == wire | set(frozen)
    assert scope.revision == "checkpoint"
    assert serving is not adapter and not serving.model_config.mtp_layers
    assert adapter.model_config is spec and spec.mtp_layers and state.keys() > trunk.keys()
    source = _source(export)
    report = source.completeness()
    assert report.frozen == frozen and not report.unverified_frozen
    payload = transfer_plan_payload(source.metadata, source.collective_plan)
    assert "mtp" not in payload and "vision_encoder" not in payload
    planned, _ = json.loads(payload)
    assert {row[0] for row in planned} == wire
    trunk["tok_embeddings.weight"].fill_(3)
    sent = dict(source.iter_full())
    assert tuple(sent) == report.exported
    assert planned == [[key, str(t.dtype), list(t.shape), None] for key, t in sent.items()]
    assert torch.equal(sent[prefix + "embed_tokens.weight"], trunk["tok_embeddings.weight"].bfloat16())
    assert source.observed_transfer_dtypes == {torch.bfloat16}

    # A malformed checkpoint index must not be repaired from the sender's own names.
    for invalid in ([*index, prefix + "missing.weight"], [k for k in index if k != prefix + "norm.weight"]):
        with pytest.raises(ValueError, match="export scope"):
            _ = _source(policy_export(family, state, adapter, invalid, "checkpoint", expected_enabled=True)).metadata


def test_policy_rejects_unknown_prediction_depth_or_missing_head():
    base = deepseek_v3.model_registry("debugmodel")
    spec = deepseek_v3.enable_mtp(base, flavor="debugmodel")
    state = {"norm.weight": torch.ones(2)}
    index = ["model.norm.weight"]
    with pytest.raises(ValueError, match="MTP depth"):
        policy_export(
            "deepseek_v3", state, base._owner.state_dict_adapter_cls(base, None), index, "ckpt", expected_enabled=True
        )
    adapter = spec._owner.state_dict_adapter_cls(spec, None)
    with pytest.raises(ValueError, match="Missing MTP"):
        policy_export("deepseek_v3", state, adapter, index, "ckpt", expected_enabled=True)
    state["mtp_layers.0.eh_proj.weight"] = torch.ones(1)
    with pytest.raises(ValueError, match="export scope"):
        _ = _source(
            policy_export(
                "deepseek_v3",
                state,
                adapter,
                [*index, "model.layers.999.eh_proj.weight"],
                "ckpt",
                expected_enabled=True,
            )
        ).metadata
    state["mtp_layers.1.eh_proj.weight"] = torch.ones(1)
    with pytest.raises(ValueError, match="MTP policy layout"):
        policy_export("deepseek_v3", state, adapter, index, "ckpt", expected_enabled=True)


@pytest.mark.parametrize(
    ("family", "models"),
    [("deepseek_v3", deepseek_v3), ("deepseek_v4", deepseek_v4), ("qwen3_5", qwen3_5)],
)
def test_base_policy_with_and_without_official_prediction_keys(family, models):
    spec = models.model_registry("debugmodel")
    adapter = spec._owner.state_dict_adapter_cls(spec, None)
    state = {"norm.weight": torch.ones(2), "lm_head.weight": torch.ones(4, 2)}
    prefix = "model.language_model." if family == "qwen3_5" else "model."
    expected = [prefix + "norm.weight", "lm_head.weight"]
    if family == "deepseek_v4":
        state["mtp.0.attention_norm.weight"] = torch.empty(2, device="meta")
        extra = "mtp.0.e_proj.weight"
        actual = extra
    else:
        extra = "mtp.fc.weight" if family == "qwen3_5" else f"model.layers.{len(spec.layers)}.eh_proj.weight"
        actual = "mtp_layers.0.eh_proj.weight"

    for index in (expected, [*expected, extra]):
        source = _source(policy_export(family, state, adapter, index, "base", expected_enabled=False))
        assert [key for key, _ in source.iter_full()] == expected
        assert source.completeness().exported == tuple(expected)
        assert "mtp" not in transfer_plan_payload(source.metadata, source.collective_plan)
        with pytest.raises(ValueError, match="MTP depth"):
            policy_export(family, state, adapter, index, "base", expected_enabled=True)
    state[actual] = torch.empty(1, device="meta")
    with pytest.raises(ValueError, match="MTP"):
        policy_export(family, state, adapter, expected, "base", expected_enabled=False)


@pytest.mark.parametrize("flavor", ["0.8B", "2B", "4B"])
@pytest.mark.parametrize("enabled", [False, True])
def test_qwen_tied_policy_publishes_one_live_embedding(flavor, enabled):
    spec = qwen3_5.model_registry(flavor)
    assert spec.hf_tie_word_embeddings
    embedding = torch.ones(4, 2)
    state = {"tok_embeddings.weight": embedding.detach(), "lm_head.weight": embedding.detach()}
    name = "model.language_model.embed_tokens.weight"
    index = [name, "mtp.fc.weight"]
    if enabled:
        spec = qwen3_5.enable_mtp(spec, flavor=flavor)
        state["mtp_layers.0.eh_proj.weight"] = torch.empty(1, device="meta")
    else:
        legacy = spec._owner.state_dict_adapter_cls(spec, None)
        with pytest.raises(ValueError, match="weight tying"):
            policy_export("qwen3_5", state, legacy, index, "base", expected_enabled=False)
        spec = replace(spec, enable_weight_tying=True)
    adapter = spec._owner.state_dict_adapter_cls(spec, None)
    export = policy_export("qwen3_5", state, adapter, index, "base", expected_enabled=enabled)
    assert set(export[0]) == {"tok_embeddings.weight"}
    assert not "lm_head.weight".startswith(export[2].trainable_prefixes)
    assert "lm_head.weight" in state
    source = _source(export)
    assert source.completeness().exported == (name,)
    assert "lm_head" not in transfer_plan_payload(source.metadata, source.collective_plan)
    embedding.fill_(5)
    sent = dict(source.iter_full())
    assert list(sent) == [name] and torch.equal(sent[name], embedding.bfloat16())
    with pytest.raises(ValueError, match="export scope"):
        _ = _source(
            policy_export("qwen3_5", state, adapter, [*index, "lm_head.weight"], "base", expected_enabled=enabled)
        ).metadata
    state["lm_head.weight"] = embedding.clone()
    with pytest.raises(ValueError, match="alias"):
        policy_export("qwen3_5", state, adapter, index, "base", expected_enabled=enabled)
