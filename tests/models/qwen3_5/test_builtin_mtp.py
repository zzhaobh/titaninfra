"""Qwen3.5 built-in text predictor, independent HF layouts and policy-only control."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import MoE

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.engine.pretrain import _apply_attn_backend, _apply_moe_config
from titaninfra.models.qwen3_5 import (
    Qwen35StateDictAdapter,
    enable_mtp,
    has_mtp_weights,
    model_registry,
    qwen3_5_configs,
)
from titaninfra.models.qwen3_5.model import OffsetRMSNorm, Qwen35Attention


@pytest.mark.parametrize("flavor", qwen3_5_configs)
def test_predictor_is_an_independent_full_attention_block(flavor):
    base = model_registry(flavor)
    active = enable_mtp(base, flavor=flavor)
    assert not base.mtp_layers
    assert not base.enable_weight_tying
    assert active.enable_weight_tying == (flavor in {"0.8B", "2B", "4B"})
    (block,) = active.mtp_layers
    assert isinstance(block.attention, Qwen35Attention.Config)
    assert block.attention is not base.layers[-1].attention
    assert block.feed_forward is not base.layers[-1].feed_forward
    assert type(block.feed_forward) is type(base.layers[-1].feed_forward)
    assert all(isinstance(norm, OffsetRMSNorm.Config) for norm in (block.enorm, block.hnorm, block.mtp_norm))
    assert block.eh_proj.in_features == 2 * base.dim
    assert block.eh_proj.out_features == base.dim and not block.eh_proj.bias
    assert has_mtp_weights(base, ["mtp.fc.weight"], hf=True)
    assert has_mtp_weights(base, ["mtp_layers.0.eh_proj.weight"], hf=False)
    assert not has_mtp_weights(base, ["model.language_model.layers.0.mlp.gate.weight"], hf=True)
    with pytest.raises(ValueError, match="already configured"):
        enable_mtp(active)


def _debug(flavor, *, tied=False):
    # Retain one GDN and one full-attention layer, the real vision encoder,
    # and each family's actual feed-forward path. Only the vocabulary shrinks.
    spec = _apply_attn_backend(model_registry(flavor), "flex")
    spec = _apply_moe_config(spec, None, None)
    base = replace(
        spec,
        hf_tie_word_embeddings=tied,
        layers=spec.layers[-2:],
        vocab_size=128,
        tok_embeddings=replace(spec.tok_embeddings, num_embeddings=128),
        lm_head=replace(spec.lm_head, out_features=128),
    )
    active = enable_mtp(base)
    model = active.build()
    model.init_states(buffer_device=torch.device("cpu"))
    return base, active, model


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_hf_roundtrip_preserves_predictor_layout_and_disabled_keys(flavor):
    base, active, model = _debug(flavor)
    adapter = Qwen35StateDictAdapter(active, None)
    state = model.state_dict()
    hf = adapter.to_hf(state)
    assert torch.equal(hf["mtp.fc.weight"], state["mtp_layers.0.eh_proj.weight"])
    assert torch.equal(hf["mtp.pre_fc_norm_embedding.weight"], state["mtp_layers.0.enorm.weight"])
    assert torch.equal(hf["mtp.pre_fc_norm_hidden.weight"], state["mtp_layers.0.hnorm.weight"])
    assert torch.equal(hf["mtp.norm.weight"], state["mtp_layers.0.mtp_norm.weight"])
    assert torch.equal(hf["mtp.layers.0.self_attn.q_proj.weight"], state["mtp_layers.0.attention.wq.weight"])
    missing = ["mtp.fc.weight", "mtp.layers.0.self_attn.k_norm.weight"]
    if flavor == "debugmodel_moe":
        assert "model.language_model.layers.1.mlp.experts.gate_up_proj" in hf
        assert "mtp.layers.0.mlp.experts.gate_up_proj" not in hf
        assert "mtp.layers.0.mlp.shared_expert_gate.weight" in hf
        routed = "mtp_layers.0.feed_forward.routed_experts."
        for i in range(8):
            prefix = f"mtp.layers.0.mlp.experts.{i}."
            assert torch.equal(hf[prefix + "gate_proj.weight"], state[routed + "w13.weight"][i, 0])
            assert torch.equal(hf[prefix + "up_proj.weight"], state[routed + "w13.weight"][i, 1])
            assert torch.equal(hf[prefix + "down_proj.weight"], state[routed + "w2.weight"][i])
        missing.append("mtp.layers.0.mlp.experts.2.up_proj.weight")
    else:
        assert "mtp.layers.0.mlp.up_proj.weight" in hf
        missing.append("mtp.layers.0.mlp.down_proj.weight")
    assert sum(k.startswith("mtp.") for k in hf) == (17 + 3 * 8 if flavor == "debugmodel_moe" else 15)
    restored = adapter.from_hf(hf)
    assert restored.keys() == state.keys()
    for key, value in state.items():
        assert torch.equal(value, restored[key]), key
    for key in missing:
        damaged = hf.copy()
        del damaged[key]
        with pytest.raises(ValueError, match="Invalid Qwen3.5 MTP"):
            adapter.from_hf(damaged)
    with pytest.raises(ValueError, match="unexpected"):
        adapter.from_hf({**hf, "mtp.layers.1.self_attn.q_proj.weight": hf["mtp.fc.weight"]})

    with torch.device("meta"):
        disabled = base.build()
    assert disabled.mtp_layers is None
    assert disabled._remat_block_container_fqns() == ["vision_encoder.layers", "layers"]
    assert model._remat_block_container_fqns() == [*disabled._remat_block_container_fqns(), "mtp_layers"]
    legacy = Qwen35StateDictAdapter(base, None)
    trunk = legacy.from_hf(hf)
    assert trunk.keys() == disabled.state_dict().keys()
    assert not has_mtp_weights(base, legacy.to_hf(trunk), hf=True)


def test_tied_hf_predictor_needs_no_duplicate_head_tensor():
    base, spec, model = _debug("debugmodel", tied=True)
    assert not base.enable_weight_tying
    assert model.lm_head.weight is model.tok_embeddings.weight
    adapter = Qwen35StateDictAdapter(spec, None)
    state = model.state_dict()
    hf = adapter.to_hf(state)
    assert "lm_head.weight" not in hf
    assert "model.language_model.embed_tokens.weight" in hf
    restored = adapter.from_hf(hf)
    assert torch.equal(restored["lm_head.weight"], state["tok_embeddings.weight"])
    assert torch.equal(restored["mtp_layers.0.eh_proj.weight"], state["mtp_layers.0.eh_proj.weight"])


def _packed(model, mesh):
    data = {
        "input": torch.tensor([2, 3, 4, 5, 6, 7, 0, 0]),
        "labels": torch.tensor([3, 4, 11, 6, 7, 12, IGNORE_INDEX, IGNORE_INDEX]),
        "positions": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]),
        "padding_mask": torch.tensor([False] * 6 + [True] * 2),
    }
    tokens, labels, kwargs, _ = model.preprocess_inputs(
        data,
        parallelism_context=SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh),
        parallelism=ParallelismConfig(),
        global_routing_token_counts=torch.tensor([6, 4]),
    )
    assert tokens[1].tolist() == [3, 4, 0, 6, 7, 0, 0, 0]
    assert labels[1].tolist() == [4, 11, IGNORE_INDEX, 7, 12, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    (valid,) = kwargs["mtp_input_valid_masks"]
    assert valid.tolist() == [True, True, False, True, True, False, False, False]
    return tokens, labels, kwargs


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_predictor_only_gradient_reaches_trunk_and_shared_head(flavor, mtp_mesh, cpu_flex_reference):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(42)
        _, spec, model = _debug(flavor)
        tokens, labels, kwargs = _packed(model, mtp_mesh)
        head = model.mtp_layers[0]
        calls = []
        handle = head.register_forward_hook(lambda *_: calls.append("predictor"))
        vision = model.vision_encoder.register_forward_hook(lambda *_: calls.append("vision"))
        with torch.no_grad():
            policy = model(
                tokens[0],
                positions=kwargs["positions"],
                padding_mask=kwargs["padding_mask"],
                attention_metadata=kwargs["attention_metadata"],
            )
        assert calls == ["vision"]
        trunk_outputs = []
        seed_inputs = []
        trunk_hook = model.norm.register_forward_hook(lambda _, args, out: trunk_outputs.append(out.detach()))
        seed_hook = head.hnorm.register_forward_pre_hook(lambda _, args: seed_inputs.append(args[0].detach()))
        main, auxiliary = model(tokens, **kwargs)
        trunk_hook.remove()
        seed_hook.remove()
        handle.remove()
        vision.remove()
        assert calls == ["vision", "vision", "predictor"]
        (valid,) = kwargs["mtp_input_valid_masks"]
        assert len(trunk_outputs) == len(seed_inputs) == 1
        torch.testing.assert_close(seed_inputs[0], trunk_outputs[0] * valid[:, None])
        assert main.shape == auxiliary.shape == (8, spec.vocab_size)
        torch.testing.assert_close(main, policy)
        loss = F.cross_entropy(auxiliary.float(), labels[1], ignore_index=IGNORE_INDEX)
        assert torch.isfinite(loss)
        loss.backward()
        weights = [
            model.tok_embeddings.weight,
            model.lm_head.weight,
            model.norm.weight,
            model.layers["1"].attention.wq.weight,
            head.eh_proj.weight,
            head.attention.wo.weight,
            head.mtp_norm.weight,
        ]
        if isinstance(head.feed_forward, MoE):
            weights.extend(
                [
                    head.feed_forward.routed_experts.w13.weight,
                    head.feed_forward.shared_experts.gate.weight,
                ]
            )
        else:
            weights.append(head.feed_forward.w13.weight)
        for weight in weights:
            assert weight.grad is not None and torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
        before = head.eh_proj.weight.detach().clone()
        torch.optim.SGD(model.parameters(), lr=0.01).step()
        assert not torch.equal(before, head.eh_proj.weight)
        model._skip_lm_head = True
        with torch.no_grad():
            hidden = model(tokens, **kwargs)
        assert all(h.shape == (8, spec.dim) for h in hidden)


def test_packed_documents_are_isolated_and_malformed_predictor_inputs_fail(mtp_mesh):
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        _, _, model = _debug("debugmodel")
        tokens, _, kwargs = _packed(model, mtp_mesh)
        reference = model(tokens, **kwargs)
        changed = (tokens[0].clone(), tokens[1].clone())
        changed[0][:3] += 1
        changed[1][:2] += 1
        for actual, expected in zip(model(changed, **kwargs), reference, strict=True):
            torch.testing.assert_close(actual[3:6], expected[3:6])
        with pytest.raises(ValueError, match="text only"):
            model(tokens, **kwargs, pixel_values=torch.zeros(1))
        with pytest.raises(ValueError, match="validity mask"):
            model(tokens, **{**kwargs, "mtp_input_valid_masks": ()})
        with pytest.raises(ValueError, match="denominator"):
            model(tokens, **{**kwargs, "aux_loss_denominators": torch.tensor([6])})
