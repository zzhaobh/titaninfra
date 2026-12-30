"""DeepSeek V4 prediction layers, training gradients and weight handoff."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.loss import IGNORE_INDEX, ChunkedLossWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.decoder import Decoder

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra import convert
from titaninfra.models import deepseek_v4 as v4
from titaninfra.models.deepseek_v3.mtp import MTPCrossEntropyLoss
from titaninfra.models.deepseek_v4.attention import SlidingWindowAttention
from titaninfra.models.deepseek_v4.config_registry import _make_model_config
from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter


def _tiny(*, moe=False, depth=2):
    return _make_model_config(
        dim=64,
        n_layers=1,
        n_dense_layers=0 if moe else 1,
        vocab_size=128,
        n_heads=2,
        head_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=1,
        moe_hidden_dim=64,
        dense_hidden_dim=128,
        num_experts=4,
        num_shared_experts=1,
        top_k=2,
        num_hash_layers=0,
        routed_scaling_factor=1.5,
        max_seq_len=128,
        sliding_window=8,
        attn_backend="flex",
        moe_comm_backend="standard",
        non_blocking_capacity_factor=None,
        num_nextn_predict_layers=depth,
    )


def test_opt_in_replaces_inactive_compressed_blocks_and_preserves_disabled_names():
    base = v4.model_registry("debugmodel-p3")
    assert base.layers[-1].attention.compress_rate > 1
    active = v4.enable_mtp(replace(base, num_nextn_predict_layers=2))
    assert not base.mtp_layers
    assert all(isinstance(b, v4.DeepSeekV4MTPBlock.Config) for b in active.mtp_layers)
    last_router = base.layers[-1].feed_forward.router
    for index, block in enumerate(active.mtp_layers, 1):
        assert block.attention.compressor is None and block.attention.indexer is None
        assert isinstance(block.attention.inner_attention, SlidingWindowAttention.Config)
        assert block.feed_forward.router.layer_id == last_router.layer_id + index
        assert block.feed_forward.router.layer_id >= block.feed_forward.router.n_hash_layers
        assert "hc_attn_fn" in block.sharding_config.state_shardings
        assert "hc_fn" in block.hc_head.sharding_config.state_shardings
    with torch.device("meta"):
        disabled, enabled = base.build(), active.build()
    enabled.verify_module_protocol()
    protected = dict(enabled.named_preserve_dtype_params())
    assert "mtp.0.attention.attn_sink" in protected
    assert "mtp.0.hc_attn_fn" in protected
    assert "mtp.1.hc_head.hc_scale" in protected
    assert disabled._skip_mtp and not enabled._skip_mtp
    assert "mtp.0.attention.wkv.weight" in disabled.state_dict()
    assert "mtp.0.e_proj.weight" not in disabled.state_dict()
    assert set(k for k in disabled.state_dict() if not k.startswith("mtp.")) == {
        k for k in enabled.state_dict() if not k.startswith("mtp.")
    }
    assert enabled.mtp_layers is enabled.mtp
    assert not any(k.startswith("mtp_layers.") for k in enabled.state_dict())
    with pytest.raises(ValueError, match="already configured"):
        v4.enable_mtp(active)
    with pytest.raises(ValueError, match="no prediction"):
        v4.enable_mtp(replace(base, num_nextn_predict_layers=0))


def test_fsdp_and_remat_visit_each_predictor_once(monkeypatch):
    with torch.device("meta"):
        model = v4.enable_mtp(_tiny(moe=True)).build()
    names = list(model.state_dict())
    expected = [*model.layers.values(), *model.mtp]
    fsdp, remat = [], []

    def visit_layers(self, **kwargs):
        fsdp.extend(self.layers.values())

    def visit_block(self, name):
        remat.append(name)
        return policy(self, name)

    policy = FullActivationRematConfig.block_policy
    monkeypatch.setattr(Decoder, "_apply_fsdp", visit_layers)
    monkeypatch.setattr(FullActivationRematConfig, "block_policy", visit_block)
    model._apply_fsdp(parallelism_context=None, precision=None, parallelism=ParallelismConfig())
    assert fsdp == expected
    assert list(model.state_dict()) == names
    FullActivationRematConfig().apply(model, block_container_fqns=model._remat_block_container_fqns())
    assert remat == ["layers.0", "mtp_layers.0", "mtp_layers.1"]
    assert list(model.state_dict()) == names


def _prepare(model, mesh, *, short=False):
    ignore = IGNORE_INDEX
    batch = {
        "input": torch.tensor([1, 2, 3, 4, 5, 6, 7, 0]),
        "positions": torch.tensor([0, 1, 2, 3, 0, 1, 2, 0]),
        "labels": torch.tensor([ignore, 3, 4, 8, ignore, ignore, 9, ignore]),
        "padding_mask": torch.tensor([False] * 7 + [True]),
    }
    if short:
        batch = {key: x[:1] for key, x in batch.items()}
    return model.preprocess_inputs(
        batch,
        parallelism_context=SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh),
        parallelism=ParallelismConfig(),
        global_routing_token_counts=torch.tensor([1, 0, 0] if short else [7, 5, 3]),
    )


def test_masked_documents_and_empty_depth(mtp_mesh):
    with torch.compiler.set_stance("force_eager"):
        model = v4.enable_mtp(_tiny()).build()
        tokens, labels, kwargs, _ = _prepare(model, mtp_mesh)
        ignore = IGNORE_INDEX
        assert tokens[1].tolist() == [2, 3, 4, 0, 6, 7, 0, 0]
        assert tokens[2].tolist() == [3, 4, 0, 0, 7, 0, 0, 0]
        assert labels[2].tolist() == [4, 8, ignore, ignore, 9, ignore, ignore, ignore]
        assert kwargs["mtp_input_valid_masks"][1].tolist() == [True, True, False, False, True, False, False, False]
        assert SlidingWindowAttention in kwargs["attention_metadata"]
        with pytest.raises(ValueError, match="validity mask"):
            model(tokens, mtp_input_valid_masks=())
        with pytest.raises(ValueError, match="denominator"):
            model(tokens, mtp_input_valid_masks=kwargs["mtp_input_valid_masks"], aux_loss_denominators=torch.ones(1))
        _, labels, kwargs, _ = _prepare(model, mtp_mesh, short=True)
        for target, valid in zip(labels[1:], kwargs["mtp_input_valid_masks"], strict=True):
            assert target.tolist() == [ignore]
            assert valid.tolist() == [False]


def test_both_depths_update_and_match_chunked_loss(mtp_mesh, cpu_flex_reference):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(418)
        spec = v4.enable_mtp(_tiny())
        model = spec.build()
        model.init_states(buffer_device=torch.device("cpu"))
        tokens, labels, kwargs, _ = _prepare(model, mtp_mesh)
        with torch.no_grad():
            policy = model(tokens[0], positions=kwargs["positions"], attention_metadata=kwargs["attention_metadata"])
        logits = model(tokens, **kwargs)
        assert len(logits) == 3
        torch.testing.assert_close(policy, logits[0])
        # The second predictor consumes depth one's uncollapsed streams.
        # Its loss must reach the earlier block without using its readout.
        previous, readout = torch.autograd.grad(
            torch.nn.functional.cross_entropy(logits[2], labels[2], ignore_index=IGNORE_INDEX),
            (model.mtp[0].h_proj.weight, model.mtp[0].hc_head.hc_fn),
            retain_graph=True,
            allow_unused=True,
        )
        assert previous is not None and previous.abs().sum() > 0
        assert readout is None or readout.count_nonzero() == 0
        counts = torch.stack([(target != IGNORE_INDEX).sum() for target in labels])
        objective = MTPCrossEntropyLoss.Config(mtp_scale=0.3)
        loss, _ = objective.build()(logits, labels, counts)
        loss.backward()
        parameters = [model.tok_embeddings.weight, model.lm_head.weight]
        for block in model.mtp:
            parameters.extend(
                [
                    block.e_proj.weight,
                    block.h_proj.weight,
                    block.enorm.weight,
                    block.hnorm.weight,
                    block.attention.wo_b.weight,
                    block.attention.attn_sink,
                    block.hc_attn_fn,
                    block.hc_head.hc_fn,
                    block.mtp_norm.weight,
                ]
            )
        for parameter in parameters:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        grads = [p.grad.clone() for p in parameters]
        model.zero_grad(set_to_none=True)
        model._skip_lm_head = True
        hidden = model(tokens, **kwargs)
        assert all(h.shape == (8, spec.dim) for h in hidden)
        chunked = ChunkedLossWrapper(ChunkedLossWrapper.Config(loss_fn=objective, num_chunks=2))
        chunked.set_lm_head(model.lm_head)
        chunk_loss, _ = chunked(hidden, labels, counts)
        torch.testing.assert_close(chunk_loss, loss)
        chunk_loss.backward()
        for param, grad in zip(parameters, grads, strict=True):
            torch.testing.assert_close(param.grad, grad)
        old = [b.h_proj.weight.detach().clone() for b in model.mtp]
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        assert all(not torch.equal(x, b.h_proj.weight) for x, b in zip(old, model.mtp, strict=True))
        adapter = DeepSeekV4StateDictAdapter(spec)
        restored = spec.build()
        restored.init_states(buffer_device=torch.device("cpu"))
        restored.load_state_dict(adapter.from_hf(adapter.to_hf(model.state_dict())), strict=True)
        restored._skip_lm_head = True
        with torch.no_grad():
            for expected, actual in zip(model(tokens, **kwargs), restored(tokens, **kwargs), strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_moe_weight_layout_and_disabled_guards():
    base = _tiny(moe=True)
    config = v4.enable_mtp(base)
    enabled = config.build()
    enabled.init_states(buffer_device=torch.device("cpu"))
    state = enabled.state_dict()
    disabled_adapter = DeepSeekV4StateDictAdapter(base)
    disabled_state = base.build().state_dict()
    assert not v4.has_mtp_weights(base, disabled_state, hf=False)
    assert not any(k.startswith("mtp.") for k in disabled_adapter.to_hf(disabled_state))
    adapter = DeepSeekV4StateDictAdapter(config)
    hf = adapter.to_hf(state)
    assert v4.has_mtp_weights(base, hf, hf=True)
    assert v4.has_mtp_weights(base, state, hf=False)
    assert "mtp.1.hc_head_fn" in hf and "mtp.0.norm.weight" in hf
    assert "mtp.0.ffn.experts.3.w3.weight" in hf
    assert "mtp.0.ffn.shared_experts.w1.weight" in hf
    assert "mtp.0.attn.attn_sink" in hf
    restored = adapter.from_hf(hf)
    assert restored.keys() == state.keys()
    for key, value in restored.items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="Enable DeepSeek V4 MTP"):
        disabled_adapter.to_hf(state)
    with pytest.raises(ValueError, match="Enable DeepSeek V4 MTP"):
        disabled_adapter.from_hf(hf)
    with pytest.raises(ValueError, match="MTP weight"):
        adapter.to_hf(disabled_state)
    with pytest.raises(ValueError, match="MTP expert"):
        adapter.from_hf({**hf, "mtp.0.ffn.experts.4.w1.weight": hf["mtp.0.ffn.experts.0.w1.weight"]})
    del hf["mtp.1.h_proj.weight"]
    with pytest.raises(ValueError, match="mtp.1.h_proj"):
        adapter.from_hf(hf)


@pytest.mark.roundtrip
def test_public_converter_discovers_prediction_weights_and_rejects_partial_dcp(tmp_path, monkeypatch):
    base = _tiny(moe=True)
    monkeypatch.setattr(v4, "model_registry", lambda flavor: base)
    model = v4.enable_mtp(base).build()
    model.init_states(buffer_device=torch.device("cpu"))
    state = model.state_dict()
    source, assets, hf, restored = (tmp_path / name for name in ("source", "assets", "hf", "restored"))
    assets.mkdir()
    (assets / "config.json").write_text("{}")
    name = "deepseek_v4/debugmodel"
    dcp.save(state, checkpoint_id=str(source))
    convert.to_hf(str(source), str(hf), name, str(assets), export_dtype="float32")
    convert.from_hf(str(hf), str(restored), name)
    result = {key: torch.empty_like(value) for key, value in state.items()}
    dcp.load(result, checkpoint_id=str(restored))
    for key, value in result.items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)
    del state["mtp.1.enorm.weight"]
    broken = tmp_path / "broken"
    dcp.save(state, checkpoint_id=str(broken))
    with pytest.raises(ValueError, match="Missing MTP"):
        convert.to_hf(str(broken), str(tmp_path / "incomplete"), name, str(assets))
