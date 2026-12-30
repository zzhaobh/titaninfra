"""DeepSeek V3 opt-in prediction, trained checkpoint and disabled controls."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import IGNORE_INDEX, ChunkedLossWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.models.deepseek_v3 import (
    DeepSeekV3StateDictAdapter,
    enable_mtp,
    has_mtp_weights,
    model_registry,
)
from titaninfra.models.deepseek_v3.mtp import MTPCrossEntropyLoss, MTPTransformerBlock, roll_mtp_sequence


def test_only_v3_and_its_debug_fixture_get_a_predictor():
    base = model_registry("671B")
    assert len(base.layers) == 61 and not base.mtp_layers
    active = enable_mtp(base, flavor="671B")
    (block,) = active.mtp_layers
    assert block.eh_proj.in_features == 14336 and block.eh_proj.out_features == 7168
    assert block.feed_forward.num_experts == 256
    assert block.attention.q_lora_rank == 1536
    assert block.feed_forward is not base.layers[-1].feed_forward
    assert not base.mtp_layers
    assert has_mtp_weights(base, ["model.layers.61.mlp.gate.weight"], hf=True)
    assert not has_mtp_weights(base, ["model.layers.60.mlp.gate.weight"], hf=True)
    assert has_mtp_weights(base, ["mtp_layers.0.eh_proj.weight"], hf=False)
    with pytest.raises(ValueError, match="already configured"):
        enable_mtp(active, flavor="671B")
    for flavor in ("16B", "236B", "kimi_vl_a3b", "moonlight_16b_a3b"):
        with pytest.raises(ValueError, match="no built-in"):
            enable_mtp(model_registry(flavor), flavor=flavor)


def test_transformed_spec_preserves_disabled_keys_and_rematerializes_once():
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config import MTPConfig
    from titaninfra.engine.pretrain import build_model_spec

    recipe = make_test_model_config(
        name="deepseek_v3/debugmodel_titaninfra", moe_top_k=2, attn_mask_type="block_causal"
    )
    train = make_test_train_config()
    config = build_model_spec(recipe, train)
    active = build_model_spec(recipe, train.model_copy(update={"mtp": MTPConfig()}))
    (block,) = active.mtp_layers
    assert block.feed_forward.router.top_k == 2
    assert block.feed_forward.routed_experts.token_dispatcher.top_k == 2
    assert block.attention is not active.layers[-1].attention
    with torch.device("meta"):
        disabled = config.build()
        model = active.build()
    assert disabled.mtp_layers is None
    assert disabled._remat_block_container_fqns() == ["layers"]
    assert set(disabled.state_dict()) == {k for k in model.state_dict() if not k.startswith("mtp_layers.")}
    assert isinstance(model.mtp_layers[0], MTPTransformerBlock)
    assert model._remat_block_container_fqns() == ["layers", "mtp_layers"]
    before = list(model.named_parameters())
    FullActivationRematConfig().apply(model, block_container_fqns=model._remat_block_container_fqns())
    assert "forward" in vars(model.mtp_layers[0])
    assert [(key, id(p)) for key, p in before] == [(key, id(p)) for key, p in model.named_parameters()]


def test_prediction_experts_round_trip_and_missing_weights_are_rejected():
    config = model_registry("debugmodel")
    active = enable_mtp(replace(config, layers=config.layers[-1:]), flavor="debugmodel")
    model = active.build()
    model.init_states(buffer_device=torch.device("cpu"))
    adapter = DeepSeekV3StateDictAdapter(active, None)
    state = model.state_dict()
    hf = adapter.to_hf(state)
    for name in ("embed_tokens.weight", "shared_head.head.weight"):
        source = "lm_head.weight" if name.startswith("shared") else "model.embed_tokens.weight"
        alias = hf["model.layers.1." + name]
        assert torch.equal(alias, hf[source]) and alias.data_ptr() != hf[source].data_ptr()
    for expert in range(8):
        assert f"model.layers.1.mlp.experts.{expert}.up_proj.weight" in hf
    restored = adapter.from_hf(hf)
    assert restored.keys() == state.keys()
    for name, value in state.items():
        assert torch.equal(value, restored[name]), name
    for name in ("eh_proj.weight", "shared_head.norm.weight", "mlp.experts.2.down_proj.weight"):
        damaged = hf.copy()
        del damaged["model.layers.1." + name]
        with pytest.raises(ValueError, match="Incomplete DeepSeek V3 MTP"):
            adapter.from_hf(damaged)


def test_shift_past_the_last_token_is_an_empty_depth():
    shifted, valid = roll_mtp_sequence(torch.tensor([7]), shift=2, fill_value=IGNORE_INDEX, return_valid_mask=True)
    assert shifted.tolist() == [IGNORE_INDEX] and not valid.any()


def _packed(model, mesh):
    ignore = IGNORE_INDEX
    # Three real tokens in each document plus two padding positions.
    batch = {
        "input": torch.tensor([2, 3, 4, 5, 6, 7, 0, 0]),
        "labels": torch.tensor([ignore, 4, 8, ignore, ignore, 9, ignore, ignore]),
        "positions": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]),
        "padding_mask": torch.tensor([False] * 6 + [True] * 2),
    }
    tokens, labels, kwargs, _ = model.preprocess_inputs(
        batch,
        parallelism_context=SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh),
        parallelism=ParallelismConfig(),
        global_routing_token_counts=torch.tensor([6, 4]),
    )
    assert tokens[1].tolist() == [3, 4, 0, 6, 7, 0, 0, 0]
    assert labels[1].tolist() == [4, 8, ignore, ignore, 9, ignore, ignore, ignore]
    assert kwargs["mtp_input_valid_masks"][0].tolist() == [True, True, False, True, True, False, False, False]
    return tokens, labels, kwargs


def test_ordinary_and_chunked_training_use_the_shared_head_and_reload(tmp_path, mtp_mesh, cpu_flex_reference):
    # One real dense MLA block keeps this CPU check independent of grouped GEMM.
    config = model_registry("debugmodel")
    active = enable_mtp(replace(config, layers=config.layers[:1]), flavor="debugmodel")
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(42)
        model = active.build()
        model.init_states(buffer_device=torch.device("cpu"))
        inputs, targets, kwargs = _packed(model, mtp_mesh)
        head_inputs = []
        with model.lm_head.register_forward_pre_hook(lambda _, args: head_inputs.append(args[0].detach().clone())):
            with torch.no_grad():
                policy = model(inputs[0], positions=kwargs["positions"], attention_metadata=kwargs["attention_metadata"])
            assert len(head_inputs) == 1
            predictions = model(inputs, **kwargs)
        assert len(head_inputs) == 2
        single, joint = head_inputs
        length = inputs[0].size(0)
        assert single.shape == (length, active.dim)
        assert joint.shape == (2 * length, active.dim)
        assert torch.equal(single, joint[:length])
        # CPU GEMM can accumulate differently for 8 and 16 rows. Cross-check
        # each shared-head call bitwise using the other path's main hidden states.
        with torch.no_grad():
            weight, bias = model.lm_head.weight, model.lm_head.bias
            assert torch.equal(policy, F.linear(joint[:length], weight, bias))
            reference = F.linear(torch.cat((single, joint[length:])), weight, bias)
            assert torch.isfinite(policy).all() and torch.isfinite(reference).all()
            assert torch.equal(predictions[0], reference[:length])
            assert torch.equal(predictions[1], reference[length:])
        expected = F.cross_entropy(predictions[0].double(), targets[0], ignore_index=IGNORE_INDEX)
        expected += 0.3 * F.cross_entropy(predictions[1].double(), targets[1], ignore_index=IGNORE_INDEX)
        objective = MTPCrossEntropyLoss.Config(mtp_scale=0.3)
        counts = torch.tensor([3, 3])
        loss, _ = objective.build()(predictions, targets, counts)
        torch.testing.assert_close(loss, expected.float())
        loss.backward()
        block = model.mtp_layers[0]
        params = [
            block.eh_proj.weight,
            block.attention.wo.weight,
            block.mtp_norm.weight,
            model.tok_embeddings.weight,
            model.lm_head.weight,
        ]
        gradients = [param.grad.clone() for param in params]
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
        model.zero_grad(set_to_none=True)
        model._skip_lm_head = True
        hidden = model(inputs, **kwargs)
        assert all(h.shape == (8, active.dim) for h in hidden)
        chunked = ChunkedLossWrapper(ChunkedLossWrapper.Config(loss_fn=objective, num_chunks=2))
        chunked.set_lm_head(model.lm_head)
        chunk_loss, _ = chunked(hidden, targets, counts)
        torch.testing.assert_close(chunk_loss, loss)
        chunk_loss.backward()
        for param, grad in zip(params, gradients, strict=True):
            torch.testing.assert_close(param.grad, grad)
        previous = block.eh_proj.weight.detach().clone()
        torch.optim.SGD(model.parameters(), lr=0.01).step()
        assert not torch.equal(previous, block.eh_proj.weight)
        model._skip_lm_head = False
        adapter = DeepSeekV3StateDictAdapter(active, None)
        path = tmp_path / "trained.pt"
        torch.save(adapter.to_hf(model.state_dict()), path)
        restored = active.build()
        restored.init_states(buffer_device=torch.device("cpu"))
        restored.load_state_dict(adapter.from_hf(torch.load(path, weights_only=True)), strict=True)
        with torch.no_grad():
            for before, after in zip(model(inputs, **kwargs), restored(inputs, **kwargs), strict=True):
                assert torch.equal(before, after)
