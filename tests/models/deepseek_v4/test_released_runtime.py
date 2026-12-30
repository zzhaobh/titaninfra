"""Small, loaded V4 controls using the original gate and activation equations."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.moe")

from torchtitan.models.common import LimitedSwiGLU  # noqa: E402

from titaninfra.models.deepseek_v4 import build_model_config, enable_mtp, model_registry  # noqa: E402
from titaninfra.models.deepseek_v4.flavors import _make_v4_moe_config  # noqa: E402
from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter  # noqa: E402


def _reference(gate_up):
    gate, up = gate_up.unbind(-2)
    return F.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)


@pytest.mark.parametrize("flavor", ["Flash", "Pro"])
def test_limits_cover_routed_shared_and_prediction_gradients(flavor):
    spec = enable_mtp(model_registry(flavor))
    values = torch.tensor([-40.0, -10.125, -10.0, -9.875, -2.0, 0.0, 9.875, 10.0, 10.125, 40.0])
    gate, up = torch.meshgrid(values, values, indexing="ij")
    inputs = torch.stack([gate, up], dim=-2)
    for block in (spec.layers[0], spec.layers[-1], spec.mtp_layers[0]):
        for branch in (block.feed_forward.routed_experts, block.feed_forward.shared_experts):
            fn = branch.activation_fn.build()
            assert isinstance(fn, LimitedSwiGLU)
            x = inputs.clone().requires_grad_()
            y = _reference(x)
            (reference_grad,) = torch.autograd.grad(y.sum(), x)
            result = fn(x)
            (result_grad,) = torch.autograd.grad(result.sum(), x)
            torch.testing.assert_close(result, y)
            torch.testing.assert_close(result_grad, reference_grad)
            assert result[1, -1].item() != result[2, -1].item()


def _spec():
    # Retain the native sliding, CSA and HCA blocks. Use the same small MoE
    # factory in each, with three absolute hash layers and a normal fourth.
    spec = build_model_config("debugmodel", seq_len=128, indexer_loss_coeff=0)
    for index, layer in enumerate(spec.layers):
        layer.feed_forward = _make_v4_moe_config(
            layer_id=index,
            dim=spec.dim,
            moe_inter_dim=64,
            num_experts=8,
            num_shared_experts=1,
            top_k=6,
            vocab_size=spec.vocab_size,
            n_hash_layers=3,
            route_norm=True,
            route_scale=1.5,
            swiglu_limit=10.0,
            load_balance_coeff=0.001,
            enable_sp=False,
            enable_ep=False,
        )
    return enable_mtp(spec)


def _cpu_grouped_mm(rows, weights, *, offs):
    # Only the grouped CUDA GEMM is replaced. The dispatcher still supplies
    # the real token permutation, expert offsets, weights and score placement.
    assert len(weights) == len(offs) and int(offs[-1]) == len(rows)
    chunks = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([chunk @ w for chunk, w in zip(chunks, weights, strict=True)])


def _gate(module, inputs, bias, ids):
    scores = F.softplus(F.linear(inputs.float(), module.gate.weight.float())).sqrt()
    if module.hash:
        order = module.tid2eid[ids]
    else:
        order = (scores + bias).topk(6, dim=-1).indices
    weights = scores.gather(-1, order)
    weights = weights / weights.sum(-1, keepdim=True) * 1.5
    return weights, order


def _forward(model):
    positions = torch.arange(128)
    ids = (positions * 7 + 1) % 127
    return model(
        (ids, ids + 1),
        positions=positions,
        attention_metadata=model._get_attention_metadata(positions),
        mtp_input_valid_masks=(torch.ones_like(ids, dtype=torch.bool),),
    )


def _compare_reference(model, monkeypatch):
    observed = []
    handles = []
    activations = []

    def check_gate(module, args, kwargs, output):
        expected_weights, expected_ids = _gate(module, args[0], args[1], kwargs.get("input_ids_T"))
        weights, experts, _ = output
        torch.testing.assert_close(experts, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights)
        observed.append(module.layer_id)

    def witness(branch):
        values = []

        def remember(module, args, output):
            values.append(_reference(output))

        def compare(module, args):
            torch.testing.assert_close(args[0], values.pop())
            activations.append(branch)

        handles.append(branch.w13.register_forward_hook(remember))
        handles.append(branch.w2.register_forward_pre_hook(compare))

    blocks = [*model.layers.values(), *model.mtp]
    for block in blocks:
        ffn = block.feed_forward
        handles.append(ffn.router.register_forward_hook(check_gate, with_kwargs=True))
        witness(ffn.routed_experts)
        witness(ffn.shared_experts)
    try:
        native = _forward(model)
    finally:
        for handle in handles:
            handle.remove()
    assert observed == [0, 1, 2, 3, 4]
    assert len(activations) == 2 * len(blocks)

    def reference_gate(self, x, bias, *, input_ids_T=None, **kwargs):
        weights, experts = _gate(self, x, bias, input_ids_T)
        routes = torch.zeros(len(x), self.num_experts, dtype=torch.bool, device=x.device)
        return weights, experts, routes.scatter_(1, experts, True)

    with monkeypatch.context() as patch:
        patch.setattr(type(blocks[0].feed_forward.router), "forward", reference_gate)
        patch.setattr(LimitedSwiGLU, "__call__", lambda self, x, **kwargs: _reference(x))
        reference = _forward(model)
    for logits, expected in zip(native, reference, strict=True):
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(logits.log_softmax(-1), expected.log_softmax(-1))


def _update(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    logits = _forward(model)
    loss = sum(F.cross_entropy(x, torch.arange(len(x)) + depth + 2) for depth, x in enumerate(logits))
    loss.backward()
    for block in [*model.layers.values(), *model.mtp]:
        for branch in (block.feed_forward.routed_experts, block.feed_forward.shared_experts):
            grad = branch.w13.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero()
    optimizer.step()
    return loss.detach()


def test_loaded_tables_activations_logprobs_update_and_resume(monkeypatch):
    # This is an optimizer-independent CPU checkpoint control. The distributed
    # optimizer, packed FP4/FP8 reader and fused CUDA attention need separate runs.
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(1187)
        spec = _spec()
        adapter = DeepSeekV4StateDictAdapter(spec)
        model = spec.build()
        model.init_states(buffer_device=torch.device("cpu"))
        weights = adapter.to_hf(model.state_dict())
        for i in range(3):
            weights[f"layers.{i}.ffn.gate.tid2eid"] = (torch.arange(spec.vocab_size)[:, None] + torch.arange(6) + i) % 8
        weights["layers.3.ffn.gate.bias"] = torch.linspace(-0.4, 0.4, 8)
        model.load_state_dict(adapter.from_hf(weights))
        del weights
        with torch.no_grad():
            for i in range(3):
                table = model.layers[str(i)].feed_forward.router.tid2eid
                assert torch.equal(table[79], (79 + torch.arange(6) + i) % 8)
            _compare_reference(model, monkeypatch)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = model.mtp[0].e_proj.weight.detach().clone()
        _update(model, optimizer)
        assert not torch.equal(before, model.mtp[0].e_proj.weight)
        restored = spec.build()
        restored.init_states(buffer_device=torch.device("cpu"))
        restored.load_state_dict(adapter.from_hf(adapter.to_hf(model.state_dict())))
        resumed = torch.optim.AdamW(restored.parameters(), lr=1e-4)
        resumed.load_state_dict(deepcopy(optimizer.state_dict()))
        torch.testing.assert_close(_update(model, optimizer), _update(restored, resumed))
        expected = model.state_dict()
        for name, value in restored.state_dict().items():
            torch.testing.assert_close(value, expected[name])


def test_hash_routing_across_simulated_stage_boundary(monkeypatch):
    """A local split verifies the stage contract, without claiming PP communication."""
    from torchtitan.distributed.pipeline_parallel import split_module
    from torchtitan.models.common.decoder import Decoder

    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
    monkeypatch.setattr(Decoder, "_parallelize", lambda self, context: None)
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        spec = build_model_config("debugmodel", seq_len=128, indexer_loss_coeff=0)
        spec.layers = spec.layers[:2]
        model = spec.build()
        model.init_states(buffer_device=torch.device("cpu"))
        first = split_module(model, ["tok_embeddings", "layers.0"])
        second = split_module(model, ["layers.1", "norm", "lm_head"])
        first._parallelize(None)
        assert not any(name.startswith("hc_head_") for name, _ in first.named_parameters())
        positions = torch.arange(16)
        tokens = positions + 1
        kwargs = {"positions": positions, "attention_metadata": model._get_attention_metadata(positions)}
        expected = model(tokens, **kwargs)
        hidden = first(tokens, **kwargs)
        assert hidden.shape == (len(tokens), spec.hc_mult, spec.dim)
        actual = second(hidden, input_ids_T=tokens, **kwargs)
        torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="input_ids_T"):
            second(hidden, **kwargs)
