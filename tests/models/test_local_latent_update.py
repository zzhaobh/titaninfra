"""CPU structural updates and next-step restore for local Kimi and Inkling 2.

The CPU controls exercise TorchTitan AdamW with TitanInfra's native resume container.
They do not qualify distributed optimizers, fused attention, KDA or EP kernels.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from torchtitan.components.optim import AdamW
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention import attention as shared_attention
from torchtitan.models.common.moe import MoE, QuantileBalancedTopKRouter

from tests.mtp_flex import _cpu_attention
from tests.test_kimi_latent_moe import _grouped_mm_cpu
from titaninfra.models import load_model_spec
from titaninfra.models.inkling2 import attention as inkling_attention
from titaninfra.models.kimi_k3.model import KimiK3Model
from titaninfra.optimizers.resume import OptimizersContainer
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

_LENGTH = 128


@dataclass
class _Case:
    model: nn.Module
    probes: tuple[nn.Parameter, ...]
    forward: Callable[[torch.Generator], tuple[torch.Tensor, torch.Tensor]]
    register_hooks: Callable | None = None
    moe_visits: tuple[tuple[MoE, int], ...] = ()


@pytest.fixture
def cpu_kernels(monkeypatch):
    """Keep the production masks, score modifiers, routing, and expert equations."""
    monkeypatch.setattr(shared_attention, "_compiled_create_block_mask", create_block_mask)
    monkeypatch.setattr(FlexInnerAttention, "_compiled_flex_attn", staticmethod(_cpu_attention))
    monkeypatch.setattr(inkling_attention, "flex_attention", _cpu_attention)
    monkeypatch.setattr(
        inkling_attention, "_compiled_projected_flex_attention", inkling_attention._projected_flex_attention
    )
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm_cpu)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
            yield
    finally:
        torch.set_num_threads(threads)


def _positions():
    return torch.arange(_LENGTH) % (_LENGTH // 2)


def _regression(output, generator):
    target = torch.randn(output.shape, generator=generator)
    return output, F.mse_loss(output.float(), target)


def _kimi_k2_7():
    cfg = load_model_spec("kimi_k2_7", "debugmodel", seq_len=_LENGTH)
    projector = cfg.vision_encoder.projector.build()
    layer = cfg.layers[0].build()
    projector.init_states()
    layer.init_states()
    positions = _positions()
    mask = cfg.layers[0].attention.inner_attention.inner_attention.build_attention_metadata(positions)
    maxima = layer.attention.inner_attention.inner_attention.max_attention_logits_H

    def forward(generator):
        merged = torch.randn(_LENGTH, projector.merged_dim, generator=generator)
        output = layer(projector(merged), attention_metadata=mask, positions=positions)
        # This component control observes the QK-Clip statistics below threshold.
        # The DTensor rescaling hook requires the distributed model.
        assert len(maxima) == 1
        peaks = maxima.pop()
        assert torch.isfinite(peaks).all() and peaks.max() < 100
        return _regression(output, generator)

    model = nn.ModuleDict({"projector": projector, "layer": layer})
    return _Case(model, (projector.linear_2.weight, layer.attention.wo.weight), forward)


def _kimi_k3():
    cfg = load_model_spec("kimi_k3", "debugmodel", attn_backend="flex", seq_len=_LENGTH)
    # Use the first complete MLA + LatentMoE block. KDA layers require a device kernel.
    layer = cfg.layers[3].build()
    layer.init_states()
    positions = _positions()
    mask = cfg.layers[3].attention.inner_attention.inner_attention.build_attention_metadata(positions)
    moe = layer.feed_forward

    def forward(generator):
        inputs = torch.randn(_LENGTH, cfg.dim, generator=generator)
        residual = torch.randn(_LENGTH, 1, cfg.dim, generator=generator)
        output, blocks = layer(inputs, residual, attention_metadata=mask, positions=positions)
        torch.testing.assert_close(blocks, residual, rtol=0, atol=0)
        return _regression(output, generator)

    return _Case(
        layer,
        (layer.attention.wo.weight, moe.routed_up.weight),
        forward,
        KimiK3Model._register_optimizer_hooks,
        ((moe, 1),),
    )


def _kimi_k3_1():
    from titaninfra.models.deepseek_v4._compression import _weighted_relu_scores

    cfg = load_model_spec("kimi_k3_1", "debugmodel", seq_len=_LENGTH)
    attention = cfg.first_full_attention
    idx = attention.indexer.build()
    idx.init_states()
    # Every causal key fits in the debug top-k. Evaluate the score function on
    # that set without calling Attention Gym's selection or sparse gather.
    positions = _positions()
    assert attention.inner_attention.inner_indexer.topk >= positions.max().item() + 1
    row = torch.arange(_LENGTH)
    valid = (row[None, :] <= row[:, None]) & (row[None, :] >= (row - positions)[:, None])

    def forward(generator):
        query = torch.randn(_LENGTH, attention.indexer.wq_b.in_features, generator=generator)
        hidden = torch.randn(_LENGTH, cfg.dim, generator=generator)
        q, k, w = idx(query, hidden)
        logits = torch.einsum("thd,kd->thk", q, k)
        scores = _weighted_relu_scores(logits, w, valid)
        assert scores[~valid].isneginf().all()
        return _regression(scores[valid], generator)

    return _Case(idx, (idx.wq_b.weight, idx.wk.weight, idx.weights_proj.weight), forward)


def _inkling(flavor, expected_visits):
    cfg = load_model_spec("inkling2", flavor, seq_len=_LENGTH)
    model = cfg.build()
    model.init_states()
    positions = _positions()
    masks = model._get_attention_metadata(positions)
    visits = []
    for index, block in enumerate(model.layers.values()):
        block.register_forward_pre_hook(lambda _mod, _args, i=index: visits.append(i))

    def forward(generator):
        tokens = torch.randint(cfg.vocab_size, (_LENGTH,), generator=generator)
        visits.clear()
        logits = model(tokens, positions=positions, attention_metadata=masks)
        assert visits == expected_visits
        labels = tokens[1:].masked_fill(positions[1:] == 0, -100)
        return logits, F.cross_entropy(logits[:-1].float(), labels)

    probes = (model.layers["0"].attention.wq.weight, model.lm_head.weight)
    if flavor == "debug-mini":
        probes += (model.layers["2"].message_gates["q"].message_gate_proj.weight,)
    moe_visits = tuple((block.feed_forward, expected_visits.count(i)) for i, block in enumerate(model.layers.values()))
    return _Case(model, probes, forward, model._register_optimizer_hooks, moe_visits)


def _inkling_small():
    return _inkling("debug-small", [0, 1, 2, 3])


def _inkling_mini():
    return _inkling("debug-mini", [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7])


def _build(factory, seed):
    torch.random.default_generator.manual_seed(seed)
    case = factory()
    assert all(param.device.type == "cpu" for param in case.model.parameters())
    config = AdamW.Config(pattern=".*", lr=1e-3, weight_decay=0.0, foreach=False, fused=False)
    optimizer = OptimizersContainer.Config(optimizers=[config]).build(model_parts=[case.model])
    if case.register_hooks is not None:
        context = SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda name: None)
        case.register_hooks(optimizer, [case.model], context)
    return case, optimizer


def _next_bias(moe: MoE, visits: int) -> torch.Tensor:
    """Include every recurrent visit in one optimizer hook per physical layer."""
    router = moe.router
    counts = router.tokens_per_expert_E.float()
    assert counts.sum() == _LENGTH * visits * router.top_k
    if isinstance(router, QuantileBalancedTopKRouter):
        balancer = router.quantile_balancer
        hist = balancer.required_bias_histogram_EB
        assert (hist.sum(-1) == _LENGTH * visits).all()
        return balancer.estimate_expert_bias(hist, moe.expert_bias_E)
    delta = moe.load_balance_coeff * (counts.mean() - counts).sign()
    return moe.expert_bias_E + (delta - delta.mean())


def _update(case, optimizer, step):
    optimizer.zero_grad(set_to_none=True)
    snapshots = [param.detach().clone() for param in case.probes]
    output, loss = case.forward(torch.Generator().manual_seed(4200 + step))
    assert torch.isfinite(output).all() and torch.isfinite(loss)
    loss.backward()
    for name, param in case.model.named_parameters():
        if param.grad is not None:
            assert param.grad.isfinite().all(), name
    for param in case.probes:
        assert param.grad is not None and param.grad.count_nonzero()
    expected_biases = [(moe, _next_bias(moe, visits)) for moe, visits in case.moe_visits]
    optimizer.step()
    for before, param in zip(snapshots, case.probes, strict=True):
        assert not torch.equal(before, param)
        state = optimizer.optimizers[0].state[param]
        assert state["step"].item() == step
        for moment in ("exp_avg", "exp_avg_sq"):
            assert torch.isfinite(state[moment]).all() and state[moment].count_nonzero()

    for moe, expected in expected_biases:
        torch.testing.assert_close(moe.expert_bias_E, expected, rtol=0, atol=0)
        assert not moe.router.tokens_per_expert_E.count_nonzero()
        if isinstance(moe.router, QuantileBalancedTopKRouter):
            assert not moe.router.quantile_balancer.required_bias_histogram_EB.count_nonzero()
    return output.detach(), loss.detach(), [param.grad for param in case.probes]


def _compare_optimizer(actual_state, expected_state):
    assert actual_state.keys() == expected_state.keys()
    for name, value in expected_state.items():
        if isinstance(value, torch.Tensor):
            assert value.isfinite().all(), name
            torch.testing.assert_close(actual_state[name], value, atol=0, rtol=0, msg=name)
        else:
            assert actual_state[name] == value, name


@pytest.mark.parametrize("factory", [_kimi_k2_7, _kimi_k3, _kimi_k3_1, _inkling_small, _inkling_mini])
def test_local_component_update_and_resume(cpu_kernels, tmp_path, factory):
    install_preserve_state_dtype_on_load_compat()
    control, optimizer = _build(factory, 421)
    _update(control, optimizer, 1)
    path = tmp_path / "step-1.pt"
    torch.save({"model": control.model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    expected = _update(control, optimizer, 2)

    restored, new_optimizer = _build(factory, 812)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    restored.model.load_state_dict(saved["model"], strict=True)
    new_optimizer.load_state_dict(saved["optimizer"])
    torch.testing.assert_close(restored.model.state_dict(), saved["model"], atol=0, rtol=0)
    _compare_optimizer(new_optimizer.state_dict(), saved["optimizer"])
    actual = _update(restored, new_optimizer, 2)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(restored.model.state_dict(), control.model.state_dict(), atol=0, rtol=0)
    _compare_optimizer(new_optimizer.state_dict(), optimizer.state_dict())
