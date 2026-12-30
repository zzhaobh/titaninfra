"""Tiny native grouped adapters with a CPU stand-in for the GPU GEMM only.

EP assertions cover declared placements and the mathematical gradient sum.
Actual collectives and sharded optimizer state require a distributed run.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import Tensor
from torch.distributed.tensor import Replicate, Shard
from torchtitan.models.base.sharding import resolve_placements

from titaninfra.config import LoRAConfig
from titaninfra.lora import apply_lora_transform
from titaninfra.lora_export import merge_lora_state_dict
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe


def _grouped_mm(rows: Tensor, weights: Tensor, *, offs: Tensor) -> Tensor:
    assert offs[-1] == len(rows) and len(offs) == len(weights)
    chunks = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([chunk @ w for chunk, w in zip(chunks, weights, strict=True)])


def _row_reference(x: Tensor, ids: Tensor, base: Tensor, a: Tensor, b: Tensor) -> Tensor:
    # Use original token order, indexing each factor separately. Autograd
    # accumulates all visits to a shared factor, including across EP owners.
    outputs = []
    for row, expert in zip(x, ids, strict=True):
        left = a if a.ndim == 2 else a[expert]
        right = b if b.ndim == 2 else b[expert]
        outputs.append((base[expert] + 2 * (right @ left)) @ row.float())
    return torch.stack(outputs)


@pytest.mark.parametrize("layout", ["per_expert", "shared_outer"])
@pytest.mark.parametrize("name", ["w13", "w2"])
def test_native_factor_placement_order_gradients_and_merge(monkeypatch, name, layout):
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm)
    config = _moe(MODEL_FLAVORS["debugmodel"], enable_ep=True)
    request = LoRAConfig(rank=8, target_modules=["w13", "w2"], expert_adapter_layout=layout)
    experts = apply_lora_transform(config, request).routed_experts
    layer = getattr(experts, name).build()
    with torch.no_grad():
        layer.init_states()
    a, b = layer.lora_a.weight, layer.lora_b.weight
    assert not layer.weight.requires_grad and a.requires_grad and b.requires_grad
    assert not b.count_nonzero() and a.count_nonzero()
    shared_a = layout == "shared_outer" and name == "w13"
    shared_b = layout == "shared_outer" and name == "w2"
    assert a.shape == ((8, layer.weight.size(-1)) if shared_a else (4, 8, layer.weight.size(-1)))
    assert b.shape == ((64, 8) if shared_b else (*layer.weight.shape[:-1], 8))
    mesh = SimpleNamespace(mesh_dim_names=("dp_replicate", "edp_shard", "ep"), size=(1, 1, 2).__getitem__)
    for factor, shared in ((layer.lora_a, shared_a), (layer.lora_b, shared_b)):
        placements = resolve_placements(factor._sharding_config.state_shardings["weight"], mesh)
        assert placements[-1] == (Replicate() if shared else Shard(0))

    # Exact binary fractions keep the BF16 control free of rounding noise.
    # Distinct experts and opposite gate/up signs catch swapped slices.
    with torch.no_grad():
        layer.weight.zero_()
        for i, matrix in enumerate(layer.weight):
            matrix[..., 0] = (i + 1) / 16
            matrix[..., 1] = 1 / 32
            if name == "w13":
                matrix[1].neg_()
        a.zero_()
        a[..., 0] = 1 / 8
    base = layer.weight.detach().clone()
    # Uneven row counts with an empty expert on the first simulated owner.
    ids = torch.tensor([2, 0, 2, 3, 0, 2])
    order = ids.argsort(stable=True)
    restore = order.argsort()
    offsets = ids.bincount(minlength=4).cumsum(0, dtype=torch.int32)
    rows = torch.zeros(len(ids), layer.weight.size(-1), dtype=torch.bfloat16)
    rows[:, 0] = 1
    rows[::2, 1] = 1
    optimizer = torch.optim.SGD([a, b], lr=1 / 8)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        left = a.detach().clone().requires_grad_()
        right = b.detach().clone().requires_grad_()
        reference = _row_reference(rows, ids, base, left, right)
        actual = layer(rows[order], offsets)[restore].float()
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        (actual.sum() / 8).backward()
        (reference.sum() / 8).backward()
        torch.testing.assert_close(a.grad, left.grad)
        torch.testing.assert_close(b.grad, right.grad)
        assert bool(a.grad.count_nonzero()) == bool(step)
        assert b.grad.count_nonzero() and layer.weight.grad is None
        if not shared_a:
            assert not a.grad[1].count_nonzero()
        if not shared_b:
            assert not b.grad[1].count_nonzero()
        if not step:
            optimizer.step()
            assert b.count_nonzero() and torch.equal(base, layer.weight)

    # Extract one projection from the native state, preserving its W13/W2
    # suffix so the exporter's grouped layout checks run on the right axes.
    selected = request.model_copy(update={"target_modules": [name]})
    state = {f"{name}.{key}": value for key, value in layer.state_dict().items()}
    merged = merge_lora_state_dict(state, selected, expected_targets=[name])
    merged_rows = torch.stack([merged[f"{name}.weight"][e] @ row.float() for row, e in zip(rows, ids, strict=True)])
    torch.testing.assert_close(merged_rows, actual, atol=0, rtol=0)


def test_grouped_rejects_rank_without_required_alignment():
    config = _moe(MODEL_FLAVORS["debugmodel"], enable_ep=False)
    with pytest.raises(ValueError, match="w13|8"):
        apply_lora_transform(config, LoRAConfig(rank=3, target_modules=["w13"]))
