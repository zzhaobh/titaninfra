"""One direction per complete FlexShard matrix, independent of the model adapter."""

from types import SimpleNamespace

import pytest
import torch
from torchtitan.distributed.flex_shard.dist_muon import (
    DistMuon as FlexShardDistMuon,
)
from torchtitan.distributed.flex_shard.dist_muon import (
    _matrix_batch_views_from_shape,
)

from titaninfra.optimizers import dist_muon_core as core
from titaninfra.optimizers.inkling2_dist_muon import Inkling2DistMuon
from titaninfra.optimizers.kimi_vl_dist_muon import KimiVLDistMuon
from titaninfra.optimizers.muon import _batched_newton_schulz_impl


def test_adapters_share_direction_and_flexshard_writeback():
    for adapter in (Inkling2DistMuon, KimiVLDistMuon, core.DistMuon):
        assert adapter._compute_update is core.DistMuon._compute_update
        for method in ("_apply_update", "_prepare_local", "step"):
            assert getattr(adapter, method) is getattr(FlexShardDistMuon, method)


@pytest.mark.parametrize("local", [False, True])
def test_interleaved_blocks_share_no_gram_or_scaling(local):
    opt = object.__new__(core.DistMuon)
    opt._ns_device = None
    opt._ns_backend = "titaninfra"
    opt.param_groups = [dict(adjust_lr_fn="match_rms_adamw", ns_steps=3)]
    opt._matrix_views_by_fqn = {
        "projection": _matrix_batch_views_from_shape(
            torch.Size((24, 6)),
            matrix_row_sizes=(8, 4),
            logical_row_start=0,
        )
    }
    item = SimpleNamespace(fqn="projection", group_index=0, storage_is_compute_ready=local, lr_reference_shape=(8, 6))
    values = torch.randn(24, 6, generator=torch.Generator().manual_seed(54))
    original = values.reshape(2, 12, 6).clone()
    # The two unequal blocks within each head have separate norms and Gram matrices.
    expected_q = _batched_newton_schulz_impl(original[:, :8].bfloat16(), 3).float()
    expected_k = _batched_newton_schulz_impl(original[:, 8:].mT.bfloat16(), 3).mT.float()
    if local:
        expected_k.mul_((6 / 8) ** 0.5)
    opt._compute_update(item, values)
    torch.testing.assert_close(values.view_as(original), torch.cat((expected_q, expected_k), dim=1), atol=0, rtol=0)


def test_incomplete_block_fails_before_any_matrix_is_changed():
    opt = object.__new__(core.DistMuon)
    opt._ns_device = None
    opt._ns_backend = "titaninfra"
    opt.param_groups = [dict(adjust_lr_fn="match_rms_adamw", ns_steps=2)]
    opt._matrix_views_by_fqn = {
        "projection": _matrix_batch_views_from_shape(
            torch.Size((12, 6)),
            matrix_row_sizes=(8, 4),
            logical_row_start=0,
        )
    }
    item = SimpleNamespace(fqn="projection", group_index=0, storage_is_compute_ready=False)
    values = torch.ones(11, 6)
    with pytest.raises(ValueError, match="complete"):
        opt._compute_update(item, values)
    assert values.eq(1).all()


def test_first_update_receipt_excludes_dcp_leaf_initialization():
    from torchtitan.components.optim import OptimizersContainer
    from torchtitan.distributed.flex_shard.dist_muon import _MatrixBatchView

    leaf = object.__new__(core.DistMuon)
    leaf._ns_device = None
    weight = torch.ones(3, 4)
    leaf._matrix_views_by_fqn = {"w": (_MatrixBatchView(weight.shape, weight.stride(), 0),)}
    leaf.param_groups = [
        dict(
            params=[weight],
            param_names=["w"],
            adjust_lr_fn="match_rms_adamw",
            ns_steps=2,
            lr=0.0,
            weight_decay=0.1,
        )
    ]
    item = SimpleNamespace(fqn="w", group_index=0, storage_is_compute_ready=False)
    leaf.step = lambda: leaf._compute_update(item, weight.clone())
    owner = object.__new__(OptimizersContainer)
    torch.optim.Optimizer.__init__(owner, [weight], {})
    owner.optimizers = [leaf]
    core.bind_update_receipt(owner)
    leaf.step()
    assert owner.dist_muon_first_update is None
    leaf.param_groups[0]["lr"] = 0.00075
    owner.step()
    (receipt,) = owner.dist_muon_first_update
    assert receipt["members"] == ("w",)
    assert receipt["lr"] == 0.00075
    assert receipt["local_kernels"] == ["muon._newton_schulz_impl"]
    assert receipt["ns_dtype"] == "torch.bfloat16" and receipt["ns_backend"] == "titaninfra"
    leaf.param_groups[0]["lr"] = 0.00025
    owner.step()
    assert owner.dist_muon_first_update[0]["lr"] == 0.00075


def _matrix_config(**options):
    from torchtitan.components.optim import AdamW

    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer

    return MatrixDistMuonContainer.Config(
        adamw=AdamW.Config(pattern=".*", lr=0.003, weight_decay=0.125, fused=False, foreach=False),
        muon_lr=0.02,
        muon_momentum=0.75,
        muon_ns_steps=2,
        muon_weight_decay=0.25,
        muon_min_ndim_size=1,
        **options,
    )


def _reference_matrix_update(weight, gradient, momentum, *, lr, nesterov=True):
    """Independent unsharded oracle. Each slice uses its own scalar norm and Gram product."""
    momentum = torch.lerp(momentum, gradient, 0.25)
    prepared = torch.lerp(gradient, momentum, 0.75) if nesterov else momentum
    rows, cols = weight.shape[-2:]
    directions = []
    for matrix in prepared.reshape(-1, rows, cols):
        tall = (matrix if rows >= cols else matrix.mT).bfloat16()
        x = tall / (tall.norm() + 1e-7)
        for a, b, c in ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377)):
            gram = x.mT @ x
            # Match the BF16 multiply order in the scalar and batched kernels.
            quadratic = (c * gram) @ gram if weight.ndim == 2 else c * (gram @ gram)
            x = a * x + x @ (b * gram + quadratic)
        directions.append(x if rows >= cols else x.mT)
    direction = torch.stack(directions).view_as(weight).to(weight.dtype)
    scaled = lr * 0.2 * max(rows, cols) ** 0.5
    return (weight * (1 - lr * 0.25)).add_(direction, alpha=-scaled), momentum


@pytest.mark.parametrize("nesterov", [False, True])
def test_matrix_local_two_updates_match_independent_full_reference(nesterov):
    from torchtitan.models.common.linear import GroupedLinear, Linear

    from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan
    from titaninfra.optimizers._dist_muon_state import optimizer_label

    model = torch.nn.Module()
    model.dense = torch.nn.Linear(5, 3)
    model.packed = Linear.Config(in_features=3, out_features=5, num_linears=2).build()
    model.experts = GroupedLinear.Config(group_size=3, in_features=5, out_features=3, num_linears=2).build()
    model.shared = model.dense
    model.frozen = torch.nn.Linear(5, 3).requires_grad_(False)
    random = torch.Generator().manual_seed(37)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for parameter in params.values():
            parameter.normal_(generator=random)
    signature = build_matrix_plan(model, muon_min_ndim_size=1).signature()
    cfg = _matrix_config(muon_nesterov=nesterov, matrix_signature=signature)
    optim = cfg.build(model_parts=[model], parallelism_context=None)
    muon, adam = optim.optimizers
    assert isinstance(muon, core.LocalMatrixDistMuon) and optimizer_label(muon) == "DistMuon"
    assert not torch.distributed.is_initialized()
    names = ("dense.weight", "experts.weight", "packed.weight")
    assert tuple(muon.param_groups[0]["param_names"]) == names
    assert tuple(adam.param_groups[0]["param_names"]) == ("dense.bias",)
    expected = {name: p.detach().clone() for name, p in params.items()}
    momentum = {name: torch.zeros_like(params[name]) for name in names}
    bias = expected["dense.bias"]
    reference_adam = torch.optim.AdamW(
        [bias], lr=0.003, weight_decay=0.125, betas=(0.9, 0.95), foreach=False, fused=False
    )
    for rate in (0.02, 0.005):
        muon.param_groups[0]["lr"] = rate
        for parameter in params.values():
            parameter.grad = torch.randn(parameter.shape, generator=random)
        bias.grad = model.dense.bias.grad.clone()
        reference_adam.step()
        for name in names:
            expected[name], momentum[name] = _reference_matrix_update(
                expected[name], params[name].grad, momentum[name], lr=rate, nesterov=nesterov
            )
        optim.step()
        for name, actual in params.items():
            torch.testing.assert_close(actual, expected[name])
        flat = optim.state_dict()
        assert not any("shared." in key or "frozen." in key for key in flat)
        for name in names:
            torch.testing.assert_close(flat[f"state.{name}.momentum_buffer"], momentum[name])
        for field in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(flat[f"state.dense.bias.{field}"], reference_adam.state[bias][field])
    assert [group["lr"] for group in optim.dist_muon_first_update] == [0.02, 0.003]
    assert optim.dist_muon_first_update[0]["local_kernels"] == [
        "muon._batched_newton_schulz_impl",
        "muon._newton_schulz_impl",
    ]


def test_missing_local_matrix_gradient_cannot_partially_update_earlier_owner():
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Linear(5, 2))
    optim = _matrix_config().build(model_parts=[model])
    before = model[0].weight.detach().clone()
    model[0].weight.grad = torch.ones_like(model[0].weight)
    with pytest.raises(RuntimeError, match=r"1\.weight.*gradient"):
        optim.step()
    assert torch.equal(model[0].weight, before)
    assert not any(leaf.state for leaf in optim.optimizers)


@pytest.mark.parametrize(
    ("option", "reason"),
    [
        ({"ns_backend": "torchtitan"}, "TitanInfra"),
        ({"muon_scale_factor": 0.3}, "scale"),
        ({"max_nccl_ctas_for_comms": 1}, "CTA"),
        ({"layer_lr_overrides": {"weight": 1.5}}, "layer_lr_overrides"),
        ({"matrix_signature": "f" * 64}, "pre-sharding"),
    ],
)
def test_matrix_rejects_unsupported_execution_or_changed_inventory(option, reason):
    with pytest.raises(ValueError, match=reason):
        _matrix_config(**option).build(model_parts=[torch.nn.Linear(3, 5)])
