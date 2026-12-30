"""Fixed-matrix acceptance for the local Inkling DistMuon kernel."""

import pytest
import torch
from torch.distributed.tensor import Replicate, Shard
from torchtitan.distributed.flex_shard import ComputeLayout, Owned

from titaninfra.optimizers import inkling2_dist_muon_kernel as kernel
from titaninfra.optimizers import muon
from titaninfra.optimizers.muon import _batched_newton_schulz_impl, _newton_schulz_impl

_DENSE = "layers.6.attention.wq.weight"
_W13 = "layers.6.feed_forward.routed_experts.w13.weight"
_W2 = "layers.6.feed_forward.routed_experts.w2.weight"


def _contract(fqn, global_shape, *, owned=True):
    if fqn in (_W13, _W2):
        return {
            "fqn": fqn,
            "global_shape": global_shape,
            "mesh_degrees": {"dp_replicate": 2, "edp_shard": 1, "ep": 4},
            "compute_layout": ComputeLayout(
                shardings_by_mesh_axis={"dp_replicate": Replicate(), "edp_shard": Shard(0), "ep": Shard(0)},
                shard_order_by_tensor_dim={0: ("ep", "edp_shard")},
            ),
        }
    return {
        "fqn": fqn,
        "global_shape": global_shape,
        "mesh_degrees": {"dp_replicate": 2, "dp_shard": 4},
        "compute_layout": ComputeLayout(shardings_by_mesh_axis={"dp_replicate": Replicate(), "dp_shard": Owned()}),
        "owned": owned,
    }


def _toy_inventory(monkeypatch, shape):
    # Small deterministic matrices test the transform without allocating
    # full Mini expert weights or using the input to establish boundaries.
    fqn = {2: _DENSE, 3: _W2, 4: _W13}[len(shape)]
    global_shape = (shape[0] * 4, *shape[1:]) if fqn != _DENSE else shape
    role = kernel._NATIVE_DENSE if fqn == _DENSE else kernel._NATIVE_EXPERT
    monkeypatch.setattr(kernel, "_matrix_inventory", lambda: {fqn: (global_shape, role)})
    return _contract(fqn, global_shape)


def _reference(matrix, ns_dtype, steps, *, batched=False):
    transpose = matrix.shape[-2] < matrix.shape[-1]
    tall = matrix.mT if transpose else matrix
    math = _batched_newton_schulz_impl if batched else _newton_schulz_impl
    direction = math(tall.to(ns_dtype), steps)
    return (direction.mT if transpose else direction).to(matrix.dtype)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("ns_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (5, 5), (3, 3, 5), (3, 2, 3, 5)])
def test_eager_fixed_matrices_match_same_shape_reference(shape, ns_dtype, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    backing = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32, device=device)
    # Noncontiguous last dimensions exercise in-place writeback after the matrix view.
    compute = backing.sin().reshape(*shape[:-2], shape[-1], shape[-2]).mT
    matrices = compute.flatten(0, 1) if len(shape) == 4 else compute
    expected = _reference(matrices, ns_dtype, 3, batched=len(shape) > 2).reshape(shape)
    contract = _toy_inventory(monkeypatch, shape)
    stride = compute.stride()
    if len(shape) > 2:
        perturbed = compute.clone(memory_format=torch.preserve_format)
        index = (0, 0) if len(shape) == 4 else (0,)
        perturbed[index].zero_()
        assert perturbed.stride() == stride
        kernel.inkling2_dist_muon_direction_(perturbed, steps=3, ns_dtype=ns_dtype, compile_ns=False, **contract)
        flat = perturbed.reshape(-1, *shape[-2:])
        assert torch.count_nonzero(flat[0]).item() == 0
        assert torch.count_nonzero(expected.reshape_as(flat)[0]).item() > 0
        # Keep dispatch shape and strides fixed when checking independence.
        # Only the edited expert projection may change, even within W13.
        assert torch.equal(flat[1:], expected.reshape_as(flat)[1:])

    kernel.inkling2_dist_muon_direction_(compute, steps=3, ns_dtype=ns_dtype, compile_ns=False, **contract)
    assert compute.stride() == stride
    assert torch.equal(compute, expected)


def test_compiled_packed_dispatch_preserves_separate_matrices_and_storage_dtype(monkeypatch):
    observed = []

    def batch(ns_input, steps):
        observed.append((ns_input.shape, ns_input.dtype, steps))
        return ns_input.clone()

    monkeypatch.setattr(muon, "_batched_newton_schulz_compiled", batch)
    compute = torch.arange(60, dtype=torch.bfloat16).reshape(2, 2, 3, 5)
    original = compute.clone()
    kernel.inkling2_dist_muon_direction_(
        compute, steps=7, ns_dtype=torch.float32, compile_ns=True, **_toy_inventory(monkeypatch, (2, 2, 3, 5))
    )
    assert observed == [(torch.Size((4, 5, 3)), torch.float32, 7)]
    assert torch.equal(compute, original)


def test_empty_dense_non_owner_skips_kernel(monkeypatch):
    def forbidden(*_args):
        pytest.fail("a declared non-owner must skip NS")

    monkeypatch.setattr(muon, "_newton_schulz_compiled", forbidden)
    compute = torch.empty(0, 2304)
    kernel.inkling2_dist_muon_direction_(
        compute, steps=5, ns_dtype=torch.bfloat16, compile_ns=True, **_contract(_DENSE, (3072, 2304), owned=False)
    )


@pytest.mark.parametrize(
    ("fqn", "global_shape", "bad_shape", "owned"),
    [
        (_DENSE, (3072, 2304), (768, 2304), True),
        (_DENSE, (3072, 2304), (3072, 576), True),
        (_DENSE, (3072, 2304), (0, 2304), True),
        (_DENSE, (3072, 2304), (0, 576), False),
        (_DENSE, (3072, 2304), (1, 2304), False),
        (_W13, (128, 2, 1152, 2304), (32, 1, 1152, 2304), None),
        (_W13, (128, 2, 1152, 2304), (32, 2, 576, 2304), None),
        (_W13, (128, 2, 1152, 2304), (32, 2304, 2304), None),
        (_W2, (128, 2304, 1152), (32, 2304, 576), None),
        (_W2, (128, 2304, 1152), (0, 2304, 1152), None),
        (_W2, (128, 2304, 1152), (16, 2304, 1152), None),
    ],
)
def test_real_inventory_rejects_partial_or_empty_views_before_ns(fqn, global_shape, bad_shape, owned, monkeypatch):
    def forbidden(*_args):
        pytest.fail("invalid shard reached NS")

    monkeypatch.setattr(muon, "_newton_schulz_impl", forbidden)
    monkeypatch.setattr(muon, "_batched_newton_schulz_impl", forbidden)
    compute = torch.ones(()).expand(bad_shape)
    with pytest.raises(ValueError, match="complete logical matrices"):
        kernel.inkling2_dist_muon_direction_(
            compute, steps=5, ns_dtype=torch.float32, compile_ns=False, **_contract(fqn, global_shape, owned=owned)
        )


@pytest.mark.parametrize("axis_layout", [Shard(0), Shard(1), Replicate()])
def test_dense_rejects_wrong_placements_even_with_complete_shape(axis_layout):
    contract = _contract(_DENSE, (3072, 2304))
    contract["compute_layout"] = ComputeLayout(
        shardings_by_mesh_axis={"dp_replicate": Replicate(), "dp_shard": axis_layout}
    )
    with pytest.raises(ValueError, match="layout must match"):
        kernel.inkling2_dist_muon_direction_(
            torch.ones(()).expand(3072, 2304), steps=5, ns_dtype=torch.float32, compile_ns=False, **contract
        )


@pytest.mark.parametrize("invalid", ["projection_split", "wrong_order", "wrong_mesh"])
def test_expert_rejects_wrong_layout_even_with_complete_shape(invalid):
    contract = _contract(_W2, (128, 2304, 1152))
    axes = {"dp_replicate": Replicate(), "edp_shard": Shard(0), "ep": Shard(0)}
    order = {0: ("ep", "edp_shard")}
    if invalid == "projection_split":
        axes["ep"] = Shard(1)
        order = {}
    elif invalid == "wrong_order":
        order = {0: ("edp_shard", "ep")}
    else:
        contract["mesh_degrees"]["ep"] = 2
    contract["compute_layout"] = ComputeLayout(shardings_by_mesh_axis=axes, shard_order_by_tensor_dim=order)
    with pytest.raises(ValueError, match="layout must match"):
        kernel.inkling2_dist_muon_direction_(
            torch.ones(()).expand(32, 2304, 1152), steps=5, ns_dtype=torch.float32, compile_ns=False, **contract
        )


def test_global_shape_and_fqn_cannot_be_inferred_from_local_matrix():
    for fqn, shape, reason in [
        (_DENSE, (4, 5), "global shape"),
        ("layers.6.attention.wgate.weight", (3072, 2304), "no complete-matrix"),
        ("layers.24.attention.wq.weight", (3072, 2304), "no complete-matrix"),
    ]:
        with pytest.raises(ValueError, match=reason):
            kernel.inkling2_dist_muon_direction_(
                torch.ones(4, 5), steps=5, ns_dtype=torch.float32, compile_ns=False, **_contract(fqn, shape)
            )


@pytest.mark.parametrize(
    ("compute", "steps", "ns_dtype", "compile_ns", "message"),
    [
        (torch.empty(3, 5, device="meta"), 5, torch.float32, False, "CPU or CUDA"),
        (torch.empty(3, 5, dtype=torch.float64), 5, torch.float32, False, "FP32 or BF16"),
        (torch.empty(3, 5), 5, torch.float16, False, "FP32 or BF16"),
        (torch.empty(3, 5), 0, torch.float32, False, "positive integer"),
        (torch.empty(3, 5), 5, torch.float32, 1, "boolean compile flag"),
    ],
)
def test_invalid_contract(compute, steps, ns_dtype, compile_ns, message):
    with pytest.raises(ValueError, match=message):
        kernel.inkling2_dist_muon_direction_(
            compute, steps=steps, ns_dtype=ns_dtype, compile_ns=compile_ns, **_contract(_DENSE, (3072, 2304))
        )


@pytest.mark.parametrize("shape", [(3, 5), (2, 2, 3, 5)])
@pytest.mark.parametrize("mode", [False, True])
def test_explicit_inductor_mode_selects_only_the_full_matrix_kernel(shape, mode, monkeypatch):
    compute = torch.ones(shape, dtype=torch.bfloat16)
    contract = _toy_inventory(monkeypatch, shape)
    expected_impl = _newton_schulz_impl if len(shape) == 2 else _batched_newton_schulz_impl
    calls = []

    def compile_stub(impl, deterministic):
        calls.append((impl, deterministic))
        return lambda value, steps: value

    monkeypatch.setattr(muon, "_compile_ns_with_determinism", compile_stub)
    with pytest.raises(ValueError, match="compile_ns=True"):
        kernel.inkling2_dist_muon_direction_(
            compute, steps=5, ns_dtype=torch.bfloat16, compile_ns=False, ns_inductor_deterministic=mode, **contract
        )
    kernel.inkling2_dist_muon_direction_(
        compute, steps=5, ns_dtype=torch.bfloat16, compile_ns=True, ns_inductor_deterministic=mode, **contract
    )
    assert calls == [(expected_impl, mode)]


@pytest.mark.parametrize("owned", [True, False])
def test_ep8_conv_kernel_uses_whole_matrix_or_skips_non_owner(owned, monkeypatch):
    seen = []

    def ns(matrix, steps):
        seen.append((tuple(matrix.shape), matrix.dtype, steps))
        return matrix

    monkeypatch.setattr(muon, "_newton_schulz_impl", ns)
    fqn = "layers.5.attention.k_conv_weight"
    compute = torch.zeros(4 if owned else 0, 1024, dtype=torch.bfloat16)
    kwargs = dict(
        fqn=fqn,
        global_shape=(4, 1024),
        compute_layout=ComputeLayout(shardings_by_mesh_axis={"dp_shard": Owned()}),
        mesh_degrees={"dp_shard": 8},
        owned=owned,
        steps=5,
        ns_dtype=torch.bfloat16,
        compile_ns=False,
    )
    kernel.inkling2_dist_muon_direction_(compute, **kwargs)
    assert seen == ([((1024, 4), torch.bfloat16, 5)] if owned else [])
    with pytest.raises(ValueError, match="complete logical matrices"):
        kernel.inkling2_dist_muon_direction_(torch.empty(1, 1024), **kwargs)
    with pytest.raises(ValueError, match="eager BF16"):
        kernel.inkling2_dist_muon_direction_(compute, **(kwargs | {"ns_dtype": torch.float32}))


def test_ep8_w13_passes_32_independent_complete_matrices(monkeypatch):
    seen = []

    def ns(matrices, steps):
        seen.append((tuple(matrices.shape), matrices.dtype, steps))
        return matrices

    monkeypatch.setattr(muon, "_batched_newton_schulz_impl", ns)
    monkeypatch.setattr(kernel, "_matrix_inventory", lambda: {_W13: ((128, 2, 3, 5), kernel._NATIVE_EXPERT)})
    compute = torch.arange(16 * 2 * 3 * 5, dtype=torch.bfloat16).reshape(16, 2, 3, 5)
    kwargs = dict(
        fqn=_W13,
        global_shape=(128, 2, 3, 5),
        compute_layout=ComputeLayout(shardings_by_mesh_axis={"edp_shard": Replicate(), "ep": Shard(0)}),
        mesh_degrees={"edp_shard": 1, "ep": 8},
        steps=5,
        ns_dtype=torch.bfloat16,
        compile_ns=False,
    )
    original = compute.clone()
    kernel.inkling2_dist_muon_direction_(compute, **kwargs)
    assert seen == [((32, 5, 3), torch.bfloat16, 5)]
    assert torch.equal(compute, original)
    with pytest.raises(ValueError, match="complete logical matrices"):
        kernel.inkling2_dist_muon_direction_(compute[:, :1], **kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (3, 3, 5), (3, 2, 3, 5)])
def test_native_direction_matches_pinned_torchtitan_and_preserves_matrix_boundaries(shape, device, monkeypatch):
    from torchtitan.distributed.flex_shard.dist_muon import _zeropower_via_newtonschulz

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    values = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32, device=device)
    compute = values.sin().reshape(shape)
    contract = _toy_inventory(monkeypatch, shape)
    expected = _zeropower_via_newtonschulz(
        compute, ns_coefficients=(3.4445, -4.7750, 2.0315), ns_steps=3, eps=1e-7
    ).to(compute.dtype)
    if len(shape) > 2:
        perturbed = compute.clone()
        index = (0, 0) if len(shape) == 4 else (0,)
        perturbed[index].zero_()
        kernel.inkling2_dist_muon_native_direction_(
            perturbed, steps=3, ns_dtype=torch.bfloat16, compile_ns=False, **contract
        )
        flat = perturbed.reshape(-1, *shape[-2:])
        assert torch.count_nonzero(flat[0]).item() == 0
        assert torch.equal(flat[1:], expected.reshape_as(flat)[1:])

    kernel.inkling2_dist_muon_native_direction_(
        compute, steps=3, ns_dtype=torch.bfloat16, compile_ns=False, **contract
    )
    assert torch.equal(compute, expected)


@pytest.mark.parametrize("shape", [(3, 3), (4, 1, 3, 5), (4, 2, 3, 3)])
def test_native_direction_rejects_partial_matrices_before_upstream_dispatch(shape, monkeypatch):
    from torchtitan.distributed.flex_shard import dist_muon

    def forbidden(*args, **kwargs):
        pytest.fail("partial matrix reached the upstream native kernel")

    monkeypatch.setattr(dist_muon, "_zeropower_via_newtonschulz", forbidden)
    complete_shape = (3, 5) if len(shape) == 2 else (4, 2, 3, 5)
    contract = _toy_inventory(monkeypatch, complete_shape)
    with pytest.raises(ValueError, match="complete logical matrices"):
        kernel.inkling2_dist_muon_native_direction_(
            torch.ones(shape), steps=3, ns_dtype=torch.bfloat16, compile_ns=False, **contract
        )


@pytest.mark.parametrize("settings", [
    {"ns_dtype": torch.float32},
    {"compile_ns": True},
    {"ns_inductor_deterministic": False},
])
def test_native_direction_rejects_unsupported_kernel_modes(settings, monkeypatch):
    contract = _toy_inventory(monkeypatch, (3, 5))
    options = {"steps": 3, "ns_dtype": torch.bfloat16, "compile_ns": False} | settings
    with pytest.raises(ValueError, match="native DistMuon requires eager BF16"):
        kernel.inkling2_dist_muon_native_direction_(torch.ones(3, 5), **options, **contract)


def test_native_direction_skips_dense_non_owner(monkeypatch):
    from torchtitan.distributed.flex_shard import dist_muon

    def forbidden(*args, **kwargs):
        pytest.fail("empty non-owner reached the upstream native kernel")

    monkeypatch.setattr(dist_muon, "_zeropower_via_newtonschulz", forbidden)
    kernel.inkling2_dist_muon_native_direction_(
        torch.empty(0, 2304),
        steps=3,
        ns_dtype=torch.bfloat16,
        compile_ns=False,
        **_contract(_DENSE, (3072, 2304), owned=False),
    )
