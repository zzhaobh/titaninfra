"""CPU checks for Mini's optional bucket-local momentum with the pinned FlexShard callbacks."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.components.optim.utils import init_optim_state
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, DistMuon, Owned
from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import _BucketedRedistributionRuntime
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _LocalBucketPlan, _RedistributionBucketPlan

from titaninfra.optimizers._mini_muon_foreach import DenseBucketLerp
from titaninfra.optimizers.inkling2_dist_muon import _EP8_TAG, Inkling2DistMuon, _ForeachInkling2DistMuon


def _bucket(*items, local=()):
    return _RedistributionBucketPlan(
        unredistributed_items=local,
        redistributed_items=items,
        redistribution_plans=(),
        group=None,
        storage_to_compute_schedule=None,
        compute_to_storage_schedule=None,
        compute_to_storage_offset=0,
        dtype=torch.float32,
        compute_dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )


@pytest.fixture(scope="module")
def mesh(request):
    size = getattr(request, "param", 1)
    dist.init_process_group("fake", store=FakeStore(), rank=size - 1, world_size=size)
    try:
        yield DeviceMesh("cpu", list(range(size)), mesh_dim_names=("dp_shard",))
    finally:
        dist.destroy_process_group()


def _reference(mesh, dtype, nesterov):
    """Use the wheel's gradient views, Nesterov, state update and version counters."""
    opt = object.__new__(DistMuon)
    opt.param_groups = [dict(momentum=0.95, nesterov=nesterov, lr=0.0)]
    opt.state = {}
    items = []

    def zeros(shape):
        return DTensor.from_local(torch.zeros(shape, dtype=dtype), mesh, [Shard(0)])

    for index, shape in enumerate(((2, 3), (3, 1), (2, 2, 2, 2), (1, 4), (2, 2))):
        param = zeros(shape).requires_grad_()
        param.grad = zeros(shape)
        opt.state[param] = {"momentum_buffer": zeros(shape)}
        items.append(
            SimpleNamespace(param=param, group_index=0, fqn=f"param-{index}", storage_is_compute_ready=index == 2)
        )
    return opt, items


def _run(opt, items, gate, step):
    opt.param_groups[0]["lr"] = (0.0, 0.01, 0.005)[step]
    result = []
    # Each output becomes invalid at the very next prepare, including mixed buckets.
    scratch = torch.empty(16, dtype=items[0].param.dtype)
    for index, item in enumerate(items):
        grad = item.param.grad.to_local()
        if step:
            grad.copy_(torch.arange(grad.numel()).reshape_as(grad) / 9 - index + step)
    with gate.step() if gate is not None else nullcontext():
        for item in items:
            param = item.param
            state = opt.state[param]["momentum_buffer"]
            out = scratch[: param.numel()].view(param.shape)
            if gate is None or not gate.prepare(opt, item, out):
                opt._prepare_local(item, out)
            result.append((out.clone(), state.to_local().clone(), state._version, param.grad.to_local().clone()))
    return result


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nesterov", [True, False])
@torch.no_grad()
def test_real_dtensor_matches_scalar_after_zero_init_and_nonzero_history(mesh, dtype, nesterov, monkeypatch):
    scalar, baseline = _reference(mesh, dtype, nesterov)
    opt, items = _reference(mesh, dtype, nesterov)
    gate = DenseBucketLerp([_bucket(*items[:2], local=(items[2],)), _bucket(*items[3:])])
    calls = []
    original = torch._foreach_lerp_

    def observe(buffers, gradients, weight):
        calls.append([tuple(x.shape) for x in buffers])
        return original(buffers, gradients, weight)

    monkeypatch.setattr(torch, "_foreach_lerp_", observe)
    for step in range(3):
        calls.clear()
        versions = [opt.state[item.param]["momentum_buffer"]._version for item in items]
        expected = _run(scalar, baseline, None, step)
        actual = _run(opt, items, gate, step)
        assert calls == [[(2, 3), (3, 1)], [(1, 4), (2, 2)]]
        assert (gate.foreach_calls, gate.foreach_tensors, gate.scalar_tensors) == (2, 4, 0)
        for row, ref, version in zip(actual, expected, versions, strict=True):
            torch.testing.assert_close(row, ref, rtol=0, atol=0)
            assert row[2] == version + 1


@torch.no_grad()
def test_pinned_checkpoint_initialization_consumes_zero_gradients_only_once(mesh):
    opt, items = _reference(mesh, torch.float32, True)
    items = items[:2]
    gate = DenseBucketLerp([_bucket(*items)])
    params = [item.param for item in items]
    for param in params:
        param.grad.to_local().fill_(7.0)
    opt.param_groups[0].update(params=params, lr=0.01)
    opt.state = {param: {} for param in params}
    seen = []

    def initialize(closure):
        seen.append((closure, opt.param_groups[0]["lr"]))
        with gate.step():
            for item in items:
                opt._momentum(item, item.param.grad)
            for item in items:
                out = torch.empty_like(item.param.to_local())
                assert gate.prepare(opt, item, out) and torch.all(out == 0)

    opt.step = initialize
    init_optim_state(opt)
    init_optim_state(opt)
    assert seen == [(None, 0.0)] and opt.param_groups[0]["lr"] == 0.01
    assert all(
        torch.all(p.grad.to_local() == 7.0) and torch.all(opt.state[p]["momentum_buffer"].to_local() == 0)
        for p in params
    )


@pytest.fixture
def dense():
    group = dict(momentum=0.75, nesterov=True)
    opt = SimpleNamespace(_local_gradient_and_momentum=lambda item: item.row)
    items = []
    for n in range(2):
        grad = torch.full((2, 3), float(n + 1))
        param = SimpleNamespace(grad=grad, ndim=2)
        row = (grad, torch.full_like(grad, -2.0), torch.tensor(0.0), group)
        items.append(SimpleNamespace(param=param, row=row, fqn=f"p{n}", storage_is_compute_ready=False))
    return opt, items


@pytest.mark.parametrize("case", ["empty", "singleton", "group", "dtype", "stride", "alias", "absent"])
def test_scalar_fallback_never_mutates_a_partial_bucket(dense, case, monkeypatch):
    opt, items = dense
    grad, momentum, state, group = items[1].row
    if case == "empty":
        grad, momentum = grad[:0], momentum[:0]
    elif case == "singleton":
        items = items[:1]
    elif case == "group":
        group = dict(group, momentum=0.5)
    elif case == "dtype":
        grad, momentum = grad.bfloat16(), momentum.bfloat16()
    elif case == "stride":
        grad, momentum = grad.T, momentum.T
    elif case == "alias":
        # Different data_ptr values can still overlap.
        data = torch.arange(9.0)
        items[0].row = (items[0].row[0], data[:6].view(2, 3), items[0].row[2], group)
        grad = data[3:].view(2, 3)
    else:
        monkeypatch.delattr(torch, "_foreach_lerp_")
    if len(items) > 1:
        items[1].param.grad = grad
        items[1].row = (grad, momentum, state, group)
    gate = DenseBucketLerp([_bucket(*items)])
    with gate.step():
        for item in items:
            g, m, version, group = item.row
            out = torch.empty_like(g)
            before = m.clone()
            assert not gate.prepare(opt, item, out)
            assert torch.equal(m, before) and version._version == 0
            DistMuon._prepare_local(opt, item, out)
            assert torch.equal(m, before.lerp(g, 1 - group["momentum"]))
            assert version._version == 1
    assert (gate.foreach_calls, gate.foreach_tensors, gate.scalar_tensors) == (0, 0, len(items))


def test_experts_stay_local_and_dense_items_cannot_repeat(dense):
    opt, (a, b) = dense
    expert = SimpleNamespace(storage_is_compute_ready=True)
    gate = DenseBucketLerp([_LocalBucketPlan(items=(expert,))])
    with gate.step():
        assert not gate.prepare(opt, expert, None)
    with pytest.raises(ValueError, match="invalid Mini dense"):
        DenseBucketLerp([_bucket(a, b), _bucket(a)])


def test_preflight_skip_is_reusable_but_missing_gradient_never_enters_foreach(dense):
    opt, (a, b) = dense
    gate = DenseBucketLerp([_bucket(a, b)])
    with pytest.raises(RuntimeError, match="outside step"):
        gate.prepare(opt, a, None)
    with pytest.raises(RuntimeError, match="preflight"):
        with gate.step():
            raise RuntimeError("preflight")
    b.param.grad = None
    with pytest.raises(RuntimeError, match="missing Mini dense gradient"):
        with gate.step():
            gate.prepare(opt, a, None)
    assert all(torch.all(item.row[1] == -2.0) for item in (a, b))


@pytest.mark.parametrize("case", ["duplicate", "incomplete", "kernel", "transport"])
def test_interrupted_step_cannot_repeat_in_place_lerp(dense, case, monkeypatch):
    opt, (a, b) = dense
    gate = DenseBucketLerp([_bucket(a, b)])
    out = torch.empty_like(a.row[0])
    if case == "kernel":

        def fail(buffers, gradients, weight):
            buffers[0].lerp_(gradients[0], weight)
            raise RuntimeError("kernel")

        monkeypatch.setattr(torch, "_foreach_lerp_", fail)
    with pytest.raises(RuntimeError, match="bucket|kernel|transport"):
        with gate.step():
            gate.prepare(opt, a, out)
            if case == "duplicate":
                gate.prepare(opt, a, out)
            if case == "transport":
                gate.prepare(opt, b, out)
                raise RuntimeError("transport")
    with pytest.raises(RuntimeError, match="interrupted"):
        with gate.step():
            gate.prepare(opt, a, out)
    assert torch.all(a.row[1] == -1.25)
    assert torch.all(b.row[1] == (-2.0 if case == "kernel" else -1.0))
    assert not gate._pending


def _cpu_trial(mesh, monkeypatch, events, *, empty=False):
    """Exercise the real subclass step, preflight and restore hook, without GPU placement or collectives."""
    names = ("layers.5.attention.k_conv_weight", "layers.5.attention.v_conv_weight")
    params = []
    for cols in (3, 2):
        shape = torch.Size((4 if empty else 16, cols))
        local = torch.ones((0 if empty else 2, cols))
        kwargs = dict(device_mesh=mesh, placements=[Shard(0)], shape=shape, stride=(cols, 1))
        param = DTensor.from_local(local, **kwargs).requires_grad_()
        param.grad = DTensor.from_local(torch.full_like(local, 2.0), **kwargs)
        params.append(param)

    def plan(self, layouts):
        # Fresh objects make it impossible for a stale gate to accept the new callbacks.
        self._parameter_compute_layouts = tuple(replace(item) for item in layouts)
        self._bucket_plans = (_bucket(*self._parameter_compute_layouts),)

    def run(runtime, plans, *, prepare, **kwargs):
        assert not torch.is_grad_enabled()
        for item in plans[0].redistributed_items:
            events.append(item.fqn)
            prepare(item, torch.empty_like(item.param.to_local()))

    monkeypatch.setattr(Inkling2DistMuon, "_initialize_plan", plan)
    monkeypatch.setattr(_BucketedRedistributionRuntime, "run", run)
    monkeypatch.setattr(_BucketedRedistributionRuntime, "release_buffers", lambda self: events.append("release"))
    monkeypatch.setattr(
        _BucketedRedistributionRuntime, "reserve_buffers", lambda self, plans, **kw: events.append("reserve")
    )
    # PyTorch installs its step wrapper on the concrete class. Undo that change after each case.
    monkeypatch.setattr(_ForeachInkling2DistMuon, "step", _ForeachInkling2DistMuon.step)
    opt = object.__new__(_ForeachInkling2DistMuon)
    opt._validate_plan_across_ranks = lambda: None
    opt._contracts = dict.fromkeys(names)
    opt._base_lr = 1e-3
    opt._ns_backend = "titaninfra"
    opt._recipe_tag = (_EP8_TAG, "torch.bfloat16", False, 5, True, 0.95, "match_rms_adamw", 0.1)
    layout = ComputeLayout(shardings_by_mesh_axis={"dp_shard": Owned()}, compute_dtype=torch.bfloat16)
    DistMuon.__init__(
        opt,
        [dict(params=params, param_names=names, inkling2_dist_muon_recipe=opt._recipe_tag)],
        compute_sharding_by_fqn=dict.fromkeys(names, layout),
        bucket_configs=[BucketConfig(names, name="dense")],
        lr=opt._base_lr,
        adjust_lr_fn="match_rms_adamw",
    )
    return opt, params


@pytest.mark.parametrize("mesh", [8], indirect=True)
class TestForeachStep:
    @pytest.mark.parametrize("base_first", [False, True])
    def test_closure_and_hooks_once_in_either_initialization_order(self, mesh, monkeypatch, base_first):
        step = DistMuon.step
        monkeypatch.setattr(DistMuon, "step", step.__wrapped__ if getattr(step, "hooked", False) else step)
        if base_first:
            base = object.__new__(DistMuon)
            base._param_groups_frozen = False
            torch.optim.Optimizer.__init__(base, [torch.nn.Parameter(torch.zeros(1))], {})
        assert bool(getattr(DistMuon.step, "hooked", False)) == base_first
        events = []
        opt, params = _cpu_trial(mesh, monkeypatch, events)
        opt.register_step_pre_hook(lambda *_: events.append("pre"))
        opt.register_step_post_hook(lambda *_: events.append("post"))

        def closure():
            assert torch.is_grad_enabled()
            events.append("closure")
            return 3.25

        # Exercise both grad-mode transitions. Unwrapping the hook must
        # never also unwrap DistMuon's no-grad decorator.
        with torch.set_grad_enabled(base_first):
            assert opt.step(closure=closure) == 3.25
            assert torch.is_grad_enabled() is base_first
        assert events == ["reserve", "pre", "closure", *opt._contracts, "release", "post"]
        assert opt._dense_foreach.foreach_calls == 1 and opt._dense_foreach.scalar_tensors == 0
        for param in params:
            expected = torch.zeros_like(param.to_local()).lerp_(param.grad.to_local(), 1 - 0.95)
            assert torch.equal(opt.state[param]["momentum_buffer"].to_local(), expected)

    def test_fqn_restore_rebuilds_gate_and_replays_the_next_momentum(self, mesh, monkeypatch):
        events = []
        opt, params = _cpu_trial(mesh, monkeypatch, events)
        opt.step()
        old = opt._dense_foreach
        flat = {
            key: value.clone() if isinstance(value, DTensor) else value for key, value in opt.fqn_state_dict().items()
        }
        for param in params:
            param.grad.to_local().fill_(-3.0)
        opt.step()
        expected = [opt.state[p]["momentum_buffer"].to_local().clone() for p in params]

        events.clear()
        opt.load_fqn_state_dict(flat)
        assert events == ["reserve"] and not opt._first_step_validated
        assert opt._dense_foreach is not old and opt._dense_foreach.foreach_calls == 0
        opt.step()
        assert events == ["reserve", *opt._contracts, "release"] and opt._first_step_validated
        assert opt._dense_foreach.foreach_calls == 1
        for param, target in zip(params, expected, strict=True):
            assert torch.equal(opt.state[param]["momentum_buffer"].to_local(), target)

    @pytest.mark.parametrize("empty", [False, True])
    def test_fqn_momentum_checked_before_load_even_on_empty_rank(self, mesh, monkeypatch, empty):
        events = []
        opt, params = _cpu_trial(mesh, monkeypatch, events, empty=empty)
        opt.step()
        flat = opt.fqn_state_dict()
        first, last = opt.param_groups[0]["param_names"]
        key = f"state.{last}.momentum_buffer"
        saved = flat[key]
        current = opt.state[params[-1]]["momentum_buffer"]
        assert (saved.to_local().numel() == 0) == empty
        assert saved.shape == params[-1].shape
        gate = opt._dense_foreach
        events.clear()
        for bad in (None, saved.bfloat16(), flat[f"state.{first}.momentum_buffer"]):
            with pytest.raises(ValueError, match="invalid parameter momentum") as error:
                opt.load_fqn_state_dict({**flat, key: bad})
            assert last in str(error.value)
        assert not events and opt._dense_foreach is gate
        assert opt.state[params[-1]]["momentum_buffer"] is current
        opt.load_fqn_state_dict(flat)
        assert events == ["reserve"]

    def test_empty_local_rank_retries_missing_gradient_then_prepares_once(self, mesh, monkeypatch):
        events = []
        opt, params = _cpu_trial(mesh, monkeypatch, events, empty=True)
        saved = params[0].grad
        params[0].grad = None
        with pytest.raises(RuntimeError, match="missing gradients"):
            opt.step()
        assert not opt.state and events == ["reserve"]
        params[0].grad = saved
        versions = [opt._momentum(item, item.param.grad)._version for item in opt._parameter_compute_layouts]
        opt.step()
        assert events == ["reserve", *opt._contracts, "release"]
        assert opt._dense_foreach.foreach_calls == 0 and opt._dense_foreach.scalar_tensors == 2
        for param, version in zip(params, versions, strict=True):
            state = opt.state[param]["momentum_buffer"]
            assert state.numel() > 0 and state.to_local().numel() == 0 and state._version == version + 1
