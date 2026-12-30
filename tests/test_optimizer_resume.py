"""CPU regressions for the optimizer and schedule used by TitanInfra trainers."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.optim import AdamW, DistMuon
from torchtitan.components.optim import OptimizersContainer as NativeContainer

from titaninfra.optimizers._dist_muon_state import MatrixCheckpoint, optimizer_label
from titaninfra.optimizers.resume import LRSchedulersContainer, OptimizersContainer


def _build(lr, decay):
    model = torch.nn.Linear(2, 1)
    groups = [
        AdamW.Config(pattern="bias", lr=lr * 0.25, weight_decay=decay, fused=False),
        AdamW.Config(pattern=".*", lr=lr, weight_decay=decay, fused=False),
    ]
    optim = OptimizersContainer.Config(optimizers=groups).build(model_parts=[model])
    schedule = LRSchedulersContainer.Config(warmup_steps=2).build(optimizers=optim, training_steps=6)
    return model, optim, schedule


def _step(model, optim, schedule):
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optim.step()
    schedule.step()


@pytest.mark.parametrize("changed_recipe", [False, True])
def test_adamw_first_resumed_update_matches_live_recipe(changed_recipe):
    model, optim, schedule = _build(0.01, 0.1)
    _step(model, optim, schedule)
    flat = deepcopy(optim.state_dict())
    lr, decay = (0.02, 0.3) if changed_recipe else (0.01, 0.1)
    restored, resumed, resumed_schedule = _build(lr, decay)
    restored.load_state_dict(model.state_dict())
    resumed.load_state_dict(flat)
    resumed_schedule.load_state_dict(schedule.state_dict())

    # The next step is at peak LR. Neither a fresh warmup value nor a saved
    # base rate may override the current group multiplier.
    assert resumed_schedule.get_host_lrs_per_scheduler() == [[lr * 0.25], [lr]]
    for active, original, rate in zip(resumed, optim, (lr * 0.25, lr), strict=True):
        group = active.param_groups[0]
        assert group["lr"] == group["initial_lr"] == rate
        assert group["weight_decay"] == decay
        reference = original.param_groups[0]
        reference.update(lr=rate, weight_decay=decay)
    assert flat["param_groups.weight.weight_decay"] == 0.1
    assert flat["param_groups.weight.lr"] == 0.01
    _step(model, optim, schedule)
    _step(restored, resumed, resumed_schedule)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    actual_state = resumed.state_dict()
    for key, expected in optim.state_dict().items():
        if key.startswith("state."):
            torch.testing.assert_close(expected, actual_state[key], rtol=0, atol=0)


def test_scheduler_only_restore_preserves_tensor_lr_identity():
    model, optim, schedule = _build(0.01, 0.1)
    _step(model, optim, schedule)
    _, restored, resumed_schedule = _build(0.01, 0.1)
    tensors = []
    for optimizer in restored:
        group = optimizer.param_groups[0]
        group["lr"] = torch.tensor(group["lr"], dtype=torch.float64)
        tensors.append(group["lr"])
    resumed_schedule.load_state_dict(schedule.state_dict())
    for active, original, tensor in zip(restored, optim, tensors, strict=True):
        assert active.param_groups[0]["lr"] is tensor
        assert tensor.item() == original.param_groups[0]["lr"]


def test_k3_rejects_partial_native_momentum_before_loading(monkeypatch):
    # Exercise the FQN boundary without CUDA, collectives or optimizer steps.
    params = [torch.nn.Parameter(torch.zeros(2, 3)) for _ in range(2)]
    names = ("layers.0.attention.wq_a.weight", "layers.0.attention.wo.weight")
    leaf = object.__new__(DistMuon)
    leaf.param_groups = [dict(params=params, param_names=names, lr=0.001, ns_coefficients=(3.4445, -4.775, 2.0315))]
    target = object.__new__(OptimizersContainer)
    target.optimizers = [leaf]
    calls = []
    monkeypatch.setattr(NativeContainer, "load_state_dict", lambda self, flat: calls.append(flat))

    keys = [f"state.{name}.momentum_buffer" for name in names]
    markers = [f"param_groups.{name}.ns_coefficients" for name in names]
    group = dict.fromkeys(markers, leaf.param_groups[0]["ns_coefficients"])
    partial = {**group, keys[0]: torch.ones_like(params[0])}
    with pytest.raises(ValueError, match="missing parameter momentum.*wo.weight"):
        target.load_state_dict(partial)
    # Unmarked members of a legacy group may be absent. The native loader
    # still consumes a supplied momentum tensor by FQN, even without markers.
    unmarked = {markers[0]: group[markers[0]], keys[0]: partial[keys[0]]}
    for saved in (partial, unmarked, {}):
        for bad in (None, torch.zeros(3, 2), torch.zeros(2, 3, dtype=torch.bfloat16)):
            with pytest.raises(ValueError, match="invalid parameter momentum.*wo.weight"):
                target.load_state_dict({**saved, keys[1]: bad})
    assert not calls

    # The flat K3 format cannot distinguish a cold start from all state
    # missing. Newly trainable or older unmarked members have no binding.
    for valid in ({}, group, unmarked, {keys[1]: torch.ones_like(params[1])}):
        target.load_state_dict(valid)
    params[1].requires_grad_(False)
    target.load_state_dict(partial)
    params[1].requires_grad_(True)
    complete = {**partial, keys[1]: torch.ones_like(params[1])}
    target.load_state_dict(complete)
    assert len(calls) == 6
    assert calls[-1][keys[1]] is complete[keys[1]]
    assert calls[-1][f"param_groups.{names[0]}.lr"] == 0.001
    assert f"param_groups.{names[0]}.lr" not in complete


@pytest.mark.parametrize(
    ("role", "foreach", "expected"),
    [
        ("mla_kda", False, "DistMuon"),
        ("loop", False, "Inkling2DistMuon"),
        ("loop", True, "_ForeachInkling2DistMuon"),
        ("kimi_vl", False, "KimiVLDistMuon"),
    ],
)
def test_labels_preserve_historical_roles(role, foreach, expected):
    leaf = SimpleNamespace(dist_muon_layout=role, dist_muon_foreach=foreach)
    assert optimizer_label(leaf) == expected


def _bound_matrix(backend, *, shard=2, reverse=False, moment_dtype=None):
    from torchtitan.distributed.flex_shard import BlockShard, BucketConfig, ComputeLayout

    from titaninfra.optimizers.dist_muon_comms import DistMuonCommsConfig
    from titaninfra.optimizers.dist_muon_core import DistMuon as Shared

    names = ("layers.3.attention.wq_b.weight", "layers.3.attention.wkv_a.weight")
    layout = ComputeLayout(
        shardings_by_mesh_axis={"dp_shard": BlockShard(dim=0, block_sizes=(4, 2))},
        compute_dtype=torch.bfloat16,
    )
    cfg = DistMuonCommsConfig(
        ns_backend=backend,
        pattern="attention",
        compute_sharding_by_fqn=dict.fromkeys(names, layout),
        bucket_configs=(BucketConfig(patterns=names, name="heads"),),
    )
    names = names[::-1] if reverse else names
    params = [torch.nn.Parameter(torch.ones(6, 4)) for _ in names]
    leaf = object.__new__(Shared)
    leaf._ns_backend = backend
    leaf.param_groups = [
        dict(params=params, param_names=names, lr=0.01, ns_steps=5, ns_coefficients=(3.4445, -4.775, 2.0315))
    ]
    target = object.__new__(OptimizersContainer)
    target.optimizers = [leaf]
    configs = [cfg]
    flat = {}
    if moment_dtype is not None:
        configs.append(AdamW.Config(pattern=".*", moment_dtype=moment_dtype))
        norm = torch.nn.Parameter(torch.ones(4))
        adam = dict(params=[norm], param_names=["norm.weight"], lr=0.001)
        target.optimizers.append(SimpleNamespace(param_groups=[adam]))
        flat["param_groups.norm.weight.lr"] = adam["lr"]
        flat["state.norm.weight.step"] = torch.tensor(0.0)
        for field in ("exp_avg", "exp_avg_sq"):
            dtype = torch.bfloat16 if moment_dtype == "bfloat16" else norm.dtype
            flat[f"state.norm.weight.{field}"] = torch.zeros_like(norm, dtype=dtype)
    target._matrix_checkpoint = MatrixCheckpoint.capture(configs, target.optimizers, SimpleNamespace(dp_shard=shard))
    for name in names:
        flat[f"state.{name}.momentum_buffer"] = torch.zeros_like(params[0])
        for field in ("lr", "ns_steps", "ns_coefficients"):
            flat[f"param_groups.{name}.{field}"] = leaf.param_groups[0][field]
    return target, flat


@pytest.mark.parametrize("backend", ["titaninfra", "torchtitan"])
@pytest.mark.parametrize("moment_dtype", ["parameter", "bfloat16"])
def test_bound_matrix_checks_materialized_cold_adamw_slots(backend, moment_dtype):
    target, flat = _bound_matrix(backend, moment_dtype=moment_dtype)
    binding = target._matrix_checkpoint
    if binding.marker:
        flat[binding.marker] = binding.tag
    binding.validate(target.optimizers, flat)
    wrong_dtype = torch.float32 if moment_dtype == "bfloat16" else torch.bfloat16
    for key, value in (
        ("state.norm.weight.step", None),
        ("state.norm.weight.step", torch.zeros(1)),
        ("state.norm.weight.exp_avg", torch.zeros(4, dtype=wrong_dtype)),
        ("state.norm.weight.exp_avg_sq", torch.zeros(4, dtype=wrong_dtype)),
        ("state.layers.3.attention.wq_b.weight.step", torch.tensor(0.0)),
    ):
        with pytest.raises(ValueError, match="step|exp_avg"):
            binding.validate(target.optimizers, flat | {key: value})


@pytest.mark.parametrize("backend", ["titaninfra", "torchtitan"])
def test_bound_matrix_checks_before_loading_and_before_first_update(backend, monkeypatch):
    target, original = _bound_matrix(backend)
    calls = []
    monkeypatch.setattr(NativeContainer, "state_dict", lambda self: original.copy())
    monkeypatch.setattr(NativeContainer, "load_state_dict", lambda self, flat: calls.append(flat))
    saved = target.state_dict()
    assert (saved.keys() == original.keys()) is (backend == "torchtitan")
    for other in ("titaninfra", "torchtitan"):
        if other != backend:
            changed, _ = _bound_matrix(other)
            with pytest.raises(ValueError, match="backend"):
                changed.load_state_dict(saved)
    name = target.optimizers[0].param_groups[0]["param_names"][1]
    for altered in (
        {f"param_groups.{name}.ns_steps": 6},
        {f"param_groups.{name}.lr": 0.02},
        {f"state.{name}.momentum_buffer": torch.ones(4, 6)},
    ):
        with pytest.raises(ValueError):
            target.load_state_dict(saved | altered)
    for options in ({"shard": 4}, {"reverse": True}):
        changed, _ = _bound_matrix(backend, **options)
        assert changed.dist_muon_execution_tag != target.dist_muon_execution_tag
        if backend == "titaninfra":
            with pytest.raises(ValueError, match="backend"):
                changed.load_state_dict(saved)
    assert not calls
    target.load_state_dict(saved)
    assert len(calls) == 1
    target.optimizers[0].param_groups[0]["lr"] = 0.02
    with pytest.raises(ValueError, match="scheduler"):
        target._check_rates(target, (), {})
    target.optimizers[0].param_groups[0]["lr"] = 0.01
    target._check_rates(target, (), {})
    assert target._restored_rates is None


def test_matrix_execution_metadata_denies_backend_and_group_drift_before_mutation(tmp_path):
    import torch.distributed.checkpoint as dcp

    from titaninfra.checkpointing.execution import bind_execution, execution_reader

    enhanced, _ = _bound_matrix("titaninfra")
    reference, flat = _bound_matrix("torchtitan")
    changed, _ = _bound_matrix("titaninfra", reverse=True)
    engine = SimpleNamespace(
        optim=SimpleNamespace(optimizers=enhanced),
        checkpointer=SimpleNamespace(_execution_tag=None),
    )
    assert bind_execution(engine, SimpleNamespace(family="renamed")) == enhanced.dist_muon_execution_tag
    model = {"weights": torch.ones(3)}
    old, new = tmp_path / "old", tmp_path / "new"
    dcp.save({"optimizer": flat, **model}, checkpoint_id=old, no_dist=True)
    dcp.save(
        {"train_state": {"titaninfra_execution_" + enhanced.dist_muon_execution_tag: True}, **model},
        checkpoint_id=new,
        no_dist=True,
    )
    for path, target in ((old, enhanced), (new, reference), (new, changed)):
        weights = torch.zeros(3)
        with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
            dcp.load(
                {"weights": weights},
                storage_reader=execution_reader(path, target.dist_muon_execution_tag),
                no_dist=True,
            )
        assert not weights.count_nonzero()
    for path, target in ((old, reference), (new, enhanced)):
        weights = torch.zeros(3)
        dcp.load(
            {"weights": weights},
            storage_reader=execution_reader(path, target.dist_muon_execution_tag),
            no_dist=True,
        )
        assert torch.equal(weights, model["weights"])
