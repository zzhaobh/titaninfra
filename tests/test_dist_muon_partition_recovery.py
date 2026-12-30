"""Fresh-process DCP restarts of native FlexShard on Gloo and opt-in CUDA NCCL."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torchtitan.components.optim import AdamW
from torchtitan.distributed.flex_shard import BucketConfig
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _RedistributionBucketPlan
from torchtitan.distributed.flex_shard.dist_muon import DistMuon as NativeDistMuon
from torchtitan.distributed.fsdp import resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext

from tests.conftest import make_test_train_config
from tests.test_dist_muon_config import _k3_config_and_spec
from tests.test_dist_muon_v4 import _config as _v4_config
from tests.test_dist_muon_v4 import _reference as _v4_direction
from tests.test_dist_muon_v4 import _small
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.optimizers._dist_muon_v4 import build_v4_plan
from titaninfra.optimizers.resume import OptimizersContainer

_K3_WIDTHS = {
    "layers.0.attention.q_proj.weight": (128,),
    "layers.3.attention.wq_b.weight": (128, 64),
    "layers.3.attention.wkv_a.weight": (512, 64),
    "layers.3.attention.inner_attention.wkv_b.weight": (128, 128),
}
_V4_WIDTHS = {
    "layers.0.hc_attn_fn": (8,),
    "layers.0.attention.wq_b.weight": (2,),
    "layers.0.attention.wo_a.weight": (2,),
    "layers.0.feed_forward.routed_experts.w13.weight": (5,),
    "layers.0.feed_forward.routed_experts.w2.weight": (4,),
    "layers.0.feed_forward.router.gate.weight": (3,),
}
_FROZEN = "layers.0.attention.wkv.weight"


def _k3(*, cuda: bool):
    """Retain the native KDA and MLA modules and the corresponding production bucket order."""
    config, spec = _k3_config_and_spec()
    train = make_test_train_config(data_loading="full_preload", optimizer={"name": "DistMuon"})
    native = _build_optimizer_config(train, [], config, spec).optimizers[0]
    assert native.max_nccl_ctas_for_comms == 8 and native.ns_device == "accelerator"
    model = nn.Module()
    model.layers = nn.ModuleDict()
    with torch.device("meta"):
        for index in (0, 3):
            block = nn.Module()
            block.attention = spec.layers[index].attention.build()
            model.layers[str(index)] = block
    model.to_empty(device="cpu")
    names = dict(model.named_parameters())
    selected = {name: layout for name, layout in native.compute_sharding_by_fqn.items() if name in names}
    assert _K3_WIDTHS.keys() <= selected.keys()
    # Keep production NCCL defaults. Gloo alone needs uncapped storage-device execution.
    if not cuda:
        native = replace(native, max_nccl_ctas_for_comms=0, ns_device=None)
    matrices = replace(
        native,
        compute_sharding_by_fqn=selected,
        bucket_configs=tuple(
            BucketConfig(name=bucket.name, patterns=patterns)
            for bucket in native.bucket_configs
            if (patterns := tuple(name for name in bucket.patterns if name in selected))
        ),
        lr=0.02,
        weight_decay=0.25,
        momentum=0.75,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
        ns_steps=2,
    )
    other = AdamW.Config(pattern=".*", lr=0.001, fused=False, foreach=False)
    return model, OptimizersContainer.Config(optimizers=[matrices, other]), _K3_WIDTHS


def _v4():
    """Three 2-row heads split halfway through a head and three packed gate/up experts."""
    model = _small()
    model.get_parameter(_FROZEN).requires_grad_(False)
    plan = build_v4_plan(model)
    assert _FROZEN in plan.matrix.frozen
    return model, _v4_config(matrix_signature=plan.signature()), _V4_WIDTHS


def _placement(name, shape):
    if name.endswith(".wo_a.weight"):
        return Shard(1)
    if len(shape) > 2 and ".routed_experts." in name:
        return Shard(len(shape) - 2)
    return Shard(0) if shape[0] > 1 else Replicate()


def _distribute(model, mesh, probes, restart):
    """Use distinct initial values on restart so only a real load can reproduce step one."""
    initial = {}
    seed = torch.Generator().manual_seed(241)
    for name, param in list(model.named_parameters()):
        full = torch.randn(param.shape, generator=seed).to(param.device)
        if name in probes or not param.requires_grad:
            initial[name] = full.clone()
        if restart:
            full.neg_()
        value = distribute_tensor(full, mesh, [_placement(name, param.shape)])
        path, _, field = name.rpartition(".")
        setattr(model.get_submodule(path), field, nn.Parameter(value, requires_grad=param.requires_grad))
    return initial


def _gradient(name, shape, step):
    # A separate deterministic stream per global FQN avoids relying on the order
    # in which the two containers allocate state during a restart.
    seed = int.from_bytes(hashlib.sha256(f"{name}/{step}".encode()).digest()[:4], "little")
    return torch.randint(-128, 128, shape, generator=torch.Generator().manual_seed(seed)).float() / 128


def _k3_reference(weight, gradient, momentum, widths):
    # No call to the planner or native direction routine. Split the complete
    # logical matrices with the independently specified per-head widths.
    state = torch.lerp(momentum, gradient, 0.25)
    prepared = torch.lerp(gradient, state, 0.75)
    direction = []
    for head in prepared.reshape(-1, sum(widths), weight.size(-1)):
        for block in head.split(widths):
            # K3's batched kernel uses left Gram on square matrices.
            x = (block.T if block.size(0) > block.size(1) else block).bfloat16()
            x = x / (x.norm() + 1e-7)
            for a, b, c in ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377)):
                gram = x @ x.T
                x = a * x + (b * gram + c * (gram @ gram)) @ x
            update = x.T if block.size(0) > block.size(1) else x
            direction.append(update.float() * (0.2 * math.sqrt(max(block.shape))))
    return weight * (1 - 0.02 * 0.25) - 0.02 * torch.cat(direction), state


def _v4_reference(weight, gradient, momentum, widths):
    (rows,) = widths
    state = 0.95 * momentum + gradient
    direction = _v4_direction(torch.add(gradient, state, alpha=0.95), rows)
    scale = 0.025 * 0.18 * math.sqrt(max(rows, weight.size(-1)))
    return weight * (1 - 0.025 * 0.1) - direction * scale, state


def _check_update(model, state, initial, probes, reference, step):
    for name, weight in initial.items():
        actual = model.get_parameter(name)
        if not actual.requires_grad:
            torch.testing.assert_close(actual.full_tensor(), weight, rtol=0, atol=0)
            assert not any(k.startswith(f"state.{name}.") for k in state)
            continue
        momentum = torch.zeros_like(weight)
        for update in range(1, step + 1):
            grad = _gradient(name, weight.shape, update).to(weight.device)
            weight, momentum = reference(weight, grad, momentum, probes[name])
        torch.testing.assert_close(actual.full_tensor(), weight, msg=lambda msg, key=name: f"{key} step {step}: {msg}")
        saved = state[f"state.{name}.momentum_buffer"]
        assert isinstance(saved, DTensor) and saved.placements == actual.placements
        assert f"state.{name}.step" not in state
        torch.testing.assert_close(saved.full_tensor(), momentum, rtol=0, atol=0)


def _snapshot(model, state):
    """Compare exact local bytes, including AdamW, frozen weights and the native recipe marker."""
    result = {}
    for section, values in (("model", model.state_dict()), ("optimizer", state)):
        for name, value in values.items():
            if isinstance(value, DTensor):
                value = value.to_local()
            if torch.is_tensor(value):
                view = value.detach().contiguous().reshape(-1).view(torch.uint8)
                raw = str((tuple(value.shape), value.dtype)).encode() + view.cpu().numpy().tobytes()
            else:
                raw = repr(value).encode()
            result[f"{section}.{name}"] = hashlib.sha256(raw).hexdigest()
    assert any(key.endswith(".exp_avg_sq") for key in result)
    return result


def _check_transport(leaf, mesh, case, device):
    # Match both scheduled all-to-alls against the bound communicator.
    # Checking only the default process group would miss a silent fallback.
    remote = [
        plan
        for plan in leaf._bucket_plans
        if isinstance(plan, _RedistributionBucketPlan) and plan.storage_to_compute_schedule.has_remote_transfers
    ]
    assert remote
    for plan in remote:
        assert plan.device == device
        for schedule in (plan.storage_to_compute_schedule, plan.compute_to_storage_schedule):
            group = schedule.process_group
            assert schedule.has_remote_transfers and schedule.participants == (0, 1)
            assert dist.get_backend(group) == ("nccl" if device.type == "cuda" else "gloo")
            if case == "k3" and device.type == "cuda":
                assert group is not mesh.get_group()
            else:
                assert group is mesh.get_group()


def _exercise(case, context, mesh, root, rank, restart, device):
    model, config, probes = _k3(cuda=device.type == "cuda") if case == "k3" else _v4()
    model.to(device)
    reference = _k3_reference if case == "k3" else _v4_reference
    initial = _distribute(model, mesh, probes, restart)
    optimizer = config.build(model_parts=[model], parallelism_context=context)
    (leaf,) = (opt for opt in optimizer.optimizers if isinstance(opt, NativeDistMuon))
    assert inspect.unwrap(type(leaf).step) is inspect.unwrap(NativeDistMuon.step)
    _check_transport(leaf, mesh, case, device)
    items = {item.fqn: item for item in leaf._parameter_compute_layouts}
    assert probes.keys() <= items.keys()
    if case == "k3":
        latent = items["layers.3.attention.wkv_a.weight"]
        assert not latent.storage_is_compute_ready
        assert latent.param.to_local().shape == (288, 256)
        assert latent.fqn in leaf._direction_row_scale_by_fqn
    else:
        q = items["layers.0.attention.wq_b.weight"]
        assert not q.storage_is_compute_ready
        assert q.param.to_local().shape == (3, 4)
        assert items["layers.0.attention.wo_a.weight"].param.to_local().shape == (6, 1)
        experts = items["layers.0.feed_forward.routed_experts.w13.weight"]
        assert not experts.storage_is_compute_ready
        assert experts.param.to_local().shape == (3, 2, 3 - rank, 4)
    path = root / case
    checkpoint = {"model": model, "optimizer": optimizer}
    if restart:
        dcp.load(checkpoint, checkpoint_id=path)
        # FlexShard rebuilds the plans in its load_state_dict post-hook.
        _check_transport(leaf, mesh, case, device)
    for step in (1, 2):
        if not restart or step == 2:
            optimizer.zero_grad(set_to_none=True)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.grad = distribute_tensor(_gradient(name, p.shape, step).to(device), mesh, list(p.placements))
            optimizer.step()
        state = optimizer.state_dict()
        _check_update(model, state, initial, probes, reference, step)
        if case == "k3":
            assert optimizer.dist_muon_execution_tag in [v for v in state.values() if isinstance(v, str)]
        else:
            assert state[optimizer._checkpoint_key] == optimizer._checkpoint_digest
        snapshot = _snapshot(model, state)
        witness = root / f"{case}-{step}-{rank}.json"
        if restart:
            assert snapshot == json.loads(witness.read_text())
        else:
            witness.write_text(json.dumps(snapshot, sort_keys=True))
            if step == 1:
                dcp.save(checkpoint, checkpoint_id=path)
    receipt = optimizer.dist_muon_first_update
    assert receipt[0]["layout"] == ("mla_kda" if case == "k3" else "v4_hybrid")
    assert receipt[0]["local_kernels"]


def _worker(rank, root, restart, backend):
    torch.set_num_threads(1)
    cuda = backend == "nccl"
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    address = root / ("restore" if restart else "start")
    dist.init_process_group(
        backend, init_method=address.as_uri(), rank=rank, world_size=2, device_id=device if cuda else None
    )
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        with nullcontext() if cuda else patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
            mesh, _ = resolve_fsdp_mesh(context)
        assert mesh.device_type == device.type and dist.get_backend(mesh.get_group()) == backend
        for case in ("k3", "v4"):
            _exercise(case, context, mesh, root, rank, restart, device)
    finally:
        dist.destroy_process_group()


def _run_pair(tmp_path: Path, backend: str):
    for restart in (False, True):
        torch.multiprocessing.spawn(_worker, args=(tmp_path, restart, backend), nprocs=2)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo build for FlexShard transport")
def test_flexshard_dcp_restores_split_heads_and_experts_in_fresh_processes(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    _run_pair(tmp_path, "gloo")


@pytest.mark.cuda
@pytest.mark.skipif(os.getenv("RUN_DIST_MUON_NCCL") != "1", reason="explicitly allocate two CUDA devices first")
def test_flexshard_nccl_restores_split_heads_and_experts_in_fresh_processes(tmp_path: Path):
    if not dist.is_nccl_available() or torch.version.hip is not None or torch.cuda.device_count() < 2:
        pytest.skip("requires NCCL and two visible CUDA devices")
    if any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in (0, 1)):
        pytest.skip("requires native BF16 on both CUDA devices")
    _run_pair(tmp_path, "nccl")
