"""Worker-side DeepEP checks before the first forward on the pinned TorchTitan runtime."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from importlib import metadata

import torch
import torch.distributed as dist


def _runtime():
    # Import the same extension and custom-op registrations used by the dispatcher.
    import deep_ep
    from torchtitan.distributed.deepep import deepep

    return deep_ep, deepep


def _cuda_device(backend: str) -> torch.device:
    from torchtitan.tools.utils import get_local_device

    if torch.version.hip is not None or not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError(f"model.ep_backend={backend!r} requires an NVIDIA CUDA worker")
    if not dist.is_nccl_available():
        raise RuntimeError(f"model.ep_backend={backend!r} requires PyTorch with NCCL support")
    device = get_local_device()
    if device.type != "cuda" or device.index is None:
        raise RuntimeError(f"model.ep_backend={backend!r} requires a local CUDA device, got {device}")
    return device


def check_ep_worker(backend: str) -> dict | None:
    """Check the requested extension before allocating a trainer or opening a run."""
    if backend == "deepep":
        return check_deepep_worker()
    if backend != "hybridep":
        raise ValueError(f"Expected a DeepEP or HybridEP worker, got model.ep_backend={backend!r}")

    # The pinned TorchTitan HybridEP adapter imports the conversion kernel
    # only on first dispatch. A v2 ElasticBuffer installation alone lacks it.
    from inspect import signature

    with torch.cuda.device(_cuda_device(backend)):
        try:
            from deep_ep import HybridEPBuffer
            from deep_ep.hybrid_ep_buffer import indices_to_map

            if not callable(indices_to_map) or not all(
                callable(getattr(HybridEPBuffer, name, None))
                for name in ("dispatch_with_permute", "combine_with_unpermute")
            ):
                raise TypeError("missing HybridEP routing or permutation API")
            signature(HybridEPBuffer).bind_partial(enable_custom_allgather=True)
        except (ImportError, OSError, RuntimeError, AssertionError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "model.ep_backend='hybridep' requires a compatible hybrid-ep build with "
                "HybridEPBuffer(enable_custom_allgather=...) and indices_to_map. "
                "Use 'deepep' for DeepEP v2 or 'standard' for NCCL all-to-all."
            ) from exc
    return None


def check_deepep_worker() -> dict:
    """Check this worker's visible device and linked package before group construction."""
    device = _cuda_device("deepep")
    with torch.cuda.device(device):
        capability = torch.cuda.get_device_capability(device)
        if capability < (9, 0):
            raise RuntimeError(f"DeepEP requires SM90 or newer, got {capability} on {device}")
        try:
            nccl = torch.cuda.nccl.version()
            package, ops = _runtime()
        except (ImportError, OSError, RuntimeError, AssertionError) as exc:
            raise RuntimeError("DeepEP worker cannot load NCCL and the TorchTitan ElasticBuffer backend") from exc
        # deep_ep may install build-time environment defaults during import.
        if os.environ.get("EP_DISABLE_GIN", "0") != "0":
            raise RuntimeError("DeepEP requires NCCL GIN. Unset EP_DISABLE_GIN on every worker")
        cls = getattr(package, "ElasticBuffer", None)
        if (
            not isinstance(cls, type)
            or cls is not getattr(ops, "ElasticBuffer", None)
            or not callable(getattr(getattr(package, "_C", None), "ElasticBuffer", None))
            or not all(
                callable(getattr(cls, key, None))
                for key in ("dispatch", "combine", "get_buffer_size_hint", "get_theoretical_num_sms", "get_comm_stream")
            )
        ):
            raise RuntimeError("DeepEP requires the native v2 ElasticBuffer dispatch/combine API")
        try:
            build = metadata.version("deep_ep")
        except metadata.PackageNotFoundError:
            build = None
        return {
            "visible_device_index": device.index,
            "device_name": torch.cuda.get_device_name(device),
            "compute_capability": list(capability),
            "torch_cuda": torch.version.cuda,
            "nccl_version": list(nccl),
            "deep_ep_build": build,
            "deep_ep_version": getattr(package, "__version__", None),
            "nccl_library_check_suppressed": os.environ.get("EP_SUPPRESS_NCCL_CHECK", "0") != "0",
            # This build exposes no positive GIN capability query. A communicator,
            # successful import or local NVLink-only run cannot certify remote GIN.
            "nccl_gin": "not_disabled_unverified",
        }


def verify_deepep_group(group, *, ep: int, worker: dict) -> dict:
    """Inspect the eagerly created buffer. Never create a replacement to satisfy this check."""
    if not dist.is_initialized() or group is None or ep <= 1 or group.size() != ep:
        raise RuntimeError("DeepEP requires an initialized EP process group matching model.ep > 1")
    device = torch.device("cuda", worker["visible_device_index"])
    if torch.cuda.current_device() != device.index:
        raise RuntimeError("DeepEP active CUDA device differs from the worker's visible-device assignment")
    if not isinstance(group._get_backend(device), dist.ProcessGroupNCCL):
        raise RuntimeError("DeepEP requires NCCL on the actual CUDA EP group")
    ranks = dist.get_process_group_ranks(group)
    rank = group.rank()
    if len(set(ranks)) != ep or len(ranks) != ep or not 0 <= rank < ep or ranks[rank] != dist.get_rank():
        raise RuntimeError("DeepEP group membership disagrees with this worker")
    package, ops = _runtime()
    buffer = ops._buffer
    if (
        not isinstance(buffer, package.ElasticBuffer)
        or buffer.group is not group
        or buffer.rank_idx != rank
        or buffer.num_ranks != ep
        or buffer.runtime is None
        or buffer.num_bytes <= 0
        or buffer.num_max_tokens_per_rank <= 0
        or buffer.get_comm_stream().device != device
    ):
        raise RuntimeError("DeepEP requires a live ElasticBuffer on the selected EP group and device")
    rdma, nvlink = buffer.get_physical_domain_size()
    if rdma < 1 or nvlink < 1 or rdma * nvlink != ep:
        raise RuntimeError("DeepEP physical domain sizes disagree with the EP group")
    return {
        **worker,
        "global_rank": ranks[rank],
        "ep_rank": rank,
        "ep_group_ranks": ranks,
        "ep_backend": "deepep",
        "process_group_backend": "nccl",
        "num_max_tokens_per_rank": buffer.num_max_tokens_per_rank,
        "buffer_bytes": buffer.num_bytes,
        "num_rdma_ranks": rdma,
        "num_nvlink_ranks": nvlink,
    }


def _dispatchers(engine, model, train):
    from titaninfra.config._pipeline import routed_tokens_per_rank
    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

    capacity = routed_tokens_per_rank(train.local_batch_size * train.seq_len, cp=model.cp, tp=model.tp)
    shapes = []
    for part in engine.model_parts:
        for module in part.modules():
            routed = getattr(module, "routed_experts", None)
            if routed is not None and not hasattr(routed, "token_dispatcher"):
                raise RuntimeError("DeepEP found a routed expert owner without its token dispatcher")
            if not hasattr(module, "token_dispatcher"):
                continue
            dispatcher = module.token_dispatcher
            if (
                not isinstance(dispatcher, GroupUniformDeepEPTokenDispatcher)
                or getattr(dispatcher.dispatch, "__func__", None) is not GroupUniformDeepEPTokenDispatcher.dispatch
                or getattr(dispatcher.combine, "__func__", None) is not GroupUniformDeepEPTokenDispatcher.combine
            ):
                raise RuntimeError("DeepEP requires GroupUniformDeepEPTokenDispatcher on every routed expert module")
            if dispatcher.num_max_tokens_per_rank != capacity:
                raise RuntimeError("DeepEP dispatcher capacity differs from the configured per-rank token bound")
            shapes.append((dispatcher.hidden_dim, dispatcher.num_experts, dispatcher.top_k))
    if not shapes:
        raise RuntimeError("DeepEP found no bound token dispatcher on this worker")
    return capacity, shapes


def verify_deepep_engine(model, train, engine, worker: dict) -> dict:
    """One EP agreement at initialization. No hooks or collectives on the training path."""
    from torchtitan.models.common.moe.token_dispatcher import _ep_process_group

    mesh = engine.parallelism_context.spmd_sparse_mesh()
    if mesh is None or not dist.is_initialized():
        raise RuntimeError("DeepEP requires an initialized sparse trainer mesh")
    group = mesh.get_group("ep")
    error = None
    try:
        if _ep_process_group() is not group or engine.device != torch.device("cuda", worker["visible_device_index"]):
            raise RuntimeError("DeepEP runtime group or trainer device differs from the assigned engine mesh")
        capacity, shapes = _dispatchers(engine, model, train)
        record = verify_deepep_group(group, ep=model.ep, worker=worker)
        if record["num_max_tokens_per_rank"] != capacity:
            raise RuntimeError("DeepEP buffer capacity differs from the bound dispatcher")
        fingerprint = hashlib.sha256(str(shapes).encode()).digest()
        signature = [capacity, len(shapes), int.from_bytes(fingerprint[:8], signed=True)]
    except Exception as exc:
        # Reject local fallback on every peer before any worker starts routing.
        error = exc
        signature = [0, 0, 0]
    local = torch.tensor(signature, dtype=torch.int64, device=torch.device("cuda", worker["visible_device_index"]))
    peers = torch.empty((group.size(), len(signature)), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(peers.view(-1), local, group=group)
    if error is not None:
        raise error
    if not torch.equal(peers, local.expand_as(peers)):
        raise RuntimeError("DeepEP workers disagree on dispatcher layout, capacity or readiness")
    return {
        **record,
        "execution_source": "bound_engine",
        "dispatcher": "GroupUniformDeepEPTokenDispatcher",
        "dispatcher_count": len(shapes),
        "dispatcher_layouts": [
            {"hidden_dim": hidden, "num_experts": experts, "top_k": k, "count": count}
            for (hidden, experts, k), count in Counter(shapes).items()
        ],
    }
