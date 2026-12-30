"""Opt-in witnesses for one real Mini expert update. Never recompute the update."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from contextlib import contextmanager

import torch

from titaninfra.optimizers.muon import Muon

# Inherit RLTrainerService's per-worker INFO level and its bare file handler.
logger = logging.getLogger("titaninfra.rl.services.trainer.inkling2_muon")
_NAMES = {f"layers.0.feed_forward.routed_experts.{key}.weight": key for key in ("w13", "w2")}
_STAGES = (
    "before",
    "clipped_gradient",
    "momentum",
    "ns_input",
    "ns_output",
    "scaled_update",
    "after",
    "layout",
    "options",
)
MUON_EXPERT_KEYS = tuple(f"mtp/muon/{name}/{stage}_sha256" for name in _NAMES.values() for stage in _STAGES)


_ENV_OPTIONS = {
    "CUBLAS_WORKSPACE_CONFIG": {":4096:8", ":16:8", ":0:0"},
    "CUDA_MODULE_LOADING": {"EAGER", "LAZY"},
    "TORCHINDUCTOR_DETERMINISTIC": {"0", "1"},
    "TORCHINDUCTOR_FORCE_DISABLE_CACHES": {"0", "1"},
    "TORCHINDUCTOR_FX_GRAPH_CACHE": {"0", "1"},
    "TORCHINDUCTOR_MAX_AUTOTUNE": {"0", "1"},
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM": {"0", "1"},
    "TRITON_DEFAULT_FP_FUSION": {"0", "1"},
    "PYTORCH_TUNABLEOP_ENABLED": {"0", "1"},
    "PYTORCH_TUNABLEOP_TUNING": {"0", "1"},
}
_GEMM_BACKENDS = {"ATEN", "TRITON", "CUTLASS", "CK", "CPP", "CUBLAS", "CUBLASLT", "NVGEMM"}
_INDUCTOR_FLAGS = (
    "deterministic",
    "max_autotune",
    "max_autotune_gemm",
    "force_disable_caches",
    "fx_graph_cache",
    "split_reductions",
)
_DYNAMO_COUNTERS = {
    "frames": ("total", "ok"),
    "stats": ("unique_graphs",),
    "inductor": ("fxgraph_cache_hit", "fxgraph_cache_miss", "select_algorithm_autotune"),
}


def _local(tensor):
    return (tensor.to_local() if hasattr(tensor, "to_local") else tensor).detach()


def _digest(tensor):
    # Keep native strides during the transfer. Canonicalize only one CPU
    # chunk at a time, even for the transposed gate/up input (~324 MiB).
    value = _local(tensor)
    digest = hashlib.sha256()
    row_bytes = value[0].numel() * value.element_size()
    for chunk in value.split(max(1, (32 << 20) // row_bytes)):
        digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _metadata(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _layout(tensor):
    local = _local(tensor)
    return (tuple(local.shape), local.stride(), str(local.dtype), str(getattr(tensor, "placements", None)))


def _runtime_environment():
    flags = {}
    for name, choices in _ENV_OPTIONS.items():
        value = os.environ.get(name)
        flags[name] = value if value is None or value in choices else "unrecognized"
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        flags[f"{name}_configured"] = bool(os.environ.get(name))
    return flags


def _compiler_state():
    config = sys.modules.get("torch._inductor.config")
    backend_names = getattr(config, "max_autotune_gemm_backends", None)
    backends = None
    if isinstance(backend_names, str):
        names = [name.strip().upper() for name in backend_names.split(",")]
        backends = names if all(name in _GEMM_BACKENDS for name in names) else ["unrecognized"]
    dynamo = sys.modules.get("torch._dynamo.utils")
    counters = getattr(dynamo, "counters", None)
    triton = getattr(config, "triton", None)
    return {
        "inductor_flags": {
            **{name: getattr(config, name, None) for name in _INDUCTOR_FLAGS},
            "triton.cudagraphs": getattr(triton, "cudagraphs", None),
            "triton.codegen_upcast_to_fp32": getattr(triton, "codegen_upcast_to_fp32", None),
        },
        "gemm_backend_candidates": backends,
        "process_compiler_counters": (
            {
                f"{group}/{key}": counters.get(group, {}).get(key, 0)
                for group, keys in _DYNAMO_COUNTERS.items()
                for key in keys
            }
            if counters is not None
            else None
        ),
    }


def _available(read):
    try:
        return read()
    except (AttributeError, RuntimeError, NotImplementedError):
        return None


def _cuda_runtime(device):
    cuda = torch.cuda
    backend = torch.backends.cuda
    stream = _available(lambda: cuda.current_stream(device))
    default = _available(lambda: cuda.default_stream(device))
    free_total = _available(lambda: cuda.mem_get_info(device))
    return {
        "stream": {
            "is_default": None if stream is None or default is None else stream == default,
            "priority": _available(lambda: stream.priority),
            "is_capturing": _available(lambda: cuda.is_current_stream_capturing()),
        },
        "memory": {
            "allocated_bytes": _available(lambda: cuda.memory_allocated(device)),
            "reserved_bytes": _available(lambda: cuda.memory_reserved(device)),
            "device_free_bytes": free_total[0] if free_total is not None else None,
            "device_total_bytes": free_total[1] if free_total is not None else None,
        },
        # A library preference and workspace budget are process settings.
        # Observing them does not identify the library or kernel that ran.
        "blas_preference": _available(lambda: str(backend.preferred_blas_library())),
        "cublas_workspace_budget_bytes": _available(lambda: backend.cublas_workspace_size()),
        "cublaslt_workspace_budget_bytes": _available(lambda: backend.cublaslt_workspace_size()),
        "allow_bf16_reduced_precision_reduction": _available(
            lambda: backend.matmul.allow_bf16_reduced_precision_reduction
        ),
        "allow_bf16_reduced_precision_reduction_split_k": _available(
            lambda: backend.matmul.allow_bf16_reduced_precision_reduction_split_k
        ),
        "tunable_op_enabled": _available(lambda: cuda.tunable.is_enabled()),
    }


def _pointer_alignment(tensor):
    pointer = tensor.data_ptr()
    return {"mod_256": pointer % 256, "mod_4096": pointer % 4096, "storage_offset": tensor.storage_offset()}


def _compiled_candidates(tensor):
    """Describe resident Inductor wrappers, without tracing or running a second kernel.

    Torch 2.16 static Runner.call wrappers contain the input shape and stride
    as constants. A match is a candidate, not proof of a particular launch.
    """
    cache = getattr(sys.modules.get("torch._inductor.codecache"), "PyCodeCache", None)
    modules = getattr(cache, "modules", None)
    if not isinstance(modules, list):
        return None
    found = []
    for mod in tuple(modules):
        call = getattr(getattr(mod, "Runner", None), "call", None)
        code = getattr(call, "__code__", None)
        if code is None or tuple(tensor.shape) not in code.co_consts or tensor.stride() not in code.co_consts:
            continue
        names = [name for name in code.co_names if name.startswith("triton_") and "linalg_vector_norm" in name]
        if not names or "bmm" not in code.co_names:
            continue
        # Inductor uses a content-addressed module filename. Avoid touching
        # disk or recording generated code, source paths or arbitrary kwargs.
        path = getattr(mod, "__file__", None)
        key = hashlib.sha256(os.path.basename(path).encode()).hexdigest() if isinstance(path, str) else None
        reductions = []
        for name in names:
            if not name.startswith(("triton_red_", "triton_per_")):
                continue
            kernel = vars(mod).get(name)
            meta = getattr(kernel, "inductor_meta", None)
            deterministic = meta.get("deterministic") if isinstance(meta, dict) else None
            blocks = []
            for launch in getattr(kernel, "launchers", None) or ():
                kw = getattr(getattr(launch, "config", None), "kwargs", None)
                if isinstance(kw, dict):
                    blocks.append({k: kw[k] for k in ("XBLOCK", "R0_BLOCK", "RBLOCK") if type(kw.get(k)) is int})
            reductions.append(
                {"deterministic": deterministic if type(deterministic) is bool else None, "blocks": blocks}
            )
        found.append({"module_key_sha256": key, "reductions": reductions})
    return found


def _ns_runtime(name, step, ns_input, ns_output):
    device = ns_input.device
    return {
        "schema": 1,
        "observation": "after_ns_before_tensor_readback",
        "name": name,
        "rank": torch.distributed.get_rank() if torch.distributed.is_initialized() else None,
        "pid": os.getpid(),
        "optimizer_step": step if type(step) is int else None,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda": _cuda_runtime(device) if device.type == "cuda" else None,
        "pointer_alignment": {"input": _pointer_alignment(ns_input), "output": _pointer_alignment(ns_output)},
        "compiler": _compiler_state(),
        "resident_module_candidates": _available(lambda: _compiled_candidates(ns_input))
        if device.type == "cuda"
        else None,
        "environment": _runtime_environment(),
    }


class MuonExpertProbe:
    """Scope the observer to the owning optimizer, never the shared compiled function."""

    def __init__(self, engine):
        self._params = {
            _NAMES[name]: p for part in engine.model_parts for name, p in part.named_parameters() if name in _NAMES
        }
        self._names = {id(p): key for key, p in self._params.items()}
        owners = [
            opt
            for opt in engine.optim.optimizers
            if isinstance(opt, Muon)
            and self._names.keys() <= {id(p) for group in opt.param_groups for p in group["params"]}
        ]
        if len(self._names) != len(_NAMES) or len(owners) != 1:
            raise ValueError("Mini probe requires both layer 0 routed expert projections in one Muon")
        self._owner = owners[0]
        self.metrics = {}

    @contextmanager
    def observe(self):
        if hasattr(self._owner, "_batched_ns_observer"):
            raise RuntimeError("Muon already has a batched NS observer")
        self.metrics = {}
        self._owner._batched_ns_observer = self
        try:
            yield
        finally:
            del self._owner._batched_ns_observer

    def require_complete(self):
        missing = set(MUON_EXPERT_KEYS).difference(self.metrics)
        if missing:
            raise RuntimeError(f"missing Mini Muon update evidence {sorted(missing)}")
        return self.metrics

    def observe_ns(self, p, buf, grad, group, ns_input, ns_output):
        name = self._names.get(id(p))
        if name is None:
            return
        prefix = f"mtp/muon/{name}/"
        if prefix + "before_sha256" in self.metrics:
            raise RuntimeError(f"duplicate Mini Muon update for {name}")
        runtime = (
            _ns_runtime(name, self._owner.state.get(p, {}).get("step"), ns_input, ns_output)
            if logger.isEnabledFor(logging.INFO)
            else None
        )
        for stage, tensor in (
            ("before", p),
            ("clipped_gradient", grad),
            ("momentum", buf),
            ("ns_input", ns_input),
            ("ns_output", ns_output),
        ):
            self.metrics[f"{prefix}{stage}_sha256"] = _digest(tensor)
        layout = [_layout(tensor) for tensor in (p, grad, buf, ns_input, ns_output)]
        options = {
            key: group[key] for key in ("lr", "momentum", "nesterov", "ns_steps", "scale_factor", "weight_decay")
        }
        self.metrics[prefix + "layout_sha256"] = _metadata(layout)
        self.metrics[prefix + "options_sha256"] = _metadata(options)
        if runtime is not None:
            # Replay actors can share stdout. Bind the observation to this update
            # in one event, without another readback or an adjacency assumption.
            runtime.update(
                schema=2,
                layout=layout,
                options=options,
                tensor_sha256={
                    stage: self.metrics[f"{prefix}{stage}_sha256"] for stage in ("before", "ns_input", "ns_output")
                },
            )
            logger.info("muon_expert_runtime %s", json.dumps(runtime, sort_keys=True, allow_nan=False))
        logger.info("muon_expert_options %s", json.dumps(dict(name=name, layout=layout, options=options)))

    def observe_writeback(self, params, updates):
        for p, update in zip(params, updates, strict=True):
            if (name := self._names.get(id(p))) is not None:
                self.metrics[f"mtp/muon/{name}/scaled_update_sha256"] = _digest(update)
                self.metrics[f"mtp/muon/{name}/after_sha256"] = _digest(p)

    def readback(self, stage, version, rank):
        # A bootstrap publication may precede the first optimizer step.
        if not self.metrics:
            return None
        observed = {name: _digest(p) for name, p in self._params.items()}
        matches = {name: sha == self.metrics[f"mtp/muon/{name}/after_sha256"] for name, sha in observed.items()}
        report = dict(stage=stage, version=version, rank=rank, observed=observed, matches=matches)
        logger.info("muon_expert_state %s", json.dumps(report, sort_keys=True))
        return report
