"""CPU inspection of trainer and generator component bindings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig

    from .resolution import RuntimeReceipt


@dataclass(frozen=True, slots=True)
class KernelBinding:
    path: str
    implementation: str
    device: str


@dataclass(frozen=True, slots=True)
class KernelOverrideResolution:
    """Compare a full transformed tree with the modules present on one worker.

    Verification covers module binding only. Executed kernels, numerical
    parity and native cache hits require independent measurements.
    """

    role: Literal["trainer"]
    requested: str
    resolved: str
    paths: tuple[str, ...]
    observed: tuple[KernelBinding, ...] | None
    pipeline_degree: int = 1
    vision_freeze: Literal["requires_grad_false", "zero_lr"] | None = None

    @property
    def status(self) -> Literal["pending", "verified"]:
        # A single receipt cannot verify ownership across pipeline stages,
        # even if it lists every layer (e.g. after a layout change).
        if self.pipeline_degree > 1 or self.observed is None or len(self.observed) != len(self.paths):
            return "pending"
        return "verified"


def _bindings(
    receipt: Mapping[str, object], rank: int, paths: tuple[str, ...], implementation: str, *, pipeline: bool
) -> tuple[KernelBinding, ...]:
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("role") != "trainer"
        or type(receipt.get("rank")) is not int
        or receipt["rank"] != rank
    ):
        raise ValueError(f"kernel_overrides requires a trainer receipt for rank {rank}.")
    rows = receipt.get("observed")
    if not isinstance(rows, list):
        raise ValueError("kernel_overrides.observed requires a list of worker bindings.")
    remaining = set(paths)
    result: list[KernelBinding] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("kernel_overrides.observed requires path, implementation and device.")
        path, actual, device = row.get("path"), row.get("implementation"), row.get("device")
        if not isinstance(path, str) or path not in remaining:
            raise ValueError(f"kernel_overrides contains a duplicate or unexpected path {path!r}.")
        if actual != implementation:
            raise ValueError(f"kernel_overrides at {path} expected {implementation}, observed {actual!r}.")
        if (
            not isinstance(device, str)
            or not re.fullmatch(r"cuda:[0-9]+", device)
            or (result and result[0].device != device)
        ):
            raise ValueError("kernel_overrides requires bindings on one indexed CUDA device per trainer rank.")
        result.append(KernelBinding(path, actual, device))
        remaining.remove(path)
    # Only the worker knows its local stages after TorchTitan partitions the tree.
    if remaining and not pipeline:
        raise ValueError(f"kernel_overrides missing bindings for {sorted(remaining)}.")
    return tuple(result)


def resolve_kernel_overrides(
    model: ModelConfig, *, rank: int | None = None, receipt: Mapping[str, object] | None = None
) -> tuple[KernelOverrideResolution, ...]:
    from titaninfra.config._kernels import (
        FUSED_SWIGLU_IMPLEMENTATION,
        MOONVIT_SDPA_IMPLEMENTATION,
        fused_swiglu_targets,
        moonvit_sdpa_targets,
    )

    vision = moonvit_sdpa_targets(model)
    paths = vision or fused_swiglu_targets(model)
    implementation = MOONVIT_SDPA_IMPLEMENTATION if vision else FUSED_SWIGLU_IMPLEMENTATION
    if not paths:
        if receipt is not None:
            raise ValueError("Unexpected kernel_overrides receipt without an explicit request.")
        return ()

    (request,) = model.kernels.overrides
    observed = None
    freeze = None
    if receipt is not None:
        if rank is None:
            raise ValueError("kernel_overrides requires the observed trainer rank.")
        observed = _bindings(receipt, rank, paths, implementation, pipeline=model.pp > 1)
        if vision:
            freeze = receipt.get("vision_freeze")
            if freeze not in ("requires_grad_false", "zero_lr"):
                raise ValueError("kernel_overrides requires the observed vision_freeze for MoonViTSDPA")
    return (
        KernelOverrideResolution(
            "trainer", request.name, implementation, paths, observed, pipeline_degree=model.pp, vision_freeze=freeze
        ),
    )


@dataclass(frozen=True, slots=True)
class GeneratorKernelResolution:
    """Scheduled forwards across one request boundary, possibly a probe or concurrent requests."""

    requested: str
    resolved: str
    layers: int
    role: Literal["generator"] = "generator"
    replica: int | None = None
    policy_version: int | None = None
    request_id: str | None = None
    calls: int | None = None

    @property
    def status(self) -> Literal["pending", "verified"]:
        return "pending" if self.calls is None else "verified"


def resolve_generator_kernel_overrides(
    rl: RLConfig | None, receipt: RuntimeReceipt,
) -> tuple[GeneratorKernelResolution, ...]:
    row = receipt.generator_kernel_overrides
    version = receipt.generator_policy_version
    if rl is None or not rl.model.kernels.overrides:
        if row is not None or version is not None:
            raise ValueError("Generator kernel evidence requires an explicit RL kernel request")
        return ()

    from titaninfra.rl.backends.vllm.qwen3_swiglu import IMPLEMENTATION
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding, validate_generator_kernels

    binding = GeneratorKernelBinding.from_config(rl)
    request = GeneratorKernelResolution(rl.model.kernels.overrides[0].name, IMPLEMENTATION, binding.depth)
    if row is None and version is None:
        return (request,)
    if not isinstance(row, Mapping):
        raise ValueError("Expected a generator_kernel_request event")
    request_id, tokens = row.get("request_id"), row.get("completion_tokens")
    if (
        receipt.recipe_sha256 is None
        or type(receipt.generator_replica) is not int or receipt.generator_replica != 0
        or type(version) is not int or not 0 <= version <= rl.train.steps
        or type(row.get("policy_version")) is not int or row["policy_version"] != version
        or type(row.get("weight_version")) is not int or row["weight_version"] != version
        or not isinstance(request_id, str) or not request_id.strip()
        or type(tokens) is not int or tokens <= 0
    ):
        raise ValueError("Expected a version-matched generator_kernel_request for replica 0 and recipe_sha256")
    previous, current = row.get("previous"), row.get("current")
    if not isinstance(previous, dict) or not isinstance(current, dict):
        raise ValueError("Missing generator kernel baseline or request readback")
    current = validate_generator_kernels(binding, [current], previous=previous, require_calls=True)
    # A direct restore can jump from policy zero to any version in a single refresh.
    refresh = current["refresh_count"]
    if (version == 0) != (refresh == 0) or refresh > version:
        raise ValueError("Inconsistent generator policy version and weight refresh count")
    calls = current["observed"][0]["calls"] - previous["observed"][0]["calls"]
    return (replace(request, replica=0, policy_version=version, request_id=request_id, calls=calls),)
