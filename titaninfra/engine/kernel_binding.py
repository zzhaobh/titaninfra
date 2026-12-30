"""Verify selected trainer components after TorchTitan has partitioned the model."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.training_engine import TrainingEngine


def _owned_layers(engine: TrainingEngine) -> list[list[str]]:
    """Use the same split and local stage order as TorchTitan's pipeline_llm."""
    context = engine.parallelism_context
    if not context.pp_enabled:
        return [[str(i) for i in range(len(engine.model_config.layers))]]

    from torchtitan.distributed.pipeline_parallel import (
        _get_pp_rank_to_stage_indices_mapping,
        get_module_fqns_per_model_part,
    )

    parallelism = engine.config.parallelism
    stages = parallelism.pipeline_parallel_module_fqns_per_model_part
    if stages is None:
        stages = get_module_fqns_per_model_part(
            engine.model_parts[0],
            first_stage_module_fqns=(),
            last_stage_module_fqns=(),
            parallelism_context=context,
            parallelism=parallelism,
            model_config=engine.model_config,
        )
    mesh = context.get_mesh("pp")
    indices = _get_pp_rank_to_stage_indices_mapping(
        mesh.get_local_rank(), mesh.size(), parallelism.pipeline_parallel_schedule, len(stages)
    )
    return [[name.removeprefix("layers.") for name in stages[i] if name.startswith("layers.")] for i in indices]


def _require_cuda(device, rank: int, choice: str) -> None:
    import torch

    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError(f"model.kernels {choice} requires CUDA on rank {rank}, got {device}")


def observe_kernel_overrides(engine: TrainingEngine, *, rank: int) -> dict[str, object]:
    """Check actual rank-local callables and the projections producing their inputs."""
    if getattr(engine.model_config, "vision_encoder", None) is not None:
        _require_cuda(engine.device, rank, "MoonViTSDPA")
        from titaninfra.models.kimi_vl.moonvit_override import observe_moonvit_sdpa

        return observe_moonvit_sdpa(engine, rank=rank)
    if not engine.model_parts or not engine.model_config.layers:
        raise ValueError("model.kernels requires a built dense decoder")
    observed = []
    for part, expected in zip(engine.model_parts, _owned_layers(engine), strict=True):
        if list(part.layers.keys()) != expected:
            raise ValueError(f"model.kernels rank {rank} expected layers {expected}, found {list(part.layers.keys())}")
        if not expected:
            continue

        # BinaryActivationFn is a callable, not a registered nn.Module. An
        # embedding-only or output-only stage has no activation device to probe.
        from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU

        device = engine.device
        _require_cuda(device, rank, "FusedSwiGLU")
        for index in expected:
            path = f"layers.{index}.feed_forward.activation_fn"
            ffn = part.layers[index].feed_forward
            activation = type(ffn.activation_fn)
            if activation is not FusedSwiGLU:
                raise ValueError(f"model.kernels expected FusedSwiGLU at {path}, got {activation!r}")
            actual = ffn.w13.weight.device
            if actual != device:
                raise ValueError(f"model.kernels {path} expects w13 on {device}, got {actual}")
            observed.append(
                {
                    "path": path,
                    "implementation": f"{activation.__module__}.{activation.__qualname__}",
                    "device": str(actual),
                }
            )
    return {"role": "trainer", "rank": rank, "observed": observed}
