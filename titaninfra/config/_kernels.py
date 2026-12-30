"""Model and training routes that expose replaceable forward operations."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from . import _decoder
from .kernels import FusedSwiGLU, MoonViTSDPA

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.config.train import TrainConfig


MOONVIT_SDPA_IMPLEMENTATION = "torch.nn.functional.scaled_dot_product_attention"
FUSED_SWIGLU_IMPLEMENTATION = "torchtitan_recipes.overrides.fused_swiglu.FusedSwiGLU"
_FUSED_SWIGLU_FACTORY = "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"


def _choice(model: ModelConfig) -> FusedSwiGLU | MoonViTSDPA | None:
    kernels = getattr(model, "kernels", None)
    if kernels is None or not kernels.overrides:
        return None
    if len(kernels.overrides) != 1 or type(kernels.overrides[0]) not in (FusedSwiGLU, MoonViTSDPA):
        raise ValueError("model.kernels.overrides requires one supported component")
    return kernels.overrides[0]


def moonvit_sdpa_targets(model: ModelConfig) -> tuple[str, ...]:
    """Resolve the expanded vision tree, independently of text decoder depth."""
    if not isinstance(_choice(model), MoonViTSDPA):
        return ()
    depth = _decoder.moonvit_sdpa_depth(model)
    if depth is None or depth < 1 or model.attn_backend != "flex":
        raise ValueError("MoonViTSDPA requires kimi_k2_7/Kimi-VL-A3B with attn_backend='flex'")
    if model.dtype != "bf16" or model.lora is not None or not model.tp == model.cp == model.pp == 1:
        raise ValueError("MoonViTSDPA requires BF16, no LoRA and TP=CP=PP=1")
    return tuple(f"vision_encoder.layers.{i}.attn.inner_attention" for i in range(depth))


def _vision_parameters(depth: int):
    # TorchTitan splits the HF vision QKV weights and biases on import.
    parts = ("norm1", "norm2", "attn.wq", "attn.wk", "attn.wv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    yield "vision_encoder.pos_embed"
    for suffix in ("weight", "bias"):
        for name in ("patch_embed", "final_norm", "projector.pre_norm", "projector.linear_1", "projector.linear_2"):
            yield f"vision_encoder.{name}.{suffix}"
        for layer in range(depth):
            for name in parts:
                yield f"vision_encoder.layers.{layer}.{name}.{suffix}"


def _validate_frozen_vision(train: TrainConfig, depth: int) -> None:
    if train.receives_rollouts or train.mtp is not None:
        raise ValueError("MoonViTSDPA requires ordinary SFT without MTP")
    if train.freeze_params != ["vision_encoder"] or train.vision_training is not None:
        raise ValueError("MoonViTSDPA requires freeze_params=['vision_encoder'] without vision_training")
    for pattern in train.optimizer.layer_lr_overrides or ():
        if any(re.search(pattern, name) for name in _vision_parameters(depth)):
            raise ValueError(f"MoonViTSDPA layer_lr_overrides pattern {pattern!r} overlaps frozen vision_encoder")


def fused_swiglu_targets(model: ModelConfig) -> tuple[str, ...]:
    """Return paths in the full decoder. Workers verify exact types before partitioning."""
    if not isinstance(_choice(model), FusedSwiGLU):
        return ()
    return resolve_fused_swiglu(model)[1]


def resolve_fused_swiglu(model: ModelConfig) -> tuple[_decoder.DecoderShape, tuple[str, ...]]:
    """Return both projection widths and all pre-partition paths for a requested override."""
    shape = _decoder.fused_swiglu_layout(model)
    if shape is None or shape.experts or min(shape.layers, shape.dim, shape.ffn) <= 0:
        raise ValueError(
            "model.kernels.overrides with FusedSwiGLU requires a known dense qwen3 decoder. "
            f"Got model.name={model.name!r}. Mini uses SiTUGLU."
        )
    return shape, tuple(f"layers.{i}.feed_forward.activation_fn" for i in range(shape.layers))


def validate_rl_kernel_overrides(config: RLConfig) -> None:
    """Recheck nested edits before building either RL role, including direct worker calls."""
    from .model import ModelConfig
    from .train import TrainConfig

    model, train = config.model, config.train
    if not isinstance(model, ModelConfig) or not isinstance(train, TrainConfig):
        raise ValueError("RL kernel selection requires validated model and train configurations.")
    if train.use_torchtitan_npu or train.torchtitan_overrides:
        raise ValueError(
            "RL builds the training engine directly without TorchTitan-NPU or Trainer overrides. "
            "Set train.use_torchtitan_npu=False and train.torchtitan_overrides=[]."
        )
    if model.kernel_impls:
        raise ValueError(
            "RL does not install custom model kernels. Set model.kernel_impls=[]. "
            "Read historical runs with their original code."
        )
    if getattr(getattr(config, "renderer", None), "family", None) == "qwen3":
        _validate_qwen3_chat(config)
    elif model.kernels.overrides:
        raise ValueError("RL requires a verified trainer and serving pair. Omit model.kernels.overrides.")


def _validate_qwen3_chat(config: RLConfig) -> None:
    """Restrict both activation choices to the same text-only execution path."""
    from .gpu import DisjointGPUConfig
    from .kernels import KernelConfig
    from .rl import GRPOConfig, RendererConfig, RLConfig, SyncConfig

    if not isinstance(config, RLConfig) or type(config.renderer) is not RendererConfig:
        raise ValueError("Qwen3 requires a validated RL recipe and renderer")
    model, train = config.model, config.train
    worker = _decoder.rl_worker(model)
    if type(model.kernels) is not KernelConfig or model.kernels.overrides not in ((), (FusedSwiGLU(),)):
        raise ValueError("Unknown Qwen3 model.kernels.overrides")
    validate_kernel_selection(model, train)
    if (
        not worker.qwen3_chat
        or worker.weight_export != "qwen3_chat"
        or model.dtype != "bf16"
        or model.param_dtype != "fp32"
        or model.compile
        or model.cpu_offload
        or model.lora is not None
        or model.attn_backend != "varlen"
        or model.attn_mask_type != "block_causal"
        or not train.receives_rollouts
        or train.freeze_params
        or train.vision_training is not None
        or train.optimizer.name != "AdamW"
    ):
        raise ValueError("Qwen3 RL requires BF16 qwen3/0.6B with FP32 masters, block-causal varlen and AdamW")
    mesh = config.resources
    if (
        not isinstance(mesh, DisjointGPUConfig)
        or mesh.trainer_gpus != 1
        or mesh.generator_gpus != 1
        or model.dp_shard not in (-1, 1)
        or not model.dp_replicate == model.tp == model.cp == model.pp == model.ep == 1
    ):
        raise ValueError("Qwen3 chat requires one trainer and one disjoint generator")
    if (
        type(config.algorithm) is not GRPOConfig
        or config.algorithm.expert_replay.enabled
        or not isinstance(config.schedule, SyncConfig)
        or config.stream_training is not None
        or config.mtp is not None
        or config.renderer.image_budget is not None
        or config.renderer.reasoning_effort is not None
        or config.renderer.system_instruction is not None
    ):
        raise ValueError("Qwen3 chat requires synchronous text GRPO without expert replay or MTP")
    generator, weights = config.generator, config.weights
    # The managed vLLM process and its readiness probe use plain HTTP on 127.0.0.1.
    port = urlsplit(generator.base_url).port
    if not port or generator.base_url not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
        raise ValueError("Qwen3 requires generator.base_url=http://127.0.0.1:PORT or http://localhost:PORT")
    if (
        generator.stop_token_ids != (151645, 151643)
        or generator.image_inputs
        or generator.enforce_eager is not True
        or generator.enable_prefix_caching is not False
        or generator.async_scheduling is not False
        or generator.inkling2_dspark is not None
        or generator.inkling2_single_decode_split
        or generator.inkling2_r3_cache_isolation
        or config.rollout.logprobs_mode != "processed_logprobs"
        or (config.rollout.top_p, config.rollout.top_k) != (1.0, 0)
    ):
        raise ValueError("Qwen3 chat requires eager generation with native stops and full sampling support")
    if (
        weights.backend != "nccl"
        or weights.transfer_dtype != "bfloat16"
        or weights.verification_mode != "full"
        or weights.full_checksum_mode != "stock"
        or weights.match_inkling2_hf_export_dtypes
    ):
        raise ValueError("Qwen3 chat requires fully verified dense BF16 NCCL publication")


def validate_kernel_selection(model: ModelConfig, train: TrainConfig | None = None) -> None:
    """Validate the request without loading Torch or probing the driver host."""
    enabled = getattr(model, "kernel_impls", None)
    vision = moonvit_sdpa_targets(model)
    if vision or fused_swiglu_targets(model):
        if enabled:
            raise ValueError("model.kernels.overrides conflicts with model.kernel_impls")
        if model.cpu_offload:
            raise ValueError("model.kernels.overrides requires CUDA-resident parameters. Set model.cpu_offload=False.")
        if not vision and "fused_binary_activation" in (model.local_compile_regions or ()):
            raise ValueError(
                "model.kernels.overrides with FusedSwiGLU bypasses the fused_binary_activation region. "
                "Remove it from model.local_compile_regions."
            )
        if train is not None:
            if vision:
                _validate_frozen_vision(train, len(vision))
            elif train.uses_grain and (
                model.attn_backend != "flex" or (model.tp, model.pp, model.cp, model.ep) != (1, 1, 1, 1)
                or model.lora is not None or model.use_mxfp8
            ):
                # Backward overwrites the gate/up intermediate. Keep the two native
                # projections and check their actual owners again on the worker.
                raise ValueError(
                    "Grain FusedSwiGLU requires dense Qwen3 with FlexAttention, TP=PP=CP=EP=1 "
                    "and native projections without LoRA or MXFP8."
                )
            if train.use_torchtitan_npu:
                raise ValueError("model.kernels.overrides requires CUDA and cannot run on NPU")
            if train.torchtitan_overrides:
                raise ValueError("model.kernels.overrides conflicts with train.torchtitan_overrides")
    # Trainer applies legacy factories after region validation. The exact SwiGLU
    # replacement overrides BinaryActivationFn.__call__, where local_compile runs.
    if (
        train is not None
        and _FUSED_SWIGLU_FACTORY in train.torchtitan_overrides
        and "fused_binary_activation" in (model.local_compile_regions or ())
        and _decoder.region_layout(model) == "dense"
    ):
        raise ValueError(
            f"train.torchtitan_overrides with {_FUSED_SWIGLU_FACTORY} bypasses the fused_binary_activation region. "
            "Remove it from model.local_compile_regions or omit the override."
        )
    if not enabled:
        return
    supported = _decoder.custom_kernel_targets(model)
    for name in enabled:
        if name == "csa_gather":
            raise ValueError(
                "model.kernel_impls cannot select csa_gather. Remove it and use a DeepSeek V4 flavor "
                "with use_gather_kernel=True. Read historical runs with their original code."
            )
        if name not in supported:
            raise ValueError(
                f"model.kernel_impls={enabled!r} cannot install {name!r} on model.name={model.name!r}. "
                f"Choose from {list(supported)!r} or use [] for native implementations. "
                "Read historical runs with their original code."
            )
    # An in-place list edit can bypass ModelConfig's field validators.
    if len(set(enabled)) != len(enabled):
        raise ValueError("model.kernel_impls must contain each kernel name at most once")
    if train is not None and train.use_torchtitan_npu:
        raise ValueError(
            "model.kernel_impls requires CUDA. Set model.kernel_impls=[] for NPU training. "
            "Read historical runs with their original code."
        )
