"""Validate Muon layouts and DistMuon communication without a device runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _decoder
from ._decoder import DistMuonLayout
from .optimizer import DistMuonBackend, DistMuonConfig

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


KIMI_VL_DIST_MUON_LAYOUT = "kimi-vl-a3b-hsdp2x2-ep2-full-matrix-v1"


def _require_dist_muon_inventory(model: ModelConfig) -> None:
    # Today's compute layouts describe the original parameters only. An
    # adapter changes both the FQNs and the matrices that need an NS owner.
    if getattr(model, "lora", None) is not None:
        raise ValueError(
            "DistMuon has no complete-matrix compute layout for model.lora factors. "
            "Omit model.lora for full training."
        )


@dataclass(frozen=True, slots=True)
class ResolvedDistMuon:
    """Effective optimizer inputs for one adapter, before runtime placement checks."""

    layout: DistMuonLayout
    compile_ns: bool
    ns_backend: DistMuonBackend
    max_nccl_ctas_for_comms: int
    include_router: bool


def saved_matrix_layout(info: Mapping[str, object] | None) -> str | None:
    """Read the optimizer owner from a Grain header, never from the current model or path."""
    from ._optimizer_manifest import MATRIX_DIST_MUON_KEYS

    if info is None:
        return None
    if not isinstance(info, Mapping) or not isinstance(schedule := info.get("schedule", {}), Mapping):
        raise ValueError("checkpoint.info.schedule must be a mapping")
    if "matrix_dist_muon" not in schedule:
        return None
    recipe = schedule["matrix_dist_muon"]
    layout = recipe.get("layout") if isinstance(recipe, Mapping) else None
    if not isinstance(layout, str) or layout not in MATRIX_DIST_MUON_KEYS:
        raise ValueError("checkpoint.info.schedule.matrix_dist_muon.layout requires a known matrix layout")
    return layout


def resolve_dist_muon(
    train: TrainConfig, model: ModelConfig, *, dp_shard: int | None = None, saved_matrix_layout: str | None = None
) -> ResolvedDistMuon:
    """Resolve the adapter first. Compilation never selects matrices, the backend or the NCCL cap."""
    optimizer = train.optimizer
    if optimizer.name != "DistMuon":
        raise ValueError("resolve_dist_muon requires train.optimizer.name='DistMuon'")
    _require_dist_muon_inventory(model)
    layout = _decoder.dist_muon_layout(model)
    if layout is None:
        raise ValueError(
            "DistMuon requires a registered text, V4, Loop, Kimi-VL or kimi_k3 complete-matrix layout, "
            f"got model.name={model.name!r}."
        )
    optimizer = optimizer._for_layout(layout)
    if optimizer.muon_min_ndim_size == 1 and layout != "v4_hybrid":
        raise ValueError(
            "DistMuon with muon_min_ndim_size=1 requires a released V4 decoder. "
            "Use muon_min_ndim_size=4096 and explicit Muon settings for other Grain layouts."
        )
    include_router = layout in ("mla_kda", "v4_hybrid")
    gather_mode = layout != "mla_kda"
    compiled = optimizer.dist_muon_compile_ns is True
    backend = optimizer.dist_muon_ns_backend
    if backend is None:
        raise ValueError("DistMuon requires a validated dist_muon_ns_backend")
    if layout == "v4_hybrid":
        _validate_v4(train, model, dp_shard, optimizer)
    elif layout == "matrix":
        shape = _validate_text_matrix(train, model, dp_shard)
        # The registered text adapters use one fused Wqkv. Apply the global
        # parameter threshold before splitting into heads, as build_matrix_plan does.
        assert shape.head_dim is not None and shape.kv_heads is not None
        projection = shape.dim * (shape.heads + 2 * shape.kv_heads) * shape.head_dim
        if projection >= optimizer.muon_min_ndim_size and saved_matrix_layout != "matrix":
            layout = "qkv"
    elif layout == "mla_kda":
        if train.receives_rollouts or optimizer.has_matrix_threshold:
            raise ValueError(
                "Kimi K3 DistMuon requires supervised or pretraining data and named matrices. "
                "Omit muon_gather_mode and muon_min_ndim_size."
            )
        if model.tp != 1:
            raise ValueError(
                "kimi_k3 DistMuon requires model.tp=1 (tensor_parallel_degree=1). "
                "Set model.tp=1 or use train.optimizer.name='AdamW' to keep tensor parallelism."
            )
        if compiled:
            raise ValueError("Kimi K3 DistMuon requires eager BF16 NS. Omit dist_muon_compile_ns or set False.")
        if train.uses_grain:
            _validate_grain_mla_kda(train, model, dp_shard)
    else:
        if not optimizer.has_matrix_threshold:
            raise ValueError(
                "Mini and Kimi-VL DistMuon require explicit Muon settings including muon_min_ndim_size=4096. "
                "Only kimi_k3 uses named matrices."
            )
        if tuple(train.freeze_params or ()) != ("vision_encoder",) or train.vision_training is not None:
            raise ValueError(
                "Kimi-VL or Mini DistMuon requires freeze_params=['vision_encoder'] and no vision_training"
            )
        if layout == "kimi_vl":
            _validate_kimi_vl(train, model, dp_shard)
        else:
            _validate_loop(train, model, dp_shard)

    if saved_matrix_layout is not None and (
        not train.uses_grain or layout not in ("matrix", "qkv", "v4_hybrid", "mla_kda") or saved_matrix_layout != layout
    ):
        raise ValueError(
            f"checkpoint.info.schedule.matrix_dist_muon.layout={saved_matrix_layout!r} "
            f"is incompatible with the resolved DistMuon layout {layout!r}"
        )
    if optimizer.muon_include_router != include_router or optimizer.muon_gather_mode != gather_mode:
        raise ValueError(
            f"DistMuon layout {layout!r} requires muon_include_router={include_router} "
            f"and muon_gather_mode={gather_mode}."
        )
    return ResolvedDistMuon(
        layout=layout,
        compile_ns=compiled,
        ns_backend=backend,
        max_nccl_ctas_for_comms=_communication_cap(train, model, layout),
        include_router=include_router,
    )


def validate_muon_layout(
    train: TrainConfig, model: ModelConfig, *, rl_dp_shard: int | None = None
) -> ResolvedDistMuon | None:
    """Check the chosen adapter before training allocates workers or run output."""
    if (
        train.optimizer.name == "MuonAdamW"
        and train.optimizer.layer_lr_overrides
        and _decoder.muon_layer_lr_loop(model) is None
    ):
        raise ValueError(
            "MuonAdamW layer_lr_overrides currently require Inkling-2-Mini (model.name='inkling2_loop/Mini'). "
            "Omit train.optimizer.layer_lr_overrides or use train.optimizer.name='AdamW' for this model."
        )
    if train.optimizer.name != "DistMuon":
        return None
    if train.receives_rollouts and rl_dp_shard is None:
        raise ValueError("DistMuon GRPO requires a resolved trainer mesh")
    if not train.receives_rollouts and rl_dp_shard is not None:
        raise ValueError("DistMuon GRPO requires rollout batches")
    return resolve_dist_muon(train, model, dp_shard=rl_dp_shard)


def _validate_grain_mla_kda(train: TrainConfig, model: ModelConfig, shard: int | None) -> None:
    """Keep the named FlexShard plan on its resident dense and expert meshes."""
    if (
        train.grain_phased
        or train.use_torchtitan_npu
        or model.cpu_offload
        or train.torchtitan_overrides
        or train.mtp is not None
        or train.freeze_params
        or train.vision_training is not None
        or train.optimizer.layer_lr_overrides
        or train.accelerator_graph not in ("off", "auto")
    ):
        raise ValueError(
            "MLA/KDA DistMuon requires resident Grain without custom groups, MTP, graphs or overrides"
        )
    if (
        (model.dtype, model.param_dtype, train.optimizer.state_dtype) != ("bf16", "fp32", "fp32")
        or train.optimizer.muon_ns_dtype != "bf16"
        or train.optimizer.muon_scale_factor != 0.2
    ):
        raise ValueError("MLA/KDA Grain requires eager BF16 NS, scale 0.2 and FP32 master weights and state")
    if shard in (None, -1):
        shard = model.dp_shard
    if (
        model.dp_shard not in (-1, shard)
        or (model.cp, model.pp) != (1, 1)
        or model.ep_backend != "standard"
        or (shard != -1 and (shard < 1 or shard % model.ep))
    ):
        raise ValueError("MLA/KDA Grain requires TP=PP=CP=1 and standard EP dividing dp_shard")


def _validate_v4(train: TrainConfig, model: ModelConfig, shard: int | None, opt: DistMuonConfig) -> None:
    if (
        not train.uses_grain
        or train.receives_rollouts
        or train.use_torchtitan_npu
        or model.cpu_offload
        or train.grain_phased
        or train.torchtitan_overrides
        or train.freeze_params
        or train.vision_training is not None
        or train.mtp is not None
        or opt.layer_lr_overrides
        or model.compile
        or train.accelerator_graph not in ("off", "auto")
    ):
        raise ValueError("V4 hybrid DistMuon requires ordinary resident Grain without MTP, overrides or compilation")
    if (
        not opt.has_matrix_threshold
        or opt.muon_min_ndim_size != 1
        or opt.muon_scale_factor != 0.18
        or opt.muon_ns_steps != 10
        or not opt.muon_nesterov
        or opt.dist_muon_ns_backend != "titaninfra"
        or opt.muon_ns_dtype != "bf16"
        or opt.dist_muon_compile_ns
        or opt.max_nccl_ctas_for_comms
        or (model.dtype, model.param_dtype, opt.state_dtype) != ("bf16", "fp32", "fp32")
    ):
        raise ValueError("V4 hybrid DistMuon requires eager 8+2 BF16 NS, scale 0.18 and FP32 master and state")
    if (
        model.dp_shard not in (-1, 2)
        or shard not in (None, -1, 2)
        or model.ep not in (1, 2)
        or (model.dp_replicate, model.tp, model.pp, model.cp) != (1, 1, 1, 1)
        or model.ep_backend != "standard"
    ):
        raise ValueError("V4 hybrid DistMuon requires the DP2 Grain mesh with standard EP1 or EP2 and TP=PP=CP=1")


def _validate_text_matrix(train: TrainConfig, model: ModelConfig, shard: int | None) -> _decoder.DecoderShape:
    """Check only topology and optimizer capability. Grain validates the stream and expert spec."""
    optimizer = train.optimizer
    if not train.uses_grain or not optimizer.has_matrix_threshold:
        raise ValueError(
            "Text DistMuon requires Grain and explicit full-matrix settings. "
            f"Only kimi_k3 uses named matrices without a threshold, got model.name={model.name!r}."
        )
    if (
        train.use_torchtitan_npu or model.cpu_offload or train.mtp is not None
        or train.grain_phased or train.torchtitan_overrides or train.freeze_params
        or train.vision_training is not None or optimizer.layer_lr_overrides
    ):
        raise ValueError("Text DistMuon needs resident Grain parameters without custom groups, MTP or overrides")
    if (
        optimizer.dist_muon_compile_ns or optimizer.dist_muon_ns_backend != "titaninfra"
        or optimizer.muon_ns_dtype != "bf16" or optimizer.max_nccl_ctas_for_comms
    ):
        raise ValueError("Text DistMuon requires eager BF16 TitanInfra Newton-Schulz and uncapped communication")
    shape = _decoder.matrix_decoder_shape(model)
    if shape is None:
        raise ValueError("Text DistMuon requires a decoder with verified projection axes")
    expected = 2 if shape.experts else 1
    if (
        model.dp_shard not in (-1, expected) or shard not in (None, -1, expected)
        or (model.dp_replicate, model.tp, model.pp, model.cp) != (1, 1, 1, 1)
        or model.ep not in (1, expected) or (model.ep > 1 and model.ep_backend != "standard")
    ):
        raise ValueError(f"Text DistMuon requires DP{expected} with standard EP dividing DP and TP=PP=CP=1")
    return shape


def _validate_loop(train: TrainConfig, model: ModelConfig, shard: int | None) -> None:
    if train.receives_rollouts:
        if model.ep_backend != "standard":
            raise ValueError("Mini DistMuon GRPO requires rollout batches and ep_backend='standard'")
    elif not train.uses_grain:
        raise ValueError("Mini DistMuon requires streaming for ordinary text SFT. Omit train.data_loading for GRPO.")
    if train.use_torchtitan_npu or model.cpu_offload:
        raise ValueError("Mini DistMuon requires CUDA and GPU-resident parameters. Set model.cpu_offload=False.")
    if shard is None:
        shard = model.dp_shard if model.dp_shard != -1 else model.ep
    if (
        model.dp_shard not in (-1, shard)
        or mini_dist_muon_layout(model.dp_replicate, shard, model.ep) is None
        or (model.tp, model.pp, model.cp) != (1, 1, 1)
    ):
        raise ValueError("Mini DistMuon Grain SFT or GRPO needs EP4 on 2x4 or EP8 on 1x8 for complete logical matrices")
    if model.ep == 8 and (
        train.optimizer.dist_muon_compile_ns or train.optimizer.muon_ns_dtype != "bf16"
        or train.optimizer.muon_ns_inductor_deterministic is not None
    ):
        raise ValueError("Mini DistMuon Grain SFT or GRPO on EP8 requires eager BF16 Newton-Schulz")


def _validate_kimi_vl(train: TrainConfig, model: ModelConfig, shard: int | None) -> None:
    optimizer = train.optimizer
    if train.use_torchtitan_npu:
        raise ValueError("Kimi-VL DistMuon requires CUDA. Set train.use_torchtitan_npu=False.")
    if train.uses_grain:
        if model.ep_backend != "standard" or model.attn_backend != "flex" or model.attn_mask_type != "block_causal":
            raise ValueError("Kimi-VL DistMuon Grain SFT requires standard EP and block-causal FlexAttention")
    elif not train.receives_rollouts:
        raise ValueError("Kimi-VL DistMuon requires Grain SFT or RL rollout batches on a resolved trainer mesh")
    if (
        model.dp_shard not in (-1, 2)
        or shard not in (None, 2)
        or (model.dp_replicate, model.ep) != (2, 2)
        or (model.tp, model.pp, model.cp) != (1, 1, 1)
    ):
        raise ValueError("Kimi-VL DistMuon needs HSDP 2x2 EP2 with TP, PP and CP disabled")
    if model.ep_backend not in ("standard", "deepep") or model.cpu_offload:
        raise ValueError("Kimi-VL DistMuon requires standard EP or DeepEP and GPU-resident full parameters")
    if (
        optimizer.dist_muon_compile_ns
        or optimizer.dist_muon_ns_backend != "titaninfra"
        or optimizer.muon_ns_dtype != "bf16"
        or model.dtype != "bf16"
        or model.param_dtype != "fp32"
        or optimizer.state_dtype != "fp32"
    ):
        raise ValueError("Kimi-VL DistMuon requires TitanInfra eager BF16 NS with FP32 master weights and state")


def validate_kimi_vl_dist_muon(train: TrainConfig, model: ModelConfig, shard: int | None) -> str:
    """Return the stable checkpoint layout after verifying the actual trainer mesh."""
    if train.receives_rollouts and shard is None:
        raise ValueError("Kimi-VL DistMuon requires a resolved trainer mesh")
    if resolve_dist_muon(train, model, dp_shard=shard).layout != "kimi_vl":
        raise ValueError("Kimi-VL DistMuon requires a Kimi-VL matrix adapter")
    return KIMI_VL_DIST_MUON_LAYOUT


def kimi_vl_dist_muon_recipe(train: TrainConfig) -> dict[str, object]:
    """Record the Grain optimizer identity alongside its AdamW recipe and common scheduler."""
    optimizer = train.optimizer
    if (
        not train.uses_grain or optimizer.name != "DistMuon" or optimizer.dist_muon_compile_ns
        or optimizer.dist_muon_ns_backend != "titaninfra" or optimizer.muon_ns_dtype != "bf16"
    ):
        raise ValueError("Kimi-VL Grain checkpoint requires eager DistMuon")
    return {"layout": KIMI_VL_DIST_MUON_LAYOUT, "compile_ns": False, "muon": muon_recipe(train)}


def resolve_dist_muon_ctas(train: TrainConfig, model: ModelConfig | None = None) -> int:
    """Check explicit caps on an unpaired TrainConfig. Resolve defaults only with an adapter."""
    if train.optimizer.name != "DistMuon":
        return 0
    if model is not None:
        return resolve_dist_muon(train, model).max_nccl_ctas_for_comms
    return _communication_cap(train, None, None)


def _communication_cap(train: TrainConfig, model: ModelConfig | None, layout: DistMuonLayout | None) -> int:
    cap = train.optimizer.max_nccl_ctas_for_comms
    if cap is None:
        cap = 8 if layout == "mla_kda" else 0
    # ProcessGroupNCCL.Options exposes ncclConfig_t::maxCTAs as a signed C int.
    if type(cap) is not int or not 0 <= cap < 2**31:
        raise ValueError("train.optimizer.max_nccl_ctas_for_comms must be an integer in [0, 2147483647]")
    if cap and (train.use_torchtitan_npu or (model is not None and model.cpu_offload)):
        raise ValueError(
            "Positive train.optimizer.max_nccl_ctas_for_comms requires CUDA/NCCL with GPU-resident parameters. "
            "Disable train.use_torchtitan_npu and model.cpu_offload or set train.optimizer.max_nccl_ctas_for_comms=0."
        )
    return cap


def muon_recipe(train: TrainConfig, *, resolved: ResolvedDistMuon | None = None) -> dict[str, object]:
    """Retain the original flat checkpoint identity for MuonAdamW and DistMuon."""
    optimizer = train.optimizer
    if optimizer.name == "AdamW":
        raise ValueError("A Muon recipe requires MuonAdamW or DistMuon")
    if optimizer.name == "DistMuon" and resolved is not None:
        optimizer = optimizer._for_layout(resolved.layout)
    recipe: dict[str, object] = {
        "muon_lr": optimizer.muon_lr,
        "muon_momentum": optimizer.muon_momentum,
        "muon_nesterov": optimizer.muon_nesterov,
        "muon_ns_steps": optimizer.muon_ns_steps,
    }
    if optimizer.muon_ns_inductor_deterministic is not None:
        recipe["muon_ns_inductor_deterministic"] = optimizer.muon_ns_inductor_deterministic
    recipe.update(
        muon_weight_decay=optimizer.muon_weight_decay,
        muon_min_ndim_size=optimizer.muon_min_ndim_size,
        muon_include_router=optimizer.muon_include_router,
        muon_ns_dtype=optimizer.muon_ns_dtype,
        muon_scale_factor=optimizer.muon_scale_factor,
        muon_gather_mode=optimizer.muon_gather_mode,
        muon_qk_clip_tau=optimizer.muon_qk_clip_tau if optimizer.name == "MuonAdamW" else None,
    )
    return recipe


def validate_shard_local_muon_resume(*, saved_dp: int, dp: int, saved_shard: int | None, shard: int | None) -> None:
    """Preserve local Newton–Schulz matrix boundaries, even at constant logical DP."""
    if saved_dp != dp:
        raise ValueError(
            "Grain MuonAdamW with train.optimizer.muon_gather_mode=False requires unchanged DP: "
            f"checkpoint.info.dp={saved_dp}, current={dp}."
        )
    # Legacy FULL checkpoints recorded only logical DP.
    if saved_shard is not None and saved_shard != shard:
        raise ValueError(
            "Grain MuonAdamW with train.optimizer.muon_gather_mode=False requires unchanged dp_shard: "
            f"checkpoint.info.source_mesh.dp_shard={saved_shard}, current={shard}. "
            "Restore the original DP replica and shard degrees."
        )


def mini_dist_muon_layout(dp_replicate: int, dp_shard: int, ep: int) -> str | None:
    """Return the existing FULL checkpoint layout for a resolved Mini DistMuon mesh."""
    if (dp_replicate, dp_shard, ep) == (2, 4, 4):
        return "mini-hsdp2x4-ep4-full-matrix-v1"
    if (dp_replicate, dp_shard, ep) == (1, 8, 8):
        return "mini-fsdp1x8-ep8-full-matrix-v1"
    return None


def validate_mini_muon_shard(model: ModelConfig, train: TrainConfig, shard: int) -> int:
    """Require complete logical matrices at the proposed Mini trainer allocation."""
    if resolve_dist_muon(train, model, dp_shard=shard).layout != "loop":
        raise ValueError("Mini DistMuon requires a Loop matrix adapter")
    return model.ep
