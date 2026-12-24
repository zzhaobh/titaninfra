"""Validate Muon layouts and DistMuon communication without a device runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._decoder import dist_muon_layout

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


def validate_muon_layout(train: TrainConfig, model: ModelConfig, *, rl_dp_shard: int | None = None) -> None:
    """Check the chosen adapter before training allocates workers or run output."""
    if (
        train.optimizer.name == "MuonAdamW"
        and train.optimizer.layer_lr_overrides
        and getattr(model, "name", None) != "inkling2_loop/Mini"
    ):
        raise ValueError(
            "MuonAdamW layer_lr_overrides currently require Inkling-2-Mini (model.name='inkling2_loop/Mini'). "
            "Omit train.optimizer.layer_lr_overrides or use train.optimizer.name='AdamW' for this model."
        )
    if train.optimizer.name != "DistMuon":
        return
    layout = dist_muon_layout(model)
    if train.optimizer.dist_muon_compile_ns is not None:
        if layout != "loop":
            raise ValueError(
                "train.optimizer.dist_muon_compile_ns requires model.name='inkling2_loop/Mini' "
                "with text Grain SFT or GRPO. "
                "For Kimi K3 omit this setting and use train.data_loading='full_preload'."
            )
        if rl_dp_shard is None:
            if not train.uses_grain:
                raise ValueError(
                    "Mini DistMuon requires streaming for ordinary text SFT. Omit train.data_loading for GRPO."
                )
        else:
            if not train.receives_rollouts or model.ep_backend != "standard":
                raise ValueError("Mini DistMuon GRPO requires rollout batches and ep_backend='standard'")
            if model.lora_rank is not None or model.cpu_offload:
                raise ValueError("Mini DistMuon GRPO requires GPU-resident full parameters without LoRA")
            validate_mini_muon_shard(model, train, rl_dp_shard)
        return
    if layout != "mla_kda":
        raise ValueError(
            "train.optimizer.name='DistMuon' with train.data_loading='full_preload' requires "
            f"model.family='kimi_k3', got {model.family!r}. Use train.optimizer.name='AdamW' for this model."
        )
    if model.tp != 1:
        raise ValueError(
            "kimi_k3 DistMuon requires model.tp=1 (tensor_parallel_degree=1). "
            "Set model.tp=1 or use train.optimizer.name='AdamW' to keep tensor parallelism."
        )


def resolve_dist_muon_ctas(train: TrainConfig, model: ModelConfig | None = None) -> int:
    """Return zero for ordinary communication or the requested NCCL communicator cap."""
    optimizer = train.optimizer
    if optimizer.name != "DistMuon":
        return 0
    cap = optimizer.max_nccl_ctas_for_comms
    if cap is None:
        # Mini uses FlexShard directly. Only the Kimi K3 adapter historically capped NCCL.
        cap = 8 if optimizer.dist_muon_compile_ns is None else 0
    # ProcessGroupNCCL.Options exposes ncclConfig_t::maxCTAs as a signed C int.
    if type(cap) is not int or not 0 <= cap < 2**31:
        raise ValueError("train.optimizer.max_nccl_ctas_for_comms must be an integer in [0, 2147483647]")
    if cap and (train.use_torchtitan_npu or (model is not None and model.cpu_offload)):
        raise ValueError(
            "Positive train.optimizer.max_nccl_ctas_for_comms requires CUDA/NCCL with GPU-resident parameters. "
            "Disable train.use_torchtitan_npu and model.cpu_offload or set train.optimizer.max_nccl_ctas_for_comms=0."
        )
    return cap


def muon_recipe(train: TrainConfig) -> dict[str, object]:
    """Retain the original flat checkpoint identity for MuonAdamW and DistMuon."""
    optimizer = train.optimizer
    if optimizer.name == "AdamW":
        raise ValueError("A Muon recipe requires MuonAdamW or DistMuon")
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
    if mini_dist_muon_layout(model.dp_replicate, shard, model.ep) is None:
        raise ValueError("Mini DistMuon Grain SFT or GRPO needs EP4 on 2x4 or EP8 on 1x8 for complete logical matrices")
    if train.optimizer.name != "DistMuon":
        raise ValueError("Mini DistMuon shard validation requires train.optimizer.name='DistMuon'")
    if model.ep == 8 and (
        train.optimizer.dist_muon_compile_ns is not False
        or train.optimizer.muon_ns_dtype != "bf16"
        or train.optimizer.muon_ns_inductor_deterministic is not None
    ):
        raise ValueError("Mini DistMuon Grain SFT or GRPO on EP8 requires eager BF16 Newton-Schulz")
    return model.ep
