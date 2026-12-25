"""Grain checks that need neither a materialized model nor a dataset."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from ._decoder import ExpertLayout, grain_expert_layout
from ._pipeline import training_mesh
from .inkling2 import inkling2_loop_settings

if TYPE_CHECKING:
    from .model import ModelConfig
    from .train import TrainConfig


_PROFILE = "unsupported Inkling-2-Mini Grain profile"
_DIST = "unsupported DistMuon Inkling-2-Mini Grain SFT profile"
_EXACT = ("exact", "strict")
_CUMULATIVE = ("cumulative", "infinite")


def _default_experts(model: ModelConfig) -> bool:
    return (
        not model.freeze_expert_bias
        and model.moe_top_k is None
        and model.moe_aux_loss_coeff is None
        and model.moe_load_balance_coeff is None
    )


def validate_grain_decoder(
    model: ModelConfig, train: TrainConfig, *, dp_shard: int | None = None, world_size: int | None = None
) -> Literal["mini", "ascend", "dense", "phased", "cp_moe", "dp2", "dp8"]:
    """Check the ordinary Grain loader's static envelope before reading any streams."""
    if model.family == "inkling2_loop":
        validate_mini_grain(model, train)
        return "mini"
    if train.optimizer.layer_lr_overrides:
        raise ValueError(
            "Grain does not support layer_lr_overrides for this model. Omit train.optimizer.layer_lr_overrides."
        )
    if train.grain_trim_alignment is not None:
        raise ValueError("train.grain_trim_alignment requires Mini Grain SFT. Omit it for this model.")
    if train.vision_training is not None:
        raise ValueError(f"train.vision_training has no Grain vision SFT adapter for model.name={model.name!r}.")
    if model.family == "kimi_k2_7" or train.torchtitan_overrides:
        if model.name != "kimi_k2_7/debugmodel" or not train.ascend_smoke:
            raise ValueError(
                f"model.name={model.name!r} requires train.data_loading='full_preload' outside Ascend smoke."
            )
    elif model.family not in ("qwen3", "qwen2_5", "gpt_oss"):
        raise ValueError(f"Grain does not support model.name={model.name!r}. Use train.data_loading='full_preload'.")
    elif model.attn_backend != "flex":
        raise ValueError("Grain requires model.attn_backend='flex' for this decoder.")
    elif train.freeze_params:
        raise ValueError(
            "train.freeze_params requires a Grain vision encoder. "
            f"model.name={model.name!r} has no such encoder. Omit train.freeze_params."
        )
    elif model.cp == model.ep == 1 and not train.grain_phased and not model.is_moe_model():
        return "dense"

    # The planner already resolved its candidate mesh. Workers can instead
    # supply their live allocation. Neither path rewrites an auto-sized recipe.
    if dp_shard is None:
        dp_shard = model.dp_shard
        if dp_shard == -1 and world_size is not None:
            dp_shard = training_mesh(model, world_size)["dp_shard"]
    if model.family == "kimi_k2_7":
        if not (
            (dp_shard, model.dp_replicate, model.pp, model.tp, model.cp, model.ep) == (2, 1, 1, 1, 1, 1)
            and (model.dtype, model.param_dtype, model.attn_backend, model.attn_mask_type, model.ac_mode)
            == ("bf16", "fp32", "flex", "block_causal", "none")
            and not (model.compile or model.lora_rank)
            and _default_experts(model)
        ):
            raise ValueError("unsupported Ascend Grain smoke configuration. Use DP2 and block-causal Flex.")
        return "ascend"
    layout = grain_expert_layout(model)
    if train.grain_phased:
        if not (
            train.moe_bias_schedule is not None
            and train.moe_bias_schedule.calibration_steps == 100
            and (train.seq_len, train.global_batch_size, train.local_batch_size) == (36096, 32, 1)
            and train.optimizer.name == "AdamW"
            and not train.chunked_loss
            and not train.val_streams
            and layout is not None
            and layout.adapter == "qwen3"
            and model.ep_backend == "deepep"
            and (dp_shard, model.dp_replicate, model.cp, model.ep) == (8, 1, 1, 8)
            and model.attn_mask_type == "block_causal"
            and not model.compile
            and model.lora_rank is None
            and _default_experts(model)
        ):
            raise ValueError(
                "unsupported two-phase Grain layout. Use Qwen3-30B DP8 DeepEP8 with 100 calibration steps."
            )
        return "phased"
    if model.cp != 1:
        return _cp_layout(model, train, dp_shard, layout)
    return _moe_text_layout(model, train, dp_shard, layout)


def _moe_text_layout(
    model: ModelConfig, train: TrainConfig, dp_shard: int, layout: ExpertLayout | None
) -> Literal["dp2", "dp8"]:
    gpt = model.family == "gpt_oss"
    if gpt and not (
        layout is not None
        and layout.adapter == "gpt_oss"
        and dp_shard == 2
        and (model.ep, model.cp) == (1, 1)
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "bf16", "full")
        and train.seq_len == 4096
        and train.local_batch_size == 1
        and train.optimizer.name == "MuonAdamW"
        and not train.optimizer.muon_gather_mode
        and not train.optimizer.muon_include_router
        and not train.grain_phased
    ):
        raise ValueError(
            f"unsupported GPT-OSS Grain MoE layout for model.dp_shard={dp_shard}. "
            "Use gpt_oss/20b_titaninfra, EP1 CP1, BF16 weights, full AC, "
            "train.seq_len=4096, train.local_batch_size=1, DP2, MuonAdamW with "
            "train.optimizer.muon_gather_mode=False and train.optimizer.muon_include_router=False."
        )
    dp8 = model.ep == 8 or (model.ep == 1 and dp_shard == 8)
    causal = dp8 and model.attn_mask_type == "causal"
    if dp8 and not (
        (
            (model.ep == 8 and model.ep_backend == "deepep")
            or (model.ep == 1 and model.ep_backend == "standard" and causal and train.seq_len == 2048)
        )
        and dp_shard == 8
        and layout is not None
        and layout.adapter == "qwen3"
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "fp32", "selective")
        and train.optimizer.name == "AdamW"
        and train.local_batch_size == 1
        and train.global_batch_size == 8
        and (model.attn_mask_type == "block_causal" or (causal and not train.shuffle))
    ):
        raise ValueError(
            f"unsupported Grain EP{model.ep} text layout. Use Qwen3-30B DP8 AdamW with selective AC and DeepEP8 "
            "or unshuffled causal EP1 with train.seq_len=2048."
        )
    if not (
        layout is not None
        and (causal or model.attn_mask_type == "block_causal")
        and model.dp_replicate == 1
        and train.uses_grain
        and (train.grain_budget_policy, train.grain_end_policy) == ("exact", "cycle")
        and not (train.val_streams or model.compile or train.chunked_loss or train.moe_bias_schedule)
        and model.lora_rank is None
        and _default_experts(model)
        and (
            dp8
            or (
                dp_shard == 2
                and (
                    model.ep == 1 or (model.ep == 2 and model.ep_backend == "standard" and train.local_batch_size == 1)
                )
                and train.optimizer.name == "MuonAdamW"
                and not train.optimizer.muon_gather_mode
                and train.global_batch_size == 2 * train.local_batch_size
            )
        )
    ):
        raise ValueError(
            "Grain MoE requires a supported DP2 or DeepEP DP8 exact cycle text layout. "
            f"Got model.name={model.name!r}, model.dp_shard={dp_shard}, model.ep={model.ep}, "
            f"train.optimizer.name={train.optimizer.name!r} and train.grain_end_policy={train.grain_end_policy!r}."
        )
    return "dp8" if dp8 else "dp2"


def _cp_layout(
    model: ModelConfig, train: TrainConfig, dp_shard: int, layout: ExpertLayout | None
) -> Literal["dense", "cp_moe"]:
    fixed = train.grain_end_policy == "infinite"
    batch = train.local_batch_size, train.global_batch_size
    if (
        (dp_shard, model.dp_replicate) == (8, 1)
        and model.attn_mask_type == "block_causal"
        and model.lora_rank is None
        and train.uses_grain
        and not train.val_streams
        and train.grain_budget_policy == "cumulative"
        and (
            (train.grain_end_policy == "strict" and "steps" not in train.model_fields_set)
            or (fixed and "steps" in train.model_fields_set and train.steps == 50 and model.cp == 4)
        )
        and not train.moe_bias_schedule
        and not train.chunked_loss
    ):
        if (
            model.name == "qwen2_5/32B-Instruct_titaninfra"
            and (model.cp, model.ep) == (4, 1)
            and not fixed
            and not model.compile
            and train.optimizer.name == "AdamW"
            and batch == (4, 64)
            and 0 < train.seq_len <= 36864
            and train.seq_len % 4 == 0
        ):
            return "dense"
        if (
            layout is not None
            and layout.adapter == "qwen3"
            and model.ep == 8
            and model.ep_backend == "deepep"
            and model.compile
            and model.ac_mode == "selective"
            and train.seq_len == 32768
            and _default_experts(model)
            and (
                (model.cp == 2 and train.optimizer.name == "AdamW" and batch == (4, 32))
                or (
                    model.cp == 4
                    and train.optimizer.name == "MuonAdamW"
                    and batch == (6, 96)
                    and train.optimizer.muon_gather_mode
                    and train.optimizer.muon_include_router
                    and train.optimizer.muon_min_ndim_size == 4096
                    and train.shuffle
                    and train.shuffle_seed == 9176
                    and (model.dtype, model.param_dtype) == ("bf16", "fp32")
                )
            )
        ):
            return "cp_moe"
    raise ValueError(
        "unsupported CP SFT configuration. Use CP1 for dense Qwen3. "
        "For CP use DP8 cumulative block-causal SFT with Qwen2.5-32B CP4 "
        f"or Qwen3-30B DeepEP8 CP2/CP4. Got model.dp_shard={dp_shard}, model.cp={model.cp}, model.ep={model.ep}."
    )


def _validate_lr_rules(model: ModelConfig, train: TrainConfig) -> None:
    scales = train.optimizer.layer_lr_overrides
    if not scales:
        return
    # The same lightweight helper generates the shipped recipe's ordered
    # patterns. A frozen router changes the loop pattern even without a gate rule.
    allowed = {
        tuple(
            inkling2_loop_settings(
                "Mini", loop_lr_multiplier=loop, router_lr_multiplier=router, freeze_router=model.freeze_router
            ).layer_lr_overrides
            or {}
        )
        for loop in (None, 1.0)
        for router in ((None,) if model.freeze_router else (None, 1.0))
    }
    if tuple(scales) not in allowed or not all(math.isfinite(scale) and scale > 0 for scale in scales.values()):
        raise ValueError(
            f"{_PROFILE}. Omit train.optimizer.layer_lr_overrides or use "
            "inkling2_loop_settings('Mini', ...).layer_lr_overrides "
            "using positive finite multipliers and the model.freeze_router setting."
        )


def validate_mini_grain(model: ModelConfig, train: TrainConfig) -> None:
    """Check the common pretrain/SFT envelope. The loader verifies streams and the actual model spec."""
    if model.family != "inkling2_loop" or not train.uses_grain:
        return
    if model.name != "inkling2_loop/Mini":
        raise ValueError(f"{_PROFILE}. Set model.name='inkling2_loop/Mini'.")
    if (model.dtype, model.param_dtype) != ("bf16", "fp32"):
        raise ValueError(f"{_PROFILE}. Set model.dtype='bf16' and model.param_dtype='fp32'.")
    if (model.attn_backend, model.attn_mask_type, model.ac_mode) != ("flex", "block_causal", "full"):
        raise ValueError(
            f"{_PROFILE}. Set model.attn_backend='flex', model.attn_mask_type='block_causal' and model.ac_mode='full'."
        )
    if model.compile or model.lora_rank or model.moe_top_k is not None:
        raise ValueError(f"{_PROFILE}. Set model.compile=False and omit model.lora_rank and model.moe_top_k.")
    if train.torchtitan_overrides or train.use_torchtitan_npu:
        raise ValueError(f"{_PROFILE}. Omit train.torchtitan_overrides and set train.use_torchtitan_npu=False.")
    if train.optimizer.name not in ("AdamW", "DistMuon"):
        raise ValueError(f"{_PROFILE}. Use train.optimizer.name='AdamW' or the DistMuon SFT profile.")
    if train.optimizer.state_dtype != "bf16":
        raise ValueError(f"{_PROFILE}. Set train.optimizer.state_dtype='bf16'.")
    if (
        not train.chunked_loss
        or train.loss_num_chunks <= 0
        or train.seq_len * train.local_batch_size % train.loss_num_chunks
    ):
        raise ValueError(
            f"{_PROFILE}. Set train.chunked_loss=True and choose a positive train.loss_num_chunks "
            "that divides train.seq_len * train.local_batch_size."
        )
    if (
        train.seq_len <= 0
        or train.local_batch_size <= 0
        or (train.global_batch_size != -1 and train.global_batch_size <= 0)
    ):
        raise ValueError(
            f"{_PROFILE}. Set positive train.seq_len and train.local_batch_size. "
            "Choose train.global_batch_size=-1 or a positive row count."
        )
    if train.grain_phased or train.val_streams or train.moe_bias_schedule:
        raise ValueError(f"{_PROFILE}. Omit train.val_streams and train.moe_bias_schedule.")
    if train.freeze_params is not None and train.freeze_params != ["vision_encoder"]:
        raise ValueError(f"{_PROFILE}. Omit train.freeze_params or set train.freeze_params=['vision_encoder'].")
    _validate_lr_rules(model, train)

    policy = train.grain_budget_policy, train.grain_end_policy
    if train.optimizer.name == "DistMuon":
        if train.optimizer.dist_muon_compile_ns is None or not train.freeze_params:
            raise ValueError(f"{_DIST}. Set train.optimizer.dist_muon_compile_ns and freeze the vision encoder.")
        if policy != _CUMULATIVE or not model.freeze_expert_bias:
            raise ValueError(
                f"{_DIST}. Set train.grain_budget_policy='cumulative', train.grain_end_policy='infinite' "
                "and model.freeze_expert_bias=True."
            )
        if train.seq_len not in (512, 1024) or (
            train.local_batch_size,
            train.global_batch_size,
            train.loss_num_chunks,
        ) != (1, 8, 8):
            raise ValueError(
                f"{_DIST}. Use train.seq_len=512 or 1024, train.local_batch_size=1, "
                "train.global_batch_size=8 and train.loss_num_chunks=8."
            )
        if not train.deterministic_training or train.shuffle or train.num_workers != 0:
            raise ValueError(
                f"{_DIST}. Set train.deterministic_training=True, train.shuffle=False and train.num_workers=0."
            )
    elif policy not in (_EXACT, _CUMULATIVE):
        raise ValueError(
            f"{_PROFILE}. Set train.grain_budget_policy='exact' with train.grain_end_policy='strict' "
            "or use 'cumulative' with 'infinite' for SFT."
        )
    elif not model.freeze_expert_bias and (
        policy == _CUMULATIVE
        or train.freeze_params
        or train.vision_training is not None
        or train.grain_trim_alignment is not None
    ):
        raise ValueError(f"{_PROFILE}. This configuration requires message SFT. Set model.freeze_expert_bias=True.")
