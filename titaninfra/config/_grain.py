"""Grain checks that need neither a materialized model nor a dataset."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from ._decoder import ExpertLayout, dense_gqa_decoder, grain_expert_layout
from ._dist_muon import resolve_dist_muon
from ._grain_inputs import grain_inputs, validate_grain_inputs
from ._inkling2 import MINI_MAX_CONTEXT
from ._pipeline import training_mesh, validate_grain_parallelism
from .inkling2 import inkling2_loop_settings

if TYPE_CHECKING:
    from ._decoder import DistMuonLayout
    from ._grain_inputs import GrainInputs
    from .data import StreamConfig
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


def supports_grain_adamw_freeze(model: ModelConfig | None, train: TrainConfig) -> bool:
    """Bind freeze rules to the complete decoder before DP or expert sharding."""
    return bool(getattr(train, "freeze_params", None)) and _supports_grain_adamw_groups(model, train)


def _supports_grain_adamw_groups(model: ModelConfig | None, train: TrainConfig) -> bool:
    """Native first-match groups can be built on the intact trainable decoder."""
    if not (
        model is not None and getattr(model, "family", None)
        and getattr(train, "uses_grain", False)
        and (model.tp, model.pp, model.cp) == (1, 1, 1) and train.optimizer.name == "AdamW"
        and not (model.lora or train.mtp or train.grain_phased or train.vision_training)
        and not (train.use_torchtitan_npu or train.torchtitan_overrides)
    ):
        return False
    if dense_gqa_decoder(model):
        return model.ep == 1

    from ._execution import supports_grain_aux

    # Native router grouping can coexist with disabled auxiliary loss.
    # The transformed decoder still has to pass verify_grain_aux before data opens.
    return (
        bool(train.freeze_params) and supports_grain_aux(model) and grain_inputs(model).vision is None
        and not (model.freeze_router or model.moe_aux_loss_coeff or model.compile)
        and (model.attn_backend, model.attn_mask_type) == ("flex", "block_causal")
        and model.ep_backend in ("standard", "deepep")
    )


def validate_grain_decoder(
    model: ModelConfig, train: TrainConfig, *, dp_shard: int | None = None, world_size: int | None = None,
    streams: list[StreamConfig] | None = None,
) -> Literal[
    "mini", "kimi_vl", "builtin_mtp", "ascend", "dense", "phased", "cp_moe", "dp2", "dp8",
    "v4_hybrid", "sequence_aux", "mla_kda", "moe_records", "standard_ep", "parallel_moe", "hybrid_vision",
]:
    """Check the ordinary Grain loader's static envelope before reading any streams."""
    inputs = validate_grain_inputs(model, train, streams)
    dist_muon = None
    if train.optimizer.name == "DistMuon":
        if not train.uses_grain:
            raise ValueError("DistMuon Grain requires train.data_loading='streaming'")
        if world_size is not None:
            dp_shard = training_mesh(model, world_size)["dp_shard"]
        dist_muon = resolve_dist_muon(train, model, dp_shard=dp_shard)
        if not inputs.supports_matrices(dist_muon.layout):
            raise ValueError("DistMuon Grain requires an independently supported native input adapter")
        if dist_muon.layout == "loop":
            _validate_mini_grain(model, train)
            if streams is not None:
                if len(streams) != 1:
                    raise ValueError("DistMuon Grain requires one native stream")
                _validate_dist_muon_stream(inputs, dist_muon.layout, train, streams[0])
            return "mini"
    elif inputs.vision == "loop":
        validate_mini_grain(model, train)
        return "mini"
    validate_grain_parallelism(model, train)
    kimi_adamw = inputs.vision == "kimi_vl" and train.optimizer.name == "AdamW"
    if train.optimizer.layer_lr_overrides and not kimi_adamw and not _supports_grain_adamw_groups(model, train):
        raise ValueError(
            "Grain does not support layer_lr_overrides for this optimizer and decoder layout. "
            "Check the parameter groups and parallel layout or omit train.optimizer.layer_lr_overrides."
        )
    if train.grain_trim_alignment is not None:
        raise ValueError("train.grain_trim_alignment requires Mini Grain SFT. Omit it for this model.")
    if train.vision_training is not None:
        raise ValueError(f"train.vision_training has no Grain vision SFT adapter for model.name={model.name!r}.")
    if dist_muon is not None and dist_muon.layout == "mla_kda":
        if (
            (model.attn_backend, model.attn_mask_type) != ("varlen", "block_causal")
            or not _default_experts(model) or model.freeze_router or model.lora
            or train.moe_bias_schedule or train.val_streams
            or (train.grain_budget_policy, train.grain_end_policy) != _EXACT
        ):
            raise ValueError(
                "MLA/KDA Grain requires block-causal varlen, native experts and exact/strict text budgets "
                "without LoRA, validation or calibration"
            )
        return "mla_kda"
    if kimi_adamw:
        if model.lora is not None:
            from .lora import validate_lora_checkpoint

            # The adapter view needs one owner for each grouped projection
            # and a separate, immutable base. EP-sharded adapters, compiled
            # wrappers and additional ownership rules need independent DCP checks.
            validate_lora_checkpoint(train)
            if (
                model.ep != 1 or model.ep_backend != "standard" or model.compile
                or model.attn_mask_type != "block_causal" or train.freeze_params
                or train.optimizer.layer_lr_overrides or train.val_streams
            ):
                raise ValueError(
                    "Grain LoRA on the vision decoder requires eager block-causal Flex, standard EP=1 "
                    "and the adapter's own trainable modules without extra freeze rules, layer rates or validation."
                )
        if (
            not train.uses_grain or train.torchtitan_overrides or train.use_torchtitan_npu
            or train.grain_phased or train.mtp is not None
            or train.freeze_params not in (None, ["vision_encoder"])
            or (train.freeze_params and (train.val_streams or train.optimizer.layer_lr_overrides))
            or (model.tp, model.pp, model.cp) != (1, 1, 1)
            or model.ep_backend not in ("standard", "deepep")
            or model.attn_backend != "flex"
            or (model.attn_mask_type == "causal" and (train.shuffle or train.val_streams))
            or model.moe_top_k is not None or model.moe_aux_loss_coeff is not None
            or model.moe_load_balance_coeff is not None or model.freeze_router
        ):
            raise ValueError(
                "Kimi-VL AdamW Grain requires Flex (causal only for sequential local hard_truncate text "
                "without validation), standard EP or DeepEP, TP=PP=CP=1, the native router "
                "and ordinary GPU training without overrides, calibration or MTP. Only the vision encoder "
                "can be frozen, without validation or layer LR overrides."
            )
        return "kimi_vl"
    from ._execution import supports_grain_aux, validate_grain_aux

    layout = grain_expert_layout(model)
    if layout is not None and layout.adapter == "parallel_moe":
        if dp_shard is None:
            dp_shard = training_mesh(model, world_size)["dp_shard"] if world_size else model.dp_shard
        _validate_parallel_moe(model, train, dp_shard, streams)
        return "parallel_moe"

    if model.moe_aux_loss_coeff or (
        train.mtp is None and train.optimizer.name in ("AdamW", "MuonAdamW") and supports_grain_aux(model)
    ):
        validate_grain_aux(model, train)
        return "sequence_aux"
    if train.mtp is not None and not train.mtp.detached:
        from .mtp import validate_mtp

        validate_mtp(model, train, train.mtp)
        if (
            not train.uses_grain or train.grain_phased or train.torchtitan_overrides or train.use_torchtitan_npu
            or train.optimizer.name != "AdamW" or model.attn_backend != "flex" or model.lora
        ):
            raise ValueError("Grain built-in mtp requires ordinary Flex and AdamW training without LoRA or overrides")
        return "builtin_mtp"
    if inputs.vision == "qwen3_5":
        from ._decoder import decoder_shape

        # These models interleave gated delta and full attention. The
        # transformed decoder must prove both use document-local positions.
        shape = decoder_shape(model)
        if (
            shape is None or not shape.top_k or shape.experts % model.ep
            or not train.uses_grain or train.optimizer.name != "AdamW"
            or (model.cp, model.pp, model.tp) != (1, 1, 1)
            or (model.attn_backend, model.attn_mask_type) != ("flex", "block_causal")
            or model.ep_backend not in ("standard", "deepep") or not _default_experts(model)
            or model.compile or model.lora or model.freeze_router or train.freeze_params
            or train.mtp or train.grain_phased or train.torchtitan_overrides or train.use_torchtitan_npu
        ):
            raise ValueError("Grain hybrid vision requires routed block-causal Flex, eager AdamW and TP=CP=PP=1")
        if streams is not None:
            for stream in streams:
                inputs.validate(stream, native_local=True)
                if stream.resolution_policy is not None and stream.pack_strategy.value != "full_sample":
                    raise ValueError("Grain hybrid vision requires full_sample for whole image spans")
        return "hybrid_vision"
    if dist_muon is not None and dist_muon.layout == "v4_hybrid":
        if (
            (model.attn_backend, model.attn_mask_type) != ("flex", "block_causal")
            or not _default_experts(model) or model.freeze_router or train.val_streams or train.moe_bias_schedule
            or not train.exact_grain_loop
            or train.global_batch_size != 2 * train.local_batch_size
        ):
            raise ValueError(
                "V4 hybrid DistMuon requires block-causal Flex, native experts, exact infinite text on DP2, "
                "one microbatch per rank and no validation or calibration"
            )
        return "v4_hybrid"
    if dist_muon is not None and dist_muon.layout == "kimi_vl":
        if (
            not train.uses_grain or train.torchtitan_overrides or train.use_torchtitan_npu
            or train.grain_phased or train.val_streams or train.mtp is not None
            or model.attn_mask_type != "block_causal" or not model.freeze_expert_bias
            or model.moe_top_k is not None or model.moe_aux_loss_coeff is not None
            or model.moe_load_balance_coeff is not None or model.freeze_router
        ):
            raise ValueError(
                "Kimi-VL DistMuon Grain requires block-causal Flex, the native router, freeze_expert_bias=True "
                "and ordinary GPU training without overrides, calibration, MTP or validation streams."
            )
        return "kimi_vl"
    if model.family == "kimi_k2_7" or train.torchtitan_overrides:
        if model.name != "kimi_k2_7/debugmodel" or not train.ascend_smoke:
            raise ValueError(
                f"Grain has no native input adapter for model.name={model.name!r} with this execution profile."
            )
    elif dense_gqa_decoder(model) and (model.attn_backend == "varlen" or model.family == "llama3"):
        if (
            model.lora is not None or train.optimizer.name != "AdamW"
            or train.grain_phased or (train.freeze_params and not supports_grain_adamw_freeze(model, train))
            or model.cp != 1 or model.ep != 1
            or model.attn_mask_type != "block_causal"
        ):
            raise ValueError(
                "Grain Llama3 and dense varlen require block_causal attention with CP=EP=1, "
                "AdamW without LoRA or calibration"
            )
        return "dense"
    elif model.family not in ("qwen3", "qwen2_5", "gpt_oss"):
        raise ValueError(f"Grain does not support model.name={model.name!r}.")
    elif model.attn_backend != "flex":
        raise ValueError("Grain requires model.attn_backend='flex' for this decoder.")
    elif train.freeze_params and not supports_grain_adamw_freeze(model, train):
        raise ValueError(
            "train.freeze_params requires a Grain vision encoder or an unpartitioned dense AdamW decoder. "
            f"Check the layout for model.name={model.name!r} or omit train.freeze_params."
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
            and not (model.compile or model.lora)
            and _default_experts(model)
        ):
            raise ValueError("unsupported Ascend Grain smoke configuration. Use DP2 and block-causal Flex.")
        return "ascend"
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
            and model.lora is None
            and _default_experts(model)
        ):
            raise ValueError(
                "unsupported two-phase Grain layout. Use Qwen3-30B DP8 DeepEP8 with 100 calibration steps."
            )
        return "phased"
    if model.cp != 1:
        return _cp_layout(model, train, dp_shard, layout)
    profile = _moe_text_layout(model, train, dp_shard, layout)
    if profile == "dp8" and streams is not None and (
        not streams or any(s.remote is not None or not s.add_bos_eos for s in streams)
    ):
        raise ValueError(
            f"unsupported Grain EP{model.ep} text layout. DP8 infinite requires local streams with "
            "add_bos_eos=True."
        )
    if profile in ("dp2", "dp8") and streams is not None:
        from .data import grain_full_row_layout

        if not grain_full_row_layout(streams, train.grain_end_policy, train.grain_budget_policy):
            raise ValueError("Grain MoE requires a supported DP2 or DeepEP DP8 exact infinite text layout")
    if profile == "standard_ep" and streams is not None:
        inputs.validate(_local_text_stream(train, streams), native_local=True)
    if profile == "moe_records" and streams is not None:
        from .data import is_repeating_record_stream

        if len(streams) != 1 or streams[0].data_type != "messages" or not is_repeating_record_stream(streams[0]):
            raise ValueError("Grain causal MoE training requires one no_pack message stream without media or quotas")
    return profile


def _local_text_stream(train: TrainConfig, streams: list[StreamConfig]) -> StreamConfig:
    from .data import grain_full_row_layout

    if len(streams) != 1:
        raise ValueError("Grain standard EP requires one local text stream")
    stream = streams[0]
    if (
        not grain_full_row_layout(streams, train.grain_end_policy, train.grain_budget_policy)
        or not stream.add_bos_eos or stream.remote is not None or not stream.local
    ):
        raise ValueError("Grain standard EP requires local hard_truncate text with BOS/EOS and no finite quotas")
    return stream


def _validate_parallel_moe(
    model: ModelConfig, train: TrainConfig, dp_shard: int, streams: list[StreamConfig] | None,
) -> None:
    """Keep the original HSDP and standard EP controls on full-world text rows."""
    world = dp_shard * model.dp_replicate
    hsdp = (model.dp_replicate, model.ep) == (2, 1) and dp_shard in (2, 4)
    ep = (model.dp_replicate, model.ep) == (1, 2) and dp_shard in (2, 4, 8)
    if not (
        train.uses_grain and (model.tp, model.cp, model.pp) == (1, 1, 1) and (hsdp or ep)
        and (model.ep_backend, model.attn_backend, model.attn_mask_type) == ("standard", "flex", "block_causal")
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "fp32", "selective")
        and _default_experts(model) and not (model.compile or model.lora or model.freeze_router)
        and train.optimizer.name == "AdamW"
        and train.exact_grain_loop
        and train.local_batch_size == 1 and train.global_batch_size == world
        and not (train.val_streams or train.freeze_params or train.mtp or train.chunked_loss)
        and not (train.moe_bias_schedule or train.torchtitan_overrides or train.use_torchtitan_npu)
    ):
        raise ValueError(
            "Grain parallel dense and routed branches require HSDP with two replicas or standard EP2, "
            "eager block-causal Flex, selective AC, AdamW and one exact infinite text row per rank"
        )
    if streams is not None:
        stream = _local_text_stream(train, streams)
        if stream.tokenizer_name != "qwen3" or stream.family not in (None, "qwen3"):
            raise ValueError("Grain parallel MoE requires the Qwen3 scratch tokenizer")


def _moe_text_layout(
    model: ModelConfig, train: TrainConfig, dp_shard: int, layout: ExpertLayout | None
) -> Literal["dp2", "dp8", "moe_records", "standard_ep"]:
    gpt = model.family == "gpt_oss"
    optimizer = train.optimizer
    # The generic DistMuon path reached here after full-matrix
    # validation. Preserve historical BlockMuon admission separately.
    dp2_muon = optimizer.name == "DistMuon" or (
        optimizer.name == "MuonAdamW" and not optimizer.muon_gather_mode
    )
    if gpt and model.ep > 1:
        if not (
            layout is not None and layout.adapter == "gpt_oss"
            and model.ep == dp_shard and dp_shard in (2, 4, 8) and model.dp_replicate == 1
            and (model.pp, model.tp, model.cp) == (1, 1, 1)
            and (model.ep_backend, model.attn_backend, model.attn_mask_type) == ("standard", "flex", "block_causal")
            and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "fp32", "selective")
            and (train.seq_len, train.local_batch_size, train.global_batch_size) == (2048, 1, dp_shard)
            and optimizer.name == "AdamW" and _default_experts(model)
            and train.exact_grain_loop
            and not (train.val_streams or model.compile or train.chunked_loss or train.moe_bias_schedule or model.lora)
        ):
            raise ValueError(
                "GPT-OSS Grain EP requires 20b with standard EP equal to DP (2, 4 or 8), "
                "FP32 weights, selective AC, AdamW and one 2048-token exact infinite row per rank."
            )
        return "standard_ep"
    if gpt and not (
        layout is not None
        and layout.adapter == "gpt_oss"
        and dp_shard == 2
        and (model.ep, model.cp) == (1, 1)
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "bf16", "full")
        and train.seq_len == 4096
        and train.local_batch_size == 1
        and dp2_muon
        and not optimizer.muon_include_router
        and not train.grain_phased
    ):
        raise ValueError(
            f"unsupported GPT-OSS Grain MoE layout for model.dp_shard={dp_shard}. "
            "Use gpt_oss/20b_titaninfra, EP1 CP1, BF16 weights, full AC, "
            "train.seq_len=4096, train.local_batch_size=1, DP2, text DistMuon or MuonAdamW with "
            "train.optimizer.muon_gather_mode=False and train.optimizer.muon_include_router=False."
        )
    dp8 = model.ep == 8 or (model.ep == 1 and dp_shard == 8)
    causal = dp8 and model.attn_mask_type == "causal"
    if (
        causal and layout is not None and layout.adapter == "qwen3"
        and (model.ep, model.ep_backend, dp_shard, model.dp_replicate) == (8, "deepep", 8, 1)
        and (model.dtype, model.param_dtype) == ("bf16", "fp32")
        and model.ac_mode in ("none", "selective")
        and optimizer.name == "AdamW" and _default_experts(model)
        and (train.grain_budget_policy, train.grain_end_policy) == _CUMULATIVE
        and "steps" in train.model_fields_set and train.global_batch_size > 0
        and not (train.val_streams or model.compile or train.chunked_loss or train.moe_bias_schedule or model.lora)
    ):
        # Each record is an independent attention row. No stream concatenation
        # or full-row assumptions are needed for these causal inputs.
        from titaninfra.planning.inputs import validate_record_geometry

        validate_record_geometry(
            train.global_batch_size, dp=dp_shard, local_batch_size=train.local_batch_size, repeating=True
        )
        return "moe_records"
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
        and train.exact_grain_loop
        and not (train.val_streams or model.compile or train.chunked_loss or train.moe_bias_schedule)
        and model.lora is None
        and _default_experts(model)
        and (
            dp8
            or (
                dp_shard == 2
                and (
                    model.ep == 1 or (model.ep == 2 and model.ep_backend == "standard" and train.local_batch_size == 1)
                )
                and dp2_muon
                and train.global_batch_size == 2 * train.local_batch_size
            )
        )
    ):
        raise ValueError(
            "Grain MoE requires a supported DP2 or DeepEP DP8 exact infinite text layout. "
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
        and model.lora is None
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
        for router in ((None,) if model.freeze_router or model.lora is not None else (None, 1.0))
    }
    if tuple(scales) not in allowed or not all(math.isfinite(scale) and scale > 0 for scale in scales.values()):
        raise ValueError(
            f"{_PROFILE}. Omit train.optimizer.layer_lr_overrides or use "
            "inkling2_loop_settings('Mini', ...).layer_lr_overrides "
            "using positive finite multipliers and the model.freeze_router setting."
        )


def uses_grain_record_batches(train: TrainConfig, streams: list[StreamConfig]) -> bool:
    from .data import is_finite_record_stream, is_repeating_record_stream

    return (
        train.uses_grain and train.grain_budget_policy == "cumulative" and len(streams) == 1
        and (
            is_finite_record_stream(streams[0])
            or (train.grain_end_policy == "infinite" and is_repeating_record_stream(streams[0]))
        )
    )


def validate_grain_record_batch(
    model: ModelConfig, train: TrainConfig, streams: list[StreamConfig], *, dp: int
) -> None:
    """Validate ordered record batches against the resolved data-parallel size before reading data."""
    if not uses_grain_record_batches(train, streams):
        return
    from titaninfra.planning.inputs import validate_record_geometry

    if model.pp != 1:
        raise ValueError(f"cumulative no_pack requires PP=1 for record global_batch_size (got PP={model.pp})")
    validate_record_geometry(
        train.global_batch_size, dp=dp, local_batch_size=train.local_batch_size,
        repeating=train.grain_end_policy == "infinite",
    )


def validate_dist_muon_stream(model: ModelConfig, train: TrainConfig, stream: StreamConfig) -> None:
    """Keep tokenizer, packing and exposure semantics identical at loader and optimizer binding."""
    inputs = grain_inputs(model)
    layout = resolve_dist_muon(train, model).layout
    if not train.uses_grain or not inputs.supports_matrices(layout):
        raise ValueError("DistMuon Grain requires an input adapter for the resolved matrix layout")
    _validate_dist_muon_stream(inputs, layout, train, stream)


def _validate_dist_muon_stream(
    inputs: GrainInputs, layout: DistMuonLayout, train: TrainConfig, stream: StreamConfig,
) -> None:
    from titaninfra.data.message_family import THINKING_2506

    from .data import PackStrategy, grain_full_row_layout, is_finite_record_stream

    inputs.validate(stream, native_local=True)
    if stream.proportion not in (None, 1):
        raise ValueError(f"DistMuon Grain requires one local {inputs.family} stream and its native tokenizer")
    policy = train.grain_budget_policy, train.grain_end_policy
    quota = stream.choose is not None or stream.repeat is not None
    if layout == "mla_kda" and stream.data_type != "text":
        raise ValueError("MLA/KDA Grain requires a native text stream")
    if layout == "v4_hybrid":
        if (
            not train.exact_grain_loop or not stream.add_bos_eos
            or not grain_full_row_layout([stream], train.grain_end_policy, train.grain_budget_policy)
        ):
            raise ValueError("V4 hybrid DistMuon requires exact infinite hard_truncate text with BOS/EOS")
        return
    records = layout == "loop" and is_finite_record_stream(stream)
    if stream.data_type == "text":
        if (
            policy != _EXACT or quota or not stream.add_bos_eos or stream.resolution_policy is not None
            or stream.pack_strategy != PackStrategy.HARD_TRUNCATE or stream.family == THINKING_2506
        ):
            raise ValueError("DistMuon Grain text requires exact/strict hard_truncate with BOS/EOS and fixed steps")
        return
    if (
        stream.data_type != "messages" or stream.add_bos_eos
        or (not records and stream.pack_strategy != PackStrategy.FULL_SAMPLE)
        or stream.resolution_policy not in (None, inputs.native_resolution())
        or policy != (("cumulative", "strict") if quota else _CUMULATIVE)
    ):
        raise ValueError(
            "DistMuon Grain SFT requires cumulative full_sample, native image resolution and "
            "strict finite quotas or infinite fixed steps. Only the Loop record profile also permits finite no_pack."
        )


def validate_mini_grain(model: ModelConfig, train: TrainConfig) -> None:
    """Check the common pretrain/SFT envelope. The loader verifies streams and the actual model spec."""
    if not train.uses_grain:
        return
    if train.optimizer.name == "DistMuon":
        if resolve_dist_muon(train, model).layout != "loop":
            raise ValueError(f"{_DIST}. A Loop matrix layout is required.")
    elif grain_inputs(model).vision != "loop":
        return
    elif grain_inputs(model).loop_shape is None:
        raise ValueError(f"{_PROFILE}. Set model.name='inkling2_loop/Mini'.")
    _validate_mini_grain(model, train)


def _validate_mini_grain(model: ModelConfig, train: TrainConfig) -> None:
    if (model.dtype, model.param_dtype) != ("bf16", "fp32"):
        raise ValueError(f"{_PROFILE}. Set model.dtype='bf16' and model.param_dtype='fp32'.")
    if (model.attn_backend, model.attn_mask_type, model.ac_mode) != ("flex", "block_causal", "full"):
        raise ValueError(
            f"{_PROFILE}. Set model.attn_backend='flex', model.attn_mask_type='block_causal' and model.ac_mode='full'."
        )
    if model.moe_top_k is not None:
        raise ValueError(f"{_PROFILE}. Omit model.moe_top_k to use the native router.")
    if train.seq_len > MINI_MAX_CONTEXT:
        raise ValueError(f"{_PROFILE}. Set train.seq_len <= {MINI_MAX_CONTEXT}.")
    if train.torchtitan_overrides or train.use_torchtitan_npu:
        raise ValueError(f"{_PROFILE}. Omit train.torchtitan_overrides and set train.use_torchtitan_npu=False.")
    if train.optimizer.name not in ("AdamW", "DistMuon"):
        raise ValueError(f"{_PROFILE}. Use train.optimizer.name='AdamW' or the DistMuon SFT profile.")
    if train.optimizer.state_dtype != "bf16":
        raise ValueError(f"{_PROFILE}. Set train.optimizer.state_dtype='bf16'.")
    # TrainConfig validates row dimensions and divisibility by loss_num_chunks.
    if not train.chunked_loss:
        raise ValueError(f"{_PROFILE}. Set train.chunked_loss=True.")
    if train.grain_phased or train.val_streams or train.moe_bias_schedule:
        raise ValueError(f"{_PROFILE}. Omit train.val_streams and train.moe_bias_schedule.")
    if train.freeze_params is not None and train.freeze_params != ["vision_encoder"]:
        raise ValueError(f"{_PROFILE}. Omit train.freeze_params or set train.freeze_params=['vision_encoder'].")
    _validate_lr_rules(model, train)

    policy = train.grain_budget_policy, train.grain_end_policy
    if model.lora is not None:
        # The adapter transform owns all base freezes. A second freeze group
        # or a token budget that changes the update boundaries cannot replay
        # the finite supervised control.
        if (
            train.optimizer.name != "AdamW" or model.lora.trainable_modules
            or train.freeze_params or train.vision_training is not None or train.mtp is not None
            or not model.freeze_expert_bias
            or policy != ("cumulative", "strict") or "steps" in train.model_fields_set
        ):
            raise ValueError(
                f"{_PROFILE}. Grain LoRA requires adapter-only AdamW, frozen expert bias and finite "
                "cumulative/strict SFT without separate freeze rules or MTP. Only loop LR scaling is supported."
            )
        return
    if train.optimizer.name == "DistMuon":
        # The optimizer checks full-matrix ownership. Grain checks the record
        # geometry once the stream and actual DP size are known.
        if not model.freeze_expert_bias:
            raise ValueError(f"{_DIST}. Set model.freeze_expert_bias=True.")
        if policy not in (_EXACT, _CUMULATIVE, ("cumulative", "strict")):
            raise ValueError(
                f"{_DIST}. Use exact/strict for text, cumulative/infinite for fixed-step SFT "
                "or cumulative/strict for finite message quotas."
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
