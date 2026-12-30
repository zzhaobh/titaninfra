"""Bind ordinary offline training and validation to the native Grain inputs."""

import json
import logging
import math
import os
from collections.abc import Callable
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torchtitan.components.validator import Validator

from titaninfra.config._decoder import decoder_shape, grain_expert_layout
from titaninfra.config._grain import validate_dist_muon_stream, validate_grain_decoder
from titaninfra.config._grain_inputs import grain_inputs
from titaninfra.config.data import check_grain_mix_cursor, saved_packed_trace, saved_preload_v2
from titaninfra.config.schedule import resolve_schedule
from titaninfra.config.train import resolve_prefetch_depth, resolve_warmup_steps
from titaninfra.data.grain_layout import loss_by_dp, pipeline_groups
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_prefetch import GrainStepPipeline
from titaninfra.data.grain_processors import Processor, bind_bundle, processor_for, tokenizer_assets
from titaninfra.data.grain_processors import Text as Text
from titaninfra.data.grain_processors import _Qwen3EosOnly as _Qwen3EosOnly
from titaninfra.data.grain_workers import run_local as local
from titaninfra.engine._pretrain_helpers import _loss_vocab_size, apply_calibration_schedule
from titaninfra.engine.train_step import OfflineTrainer, TrainingEngine
from titaninfra.planning.inputs import resolve_grain_isolation, saved_group_layout, validate_grain_visibility
from titaninfra.planning.recovery import check_grain_policy, checkpoint_rollover
from titaninfra.profiling import grain_nsys
from titaninfra.utils.distributed import worker_world_size

if TYPE_CHECKING:
    from torchtitan.models.common.moe import MoE

    from titaninfra.config import TrainConfig
    from titaninfra.config._decoder import ExpertLayout
    from titaninfra.config._execution import Execution
    from titaninfra.data.grain_loader import Update


def _moe_sft_stream(model, train, stream):
    if model.cp == 2:
        return stream.repeat == 2
    fixed = train.grain_end_policy == "infinite"
    return (
        stream.repeat == (None if fixed else 3)
        and (not fixed or (stream.proportion is not None and stream.choose is None))
        and not stream.add_bos_eos
        and stream.sft_mask_mode == "auto"
        and stream.message_mask is None
        and stream.thinking_scale is None
    )


def resume_options(data, train):
    check_grain_policy({"grain_end_policy": getattr(train, "grain_end_policy", None)})
    if data:
        if "main" in data or "calibration" in data:
            check_grain_policy(data)
            if "main" not in data or "calibration" not in data:
                raise ValueError("Grain checkpoint phase layout mismatch")
            checkpoint_rollover(data["calibration"])
        rollover = checkpoint_rollover(data.get("main", data))
    check_grain_mix_cursor(train, data.get("main", data).get("mix_unit") if data else None)
    if not data:
        return {}
    if ("main" in data) != train.grain_phased:
        raise ValueError("Grain checkpoint phase layout mismatch")
    current = data.get("main", data)
    # Keep the saved selector separate from the recipe. Legacy cursors omit
    # both fields for row sampling, and some explicitly saved loss_tokens.
    saved_mix_unit = current.get("mix_unit", "row")
    if saved_mix_unit not in ("row", "input_tokens", "loss_tokens"):
        raise ValueError("invalid Grain checkpoint mix_unit")
    if saved_mix_unit != current["planner"].get("mix_unit", "row"):
        raise ValueError("Grain cursor and planner mix_unit disagree")
    if train.mix_unit is not None and train.mix_unit != saved_mix_unit:
        raise ValueError(
            f"train.mix_unit={train.mix_unit!r} conflicts with saved mix_unit={saved_mix_unit!r}. "
            "Start with a fresh cursor to switch units."
        )
    options = dict(
        saved_target=current["planner"]["target"],
        saved_mix_unit=saved_mix_unit,
        saved_pad=current["pad"],
        saved_weighted=current["weighted"],
        saved_streams=current["streams"],
    )
    if current.get("mode") == "infinite":
        # Bind the historical key before DCP compares it to the live loader.
        options["saved_rollover"] = rollover
    if saved_preload_v2(current, current["planner"]):
        if train.grain_phased:
            raise ValueError("Grain preload_v2 rejects a calibration phase")
        options["preload_v2"] = True
    if "finite_budget" in current:
        options["saved_full_row_tail"] = current["planner"].get("full_row_tail", False)
    if (
        (current.get("mode") == "infinite" or "finite_budget" in current)
        and current.get("budget_policy") == "cumulative"
        and "record_batch_size" not in current
    ):
        options["saved_group_layout"] = saved_group_layout(current["planner"])
    if (trace := saved_packed_trace(current)) is not None:
        if train.grain_phased or train.local_batch_size != 1 or train.shuffle:
            raise ValueError("Grain packed_trace needs the original sequential single-row microbatches")
        if "preload_v2" in options and (
            saved_mix_unit != "row" or len(options["saved_streams"]) < 2
            or current.get("mode") != "strict" or current.get("budget_policy", "exact") != "exact"
            or current["weighted"]
        ):
            raise ValueError("Grain preload_v2 packed_trace requires sequential, unweighted mixed text rows")
        options["packed_trace"] = trace
    return options


def _check_router(path: str, ff: "MoE.Config", count: int, top_k: int) -> None:
    from torchtitan.models.common.moe import BatchWiseLoadBalanceLoss

    routed = ff.routed_experts
    dispatcher = routed.token_dispatcher
    auxiliary = ff.router.aux_loss
    if isinstance(auxiliary, BatchWiseLoadBalanceLoss.Config) and auxiliary.num_experts != count:
        raise ValueError(
            f"Grain {path} expected router.aux_loss.num_experts={count}, "
            f"got {auxiliary.num_experts}."
        )
    for field, actual, expected in (
        ("router.num_experts", ff.router.num_experts, count),
        ("router.gate.out_features", ff.router.gate.out_features, count),
        ("w13.group_size", routed.w13.group_size, count),
        ("w2.group_size", routed.w2.group_size, count),
        ("token_dispatcher.num_experts", dispatcher.num_experts, count),
        ("token_dispatcher.top_k", dispatcher.top_k, top_k),
    ):
        if actual != expected:
            raise ValueError(f"Grain {path} expected {field}={expected}, got {actual}.")


def _verify_grain_experts(layout: "ExpertLayout", layer_count: int, experts: list["MoE.Config"]) -> None:
    layout.verify(layer_count=layer_count, routers=tuple((ff.num_experts, ff.router.top_k) for ff in experts))
    # Transforms can edit individual components after the decoder was constructed.
    for index, ff in enumerate(experts):
        _check_router(f"layers.{index}", ff, layout.experts, layout.top_k)


def _verify_parallel_experts(model, spec) -> None:
    """Check the extra routed branch without treating the dense MLP as the router."""
    from torchtitan.models.common.moe.sharding import routed_expert_weight_placement

    from titaninfra.models.gemma4.model import Gemma4FeedForward, Gemma4Model, Gemma4TransformerBlock
    from titaninfra.models.gemma4.moe import Gemma4MoE

    layout = grain_expert_layout(model)
    if (
        layout is None or not isinstance(spec, Gemma4Model.Config) or not spec.enable_weight_tying
        or getattr(spec, "mtp_layers", None) or getattr(spec, "num_mtp_layers", 0)
        or spec.tok_embeddings.num_embeddings != spec.vocab_size or _loss_vocab_size(spec) != spec.vocab_size
    ):
        raise ValueError("Grain parallel MoE requires a tied decoder with matching input and output dimensions")
    placement = routed_expert_weight_placement(enable_ep=model.ep > 1)
    routers = []
    for index, layer in enumerate(spec.layers):
        if not (
            isinstance(layer, Gemma4TransformerBlock.Config)
            and isinstance(layer.feed_forward, Gemma4FeedForward.Config) and isinstance(layer.moe, Gemma4MoE.Config)
        ):
            raise ValueError(f"Grain layers.{index} requires both dense and routed branches")
        branch = layer.moe
        router, experts = branch.router, branch.routed_experts
        dispatcher = experts.token_dispatcher
        routers.append((branch.num_experts, router.top_k))
        if (
            branch.load_balance_coeff is not None or branch.freeze_expert_bias
            or not (router.num_experts == router.proj.out_features == experts.num_experts
                    == dispatcher.num_experts == branch.num_experts)
            or router.top_k != dispatcher.top_k
            or experts.weight_layouts.sharding_config.state_shardings != dict.fromkeys(("w1", "w2", "w3"), placement)
        ):
            raise ValueError(f"Grain layers.{index}.moe has incompatible routing or expert placement")
    layout.verify(layer_count=len(spec.layers), routers=tuple(routers))


def _verify_hybrid_layers(spec, train) -> None:
    """Verify document boundaries and routed projections for the trunk and any predictors."""
    from torchtitan.models.common.attention import FlexInnerAttention
    from torchtitan.models.common.attention.gdn import GDN
    from torchtitan.models.common.moe import MoE

    from titaninfra.models.qwen3_5.model import GatedDeltaKernel, Qwen35Attention

    tail = spec.layers[-1]
    recurrent = [layer.attention for layer in spec.layers if isinstance(layer.attention, GDN.Config)]
    if (
        not recurrent or not all(isinstance(attn.inner_attention, GatedDeltaKernel.Config) for attn in recurrent)
        or not isinstance(tail.attention, Qwen35Attention.Config)
        or any(not isinstance(head.attention, Qwen35Attention.Config) for head in spec.mtp_layers)
        or any(not isinstance(layer.attention, (GDN.Config, Qwen35Attention.Config)) for layer in spec.layers)
    ):
        raise ValueError("Hybrid Grain requires segmented GDN and full attention at the tail")
    if spec.mtp_layers and (
        train.freeze_params != ["vision_encoder"] or spec.enable_weight_tying != spec.hf_tie_word_embeddings
    ):
        raise ValueError("Hybrid Grain MTP requires a frozen tower and matching HF embedding ownership")
    expected = tail.feed_forward
    for name, layers in (("layers", spec.layers), ("mtp_layers", spec.mtp_layers)):
        for index, layer in enumerate(layers):
            if (
                isinstance(layer.attention, Qwen35Attention.Config)
                and type(layer.attention.inner_attention) is not FlexInnerAttention.Config
            ):
                raise ValueError(f"Hybrid Grain requires Flex full attention at {name}.{index}")
            ff = layer.feed_forward
            if type(ff) is not type(expected):
                raise ValueError(f"Inconsistent hybrid expert layout at {name}.{index}")
            if isinstance(ff, MoE.Config):
                _check_router(f"{name}.{index}", ff, expected.num_experts, expected.router.top_k)


def _verify_builtin_mtp(model, train, spec) -> None:
    from torchtitan.models.common.moe import MoE

    from titaninfra.config.mtp import prediction_depth
    from titaninfra.models._tt_compat import validate_expert_dispatchers

    predictors = getattr(spec, "mtp_layers", None)
    if (
        train.mtp is None or train.mtp.detached
        or (model.tp, model.cp, model.pp, model.ep) != (1, 1, 1, 1)
        or not predictors or not spec.layers
    ):
        raise ValueError("Grain built-in MTP needs text prediction layers and TP=CP=PP=EP=1")
    prediction_depth(spec)
    validate_expert_dispatchers(
        spec, model.ep_backend, ep=model.ep, tp=model.tp, capacity=train.local_batch_size * train.seq_len
    )
    if getattr(spec, "vision_encoder", None) is not None:
        _verify_hybrid_layers(spec, train)
        return
    # The admitted layout copies the transformed final routed
    # block into each predictor, including its expert dimensions.
    tail = spec.layers[-1].feed_forward
    if not isinstance(tail, MoE.Config):
        raise ValueError("Expected a routed final block for DeepSeek prediction layers")
    experts, top_k = tail.num_experts, tail.router.top_k
    if not 0 < top_k <= experts or experts % model.ep:
        raise ValueError("Invalid built-in MTP expert count or routing width")
    routed = False
    for name, layers in (("layers", spec.layers), ("mtp_layers", predictors)):
        for index, layer in enumerate(layers):
            path, ff = f"{name}.{index}", layer.feed_forward
            if not isinstance(ff, MoE.Config):
                if routed or not hasattr(ff, "w2"):
                    raise ValueError(f"Expected routed experts at {path}")
                continue
            routed = True
            if (ff.num_experts, ff.router.top_k) != (experts, top_k):
                raise ValueError(f"Inconsistent DeepSeek router at {path}")
            _check_router(path, ff, experts, top_k)


def loaders(
    streams,
    train: "TrainConfig",
    model,
    spec,
    path,
    *,
    saved_target=None,
    saved_full_row_tail=None,
    saved_group_layout=None,
    saved_mix_unit=None,
    saved_rollover=None,
    preload_v2=False,
    packed_trace=None,
    saved_pad=...,
    saved_weighted=...,
    saved_streams=None,
    dump_folder=None,
    distributed=False,
    source=None,
):
    from torchtitan.models.common.moe import BatchWiseLoadBalanceLoss, MoE

    profile = validate_grain_decoder(model, train, world_size=worker_world_size(), streams=streams)
    if getattr(train, "accelerator_graph", None) in ("all_groups", "per_group"):
        from titaninfra.config._execution import validate_grain_graph_streams

        validate_grain_graph_streams(train, streams, profile=profile, weighted=saved_weighted is True)
    if model.pp > 1:
        from titaninfra.config._pipeline import validate_grain_pipeline_streams, validate_pipeline_stages

        validate_pipeline_stages(model, spec)
        validate_grain_pipeline_streams(streams, weighted=saved_weighted is True)
    streams = [bind_bundle(s) for s in streams]
    options = dict(
        saved_target=saved_target,
        saved_pad=saved_pad,
        saved_weighted=saved_weighted,
        saved_streams=saved_streams,
        dump_folder=dump_folder,
    )
    if saved_mix_unit is not None:
        options["saved_mix_unit"] = saved_mix_unit
    if saved_rollover is not None:
        options["saved_rollover"] = saved_rollover
    if saved_full_row_tail is not None:
        options["saved_full_row_tail"] = saved_full_row_tail
    if saved_group_layout is not None:
        options["saved_group_layout"] = saved_group_layout
    if preload_v2:
        options["preload_v2"] = True
    if packed_trace is not None:
        options["packed_trace"] = packed_trace
    if distributed:
        options["distributed"] = True
    trim = train.grain_trim_alignment
    if trim is not None and (
        not streams
        or any(s.data_type != "messages" for s in streams)
        or getattr(spec, "num_mtp_layers", 0)
        or getattr(spec, "mtp_layers", None)
        or train.local_batch_size != 1
        or train.optimizer.name != "AdamW"
        or (Path(path) / "vocab_override.json").exists()
    ):
        raise ValueError("grain_trim_alignment requires ordinary Mini Grain SFT without MTP or vocabulary overrides")

    if profile in ("kimi_vl", "mini", "v4_hybrid", "mla_kda") and train.optimizer.name == "DistMuon":
        from titaninfra.data.grain_bundle import read_manifest

        if len(streams) != 1 or (Path(path) / "vocab_override.json").exists():
            raise ValueError("DistMuon Grain requires one native stream without vocabulary overrides")
        stream = streams[0]
        validate_dist_muon_stream(model, train, stream)
        location = Path(stream.local)
        fmt = read_manifest(location)["format"] if (location / "manifest.json").is_file() else location.suffix[1:]
        if fmt != ("parquet" if stream.data_type == "messages" else "jsonl"):
            raise ValueError("DistMuon Grain requires local Parquet messages or JSONL text")

    if profile == "v4_hybrid":
        from titaninfra.optimizers._dist_muon_v4 import validate_v4_spec

        validate_v4_spec(model, spec)
        if saved_weighted is True:
            raise ValueError("V4 hybrid DistMuon cannot restore a weighted Grain cursor")
        dl, val = data_loaders(streams, train, model, path, spec, **options)
        dl.moe = True
        dl.moe_world_size = 2
        return dl, val
    def check_dispatchers():
        from titaninfra.config._pipeline import routed_tokens_per_rank
        from titaninfra.models._tt_compat import validate_expert_dispatchers

        validate_expert_dispatchers(
            spec,
            model.ep_backend,
            ep=model.ep,
            tp=model.tp,
            capacity=routed_tokens_per_rank(train.local_batch_size * train.seq_len, cp=model.cp, tp=model.tp),
        )

    if profile == "hybrid_vision":
        from titaninfra.models.qwen3_5.model import Qwen35MultimodalModel

        shape = decoder_shape(model)
        if (
            not isinstance(spec, Qwen35MultimodalModel.Config) or spec.mtp_layers
            or shape is None or len(spec.layers) != shape.layers or spec.dim != shape.dim
            or spec.vocab_size != spec.tok_embeddings.num_embeddings or spec.vocab_size != _loss_vocab_size(spec)
            or not all(
                isinstance(ff, MoE.Config) and (ff.num_experts, ff.router.top_k) == (shape.experts, shape.top_k)
                for ff in (layer.feed_forward for layer in spec.layers)
            )
        ):
            raise ValueError("Grain hybrid vision requires the original embeddings, routed layers and vision encoder")
        vision = spec.vision_encoder
        if (vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size) != (16, 2, 2):
            raise ValueError("Grain hybrid vision patch layout does not match the image processor")
        _verify_hybrid_layers(spec, train)
        check_dispatchers()
        return data_loaders(streams, train, model, path, spec, **options)

    if profile == "kimi_vl":
        from titaninfra.models.kimi_k2_7.model import KimiK25Model

        shape = decoder_shape(model)
        if not (
            isinstance(spec, KimiK25Model.Config) and shape is not None and len(spec.layers) == shape.layers
            and spec.max_context_length == train.seq_len
            and spec.vocab_size == spec.tok_embeddings.num_embeddings == _loss_vocab_size(spec) == 163840
            and tuple(spec.vision_encoder.merge_kernel_size) == (2, 2)
            and not isinstance(spec.layers[0].feed_forward, MoE.Config)
            and all(
                isinstance(ff, MoE.Config) and (ff.num_experts, ff.router.top_k) == (shape.experts, shape.top_k)
                and ff.freeze_expert_bias == model.freeze_expert_bias
                for ff in (layer.feed_forward for layer in spec.layers[1:])
            )
        ):
            raise ValueError("expected Kimi-VL-A3B with matching expert bias and native image and token layout")
        check_dispatchers()
        for index, layer in enumerate(spec.layers[1:], 1):
            _check_router(f"layers.{index}.feed_forward", layer.feed_forward, shape.experts, shape.top_k)
        if model.attn_mask_type == "causal":
            if saved_weighted is True:
                raise ValueError("Kimi-VL causal requires unweighted local hard_truncate text")
            # Legacy Flex derives its document mask from position resets.
            # Accept the old spelling without rewriting rows as one document.
            options["_causal_text"] = True
        return data_loaders(streams, train, model, path, spec, **options)

    if profile == "mini":
        from titaninfra.models.inkling2_loop.model import Inkling2Mini
        from titaninfra.models.inkling2_loop.moe import Inkling2RouterGate
        from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel, validate_dist_muon_mesh

        if not isinstance(spec, Inkling2Mini.Config):
            raise ValueError("Grain requires a validated Inkling-2-Mini model spec")
        check_dispatchers()
        inputs = grain_inputs(model)
        shape = inputs.loop_shape
        if inputs.vision != "loop" or shape is None:
            raise ValueError("Grain requires a bound Loop input adapter")
        vision_layout = getattr(getattr(spec, "_owner", None), "vision_parameter_layout", None)
        vision_roots = tuple(vision_layout.roots) if vision_layout is not None else ()
        freeze_scope_ok = train.freeze_params is None or tuple(train.freeze_params) == vision_roots
        full_matrix = (
            train.optimizer.name == "DistMuon"
            and bool(train.freeze_params)
            and freeze_scope_ok
        )
        if full_matrix:
            validate_dist_muon_mesh(model, train)
        else:
            resolve_data_parallel(model)
        if not (
            train.uses_grain
            and freeze_scope_ok
            and (spec.loop.start, spec.loop.end, spec.loop.passes)
            == (shape.loop.start, shape.loop.end, shape.loop.passes)
            and spec.max_context_length == train.seq_len
            and len(spec.layers) == shape.num_layers
            and all(
                isinstance(ff, MoE.Config)
                and (ff.num_experts, ff.router.top_k) == (shape.num_experts, shape.top_k)
                and ff.freeze_expert_bias == model.freeze_expert_bias
                and isinstance(ff.router.gate, Inkling2RouterGate.Config)
                and ff.router.gate.freeze_router == model.freeze_router
                for ff in (layer.feed_forward for layer in spec.layers)
            )
            and streams
        ):
            raise ValueError("unsupported Inkling-2-Mini Grain profile")
        if not full_matrix:
            for stream in streams:
                inputs.validate(stream, native_local=True)
        messages = all(
            stream.data_type == "messages" and stream.pack_strategy.value == "full_sample" and not stream.add_bos_eos
            for stream in streams
        )
        if model.lora is not None and not (
            messages and all(
                (s.choose is not None or s.repeat is not None) and s.resolution_policy is None for s in streams
            )
        ):
            raise ValueError("Loop Grain LoRA requires finite full_sample text conversations with choose or repeat")
        vision_training = getattr(train, "vision_training", None)
        if (train.freeze_params or vision_training is not None) and not messages and not full_matrix:
            raise ValueError("Inkling-2-Mini vision freeze requires a message SFT stream")
        if not full_matrix:
            replicated = model.dp_replicate > 1
            vision_profile = inputs.native_resolution()
            allow_images = not replicated or bool(train.freeze_params) or vision_training is not None
            native_sft = messages and model.freeze_expert_bias and all(
                s.resolution_policy is None or (allow_images and s.resolution_policy == vision_profile)
                for s in streams
            )
            native_text = (train.grain_budget_policy, train.grain_end_policy) == ("exact", "strict") and all(
                s.data_type == "text"
                and s.pack_strategy.value == "hard_truncate"
                and s.add_bos_eos
                and s.resolution_policy is None
                for s in streams
            )
            if not (native_sft or native_text) or (replicated and (Path(path) / "vocab_override.json").exists()):
                raise ValueError("unsupported Inkling-2-Mini Grain SFT profile or stream policy")

        # The generic Grain MoE flag enables policy checks for other families.
        return data_loaders(streams, train, model, path, spec, **options)

    if profile == "mla_kda":
        from titaninfra.models._tt_compat import validate_expert_dispatchers

        if saved_weighted is True or getattr(spec, "vision_encoder", None) is not None:
            raise ValueError("MLA/KDA Grain requires unweighted text without a vision encoder")
        # The optimizer binds the named head blocks on this same model spec.
        # The data path needs the dispatcher capacity, not fixed-row MoE scheduling.
        validate_expert_dispatchers(
            spec, model.ep_backend, ep=model.ep, tp=model.tp, capacity=train.local_batch_size * train.seq_len
        )
        return data_loaders(streams, train, model, path, spec, **options)
    if train.optimizer.name == "DistMuon" and profile not in ("dense", "dp2"):
        raise ValueError("Grain DistMuon requires a validated text or frozen-vision profile")
    if profile == "parallel_moe":
        if source is None or saved_weighted is True:
            raise ValueError("Grain parallel MoE requires unweighted scratch text or its original FULL cursor")
        check_dispatchers()
        _verify_parallel_experts(model, spec)
        dl, val = data_loaders(streams, train, model, path, spec, source=source, **options)
        dl.moe = True
        # Both HSDP replicas and EP peers own independent DP rows.
        dl.moe_world_size = train.global_batch_size
        return dl, val
    if profile == "sequence_aux":
        from titaninfra.monitoring.moe_aux_loss import verify_grain_aux

        verify_grain_aux(model, train, spec, check_router=_check_router)
        return data_loaders(streams, train, model, path, spec, source=source, **options)
    if profile == "builtin_mtp":
        from titaninfra.config.mtp import validate_mtp

        validate_mtp(model, train, train.mtp, streams=streams)
        _verify_builtin_mtp(model, train, spec)
        return data_loaders(streams, train, model, path, spec, **options)
    experts = [layer.feed_forward for layer in spec.layers if isinstance(layer.feed_forward, MoE.Config)]
    if profile == "ascend":
        if not (
            saved_weighted is not True
            and spec.vocab_size == 2048
            and spec.max_context_length == 64
            and not getattr(spec, "num_mtp_layers", 0)
            and len(streams) == 1
            and streams[0].remote is None
            and streams[0].data_type == "text"
            and streams[0].resolution_policy is None
            and streams[0].pack_strategy.value == "hard_truncate"
            and streams[0].proportion == 1
            and not streams[0].add_bos_eos
        ):
            raise ValueError("unsupported Ascend Grain smoke configuration")
        tokenizer = Processor(str(path), True, model.family)()
        if len(tokenizer) != 2048 or type(tokenizer.backend_tokenizer.model).__name__ != "WordLevel":
            raise ValueError("expected a 2048-token WordLevel vocabulary")
        dl, val = data_loaders(streams, train, model, path, spec, **options)
        dl.moe = bool(experts)
        return dl, val
    expects_experts = profile != "dense"
    if bool(experts) != expects_experts:
        raise ValueError(f"Grain {profile} layout expects MoE={expects_experts}, found {len(experts)} MoE layers")
    if profile == "dense" and model.cp == 1:
        from titaninfra.config._regions import dense_inner_attention

        expected = dense_inner_attention(model)
        if model.attn_backend == "varlen" and not spec.layers:
            raise ValueError("Grain attn_backend='varlen' requires a populated decoder spec")
        for index, layer in enumerate(spec.layers):
            if type(layer.attention.inner_attention) is not expected:
                raise ValueError(f"Grain attn_backend={model.attn_backend!r} conflicts with layers.{index}")
    if expects_experts:
        layout = grain_expert_layout(model)
        if layout is None:
            raise ValueError(f"Grain {profile} requires a verified expert layout for {model.name!r}")
        _verify_grain_experts(layout, len(spec.layers), experts)
    gpt = model.family == "gpt_oss"
    if gpt and not (
        all(
            ff.load_balance_coeff is None
            and isinstance(ff.router.aux_loss, BatchWiseLoadBalanceLoss.Config)
            and ff.router.aux_loss.coeff == 1e-3
            for ff in experts
        )
        and spec.max_context_length == train.seq_len
        and streams
        and all(s.add_bos_eos and s.remote is None for s in streams)
    ):
        raise ValueError("unsupported GPT-OSS Grain layout")
    if (
        (expects_experts and max(model.tp, model.pp) != 1)
        or getattr(spec, "num_mtp_layers", 0) or getattr(spec, "mtp_layers", None)
    ):
        raise ValueError("Grain requires unpartitioned experts and a separate profile for built-in MTP")
    phased = profile == "phased"
    if phased and not (
        all(ff.router.top_k == 8 and not ff.load_balance_coeff and ff.num_experts % model.ep == 0 for ff in experts)
        and len(streams) == 1
        and streams[0].repeat == 3
        and streams[0].data_type == "messages"
        and streams[0].pack_strategy.value == "full_sample"
        and streams[0].resolution_policy is None
        and streams[0].remote is None
        and (Path(streams[0].local) / "manifest.json").is_file()
    ):
        raise ValueError("unsupported two-phase Grain layout")
    if model.cp != 1 and not (
        streams
        and all(
            s.data_type == "messages"
            and s.pack_strategy.value == "full_sample"
            and s.resolution_policy is None
            and s.remote is None
            and (Path(s.local) / "manifest.json").is_file()
            for s in streams
        )
        and (
            (profile == "dense" and all(s.repeat == 10 for s in streams))
            or (
                profile == "cp_moe"
                and all(_moe_sft_stream(model, train, s) for s in streams)
                and all(
                    ff.router.top_k == 8 and not ff.load_balance_coeff and ff.num_experts % model.ep == 0
                    for ff in experts
                )
            )
        )
    ):
        raise ValueError("Grain requires dense Qwen3 or Qwen2.5 world DP; unsupported CP SFT configuration")
    if profile in ("standard_ep", "moe_records"):
        from titaninfra.models._tt_compat import validate_expert_dispatchers

        if profile == "standard_ep":
            if saved_weighted is True:
                raise ValueError("Grain standard EP requires unweighted text labels")
        elif saved_weighted is False or any(ff.load_balance_coeff or ff.router.aux_loss is not None for ff in experts):
            raise ValueError("Grain causal MoE records require weighted message labels without router bias or aux loss")
        validate_expert_dispatchers(
            spec, model.ep_backend, ep=model.ep, tp=model.tp, capacity=train.local_batch_size * train.seq_len
        )
        dl, val = data_loaders(streams, train, model, path, spec, **options)
        dl.moe = True
        # Both profiles require full-world expert parallelism, even with dp_shard=-1.
        dl.moe_world_size = model.ep
        return dl, val
    dp8_text = profile == "dp8"
    causal_text = dp8_text and model.attn_mask_type == "causal"
    if dp8_text and any(
        ff.num_experts % 8 or ff.router.top_k != 8 or ff.load_balance_coeff for ff in experts
    ):
        raise ValueError(f"unsupported Grain EP{model.ep} text layout")
    if profile in ("dp2", "dp8") and (
        (model.ep == 2 and any(ff.num_experts % 2 for ff in experts))
        or (not dp8_text and not gpt and any(ff.load_balance_coeff for ff in experts))
        or saved_weighted is True
    ):
        raise ValueError("Grain MoE requires a supported DP2 or DeepEP DP8 exact whole-row text layout")
    dl, val = data_loaders(streams, train, model, path, spec, _causal_text=causal_text, **options)
    dl.moe = bool(experts)
    if dp8_text:
        dl.moe_world_size = 8
        dl.causal_rows = causal_text
    if phased:
        from dataclasses import replace

        from titaninfra.data.grain_startup import resolve_sources
        from titaninfra.data.grain_workers import streams as resolve

        prefix = replace(
            dl,
            streams=[dl.streams[0].model_copy(update=dict(repeat=None, proportion=1.0))],
            mix_unit="row",
            saved_mix_unit=None,
            saved_rollover=None,
            stream_loss_ids=dl.stream_loss_ids[:1],
            steps=dl.calibration,
            mode="infinite",
            pinned=(),
            metadata_dir=None,
            shared_metadata_dir=None,
            calibration=0,
        )
        opened = resolve_sources(prefix, resolve, distributed=distributed)
        prefix.pinned = tuple(a.identity for a in opened.values())
        dl.calibration = 0
        dl.prefix = prefix
    return dl, val


def data_loaders(
    streams,
    train,
    model,
    path,
    spec,
    *,
    saved_target=None,
    saved_full_row_tail=None,
    saved_group_layout=None,
    saved_mix_unit=None,
    saved_rollover=None,
    preload_v2=False,
    packed_trace=None,
    saved_pad=...,
    saved_weighted=...,
    saved_streams=None,
    dump_folder=None,
    distributed=False,
    _causal_text=False,
    source=None,
):
    """Build input pipelines independently of model training support."""
    from titaninfra.config._grain import uses_grain_record_batches, validate_grain_record_batch
    from titaninfra.config._grain_inputs import resolve_text_inputs
    from titaninfra.config.data import resolve_mix_unit, validate_scheduling_combination
    from titaninfra.data.grain_startup import resolve_sources
    from titaninfra.data.grain_workers import streams as resolve
    from titaninfra.monitoring.stream_loss import resolve_stream_loss

    check_grain_mix_cursor(train, saved_mix_unit)
    validate_grain_visibility(model, streams, causal_text=_causal_text)
    if train.val_streams:
        validate_grain_visibility(model, train.val_streams)
    if train.grain_end_policy == "strict" and uses_grain_record_batches(train, streams):
        # Worker binding can prove isolation. Keep the saved independent-row
        # contract until the compact layout passes matched update checks.
        backend, reason = resolve_grain_isolation(model, train, spec=spec)
        logging.getLogger(__name__).info(
            "Grain record isolation=%s reason=%s", backend or "unverified", reason
        )
    label_vocab_size = _loss_vocab_size(spec)
    inputs = resolve_text_inputs(
        model, train, streams, path=path, source=source, saved_streams=saved_streams,
        legacy=preload_v2 or packed_trace is not None,
    )
    alternate_text = inputs.vision is None and inputs.family != model.family
    mini = inputs.vision == "loop"

    def resolve_group(group):
        return [bind_bundle(inputs.bind(s)) for s in group]

    streams = resolve_group(streams)
    validation = resolve_group(train.val_streams or [])
    if validation:
        # A standalone loader may receive unbound RecordV1 bundles. Scheduling
        # and stream metrics must both see the IDs from the same manifests.
        train = train.model_copy(update={"val_streams": validation})
    if model.dp_shard > 0:
        validate_grain_record_batch(model, train, streams, dp=model.dp_replicate * model.dp_shard)
    unit = resolve_mix_unit(streams, train.mix_unit, saved=saved_mix_unit)
    if unit != "row" or train.grain_budget_policy == "cumulative" or train.exact_grain_loop:
        validate_scheduling_combination(streams, train, saved_mix_unit=saved_mix_unit)
    path = Path(path).resolve()
    files, tokenizer = tokenizer_assets(inputs, path)
    if alternate_text:
        inputs.validate_assets(spec, tokenizer, path=path, label_vocab_size=label_vocab_size)
    from titaninfra.recipes.action.assets import read_override
    from titaninfra.recipes.action.protocol import check_action_tokens

    override = read_override(path, model.family)
    if override:
        vocab = tokenizer.get_vocab()
        if (
            len(tokenizer) != override["size"]
            or any(vocab.get(token) != idx for token, idx in override["ids"].items())
            or label_vocab_size != override["output"]
            or spec.tok_embeddings.num_embeddings != override["input"]
        ):
            raise ValueError("model and tokenizer disagree with the vocabulary override")
        if override["action"]:
            check_action_tokens(tokenizer, model.family)
    pad = tokenizer.pad_token_id
    markers = (tokenizer.bos_token_id, tokenizer.eos_token_id, pad)
    if model.family == "gpt_oss":
        if markers != (199998, 200002, 199999) or len(tokenizer) > label_vocab_size:
            raise ValueError("expected GPT-OSS tokenizer")
    elif markers == (199998, 200002, 199999):
        raise ValueError("GPT-OSS tokenizer conflicts with model family")
    if inputs.vision == "qwen3_5":
        from titaninfra.data.multimodal.vision_tokens import _resolve_vision_token_ids

        if any(s.resolution_policy is not None for s in (*streams, *validation)):
            ids = _resolve_vision_token_ids(tokenizer)
            if len(set(ids)) != 3 or ids[1] != tokenizer.get_vocab().get("<|image_pad|>"):
                raise ValueError("Grain hybrid vision requires distinct Qwen image markers")
        if len(tokenizer) > min(label_vocab_size, spec.tok_embeddings.num_embeddings):
            raise ValueError("Grain hybrid tokenizer must fit both embeddings and the LM head")
    if mini:
        from titaninfra.data.inkling2_tokenizer import validate_mini_tokenizer

        validate_mini_tokenizer(tokenizer, override=override)
        if spec.tok_embeddings.num_embeddings != spec.vocab_size or spec.vocab_size < len(tokenizer):
            raise ValueError("Inkling Mini embedding does not cover tokenizer IDs")
        if label_vocab_size != len(tokenizer):
            raise ValueError("Inkling Mini output vocabulary must match tokenizer IDs")
        if spec.image_token_id != 200054:
            raise ValueError("invalid Inkling Mini image placeholder")

    if pad is None:
        pad = 0
    if type(pad) is not int or not 0 <= pad < label_vocab_size:
        raise ValueError("invalid tokenizer pad ID")
    if saved_pad is not ...:
        # Older full Grain checkpoints used zero even for tokenizers with a pad token.
        if type(saved_pad) is not int or saved_pad not in (0, pad):
            raise ValueError("checkpoint padding conflicts with tokenizer")
        pad = saved_pad

    if saved_weighted is not ... and type(saved_weighted) is not bool:
        raise ValueError("invalid checkpoint weighted flag")
    if saved_weighted is False and any(s.data_type == "messages" for s in streams):
        raise ValueError("message training requires weighted loss")

    def config(group, *, force_weighted=False, expected=None, refs=(), validation=False):
        for s in group:
            if s.data_type == "messages" and s.pack_strategy.value == "sentence_boundary":
                raise ValueError("cannot guarantee whole trajectories")
        cfg = GrainLoader.Config(
            streams=group,
            mode="strict" if validation else train.grain_end_policy,
            budget_policy="exact" if validation else train.grain_budget_policy,
            tp=getattr(model, "tp", 1),
            pp=getattr(model, "pp", 1),
            num_pp_microbatches=getattr(model, "num_pp_microbatches", 1),
            index_refs=refs,
            processors=[processor_for(s, inputs, path) for s in group],
            varlen=getattr(model, "attn_backend", None) == "varlen",
            asset_files=[files] * len(group),
            label_vocab_size=label_vocab_size,
            spatial_merge_size=1 if mini else 2,
            pad_id=pad,
            seed=train.shuffle_seed,
            shuffle=False,
            window=train._grain_planner_window,
            num_workers=None,
            prefetch=resolve_prefetch_depth(train),
            # Zero lets the worker derive the pipe budget from the data.
            max_bytes=train.grain_max_bytes or 0,
            max_pixels=train.grain_max_pixels or 0,
            device_memory_budget=train.grain_device_memory_budget,
            weighted=force_weighted or any(s.data_type == "messages" for s in group),
        )

        opened = resolve_sources(cfg, resolve, distributed=distributed)
        if expected is not None:
            for i, (a, identity) in enumerate(zip(opened.values(), expected, strict=True)):
                if a.identity == identity:
                    continue
                # Old continuous pretraining kept whole image documents.
                # Reopen only a byte-identical pre-chunking stream that way.
                if a.continuous_interleaved:
                    a = replace(a, continuous_interleaved=False)
                    if a.identity == identity:
                        opened[a.sid] = a
                        continue
                # Older plans fingerprinted an omitted family before native tokenizer fallback.
                legacy = replace(a, config=a.config.model_copy(update={"family": None}))
                if alternate_text or legacy.identity != identity:
                    raise ValueError(f"Grain stream identity drift: {a.sid}")
                cfg.streams[i] = legacy.config
                opened[a.sid] = legacy
        for a in opened.values():
            a.boundaries()
            base_messages = False
            if mini:
                from titaninfra.data.inkling2_base import uses_base_sft_template

                base_messages = uses_base_sft_template(a.tokenizer)
                if base_messages and a.config.data_type != "messages":
                    raise ValueError("The Inkling Base SFT template requires a messages stream.")
            if (
                a.config.data_type == "messages"
                and not a.tokenizer.chat_template
                and not base_messages
                and not (override and override["action"])
            ):
                raise ValueError("missing chat template")
        cfg.pinned = tuple(a.identity for a in opened.values())
        cfg.pinned_logical = tuple(getattr(a.source, "logical", None) for a in opened.values())
        return cfg

    dl = config(streams, force_weighted=saved_weighted is True, expected=saved_streams)
    # Never forward the resolved historical selector as a new request.
    dl.mix_unit = train.mix_unit
    dl.saved_mix_unit = saved_mix_unit
    dl.saved_rollover = saved_rollover
    dl.packed_trace = packed_trace
    if preload_v2:
        if saved_mix_unit != "row" or train.grain_phased:
            raise ValueError("Grain preload_v2 requires a single-phase saved row cursor")
        dl.preload_v2 = True
    dl.stream_loss_ids = resolve_stream_loss(streams, train, model).ids
    mtp = getattr(train, "mtp", None)
    if mtp is not None:
        dl.num_mtp_layers = 1 if mtp.detached else len(spec.mtp_layers)
        if not dl.num_mtp_layers:
            raise ValueError("Grain built-in MTP requires configured prediction layers")
    options = getattr(train, "block_metrics", None)
    if options is not None and options.enabled:
        if not dl.weighted:
            raise ValueError("block_metrics requires a Grain messages stream")
        dl.block_metrics = options
    if dump_folder is not None and any(s.choose or s.repeat for s in streams):
        from titaninfra.data.grain_cache import cache_directory
        from titaninfra.data.grain_metadata import check_directory

        dl.metadata_dir = str(check_directory(Path(dump_folder) / "grain-metadata", [*streams, *validation]))
        shared = cache_directory("admission-v1", [*streams, *validation])
        dl.shared_metadata_dir = str(shared) if shared is not None else None
    dl.global_batch_size = train.global_batch_size
    dl.saved_target = saved_target
    dl.saved_full_row_tail = saved_full_row_tail
    dl.saved_group_layout = saved_group_layout
    dl.shuffle = train.shuffle
    dl.steps = train.steps if "steps" in train.model_fields_set else None
    dl.calibration = getattr(train.moe_bias_schedule, "calibration_steps", 0)
    val = None
    if validation:
        val = DenseValidator.Config(
            freq=train.eval_freq,
            steps=train.eval_steps,
            dataloader=config(validation, refs=dl.index_refs, validation=True).for_validation(
                train.eval_steps, num_mtp_layers=dl.num_mtp_layers if mtp and not mtp.detached else 0
            ),
        )
        val.dataloader.stream_loss_ids = resolve_stream_loss(streams, train, model, validation=True).ids
    if val and options is not None and options.enabled:
        if not val.dataloader.weighted:
            raise ValueError("block_metrics requires message validation")
        val.dataloader.block_metrics = options
    return dl, val


def _agree_execution(group, execution: "Execution", config) -> tuple[str, bool]:
    """Vote before any rank can enter a capture-only initialization collective."""
    def layout() -> tuple[str, bool]:
        training = config.training
        if execution.pending:
            raise ValueError("Grain accelerator_graph decision is still pending at engine initialization")
        if (
            training.disable_accelerator_graphs != execution.disable_accelerator_graphs
            or training.accelerator_graph_per_microbatch_group != execution.accelerator_graph_per_microbatch_group
        ):
            raise ValueError("Grain accelerator_graph flags differ from the resolved mode")
        return execution.mode, config.parallelism.fsdp_defer_gradient_reduction

    return group.agree(layout)


def bind_schedule(config, train, loader):
    from titaninfra.checkpointing.grain import GrainPhases

    if isinstance(loader, GrainPhases):
        calibration = loader.calibration.main_steps
        if calibration != getattr(train.moe_bias_schedule, "calibration_steps", 0):
            raise ValueError("Grain calibration horizon mismatch")
        loader = loader.main
    else:
        calibration = loader.cfg.calibration
    if "steps" in train.model_fields_set and train.steps != loader.main_steps:
        raise ValueError("steps conflict with exact horizon")
    config.training.steps = loader.main_steps + calibration
    if not getattr(getattr(train, "mtp", None), "draft_only", False):
        config.optim.lr_scheduler.warmup_steps = resolve_warmup_steps(train, loader.main_steps)


class _GrainCapture:
    """Bridge TorchTitan's consecutive train_step and save_checkpoint calls."""

    _capture_plan = None
    _capture_stack = None
    _moe_markers = None

    def grain_train_step(self, fn, *args):
        step = self.num_completed_steps + 1
        if not grain_nsys.capturing(step, self._capture_plan):
            return fn(*args)
        self._input_wave = self._compute_wave = 0
        with ExitStack() as stack:
            stack.enter_context(grain_nsys.capture_step(step, self._capture_plan))
            if grain_nsys.moe_enabled(self._capture_plan):
                from titaninfra.profiling.grain_moe import attach_moe_markers

                self._moe_markers = stack.enter_context(attach_moe_markers(self.model_parts, enabled=True))
                stack.callback(setattr, self, "_moe_markers", None)
            self._capture_stack = stack
            try:
                result = fn(*args)
            except BaseException:
                self._capture_stack = None
                raise
            self._capture_stack = stack.pop_all()
            return result

    def save_checkpoint(self, *, last_step=False):
        stack, self._capture_stack = self._capture_stack, None
        if stack is None:
            return super().save_checkpoint(last_step=last_step)
        with stack, grain_nsys.phase("checkpoint"):
            return super().save_checkpoint(last_step=last_step)

    def _preprocess_microbatch_group(self, *args, **kwargs):
        if self._capture_stack is None:
            return super()._preprocess_microbatch_group(*args, **kwargs)
        # Eager preprocessing visits all waves before the first forward.
        with grain_nsys.phase("h2d_preprocess", wave=self._input_wave):
            self._input_wave += 1
            return super()._preprocess_microbatch_group(*args, **kwargs)

    def _non_pp_forward_backward_microbatch(self, **kwargs):
        if self._capture_stack is None:
            return super()._non_pp_forward_backward_microbatch(**kwargs)
        wave = self._compute_wave
        markers = self._moe_markers
        with grain_nsys.phase("forward_backward", wave=wave), markers.wave(wave) if markers else nullcontext():
            self._compute_wave += 1
            return super()._non_pp_forward_backward_microbatch(**kwargs)


def _bind_saved_record_pairs(loader, info, model, train, spec):
    """Validate before both the producer's first draw and DCP's next-step peek."""
    from titaninfra.planning.inputs import saved_record_pairs

    def check():
        if not saved_record_pairs(info, model, train):
            return None
        if not isinstance(loader, GrainLoader) or not loader.supports_record_layout or loader.m != 2:
            raise ValueError("checkpoint.info.record_layout requires finite pairs of complete messages.")
        backend, reason = resolve_grain_isolation(model, train, spec=spec)
        if backend is None:
            raise ValueError(f"Cannot bind checkpoint.info.record_layout. {reason}")
        return backend

    if backend := loader.group.agree(check):
        loader.bind_record_isolation(backend)
        logging.getLogger(__name__).info("Grain restored balanced record pairs with %s isolation", backend)


def _step_lookahead(loader: GrainLoader, *, detached: bool, alignment: int | None) -> bool:
    """Overlap only supported layouts with active worker pools on every rank."""
    # The consumer and producer will use separate control groups. Decide
    # together before constructing either the pipeline or the checkpointer.
    def ready():
        if loader.cfg.num_mtp_layers and not detached:
            return "joint MTP"
        if not GrainStepPipeline.supports(loader, alignment):
            return "unsupported input layout"
        required = GrainStepPipeline.host_batch_limit(loader)
        capacity = loader.workers.max_step_bytes
        if required > capacity:
            return f"insufficient host memory for two CPU updates ({required} > {capacity} bytes per update)"
        if loader.mm:
            return None if loader.workers.split_enabled else "no split image workers"
        return None if loader.workers.pool is not None else "no text workers"

    reasons = loader.group.collect(ready)
    if not any(reasons):
        return True
    logging.getLogger(__name__).info(
        "Grain synchronous delivery, rank constraints %s",
        {rank: reason for rank, reason in enumerate(reasons) if reason},
    )
    return False


def build(
    config, train, output, selection=None, *, model_config=None, draft_optimizer=None,
    draft_target=None, draft_target_sha256=None, trainer: OfflineTrainer | None = None,
    execution: "Execution | None" = None,
) -> OfflineTrainer:
    from titaninfra.checkpointing.grain import GrainPhases, Transaction
    from titaninfra.config._execution import bind_grain_graph, uses_grain_graph
    from titaninfra.data.grain_loader import _trainer_mesh

    loader_cfg = getattr(config, "dataloader", None)
    if getattr(config.parallelism, "tensor_parallel_degree", 1) != getattr(loader_cfg, "tp", 1):
        raise ValueError("Grain loader TP layout disagrees with the trainer")
    pp = getattr(config.parallelism, "pipeline_parallel_degree", 1)
    width = getattr(config.parallelism, "num_pp_microbatches", 1)
    if (
        pp != getattr(loader_cfg, "pp", 1)
        or width != getattr(loader_cfg, "num_pp_microbatches", 1)
        or (pp == 1 and width != 1)
    ):
        raise ValueError("Grain requires model.pp=1 and model.num_pp_microbatches=1 without a matching pipeline loader")
    if pp > 1 and train.val_streams:
        raise ValueError("Grain validation requires model.pp=1 until stage-aware evaluation is available")
    policy = getattr(output, "schedule", None) or resolve_schedule(train)
    capture = grain_nsys.resolve_capture(policy)
    token = None

    class OfflineTrainingEngine(_GrainCapture, TrainingEngine):
        _capture_plan = capture

        def __init__(self, *args, **kwargs):
            nonlocal token
            super().__init__(*args, **kwargs)
            if train.deterministic_training:
                import random

                import numpy as np

                # TorchTitan has applied its mesh offsets. Align the host
                # streams before loader/model construction. A full restart
                # replaces all streams in Transaction.validate after loading.
                seed = torch.initial_seed()
                random.seed(seed)
                np.random.seed(seed % 2**32)
            ctx = self.parallelism_context
            if ctx.cp_enabled or getattr(ctx, "tp_enabled", False) or getattr(ctx, "pp_enabled", False):
                token = _trainer_mesh.set(ctx)

        def _initialize_optim(self):
            if not self.draft_only:
                return super()._initialize_optim()
            from titaninfra.planning.ownership import resolve_parameter_ownership

            (target,) = self.model_parts
            ownership = getattr(target, "_target_ownership", None)
            if ownership is None:
                ownership = resolve_parameter_ownership(
                    self.model_parts, freeze_params=train.freeze_params, draft_only=True
                )
                ownership.apply(self.model_parts)
            if not ownership.draft_only:
                raise ValueError("draft_only cannot share target optimizer ownership")
            ownership.verify(self.model_parts, clipping=())
            target.eval()
            self.optim = self.mini_draft

        def _initialize_checkpointer(self, **kwargs):
            super()._initialize_checkpointer(**kwargs)
            if self.draft_only:
                # The private optimizer only belongs to inkling2_mtp. The
                # native manager always inserts these two keys, even for None.
                states = self.checkpointer.states
                if states["optimizer"] is not None or states["lr_scheduler"] is not None or "ema" in states:
                    raise ValueError("draft_only cannot checkpoint target optimizer state")
                del states["optimizer"], states["lr_scheduler"]

        def initialize(self, *, extra_states, **kwargs):
            loader = extra_states["dataloader"]
            output.stack.callback(loader.close)
            self.grain_group = loader.group
            if execution is not None:
                _agree_execution(self.grain_group, execution, config)
            if getattr(selection, "info", None) and "record_layout" in selection.info and not selection.model_only:
                _bind_saved_record_pairs(loader, selection.info, model_config, train, config.model)
            bind_schedule(config, train, loader)
            # TorchTitan constructs the main LR lambda from training.steps.
            config.training.steps = (loader.main if isinstance(loader, GrainPhases) else loader).main_steps
            if getattr(train, "mtp", None) is not None and train.mtp.detached:
                from titaninfra.engine.inkling2_mtp import SupervisedDraft
                from titaninfra.speculative.binding import bind_draft_optimizer

                info = getattr(selection, "info", None)
                saved = info["schedule"].get("inkling2_mtp") if info else None
                if info and not saved:
                    raise ValueError("Grain resume requires the saved Mini draft recipe")
                binding = bind_draft_optimizer(train.mtp, train.optimizer, saved=saved, planned=draft_optimizer)
                self.mini_draft = SupervisedDraft(train.mtp, optimizer=binding.optimizer, grain=True)
                extra_states = {**extra_states, "inkling2_mtp": self.mini_draft}
            if isinstance(loader, GrainLoader) and _step_lookahead(
                loader, detached=getattr(self, "mini_draft", None) is not None, alignment=train.grain_trim_alignment,
            ):
                limit = GrainStepPipeline.host_batch_limit(loader)
                loader.workers.reserve_step_buffers(limit)
                self.step_pipeline = output.stack.enter_context(GrainStepPipeline(
                    loader, prefetch=True, alignment=None, max_batch_bytes=limit,
                ))
                self.grain_group = self.step_pipeline.group
                extra_states["dataloader"] = self.step_pipeline
            if self.draft_only:
                from titaninfra.speculative.checkpoint import hash_target_snapshot

                if draft_target is None:
                    raise ValueError("draft_only requires the original frozen HF target")
                # Only the rank that read the shards owns this process-local inventory.
                self.draft_target_inventory = {}
                self.draft_target_sha256 = self.grain_group.leader(
                    lambda: hash_target_snapshot(draft_target, capture=self.draft_target_inventory)
                )
                if draft_target_sha256 is not None and draft_target_sha256 != self.draft_target_sha256:
                    raise ValueError("draft_only frozen HF target differs from the admitted snapshot")
            elif draft_target is not None or draft_target_sha256 is not None:
                raise ValueError("Unexpected frozen draft target for ordinary training")
            super().initialize(extra_states=extra_states, **kwargs)
            if uses_grain_graph(train, execution):
                self.grain_graph = self.grain_group.agree(
                    lambda: bind_grain_graph(self, train, model_config, loader, execution=execution)
                )
            if getattr(self, "mini_draft", None) is not None:
                local(self.grain_group, lambda: self.mini_draft.initialize(self.device))
            if self.draft_only:
                self._frozen_draft_target()
            elif (
                getattr(train, "vision_training", None) is not None or getattr(train, "freeze_params", None)
                or any(
                    getattr(getattr(layer, "_owner", None), "frozen_layer_scalar", None)
                    for layer in getattr(config.model, "layers", ())
                )
            ):
                from titaninfra.engine.vision_optimizer import bind_trainable_clipping

                local(self.grain_group, lambda: bind_trainable_clipping(self.optim, self.model_parts))

        def _preprocess_microbatch_group(self, *args, **kwargs):
            return local(self.grain_group, super()._preprocess_microbatch_group, *args, **kwargs)

    bind = OfflineTrainer._from_runtime_config if trainer is None else trainer._bind_runtime
    try:
        trainer = bind(config, engine_cls=OfflineTrainingEngine)
    finally:
        if token is not None:
            _trainer_mesh.reset(token)
    if train.deterministic_training:
        from titaninfra.models.inkling2_loop.model import Inkling2Mini

        if isinstance(config.model, Inkling2Mini.Config):
            from titaninfra.models.inkling2_loop.attention import bind_deterministic_flex

            options = bind_deterministic_flex()
            logging.getLogger(__name__).info(
                "Mini deterministic training seed=%s FlexAttention=%s", train.seed, options
            )
    if not getattr(getattr(train, "mtp", None), "draft_only", False):
        apply_calibration_schedule(trainer, train)
    if (pipeline := getattr(trainer.engine, "step_pipeline", None)) is not None:
        trainer.dataloader = pipeline
    loader = trainer.dataloader
    trainer.grain_target = loader.target
    trainer.grain_trim_alignment = getattr(train, "grain_trim_alignment", None)
    trainer.grain_key = loader.key if isinstance(loader, GrainPhases) else state(loader)["planner"]["key"]
    trainer.output = output
    trainer.transaction = Transaction(trainer, selection, train, model_config=model_config, execution=execution)
    main = loader.main if isinstance(loader, GrainPhases) else loader
    # Binding can differ on each host. Gather once and keep placement out
    # of the logical cursor and the optimizer's recovery identity.
    pools = loader.group.collect(lambda: main.worker_stats["pools"])
    loader.group.leader(lambda: manifest(trainer, worker_pools=pools))
    return trainer


def state(loader):
    return json.loads(loader.state_dict()["data_plan"])


def manifest(trainer, *, worker_pools=None):
    from titaninfra.checkpointing.grain import GrainPhases

    output = trainer.output
    loader = trainer.dataloader
    dl = loader.main if isinstance(loader, GrainPhases) else loader
    physical = dict(
        dp=getattr(dl, "dp_size", dl.group.size),
        local_batch_size=dl.m,
        prefetch=dl.cfg.prefetch,
    )
    if worker_pools is not None:
        physical["worker_pools"] = worker_pools
        physical["step_lookahead"] = int(isinstance(loader, GrainStepPipeline))
    if physical["dp"] != dl.group.size:
        tp, pp = dl.cfg.tp, dl.cfg.pp
        physical.update(world_size=dl.group.size, cp=dl.group.size // (physical["dp"] * tp * pp))
        if tp > 1 or pp > 1:
            physical.update(tp=tp, pp=pp, num_pp_microbatches=dl.pipeline_width)
    output.state["grain"] = dict(
        target=dl.target,
        seq_len=dl.size,
        main_steps=dl.main_steps,
        calibration=loader.calibration.main_steps if isinstance(loader, GrainPhases) else dl.cfg.calibration,
        warmup_steps=None if trainer.engine.draft_only else trainer.config.optim.lr_scheduler.warmup_steps,
        logical_digest=trainer.grain_key,
        physical=physical,
        physical_digest=digest(physical),
        mode=dl.cfg.mode,
        budget_policy=dl.cfg.budget_policy,
        counts="global post-shift nonpadding inputs, labels != -100, whole trajectories; step_id zero-based",
    )
    output.persist()
    trainer.events = output.stack.enter_context((output.paths.attempt_root / "grain.jsonl").open("x"))


def check(trainer, *, finish=False):
    from titaninfra.checkpointing.grain import GrainPhases

    dl = trainer.dataloader
    step = trainer.engine.num_completed_steps
    end = trainer.config.training.steps
    if isinstance(dl, GrainPhases):
        dl.next_loader(step)
        if end != dl.calibration.main_steps + dl.main.main_steps:
            raise ValueError("Grain phase horizon mismatch")
        key = dl.key
    else:
        key = state(dl)["planner"]["key"]
    if (
        step != dl.index
        or step > end
        or (finish and step != end)
        or dl.target != trainer.grain_target
        or key != trainer.grain_key
    ):
        raise ValueError("Grain cursor, horizon or target mismatch")
    if getattr(trainer.engine, "draft_only", False) is True:
        trainer.engine._frozen_draft_target()
        trainer.engine.mini_draft.receipt(0)
        return step
    for scheduler in trainer.engine.optim.lr_schedulers.schedulers:
        if scheduler.last_epoch != step:
            raise ValueError("Grain scheduler step mismatch")
    return step


def loss_stats(parts, denominator):
    # Each rank's loss already uses the global denominator.
    if not denominator or sum(n for _, n in parts) != denominator or any(not math.isfinite(x) for x, _ in parts):
        raise ValueError("invalid Grain loss or denominator")
    return sum(x for x, _ in parts), max(x * denominator / n for x, n in parts if n)


def _tokens_seen(dl):
    from titaninfra.checkpointing.grain import GrainPhases

    loaders = (dl.calibration, dl.main) if isinstance(dl, GrainPhases) else (dl,)
    return sum(
        loader.committed_input_tokens
        if isinstance(loader, (GrainLoader, GrainStepPipeline))
        else sum(v[0] for v in state(loader)["planner"]["trained"].values())
        for loader in loaders
    )


def model_batch(batch, loader, *, compact: bool = False):
    """Adapt only the execution view. The cursor and input validator keep signed positions."""
    if not getattr(getattr(loader, "cfg", None), "varlen", False):
        return batch
    from titaninfra.data.grain_varlen import varlen_positions

    # The compactor has checked each shifted document against its original
    # row. The resulting execution view has one shared right-padding suffix.
    width = batch.input.numel() if compact else loader.size
    if compact and width >= loader.m * loader.size:
        raise ValueError("Varlen must preserve separate padding segments on independent rows")
    positions = varlen_positions(batch.positions, batch.padding_mask, row_width=width)
    return replace(batch, positions=positions)


def dense_step(trainer: OfflineTrainer, it, u: "Update", lr) -> Callable[..., None] | None:
    from titaninfra.checkpointing.grain import GrainPhases

    engine: TrainingEngine = trainer.engine
    draft_only = getattr(engine, "draft_only", False) is True
    metrics = trainer.metrics_processor
    completed = engine.num_completed_steps
    dl = trainer.dataloader
    if isinstance(dl, GrainPhases):
        dl = dl.next_loader(completed)
    group = dl.group
    dp_rank = getattr(dl, "dp_rank", group.rank)

    def begin():
        log = metrics.should_log(completed + 1)
        if metrics.step_last_log == completed:
            trainer._local_num_flops_since_last_log = 0
        return log

    scalars = getattr(metrics, "scalars_enabled", True)
    log = group.agree(begin) if scalars else False
    partitioned = isinstance(dl, GrainLoader) and (dl.cfg.tp > 1 or dl.cfg.pp > 1)
    last_stage = not partitioned or dl.cfg.pp == 1 or engine.pp_has_last_stage
    with grain_nsys.phase("draw"):
        batches = pipeline_groups([next(it) for _ in range(u.gas)], getattr(dl, "pipeline_width", 1))
    alignment = getattr(trainer, "grain_trim_alignment", None)
    executed_slots = u.physical_slots

    def drain_previous_step():
        if scalars and getattr(metrics, "_pending", True) is not None:
            with grain_nsys.phase("metrics_flush"):
                metrics.flush()
        if not getattr(engine.checkpointer, "load_only", False):
            with grain_nsys.phase("staging_wait"):
                engine.checkpointer.maybe_wait_for_staging()

    def prepare():
        nonlocal executed_slots
        if u.global_loss_tokens <= 0 or sum(u.rank_losses) != u.global_loss_tokens:
            raise ValueError("invalid Grain loss or denominator")
        if sum(int(b.routing_token_counts.sum()) for batch in batches for b in batch) != u.rank_inputs[dp_rank]:
            raise ValueError("local input count drift")
        if sum(int(b.loss_token_counts) for batch in batches for b in batch) != u.rank_losses[dp_rank]:
            raise ValueError("local label count drift")
        inputs = batches
        if getattr(getattr(dl, "cfg", None), "varlen", False):
            if alignment is not None:
                raise ValueError("Varlen requires the original Grain row width")
            inputs = [[model_batch(b, dl) for b in group_batches] for group_batches in batches]
        if alignment is not None:
            from titaninfra.data.grain_trim import trim_microbatch_groups

            inputs, stats = trim_microbatch_groups(batches, loader=dl, update=u, alignment=alignment)
            # Every rank derives the same per-wave widths from the shared plan.
            # The loader keeps its sealed full rows for commit and replay.
            executed_slots = stats["executed_slots_per_rank"] * len(u.rank_inputs)
            if not u.global_input_tokens <= executed_slots <= u.physical_slots:
                raise ValueError("Grain executed slots disagree with the global input budget")
        if draft_only:
            # The private update runs inside forward_backward. Finish staging
            # and vote here, before any replica can mutate checkpointed state.
            drain_previous_step()
        if (graph := getattr(engine, "grain_graph", None)) is not None:
            graph.validate_update(u, inputs, stream_loss=bool(dl.cfg.stream_loss_ids))
        # Fill the known counts on the execution stream. Copying two CPU
        # scalars to the device here waits for the preceding optimizer.
        return dict(
            microbatch_groups=inputs,
            global_loss_token_counts=torch.full((), u.global_loss_tokens, dtype=torch.long, device=engine.device),
            global_routing_token_counts=torch.full((1,), u.global_input_tokens, dtype=torch.long, device=engine.device),
        )

    # Errors in distributed model execution escape to torchrun. Never try a
    # recovery collective against a peer still inside forward/backward.
    def prepared_inputs():
        with grain_nsys.phase("validate_trim"):
            return local(group, prepare)

    result = engine.forward_backward(**prepared_inputs())

    draft = vars(engine).get("mini_draft")
    if draft_only:
        # The engine has voted on target CE and the replicated draft already
        # clipped its gradients. Agree on the version and empty-step decision
        # in place of the target LR vote. Keep the norm local to each device.
        def draft_state():
            if draft is None:
                raise RuntimeError("draft_only requires a bound draft on every rank")
            return draft.draft.version, draft.draft.pending

        version, pending = group.agree(draft_state)

        def commit_draft():
            norm = engine.optim_step()
            if (
                engine.num_completed_steps != completed + 1
                or draft is None
                or draft.receipt(0)["draft_version"] != version + int(pending)
            ):
                raise RuntimeError("draft_only requires one committed data step and the matching draft version")
            return norm

        with grain_nsys.phase("optimizer"):
            norm = local(group, commit_draft)
    else:
        optim = engine.optim

        def preflight():
            # Preserve the normal overlap through forward/backward, including on
            # non-logging steps. Vote before entering gradient clipping.
            drain_previous_step()
            # Validate detached replay results in the same vote. A missing
            # group on one rank must stop its peers before optimizer state changes.
            if scalars and getattr(engine, "grain_graph", None) is not None and dl.cfg.stream_loss_ids:
                trainer._grain_stream_loss.consume_replay(result.loss_metrics, groups=u.gas)
            if optim._is_first_step_call and engine.device.type == "cuda":
                torch.cuda.synchronize(engine.device)
                torch.cuda.empty_cache()
            optim._is_first_step_call = False
            finite_loss = (
                torch.isfinite(engine.loss).all().int()
                if last_stage else torch.ones((), dtype=torch.int32, device=engine.device)
            )
            return finite_loss, optim.parallelism_context.get_optional_mesh("loss")

        # Dense eager Optim._update: propagate distributed failures directly to torchrun.
        with grain_nsys.phase("preflight"):
            finite, mesh = local(group, preflight)
        with grain_nsys.phase("clip"):
            norm = optim.gradient_clipper.clip_grad_norm_(
                optim.parameters, optim.config.max_norm, parallelism_context=optim.parallelism_context
            )
        with grain_nsys.phase("finite_consensus"):
            finite = finite.logical_and(torch.isfinite(norm).all()).int()
            if mesh is not None:
                torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN, group=mesh.get_group())

        def check_finite():
            with grain_nsys.phase("finite_read"):
                if not bool(finite):
                    raise RuntimeError("Nonfinite loss or gradient norm")

        # The native loss mesh stops at DP x CP. Reach consensus across TP
        # and PP too before any model shard mutates optimizer state.
        if partitioned or draft is not None:
            local(group, check_finite)

        def optimize():
            if not partitioned and draft is None:
                check_finite()
            optim.optimizers.step()
            optim.lr_schedulers.step()
            if optim.ema is not None:
                optim.ema.step(completed + 1)

        # These optional hooks are attached to the engine instance at setup.
        observe = vars(engine).get("_observe_grain_optimizer")
        with observe() if observe is not None else nullcontext():
            with grain_nsys.phase("optimizer"):
                if draft is not None:
                    # Use the captured activations and the still-current
                    # projections. An empty private step keeps its version.
                    def step_draft():
                        engine._update_mini_draft(draft, result, policy_version=completed)
                        return draft.draft.version, draft.draft.validate_commit(completed + 1)

                    group.agree(step_draft)
                local(group, optimize)
            engine.num_completed_steps = completed + 1
            if draft is not None:
                local(group, lambda: draft.commit(policy_version=engine.num_completed_steps))

    if not scalars:
        return

    # Counts are global before CP sharding. Accumulate once per update,
    # never sum replicas or average per-step fill percentages.
    if metrics.step_last_log == completed or not hasattr(trainer, "_grain_window"):
        trainer._grain_window = {"steps": 0, "slots": 0, "inputs": 0, "labels": 0}
    window = trainer._grain_window
    window["steps"] += 1
    window["slots"] += u.physical_slots
    if alignment is not None:
        window["executed_slots"] = window.get("executed_slots", 0) + executed_slots
    window["inputs"] += u.global_input_tokens
    window["labels"] += u.global_loss_tokens
    trainer._local_num_flops_since_last_log += result.num_flops
    if not log:
        return

    def read_loss():
        with grain_nsys.phase("loss_read"):
            # Use the stage assigned by the schedule, including V-shaped layouts.
            owner = last_stage and (not partitioned or dl.tp_rank == 0)
            return float(result.loss) if owner else None, dp_rank, trainer._local_num_flops_since_last_log

    # CP shards contribute partial loss but share one pre-shard DP label count.
    cp = dl.cp_group.size() if isinstance(dl, GrainLoader) and dl.cp_group is not None else 1
    with grain_nsys.phase("metrics_collect"):
        if (
            group.size == cp == 1 and not partitioned and not draft_only and type(dp_rank) is int and dp_rank == 0
            and result.loss is engine.loss and isinstance(result.loss, torch.Tensor) and result.loss.ndim == 0
            and u.global_loss_tokens > 0 and tuple(u.rank_losses) == (u.global_loss_tokens,)
        ):
            # This exact scalar passed the pre-step finite check. As in the
            # native Trainer, let log_async stage it without draining AdamW.
            avg = maximum = result.loss.detach()
            num_flops = trainer._local_num_flops_since_last_log
        else:
            parts = group.collect(read_loss)
            by_dp = loss_by_dp(parts, len(u.rank_losses), cp)
            mean, peak = loss_stats(list(zip(by_dp, u.rank_losses, strict=True)), u.global_loss_tokens)
            avg = torch.tensor(mean, dtype=torch.float64, device="cpu")
            maximum = torch.tensor(peak, dtype=torch.float64, device="cpu")
            num_flops = sum(f for _, _, f in parts) / group.size
    extra = {}
    # Grain bypasses Trainer.train_step, which normally reduces loss_metrics.
    builtin = vars(engine).get("builtin_mtp")
    observe_draft = draft is not None and getattr(engine, "monitor_mini_draft", False)
    if observe_draft or (builtin is not None and builtin.monitor_builtin_mtp):
        from titaninfra.engine.mtp_objective import supervised_mtp_metrics

        extra.update(supervised_mtp_metrics(engine, result))
        if observe_draft:
            # Counts, losses and rates were already reduced by the private
            # step. Snapshot those host values before async logging advances.
            from titaninfra.monitoring.mtp_builtin import draft_details

            extra.update(draft_details(engine.mini_draft_metrics))
    extra.update({f"grain/window_{key}": value for key, value in window.items()})
    extra["grain/fill_ratio"] = window["inputs"] / window["slots"]
    if alignment is not None:
        extra["grain/executed_fill_ratio"] = window["inputs"] / window["executed_slots"]
        extra["grain/trimmed_slots"] = window["slots"] - window["executed_slots"]

    def report(committed_metrics=None):
        if committed_metrics:
            extra.update(committed_metrics)
        trace = {"global_valid_tokens": torch.tensor(u.global_loss_tokens, device="cpu")}
        if waits := getattr(trainer, "_grain_wait", None):
            from titaninfra.monitoring.ordinary import grain_data_wait

            # Structured logs are rank-local. At interval one the offline
            # reader can take the slowest rank per step without a collective.
            observed = grain_data_wait(waits)
            extra.update(observed)
            # The waits are already host scalars. Keep their precision through the deferred trace.
            trace.update(observed)
        tokens = _tokens_seen(trainer.dataloader)
        metrics.log_async(
            completed + 1,
            avg,
            maximum,
            norm,
            extra_metrics={"n_tokens_seen": tokens, **lr, **extra},
            num_flops=num_flops,
            trace_scalars=trace,
        )

    # Queue only after the journal succeeds. close() drains pending reports
    # even when an attempt fails between the optimizer and the journal.
    return report


def _loss_group(context):
    # TP ranks hold the same labels. The CE mesh contains only DP and CP.
    mesh = context.get_optional_mesh("loss")
    return mesh.get_group() if mesh is not None else None


def update(trainer, step, it):
    if getattr(trainer, "grain_failed", False):
        raise RuntimeError("cannot reuse failed attempt")
    trainer.grain_failed = True
    from titaninfra.checkpointing.grain import GrainPhases

    draft_only = getattr(trainer.engine, "draft_only", False) is True
    try:
        dl = trainer.dataloader
        metrics = getattr(trainer, "metrics_processor", None)
        timings = getattr(metrics, "data_loading_times", None) if getattr(metrics, "scalars_enabled", True) else None

        def begin_update():
            completed = trainer.engine.num_completed_steps
            # Start the native timing window before preparing the first batch
            # after a log, validation or restore, just as Trainer.train_step does.
            if timings is not None:
                if metrics.step_last_log in (None, completed):
                    metrics.reset()
                if not timings or not hasattr(trainer, "_grain_wait"):
                    trainer._grain_wait = []
            return completed

        expected = dl.group.agree(begin_update)
        # The calibration loader uses the first stream of the main loader. Keep
        # the full reporting axis across the transition and through validation.
        main = dl.main if isinstance(dl, GrainPhases) else dl
        ids = getattr(getattr(main, "cfg", None), "stream_loss_ids", ())
        window = None
        if ids and getattr(trainer.metrics_processor, "scalars_enabled", True):
            from titaninfra.monitoring.stream_loss import StreamLossWindow

            if not hasattr(trainer, "_grain_stream_loss"):
                trainer._grain_stream_loss = StreamLossWindow(
                    ids, device=trainer.engine.device, replay=getattr(trainer.engine, "grain_graph", None) is not None
                )
            window = trainer._grain_stream_loss
        if isinstance(dl, GrainPhases):
            dl = dl.next_loader(expected)
            if dl is None:
                raise RuntimeError("Grain exhausted early or out of step")
            expected = dl.index
        if timings is not None:
            first = len(timings)
            started = perf_counter()
        with grain_nsys.phase("prepare_step"):
            u = dl.prepare_step()
        if timings is not None:
            preparation = perf_counter() - started
        if u is None or u.step != expected:
            raise RuntimeError("Grain exhausted early or out of step")
        trainer.gradient_accumulation_steps = u.gas // getattr(dl, "pipeline_width", 1)
        lr = {} if draft_only else dl.group.agree(trainer.engine.optim.lr_schedulers.get_metrics)
        blocks = None
        options = getattr(getattr(dl, "cfg", None), "block_metrics", None)
        if options is not None and options.enabled:
            from titaninfra.data.block_metrics import BlockWindow

            # Validation closes the native throughput window even when no
            # training report was due. Start the next block interval with it.
            blocks = getattr(trainer, "_grain_blocks", None)
            if blocks is None or (
                metrics.step_last_log == trainer.engine.num_completed_steps and blocks.sums is not None
            ):
                blocks = trainer._grain_blocks = BlockWindow(options)
        with (
            window.capture() if window is not None else nullcontext(),
            blocks.capture() if blocks is not None else nullcontext(),
            # A suspended native iterator holds the last image batch. Drop
            # it before the next peek can admit another prefetched update.
            (
                closing(trainer.microbatch_generator(dl)) if isinstance(dl, GrainStepPipeline) else nullcontext(it)
            ) as batches,
        ):
            report = step(trainer, batches, u, lr)
            # The inherited generator times next() per microbatch. Charge
            # shared preparation once without introducing an extra sample.
            if timings is not None and len(timings) > first:
                timings[first] += preparation
            _commit_update(trainer, dl, u, lr)
            if timings is not None and len(timings) > first:
                # Keep one local observation per committed update, independent of GAS.
                trainer._grain_wait.append(sum(timings[first:]))
        # Both losses cover only durable updates. Reduce at window boundaries
        # outside the forward pass and after the journal has succeeded.
        values = None
        if blocks is not None:
            completed = trainer.engine.num_completed_steps
            standalone = (
                not getattr(metrics, "scalars_enabled", True)
                and completed % trainer.update_dispatch.schedule.metrics.interval == 0
            )
            if report is not None or standalone:
                context = trainer.engine.parallelism_context if draft_only else trainer.engine.optim.parallelism_context
                values = blocks.flush(group=_loss_group(context))
                if standalone:
                    trainer.update_dispatch.stage_blocks(completed, values)
        if window is not None:
            completed = trainer.engine.num_completed_steps
            due = report is not None or completed == trainer.config.training.steps
            epochs = getattr(dl, "committed_stream_epochs", None) if due else None
            window.commit(u.global_loss_tokens, data_epochs=epochs() if epochs is not None else None)
            if due:
                context = trainer.engine.parallelism_context if draft_only else trainer.engine.optim.parallelism_context
                with grain_nsys.phase("metrics_report"):
                    streams = window.flush(group=_loss_group(context))
                    if report is None:
                        from titaninfra.monitoring.stream_loss import emit_stream_metrics

                        local(dl.group, emit_stream_metrics, trainer.metrics_processor, streams, completed)
                    elif values is None:
                        values = streams
                    else:
                        values.update(streams)
        if report is not None:
            with grain_nsys.phase("metrics_report"):
                if values is None:
                    local(dl.group, report)
                else:
                    local(dl.group, report, values)
    except BaseException:
        # Staging or a peer can fail before the update. The journal can also
        # fail after private mutation. Neither permits reusing this instance.
        if (draft := getattr(trainer.engine, "mini_draft", None)) is not None:
            draft.abort()
        raise
    trainer.grain_failed = False


def _commit_update(trainer, dl, u, lr):
    weight = float(u.global_loss_tokens)
    if dl.weighted:
        weight = sum(
            dl.group.collect(
                lambda: (
                    sum(float(b.model_kwargs["loss_kwargs"]["loss_weights"].sum()) for b in dl.batches)
                    if dl.group.rank in getattr(dl, "producers", range(dl.group.size))
                    else 0.0
                )
            )
        )
    if isinstance(dl, GrainStepPipeline):
        refs = dl.prepared_refs
    else:
        refs = dl.planner.refs if dl.group.rank == 0 else ()
    # Commit releases the active mapping. Never read the producer's next
    # placement when journaling the update the consumer just finished.
    placement = dl.record_placement if dl.balanced_records else None
    with grain_nsys.phase("commit"):
        dl.commit(u.step)
    with grain_nsys.phase("record"):
        dl.group.leader(lambda: record(trainer, u, weight, lr, refs, record_placement=placement))


def coordinates(refs, streams):
    spans = {k: [] for k in streams}
    counts = dict.fromkeys(streams, 0)
    sources = {}
    rows = []
    first = refs[0].row.row_id
    for ref in refs:
        sid = ref.row.stream_id
        counts[sid] += 1
        parts = []
        for span in ref.spans:
            occ = span.occurrence
            if (
                occ.stream_id != sid
                or sources.setdefault(sid, occ.snapshot) != occ.snapshot
                or ref.row.row_id != first + len(rows)
            ):
                raise ValueError("inconsistent Grain row coordinates")
            parts.append([occ.epoch, occ.ordinal, occ.index, span.start, span.stop])
            if not ref.row.trajectories:
                spans[sid].append((span.start, span.stop))
        rows.append([sid, parts])
    return spans, dict(first_row=first, sources=sources, rows=rows), counts


def record(trainer, u, weight, lr, refs, *, record_placement=None):
    from titaninfra.checkpointing.grain import GrainPhases

    spans, coords, rows = coordinates(refs, u.per_stream)
    dl = trainer.dataloader
    if isinstance(dl, GrainPhases):
        dl.next_loader(trainer.engine.num_completed_steps)
        step_id = dl.index - 1
        dl = dl.calibration if step_id < dl.calibration.main_steps else dl.main
        if u.step != dl.index - 1:
            raise ValueError("phase step mismatch")
    else:
        step_id = u.step
    data = state(dl)
    p = data["planner"]
    totals = list(map(sum, zip(*p["trained"].values(), strict=True)))
    run = trainer.output.identity
    event = dict(
        **vars(u),
        spans=spans,
        coordinates=coords,
        run_id=trainer.transaction.run,
        attempt=run.attempt,
        step_id=step_id,
        weight_sum=weight,
        lr=lr,
        input_tokens_total=totals[0],
        loss_tokens_total=totals[1],
        trajectories_total=totals[2],
        loss_token_ratio=u.global_loss_tokens / u.global_input_tokens,
        padding_slots=u.dummy_slots + u.in_row_padding,
        rank_input_skew=max(u.rank_inputs) - min(u.rank_inputs),
        exclusions=data["exclusions"],
        audit=p["state"]["audit"],
        occurrences=data["occurrences"],
        pending={k: v["pending"] for k, v in data["occurrences"].items()},
        terminal=data["terminal"],
    )
    from titaninfra.checkpointing.grain import logical, remember

    event["step"] = step_id
    tx = trainer.transaction
    event.update(start=tx.selection.info["step"] if tx.selection.info else 0, row_counts=rows)
    event.update(key=p["key"], parent=tx.selection.receipt if tx.selection.info else None)
    if "record_batch_size" in data:
        # Keep logical row counts independent of the mesh so a restart can
        # verify the original rank denominators before placing the next batch.
        event["record_losses"] = [ref.row.loss_tokens for ref in refs]
        if record_placement is not None:
            event["record_placement"] = record_placement
            event["record_costs"] = [[ref.row.segment_squares, ref.row.visual_patches] for ref in refs]
    event["logical"] = logical(event)
    remember(tx.seen, step_id, event["logical"])
    trainer.events.write(json.dumps(event, allow_nan=False) + "\n")
    trainer.events.flush()
    with grain_nsys.phase("fsync"):
        os.fsync(trainer.events.fileno())


def eval_loss(
    model,
    batch,
    loss_fn,
    context,
    parallelism,
    group=None,
    finite: torch.Tensor | None = None,
    finish_forward: Callable[[], None] | None = None,
    totals: torch.Tensor | None = None,
):
    """Reduce a microbatch locally and defer host reads when a device accumulator is bound."""
    from titaninfra.data.grain_workers import Group

    group = group or Group()
    inputs, labels, kwargs, loss_kwargs = local(
        group,
        model.preprocess_inputs,
        batch,
        parallelism_context=context,
        parallelism=parallelism,
        max_num_documents=None,
    )

    def evaluate():
        # The built-in MTP validator consumes the tuple and computes main CE.
        # The eligibility mask belongs only to training's depth counters.
        main = labels
        objective_kwargs = loss_kwargs
        if isinstance(labels, tuple):
            main = labels[0]
            objective_kwargs = {name: value for name, value in loss_kwargs.items() if name != "mtp_target_mask"}
        try:
            predictions = model(inputs, **kwargs)
            loss, _ = loss_fn(predictions, labels, **objective_kwargs)
            del predictions
        finally:
            # Finish every standalone head chunk before releasing the group.
            # Include teardown failures in the existing local(evaluate) vote.
            if finish_forward is not None:
                finish_forward()
        if finite is not None:
            finite.logical_and_(torch.isfinite(loss).reshape(()))
            return None
        weights = loss_kwargs.get("loss_weights")
        weight = main.ne(-100).sum() if weights is None else weights.sum()
        if totals is not None:
            # Preserve the native per-batch reductions and the order of the
            # previous Python double additions, including partial CP sums.
            totals[0].add_(loss.detach().reshape(()))
            totals[1].add_(weight.reshape(()))
            return None
        if weights is None:
            return float(loss), float(weight)

        from titaninfra.monitoring.scalars import read_cuda_scalars

        values = read_cuda_scalars((loss, weight))
        if values is None:
            return float(loss), float(weight)
        return values[0], values[1]

    return local(group, evaluate)


class DenseValidator(Validator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        pass

    @torch.no_grad()
    def validate(self, model_parts, step):
        from torch.distributed.fsdp import FSDPModule
        from torchtitan.distributed.fsdp import post_validate_fsdp_for_accelerator_graph

        ctx = self.parallelism_context
        if getattr(ctx, "pp_enabled", False):
            raise ValueError("Grain validation requires model.pp=1 until stage-aware evaluation is available")
        (model,) = model_parts
        modes = [(m, m.training) for m in model.modules()]
        sharded = any(isinstance(m, FSDPModule) for m, _ in modes)
        pending = sharded

        def finish_forward():
            nonlocal pending
            pending = False
            post_validate_fsdp_for_accelerator_graph(model_parts)

        partitioned = getattr(ctx, "cp_enabled", False) or getattr(ctx, "tp_enabled", False)
        dl = self.dl_config.build(
            dp_world_size=self.dp_world_size,
            dp_rank=self.dp_rank,
            parallelism_context=ctx if partitioned else None,
            tokenizer=self.tokenizer,
            max_context_length=self.seq_len,
            num_tokens_per_microbatch=self.num_tokens_per_microbatch,
            vision_processor=self.vision_processor,
            # The final reduction, metric vote and FSDP reshard still use
            # the loader's control group after the iterator is exhausted.
            auto_close_validation=False,
        )
        try:
            local(dl.group, model.eval)
            scalars = getattr(self.metrics_processor, "scalars_enabled", True)
            if scalars:
                local(dl.group, self.metrics_processor.reset)

            def setup():
                device = next(model.parameters()).device
                finite = None if scalars else torch.ones((), dtype=torch.bool, device=device)
                totals = None
                if scalars and device.type == "cuda":
                    totals = torch.zeros(2, dtype=torch.float64, device=device)
                return device, finite, totals

            device, finite, totals = local(dl.group, setup)
            options = getattr(self.dl_config, "block_metrics", None)
            blocks = None
            if options and options.enabled:
                from titaninfra.data.block_metrics import BlockWindow

                blocks = BlockWindow(options)
            window = None
            ids = getattr(self.dl_config, "stream_loss_ids", ())
            if scalars and ids:
                from titaninfra.monitoring.stream_loss import StreamLossWindow

                window = StreamLossWindow(ids, device=device)
            total = weight = inputs = labels = slots = 0
            for batch in dl:
                labels += dl.info.global_loss_tokens
                with (
                    self.parallelism_context.activate_spmd(),
                    blocks.capture() if blocks else nullcontext(),
                    window.capture() if window is not None else nullcontext(),
                ):
                    pending = sharded
                    result = eval_loss(
                        model,
                        local(dl.group, lambda batch=batch: model_batch(batch, dl).to_input_dict(device)),
                        self.loss_fn,
                        self.parallelism_context,
                        self.parallelism,
                        dl.group,
                        finite,
                        finish_forward if sharded else None,
                        totals,
                    )
                if scalars:
                    # TorchTitan measures local slots before CP slicing.
                    # The global supervised count remains the CE denominator.
                    slots += batch.labels.numel()
                    inputs += dl.info.global_input_tokens
                    if totals is None:
                        loss, w = result
                        total += loss
                        weight += w

            def finish():
                if (self.config.steps != -1 and dl.index != self.config.steps) or not labels:
                    raise ValueError("invalid Grain validation horizon")
                if not scalars:
                    if not bool(finite):
                        raise RuntimeError("Nonfinite Grain validation loss")
                    return
                loss_sum, weight_sum = totals.tolist() if totals is not None else (total, weight)
                if not math.isfinite(loss_sum):
                    raise RuntimeError("Nonfinite Grain validation loss")
                return (loss_sum, weight_sum) if getattr(dl, "tp_rank", 0) == 0 else (0.0, 0.0)

            if not scalars:
                local(dl.group, finish)
                if blocks:
                    metrics = blocks.flush("eval_", group=_loss_group(ctx))
                    local(dl.group, self.metrics_processor.log_blocks, metrics, step)
                return
            numerator, weights = map(sum, zip(*dl.group.collect(finish), strict=True))
            self.metrics_processor.ntokens_since_last_log = slots
            extra = {"validation_metrics/weight_sum": weights}
            if blocks:
                extra.update(blocks.flush("eval_", group=_loss_group(ctx)))
            if window is not None:
                window.commit(labels)
                extra.update(window.flush(group=_loss_group(ctx), validation=True))
            logging.getLogger(__name__).info(
                "Grain validation step=%s inputs=%s labels=%s weights=%s loss=%s",
                step,
                inputs,
                labels,
                weights,
                numerator / labels,
            )
            local(
                dl.group,
                self.metrics_processor.log_validation,
                loss=numerator / labels,
                step=step,
                extra_metrics=extra,
            )
        finally:
            try:
                # The first draw, preprocessing or target forward may fail
                # before the loss has a chance to finish the FSDP group.
                if pending:
                    local(dl.group, finish_forward)
            finally:
                for m, training in modes:
                    m.training = training
                dl.close()
