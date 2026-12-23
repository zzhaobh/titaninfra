"""Dense world-DP integration. Imported only for explicit Grain recipes."""

import json
import logging
import math
import os
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torchtitan.components.validator import Validator

from titaninfra.config.train import resolve_prefetch_depth, resolve_warmup_steps
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import digest
from titaninfra.engine._pretrain_helpers import _loss_vocab_size, apply_calibration_schedule
from titaninfra.engine.train_step import TitanInfraTrainer, TitanInfraTrainingEngine
from titaninfra.profiling import grain_nsys


class Text:
    def __init__(self, hf):
        self.encoder = hf.backend_tokenizer
        self.bos = hf.bos_token_id
        self.eos = hf.eos_token_id

    def encode(self, text, *, add_bos, add_eos):
        if (add_bos and self.bos is None) or (add_eos and self.eos is None):
            raise ValueError("requested missing BOS/EOS")
        return (
            ([self.bos] if add_bos else [])
            + self.encoder.encode(text, add_special_tokens=False).ids
            + ([self.eos] if add_eos else [])
        )


class _Qwen3EosOnly(Text):
    def encode(self, text, *, add_bos, add_eos):
        return super().encode(text, add_bos=False, add_eos=add_eos)


@dataclass(frozen=True)
class Processor:
    path: str
    messages: bool
    family: str = "qwen3"
    add_bos_eos: bool = True

    def __call__(self):
        from transformers import PreTrainedTokenizerFast

        hf = PreTrainedTokenizerFast.from_pretrained(self.path, local_files_only=True)
        if self.messages:
            return hf
        # Text source and state are part of existing checkpoint identities.
        if self.add_bos_eos:
            for name, token in (("BOS", hf.bos_token_id), ("EOS", hf.eos_token_id)):
                if token is None:
                    if name == "BOS" and self.family in ("qwen3", "qwen2_5") and hf.bos_token is None:
                        continue
                    raise ValueError("requested missing BOS/EOS")
                if (
                    type(token) is not int
                    or not 0 <= token < len(hf)
                    or hf.backend_tokenizer.id_to_token(token) is None
                ):
                    raise ValueError(f"invalid tokenizer {name} ID")
            if hf.bos_token_id is None:
                return _Qwen3EosOnly(hf)
        return Text(hf)


def _moe_sft_layout(model, train, stream):
    layout = (model.cp, train.local_batch_size, train.global_batch_size, stream.repeat, train.optimizer_name)
    fixed = train.grain_end_policy == "infinite"
    if fixed and not (
        train.steps == 50 and stream.proportion == 1.0 and stream.choose is None and stream.repeat is None
    ):
        return False
    if layout == (2, 4, 32, 2, "AdamW"):
        return True
    return (
        layout == (4, 6, 96, None if fixed else 3, "MuonAdamW")
        and train.muon_gather_mode
        and train.muon_include_router
        and train.muon_min_ndim_size == 4096
        and train.shuffle
        and train.shuffle_seed == 9176
        and not stream.add_bos_eos
        and stream.sft_mask_mode == "auto"
        and stream.message_mask is None
        and stream.thinking_scale is None
        and model.dtype == "bf16"
        and model.param_dtype == "fp32"
    )


def resume_options(data, train):
    if not data:
        return {}
    if ("main" in data) != train.grain_phased:
        raise ValueError("Grain checkpoint phase layout mismatch")
    current = data.get("main", data)
    return dict(
        saved_target=current["planner"]["target"],
        saved_pad=current["pad"],
        saved_weighted=current["weighted"],
        saved_streams=current["streams"],
    )


def loaders(
    streams,
    train,
    model,
    spec,
    path,
    *,
    saved_target=None,
    saved_pad=...,
    saved_weighted=...,
    saved_streams=None,
    dump_folder=None,
):
    from torchtitan.models.common.moe import BatchWiseLoadBalanceLoss, MoE

    trim = getattr(train, "grain_trim_alignment", None)
    if trim is not None and (
        model.family != "inkling2_loop"
        or model.name != "inkling2_loop/Mini"
        or len(streams) != 1
        or streams[0].data_type != "messages"
        or getattr(spec, "num_mtp_layers", 0)
        or getattr(spec, "mtp_layers", None)
        or train.local_batch_size != 1
        or train.optimizer_name != "AdamW"
        or (Path(path) / "vocab_override.json").exists()
    ):
        raise ValueError("grain_trim_alignment requires ordinary Mini Grain SFT without MTP or vocabulary overrides")

    if model.family == "inkling2_loop":
        from titaninfra.config.data import ResolutionPolicy
        from titaninfra.data.grain_bundle import read_manifest
        from titaninfra.models.inkling2_loop.model import Inkling2Mini
        from titaninfra.models.inkling2_loop.moe import Inkling2RouterGate
        from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel, validate_dist_muon_mesh
        from titaninfra.models.inkling2_loop.training import layer_lr_overrides

        if not isinstance(spec, Inkling2Mini.Config):
            raise ValueError("Grain requires a validated Inkling-2-Mini model spec")
        vision_layout = getattr(getattr(spec, "_owner", None), "vision_parameter_layout", None)
        vision_roots = tuple(vision_layout.roots) if vision_layout is not None else ()
        freeze_scope_ok = train.freeze_params is None or tuple(train.freeze_params) == vision_roots
        full_matrix = (
            train.optimizer_name == "DistMuon"
            and getattr(train, "dist_muon_compile_ns", None) is not None
            and bool(train.freeze_params)
            and freeze_scope_ok
        )
        if full_matrix:
            validate_dist_muon_mesh(model, train)
        else:
            resolve_data_parallel(model)
        scales = train.layer_lr_overrides or {}
        allowed_rules = {
            tuple(
                layer_lr_overrides(
                    "Mini", loop_lr_multiplier=loop, router_lr_multiplier=router, freeze_router=model.freeze_router
                )
                or {}
            )
            for loop in (None, 1.0)
            for router in ((None,) if model.freeze_router else (None, 1.0))
        }
        if not (
            model.name == "inkling2_loop/Mini"
            and (model.tp, model.cp, model.pp, model.ep_backend) == (1, 1, 1, "standard")
            and (model.dtype, model.param_dtype, model.attn_backend, model.attn_mask_type, model.ac_mode)
            == ("bf16", "fp32", "flex", "block_causal", "full")
            and not (
                model.compile
                or model.lora_rank
                or model.use_mxfp8
                or not freeze_scope_ok
                or train.torchtitan_overrides
                or train.use_torchtitan_npu
            )
            and model.moe_top_k is None
            and train.data_backend == "grain"
            and train.chunked_loss
            and train.loss_num_chunks > 0
            and train.seq_len > 0
            and train.local_batch_size > 0
            and (train.seq_len * train.local_batch_size) % train.loss_num_chunks == 0
            and (train.global_batch_size == -1 or train.global_batch_size > 0)
            and (spec.loop.start, spec.loop.end, spec.loop.passes) == (6, 18, 3)
            and spec.max_context_length == train.seq_len
            and len(spec.layers) == 24
            and all(
                isinstance(ff, MoE.Config)
                and (ff.num_experts, ff.router.top_k) == (128, 8)
                and ff.freeze_expert_bias == model.freeze_expert_bias
                and isinstance(ff.router.gate, Inkling2RouterGate.Config)
                and ff.router.gate.freeze_router == model.freeze_router
                for ff in (layer.feed_forward for layer in spec.layers)
            )
            and (train.optimizer_name == "AdamW" or full_matrix)
            and train.optimizer_state_dtype == "bf16"
            and not (train.grain_phased or train.val_streams or train.moe_bias_schedule)
            and tuple(scales) in allowed_rules
            and all(math.isfinite(scale) and scale > 0 for scale in scales.values())
            and len(streams) == 1
        ):
            raise ValueError("unsupported Inkling-2-Mini Grain profile")
        stream = streams[0]
        if not (
            stream.local
            and stream.remote is None
            and stream.proportion in (None, 1)
            and stream.repeat is None
            and stream.choose is None
            and stream.family == stream.tokenizer_name == "inkling2_loop"
        ):
            raise ValueError("unsupported Inkling-2-Mini Grain stream, expected one local native source")
        messages = (
            stream.data_type == "messages" and stream.pack_strategy.value == "full_sample" and not stream.add_bos_eos
        )
        vision_training = getattr(train, "vision_training", None)
        if (train.freeze_params or vision_training is not None) and not messages:
            raise ValueError("Inkling-2-Mini vision freeze requires a message SFT stream")
        text = stream.data_type == "text" and stream.pack_strategy.value == "hard_truncate" and stream.add_bos_eos
        policy = (train.grain_budget_policy, train.grain_end_policy)
        vision_profile = ResolutionPolicy(min_pixels=1, max_pixels=4096**2)
        if full_matrix:
            # Only this optimizer candidate depends on the validated layout
            # and update shape. Ordinary Grain derives its target in bind_target.
            source = Path(stream.local)
            parquet = source.suffix == ".parquet" or (
                (source / "manifest.json").is_file() and read_manifest(source)["format"] == "parquet"
            )
            if not (
                messages
                and parquet
                and stream.resolution_policy is None
                and model.freeze_expert_bias
                and not (Path(path) / "vocab_override.json").exists()
                and policy == ("cumulative", "infinite")
                and train.seq_len in (512, 1024)
                and (train.local_batch_size, train.global_batch_size, train.loss_num_chunks) == (1, 8, 8)
                and train.deterministic_training
                and not train.shuffle
                and train.num_workers == 0
            ):
                raise ValueError("unsupported DistMuon Inkling-2-Mini Grain SFT profile")
        else:
            replicated = model.dp_replicate > 1
            resolution_ok = stream.resolution_policy is None or (
                stream.resolution_policy == vision_profile
                and (not replicated or bool(train.freeze_params) or vision_training is not None)
            )
            native_sft = (
                messages
                and model.freeze_expert_bias
                and resolution_ok
                and policy in (("exact", "strict"), ("cumulative", "infinite"))
            )
            native_text = text and stream.resolution_policy is None and policy == ("exact", "strict")
            if not (native_sft or native_text) or (replicated and (Path(path) / "vocab_override.json").exists()):
                raise ValueError("unsupported Inkling-2-Mini Grain SFT profile or stream policy")

        # The generic Grain MoE flag enables policy checks for other families.
        return data_loaders(
            streams,
            train,
            model,
            path,
            spec,
            saved_target=saved_target,
            saved_pad=saved_pad,
            saved_weighted=saved_weighted,
            saved_streams=saved_streams,
            dump_folder=dump_folder,
        )

    if getattr(train, "dist_muon_compile_ns", None) is not None:
        raise ValueError("Grain DistMuon requires the validated Mini text SFT profile")
    if getattr(train, "layer_lr_overrides", None):
        raise ValueError("Grain does not support layer_lr_overrides")
    experts = [layer.feed_forward for layer in spec.layers if isinstance(layer.feed_forward, MoE.Config)]
    if model.family == "kimi_k2_7" or getattr(train, "torchtitan_overrides", None):
        if not (
            model.name == "kimi_k2_7/debugmodel"
            and train.ascend_smoke
            and (model.dp_shard, model.dp_replicate, model.pp, model.tp, model.cp, model.ep) == (2, 1, 1, 1, 1, 1)
            and (model.dtype, model.param_dtype, model.attn_backend, model.attn_mask_type, model.ac_mode)
            == ("bf16", "fp32", "flex", "block_causal", "none")
            and not (model.compile or model.lora_rank or model.freeze_expert_bias or saved_weighted is True)
            and model.moe_top_k is None
            and model.moe_aux_loss_coeff is None
            and model.moe_load_balance_coeff is None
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
        dl, val = data_loaders(
            streams,
            train,
            model,
            path,
            spec,
            saved_target=saved_target,
            saved_pad=saved_pad,
            saved_weighted=saved_weighted,
            saved_streams=saved_streams,
            dump_folder=dump_folder,
        )
        dl.moe = bool(experts)
        return dl, val
    gpt = model.family == "gpt_oss"
    if gpt and not (
        model.name == "gpt_oss/20b_titaninfra"
        and (model.ep, model.cp) == (1, 1)
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "bf16", "full")
        and len(experts) == len(spec.layers) == 24
        and all(
            ff.num_experts == 32
            and ff.router.top_k == 4
            and ff.load_balance_coeff is None
            and isinstance(ff.router.aux_loss, BatchWiseLoadBalanceLoss.Config)
            and ff.router.aux_loss.coeff == 1e-3
            for ff in experts
        )
        and spec.max_context_length == train.seq_len == 4096
        and train.local_batch_size == 1
        and not train.muon_include_router
        and len(streams) == 1
        and streams[0].add_bos_eos
        and streams[0].remote is None
        and not train.grain_phased
    ):
        raise ValueError("unsupported GPT-OSS Grain layout")
    if (
        model.family not in ("qwen3", "qwen2_5", "gpt_oss")
        or model.attn_backend != "flex"
        or max(model.tp, model.pp) != 1
        or (model.ep != 1 and not experts)
        or getattr(spec, "num_mtp_layers", 0)
    ):
        raise ValueError("Grain requires dense Qwen3 or Qwen2.5 or P1 MoE, Flex world DP, PP=1, no MTP")
    phased = train.grain_phased
    if phased and not (
        experts
        and train.moe_bias_schedule.calibration_steps == 100
        and (train.seq_len, train.global_batch_size, train.local_batch_size) == (36096, 32, 1)
        and train.optimizer_name == "AdamW"
        and not train.chunked_loss
        and not train.val_streams
        and model.name == "qwen3/30B-A3B_titaninfra"
        and model.ep_backend == "deepep"
        and (model.dp_shard, model.dp_replicate, model.cp, model.ep) == (8, 1, 1, 8)
        and model.attn_mask_type == "block_causal"
        and not model.compile
        and model.lora_rank is None
        and not model.freeze_expert_bias
        and model.moe_top_k is None
        and model.moe_aux_loss_coeff is None
        and all(ff.router.top_k == 8 and not ff.load_balance_coeff and ff.num_experts % model.ep == 0 for ff in experts)
        and len(streams) == 1
        and streams[0].repeat == 3
        and streams[0].data_type == "messages"
        and streams[0].pack_strategy.value == "full_sample"
        and streams[0].resolution_policy is None
        and streams[0].remote is None
        and (Path(streams[0].local) / "manifest.json").is_file()
    ):
        raise ValueError("unsupported two-phase Grain layout")
    cp_moe = bool(experts) and model.cp in (2, 4) and model.ep == 8
    if model.cp != 1 and not (
        (model.dp_shard, model.dp_replicate) == (8, 1)
        and model.attn_mask_type == "block_causal"
        and model.lora_rank is None
        and train.data_backend == "grain"
        and not train.val_streams
        and train.grain_budget_policy == "cumulative"
        and (
            (train.grain_end_policy == "strict" and "steps" not in train.model_fields_set)
            or (cp_moe and train.grain_end_policy == "infinite" and "steps" in train.model_fields_set)
        )
        and not train.moe_bias_schedule
        and not train.chunked_loss
        and len(streams) == 1
        and streams[0].data_type == "messages"
        and streams[0].pack_strategy.value == "full_sample"
        and streams[0].resolution_policy is None
        and streams[0].remote is None
        and (Path(streams[0].local) / "manifest.json").is_file()
        and (
            (
                not experts
                and model.name == "qwen2_5/32B-Instruct_titaninfra"
                and model.cp == 4
                and not model.compile
                and (train.optimizer_name, train.local_batch_size, train.global_batch_size) == ("AdamW", 4, 64)
                and 0 < train.seq_len <= 36864
                and train.seq_len % 4 == 0
                and streams[0].repeat == 10
            )
            or (
                cp_moe
                and model.name == "qwen3/30B-A3B_titaninfra"
                and model.ep_backend == "deepep"
                and model.compile
                and model.ac_mode == "selective"
                and train.seq_len == 32768
                and _moe_sft_layout(model, train, streams[0])
                and model.moe_top_k is None
                and model.moe_aux_loss_coeff is None
                and model.moe_load_balance_coeff is None
                and not model.freeze_expert_bias
                and all(
                    ff.router.top_k == 8 and not ff.load_balance_coeff and ff.num_experts % model.ep == 0
                    for ff in experts
                )
            )
        )
    ):
        raise ValueError("Grain requires dense Qwen3 or Qwen2.5 world DP; unsupported CP SFT configuration")
    dp8_text = (
        bool(experts) and not phased and model.cp == 1 and (model.ep == 8 or (model.ep == 1 and model.dp_shard == 8))
    )
    causal_text = dp8_text and model.attn_mask_type == "causal"
    if dp8_text and not (
        (
            (model.ep == 8 and model.ep_backend == "deepep")
            or (model.ep == 1 and model.ep_backend == "standard" and causal_text and train.seq_len == 2048)
        )
        and model.dp_shard == 8
        and model.dp_replicate == 1
        and model.name == "qwen3/30B-A3B_titaninfra"
        and (model.dtype, model.param_dtype, model.ac_mode) == ("bf16", "fp32", "selective")
        and train.optimizer_name == "AdamW"
        and train.local_batch_size == 1
        and train.global_batch_size == 8
        and (
            (model.attn_mask_type == "block_causal" and model.moe_load_balance_coeff == 1e-3)
            or (
                (causal_text or (model.attn_mask_type == "block_causal" and train.seq_len == 2048))
                and model.moe_load_balance_coeff is None
                and not train.shuffle
                and len(streams) == 1
                and streams[0].proportion == 1.0
            )
        )
        and all(ff.num_experts % 8 == 0 and ff.router.top_k == 8 and not ff.load_balance_coeff for ff in experts)
        and all(s.remote is None and s.proportion is not None and s.add_bos_eos for s in streams)
    ):
        raise ValueError(f"unsupported Grain EP{model.ep} text layout")
    if (
        experts
        and not cp_moe
        and not phased
        and (
            (not dp8_text and model.ep not in (1, 2))
            or (not gpt and model.name != "qwen3/30B-A3B_titaninfra")
            or (not causal_text and model.attn_mask_type != "block_causal")
            or (
                model.ep == 2
                and (
                    model.ep_backend != "standard"
                    or train.local_batch_size != 1
                    or any(ff.num_experts % 2 for ff in experts)
                )
            )
            or (not dp8_text and model.dp_shard != 2)
            or model.dp_replicate != 1
            or train.data_backend != "grain"
            or train.grain_end_policy != "cycle"
            or train.grain_budget_policy != "exact"
            or train.val_streams
            or (not dp8_text and train.optimizer_name != "MuonAdamW")
            or (not dp8_text and train.muon_gather_mode)
            or model.compile
            or model.lora_rank is not None
            or train.chunked_loss
            or train.moe_bias_schedule
            or model.moe_aux_loss_coeff is not None
            or (not dp8_text and model.moe_load_balance_coeff is not None)
            or model.freeze_expert_bias
            or model.moe_top_k is not None
            or (not dp8_text and train.global_batch_size != 2 * train.local_batch_size)
            or (not dp8_text and not gpt and any(ff.load_balance_coeff for ff in experts))
            or saved_weighted is True
            or any(
                s.data_type != "text" or s.pack_strategy.value != "hard_truncate" or s.resolution_policy is not None
                for s in streams
            )
        )
    ):
        raise ValueError("Grain MoE requires a supported DP2 or DeepEP DP8 exact cycle text layout")
    dl, val = data_loaders(
        streams,
        train,
        model,
        path,
        spec,
        saved_target=saved_target,
        saved_pad=saved_pad,
        saved_weighted=saved_weighted,
        saved_streams=saved_streams,
        dump_folder=dump_folder,
        _causal_text=causal_text,
    )
    dl.moe = bool(experts)
    if dp8_text:
        dl.moe_world_size = 8
        dl.causal_rows = causal_text
    if phased:
        from dataclasses import replace

        from titaninfra.data.grain_workers import streams as resolve

        prefix = replace(
            dl,
            streams=[dl.streams[0].model_copy(update=dict(repeat=None, proportion=1.0))],
            steps=dl.calibration,
            mode="infinite",
            pinned=(),
            metadata_dir=None,
            calibration=0,
        )
        prefix.pinned = tuple(a.identity for a in resolve(prefix).values())
        dl.calibration = 0
        dl.prefix = prefix
    return dl, val


def bind_bundle(stream):
    if stream.remote is not None or not (Path(stream.local) / "manifest.json").is_file():
        return stream
    from titaninfra.data.grain_bundle import read_manifest

    manifest = read_manifest(Path(stream.local))
    identity = {key: manifest[key] for key in ("stream_id", "split")}
    if any(getattr(stream, key) not in (None, value) for key, value in identity.items()):
        raise ValueError("format, split or stream_id conflicts with bundle")
    return stream.model_copy(update=identity)


def data_loaders(
    streams,
    train,
    model,
    path,
    spec,
    *,
    saved_target=None,
    saved_pad=...,
    saved_weighted=...,
    saved_streams=None,
    dump_folder=None,
    _causal_text=False,
):
    """Build input pipelines independently of model training support."""
    from titaninfra.data.grain_workers import streams as resolve

    if train.grain_budget_policy == "cumulative" or train.grain_end_policy == "cycle":
        from titaninfra.config.data import validate_scheduling_combination

        validate_scheduling_combination(streams, train)
    label_vocab_size = _loss_vocab_size(spec)
    mini = model.family == "inkling2_loop"

    def resolve_group(group):
        resolved = []
        for s in group:
            if s.family not in (None, model.family):
                raise ValueError(f"Grain family must match {model.family}")
            if s.tokenizer_name not in (None, model.family):
                raise ValueError(f"Grain tokenizer_name must match {model.family}")
            if s.stream_id is None or s.split is None:
                s = bind_bundle(s)
            resolved.append(s.model_copy(update={"tokenizer_name": model.family, "family": model.family}))
        return resolved

    streams = resolve_group(streams)
    validation = resolve_group(train.val_streams or [])
    path = Path(path).resolve()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise ValueError(f"missing tokenizer asset {name}")
    files = tuple(
        str(path / name)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab_override.json",
        )
        if (path / name).is_file()
    )

    tokenizer = Processor(str(path), True)()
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
    if mini:
        from titaninfra.data.inkling2_tokenizer import validate_mini_tokenizer

        validate_mini_tokenizer(tokenizer, override=override)
        if spec.tok_embeddings.num_embeddings != spec.vocab_size or spec.vocab_size < len(tokenizer):
            raise ValueError("Inkling Mini embedding does not cover tokenizer IDs")
        if label_vocab_size != len(tokenizer):
            raise ValueError("Inkling Mini output vocabulary must match tokenizer IDs")
        if spec.image_token_id != 200054:
            raise ValueError("invalid Inkling Mini image placeholder")

    def processor(stream):
        if mini and stream.data_type == "text":
            from functools import partial

            from titaninfra.data.inkling2_tokenizer import MiniText

            return partial(MiniText, str(path))
        return Processor(str(path), stream.data_type == "messages", model.family, stream.add_bos_eos)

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

    def config(group, *, force_weighted=False, expected=None):
        for s in group:
            if s.resolution_policy and not mini:
                raise ValueError("Grain requires text-only assets")
            if not model.needs_packing and s.pack_strategy.value != "no_pack" and not _causal_text:
                raise ValueError("causal requires explicit no_pack")
            if s.data_type == "messages" and s.pack_strategy.value == "sentence_boundary":
                raise ValueError("cannot guarantee whole trajectories")
        cfg = GrainLoader.Config(
            streams=group,
            processors=[processor(s) for s in group],
            asset_files=[files] * len(group),
            label_vocab_size=label_vocab_size,
            spatial_merge_size=1 if mini else 2,
            pad_id=pad,
            seed=train.shuffle_seed,
            shuffle=False,
            num_workers=train.num_workers,
            prefetch=resolve_prefetch_depth(train),
            # Zero lets the worker derive the pipe budget from the data.
            max_bytes=train.grain_max_bytes or 0,
            max_pixels=train.grain_max_pixels or 0,
            device_memory_budget=train.grain_device_memory_budget,
            multimodal_worker_cpu_ratio=train.multimodal_worker_cpu_ratio,
            worker_cpu_cores=train.worker_cpu_cores,
            weighted=force_weighted or any(s.data_type == "messages" for s in group),
        )

        opened = resolve(cfg)
        if expected is not None:
            for i, (a, identity) in enumerate(zip(opened.values(), expected, strict=True)):
                if a.identity == identity:
                    continue
                # Older plans fingerprinted an omitted family before native tokenizer fallback.
                legacy = replace(a, config=a.config.model_copy(update={"family": None}))
                if legacy.identity != identity:
                    raise ValueError(f"Grain stream identity drift: {a.sid}")
                cfg.streams[i] = legacy.config
                opened[a.sid] = legacy
        for a in opened.values():
            a.boundaries()
            if (
                a.config.data_type == "messages"
                and not a.tokenizer.chat_template
                and not (override and override["action"])
            ):
                raise ValueError("missing chat template")
        cfg.pinned = tuple(a.identity for a in opened.values())
        cfg.pinned_logical = tuple(getattr(a.source, "logical", None) for a in opened.values())
        return cfg

    dl = config(streams, force_weighted=saved_weighted is True, expected=saved_streams)
    options = getattr(train, "block_metrics", None)
    if options is not None and options.enabled:
        if not dl.weighted:
            raise ValueError("block_metrics requires a Grain messages stream")
        dl.block_metrics = options
    if dump_folder is not None and any(s.choose or s.repeat for s in streams):
        from titaninfra.data.grain_metadata import check_directory

        dl.metadata_dir = str(check_directory(Path(dump_folder) / "grain-metadata", [*streams, *validation]))
    dl.global_batch_size = train.global_batch_size
    dl.saved_target = saved_target
    dl.shuffle = train.shuffle
    dl.steps = train.steps if "steps" in train.model_fields_set else None
    dl.mode = train.grain_end_policy
    dl.budget_policy = train.grain_budget_policy
    dl.calibration = getattr(train.moe_bias_schedule, "calibration_steps", 0)
    val = None
    if validation:
        val = DenseValidator.Config(
            freq=train.eval_freq,
            steps=train.eval_steps,
            dataloader=config(validation).for_validation(train.eval_steps),
        )
    if val and options is not None and options.enabled:
        if not val.dataloader.weighted:
            raise ValueError("block_metrics requires message validation")
        val.dataloader.block_metrics = options
    return dl, val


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
    config.optim.lr_scheduler.warmup_steps = resolve_warmup_steps(train, loader.main_steps)


class _GrainCapture:
    """Bridge TorchTitan's consecutive train_step and save_checkpoint calls."""

    _capture_stack = None
    _moe_markers = None

    def grain_train_step(self, fn, *args):
        step = self.num_completed_steps + 1
        if not grain_nsys.capturing(step):
            return fn(*args)
        self._input_wave = self._compute_wave = 0
        with ExitStack() as stack:
            stack.enter_context(grain_nsys.capture_step(step))
            if os.environ.get(grain_nsys.MOE_ENV) == "1":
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


def build(config, train, output, selection=None):
    from titaninfra.checkpointing.grain import GrainPhases, Transaction
    from titaninfra.data.grain_loader import _trainer_cp

    grain_nsys.check_kineto(train.enable_profiling)
    token = None

    class Engine(_GrainCapture, TitanInfraTrainingEngine):
        def __init__(self, *args, **kwargs):
            nonlocal token
            super().__init__(*args, **kwargs)
            ctx = self.parallelism_context
            if ctx.cp_enabled:
                token = _trainer_cp.set(ctx.get_mesh("cp").get_group())

        def initialize(self, *, extra_states, **kwargs):
            loader = extra_states["dataloader"]
            output.stack.callback(loader.close)
            self.grain_group = loader.group
            bind_schedule(config, train, loader)
            # TorchTitan constructs the main LR lambda from training.steps.
            config.training.steps = (loader.main if isinstance(loader, GrainPhases) else loader).main_steps
            super().initialize(extra_states=extra_states, **kwargs)
            if getattr(train, "vision_training", None) is not None or getattr(train, "freeze_params", None):
                from titaninfra.engine.vision_optimizer import bind_trainable_clipping

                local(self.grain_group, lambda: bind_trainable_clipping(self.optim))

        def _preprocess_microbatch_group(self, *args, **kwargs):
            return local(self.grain_group, super()._preprocess_microbatch_group, *args, **kwargs)

    class Trainer(TitanInfraTrainer):
        engine_cls = Engine

        def train_step(self, data_iterator):
            return self.engine.grain_train_step(update, self, dense_step, data_iterator)

    try:
        trainer = Trainer(config)
    finally:
        if token is not None:
            _trainer_cp.reset(token)
    if train.deterministic_training:
        from titaninfra.models.inkling2_loop.model import Inkling2Mini

        if isinstance(config.model, Inkling2Mini.Config):
            from titaninfra.models.inkling2_loop.attention import bind_deterministic_flex

            options = bind_deterministic_flex()
            logging.getLogger(__name__).info(
                "Mini deterministic training seed=%s FlexAttention=%s", train.seed, options
            )
    apply_calibration_schedule(trainer, train)
    loader = trainer.dataloader
    trainer.grain_target = loader.target
    trainer.grain_trim_alignment = getattr(train, "grain_trim_alignment", None)
    trainer.grain_key = loader.key if isinstance(loader, GrainPhases) else state(loader)["planner"]["key"]
    trainer.output = output
    trainer.transaction = Transaction(trainer, selection, train)
    loader.group.leader(lambda: manifest(trainer))
    return trainer


def state(loader):
    return json.loads(loader.state_dict()["data_plan"])


def manifest(trainer):
    from titaninfra.checkpointing.grain import GrainPhases

    output = trainer.output
    loader = trainer.dataloader
    dl = loader.main if isinstance(loader, GrainPhases) else loader
    physical = dict(
        dp=getattr(dl, "dp_size", dl.group.size),
        local_batch_size=dl.m,
        num_workers=dl.cfg.num_workers,
        prefetch=dl.cfg.prefetch,
    )
    if physical["dp"] != dl.group.size:
        physical.update(world_size=dl.group.size, cp=dl.group.size // physical["dp"])
    output.state["grain"] = dict(
        target=dl.target,
        seq_len=dl.size,
        main_steps=dl.main_steps,
        calibration=loader.calibration.main_steps if isinstance(loader, GrainPhases) else dl.cfg.calibration,
        warmup_steps=trainer.config.optim.lr_scheduler.warmup_steps,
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
    for scheduler in trainer.engine.optim.lr_schedulers.schedulers:
        if scheduler.last_epoch != step:
            raise ValueError("Grain scheduler step mismatch")
    return step


def local(group, fn, *args, **kwargs):
    """Agree on local exceptions without serializing device tensors."""
    values = []
    group.agree(lambda: values.append(fn(*args, **kwargs)))
    return values[0]


def loss_stats(parts, denominator):
    # Each rank's loss already uses the global denominator.
    if not denominator or sum(n for _, n in parts) != denominator or any(not math.isfinite(x) for x, _ in parts):
        raise ValueError("invalid Grain loss or denominator")
    return sum(x for x, _ in parts), max(x * denominator / n for x, n in parts if n)


def _tokens_seen(dl, u):
    from titaninfra.checkpointing.grain import GrainPhases

    loaders = (dl.calibration, dl.main) if isinstance(dl, GrainPhases) else (dl,)
    return sum(v[0] for loader in loaders for v in state(loader)["planner"]["trained"].values()) + u.global_input_tokens


def dense_step(trainer, it, u, lr):
    from titaninfra.checkpointing.grain import GrainPhases

    engine = trainer.engine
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
            metrics.reset()
            trainer._local_num_flops_since_last_log = 0
        return log

    log = group.agree(begin)
    with grain_nsys.phase("draw"):
        batches = [[next(it)] for _ in range(u.gas)]
    alignment = getattr(trainer, "grain_trim_alignment", None)
    executed_slots = u.physical_slots

    def prepare():
        nonlocal executed_slots
        if sum(int(b.routing_token_counts.sum()) for (b,) in batches) != u.rank_inputs[dp_rank]:
            raise ValueError("local input count drift")
        if sum(int(b.loss_token_counts) for (b,) in batches) != u.rank_losses[dp_rank]:
            raise ValueError("local label count drift")
        inputs = batches
        if alignment is not None:
            from titaninfra.data.grain_trim import trim_microbatch_groups

            inputs, stats = trim_microbatch_groups(batches, loader=dl, update=u, alignment=alignment)
            # Every rank derives the same per-wave widths from the shared plan.
            # The loader keeps its sealed full rows for commit and replay.
            executed_slots = stats["executed_slots_per_rank"] * len(u.rank_inputs)
            if not u.global_input_tokens <= executed_slots <= u.physical_slots:
                raise ValueError("Grain executed slots disagree with the global input budget")
        return dict(
            microbatch_groups=inputs,
            global_loss_token_counts=torch.tensor(u.global_loss_tokens, device=engine.device),
            global_routing_token_counts=torch.tensor([u.global_input_tokens], device=engine.device),
        )

    # Errors in distributed model execution escape to torchrun. Never try a
    # recovery collective against a peer still inside forward/backward.
    def prepared_inputs():
        with grain_nsys.phase("validate_trim"):
            return local(group, prepare)

    options = getattr(getattr(dl, "cfg", None), "block_metrics", None)
    blocks = None
    if options is not None and options.enabled:
        from titaninfra.data.block_metrics import BlockWindow

        # Validation ends the native throughput window even if no training
        # report was due. Block statistics must use the same token interval.
        if not hasattr(trainer, "_grain_blocks") or (
            metrics.step_last_log == completed and trainer._grain_blocks.sums is not None
        ):
            trainer._grain_blocks = BlockWindow(options)
        blocks = trainer._grain_blocks
        with blocks.capture():
            result = engine.forward_backward(**prepared_inputs())
    else:
        result = engine.forward_backward(**prepared_inputs())

    optim = engine.optim

    def preflight():
        # TorchTitan queues device copies at log_async. Flush the previous
        # window after this forward/backward, including on non-logging steps.
        # Reuse the existing rank agreement before entering gradient clipping.
        with grain_nsys.phase("metrics_flush"):
            metrics.flush()
        if not getattr(engine.checkpointer, "load_only", False):
            with grain_nsys.phase("staging_wait"):
                engine.checkpointer.maybe_wait_for_staging()
        if optim._is_first_step_call and engine.device.type == "cuda":
            torch.cuda.synchronize(engine.device)
            torch.cuda.empty_cache()
        optim._is_first_step_call = False
        return torch.isfinite(engine.loss).all().int(), optim.parallelism_context.get_optional_mesh("loss")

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

    def optimize():
        with grain_nsys.phase("finite_read"):
            if not bool(finite):
                raise RuntimeError("Nonfinite loss or gradient norm")
        optim.optimizers.step()
        optim.lr_schedulers.step()
        if optim.ema is not None:
            optim.ema.step(completed + 1)

    with grain_nsys.phase("optimizer"):
        local(group, optimize)
    engine.num_completed_steps = completed + 1

    def accumulate():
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
        with grain_nsys.phase("loss_read"):
            return float(result.loss), dp_rank, trainer._local_num_flops_since_last_log

    with grain_nsys.phase("metrics_collect"):
        parts = group.collect(accumulate)
    # CP shards contribute partial loss but share one pre-shard DP label count.
    by_dp = [0.0] * len(u.rank_losses)
    for loss, owner, _ in parts:
        by_dp[owner] += loss
    avg, maximum = loss_stats(list(zip(by_dp, u.rank_losses, strict=True)), u.global_loss_tokens)
    if log:
        extra = blocks.flush() if blocks else {}
        window = trainer._grain_window
        extra.update({f"grain/window_{key}": value for key, value in window.items()})
        extra["grain/fill_ratio"] = window["inputs"] / window["slots"]
        if alignment is not None:
            extra["grain/executed_fill_ratio"] = window["inputs"] / window["executed_slots"]
            extra["grain/trimmed_slots"] = window["slots"] - window["executed_slots"]

        def report():
            # loss_stats has already reduced the scalars on the host. Keep
            # those values on CPU and let the processor stage the device norm.
            metrics.log_async(
                completed + 1,
                torch.tensor(avg, dtype=torch.float64, device="cpu"),
                torch.tensor(maximum, dtype=torch.float64, device="cpu"),
                norm,
                extra_metrics={"n_tokens_seen": _tokens_seen(trainer.dataloader, u), **lr, **extra},
                num_flops=sum(f for _, _, f in parts) / group.size,
                trace_scalars={"global_valid_tokens": torch.tensor(u.global_loss_tokens, device="cpu")},
            )

        with grain_nsys.phase("metrics_report"):
            local(group, report)


def update(trainer, step, it):
    if getattr(trainer, "grain_failed", False):
        raise RuntimeError("cannot reuse failed attempt")
    trainer.grain_failed = True
    from titaninfra.checkpointing.grain import GrainPhases

    dl = trainer.dataloader
    expected = dl.group.agree(lambda: trainer.engine.num_completed_steps)
    if isinstance(dl, GrainPhases):
        dl = dl.next_loader(expected)
        if dl is None:
            raise RuntimeError("Grain exhausted early or out of step")
        expected = dl.index
    with grain_nsys.phase("prepare_step"):
        u = dl.prepare_step()
    if u is None or u.step != expected:
        raise RuntimeError("Grain exhausted early or out of step")
    trainer.gradient_accumulation_steps = u.gas
    lr = dl.group.agree(trainer.engine.optim.lr_schedulers.get_metrics)
    step(trainer, it, u, lr)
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
    rows = {k: 0 for k in u.per_stream}
    for row in dl.pending.rows:
        rows[row.stream_id] += 1
    refs = dl.planner.refs if dl.group.rank == 0 else ()
    with grain_nsys.phase("commit"):
        dl.commit(u.step)
    with grain_nsys.phase("record"):
        dl.group.leader(lambda: record(trainer, u, weight, lr, rows, refs))
    trainer.grain_failed = False


def coordinates(refs, streams):
    spans = {k: [] for k in streams}
    sources = {}
    rows = []
    first = refs[0].row.row_id
    for ref in refs:
        sid = ref.row.stream_id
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
    return spans, dict(first_row=first, sources=sources, rows=rows)


def record(trainer, u, weight, lr, rows, refs):
    from titaninfra.checkpointing.grain import GrainPhases

    spans, coords = coordinates(refs, u.per_stream)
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
        **asdict(u),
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
    event["logical"] = logical(event)
    remember(tx.seen, step_id, event["logical"])
    trainer.events.write(json.dumps(event, allow_nan=False) + "\n")
    trainer.events.flush()
    with grain_nsys.phase("fsync"):
        os.fsync(trainer.events.fileno())


def eval_loss(model, batch, loss_fn, context, parallelism, group=None):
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
    predictions = model(inputs, **kwargs)

    def evaluate():
        loss, _ = loss_fn(predictions, labels, **loss_kwargs)
        weights = loss_kwargs.get("loss_weights")
        return float(loss), float((labels.ne(-100) if weights is None else weights).sum())

    return local(group, evaluate)


class DenseValidator(Validator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        pass

    @torch.no_grad()
    def validate(self, model_parts, step):
        (model,) = model_parts
        modes = [(m, m.training) for m in model.modules()]
        dl = self.dl_config.build(
            dp_world_size=self.dp_world_size,
            dp_rank=self.dp_rank,
            tokenizer=self.tokenizer,
            max_context_length=self.seq_len,
            num_tokens_per_microbatch=self.num_tokens_per_microbatch,
            vision_processor=self.vision_processor,
        )
        try:
            local(dl.group, model.eval)
            local(dl.group, self.metrics_processor.reset)
            device = local(dl.group, lambda: next(model.parameters()).device)
            from contextlib import nullcontext

            from titaninfra.data.block_metrics import BlockWindow

            options = getattr(self.dl_config, "block_metrics", None)
            blocks = BlockWindow(options) if options and options.enabled else None
            total = weight = inputs = labels = 0
            for batch in dl:
                inputs += dl.info.global_input_tokens
                labels += dl.info.global_loss_tokens
                with self.parallelism_context.activate_spmd(), blocks.capture() if blocks else nullcontext():
                    loss, w = eval_loss(
                        model,
                        local(dl.group, batch.to_input_dict, device),
                        self.loss_fn,
                        self.parallelism_context,
                        self.parallelism,
                        dl.group,
                    )
                total += float(loss)
                weight += w
            if dl.index != self.config.steps or not labels:
                raise ValueError("invalid Grain validation horizon")
            numerator, weights = map(sum, zip(*dl.group.collect(lambda: (total, weight)), strict=True))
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
                extra_metrics={"validation_metrics/weight_sum": weights, **(blocks.flush("eval_") if blocks else {})},
            )
        finally:
            from torch.distributed.fsdp import FSDPModule

            def reshard():
                # No backward follows validation to re-register the optimizer's shards.
                for module, _ in reversed(modes):
                    if isinstance(module, FSDPModule):
                        module.reshard()

            try:
                local(dl.group, reshard)
            finally:
                for m, training in modes:
                    m.training = training
                dl.close()
