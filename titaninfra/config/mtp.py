"""Shared multi-token prediction settings for ordinary and policy training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import (
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from titaninfra.config import _mtp_layout
from titaninfra.config._base import ConfigModel
from titaninfra.config._decoder import decoder_shape
from titaninfra.config.optimizer import AdamWConfig, DistMuonConfig, MuonAdamWConfig

if TYPE_CHECKING:
    from titaninfra.config.data import StreamConfig
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.config.train import TrainConfig

__all__ = ["DSparkConfig", "MTPConfig"]


class MTPConfig(ConfigModel):
    """Train the model’s fixed prediction heads or an independent draft.

    The model defines the prediction depths. For a separate decoder use
    DSparkConfig. The raw_model_path spelling remains readable for old
    recipes. Omit speculative to disable auxiliary training.
    """

    model_config = ConfigDict(frozen=True)

    raw_model_path: str | None = Field(
        default=None,
        strict=True, min_length=1, pattern=r"^/.*\S$",
        description="Detached drafts need the original config.json and mtp.safetensors. Omit for built-in heads.",
    )
    warm_start_path: str | None = Field(
        default=None, strict=True, pattern=r"^/.*\S$", exclude_if=lambda value: value is None,
        description=(
            "Absolute directory of a verified draft paired with the initial HF weights. "
            "Fresh Grain and RL runs import the FP32 decoder at step zero. Pair with the manifest SHA-256."
        ),
    )
    warm_start_manifest_sha256: str | None = Field(
        default=None, strict=True, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None,
        description=(
            "Trusted lowercase 64-digit SHA-256 of the offline draft manifest. Requires warm_start_path. "
            "The digest stays bound to the draft recipe and checkpoints across path relocation."
        ),
    )
    mtp_scale: float = Field(
        default=0.3, strict=True, gt=0, allow_inf_nan=False,
        description=(
            "Finite positive multiplier shared equally across prediction depths. "
            "For a detached draft only its decoder receives these gradients."
        ),
    )
    lr: float = Field(
        default=1e-5, strict=True, gt=0, allow_inf_nan=False,
        description=(
            "Base rate for prediction-only parameters. Built-in heads keep native rates unless specified with AdamW. "
            "Detached drafts default to 1e-5 for both matrix and AdamW groups before native scaling."
        ),
    )
    # Keep the schema-1 recipe digest and DCP identity of the original AdamW
    # defaults. Every nondefault value is included in the resolved config.
    beta1: float = Field(
        default=0.9, strict=True, ge=0, lt=1, allow_inf_nan=False, exclude_if=lambda value: value == 0.9,
        description="Draft AdamW first moment decay in [0, 1). Defaults to 0.9.",
    )
    beta2: float = Field(
        default=0.999, strict=True, ge=0, lt=1, allow_inf_nan=False, exclude_if=lambda value: value == 0.999,
        description="Draft AdamW second moment decay in [0, 1). Defaults to 0.999.",
    )
    eps: float = Field(
        default=1e-8, strict=True, gt=0, allow_inf_nan=False, exclude_if=lambda value: value == 1e-8,
        description="Finite positive stability term in the draft AdamW denominator. Defaults to 1e-8.",
    )
    weight_decay: float = Field(
        default=0.0, strict=True, ge=0, allow_inf_nan=False, exclude_if=lambda value: value == 0.0,
        description="Decoupled decay for private AdamW groups. DistMuon matrices retain native muon_weight_decay.",
    )
    max_grad_norm: float = Field(
        default=1.0, strict=True, gt=0, allow_inf_nan=False,
        description="Positive, finite global L2 clip bound on the averaged draft gradients only.",
    )
    anchors_per_microbatch: int = Field(
        default=4, strict=True, ge=1, le=64,
        description=(
            "Maximum selected anchors per rank per microbatch, 1–64. A higher cap improves potential coverage "
            "and may select different positions. It increases draft work without increasing anchor_chunk_size."
        ),
    )
    anchors_per_document: int | None = Field(
        default=None, strict=True, ge=1, le=32, exclude_if=lambda value: value is None,
        description=(
            "Optional 1–32 evenly spaced eligible anchors per packed document. None samples by microbatch. "
            "Bound the total by anchors_per_microbatch using Grain records per local microbatch "
            "or RL max_num_documents. "
            "The selector keeps each document's training positions stable when documents are repacked."
        ),
    )
    anchor_chunk_size: int = Field(
        default=1, strict=True, ge=1, le=32,
        description=(
            "Process 1–32 anchors per draft forward and backward, at most anchors_per_microbatch. This bounds "
            "context and vocabulary memory. Chunking does not change which anchors or depth counts are selected."
        ),
    )

    @property
    def detached(self) -> bool:
        """Only independent drafts load separate model assets."""
        return self.raw_model_path is not None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        data = handler(self)
        if self.detached:
            return data
        result = {k: v for k, v in data.items() if k == "mtp_scale"}
        # Explicit 1e-5 differs from inheriting the native head rate, even
        # in a compact export that normally elides scalar defaults.
        rate = prediction_lr(self)
        if (
            rate is not None
            and (info.include is None or "lr" in info.include)
            and not (info.exclude and "lr" in info.exclude)
        ):
            result["lr"] = rate
        return result

    @model_validator(mode="after")
    def _validate_draft_settings(self) -> MTPConfig:
        if not self.detached:
            extra = self.model_fields_set - {"mtp_scale", "raw_model_path", "lr"}
            if extra:
                raise ValueError(f"Separate draft settings require raw_model_path: {sorted(extra)}")
            return self
        if (self.warm_start_path is None) != (self.warm_start_manifest_sha256 is None):
            raise ValueError("warm_start_path and warm_start_manifest_sha256 must be provided together")
        if self.anchors_per_document is not None and self.anchors_per_document > self.anchors_per_microbatch:
            raise ValueError("anchors_per_document must be <= anchors_per_microbatch")
        if self.anchor_chunk_size > self.anchors_per_microbatch:
            raise ValueError("anchor_chunk_size must be <= anchors_per_microbatch")
        return self


class DSparkConfig(MTPConfig):
    """Train a detached decoder. Generation is a separate request."""

    raw_model_path: str = Field(
        strict=True, min_length=1, pattern=r"^/.*\S$", description="Original DSpark config and decoder directory."
    )
    draft_only: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description="Request a fully frozen offline target. Requires a qualified draft-only trainer.",
    )


def resolve_training_request(recipe: TrainConfig | RLConfig) -> None:
    """Resolve legacy requests while preserving their spelling for archive round trips."""
    fields = recipe.model_fields_set
    if "mtp" in fields and "speculative" in fields:
        raise ValueError("Specify only one of speculative and legacy mtp")
    legacy = "mtp" in fields
    request = recipe.mtp if legacy else recipe.speculative
    if legacy and isinstance(request, DSparkConfig) and request.draft_only:
        raise ValueError("draft_only cannot be represented by legacy mtp, use speculative")
    if request is not None and request.detached and not isinstance(request, DSparkConfig):
        request = DSparkConfig.model_validate(request.model_dump(exclude_unset=True))
    object.__setattr__(recipe, "speculative", request)
    if not legacy:
        object.__setattr__(recipe, "mtp", request)


def serialize_training_request(recipe: TrainConfig | RLConfig, values: dict[str, Any]) -> None:
    """A derived compatibility view must never create a second request on reload."""
    values.pop("speculative" if "mtp" in recipe.model_fields_set else "mtp", None)


def prediction_lr(mtp: MTPConfig | None) -> float | None:
    """Return an explicit rate for built-in head-only groups in the main optimizer."""
    if mtp is None or mtp.detached or "lr" not in mtp.model_fields_set:
        return None
    return mtp.lr


def resolve_mtp_optimizer(
    mtp: MTPConfig,
    optimizer: AdamWConfig | DistMuonConfig | MuonAdamWConfig | None,
) -> AdamWConfig | DistMuonConfig:
    """Resolve the private optimizer before the draft binds its own parameters.

    Ordinary callers pass the validated main optimizer. An explicit None
    selects the historical private AdamW contract for a verified legacy
    restore or its isolated reference. MuonAdamW also used that contract.
    """
    if not mtp.detached:
        raise ValueError("Built-in MTP heads belong to the main optimizer")
    # The replicated draft owns FP32 weights and slots. Keep the original
    # AdamW options for auxiliary groups and for schema-1 checkpoints.
    private = dict(
        lr=mtp.lr,
        beta1=mtp.beta1,
        beta2=mtp.beta2,
        eps=mtp.eps,
        weight_decay=mtp.weight_decay,
        state_dtype="fp32",
        implementation="for-loop",
    )
    if optimizer is None or isinstance(optimizer, (AdamWConfig, MuonAdamWConfig)):
        return AdamWConfig(**private)
    if not isinstance(optimizer, DistMuonConfig):
        raise ValueError("Detached MTP requires a validated AdamW, DistMuon or historical MuonAdamW optimizer")
    # The private local matrix path needs complete projections. Named
    # backbone matrices and hybrid update rules do not describe this decoder.
    if (
        not optimizer.has_matrix_threshold
        or not optimizer.muon_gather_mode
        or optimizer.muon_include_router
        or optimizer.muon_scale_factor != 0.2
    ):
        raise ValueError("Detached MTP DistMuon requires threshold-based complete matrices with scale 0.2")
    if (
        optimizer.dist_muon_ns_backend != "titaninfra"
        or optimizer.dist_muon_compile_ns
        or optimizer.muon_ns_dtype != "bf16"
    ):
        raise ValueError("Detached MTP DistMuon requires eager TitanInfra BF16 Newton-Schulz")
    # Preserve native matrix math. Backbone regexes, sharding and NCCL
    # transfer controls have no role in the replicated decoder.
    return DistMuonConfig(
        **private,
        muon_lr=mtp.lr,
        muon_momentum=optimizer.muon_momentum,
        muon_nesterov=optimizer.muon_nesterov,
        muon_ns_steps=optimizer.muon_ns_steps,
        muon_weight_decay=optimizer.muon_weight_decay,
        muon_min_ndim_size=optimizer.muon_min_ndim_size,
        muon_scale_factor=optimizer.muon_scale_factor,
        muon_ns_dtype=optimizer.muon_ns_dtype,
        muon_gather_mode=optimizer.muon_gather_mode,
        muon_include_router=optimizer.muon_include_router,
        dist_muon_compile_ns=False,
        dist_muon_ns_backend="titaninfra",
    )


def document_anchor_overflow(mtp: MTPConfig, documents: int) -> str | None:
    """Bound the local wave before physical rows are paired or compacted."""
    per_document = mtp.anchors_per_document
    if per_document is not None and documents * per_document > mtp.anchors_per_microbatch:
        return (
            f"{documents} documents × anchors_per_document={per_document} exceeds "
            f"anchors_per_microbatch={mtp.anchors_per_microbatch}"
        )
    return None


def _grain_document_limit(train: TrainConfig, streams: Sequence[StreamConfig]) -> int | None:
    """Bound documents in one local wave before any execution-only compaction."""
    from ._grain import uses_grain_record_batches
    from .data import PackStrategy

    if not train.uses_grain:
        return None
    # An unbound preflight can only check the local budget. At binding the
    # record planner fixes membership before deciding how many rows to execute.
    if not streams or uses_grain_record_batches(train, list(streams)):
        return train.local_batch_size
    # Independent rows with the original exact budget have no record plan.
    if train.grain_budget_policy == "exact" and all(s.pack_strategy == PackStrategy.NO_PACK for s in streams):
        return train.local_batch_size
    return None


def validate_mtp(
    model: ModelConfig,
    train: TrainConfig,
    mtp: MTPConfig,
    *,
    rl: bool = False,
    streams: Sequence[StreamConfig] = (),
) -> None:
    """Check the training objective without accessing the filesystem or importing model code."""
    if isinstance(mtp, DSparkConfig) and mtp.draft_only:
        if model.cpu_offload:
            # DSpark reads the resharded embedding and head after the target forward.
            raise ValueError("draft_only needs GPU-resident target projections. Set model.cpu_offload=False.")
        if (
            rl or not train.uses_grain or not model.freeze_expert_bias or model.lora is not None
            or train.vision_training is not None or train.moe_bias_schedule is not None
            or train.neftune_noise_alpha is not None or train.val_streams or train.grain_phased
            or not isinstance(train.optimizer, (AdamWConfig, DistMuonConfig))
        ):
            raise ValueError(
                "draft_only requires an offline Grain target with freeze_expert_bias=True, "
                "no target training hooks and a private AdamW or DistMuon optimizer"
            )
    if mtp.detached:
        # Grain flattens shifted rows with document resets and the original
        # label mask. RL and historical preload keep their single-row contract.
        two_rows = not rl and train.uses_grain and isinstance(train.optimizer, DistMuonConfig)
        if (
            not _mtp_layout.detached_draft(model) or model.dtype != "bf16"
            or train.local_batch_size not in ((1, 2) if two_rows else (1,))
            or train.async_checkpoint != "disabled"
        ):
            raise ValueError(
                "mtp requires detached BF16 Inkling-2-Mini with local_batch_size=1 "
                "(or 2 on DistMuon Grain) and synchronous checkpoints"
            )
        if not rl:
            if train.grain_trim_alignment is not None:
                raise ValueError("Detached mtp requires grain_trim_alignment=None")
            if mtp.warm_start_path is not None and not train.uses_grain:
                raise ValueError("Draft warm start requires Grain or RLConfig.mtp")
            if mtp.anchors_per_document is not None:
                documents = _grain_document_limit(train, streams)
                if documents is None:
                    raise ValueError("Grain anchors_per_document requires no_pack with a known local document count")
                if reason := document_anchor_overflow(mtp, documents):
                    raise ValueError(reason)
            if (
                (train.last_save_model_only and not (train.uses_grain and train.last_save_in_hf))
                or train.exclude_from_loading
                or (train.initial_load_path and train.initial_load_model_only and not train.initial_load_in_hf)
            ):
                raise ValueError("Detached mtp requires full DCP save and restore. HF initialization is supported.")
    else:
        if _mtp_layout.detached_draft(model):
            raise ValueError("Mini mtp requires raw_model_path for the detached draft")
        layout = _mtp_layout.prediction_layout(model, decoder_shape(model))
        # Only native AdamW has independent groups for built-in heads.
        # Keep legacy matrix group rates intact until those layouts qualify.
        if prediction_lr(mtp) is not None and not isinstance(train.optimizer, AdamWConfig):
            raise ValueError("Explicit built-in mtp.lr requires the native AdamW optimizer")
        if layout.block == "hybrid_full_attention":
            if any(stream.resolution_policy is not None for stream in (*streams, *(train.val_streams or ()))):
                raise ValueError("Hybrid mtp requires text-only training and validation. Omit resolution_policy.")
        if not rl and train.uses_grain:
            if layout.block == "hybrid_full_attention":
                # Grain's text worker must reset both the recurrence and full
                # attention. The builder verifies any declared embedding tie.
                if (
                    train.freeze_params != ["vision_encoder"]
                    or train.val_streams or model.attn_mask_type != "block_causal"
                ):
                    raise ValueError(
                        "Hybrid Grain mtp requires a block_causal text model, "
                        "freeze_params=['vision_encoder'] and no validation streams"
                    )
            if model.ep != 1:
                raise ValueError("Grain built-in mtp requires EP=1")
            if any(stream.resolution_policy is not None for stream in (*streams, *(train.val_streams or ()))):
                raise ValueError("Grain built-in mtp requires text-only training and validation")
        if model.moe_aux_loss_coeff:
            raise ValueError("Built-in mtp requires model.moe_aux_loss_coeff to be disabled")
        if model.fsdp_unshard_in_current_stream:
            raise ValueError("Built-in mtp requires fsdp_unshard_in_current_stream=False")
    if (model.tp, model.cp, model.pp) != (1, 1, 1) or model.compile:
        raise ValueError("mtp requires TP=CP=PP=1 and model.compile=False")


def prediction_depth(spec: Any) -> int:
    """Check a transformed training spec, including V4's declared number of predictors."""
    depth = len(getattr(spec, "mtp_layers", None) or ())
    declared = getattr(spec, "num_nextn_predict_layers", 1)
    if type(declared) is not int or depth < 1 or depth != declared:
        raise ValueError(f"Expected {declared!r} prediction layers for MTP, transformed model has {depth}")
    return depth


def materialized_prediction_depth(decoder: Any) -> int:
    """Count configured predictors, excluding compatibility-only state slots."""
    depth = len(getattr(decoder, "mtp_layers", None) or ())
    spec = getattr(decoder, "config", None)
    if not depth or (spec is not None and depth != prediction_depth(spec)):
        raise ValueError("Decoder did not materialize all configured prediction layers for MTP")
    return depth


def validate_prediction_updates(train: TrainConfig, decoder: Any, *, rl: bool) -> None:
    """Check the actual predictor names before training or during physical preflight."""
    import re

    depth = materialized_prediction_depth(decoder)

    from torchtitan.components.checkpointer.utils import canonical_fqn

    from titaninfra.config.train import compile_freeze_patterns

    freeze = compile_freeze_patterns(train.freeze_params or ())
    overrides = [(re.compile(k), v) for k, v in (train.optimizer.layer_lr_overrides or {}).items()]
    native_adamw = isinstance(train.optimizer, AdamWConfig)
    legacy_zero_lr = getattr(getattr(decoder, "_target_ownership", None), "legacy_zero_lr", False)
    inactive = set(range(depth))
    for raw_name, parameter in decoder.named_parameters():
        name = canonical_fqn(raw_name)
        if not name.startswith(("mtp_layers.", "mtp.")) or not parameter.requires_grad:
            continue
        # Live freezes already clear requires_grad. Custom RL uses raw names,
        # as do historical preload zero-LR rules in the native AdamW selector.
        freeze_name = raw_name if rl or (legacy_zero_lr and native_adamw) else name
        frozen = any(pattern.search(freeze_name) for pattern in freeze)
        if rl and frozen:
            continue
        # TorchTitan matches named_parameters() before canonicalizing checkpoint
        # keys. Matrix optimizers match canonical names. Only the final builder
        # sees every wrapper and can reject empty groups (including the tail).
        group_name = raw_name if native_adamw else name
        multiplier = next((rate for pattern, rate in overrides if pattern.search(group_name)), 0 if frozen else 1)
        if multiplier > 0:
            inactive.discard(int(name.split(".", 2)[1]))
            if not inactive:
                return
    if inactive:
        raise ValueError(
            f"Prediction layers {sorted(inactive)} have no trainable MTP parameters. "
            "Check train.freeze_params and train.optimizer.layer_lr_overrides."
        )


def _check_base_tokenizer(target: Path, profile: Path) -> None:
    """The Base SFT profile may add its message recipe, never borrow the draft's Chat tokenizer."""
    from titaninfra.data.inkling2_base import EOS, PAD, RECIPE, SPECIAL

    for name in ("chat_template.jinja", "chat_templates", "added_tokens.json", "vocab_override.json"):
        if (profile / name).exists() or (profile / name).is_symlink():
            raise ValueError(f"Mini Base SFT forbids {name}")
    raw = json.loads((target / "tokenizer_config.json").read_bytes())
    active = json.loads((profile / "tokenizer_config.json").read_bytes())
    if (
        not isinstance(raw, dict) or not isinstance(active, dict)
        or raw.get("eos_token") != SPECIAL[EOS] or raw.get("pad_token") != SPECIAL[PAD]
        or raw.get("chat_template") or active.pop("message_recipe", None) != RECIPE
        or active != raw
    ):
        raise ValueError(f"Mini Base SFT requires the target tokenizer with message_recipe={RECIPE!r}")
    for name in ("tokenizer.json", "generation_config.json", "special_tokens_map.json", "processor_config.json"):
        with (target / name).open("rb") as source, (profile / name).open("rb") as current:
            if hashlib.file_digest(source, "sha256").digest() != hashlib.file_digest(current, "sha256").digest():
                raise ValueError(f"Mini Base SFT must preserve the target {name}")


def _check_draft_target(train: TrainConfig, hf_ckpt_path: str | None, draft_text: dict) -> None:
    """Check the live target and draft's shared tensor geometry before reading model shards."""
    if train.resume_from or (train.initial_load_path and not train.initial_load_in_hf):
        return
    initial = train.initial_load_path or hf_ckpt_path
    if not initial or not (Path(initial) / "config.json").is_file():
        # Scratch, auto-selected DCP and missing HF inputs still use native checkpoint admission.
        return

    from titaninfra.data.inkling2_base import EOS, PAD, RECIPE

    target = Path(initial)
    config = json.loads((target / "config.json").read_bytes())
    if not isinstance(config, dict) or not isinstance(text := config.get("text_config"), dict):
        raise ValueError("Detached mtp requires an HF target text_config")
    profile = train.tokenizer_path or hf_ckpt_path
    if EOS not in (config.get("eos_token_id"), text.get("eos_token_id")):
        if profile and (path := Path(profile) / "tokenizer_config.json").is_file():
            active = json.loads(path.read_bytes())
            if isinstance(active, dict) and active.get("message_recipe") == RECIPE:
                raise ValueError("Mini Base tokenizer requires a Base target with matching EOS/PAD")
        return
    for key in ("hidden_size", "vocab_size", "unpadded_vocab_size", "num_hidden_layers", "loop_config"):
        if type(text.get(key)) is not type(draft_text[key]) or text[key] != draft_text[key]:
            raise ValueError(f"Detached mtp and target disagree on text_config.{key}")
    generation = json.loads((target / "generation_config.json").read_bytes())
    for item in (config, text, generation):
        if not isinstance(item, dict) or (item.get("eos_token_id"), item.get("pad_token_id")) != (EOS, PAD):
            raise ValueError("Mini Base model, text and generation EOS/PAD must agree")
    if not profile:
        raise ValueError("Mini Base SFT requires the target tokenizer profile")
    _check_base_tokenizer(target, Path(profile))


def validate_mtp_assets(
    mtp: MTPConfig | None, *, train: TrainConfig | None = None, hf_ckpt_path: str | None = None,
) -> None:
    """Inspect the detached decoder. Ordinary training also checks its pairing with the HF target."""
    if mtp is None or mtp.raw_model_path is None:
        return
    if isinstance(mtp, DSparkConfig) and mtp.draft_only:
        if train is None or not (hf_ckpt_path or (train.initial_load_path and train.initial_load_in_hf)):
            raise ValueError("draft_only requires the original frozen HF target")

    from titaninfra.speculative.checkpoint import MINI_CONFIG_SHA256, inspect_inkling2_draft

    try:
        assets = inspect_inkling2_draft(mtp.raw_model_path)
        if train is not None:
            # The decoder verifies the full mtp.safetensors payload once when loading its FP32 parameters.
            raw = (Path(mtp.raw_model_path) / "config.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != MINI_CONFIG_SHA256:
                raise ValueError("raw DSpark config SHA-256 differs")
    except OSError as exc:
        raise ValueError(f"Cannot read mtp.raw_model_path assets: {exc}") from exc
    if train is not None:
        try:
            _check_draft_target(train, hf_ckpt_path, assets.text_config)
        except OSError as exc:
            raise ValueError(f"Cannot read detached mtp target assets: {exc}") from exc
