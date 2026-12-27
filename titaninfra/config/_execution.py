"""Resolve forward/backward graph capture before either engine starts training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.config.train import TrainConfig

GraphMode = Literal["auto", "off", "all_groups", "per_group"]


@dataclass(frozen=True, slots=True)
class Execution:
    """A single decision for TorchTitan's mutually constrained training flags."""

    mode: Literal["off", "all_groups", "per_group"]
    reason: str
    preprocess_microbatch_groups_lazily: bool

    @property
    def disable_accelerator_graphs(self) -> bool:
        return self.mode == "off"

    @property
    def accelerator_graph_per_microbatch_group(self) -> bool:
        return self.mode == "per_group"


def _single_rl_group(rl: RLConfig) -> bool:
    """Prove a constant group count even if filtering removes prompts or siblings.

    A single-turn candidate contributes at most one document. First-fit packing
    cannot create more bins than documents. TorchTitan rounds the bin count up
    to a multiple of DP times the number of pipeline microbatches. Every nonempty
    update therefore has exactly one group if even the upper bound fits.
    """
    from titaninfra.config._pipeline import resolve_dp_degree

    model = rl.model
    try:
        dp = resolve_dp_degree(model, rl.resources.trainer_gpus, source="resources.trainer_gpus")
    except ValueError:
        # Historical recipes can still be inspected. Launch validates the
        # concrete trainer allocation independently of the capture policy.
        return False
    candidates = rl.algorithm.group_size * rl.algorithm.num_prompts_per_step
    return rl.environment.max_turns == 1 and candidates <= dp * model.num_pp_microbatches


def _rl_graph_blocker(rl: RLConfig, per_group: bool) -> str | None:
    """Keep intermediate policy passes, variable inputs and replay hooks eager."""
    if rl.stream_training is not None:
        return "stream_training requires eager gradient accumulation"
    if rl.packed_trim_alignment is not None:
        return "packed_trim_alignment can change the packed width between groups"
    if rl.mtp is not None:
        return "mtp collects draft training inputs during the forward pass"
    from titaninfra.config.schedule import resolve_schedule

    diagnostics = resolve_schedule(rl.train, rl=True).rl
    if diagnostics.logprob_ulp:
        return "train.logging.rl.logprob_ulp observes each loss call"
    if diagnostics.parity.mode != "off":
        return "train.logging.rl.parity.mode requires eager logprob observation"
    algorithm = rl.algorithm
    if algorithm.num_loss_chunks > 1:
        return "algorithm.num_loss_chunks > 1 runs backward separately for each loss chunk"
    if algorithm.tis is not None:
        return "algorithm.tis requires an old-policy pass"
    if algorithm.expert_replay.enabled:
        return "algorithm.expert_replay.enabled requires per-microbatch route consumption"
    if getattr(algorithm, "critic", None) is not None:
        return "algorithm.critic requires an eager value pass"
    if rl.generator.image_inputs:
        return "generator.image_inputs can change the image tensor shapes between groups"
    if rl.rollout.message_mask is not None:
        return "rollout.message_mask can add loss weights to only some groups"
    if not per_group and not _single_rl_group(rl):
        return (
            "RL packing cannot guarantee a fixed group count for this environment.max_turns, "
            "train.global_batch_size and resources.trainer_gpus"
        )
    return None


def declares_multimodal_encoder(model: ModelConfig | None) -> bool:
    """Recognize encoder-bearing factories before importing TorchTitan or building a model."""
    if model is None:
        return False
    family = getattr(model, "family", None)
    # Every registered local flavor of these families constructs a vision encoder.
    if family in ("inkling2_loop", "qwen3_5"):
        return True
    # K2.7 shares a language tower between Kimi-VL and text-only Moonlight.
    # TitanInfra's K3 registry exposes only text models, despite its optional vision class.
    if family == "kimi_k2_7":
        return model.flavor in ("debugmodel", "Kimi-VL-A3B", "Kimi-K2.5")
    if family == "muse_glimmer":
        return model.flavor in ("debugmodel_mm", "30B_mm")
    if family == "muse_spark":
        return model.flavor in ("debugmodel_mm", "816B-A42B_mm")
    return False


def resolve_execution(
    train: TrainConfig,
    model: ModelConfig | None = None,
    *,
    rl: RLConfig | None = None,
    model_spec: Any = None,
    graphs_supported: bool | None = None,
) -> Execution:
    """Check known constraints at each validation boundary without importing the accelerator runtime.

    Both engine builders supply the transformed model spec and the pinned
    engine's device probe. A config-only decision omits these runtime checks.
    """
    requested = train.accelerator_graph
    lazy = train.preprocess_microbatch_groups_lazily
    if model is None and rl is not None:
        model = rl.model
    aux_coeff = getattr(model, "moe_aux_loss_coeff", None)
    if rl is not None and aux_coeff is not None:
        raise ValueError("RL has no model.moe_aux_loss_coeff consumer. Omit this field, including zero.")
    if aux_coeff and (
        train.data_loading != "full_preload"
        or (model.pp, model.tp, model.cp) != (1, 1, 1)
        or getattr(model_spec, "mtp_layers", ())
        or getattr(model_spec, "num_mtp_layers", 0)
    ):
        raise ValueError(
            "Positive model.moe_aux_loss_coeff requires ordinary train.data_loading='full_preload' "
            "with pp=tp=cp=1 and no MTP. Omit the coefficient to keep the original training loss."
        )
    if requested == "off":
        return Execution("off", "train.accelerator_graph='off'", lazy)

    per_group = requested == "per_group"
    owner = getattr(model_spec, "_owner", None)
    encoders = getattr(model_spec, "multimodal_encoder_fqns", ()) or getattr(owner, "multimodal_encoder_fqns", ())

    blocker = None
    if aux_coeff:
        blocker = "positive model.moe_aux_loss_coeff requires eager per-document routing statistics"
    elif lazy:
        blocker = "train.preprocess_microbatch_groups_lazily=True requires eager execution"
    elif train.uses_grain:
        blocker = "train.data_loading='streaming' uses dynamic microbatch groups"
    elif model is not None and per_group and model.fsdp_defer_gradient_reduction:
        blocker = "model.fsdp_defer_gradient_reduction=True conflicts with reduction on every group replay"
    elif model is not None and model.ep > 1:
        blocker = "model.ep > 1 requires eager expert dispatch"
    elif rl is not None and (reason := _rl_graph_blocker(rl, per_group)) is not None:
        blocker = reason
    elif encoders or (model_spec is None and declares_multimodal_encoder(model)):
        blocker = "model.name selects a model with multimodal_encoder_fqns"
    elif (
        getattr(model, "family", None) == "kimi_vl"
        or getattr(owner, "vision_parameter_layout", None) is not None
        or getattr(model_spec, "vision_parameter_layout", None) is not None
    ):
        # The local Kimi-VL decoder owns a bare MoonViT tower. Even text
        # batches test a device scalar in Python to reject orphan placeholders.
        blocker = "model.name selects a vision tower with data-dependent input checks"
    elif model is not None and model.attn_backend == "varlen" and (rl is None or rl.max_num_documents is None):
        # TorchTitan validates fixed-size document offsets for both capture modes.
        # Only the RL batcher currently forwards a document bound to TrainingEngine.
        blocker = "model.attn_backend='varlen' needs max_num_documents for fixed-shape document offsets"
    if blocker is None and graphs_supported is False:
        blocker = "the current TorchTitan build or device does not support accelerator graphs"

    if blocker is not None:
        if requested != "auto":
            raise ValueError(
                f"train.accelerator_graph={requested!r} cannot run because {blocker}. "
                "Set train.accelerator_graph='off'."
            )
        return Execution("off", f"auto disabled capture because {blocker}", lazy)
    if requested == "auto":
        return Execution("all_groups", "auto selected a fixed group layout", lazy)
    return Execution(requested, f"train.accelerator_graph={requested!r}", lazy)
