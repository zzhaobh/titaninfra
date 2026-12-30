"""Resolve forward/backward graph capture before either engine starts training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from titaninfra.config.data import StreamConfig
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.config.train import TrainConfig
    from titaninfra.data.grain_loader import GrainLoader, Update

GraphMode = Literal["auto", "off", "all_groups", "per_group"]


@dataclass(frozen=True, slots=True)
class Execution:
    """A single decision for TorchTitan's mutually constrained training flags."""

    mode: Literal["off", "all_groups", "per_group"]
    reason: str
    preprocess_microbatch_groups_lazily: bool
    pending: bool = False

    @property
    def disable_accelerator_graphs(self) -> bool:
        return self.mode == "off"

    @property
    def accelerator_graph_per_microbatch_group(self) -> bool:
        return self.mode == "per_group"


def requested_rollout_slots(rl: RLConfig) -> int:
    """Graph admission runs before automatic global batch sizing, including on nested edits."""
    return rl.algorithm.group_size * rl.algorithm.num_prompts_per_step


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
    return rl.environment.max_turns == 1 and requested_rollout_slots(rl) <= dp * model.num_pp_microbatches


def _rl_graph_blocker(rl: RLConfig, per_group: bool) -> str | None:
    """Keep intermediate policy passes, variable inputs and replay hooks eager."""
    if rl.stream_training is not None:
        return "stream_training requires eager gradient accumulation"
    if rl.packed_trim_alignment is not None:
        return "packed_trim_alignment can change the packed width between groups"
    if rl.mtp is not None:
        return "mtp collects draft inputs or counts eligible policy actions per prediction depth"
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
    """Predict the registry owner's multimodal_encoder_fqns without importing model code.

    This is a preflight guard only. A bound spec supplies the actual encoder
    declaration, including for new architectures with different naming rules.
    """
    if model is None:
        return False
    family = getattr(model, "family", None)
    flavor = getattr(model, "flavor", "").removesuffix("_titaninfra")
    # Explicit variants have the same meaning across local registries.
    if flavor.endswith("_mm"):
        return True
    if flavor.endswith("-text"):
        return False

    # Bare registry aliases are the exceptions. In particular Qwen3.5's
    # historical public names resolve to its *_mm factories, unlike calling
    # build_model_config directly. Qwen3.6/3.8 reuse those vision factories.
    if family in ("inkling2_loop", "qwen3_5", "qwen3_6"):
        return True
    if family == "qwen3_8":
        return flavor in ("debugmodel", "debugmodel_moe", "27B")
    if family == "qwen3_8_flash_next":
        return flavor == "125B-A6B"
    # K2.7 shares a language tower between Kimi-VL and text-only Moonlight.
    if family == "kimi_k2_7":
        return flavor in ("debugmodel", "Kimi-VL-A3B", "Kimi-K2.5")
    return False


def supports_grain_aux(model: ModelConfig) -> bool:
    """Select the same decoder path for an active objective and its zero/omitted controls."""
    from ._moe_balance import get_moe_balance

    balance = get_moe_balance(model.family)
    return balance.aux_coeff is not None and balance.aux_scope == "sequence"


def validate_grain_aux(model: ModelConfig, train: TrainConfig) -> None:
    """Check the native decoder separately from its optional document routing loss."""
    from ._grain import supports_grain_adamw_freeze

    partitioned = model.tp > 1 or model.cp > 1
    block_muon = (
        train.optimizer.name == "MuonAdamW"
        and not train.optimizer.muon_gather_mode and not train.optimizer.muon_include_router
        and not model.moe_aux_loss_coeff and not partitioned
    )
    if (
        not supports_grain_aux(model)
        or not train.uses_grain
        or model.pp != 1 or model.ep < model.tp
        or (partitioned and (model.moe_aux_loss_coeff or train.val_streams or train.freeze_params))
        # With the auxiliary objective disabled, the decoder uses native
        # expert dispatch and bias updates. The hook's local denominator
        # has only been verified without sharded expert routing.
        or (model.ep > 1 and (model.moe_aux_loss_coeff or model.ep_backend not in ("standard", "deepep")))
        or (model.attn_backend, model.attn_mask_type) != ("flex", "block_causal")
        or model.compile
        or model.lora is not None
        or (train.freeze_params and not supports_grain_adamw_freeze(model, train))
        or not (train.optimizer.name == "AdamW" or block_muon)
        or train.mtp is not None
        or train.grain_phased
        or train.torchtitan_overrides
        or train.use_torchtitan_npu
    ):
        raise ValueError(
            "Grain model.moe_aux_loss_coeff requires per-document routing, block_causal Flex, "
            "PP=1, EP>=TP and eager execution without MTP, LoRA or engine overrides. "
            "A positive coefficient requires AdamW, TP=CP=EP=1 and no parameter freezing. "
            "With it disabled use standard EP or DeepEP. TP/CP training requires AdamW without validation or "
            "freezing. Legacy BlockMuon requires TP=CP=1 without router updates by Muon."
        )


def _grain_graph_blocker(train: TrainConfig, model: ModelConfig | None, mode: GraphMode) -> str | None:
    """Check a complete update for all_groups and a single physical group for per_group."""
    explicit_steps = "steps" in train.model_fields_set
    if train.grain_budget_policy == "cumulative":
        if mode == "all_groups":
            return "train.data_loading='streaming' needs exact budgets for all_groups. Use per_group for cumulative"
        if (train.grain_end_policy, explicit_steps) not in (("infinite", True), ("strict", False)):
            return "Grain cumulative replay requires infinite with explicit steps or strict with automatic steps"
    elif train.grain_end_policy == "strict" and mode == "auto":
        return "train.data_loading='streaming' cannot guarantee full rows for strict no_pack"
    elif not train.exact_grain_loop and not (
        train.grain_end_policy == "strict" and explicit_steps and train.global_batch_size > 0
    ):
        return (
            "train.data_loading='streaming' needs exact looping text rows or strict no_pack "
            "with explicit steps and a positive global_batch_size"
        )
    if train.val_streams:
        return "train.val_streams requires eager Grain validation"
    if train.grain_trim_alignment is not None:
        return "train.grain_trim_alignment can change the width between groups"
    if (
        train.optimizer.name != "AdamW" or train.freeze_params or train.vision_training is not None
        or train.moe_bias_schedule is not None or train.torchtitan_overrides or train.use_torchtitan_npu
    ):
        return "Grain capture requires ordinary dense AdamW training without overrides or calibration"

    from .schedule import resolve_schedule

    schedule = resolve_schedule(train)
    probes = schedule.diagnostics
    # UpdateDispatch reads norms and SV snapshots after the journal commit,
    # outside the captured forward/backward. In-step observers still need eager.
    if probes.block_metrics.enabled or probes.moe_health.enabled:
        return "train.logging.diagnostics requests eager probes"
    if model is not None:
        from ._decoder import dense_gqa_decoder

        if (model.attn_backend, model.attn_mask_type) != ("flex", "block_causal"):
            return "Grain capture requires model.attn_backend='flex' and model.attn_mask_type='block_causal'"
        if (model.tp, model.cp, model.pp, model.ep, model.num_pp_microbatches) != (1, 1, 1, 1, 1):
            return "Grain capture requires TP=CP=PP=EP=1 and one microbatch per group"
        if not dense_gqa_decoder(model) or model.lora is not None or model.cpu_offload:
            return "Grain capture requires a dense text decoder without LoRA or CPU offload"
    return None


def _grain_stream_blocker(train: TrainConfig, streams: list[StreamConfig], weighted: bool) -> str | None:
    if weighted or not streams:
        return "Grain accelerator_graph requires dense unweighted text"
    if train.grain_budget_policy == "cumulative":
        from .data import is_finite_text_quota, is_sentence_schedule

        if is_sentence_schedule(streams, train.grain_end_policy) or (
            train.grain_end_policy == "strict" and is_finite_text_quota(streams)
            and streams[0].pack_strategy.value == "hard_truncate"
        ):
            return None
        return "Grain cumulative per_group requires unweighted sentence_boundary text or finite hard_truncate text"
    if train.grain_end_policy != "strict":
        from .data import grain_full_row_layout

        if not grain_full_row_layout(streams, train.grain_end_policy, train.grain_budget_policy):
            return "Grain accelerator_graph requires dense unweighted hard_truncate text with full looping rows"
        return None
    if len(streams) != 1:
        return "Grain accelerator_graph requires a single strict no_pack stream"
    if any(
        stream.data_type != "text" or stream.pack_strategy.value != "no_pack"
        or stream.resolution_policy is not None or stream.choose is not None or stream.repeat is not None
        for stream in streams
    ):
        return "Grain accelerator_graph requires dense unweighted no_pack text without media or quotas"
    return None


def uses_grain_graph(train: TrainConfig, execution: Execution | None = None) -> bool:
    """Only a bound automatic decision or an explicit replay request needs graph layout checks."""
    requested = getattr(train, "accelerator_graph", "off")
    if execution is not None:
        if requested != "auto" and requested != execution.mode:
            raise ValueError("Grain accelerator_graph disagrees with the resolved execution")
        return not execution.disable_accelerator_graphs
    return requested in ("all_groups", "per_group")


def validate_grain_graph_streams(
    train: TrainConfig, streams: list[StreamConfig], *, profile: str, weighted: bool = False,
    execution: Execution | None = None,
) -> None:
    """Reject ineligible streams before opening their indexes, including weighted restores."""
    if not uses_grain_graph(train, execution):
        return
    if profile != "dense":
        raise ValueError("Grain accelerator_graph requires dense unweighted text")
    if reason := _grain_stream_blocker(train, streams, weighted):
        raise ValueError(reason)


@dataclass(frozen=True, slots=True)
class GrainGraph:
    """A fixed physical width. Only cumulative per_group derives its count on each update."""

    mode: str
    groups: int | None
    target: int
    local_batch_size: int
    seq_len: int
    dp: int
    fsdp_defer_gradient_reduction: bool

    def __post_init__(self) -> None:
        if (
            self.mode not in ("all_groups", "per_group")
            or any(type(n) is not int or n <= 0 for n in (self.dp, self.local_batch_size, self.seq_len, self.target))
            or self.target % self.seq_len
            or type(self.fsdp_defer_gradient_reduction) is not bool
        ):
            raise ValueError("Invalid Grain accelerator_graph mode or whole-row dimensions")
        if self.mode == "per_group" and self.fsdp_defer_gradient_reduction:
            raise ValueError("Grain per_group conflicts with fsdp_defer_gradient_reduction")
        if self.groups is None:
            if self.mode != "per_group":
                raise ValueError("Grain all_groups requires a fixed group count")
        elif type(self.groups) is not int or self.groups != self._groups_for(self.target // self.seq_len):
            raise ValueError("Grain accelerator_graph group count disagrees with the whole-row target")

    def _groups_for(self, rows: int) -> int:
        wave = self.dp * self.local_batch_size
        return (rows + wave - 1) // wave

    def validate_counts(self, update: Update) -> None:
        """Validate actual placement on live and journaled updates. Grain owns cross-step token debt."""
        rows = len(update.row_hashes)
        groups = self._groups_for(rows)
        slots = groups * self.dp * self.local_batch_size * self.seq_len
        inputs, labels = update.global_input_tokens, update.global_loss_tokens
        per_rank = update.rank_inputs
        losses = update.rank_losses
        counts = (
            update.gas, inputs, labels, update.global_trajectories, update.in_row_padding,
            update.dummy_slots, update.physical_slots, *per_rank, *losses,
        )
        if (
            any(type(n) is not int for n in counts)
            or not rows or update.gas != groups or update.physical_slots != slots
            or not 0 < labels <= inputs <= rows * self.seq_len or update.global_trajectories
            or update.in_row_padding != rows * self.seq_len - inputs
            or update.dummy_slots != slots - rows * self.seq_len
            or self.groups is not None and (
                groups != self.groups or inputs != self.target or labels != self.target or update.in_row_padding
            )
        ):
            raise ValueError("Grain accelerator_graph group count or whole-row budget changed")
        # place_rows assigns one real row per rank in every full stripe.
        # Only the ranks in the final stripe can need one extra row.
        stripes, extra = divmod(rows, self.dp)
        if (
            len(per_rank) != self.dp or len(losses) != self.dp
            or sum(per_rank) != inputs or sum(losses) != labels
            or any(not 0 <= y <= x for x, y in zip(per_rank, losses, strict=True))
            or any(not stripes <= n <= (stripes + 1) * self.seq_len for n in per_rank)
            or sum(n > stripes * self.seq_len for n in per_rank) > extra
            or sum(n > stripes for n in per_rank) < extra
        ):
            raise ValueError("Grain accelerator_graph group count disagrees with per-rank whole-row placement")

    def validate_update(self, update: Update, inputs: list[list[Any]], *, stream_loss: bool = False) -> None:
        """Check the delivered groups in the existing pre-forward vote, without reading tensor values."""
        from titaninfra.data.grain_loader import validate_graph_inputs

        self.validate_counts(update)
        if len(inputs) != update.gas:
            raise ValueError("Grain accelerator_graph group count or whole-row budget changed")
        validate_graph_inputs(inputs, width=self.local_batch_size * self.seq_len, stream_loss=stream_loss)


def _grain_graph(
    train: TrainConfig, model: ModelConfig | None, *, dp: int, target: int, execution: Execution | None = None
) -> GrainGraph:
    from titaninfra.planning.inputs import bind_target

    if model is None or not train.uses_grain or not uses_grain_graph(train, execution):
        raise ValueError("A Grain accelerator_graph requires a paired model and a resolved graph mode")
    execution = execution or resolve_execution(train, model)
    if target is None or bind_target(
        train.seq_len, train.global_batch_size, dp=dp, local_batch_size=train.local_batch_size, saved=target
    ) % train.seq_len:
        raise ValueError("Grain accelerator_graph requires a bound whole-row token target")
    width = dp * train.local_batch_size * train.seq_len
    groups = None if train.grain_budget_policy == "cumulative" else (target + width - 1) // width
    return GrainGraph(
        execution.mode, groups, target, train.local_batch_size, train.seq_len, dp, model.fsdp_defer_gradient_reduction
    )


def grain_graph_schedule(
    train: TrainConfig, model: ModelConfig | None, *, dp: int, target: int, execution: Execution | None = None
) -> dict[str, object]:
    """Seal the resolved replay layout, preserving existing eager checkpoint identities."""
    if not uses_grain_graph(train, execution):
        return {}
    return {"accelerator_graph": asdict(_grain_graph(train, model, dp=dp, target=target, execution=execution))}


def bind_grain_graph(
    engine: Any, train: TrainConfig, model: ModelConfig | None, loader: GrainLoader, *,
    execution: Execution | None = None,
) -> GrainGraph | None:
    """Bind the live post-initialization TorchTitan flags and the resolved Grain loader."""
    if not uses_grain_graph(train, execution):
        return None
    from titaninfra.monitoring.stream_loss import resolve_stream_loss

    layout = _grain_graph(train, model, dp=loader.dp_size, target=loader.target, execution=execution)
    cfg = loader.cfg
    validate_grain_graph_streams(
        train, cfg.streams, profile="moe" if cfg.moe else "dense", weighted=loader.weighted, execution=execution
    )
    if (
        cfg.budget_policy != train.grain_budget_policy or cfg.mode != train.grain_end_policy
        or (cfg.mode == "infinite" and cfg.budget_policy == "exact" and cfg.saved_rollover == "legacy")
        or cfg.validation or cfg.calibration
        or cfg.varlen or cfg.num_mtp_layers or cfg.block_metrics is not None or loader.mm
        or cfg.stream_loss_ids != resolve_stream_loss(cfg.streams, train, model, execution=execution).ids
        or (loader.m, loader.size, loader.pipeline_width) != (layout.local_batch_size, layout.seq_len, 1)
    ):
        raise ValueError("Grain accelerator_graph loader differs from the fixed whole-row layout")
    training = engine.config.training
    if (
        not engine._forward_backward_accelerator_graph_enabled
        or engine._accelerator_graph_per_microbatch_group_enabled != (layout.mode == "per_group")
        or engine.config.parallelism.fsdp_defer_gradient_reduction != layout.fsdp_defer_gradient_reduction
        or training.preprocess_microbatch_groups_lazily
        or training.num_tokens_per_microbatch_per_dp_rank != loader.m * loader.size
    ):
        raise ValueError("Grain accelerator_graph layout disagrees with the active TrainingEngine")
    return layout


def resolve_execution(
    train: TrainConfig,
    model: ModelConfig | None = None,
    *,
    rl: RLConfig | None = None,
    model_spec: Any = None,
    graphs_supported: bool | None = None,
    streams: list[StreamConfig] | None = None,
    weighted: bool = False,
    saved_schedule: Mapping[str, object] | None = None,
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
    if aux_coeff and model is not None:
        if train.uses_grain:
            validate_grain_aux(model, train)
        if (
            train.receives_rollouts
            or (model.pp, model.tp, model.cp) != (1, 1, 1)
            or getattr(model_spec, "mtp_layers", ())
            or getattr(model_spec, "num_mtp_layers", 0)
        ):
            raise ValueError(
                "Positive model.moe_aux_loss_coeff requires ordinary training with pp=tp=cp=1 and no MTP. "
                "Omit the coefficient to keep the original training loss."
            )
    if train.uses_grain and saved_schedule is not None:
        # Older eager checkpoints have no graph key. A saved capture must
        # pass the ordinary checks again, even when the new request is auto.
        if not isinstance(saved_schedule, Mapping):
            raise ValueError("Invalid saved Grain schedule")
        saved_mode = "off"
        if "accelerator_graph" in saved_schedule:
            saved = saved_schedule["accelerator_graph"]
            if not isinstance(saved, Mapping) or saved.get("mode") not in ("all_groups", "per_group"):
                raise ValueError("Invalid saved schedule.accelerator_graph")
            saved_mode = saved["mode"]
        if requested != "auto" and requested != saved_mode:
            raise ValueError("train.accelerator_graph conflicts with saved schedule.accelerator_graph")
        requested = saved_mode
        if requested == "off":
            return Execution("off", "restored Grain schedule uses eager execution", lazy)
    if requested == "off":
        return Execution("off", "train.accelerator_graph='off'", lazy)

    per_group = requested == "per_group" or (
        requested == "auto" and train.uses_grain and train.grain_budget_policy == "cumulative"
    )
    owner = getattr(model_spec, "_owner", None)
    encoders = getattr(model_spec, "multimodal_encoder_fqns", ()) or getattr(owner, "multimodal_encoder_fqns", ())

    blocker = None
    if aux_coeff:
        blocker = "positive model.moe_aux_loss_coeff requires eager per-document routing statistics"
    elif getattr(train, "mtp", None) is not None:
        blocker = "train.mtp collects draft inputs or counts eligible targets per prediction depth"
    elif lazy:
        blocker = "train.preprocess_microbatch_groups_lazily=True requires eager execution"
    elif train.uses_grain and (reason := _grain_graph_blocker(train, model, requested)):
        blocker = reason
    elif train.uses_grain and (streams is not None or weighted) and (
        reason := _grain_stream_blocker(train, streams or [], weighted)
    ):
        blocker = reason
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
        if train.uses_grain:
            if model is None or streams is None or graphs_supported is None:
                return Execution("off", "Grain auto awaiting model, streams and device support", lazy, pending=True)
            if per_group:
                return Execution("per_group", "auto selected fixed-width groups with a cumulative token budget", lazy)
        return Execution("all_groups", "auto selected a fixed group layout", lazy)
    if train.uses_grain and saved_schedule is not None:
        return Execution(requested, f"restored Grain schedule.accelerator_graph mode {requested!r}", lazy)
    return Execution(requested, f"train.accelerator_graph={requested!r}", lazy)
