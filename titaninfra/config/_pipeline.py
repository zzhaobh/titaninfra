"""Pipeline constraints shared by the TorchTitan 0.5 training adapters.

Keep recipe validation independent of torch. The split follows
torchtitan.distributed.pipeline_parallel and the concrete schedule names
and microbatch requirements follow torch.distributed.pipelining in 2.16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    from titaninfra.config.data import StreamConfig
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.config.train import TrainConfig


_SINGLE = {"1f1b", "gpipe"}
_INTERLEAVED = {"interleaved1f1b", "interleavedzerobubble"}
_V_SHAPED = {"zbvzerobubble", "dualpipev"}
_SCHEDULES = _SINGLE | _INTERLEAVED | _V_SHAPED | {"loopedbfs"}

# The production flavor consumes this value too. Recipe validation must not
# import the TorchTitan model or depend on an allocated trainer world.
MINI_NUM_EXPERTS: Final = 128
KIMI_VL_A3B_NUM_EXPERTS: Final = 64


# Only constrain decoders whose factories and CP transforms are known here.
# A custom model can implement its own token permutation and attention backend.
_HYBRID_CP = {"kimi_k3", "qwen3_6", "qwen3_8"}
_FLEX_CP = _HYBRID_CP | {"qwen2_5", "qwen3", "llama3", "gpt_oss", "deepseek_v3", "kimi_vl", "kimi_k2_7"}
_HEADTAIL_CP = _FLEX_CP | {"gemma4", "deepseek_v4"}
# DeepSeekV4Attention.Config replaces the Flex placeholder in these factories.
_COMPRESSED_V4 = {"debugmodel-p3", "debugmodel-p3-32k", "debugmodel-p3-gather", "16B-csa"}
# The local Qwen3.5 GDN uses GatedDeltaKernel. The transform matches the
# exact inner owner, so its upstream InnerGDN mapping cannot convert it.
_UNSUPPORTED_CP = {
    "qwen3_5": "the local GDN GatedDeltaKernel",
    "qwen3_8_flash_next": "Flash-Next QSA and PLE",
    "qwen4": "Flash-Next QSA and PLE",
    "kimi_k3_1": "KimiSparseAttention",
}


def validate_context_parallel_model(model: ModelConfig) -> None:
    """Check decoder kernels against the shared training and RL CP transform."""
    if model.cp == 1:
        return
    family = model.family
    unsupported = _UNSUPPORTED_CP.get(family)
    if family == "deepseek_v4":
        from ._decoder import v4_matrix_layout

        layout = v4_matrix_layout(model)
        if model.flavor.removesuffix("_titaninfra") in _COMPRESSED_V4 or (layout and any(layout.compression)):
            unsupported = "DeepSeek V4 compressed attention (CSA/HCA)"
    if unsupported:
        raise ValueError(
            f"model.name={model.name!r} requires model.cp=1. CP is unavailable for {unsupported} "
            f"with model.cp={model.cp}, regardless of the load balancer."
        )
    # Our adapter has no direct or sliding Varlen mapping. The MLA conversion also
    # requires Flex in its nested attention, independently of the balancer.
    if family in _FLEX_CP and model.attn_backend == "varlen":
        raise ValueError(
            f"model.name={model.name!r} with model.cp={model.cp} cannot use model.attn_backend='varlen'. "
            "Set model.cp=1 or use model.attn_backend='flex' for the full-attention layers."
        )
    if family in _HYBRID_CP and model.context_parallel_load_balancer == "ptrr":
        raise ValueError(
            f"model.name={model.name!r} with model.cp={model.cp} uses linear attention, which cannot use "
            "model.context_parallel_load_balancer='ptrr'. Set it to 'headtail' or None, or set model.cp=1."
        )


def _validate_stage_windows(model: ModelConfig, schedule: str, local_stages: int | None) -> None:
    """Match TorchTitan's multi-stage kwargs and Torch's atomic action constraints."""
    if model.pp == 1 or schedule in _SINGLE:
        for name, default in (
            ("pipeline_parallel_max_outstanding_sends", None),
            ("pp_max_unsharded_active_stages", None),
            ("pp_num_unshard_lookahead_factor", "auto"),
        ):
            if getattr(model, name) != default:
                raise ValueError(
                    f"model.{name} requires model.pp>1 and a multi-stage model.pipeline_parallel_schedule "
                    f"such as LoopedBFS. Omit model.{name} for the current layout."
                )
        return
    cap = model.pp_max_unsharded_active_stages
    lookahead = model.pp_num_unshard_lookahead_factor
    if schedule == "dualpipev" and cap == 1:
        raise ValueError(
            "model.pipeline_parallel_schedule='DualPipeV' overlaps forward and backward on two local stages. "
            "Set model.pp_max_unsharded_active_stages >= 2 or omit it."
        )
    if not isinstance(lookahead, tuple):
        return
    if len(lookahead) != model.pp:
        raise ValueError(
            f"model.pp_num_unshard_lookahead_factor requires one integer per pipeline rank "
            f"(model.pp={model.pp}). Use 'auto' to infer the distances."
        )
    limit = cap if cap is not None else local_stages
    if limit is not None and max(lookahead) > limit:
        raise ValueError(
            f"model.pp_num_unshard_lookahead_factor={lookahead} exceeds the effective "
            f"model.pp_max_unsharded_active_stages={limit}. Use 'auto' or distances in [1, {limit}]."
        )


def validate_inkling2_parallelism(
    *, tp: int, cp: int, pp: int, ep: int, dp_shard: int, num_experts: int | None
) -> None:
    """Check the public model and the actual shape supplied to the native factory."""
    if pp != 1:
        raise ValueError("inkling2_loop requires model.pp=1. Its loop stages cannot be split across pipeline ranks.")
    if tp != 1 or cp != 1:
        raise ValueError(
            f"inkling2_loop requires tp=cp=pp=1, got model.tp={tp}, model.cp={cp}. "
            "Set model.tp=1 and model.cp=1 and use data or expert parallelism."
        )
    if ep < 1:
        raise ValueError(f"inkling2_loop requires model.ep >= 1, got model.ep={ep}")
    if num_experts is not None and num_experts % ep:
        raise ValueError(
            f"inkling2_loop EP requires model.ep={ep} to be a positive divisor of the {num_experts} experts. "
            "Choose a degree that also divides model.dp_shard."
        )
    if dp_shard != -1 and dp_shard % ep:
        raise ValueError(
            f"inkling2_loop EP requires model.ep={ep} to divide model.dp_shard={dp_shard}. "
            "Choose a smaller common divisor or increase the shard size."
        )


def validate_pipeline_model(model: ModelConfig) -> None:
    """Check model-only constraints without requiring an instantiated model."""
    schedule = model.pipeline_parallel_schedule.lower()
    if schedule not in _SCHEDULES:
        raise ValueError(
            f"model.pipeline_parallel_schedule={model.pipeline_parallel_schedule!r} must be a concrete "
            f"Torch 2.16 schedule. Choose one of {sorted(_SCHEDULES)}."
        )
    # A custom layer width needs the decoder depth to determine the local
    # stage count. V schedules always have exactly two local stages.
    two_local_stages = model.pipeline_parallel_layers_per_stage is None or schedule in _V_SHAPED
    _validate_stage_windows(model, schedule, 2 if two_local_stages else None)
    if model.family == "inkling2_loop":
        validate_inkling2_parallelism(
            tp=model.tp,
            cp=model.cp,
            pp=model.pp,
            ep=model.ep,
            dp_shard=model.dp_shard,
            num_experts=MINI_NUM_EXPERTS if model.flavor == "Mini" else None,
        )
    if model.pp == 1:
        for name, default in (
            ("num_pp_microbatches", 1),
            ("pipeline_parallel_layers_per_stage", None),
            ("pipeline_parallel_first_stage_less_layers", 1),
            ("pipeline_parallel_last_stage_less_layers", 1),
        ):
            if getattr(model, name) != default:
                raise ValueError(f"model.pp=1 requires model.{name}={default} or omit this option")
        if schedule != "1f1b":
            raise ValueError("model.pp=1 requires the default model.pipeline_parallel_schedule='1F1B'")
        return
    if model.family == "kimi_k3" and schedule in _V_SHAPED:
        raise ValueError("Kimi K3 residual caching requires a loop-style model.pipeline_parallel_schedule such as 1F1B")
    if schedule in _INTERLEAVED:
        rounds = max(1, model.num_pp_microbatches // model.pp)
        if model.num_pp_microbatches % rounds:
            raise ValueError(
                f"model.pipeline_parallel_schedule={model.pipeline_parallel_schedule!r} with model.pp={model.pp} "
                f"requires model.num_pp_microbatches={model.num_pp_microbatches} to divide evenly into {rounds} "
                "rounds. Use a multiple of model.pp."
            )


def _validate_schedule_count(model: ModelConfig) -> None:
    # A topology on its own may still be edited before binding a training recipe.
    # Torch rejects these sizes in the schedule constructor, after process launch.
    schedule = model.pipeline_parallel_schedule.lower()
    minimum = {"1f1b": model.pp, "dualpipev": 2 * model.pp}.get(schedule, 1)
    if model.num_pp_microbatches < minimum:
        raise ValueError(
            f"model.pipeline_parallel_schedule={model.pipeline_parallel_schedule!r} with model.pp={model.pp} "
            f"requires model.num_pp_microbatches >= {minimum}, got {model.num_pp_microbatches}"
        )


def validate_ep_backend(ep: int, backend: str) -> None:
    if backend != "standard" and ep <= 1:
        raise ValueError(
            f"model.ep_backend={backend!r} requires model.ep>1, got model.ep={ep}. "
            "Use model.ep_backend='standard' at ep=1."
        )


def validate_deepep_hidden_dim(hidden_dim: int, comm_backend: str) -> None:
    """Both DeepEP combine kernels require 256 BF16 elements per warp load."""
    if hidden_dim <= 0 or hidden_dim % 256:
        raise ValueError(
            f"model.ep_backend={comm_backend!r} requires the routed expert input width to be a "
            f"positive multiple of 256, got hidden_dim={hidden_dim}. Use model.ep_backend='standard'."
        )


def routed_tokens_per_rank(slots: int, *, cp: int, tp: int) -> int:
    """The MoE router shards tokens over TP even when dense sequence parallelism is off."""
    per_rank, remainder = divmod(slots, cp * tp)
    if remainder:
        raise ValueError(
            f"With model.ep>1, train.local_batch_size * train.seq_len ({slots} tokens) must be "
            f"divisible by model.cp * model.tp ({cp} * {tp} = {cp * tp}). Routed experts require "
            "equal TP shards even with model.enable_sequence_parallel=False. Adjust train.seq_len."
        )
    return per_rank


def resolve_dp_degree(model: ModelConfig, world_size: int, *, source: str = "WORLD_SIZE") -> int:
    """Match TorchTitan 0.5 ParallelismContext for an allocated trainer world.

    EP partitions the same ranks as the dense shard, CP and TP axes. Neither
    pipeline stages nor replicas contribute ranks to an expert group.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"{source}={world_size!r} must be a positive integer trainer allocation")
    group = model.dp_replicate * model.cp * model.tp * model.pp
    shard, remainder = divmod(world_size, group)
    if remainder or (model.dp_shard != -1 and model.dp_shard != shard):
        raise ValueError(
            f"{source}={world_size} cannot realize model.dp_replicate={model.dp_replicate}, "
            f"model.dp_shard={model.dp_shard}, model.cp={model.cp}, model.tp={model.tp}, model.pp={model.pp}. "
            f"Allocate a multiple of {group} trainer ranks and use model.dp_shard=-1, "
            "or set model.dp_shard to the exact quotient."
        )
    region = shard * model.cp * model.tp
    if region % model.ep:
        raise ValueError(
            f"{source}={world_size} resolves model.dp_shard={shard}. model.ep={model.ep} must divide "
            f"model.dp_shard * model.cp * model.tp ({region}). Choose a divisor such as model.ep=1 "
            "with model.ep_backend='standard' or change the trainer allocation."
        )
    return model.dp_replicate * shard


def validate_rl_mesh(config: RLConfig, *, worker_world_size: int | None = None) -> dict[str, int]:
    """Return the trainer axes used by the driver, Monarch and engine verification."""
    planned = config.resources.trainer_gpus
    model = config.model
    dp = resolve_dp_degree(model, planned, source="resources.trainer_gpus")
    if worker_world_size is not None and (type(worker_world_size) is not int or worker_world_size != planned):
        raise ValueError(
            f"Trainer WORLD_SIZE={worker_world_size} disagrees with resources.trainer_gpus={planned}. "
            "Launch one trainer process per requested trainer GPU or adjust resources.trainer_gpus."
        )
    # The decoder determines the expert count even if R3 is disabled.
    from ._decoder import decoder_shape

    shape = decoder_shape(model)
    if shape is not None and shape.experts % model.ep:
        raise ValueError(
            f"model.ep={model.ep} must divide the {shape.experts} experts in model.name={model.name}. "
            "Choose a divisor that fits each replica's shard."
        )
    return _mesh_axes(model, dp)


def training_mesh(model: ModelConfig, world_size: int) -> dict[str, int]:
    """Return the dense and expert degrees of the proposed trainer world."""
    return _mesh_axes(model, resolve_dp_degree(model, world_size))


def _mesh_axes(model: ModelConfig, dp: int) -> dict[str, int]:
    shard = dp // model.dp_replicate
    return {
        "dp": dp,
        "dp_replicate": model.dp_replicate,
        "dp_shard": shard,
        "cp": model.cp,
        "tp": model.tp,
        "pp": model.pp,
        "ep": model.ep,
        "edp_shard": shard * model.cp * model.tp // model.ep,
    }


def validate_grain_parallelism(model: ModelConfig, train: TrainConfig) -> None:
    """Check model peers independently of the logical DP token budget."""
    if not train.uses_grain or model.tp == model.pp == 1:
        return
    if model.pp == 1 and model.is_moe_model():
        from ._execution import supports_grain_aux, validate_grain_aux

        if supports_grain_aux(model):
            # The auxiliary hook needs whole documents. With that hook off,
            # native EP dispatch shards the routed branch across TP peers.
            validate_grain_aux(model, train)
            return
    if (
        model.cp != 1
        or model.ep != 1
        or model.is_moe_model()
        or model.lora is not None
        or train.optimizer.name != "AdamW"
        or train.mtp is not None
        or train.grain_phased
        or train.torchtitan_overrides
        or train.use_torchtitan_npu
    ):
        raise ValueError(
            "train.data_loading='streaming' requires model.tp=1 and model.pp=1 outside dense AdamW training "
            "with model.cp=1, model.ep=1 and no LoRA, MTP, calibration or runtime overrides."
        )
    if model.pp > 1 and train.val_streams:
        raise ValueError("Grain validation requires model.pp=1 until stage-aware evaluation is available")
    if model.pp > 1 and train.last_save_in_hf:
        raise ValueError("Grain live HF export requires model.pp=1. Use a full training checkpoint for PP.")


def validate_grain_pipeline_streams(streams: Sequence[StreamConfig], *, weighted: bool) -> None:
    """The PP schedule captures its loss before the ordinary weighted CE adapter is installed."""
    if weighted or not streams or any(s.data_type != "text" or s.resolution_policy is not None for s in streams):
        raise ValueError("Grain pipeline parallelism requires unweighted text streams. Use model.pp=1 for SFT.")


def validate_pipeline_batch(
    model: ModelConfig,
    train: TrainConfig,
    *,
    dp_degree: int | None = None,
    stage: str = "pretrain",
    world_size: int | None = None,
) -> None:
    """Check one physical input row group before opening a loader or launching a worker."""
    if getattr(train, "mtp", None) is not None:
        from titaninfra.config.mtp import validate_mtp

        if stage == "rl":
            raise ValueError("Set RLConfig.mtp instead of train.mtp for RL")
        validate_mtp(model, train, train.mtp)
    if stage == "rl" and model.pp != 1:
        raise ValueError(
            "RL weight publication requires model.pp=1. Each trainer rank must export the complete policy, "
            "but a pipeline rank only owns its local stages. Use model.num_pp_microbatches=1."
        )
    _validate_schedule_count(model)
    slots = train.local_batch_size * train.seq_len
    if (
        model.cp > 1
        and model.context_parallel_load_balancer == "headtail"
        and model.family in _HEADTAIL_CP
        and slots % (2 * model.cp)
    ):
        raise ValueError(
            f"model.context_parallel_load_balancer='headtail' needs train.local_batch_size * train.seq_len "
            f"({slots} tokens) divisible by 2 * model.cp ({2 * model.cp}). Adjust train.seq_len or use None."
        )
    divisor = model.cp * (model.tp if model.enable_sequence_parallel else 1)
    if model.ep > 1:
        routed_tokens_per_rank(slots, cp=model.cp, tp=model.tp)
    elif slots % divisor:
        raise ValueError(
            f"train.local_batch_size * train.seq_len ({slots} tokens per pipeline microbatch) must be "
            f"divisible by {divisor} for model.cp={model.cp}, model.tp={model.tp} and "
            f"model.enable_sequence_parallel={model.enable_sequence_parallel}. Adjust train.seq_len."
        )
    validate_grain_parallelism(model, train)
    if world_size is not None:
        actual_dp = resolve_dp_degree(model, world_size)
        if dp_degree is not None and dp_degree != actual_dp:
            raise ValueError(
                f"WORLD_SIZE={world_size} requires DP degree {actual_dp}, got {dp_degree}. "
                "Use the data-parallel degree of the allocated trainer mesh."
            )
        dp_degree = actual_dp
    # Grain's global budget counts valid tokens across elastic rows. Packed RL
    # counts rollouts and rounds the actual bins up to a rectangular grid.
    if train.uses_grain or stage == "rl" or train.global_batch_size == -1:
        return
    if dp_degree is None:
        # With automatic sharding, this lower bound divides every real DP size.
        dp_degree = model.dp_replicate * max(1, model.dp_shard)
    if dp_degree < 1:
        raise ValueError("DP degree must be positive to determine pipeline accumulation groups")
    rows = train.local_batch_size * model.num_pp_microbatches * dp_degree
    if train.global_batch_size % rows:
        raise ValueError(
            f"train.global_batch_size={train.global_batch_size} must be divisible by train.local_batch_size "
            f"* model.num_pp_microbatches * DP ({train.local_batch_size} * {model.num_pp_microbatches} "
            f"* {dp_degree} = {rows}). Use a multiple of {rows} or -1 for one accumulation group."
        )


def validate_pipeline_stages(model: ModelConfig, model_spec: Any) -> None:
    """Validate the actual decoder depth and the automatic TorchTitan stage split."""
    if model.pp == 1:
        return
    _validate_schedule_count(model)
    if getattr(model_spec, "enable_weight_tying", False):
        raise ValueError("TorchTitan 0.5 requires model.pp=1 for decoders with tied input and output weights.")
    if getattr(model_spec, "mtp_layers", None):
        raise ValueError("TorchTitan 0.5 requires model.pp=1 for decoders with MTP layers.")
    layers = getattr(model_spec, "layers", None)
    if not layers:
        raise ValueError("model.pp>1 requires a decoder with layers. Use model.pp=1 for this model.")
    schedule = model.pipeline_parallel_schedule.lower()
    first = model.pipeline_parallel_first_stage_less_layers
    last = model.pipeline_parallel_last_stage_less_layers
    effective = len(layers) + first + last
    width = model.pipeline_parallel_layers_per_stage
    if width is None:
        stages = model.pp if schedule in _SINGLE else 2 * model.pp
    else:
        stages = (effective + width - 1) // width
        if (
            stages % model.pp
            or (schedule in _SINGLE and stages != model.pp)
            or (schedule not in _SINGLE and stages < 2 * model.pp)
            or (schedule in _V_SHAPED and stages != 2 * model.pp)
        ):
            raise ValueError(
                f"model.pipeline_parallel_layers_per_stage={width} produces {stages} stages for "
                f"{effective} effective layers, incompatible with model.pp={model.pp} and "
                f"model.pipeline_parallel_schedule={model.pipeline_parallel_schedule!r}. "
                "Omit model.pipeline_parallel_layers_per_stage to infer a compatible split."
            )
        _validate_stage_windows(model, schedule, stages // model.pp)
    minimum, remainder = divmod(effective, stages)
    if minimum < 1 or max(first, last) > minimum:
        raise ValueError(
            f"Cannot split {len(layers)} layers across {stages} stages with model.pp={model.pp}. "
            "Reduce model.pp or adjust model.pipeline_parallel_first_stage_less_layers and "
            f"model.pipeline_parallel_last_stage_less_layers to fit the minimum stage width ({minimum})."
        )
    if (
        model.family == "kimi_k3"
        and model.tp > 1
        and model.enable_sequence_parallel
        and first == minimum
        and not remainder
    ):
        raise ValueError(
            "Kimi K3 with model.enable_sequence_parallel=True and model.tp>1 needs layer 0 on the first stage. "
            "Reduce model.pipeline_parallel_first_stage_less_layers or model.pp."
        )
