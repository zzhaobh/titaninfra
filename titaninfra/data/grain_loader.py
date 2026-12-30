"""Grain DP adapter with CPU delivery to model peers. Only commit publishes an update."""

import json
import math
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from itertools import islice
from typing import Literal

import torch
import torch.distributed as dist
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.config import StreamConfig
from titaninfra.config._pipeline import validate_grain_pipeline_streams
from titaninfra.config.data import (
    grain_full_row_layout,
    is_finite_record_stream,
    is_finite_text_quota,
    is_repeating_record_stream,
    is_sentence_schedule,
    resolve_mix_unit,
    saved_packed_trace,
    saved_preload_v2,
)
from titaninfra.data import grain_workers
from titaninfra.data.budget import DEFAULT_DEVICE_MEMORY_BUDGET, TOKEN_BYTES, patch_bytes
from titaninfra.data.cpu_affinity import (
    affinity,
    bind_current_thread,
    bind_process_threads,
    cpu_topology,
    partition,
    rank_cpu_budget,
    restore_process_threads,
    validate_worker_limits,
)
from titaninfra.data.elastic_plan import Counts, StepPlan
from titaninfra.data.grain_documents import Occurrence, image_family
from titaninfra.data.grain_layout import bind_delivery
from titaninfra.data.grain_packing import digest, flat_tensor_id, next_row, row_seal, tensor_id
from titaninfra.data.grain_plan import Planner, bind_target
from titaninfra.data.grain_workers import Group, RemoteStream, Workers, streams
from titaninfra.data.multimodal.mm_collate import MMCollator
from titaninfra.data.token_collators import (
    _CheckedCollator,
    _FlatTokenCollator,
    attach_mtp_target_mask,
    attach_stream_ids,
    validate_stream_loss_ids,
)
from titaninfra.planning.inputs import place_grain_rows, validate_record_geometry

_trainer_mesh = ContextVar("grain_trainer_mesh", default=None)


@dataclass(frozen=True)
class Update:
    step: int
    gas: int
    global_input_tokens: int
    global_loss_tokens: int
    global_trajectories: int
    per_stream: dict[str, Counts]
    rank_inputs: tuple[int, ...]
    rank_losses: tuple[int, ...]
    physical_slots: int
    in_row_padding: int
    dummy_slots: int
    plan_digest: str
    realized_digest: str
    row_hashes: tuple[str, ...]


def _graph_tensor(value: object, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    return (
        type(value) is torch.Tensor and value.device.type == "cpu" and value.layout == torch.strided
        and value.shape == shape and value.dtype == dtype and value.is_contiguous()
    )


def validate_graph_inputs(
    groups: list[list[TokenizedTrainingMicrobatch]], *, width: int, stream_loss: bool = False
) -> None:
    """Check host metadata before transfer. Placement and draw seals cover values and dummy rows."""
    shape = (width,)
    for group in groups:
        if not isinstance(group, list) or len(group) != 1:
            raise ValueError("Grain accelerator_graph requires one microbatch per group")
        batch = group[0]
        if type(batch) is not TokenizedTrainingMicrobatch or not isinstance(batch.model_kwargs, dict):
            raise ValueError("Grain accelerator_graph requires a tokenized text microbatch")
        extra = batch.model_kwargs
        if stream_loss:
            loss = extra.get("loss_kwargs")
            if set(extra) != {"loss_kwargs"} or not isinstance(loss, dict) or set(loss) != {"stream_ids"}:
                raise ValueError("Grain accelerator_graph requires only stream_ids in the monitored loss inputs")
            if not _graph_tensor(loss["stream_ids"], shape, torch.int32):
                raise ValueError("Grain accelerator_graph requires fixed int32 stream_ids aligned with labels")
        if (
            (extra and not stream_loss)
            or not _graph_tensor(batch.input, shape, torch.long)
            or not _graph_tensor(batch.labels, shape, torch.long)
            or not _graph_tensor(batch.positions, shape, torch.long)
            or not _graph_tensor(batch.padding_mask, shape, torch.bool)
            or not _graph_tensor(batch.loss_token_counts, (), torch.long)
            or not _graph_tensor(batch.routing_token_counts, (1,), torch.long)
        ):
            raise ValueError("Grain accelerator_graph requires fixed text tensors without extra model inputs")


def _update_fields(info: Update | None, plan: StepPlan | None, record_placement=None):
    """Read live fields for immediate hashing. Never retain views as seals."""
    if plan is None:
        return (vars(info) if info is not None else None), None
    # The metadata consists of JSON scalars, tuples and the mutable stream
    # ledger. Only the slotted dataclasses need conversion before hashing.
    data = {field.name: getattr(plan, field.name) for field in fields(plan)}
    data["rows"] = [{field.name: getattr(row, field.name) for field in fields(row)} for row in plan.rows]
    if record_placement is not None:
        # Physical slots belong to this draw, never to the committed logical cursor.
        data["record_placement"] = record_placement
    return (vars(info) if info is not None else None), data


def _evaluation(streams, size, repeat, window):
    epoch = row = 0
    while True:
        before = row
        for a in streams:
            pos = [0, 0]
            cache = {}

            def get(i, a=a, cache=cache, epoch=epoch):
                while i < len(a.source):
                    if i not in cache:
                        req = tuple(
                            Occurrence(a.source.digest, a.sid, epoch, j, j)
                            for j in range(i, min(len(a.source), i + window))
                        )
                        probes = a.admit_full_sample(a.probe(req, size), size)
                        cache.update((d.occurrence.ordinal, d) for d in probes)
                    d = cache[i]
                    if not d.reason:
                        return d, i
                    a.warn_overlength(d, size)
                    del cache[i]
                    i += 1
                return None

            while (ref := next_row(a, size, row, pos, get)) is not None:
                yield ref
                row += 1
                for i in list(cache):
                    if i < pos[0]:
                        del cache[i]
        if before == row:
            raise ValueError("empty validation pass")
        if not repeat:
            return
        epoch += 1


def _batch_id(batch):
    def identity(x):
        if isinstance(x, dict):
            return {k: identity(v) for k, v in x.items()}
        return tensor_id(x) if torch.is_tensor(x) else x

    return digest(
        identity(dict(batch.as_input_dict(), loss=batch.loss_token_counts, routing=batch.routing_token_counts))
    )


def _flat_batch_ids(rows, planned, weighted, *, special_tokens, rope):
    """Seal the expected model inputs before a collator can mutate their backing storage."""
    fields = {
        key: flat_tensor_id([out[key] for out, _ in rows]) for key in ("input", "positions", "padding_mask")
    }
    fields["labels"] = flat_tensor_id([labels for _, labels in rows])
    # For a single row these are also its journal fields, in persisted order.
    # They are usable only after checking the independently collated batch.
    single_row_ids = list(fields.values()) if len(rows) == 1 else None
    if weighted:
        weights = flat_tensor_id([out["loss_weights"] for out, _ in rows])
        fields["loss_kwargs"] = {"loss_weights": weights}
        if single_row_ids is not None:
            single_row_ids.append(weights)
    if special_tokens is not None:
        fields["special_tokens"] = special_tokens
        images = [out for out, _ in rows if "pixel_values" in out]
        if images:
            fields["pixel_values"] = flat_tensor_id([out["pixel_values"] for out in images])
            grids = [grid for out in images for grid in out["grid_thw"]]
            fields["grid_thw"] = tensor_id(torch.as_tensor(grids, dtype=torch.long))
            if rope is not None:
                fields["mrope_positions"] = rope
            # Image rows include per-row visual slices in the persisted journal.
            single_row_ids = None
    counts = torch.tensor(
        [sum(row.loss_tokens for row in planned), sum(row.input_tokens for row in planned)],
        dtype=torch.long, device="cpu",
    )
    return digest(dict(fields, loss=tensor_id(counts[0]), routing=tensor_id(counts[1:]))), single_row_ids


class GrainLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        streams: list[StreamConfig]
        processors: list[Callable]
        asset_files: list[tuple[str, ...]]
        label_vocab_size: int
        global_batch_size: int = -1
        pinned: tuple[str, ...] = ()
        pinned_logical: tuple[str | None, ...] = ()
        metadata_dir: str | None = None
        shared_metadata_dir: str | None = None
        index_directory: str | None = None
        index_refs: tuple = ()
        saved_target: int | None = None
        # A sealed finite plan without the marker uses the original balanced horizon.
        saved_full_row_tail: bool | None = None
        saved_group_layout: tuple[int, ...] | None = None
        steps: int | None = None
        mode: str = "strict"
        budget_policy: str = "exact"
        mix_unit: str | None = None
        saved_mix_unit: str | None = None
        saved_rollover: str | None = None
        # Set only by verified preload migration or by its trusted Grain resume metadata.
        preload_v2: bool = False
        packed_trace: str | None = None
        seed: int = 0
        calibration: int = 0
        shuffle: bool = True
        window: int = 16
        lookahead: int = 1024
        num_workers: int | None = 0
        prefetch: int = 2
        multimodal_worker_cpu_ratio: float = 1.0
        worker_cpu_cores: int | None = None
        block_metrics: object | None = None
        stream_loss_ids: tuple[str, ...] = ()
        pad_id: int = 0
        validation: bool = False
        repeat: bool = False
        pp: int = 1
        tp: int = 1
        num_pp_microbatches: int = 1
        moe: bool = False
        moe_world_size: int = 2
        causal_rows: bool = False
        varlen: bool = False
        prefix: "GrainLoader.Config | None" = None

        def to_dict(self) -> dict:
            values = BaseDataLoader.Config.to_dict(self)
            if self.saved_rollover is None:
                del values["saved_rollover"]
            if self.saved_full_row_tail is None:
                del values["saved_full_row_tail"]
            if not self.saved_group_layout:
                del values["saved_group_layout"]
            if self.preload_v2 is False:
                del values["preload_v2"]
            if self.packed_trace is None:
                del values["packed_trace"]
            if not self.varlen:
                del values["varlen"]
            return values

        def build(self, **kwargs):
            if self.prefix is None:
                return BaseDataLoader.Config.build(self, **kwargs)
            if self.preload_v2 or self.prefix.preload_v2:
                raise ValueError("Grain preload_v2 does not support a calibration prefix")
            if self.saved_group_layout or self.prefix.saved_group_layout:
                raise ValueError("Grain group_layout cannot span calibration and main phases.")
            if any(
                phase.budget_policy == "cumulative" and any(
                    is_finite_record_stream(stream) or is_repeating_record_stream(stream) for stream in phase.streams
                )
                for phase in (self, self.prefix)
            ):
                raise ValueError("finite no_pack and repeating no_pack training do not support a calibration prefix")
            from contextlib import ExitStack
            from dataclasses import replace

            from titaninfra.checkpointing.grain import GrainPhases

            with ExitStack() as stack:
                # The two-phase journal uses row rounding in both phases.
                calibration = replace(self.prefix, saved_group_layout=()).build(**kwargs)
                stack.callback(calibration.close)
                main = replace(self, prefix=None, saved_group_layout=()).build(**kwargs)
                stack.callback(main.close)
                phases = GrainPhases(calibration, main)
                stack.pop_all()
                return phases

        weighted: bool = False
        # The pipe budget of one window: how many raw bytes it may read and
        # how many decoded pixels it may hold. Zero derives the budget from
        # the data (32 GiB and 1 Gi pixels for a multimodal stream, 1 GiB
        # and 64 Mi pixels for a text-only one).
        max_bytes: int = 0
        max_pixels: int = 0
        # The device budget of one rank's local batches for a step. It bounds
        # what reaches GPU memory and is independent of the pipe budget, so
        # raising the pipe budget cannot take the OOM guard with it.
        device_memory_budget: int = DEFAULT_DEVICE_MEMORY_BUDGET
        spatial_merge_size: int = 2

        def for_validation(self, steps, *, num_mtp_layers=0):
            from dataclasses import replace

            if type(steps) is not int or steps == 0 or steps < -1:
                raise ValueError("invalid validation steps")
            return replace(
                self,
                validation=True,
                budget_policy="exact",
                steps=None if steps == -1 else steps,
                repeat=steps != -1,
                num_mtp_layers=num_mtp_layers,
                mix_unit="row",
                saved_mix_unit=None,
                saved_rollover=None,
                saved_group_layout=None,
                preload_v2=False,
                packed_trace=None,
            )

    def __init__(
        self,
        config,
        *,
        dp_world_size,
        dp_rank,
        tokenizer,
        max_context_length,
        num_tokens_per_microbatch,
        vision_processor=None,
        build_mrope_positions: bool | None = None,
        dp_ranks=None,
        cp_group=None,
        parallelism_context=None,
        auto_close_validation: bool = True,
    ):
        self.cfg = config
        self._auto_close_validation = auto_close_validation
        self.group = g = Group()
        self._prior_masks: dict[int, tuple[int, ...]] = {}
        self._cpu_budget = None
        self._placement = {}
        self.size = max_context_length
        self.closed = False
        self.pending = None
        # The first prepare seals the layout for the entire attempt, including lookahead.
        self._record_isolation: Literal["flex", "varlen", "independent"] | None = None
        self.record_placement = None
        self.index = 0
        self.info = None
        self._bytes = b""
        self._progress_cache = None

        self.poison = False
        self.drawn = 0
        self.batches = []

        self.generation = 0
        try:
            self._setup(
                config,
                dp_world_size,
                dp_rank,
                tokenizer,
                max_context_length,
                num_tokens_per_microbatch,
                vision_processor,
                dp_ranks,
                cp_group,
                parallelism_context,
                build_mrope_positions=build_mrope_positions,
            )
        except BaseException:
            g.close()
            raise

    def _setup(
        self,
        c,
        dp_world_size,
        dp_rank,
        tokenizer,
        s,
        num_tokens_per_microbatch,
        vision_processor,
        dp_ranks,
        cp_group,
        parallelism_context,
        build_mrope_positions: bool | None = None,
    ):
        g = self.group
        # Establish a common control channel before consulting rank-local topology.
        if g.size > 1:
            world = dist.group.WORLD
            g.control = g.host_group(range(g.size)) if g._needs_host(world) else world
            g.host_only = True
        def resources():
            host, allowed = affinity()
            return host, allowed, cpu_topology(allowed), grain_workers._available_host_bytes()

        domains = g.collect(resources)
        host, allowed, topology, _ = domains[g.rank]
        self._launch_cpus = tuple(allowed)
        local = [i for i, v in enumerate(domains) if v[0] == host]
        layout = bind_delivery(
            g,
            context=parallelism_context if parallelism_context is not None else _trainer_mesh.get(),
            dp=dp_world_size,
            dp_rank=dp_rank,
            dp_ranks=dp_ranks,
            cp_group=cp_group,
            tp=c.tp,
            pp=c.pp,
        )
        self.dp_rank = dp_rank
        self.dp_size = dp_world_size
        self.tp_rank = layout.tp_rank
        self.cp_group = cp_group = layout.cp_group
        self.delivery = layout.channel
        self.producers = list(layout.owners)
        self.causal_rows = c.causal_rows
        if c.varlen and c.causal_rows:
            raise ValueError("Varlen requires document positions, not causal row rewriting")
        self.pipeline_width = c.num_pp_microbatches

        def preflight():
            if c.mode == "cycle":
                raise ValueError("Grain mode='cycle' has been removed. Start a fresh infinite cursor.")
            if c.pp > 1:
                if c.validation:
                    raise ValueError("Grain validation requires model.pp=1 until stage-aware evaluation is available")
                validate_grain_pipeline_streams(c.streams, weighted=c.weighted)
            validate_stream_loss_ids(c.streams, c.stream_loss_ids)
            unit = "row" if c.validation else resolve_mix_unit(c.streams, c.mix_unit, saved=c.saved_mix_unit)
            # All local ranks resolve the same physical inventory before any
            # training thread is narrowed. Validation can nest inside training.
            masks = [domains[i][1] for i in local]
            facts = [domains[i][2] for i in local]
            slot = local.index(g.rank)
            if c.num_workers is None and not c.validation:
                budget = rank_cpu_budget(masks, slot, cores_per_rank=c.worker_cpu_cores, topology=facts)
                self.cpus = budget.worker_cpus
                if budget.reason is None:
                    self._cpu_budget = budget
                self._placement = dict(
                    launcher=self._launch_cpus, training=budget.training_cpus, data=self.cpus, reason=budget.reason,
                )
            else:
                self.cpus = partition(masks, slot, cores_per_rank=c.worker_cpu_cores, topology=facts)
            dims = (
                dp_world_size,
                dp_rank,
                s,
                num_tokens_per_microbatch,
                c.pp,
                c.tp,
                c.num_pp_microbatches,
                c.global_batch_size,
                c.max_bytes,
                c.max_pixels,
                c.window,
                c.lookahead,
                c.pad_id,
                c.label_vocab_size,
                c.num_mtp_layers,
                c.calibration,
                c.spatial_merge_size,
                c.device_memory_budget,
            )
            if (
                any(type(x) is not int for x in dims)
                or (c.steps is not None and type(c.steps) is not int)
                or (dp_ranks is not None and any(type(x) is not int for x in dp_ranks))
            ):
                raise ValueError("require integer dimensions")
            if (
                # A zero pipe budget means "derive it from the data", so only
                # a negative value is invalid there.
                c.max_bytes < 0
                or c.max_pixels < 0
                or min(c.window, c.lookahead) < 1
                or c.window > 1024
                or c.spatial_merge_size not in (1, 2)
                or c.device_memory_budget < 1
            ):
                raise ValueError("invalid limits")
            if (
                dp_world_size != len(self.producers)
                or self.delivery is None
                and dp_rank != g.rank
                or self.delivery is None
                and dp_ranks is not None
                and list(dp_ranks) != list(range(g.size))
                or c.num_pp_microbatches < 1
                or (c.pp == 1 and c.num_pp_microbatches != 1)
                or c.num_mtp_layers < 0
                or (c.num_mtp_layers and self.delivery is not None)
                or c.max_num_documents is not None
                or s <= 0
                or num_tokens_per_microbatch <= 0
                or num_tokens_per_microbatch % s
            ):
                raise ValueError("require a valid dense world DP mesh, pipeline width and whole rows")
            if (
                type(c.multimodal_worker_cpu_ratio) not in (int, float)
                or not math.isfinite(c.multimodal_worker_cpu_ratio)
                or c.multimodal_worker_cpu_ratio <= 0
            ):
                raise ValueError("invalid multimodal worker cpu ratio")
            if c.worker_cpu_cores is not None and (
                type(c.worker_cpu_cores) is not int or c.worker_cpu_cores < 1
            ):
                raise ValueError("invalid worker limits or padding")
            validate_worker_limits(c.num_workers, c.prefetch)
            if not 0 <= c.pad_id < c.label_vocab_size:
                raise ValueError("invalid worker limits or padding")
            if c.validation and (c.steps is not None and c.steps < 1 or c.repeat != (c.steps is not None)):
                raise ValueError("repeat requires positive validation bound")
            if c.budget_policy not in ("exact", "cumulative"):
                raise ValueError("unknown budget policy")
            if type(c.preload_v2) is not bool:
                raise ValueError("Grain preload_v2 must be a boolean")
            if c.preload_v2 and (
                g.size != 1
                or c.validation
                or c.repeat
                or c.prefix is not None
                or c.weighted
                or c.moe
                or c.num_mtp_layers
                or c.causal_rows
                or unit != "row"
            ):
                raise ValueError(
                    "Grain preload_v2 requires single-rank, unweighted dense text training "
                    "with row sampling"
                )
            target = bind_target(
                s,
                c.global_batch_size,
                dp=self.dp_size,
                local_batch_size=num_tokens_per_microbatch // s,
                pipeline_microbatches=self.pipeline_width,
                saved=c.saved_target,
            )
            if c.preload_v2 and target % num_tokens_per_microbatch:
                raise ValueError("Grain preload_v2 requires complete microbatches in each saved update")
            if c.packed_trace is not None:
                saved_packed_trace({"packed_trace": c.packed_trace})
                sequential = (
                    not c.preload_v2 and unit == "row" and len(c.streams) == 1 and c.streams[0].data_type == "text"
                    and c.streams[0].pack_strategy.value in ("hard_truncate", "full_sample")
                )
                # The trace fixes physical order. The cursor identifies
                # advancing row draws (v1/v2) or token deficits (v4).
                mixed = (
                    unit == c.saved_mix_unit and len(c.streams) > 1
                    and (unit == "row" if c.preload_v2 else unit in ("input_tokens", "loss_tokens"))
                    and all(
                        stream.data_type == "text" and stream.pack_strategy.value == "full_sample"
                        and stream.resolution_policy is None and stream.proportion is not None
                        and stream.proportion > 0 and stream.choose is None and stream.repeat is None
                        for stream in c.streams
                    )
                )
                if (
                    g.size != 1 or num_tokens_per_microbatch != s or c.num_pp_microbatches != 1
                    or c.validation or c.repeat or c.prefix or c.calibration
                    or c.shuffle or c.weighted or c.moe or c.num_mtp_layers or c.causal_rows
                    or not (sequential or mixed) or c.mode != "strict" or c.budget_policy != "exact"
                    or target % s
                ):
                    raise ValueError(
                        "Grain packed_trace requires sequential single-rank packed text and one row per microbatch"
                    )
            if c.budget_policy == "cumulative" and is_finite_text_quota(c.streams):
                if c.validation or c.repeat or c.causal_rows or c.num_mtp_layers:
                    raise ValueError("cumulative finite text requires ordinary training rows without MTP")
                if c.weighted and c.streams[0].pack_strategy.value == "no_pack":
                    raise ValueError("cumulative finite no_pack requires unweighted text")
            if c.budget_policy == "cumulative" and is_sentence_schedule(c.streams, c.mode):
                if c.validation or c.repeat or c.causal_rows or c.num_mtp_layers or c.weighted:
                    raise ValueError("cumulative sentence_boundary requires unweighted training text without MTP")
            # Both schedules use complete DP waves. For a finite quota the
            # planner also checks the selected count against the global batch.
            ordered = any(map(is_finite_record_stream, c.streams))
            repeating = any(map(is_repeating_record_stream, c.streams))
            record_batch_size = None
            if (ordered or repeating) and c.budget_policy == "cumulative":
                if (
                    len(c.streams) != 1
                    or (ordered and (c.mode != "strict" or c.steps is not None or c.shuffle is not False))
                    or (repeating and (
                        c.mode != "infinite" or c.steps is None or c.steps < 1 or type(c.shuffle) is not bool
                        or c.num_mtp_layers or (c.streams[0].data_type == "text" and c.weighted)
                    ))
                    or c.calibration
                    or c.validation
                    or c.repeat
                    or c.causal_rows
                    or c.pp != 1
                    or c.global_batch_size <= 0
                ):
                    raise ValueError(
                        "finite no_pack requires strict ordered messages. Repeating no_pack requires infinite "
                        "mode, explicit steps, no MTP and unweighted text or messages. Both require a single "
                        "stream, no calibration, PP=1 and an explicit global_batch_size."
                    )
                record_batch_size = target // s
                validate_record_geometry(
                    record_batch_size, dp=self.dp_size, local_batch_size=num_tokens_per_microbatch // s,
                    repeating=repeating,
                )
            elif any(
                stream.resolution_policy is not None and stream.pack_strategy.value == "no_pack" for stream in c.streams
            ):
                raise ValueError("image no_pack requires finite cumulative training")
            fixed_sft = c.mode == "infinite" and c.steps is not None and c.steps > 0
            moe_sft = (
                c.budget_policy == "cumulative"
                and (fixed_sft or (c.steps is None and c.mode == "strict"))
                and not c.calibration
                and not c.validation
                and not c.repeat
                and bool(c.streams)
                and all(
                    stream.data_type == "messages"
                    and stream.pack_strategy.value == "full_sample"
                    and stream.resolution_policy is None
                    and (
                        (stream.proportion is not None and stream.choose is None and stream.repeat is None)
                        if fixed_sft
                        else (stream.choose or stream.repeat)
                    )
                    for stream in c.streams
                )
            )
            if (
                c.moe
                and record_batch_size is None
                and not moe_sft
                and (
                    cp_group is not None
                    or c.moe_world_size not in (2, 4, 8)
                    or self.dp_size != c.moe_world_size
                    or c.saved_rollover == "legacy"
                    or not grain_full_row_layout(c.streams, c.mode, c.budget_policy)
                    or c.validation
                    or c.calibration
                    or c.weighted
                    or target != self.dp_size * num_tokens_per_microbatch
                )
            ):
                raise ValueError("Grain MoE requires full world DP whole text rows")
            return (
                target,
                c.window,
                c.lookahead,
                c.spatial_merge_size,
                s,
                num_tokens_per_microbatch // s,
                c.validation,
                c.steps,
                c.repeat,
                c.pad_id,
                c.label_vocab_size,
                c.weighted,
                c.mode,
                c.seed,
                c.shuffle,
                c.calibration,
                c.global_batch_size,
                c.saved_target,
                c.num_pp_microbatches,
                c.budget_policy,
                c.moe,
                c.causal_rows,
                c.varlen,
                c.device_memory_budget,
                c.num_mtp_layers,
                c.stream_loss_ids,
                c.mix_unit,
                c.saved_mix_unit,
                c.saved_rollover,
                c.saved_group_layout,
                c.packed_trace,
                c.preload_v2,
                record_batch_size,
                unit,
            )

        agreed = g.agree(preflight)
        self.packed_trace = agreed[-4]
        self.preload_v2, self.record_batch_size, self.mix_unit = agreed[-3:]
        self._stream_indices = {sid: i for i, sid in enumerate(c.stream_loss_ids)} if c.stream_loss_ids else None
        self.target, self.m = agreed[0], agreed[5]
        self.budget_policy = c.budget_policy
        self.main_steps = c.steps
        self.workers = None

        def setup():
            self.logical = [getattr(a.source, "logical", None) for a in self.local.values()]
            self.legacy = False
            self.remote = [
                RemoteStream(
                    a.config, a.source, a.tokenizer, a.assets, a.mix_weight, g,
                    continuous_interleaved=a.continuous_interleaved,
                )
                for a in self.local.values()
            ]
            self.mm = any(a.config.resolution_policy for a in self.local.values())
            self.weighted = c.weighted or any(a.config.data_type == "messages" for a in self.local.values())
            options = dict(num_tokens_per_microbatch=num_tokens_per_microbatch, max_context_length=s, pad_id=c.pad_id)
            mrope_options = {} if build_mrope_positions is None else {"build_mrope_positions": build_mrope_positions}

            collator = (
                MMCollator(tokenizer, spatial_merge_size=c.spatial_merge_size, **mrope_options, **options)
                if self.mm
                else _FlatTokenCollator(**options)
            )
            self.visual = (
                dict(collator._special_token_ids) if self.mm else None,
                c.spatial_merge_size,
                getattr(collator, "build_mrope_positions", False),
            )
            if self.mm and (
                c.spatial_merge_size
                != (2 if collator.build_mrope_positions or "media_start_id" in self.visual[0] else 1)
                or getattr(getattr(vision_processor, "config", None), "spatial_merge_size", c.spatial_merge_size)
                != c.spatial_merge_size
            ):
                raise ValueError("unsupported merge size")
            self.collate = _CheckedCollator(collator, c.label_vocab_size)
            # Size automatic pools for the same CPU tensors as the producer.
            # The engine still checks the bound layout and votes across ranks.
            host_step_bytes = 0
            if c.num_workers is None:
                from titaninfra.data.grain_prefetch import GrainStepPipeline

                if GrainStepPipeline.supports(self, alignment=None):
                    host_step_bytes = GrainStepPipeline.host_batch_limit(self)
            # All ranks serve distributed probes; only producers need materialization pools.
            self.workers = g.workers = Workers(
                self.local, c, self.cpus, producer=g.rank in self.producers, seq_len=s,
                host_partition=(local.index(g.rank), len(local)), topology=topology,
                host_bytes=min(domains[i][3] for i in local), host_step_bytes=host_step_bytes,
                budget=self._cpu_budget, launcher_cpus=self._launch_cpus,
            )
            if self._cpu_budget is not None and not any(self.workers.worker_counts.values()):
                # Without a pool the consumer itself may have to decode. Keep
                # its full launch domain, including on non-producing ranks.
                self._cpu_budget = None
                self._placement.update(training=self._launch_cpus, data=(), reason="no_worker_pool")
            if self._cpu_budget is not None:
                bound, observed = bind_process_threads(
                    self._cpu_budget.training_cpus, launcher_cpus=self._launch_cpus, changed=self._prior_masks,
                )
                self._placement.update(bound=bound, observed=observed)
                if not observed or observed != bound:
                    self._placement["reason"] = "partial_thread_affinity"
            return self.logical, [a.identity for a in self.remote], getattr(collator, "_special_token_ids", None)

        try:
            from titaninfra.data.grain_startup import resolve_sources

            self.local = resolve_sources(c, streams, group=g)
            g.agree(setup)
            if self.mm and g.size > 1 and c.num_workers is None:
                from titaninfra.data.grain_shared_decode import SharedDecode

                def start_decode():
                    workers = self.workers
                    workers.shared_decode = SharedDecode(
                        rank=g.rank, host=host, numa=topology.numa_node,
                        slots=workers.worker_counts["multimodal"] if workers.split_enabled else 0,
                        submit_local=workers.submit_local, streams=self.local,
                        max_bytes=workers.max_bytes, max_pixels=workers.max_pixels,
                        cpus=workers.multimodal_cpus if self._cpu_budget is not None else (),
                        launcher_cpus=self._launch_cpus, training_cpus=workers.training_cpus,
                    )
                    return workers.shared_decode.endpoint

                # One startup exchange. Owner and helpers never enter
                # collectives while individual images are in flight.
                endpoints = g.collect(start_decode)
                g.agree(lambda: self.workers.shared_decode.bind(endpoints))
            if c.validation:
                self.eval_rows = _evaluation(self.remote, s, c.repeat, c.window)
            else:
                self._reset(None)
        except BaseException:
            self.close()
            raise

    def bind_prefetch_thread(self):
        """The single producer inherits the consumer's training mask at creation."""
        if self._cpu_budget is not None:
            self._placement["producer_bound"] = bind_current_thread(
                self.cpus, launcher_cpus=self._launch_cpus, inherited_cpus=self._cpu_budget.training_cpus,
            )

    def _encode(self, p):
        data = dict(
            version=3,
            occurrences=p.occurrences,
            visual=self.visual,
            terminal=p.terminal_audit,
            planner=p.snapshot(),
            steps=p.main_steps,
            size=self.size,
            mode=p.mode,
            streams=[a.identity for a in self.remote],
            pad=self.cfg.pad_id,
            weighted=self.weighted,
            vocab=self.cfg.label_vocab_size,
            exclusions={k: dict(Counter(d.reason for d in v)) for k, v in p.exclusions.items()},
        )
        if p.mix_unit != "row":
            data["mix_unit"] = p.mix_unit
        if self.preload_v2:
            data["preload_v2"] = True
        if self.packed_trace is not None:
            data["packed_trace"] = self.packed_trace
        if p.preload_v2 is not self.preload_v2 or saved_preload_v2(data, data["planner"]) is not self.preload_v2:
            raise ValueError("Grain planner and loader disagree on preload_v2")
        if p.budget_policy != "exact":
            data["budget_policy"] = p.budget_policy
            if chunks := [a.sid for a in self.remote if a.continuous_interleaved]:
                data["continuous_interleaved"] = chunks
            if p.auto:
                data["finite_budget"] = (p.final_summary["totals"]["trained"][0], p.longest_row)
            if p.record_batch_size is not None:
                data["record_batch_size"] = p.record_batch_size
        if any(self.logical) and not self.legacy:
            data["logical"] = self.logical
        raw = json.dumps(dict(data, checksum=digest(data)), sort_keys=True, separators=(",", ":")).encode()
        self._cursor_progress(raw, data)
        return raw

    def _cursor_progress(self, raw: bytes, data: dict | None = None):
        # Encoding can precede a failed publication. Only reuse a summary for
        # the exact immutable cursor the caller is reading. Peers decode once.
        cached = self._progress_cache
        if cached is None or cached[0] is not raw:
            if data is None:
                data = json.loads(raw)
            tokens = sum(counts[0] for counts in data["planner"]["trained"].values())
            cached = (raw, tokens, data["occurrences"])
            self._progress_cache = cached
        return cached

    def _reset(self, raw, *, restored_unit: str | None = None):
        c = self.cfg
        unit = restored_unit if restored_unit is not None else self.mix_unit

        def create():
            if c.preload_v2 is not self.preload_v2:
                raise ValueError("Grain preload_v2 changed after preflight")
            snapshot = None
            if raw is not None:
                data = json.loads(raw)
                snapshot = data["planner"]
                self.legacy = "logical" not in data and any(self.logical)
                if self.legacy and any(hasattr(a.source, "records") for a in self.local.values()):
                    raise ValueError("legacy checkpoint requires original source")
                if not self.legacy and data.get("logical", self.logical) != self.logical:
                    raise ValueError("logical source identity drift")
            target = self.target
            if snapshot is not None:
                target = bind_target(
                    self.size,
                    c.global_batch_size,
                    dp=self.dp_size,
                    local_batch_size=self.m,
                    pipeline_microbatches=self.pipeline_width,
                    saved=snapshot["target"],
                )
                if c.saved_target is not None and target != c.saved_target:
                    raise ValueError("saved target conflict")
            p = Planner(
                self.remote,
                seq_len=self.size,
                target=target,
                steps=c.steps,
                mode=c.mode,
                mix_unit=c.mix_unit,
                saved_mix_unit=c.saved_mix_unit,
                saved_rollover=c.saved_rollover,
                saved_full_row_tail=c.saved_full_row_tail,
                group_layout=(self.dp_size, self.m, self.pipeline_width),
                saved_group_layout=c.saved_group_layout,
                preload_v2=self.preload_v2,
                packed_trace=self.packed_trace if self.preload_v2 else None,
                budget_policy=self.budget_policy,
                calibration=c.calibration,
                seed=c.seed,
                shuffle=c.shuffle,
                window=c.window,
                lookahead=c.lookahead,
                snapshot=snapshot,
                causal_rows=self.causal_rows,
                metadata_dir=c.metadata_dir,
                shared_metadata_dir=c.shared_metadata_dir,
            )
            if p.record_batch_size != self.record_batch_size:
                raise ValueError("Grain record_batch_size disagrees with the local DP layout")
            p.advance(restoring=True)
            if p.mix_unit != unit:
                raise ValueError("Grain planner and loader resolved different mix_unit values")
            blob = self._encode(p)
            if raw is not None and raw != blob:
                raise ValueError("checkpoint identity drift")
            self.planner = p
            return blob, p.main_steps, p.kernel.cursor.step, target, p.auto

        bound = self.group.leader(create)
        # Bind only after validating the committed cursor and restored token
        # target. Multi-rank delivery needs an assignment proof before any
        # rank can prepare a whole epoch without duplicating another's work.
        if self.group.size == 1:
            self.workers.prepare_rows(c, self.size, target=bound[3])
        self._bytes, self.main_steps, self.index, self.target, self.auto = bound
        self.mix_unit = unit
        self.generation += 1
        self.pending = self.info = None
        self.record_placement = None
        self.poison = False
        self.drawn = 0
        self.batches = []

    @property
    def terminal_audit(self):
        return json.loads(self._bytes)["terminal"] if self._bytes else None

    @property
    def worker_stats(self):
        """Return a snapshot of worker task timings, in-flight peaks and budget counters."""
        stats = self.workers.stats() if self.workers is not None else {}
        if self._placement:
            stats["affinity"] = dict(self._placement)
        return stats

    def _transition(self, action, generation=None, *, step=None, record_isolation=None):
        def check():
            if self.closed:
                raise ValueError("closed")
            if action == "restore":
                return digest((action, [s.identity for s in self.remote], self.visual))
            if generation is not None and generation != self.generation:
                raise ValueError("stale iterator")
            if self.poison:
                raise ValueError("publication failed; restore required")
            if action in ("bind", "prepare"):
                independent = action == "prepare" and record_isolation == "independent"
                if not independent and record_isolation != ("varlen" if self.cfg.varlen else "flex"):
                    raise ValueError("Grain record isolation disagrees with the bound attention backend")
                if self._record_isolation is not None and record_isolation != self._record_isolation:
                    raise ValueError("Bind Grain record isolation before the first prepare_step or checkpoint peek.")
            if self.info and (len(self.batches) != self.info.gas or self.pending.digest != self.info.plan_digest):
                raise ValueError("pending drift")
            if (
                action == "draw"
                and self.info
                and self.drawn < self.info.gas
                and _batch_id(self.batches[self.drawn]) != self.seals[self.drawn]
            ):
                raise ValueError("prepared batch drift")
            if action == "commit":
                self._check_commit(step)
            # The digest below is only compared with peers. Local cursor,
            # generation and tensor seals are checked even without peers.
            if self.group.size == 1:
                return None
            return digest(
                (
                    action,
                    record_isolation,
                    self.index,
                    self.drawn,
                    self.target,
                    self.poison,
                    sha256(self._bytes).hexdigest(),
                    # Commit has just rehashed the live ledger against this seal.
                    self._prepared if action == "commit" else _update_fields(
                        self.info, self.pending, self.record_placement
                    ),
                )
            )

        self.group.agree(check)

    def state_dict(self):
        return {"data_plan": self._bytes}

    @property
    def committed_input_tokens(self) -> int:
        """Total input tokens trained through the last published cursor."""
        return 0 if self.cfg.validation else self._cursor_progress(self._bytes)[1]

    def committed_stream_epochs(self) -> dict[str, float]:
        """Return committed progress without counting partial records or speculative reads.

        Finite plans know the eligible pool after admission. Their rejected
        records reduce capacity and never advance the numerator.
        """
        if self.cfg.validation:
            return {}
        return self._stream_epochs(self._cursor_progress(self._bytes)[2])

    def _stream_epochs(self, occurrences):
        from titaninfra.data.grain_exposure import committed_epochs

        result = {}
        for stream in self.remote:
            epoch = committed_epochs(occurrences[stream.sid], len(stream.source), finite=self.auto)
            if epoch is not None:
                result[stream.sid] = epoch
        return result

    def load_state_dict(self, state_dict):
        self._transition("restore")

        def check():
            if (
                self.closed
                or self.cfg.validation
                or set(state_dict) != {"data_plan"}
                or type(state_dict["data_plan"]) is not bytes
            ):
                raise ValueError("missing data_plan")
            raw = state_dict["data_plan"]
            data = json.loads(raw)
            if not isinstance(data, dict) or data.pop("checksum", None) != digest(data):
                raise ValueError("corrupt data_plan")
            from titaninfra.planning.recovery import checkpoint_rollover

            rollover = checkpoint_rollover(data)
            planner = data.get("planner")
            if not isinstance(planner, dict) or saved_preload_v2(data, planner) is not self.preload_v2:
                raise ValueError("Grain cursor preload_v2 does not match the selected sampler")
            if self.cfg.saved_rollover is not None and self.cfg.saved_rollover != rollover:
                raise ValueError("Grain rollover changed after preflight")
            if saved_packed_trace(data) != self.packed_trace:
                raise ValueError("Grain packed_trace changed on restore")
            if data.get("budget_policy", "exact") != self.budget_policy:
                raise ValueError("budget policy mismatch")
            if ("record_batch_size" in data) != (self.record_batch_size is not None) or (
                self.record_batch_size is not None
                and (type(data["record_batch_size"]) is not int or data["record_batch_size"] != self.record_batch_size)
            ):
                raise ValueError("Grain record_batch_size changed. Restore the saved record layout or start a new run.")
            saved = data.get("mix_unit", "row")
            if saved is None or saved != planner.get("mix_unit", "row"):
                raise ValueError("Grain cursor and planner mix_unit disagree")
            if self.cfg.saved_mix_unit is not None and saved != self.cfg.saved_mix_unit:
                raise ValueError("Grain cursor mix_unit changed after preflight. Start with a fresh cursor.")
            unit = resolve_mix_unit(self.cfg.streams, self.cfg.mix_unit, saved=saved)
            return sha256(raw).hexdigest(), unit

        _, unit = self.group.agree(check)
        self._reset(state_dict["data_plan"], restored_unit=unit)

    @property
    def supports_record_layout(self) -> bool:
        """Delivery constraints shared by record placement and execution compaction."""
        return (
            self.record_batch_size is not None and self.m >= 2 and self.cfg.mode == "strict"
            and not self.cfg.validation and self.cfg.streams[0].data_type == "messages"
            and not self.causal_rows and self.delivery is None and not self.visual[2]
            and not (self.mm and self.cfg.varlen)
        )

    def bind_record_isolation(self, backend: Literal["flex", "varlen"]):
        """Bind the verified worker backend before checkpoint peek or producer startup."""
        self._transition("bind", record_isolation=backend)
        self._record_isolation = backend

    @property
    def balanced_records(self) -> bool:
        return self._record_isolation in ("flex", "varlen") and self.m == 2 and self.supports_record_layout

    def _plan(self):
        if self.cfg.validation:
            refs = tuple(islice(self.eval_rows, self.m * self.dp_size * self.pipeline_width))
            if not refs:
                return None
            plan = StepPlan(self.index, tuple(r.row for r in refs))
        else:
            plan = self.planner.advance()
            if plan is None:
                return None
            refs = self.planner.refs
        grid = place_grain_rows(
            plan, dp=self.dp_size, local_batch_size=self.m, pipeline_microbatches=self.pipeline_width,
            record_batch_size=self.record_batch_size, packed_trace=self.packed_trace,
            record_trajectories=int(self.weighted), repeating=self.cfg.mode == "infinite",
            balance_records=self.balanced_records,
        )
        return plan, refs, grid

    def _dummy(self, *, whole_row=False):
        x = torch.full((self.size,), self.cfg.pad_id, dtype=torch.long)
        return dict(
            input=x,
            positions=torch.arange(self.size) if whole_row else torch.full_like(x, -1),
            padding_mask=torch.ones_like(x, dtype=torch.bool),
        ), torch.full_like(x, -100)

    def _check_window(self, plan, waves, reserve_batch):
        # `waves` are this rank's microbatches (gas). Each wave holds `self.m`
        # rows of `self.size` token slots, so the product is exactly the
        # token count stored across `self.batches`, not a per-microbatch
        # count (`self.m` is rows per microbatch).
        tokens = len(waves) * self.size * self.m
        # The device guard measures the real occupancy of the local step
        # and compares it against its own budget. It must not read the pipe
        # budget: that budget is a fuse for a pathological row, and scaling
        # it would scale the OOM protection with it.
        occupied_patches = visual_patches = 0
        for wave in waves:
            for i in wave:
                if i is None:
                    continue
                row = plan.rows[i]
                visual_patches += row.visual_patches
                occupied_patches += patch_bytes(row.visual_patches, image_family(self.local[row.stream_id].config))
        stream_bytes = 4 if self._stream_indices else 0
        occupancy = occupied_patches + tokens * (TOKEN_BYTES + int(self.cfg.num_mtp_layers > 0) + stream_bytes)
        if occupancy > self.cfg.device_memory_budget:
            raise ValueError("prepared window budget")
        if reserve_batch is not None:
            reserve_batch(len(waves), occupied_patches, visual_patches)

    def _local(self, plan, refs, grid):
        waves = grid[self.dp_rank]
        self.seals = []
        blocks = self.cfg.block_metrics is not None and self.cfg.block_metrics.enabled
        jobs = (
            (refs[i].row.stream_id, refs[i], self.size, self.cfg.pad_id, blocks)
            for wave in waves
            for i in wave
            if i is not None
        )
        results = self.workers.ordered(jobs)
        self.batches = []
        records = []
        for wave in waves:
            rows = []
            codes = []
            # Finite no_pack text has complete records followed by unused
            # slots. Let the flat collator pad that suffix itself. Retain
            # independent expected rows for the seal and per-row checks.
            used = len(wave)
            if (
                wave[-1] is None and self.budget_policy == "cumulative"
                and self.cfg.streams[0].pack_strategy.value == "no_pack"
                and is_finite_text_quota(self.cfg.streams)
            ):
                used = wave.index(None)
            for i in wave:
                if i is None:
                    rows.append(self._dummy(whole_row=used < len(wave)))
                    if blocks:
                        codes.append(torch.zeros(self.size, dtype=torch.uint8))
                    continue
                output, labels, seal = next(results)
                if blocks:
                    codes.append(output.pop("block_type_ids"))
                if row_seal(refs[i], output, labels) != seal:
                    raise ValueError("worker drift")
                rows.append((output, labels))
            for o, y in rows:
                if self.weighted and "loss_weights" not in o:
                    o["loss_weights"] = y.ne(-100).float()
                if ("loss_weights" in o) != self.weighted:
                    raise ValueError("unexpected weights")
            rope = None
            if self.visual[2] and any("pixel_values" in o for o, _ in rows):
                from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator

                from titaninfra.data.multimodal.mm_collate import _MRopeStub

                ids, merge, _ = self.visual
                rope = flat_tensor_id(
                    [
                        MultiModalCollator._build_mrope_positions(
                            _MRopeStub(merge),
                            o["input"],
                            torch.as_tensor(o.get("grid_thw", []), dtype=torch.long).reshape(-1, 3),
                            None,
                            o["positions"],
                            image_token_id=ids["image_id"],
                            video_token_id=ids["video_id"],
                        )
                        for o, _ in rows
                    ]
                )
            expected_id, single_row_ids = _flat_batch_ids(
                rows, [plan.rows[i] for i in wave if i is not None], self.weighted,
                special_tokens=self.visual[0], rope=rope,
            )
            b = self.collate(rows if used == len(wave) else rows[:used])
            invalid = (b.input < 0) | (b.input >= self.cfg.label_vocab_size)
            if invalid.any():
                index = invalid.nonzero()[0].item()
                raise ValueError(
                    f"input {b.input[index].item()} at token {index} outside [0, {self.cfg.label_vocab_size})"
                )
            if type(b) is not TokenizedTrainingMicrobatch:
                raise ValueError("wrong microbatch type")
            if rope is not None and (
                "mrope_positions" not in b.model_kwargs or tensor_id(b.model_kwargs["mrope_positions"]) != rope
            ):
                raise ValueError("mRoPE drift")
            if _batch_id(b) != expected_id:
                raise ValueError("batch tensor drift")
            self.seals.append(expected_id)
            slots = len(wave) * self.size
            if b.labels.numel() != slots or b.padding_mask.numel() != slots:
                raise ValueError("microbatch counts")
            if self.cfg.num_mtp_layers:
                # Each packed fragment restarts at position zero, including
                # a single-token fragment present only in the final label.
                tails = []
                for row, index in enumerate(wave):
                    if index is None:
                        continue
                    ref = refs[index]
                    last = ref.spans[-1]
                    tails.append((row * self.size + ref.row.input_tokens - 1, last.stop - last.start - 1))
                attach_mtp_target_mask(b, tails)
            kw = b.model_kwargs
            patches = images = 0
            inputs = losses = 0
            for j, (i, (o, y)) in enumerate(zip(wave, rows, strict=True)):
                sl = slice(j * self.size, (j + 1) * self.size)
                mask = b.padding_mask[sl]
                labels = b.labels[sl]
                n = int((~mask).sum())
                loss = int(labels.ne(-100).sum())
                if not torch.equal(mask, torch.arange(self.size) >= n):
                    raise ValueError("row count drift")
                inputs += n
                losses += loss
                actual = [b.input[sl], b.positions[sl], mask, labels]
                expected = [o["input"], o["positions"], o["padding_mask"], y]
                if self.weighted:
                    w = kw["loss_kwargs"]["loss_weights"][sl]
                    if w[n:].any() or not w.isfinite().all() or (w < 0).any():
                        raise ValueError("bad weights")
                    actual.append(w)
                    expected.append(o["loss_weights"])
                if (
                    any(not torch.equal(x, z) or x.dtype != z.dtype for x, z in zip(actual, expected, strict=True))
                    or labels[n:].ne(-100).any()
                ):
                    raise ValueError("collation drift")
                if i is None:
                    if n or loss or "pixel_values" in o:
                        raise ValueError("nonempty dummy")
                    continue
                r = plan.rows[i]
                if self._stream_indices and refs[i].row.stream_id != r.stream_id:
                    raise ValueError("materialized row disagrees with planned stream")
                if (n, loss) != (r.input_tokens, r.loss_tokens):
                    raise ValueError("row count drift")
                if "pixel_values" in o:
                    end = patches + r.visual_patches
                    stop = images + len(o["grid_thw"])
                    pv = kw["pixel_values"][patches:end]
                    grid_tensor = kw["grid_thw"][images:stop]
                    if not torch.equal(pv, o["pixel_values"]) or not torch.equal(
                        grid_tensor, torch.tensor(o["grid_thw"])
                    ):
                        raise ValueError("visual drift")
                    actual.extend([pv, grid_tensor])
                    patches, images = end, stop
                    if "mrope_positions" in kw:
                        actual.append(kw["mrope_positions"][sl])
                if self.cfg.num_mtp_layers:
                    actual.append(kw["loss_kwargs"]["mtp_target_mask"][sl])
                    single_row_ids = None  # The target mask was attached after the batch check.
                row_ids = single_row_ids if single_row_ids is not None else [tensor_id(x) for x in actual]
                records.append((i, n, loss, digest(row_ids)))
            if patches != len(kw.get("pixel_values", ())) or images != len(kw.get("grid_thw", ())):
                raise ValueError("extra images")
            if blocks:
                ids = torch.cat(codes)
                if not self.weighted or not torch.equal(ids.ne(0), b.labels.ne(-100)):
                    raise ValueError("unsupported block metrics labels")
                b.model_kwargs["loss_kwargs"]["block_type_ids"] = ids
            if self._stream_indices:
                # Workers returned complete rows from these exact references.
                # The plan supplies both placement and the per-stream ledger.
                sources = (
                    (self._stream_indices[plan.rows[i].stream_id] if i is not None else -1, self.size)
                    for i in wave
                )
                attach_stream_ids(b, sources)
            if blocks or self.cfg.num_mtp_layers or self._stream_indices:
                self.seals[-1] = _batch_id(b)
            if int(b.loss_token_counts) != losses or b.routing_token_counts.tolist() != [inputs]:
                raise ValueError("microbatch counts")
            self.batches.append(b)
        return len(self.batches), records

    def _cp_payload(self):
        from torch.utils._pytree import tree_flatten

        # Validate and stage views before the world exchanges producer errors.
        descriptors, tensors = [], []
        for batch in self.batches:
            leaves, spec = tree_flatten({f.name: getattr(batch, f.name) for f in fields(batch)})
            metadata = []
            for value in leaves:
                if isinstance(value, torch.Tensor):
                    if value.device.type != "cpu" or value.layout != torch.strided or value.is_quantized:
                        raise ValueError("expected dense CPU batch tensor")
                    tensors.append(value.detach().contiguous())
                    metadata.append((tuple(value.shape), value.dtype))
                elif type(value) in (int, float, str, bool, type(None)):
                    metadata.append(value)
                else:
                    raise ValueError("unsupported CP/TP/PP batch metadata")
            descriptors.append((spec, metadata))
        return (descriptors, self.seals), tensors

    def _deliver(self, owner, payload):
        from torch.utils._pytree import tree_unflatten

        header, tensors = payload if payload is not None else (None, ())
        packet = [header]
        dist.broadcast_object_list(packet, src=owner, group=self.delivery, device=torch.device("cpu"))
        descriptors, self.seals = packet[0]
        source = iter(tensors)
        if payload is None:
            self.batches = []
        for spec, metadata in descriptors:
            leaves = []
            for value in metadata:
                if isinstance(value, tuple):
                    shape, dtype = value
                    value = next(source) if payload is not None else torch.empty(shape, dtype=dtype, device="cpu")
                    if value.numel():
                        dist.broadcast(value, src=owner, group=self.delivery)
                leaves.append(value)
            if payload is None:
                self.batches.append(TokenizedTrainingMicrobatch(**tree_unflatten(leaves, spec)))

    def prepare_step(
        self, *, reserve_batch: Callable[[int, int, int], None] | None = None,
        record_isolation: Literal["flex", "varlen"] | None = None,
    ):
        """Bind a physical placement once, after the worker proves document isolation."""
        g = self.group
        layout = (self._record_isolation or "independent") if record_isolation is None else record_isolation
        self._transition("prepare", record_isolation=layout)
        self._record_isolation = layout
        if self.closed:
            raise ValueError("closed")
        if self.info:
            return self.info
        item = g.leader(self._plan)
        if item is None:
            return None
        plan, refs, grid = item
        owner = self.producers[self.dp_rank]
        payload = None

        def prepare_local():
            nonlocal payload
            if g.rank != owner:
                return None
            self._check_window(plan, grid[self.dp_rank], reserve_batch)
            report = self._local(plan, refs, grid)
            if self.delivery is not None:
                payload = self._cp_payload()
            return report

        reports = g.collect(prepare_local)
        results = [reports[r] for r in self.producers]
        if self.delivery is not None:
            self._deliver(owner, payload)
        gas = len(grid[0])
        records = sorted(r for _, rows in results for r in rows)
        inputs = tuple(sum(r[1] for r in rows) for _, rows in results)
        losses = tuple(sum(r[2] for r in rows) for _, rows in results)
        if (
            (
                self.cfg.moe
                and self.budget_policy == "exact"
                and (gas != 1 or any(n != self.m * self.size for n in inputs) or inputs != losses)
            )
            or plan.step != self.index
            or any(length != gas for length, _ in results)
            or [r[0] for r in records] != list(range(len(refs)))
            or sum(inputs) != plan.global_input_tokens
            or sum(losses) != plan.global_loss_tokens
            or not sum(losses)
            or not self.cfg.validation
            and self.budget_policy == "exact"
            and sum(inputs) != self.target
        ):
            raise ValueError("global accounting mismatch")
        ledger = {k: Counts(0, 0, 0) for k in self.local}
        for r in plan.rows:
            x, y, z = ledger[r.stream_id]
            ledger[r.stream_id] = Counts(x + r.input_tokens, y + r.loss_tokens, z + r.trajectories)
        hashes = tuple(r[3] for r in records)
        slots = gas * self.dp_size * self.m * self.size
        self.pending = plan
        self.record_placement = grid if self.record_batch_size is not None else None
        self.drawn = 0
        self.info = Update(
            plan.step,
            gas,
            sum(inputs),
            sum(losses),
            plan.global_trajectories,
            ledger,
            inputs,
            losses,
            slots,
            len(refs) * self.size - sum(inputs),
            slots - len(refs) * self.size,
            plan.digest,
            digest(hashes),
            hashes,
        )
        self._prepared = digest(_update_fields(self.info, plan, self.record_placement))
        return self.info

    def _matches_prepared_ledger(self) -> bool:
        return (
            self.pending is not None
            and self.info is not None
            and digest(_update_fields(self.info, self.pending, self.record_placement)) == self._prepared
        )

    def matches_prepared_draw(self) -> bool:
        """Recheck a rejected update before persisting a recovery request.

        Only the failure path needs to rehash all drawn rows. For causal rows
        the iterator substitutes positions, so the original seals cannot
        attest to the positions actually consumed by the model.
        """
        return (
            not self.closed
            and not self.poison
            and not self.cfg.validation
            and not self.causal_rows
            and not self.cfg.varlen
            and self.info is not None
            and self.drawn == self.info.gas == len(self.batches) == len(self.seals)
            and self._matches_prepared_ledger()
            and all(_batch_id(batch) == seal for batch, seal in zip(self.batches, self.seals, strict=True))
        )

    def _check_commit(self, step):
        if (
            self.cfg.validation
            or self.info is None
            or type(step) is not int
            or step != self.index
            or self.drawn != self.info.gas
            or (self.budget_policy == "exact" and self.info.global_input_tokens != self.target)
            or not self._matches_prepared_ledger()
            or sum(int((~b.padding_mask).sum()) for b in self.batches) != self.info.rank_inputs[self.dp_rank]
            or sum(int(b.labels.ne(-100).sum()) for b in self.batches) != self.info.rank_losses[self.dp_rank]
        ):
            raise ValueError("invalid commit")

    def commit(self, step):
        self._transition("commit", step=step)

        def publish():
            self.planner.ack(self.pending)
            return self._encode(self.planner)

        self.poison = True
        self._bytes = self.group.leader(publish)
        self.poison = False
        self.drawn = 0
        self.index += 1
        self.info = self.pending = None
        self.record_placement = None
        self.batches = []

    def __iter__(self):
        return self._iterate(self.generation)

    def _iterate(self, generation):
        try:
            while True:
                self._transition("draw", generation)
                if self.cfg.validation and self.cfg.steps is not None and self.index >= self.cfg.steps:
                    return
                if self.info is None and self.prepare_step() is None:
                    return
                if self.drawn >= self.info.gas:
                    raise ValueError("commit required")
                self.drawn += 1
                batch = self.batches[self.drawn - 1]
                if self.causal_rows:
                    # Keep the sealed packed row intact; Flex infers document boundaries from position resets.
                    batch = replace(batch, positions=torch.arange(self.size, dtype=batch.positions.dtype))
                yield batch
                if self.cfg.validation and self.drawn == self.info.gas:
                    self.index += 1
                    self.drawn = 0
                    self.info = self.pending = None
        finally:
            if self.cfg.validation and self._auto_close_validation:
                self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                if self.workers:
                    self.workers.close()
            finally:
                self.batches = []
                try:
                    self.group.close()
                finally:
                    if self._prior_masks and self._cpu_budget is not None:
                        restored, eligible = restore_process_threads(
                            self._prior_masks, cpus=self._cpu_budget.training_cpus,
                        )
                        self._placement.update(restored=restored, eligible=eligible)
                        if restored != eligible:
                            self._placement["reason"] = "partial_thread_restore"
                        self._prior_masks.clear()
