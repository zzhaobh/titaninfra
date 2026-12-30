"""CPU-only byte accounting for a proposed mesh. No tensor allocation or runtime discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from math import ceil, prod
from types import EllipsisType
from typing import TYPE_CHECKING

from titaninfra.config._dist_muon import resolve_dist_muon
from titaninfra.config._inkling2 import MODEL_FLAVORS
from titaninfra.config._kimi_vl_matrices import kimi_vl_parameter_role
from titaninfra.config.gpu import resolve_generator_slots
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN

from .shapes import needs_preload_freeze_check, parameter_ownership

if TYPE_CHECKING:
    from titaninfra.config import ClusterConfig, ModelConfig, RLConfig, TrainConfig

    from .mesh import Allocation, Mesh
    from .ownership import ParameterOwnership
    from .shapes import ShapeReport


def _sum(*values: int | None) -> int | None:
    if any(n is None for n in values):
        return None
    return sum(n for n in values if n is not None)


def _bytes(count: int | None, width: int) -> int | None:
    return None if count is None else count * width


@dataclass(frozen=True, slots=True)
class PhaseCost:
    """One steady-state scenario on one device. Unknown terms propagate to the sum."""

    phase: str
    weights_bytes: int | None = 0
    gradients_bytes: int | None = 0
    optimizer_bytes: int | None = 0
    activations_bytes: int | None = 0
    collective_buffer_bytes: int | None = 0
    generator_weights_bytes: int | None = 0
    kv_cache_bytes: int | None = 0
    publication_buffer_bytes: int | None = 0
    host_offload_bytes: int | None = 0
    estimated_bytes: int | None = field(init=False)

    def __post_init__(self):
        if self.phase == "environment":
            # Simulator state and rendering buffers are owned by the bound adapter.
            object.__setattr__(self, "estimated_bytes", None)
            return
        total = _sum(
            self.weights_bytes,
            self.gradients_bytes,
            self.optimizer_bytes,
            self.activations_bytes,
            self.collective_buffer_bytes,
            self.generator_weights_bytes,
            self.kv_cache_bytes,
            self.publication_buffer_bytes,
        )
        object.__setattr__(self, "estimated_bytes", total)


@dataclass(frozen=True, slots=True)
class RankCost:
    """One row per allocated GPU, including dedicated generators and vector environments."""

    device_id: int
    trainer_rank: int | None
    generator_replica: int | None
    weight_lower_bound_bytes: int | None
    generator_target_bytes: int | None
    publication_payload_bytes: int | None
    phases: tuple[PhaseCost, ...]


@dataclass(frozen=True, slots=True)
class CollectiveCost:
    """Idealized outbound payload per participating rank for one invocation."""

    axis: str
    operation: str
    ranks: tuple[int, ...]
    device_ids: tuple[int, ...]
    crosses_nodes: bool
    sent_bytes_per_rank: int | None


@dataclass(frozen=True, slots=True)
class PeakComparison:
    device_id: int
    phase: str
    estimated_bytes: int | None
    allocated_bytes: int
    error_bytes: int | None
    relative_error: float | None


@dataclass(frozen=True, slots=True)
class CostReport:
    capacity_bytes: int | None
    ranks: tuple[RankCost, ...]
    collectives: tuple[CollectiveCost, ...]
    capacity_violations: tuple[str, ...]
    assumptions: tuple[str, ...]
    pending: tuple[str, ...]

    def compare_peaks(self, phase: str, allocated_bytes_by_device: Mapping[int, int]) -> tuple[PeakComparison, ...]:
        """Compare matching max_memory_allocated receipts, keyed by allocated device ID.

        "step" uses the larger of training and optimizer. Supply one matched
        warm window per call. Signed error is estimate minus observation.
        No files are read and measurements never alter the admission decision.
        """
        devices = {r.device_id: r for r in self.ranks}
        if not allocated_bytes_by_device or any(
            type(k) is not int or k not in devices or type(v) is not int or v <= 0
            for k, v in allocated_bytes_by_device.items()
        ):
            raise ValueError("Supply positive allocated bytes for one or more allocated device IDs.")
        result = []
        for device, observed in sorted(allocated_bytes_by_device.items()):
            rank = devices[device]
            phases = {p.phase: p.estimated_bytes for p in rank.phases}
            if phase == "step" and rank.trainer_rank is not None:
                a, b = phases["training"], phases["optimizer"]
                estimate = max(a, b) if a is not None and b is not None else None
            elif phase in phases:
                estimate = phases[phase]
            else:
                raise ValueError(f"No {phase!r} phase on device {device}.")
            error = None if estimate is None else estimate - observed
            result.append(
                PeakComparison(device, phase, estimate, observed, error, None if error is None else error / observed)
            )
        return tuple(result)


@dataclass(frozen=True, slots=True)
class _Inventory:
    active: tuple[int, ...] = ()
    muon: tuple[int, ...] = ()
    experts: int | None = None
    active_experts: int | None = None
    largest_gather: int | None = None
    largest_reduction: int | None = None
    largest_export: int | None = None
    prediction_weights: int = 0
    active_predictions: int = 0


def _matrix_owners(
    model: ModelConfig, train: TrainConfig, shapes: ShapeReport, mesh: Mesh, pending: list[str],
    *, saved_matrix_layout: str | None = None,
) -> set[str] | None:
    """Match active storage to the same roles consumed by the matrix optimizers."""
    from .shapes import _ADAMW, _DENSE, _EXPERT, _QUERY, _layout, mini_language_inventory

    adapter = resolve_dist_muon(
        train, model, dp_shard=mesh.dp_shard, saved_matrix_layout=saved_matrix_layout
    ).layout
    if adapter not in ("loop", "kimi_vl"):
        # Unbound v2 reports use the text matrix family for this unmeasured
        # cost. Changing that pending label alone would invalidate their bytes.
        label = "matrix" if adapter == "qkv" and saved_matrix_layout is None else adapter
        pending.append(f"Trace DistMuon {label} matrix ownership before counting local state.")
        return None

    text = mini_language_inventory() if adapter == "loop" else {}
    aliases = dict(shapes.aliases)
    matrices = set()
    for layout in shapes.layouts:
        for name in layout.names:
            if name in aliases or name.startswith("vision_encoder."):
                continue
            if adapter == "loop":
                shape, role = text.get(name, (None, None))
                if shape != layout.shape or role not in (_DENSE, _EXPERT, _ADAMW, _QUERY):
                    pending.append(f"Resolve DistMuon role and shape for {name}.")
                    return None
                matrix = role in (_DENSE, _EXPERT)
            else:
                try:
                    role = kimi_vl_parameter_role(name, layout.shape)
                except ValueError as exc:
                    pending.append(f"Resolve DistMuon role and shape for {name}. {exc}")
                    return None
                matrix = role in ("dense", "expert")
                if role == "dense" and len(layout.shape) == 3:
                    role = "stacked"
            # Momentum follows the physical shard even when an owner gathers
            # whole matrices or receives no rows for a particular tensor.
            expected = _layout([name], layout.shape, role, mesh.dp_shard, mesh.ep)
            if (layout.first_axis, layout.matrix_rows) != (expected.first_axis, expected.matrix_rows):
                pending.append(f"Verify DistMuon storage placement for {name} on the proposed mesh.")
                return None
            if matrix:
                matrices.add(name)
    return matrices


def _inventory(
    model, train, shapes, mesh, owners: ParameterOwnership | None, assumptions, pending, *, saved_matrix_layout=None
):
    local = shapes.local_parameters
    if not local:
        pending.append("Trace physical parameter shards before estimating trainer storage and FSDP payloads.")
        return _Inventory()
    if len(local) != mesh.dp_shard or mesh.tp * mesh.cp * mesh.pp != 1:
        raise ValueError("Parameter layouts must match the proposed trainer shard coordinates.")
    if owners is None:
        pending.append("Reconcile physical shards, ties and transformed owners before counting gradients and state.")
        return _Inventory()
    if owners.legacy_zero_lr:
        assumptions.append("Historical zero-LR groups retain gradients, optimizer state and gradient reductions.")
    if not owners.draft_only and train.moe_bias_schedule and train.moe_bias_schedule.calibration_steps:
        assumptions.append("The calibration zero LR does not remove gradients, optimizer state or gradient reductions.")
    if owners.frozen and not owners.draft_only:
        assumptions.append(
            "Frozen target weights remain resident and participate in forward gathers. "
            "Only trainable target parameters contribute gradients, reductions and optimizer state."
        )
        pending.append(
            "Verify skipped weight gradients and collectives, saved activations and recomputation on workers. "
            "Frozen operations can still require input gradients. Measure warm step time and peak bytes."
        )
    trainable = set(owners.trainable)
    matrices = None
    if not owners.draft_only and train.optimizer.name == "DistMuon":
        matrices = _matrix_owners(model, train, shapes, mesh, pending, saved_matrix_layout=saved_matrix_layout)
    aliases = dict(shapes.aliases)
    active, muon = [0] * mesh.dp_shard, [0] * mesh.dp_shard
    experts = active_experts = largest_gather = largest_reduction = largest_export = 0
    prediction_weights = active_predictions = 0
    for layout in shapes.layouts:
        numel = prod(layout.shape)
        live = matrix_count = 0
        for name in layout.names:
            if name in aliases:
                continue
            expert = ".routed_experts." in name
            prediction = name.startswith(("mtp.", "mtp_layers."))
            if prediction:
                prediction_weights += numel
            width = mesh.edp_shard if expert else mesh.dp_shard
            payload = numel // mesh.ep if expert else numel
            if width > 1:
                largest_gather = max(largest_gather, payload)
            if expert:
                experts += numel
            if name not in trainable:
                continue
            if width > 1:
                largest_reduction = max(largest_reduction, payload)
            live += 1
            if matrices and name in matrices:
                matrix_count += 1
            if prediction:
                active_predictions += numel
            else:
                largest_export = max(largest_export, numel)
            if expert:
                active_experts += numel
        for shard in range(mesh.dp_shard):
            size = prod(layout.local_shape(shard))
            active[shard] += size * live
            muon[shard] += size * matrix_count
    return _Inventory(
        tuple(active),
        tuple(muon) if matrices else (),
        experts,
        active_experts,
        largest_gather,
        largest_reduction,
        largest_export,
        prediction_weights,
        active_predictions,
    )


def _optimizer(train, inventory, master_width, moment_width, assumptions, pending):
    if train.optimizer.name == "AdamW":
        return tuple(n * 2 * moment_width for n in inventory.active)
    if train.optimizer.name == "DistMuon" and any(inventory.muon):
        assumptions.append(
            f"DistMuon uses one {master_width}-byte momentum per local matrix element and two "
            f"{moment_width}-byte AdamW moments per other trainable element. Tied storage counts once."
        )
        pending.append("Verify DistMuon role bindings, redistribution and Newton–Schulz workspace on workers.")
        return tuple(
            m * master_width + (n - m) * 2 * moment_width for n, m in zip(inventory.active, inventory.muon, strict=True)
        )
    pending.append(f"Resolve {train.optimizer.name} matrix and AdamW groups before counting optimizer storage.")
    return ()


def _traffic(model, mesh, cluster, allocation, shapes, inventory, compute, reduction, tokens, pending):
    """One parameter sweep or one layer operation, independent of the data-dependent GAS."""
    records = []
    ids = allocation.trainer_device_ids

    def add(axis, operation, payload, *, factor=1):
        width = getattr(mesh, axis)
        if width == 1:
            return
        for ranks in mesh.groups(axis):
            devices = tuple(ids[i] for i in ranks)
            size = payload(ranks) if callable(payload) else payload
            if size is not None and operation != "stage_send":
                size = (size * factor * (width - 1) + width - 1) // width
            records.append(
                CollectiveCost(
                    axis, operation, ranks, devices, len({i // cluster.gpus_per_node for i in devices}) > 1, size
                )
            )

    active = sum(inventory.active) if inventory.active else None
    dense, trainable = shapes.global_parameters, active
    if mesh.ep > 1:
        expert, live = inventory.experts, inventory.active_experts
        dense = None if dense is None or expert is None else dense - expert
        trainable = None if active is None or live is None else active - live
        add("edp_shard", "all_gather", None if expert is None else expert // mesh.ep * compute)
        add("edp_shard", "reduce_scatter", None if live is None else live // mesh.ep * reduction)
    add("dp_shard", "all_gather", _bytes(dense, compute))
    add("dp_shard", "reduce_scatter", _bytes(trainable, reduction))
    add(
        "dp_replicate",
        "all_reduce",
        lambda ranks: inventory.active[ranks[0] % mesh.dp_shard] * reduction if inventory.active else None,
        factor=2,
    )

    hidden = _bytes(shapes.hidden_size, compute * tokens)
    partition = mesh.tp if model.enable_sequence_parallel else 1
    residual = None if hidden is None else hidden // partition
    if model.enable_sequence_parallel:
        add("tp", "all_gather", hidden)
        add("tp", "reduce_scatter", hidden)
    else:
        add("tp", "all_reduce", hidden, factor=2)
    add("pp", "stage_send", residual)
    kv = None
    if shapes.num_kv_heads and shapes.head_dim:
        kv = 2 * shapes.num_kv_heads * shapes.head_dim * tokens * compute // mesh.tp
    add("cp", "kv_exchange", None if kv is None else kv * mesh.cp)
    routed = None if hidden is None or not shapes.top_k else hidden * shapes.top_k // mesh.tp
    add("ep", "dispatch", routed)
    add("ep", "combine", routed)
    if any(c.sent_bytes_per_rank is None for c in records):
        pending.append("Supply missing attention or expert layouts to resolve collective payloads.")
    return tuple(records), residual, routed, kv


def _communication_buffer(model, mesh, inventory, compute, reduction, residual, routed, kv):
    buffers = [0]
    if mesh.dp_shard > 1 or mesh.edp_shard > 1:
        buffers.append(_bytes(inventory.largest_gather, compute))
        buffers.append(_bytes(inventory.largest_reduction, reduction))
    if mesh.ep > 1:
        buffers.append(_bytes(routed, 2))
    if mesh.tp > 1 or mesh.pp > 1:
        buffers.append(_bytes(residual, mesh.tp if model.enable_sequence_parallel else 1))
    if mesh.cp > 1:
        buffers.append(kv)
    return None if None in buffers else max(buffers)


def _offload_storage(size: int, copies: int) -> tuple[int, int]:
    """One-way payload and pinned pool bytes for separate TorchTitan 0.5 offload groups."""
    if size < 1 << 20:
        return 0, 0
    # _PinnedBufferPool.acquire rounds each storage before reaching the host allocator.
    return size * copies, (1 << (size - 1).bit_length()) * copies


def _block_inputs(model, shapes, tokens, residual, assumptions, pending):
    """Estimate logical device inputs and the simultaneous host pool for one microbatch."""
    inputs = None
    if shapes.effective_layers and model.pp == 1:
        streams = next((p.shape[0] for p in shapes.layouts if "hc_head_base" in p.names), 1)
        inputs = _bytes(residual, shapes.effective_layers * streams)
        if any(name.startswith(("mtp.", "mtp_layers.")) for p in shapes.layouts for name in p.names):
            depth = shapes.effective_layers - shapes.num_layers
            inputs = _sum(inputs, _bytes(residual, depth))
            assumptions.append(
                f"Training includes {depth} prediction blocks with one additional token embedding per depth "
                f"and {streams} residual streams per block. Measure extra head logits and loss workspace."
            )
    if inputs is None:
        pending.append("Resolve block widths, layer visits and pipeline stage lifetimes for activation estimates.")
    if model.ac_mode != "full" or model.ac_offload_regions:
        pending.append("Profile tensors retained inside blocks for the requested checkpoint and offload regions.")
    if model.fsdp_defer_gradient_reduction or model.fsdp_reshard_after_forward == "never":
        pending.append("Include unsharded gradients or retained full parameters when profiling accumulation.")
    host_inputs = 0
    if model.ac_offload_block_input:
        pending.append("Verify actual block-input copies, storage aliases, pool reuse and reload overlap on workers.")
        if inputs is None or shapes.hidden_size is None:
            host_inputs = None
        else:
            # Only Mini supports this flag. Each block receives the snapshots
            # appended at earlier boundaries. The loop resets to the prelude on
            # every pass. Aliases are deduplicated within a group, not across visits.
            spec = MODEL_FLAVORS[model.flavor]
            loop = spec.loop
            previous = [len(range(0, i, spec.block_size)) for i in range(spec.num_layers)]
            snapshots = sum(previous) + (loop.passes - 1) * sum(previous[loop.start : loop.end])
            hidden_copy, hidden_pool = _offload_storage(residual, shapes.effective_layers)
            snapshot_copy, snapshot_pool = _offload_storage(tokens * shapes.hidden_size * 4, snapshots)
            inputs -= hidden_copy
            host_inputs = hidden_pool + snapshot_pool
            assumptions.append(
                f"Per rank and full microbatch, {shapes.effective_layers} hidden inputs and {snapshots} FP32 snapshot "
                f"inputs give {hidden_copy + snapshot_copy} bytes of device-to-host copies and {host_inputs} bytes "
                "of pinned buffers in host_offload_bytes. Each eligible storage of at least 1 MiB rounds up "
                "to a power of two in the pool. Check actual widths after trimming."
            )

    if model.family == "inkling2_loop" and shapes.effective_layers and shapes.num_layers:
        # _mix_blocks returns FP32 [tokens, streams, hidden] outside the layer.
        # messages_TQD is a keyword argument, outside positional input offload.
        visits = shapes.effective_layers - shapes.num_layers
        width = next((prod(p.shape[1:]) for p in shapes.layouts if "message_query" in p.names), None)
        if width is None:
            pending.append("Trace message_query to estimate recurrent block inputs.")
        inputs = _sum(inputs, _bytes(width, visits * tokens * 4))
        assumptions.append(
            "Each repeated core visit includes one FP32 message input on device. "
            "Logical inputs exclude shared snapshots and need not be resident simultaneously."
        )
    return inputs, host_inputs


def _serving(rl, shapes, allocation, inventory, assumptions, pending):
    if rl is None:
        return 0, 0, 0
    generator = rl.generator
    replicas = len(allocation.generator_device_ids)
    concurrency = resolve_generator_slots(rl.resources, generator, replicas=replicas)
    context = generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN
    cache = None
    if shapes.num_kv_heads and shapes.head_dim and shapes.effective_layers and rl.model.family != "qwen3_5":
        cache = 2 * 2 * shapes.num_kv_heads * shapes.head_dim * shapes.effective_layers * context * concurrency
    else:
        pending.append("Trace the serving model's attention and recurrent cache layout before estimating KV bytes.")
    policy = shapes.global_parameters
    if policy is not None and inventory.prediction_weights:
        policy -= inventory.prediction_weights
        assumptions.append(
            "The generator and dense policy refresh exclude trainer-only prediction layers. "
            "Shared embeddings and the output projection count once each, or once together when tied."
        )
    weights = _bytes(policy, 2)
    payload = (sum(inventory.active) - inventory.active_predictions) * 2 if inventory.active else None
    if rl.weights.backend != "nccl" or rl.weights.match_inkling2_hf_export_dtypes:
        payload = None
        pending.append("Measure sparse deltas, shadow copies or HF mixed-dtype publication buffers.")
    assumptions.extend(
        (
            f"Each TP1 replica uses a BF16 policy reference and {concurrency} sequences of {context} tokens. "
            "KV assumes two full-context BF16 tensors per attention visit with no prefix sharing.",
            "The generator target is a fraction of nominal GPU capacity. It already includes weights and KV. "
            "Publication models one gathered trainer tensor and one incoming BF16 tensor per replica. "
            "Payload counts trainable BF16 elements per receiver for one dense refresh.",
            "Trainer weights and warm optimizer states stay resident during rollout and publication. "
            "Colocated replicas sleep during updates and wake only weights for publication.",
        )
    )
    pending.append(
        "Measure vLLM cache blocks, model format, wakeup, preserved weights, export grouping, "
        "CUDA graphs, draft or auxiliary models and simultaneous process peaks."
    )
    if allocation.sleep_level == 1:
        assumptions.append(
            "After the first sleep, vLLM retains reusable CPU buffers after wake. Each warm phase includes "
            "one BF16 policy backup per sleeping replica in host_offload_bytes, including generator-only devices."
        )
    elif allocation.sleep_level == 2:
        pending.append(
            "Measure the level-2 CPU backup per replica. Preserved tensors can share allocations with other "
            "weights. Their host footprint remains unknown across warm phases."
        )
    return weights, cache, payload


def estimate_costs(
    model: ModelConfig,
    train: TrainConfig,
    *,
    cluster: ClusterConfig,
    mesh: Mesh,
    allocation: Allocation,
    shapes: ShapeReport,
    rl: RLConfig | None,
    ownership: ParameterOwnership | None | EllipsisType = ...,
    saved_matrix_layout: str | None = None,
) -> CostReport:
    """Use the candidate's ownership (including unknown) or resolve it for a standalone call."""
    draft_only = rl is None and getattr(train.speculative, "draft_only", False)
    pending = [
        "Measure per-device allocated and reserved peaks, allocator overhead and available capacity on the workers.",
        "Verify device support and measure collective latency, workspace and overlap on the actual interconnect.",
    ]
    storage = (
        "Bytes use decimal GPU capacity. The frozen target storage floor uses the narrower of parameter and "
        "compute precision. Phase estimates budget parameter precision for all target weights.",
        "draft_only keeps target weights and forward gathers without target backward or optimizer state.",
    ) if draft_only else (
        "Bytes use decimal GPU capacity. Only mandatory resident trainer master weights form the capacity floor.",
        "Warm gradients use master precision. AdamW counts two moments per active element, excluding step counters. "
        "BF16 state uses two bytes per moment. Native state follows parameter storage.",
        "Training counts one hidden block input per effective layer visit for one full microbatch. "
        "Logits, intra-block temporaries, padding overhead and allocator reservations are excluded.",
    )
    assumptions = [
        *storage,
        "Collective bytes are outbound per rank. FSDP counts one sweep, replica reduction one synchronization, "
        "and other axes one layer operation. Ring estimates ignore padding. EP assumes uniform top-k traffic. "
        "PP counts one boundary send and CP one exchange of KV blocks.",
        "Communication workspace uses the largest single gathered or reduced tensor, residual, KV block or "
        "EP send and receive pair. Scheduling, coalescing, recomputation and accumulation can change peaks.",
    ]
    capacity = None
    if cluster.gpu_memory_gb is not None:
        nominal = Decimal(str(cluster.gpu_memory_gb))
        if not nominal.is_finite():
            raise ValueError("Set cluster.gpu_memory_gb to a finite positive decimal capacity.")
        capacity = int(nominal * 1_000_000_000)
    if capacity is None:
        pending.append("Set cluster.gpu_memory_gb to check mandatory trainer storage against nominal capacity.")
    master = 4 if model.param_dtype == "fp32" else 2
    compute = 4 if model.dtype == "fp32" else 2
    # TorchTitan narrows frozen parameters before fully_shard. The CPU shape
    # inventory lacks per-module exceptions, so separate admission from budgeting.
    floor_width = min(master, compute) if draft_only else master
    if floor_width < master:
        pending.append(
            "Verify resident frozen target bytes on workers. Weights in preserve_dtype_params retain "
            "their original precision and can exceed the storage floor."
        )
    reduction = 4 if model.reduce_dtype == "fp32" else 2
    moment = 2 if train.optimizer.state_dtype == "bf16" else master
    if model.dtype == "mxfp8":
        pending.append("MXFP8 uses a BF16 compute reference. Measure packed weights, scales and conversion workspaces.")
    if ownership is ...:
        ownership = parameter_ownership(model, train, shapes, rl=rl)
    if needs_preload_freeze_check(train):
        if ownership is not None and not ownership.legacy_zero_lr:
            assumptions.append("Fresh full_preload estimates assume no saved optimizer in the checkpoint folder.")
        pending.append(
            "Verify saved optimizer groups for historical zero-LR parameters before full_preload resume. "
            "A local checkpoint takes precedence over model-only initialization."
        )
    request = (rl if rl is not None else train).speculative
    if request is not None and request.detached:
        assumptions.append("Target storage excludes the independent draft and its optimizer.")
        pending.append("Measure private draft state, gradients and retained target features on workers.")
    if draft_only and ownership is not None and (not ownership.draft_only or ownership.trainable):
        raise ValueError("draft_only needs a fully frozen target")
    if draft_only and ownership is None:
        pending.append("Trace frozen target weights and forward gathers on the worker mesh.")
        inventory = _Inventory(active=(0,) * mesh.dp_shard, active_experts=0, largest_reduction=0)
    else:
        inventory = _inventory(
            model, train, shapes, mesh, ownership, assumptions, pending, saved_matrix_layout=saved_matrix_layout
        )
    if draft_only:
        optimizer = (0,) * mesh.dp_shard
        fraction = 0.0
    else:
        optimizer = _optimizer(train, inventory, master, moment, assumptions, pending)
        fraction = train.optimizer.adamw_moment_cpu_offload_fraction if train.optimizer.name == "AdamW" else 0.0
    if 0 < fraction < 1:
        pending.append("AdamW host placement uses the requested byte fraction. Verify rounding to whole parameters.")
    tokens = train.local_batch_size * train.seq_len // mesh.cp
    collectives, residual, routed, kv = _traffic(
        model,
        mesh,
        cluster,
        allocation,
        shapes,
        inventory,
        compute,
        reduction,
        tokens,
        pending,
    )
    comm = _communication_buffer(model, mesh, inventory, compute, reduction, residual, routed, kv)
    if draft_only:
        # No saved target backward inputs. Forward temporaries and detached
        # decoder features still need measurement before estimating a peak.
        inputs, host_inputs = None, 0
    else:
        inputs, host_inputs = _block_inputs(model, shapes, tokens, residual, assumptions, pending)
    gen_weights, cache, payload = _serving(rl, shapes, allocation, inventory, assumptions, pending)
    trainers = {device: rank for rank, device in enumerate(allocation.trainer_device_ids)}
    replicas = {device: i for i, device in enumerate(allocation.generator_device_ids)}
    environments = set(allocation.environment_device_ids)
    if environments:
        pending.append(
            "Measure resident simulator state, rendering buffers and host memory on each dedicated environment GPU."
        )
    violations, ranks = [], []
    for device in sorted(trainers.keys() | replicas.keys() | environments):
        if device in environments:
            ranks.append(
                RankCost(
                    device_id=device,
                    trainer_rank=None,
                    generator_replica=None,
                    weight_lower_bound_bytes=None,
                    generator_target_bytes=None,
                    publication_payload_bytes=0,
                    phases=(PhaseCost("environment", host_offload_bytes=None),),
                )
            )
            continue
        rank, replica = trainers.get(device), replicas.get(device)
        weight = weight_floor = grad = state = host = host_grad = 0
        if rank is not None:
            shard = rank % mesh.dp_shard
            local = shapes.local_parameters[shard] if shapes.local_parameters else None
            weight = _bytes(local, master)
            weight_floor = _bytes(local, floor_width)
            grad = inventory.active[shard] * master if inventory.active else None
            state = optimizer[shard] if optimizer else None
            if model.cpu_offload:
                host, host_grad = _sum(weight, state), grad
                weight = weight_floor = grad = state = 0
            elif fraction and state is not None:
                host = ceil(state * fraction)
                state -= host
            if capacity is not None and weight_floor is not None and weight_floor > capacity:
                basis = (
                    f"frozen target weights at {floor_width} bytes per element"
                    if draft_only else f"model.param_dtype={model.param_dtype} weights"
                )
                violations.append(
                    f"Trainer rank {rank} on device {device} needs at least {weight_floor} bytes for "
                    f"{basis}. cluster.gpu_memory_gb allows "
                    f"{capacity} bytes. Increase capacity or shard over more trainer devices."
                )

        target = None
        if replica is not None and capacity is not None:
            target = int(capacity * allocation.gpu_memory_utilization[replica])
        awake, awake_kv = (gen_weights, cache) if replica is not None else (0, 0)
        sleeping = replica is not None and allocation.sleep_level is not None
        retained = awake
        if sleeping:
            retained = None if rl.resources.sleep_preserve_parameter_names else 0
            # CuMem reuses the host backup across wake/sleep cycles. Level 2
            # discards only allocations whose entire contents can be rewritten.
            backup = awake if allocation.sleep_level == 1 else None
            host = _sum(host, backup)
        working = rank is not None
        phases = []
        for phase in ("training", "optimizer"):
            backward = phase == "training" and working
            phases.append(
                PhaseCost(
                    phase,
                    weight,
                    grad,
                    state,
                    activations_bytes=inputs if backward else 0,
                    collective_buffer_bytes=comm if backward else 0,
                    generator_weights_bytes=retained,
                    kv_cache_bytes=0 if sleeping else awake_kv,
                    host_offload_bytes=_sum(host, host_grad, host_inputs if backward else 0),
                )
            )
        if rl is not None:
            phases.append(
                PhaseCost(
                    "rollout",
                    weight,
                    optimizer_bytes=state,
                    generator_weights_bytes=awake,
                    kv_cache_bytes=awake_kv,
                    host_offload_bytes=host,
                )
            )
            staging = (
                None
                if payload is None
                else _bytes(
                    inventory.largest_export,
                    (master if working else 0) + (2 if replica is not None else 0),
                )
            )
            phases.append(
                PhaseCost(
                    "publication",
                    weight,
                    optimizer_bytes=state,
                    generator_weights_bytes=awake,
                    kv_cache_bytes=0 if sleeping else awake_kv,
                    publication_buffer_bytes=staging,
                    host_offload_bytes=host,
                )
            )
        ranks.append(
            RankCost(device, rank, replica, weight_floor, target, payload if replica is not None else 0, tuple(phases))
        )
    if capacity is not None and any(
        p.estimated_bytes is not None and p.estimated_bytes > capacity for r in ranks for p in r.phases
    ):
        pending.append("A phase estimate exceeds nominal capacity. Measure rank peaks and review workload or sharding.")
    if any(
        r.generator_target_bytes is not None
        and gen_weights is not None
        and cache is not None
        and gen_weights + cache > r.generator_target_bytes
        for r in ranks
    ):
        pending.append(
            "The full-context serving estimate exceeds the generator target. Check concurrency and KV blocks."
        )
    return CostReport(capacity, tuple(ranks), collectives, tuple(violations), tuple(assumptions), tuple(pending))
