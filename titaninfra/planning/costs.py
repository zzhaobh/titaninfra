"""CPU-only byte accounting for a proposed mesh. No tensor allocation or runtime discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from math import ceil, prod
from typing import TYPE_CHECKING

from titaninfra.config._inkling2 import MODEL_FLAVORS
from titaninfra.config.gpu import resolve_generator_slots
from titaninfra.config.train import compile_freeze_patterns
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN

if TYPE_CHECKING:
    from titaninfra.config import ClusterConfig, ModelConfig, RLConfig, TrainConfig

    from .mesh import Allocation, Mesh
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
    largest_export: int | None = None


def _inventory(model, train, shapes, mesh, rl, assumptions, pending):
    local = shapes.local_parameters
    if not local:
        pending.append("Trace physical parameter shards before estimating trainer storage and FSDP payloads.")
        return _Inventory()
    if len(local) != mesh.dp_shard or mesh.tp * mesh.cp * mesh.pp != 1:
        raise ValueError("Parameter layouts must match the proposed trainer shard coordinates.")
    rules = train.freeze_params or ()
    if rules and train.data_loading == "full_preload" and rl is None:
        assumptions.append("In-memory freeze_params sets LR to zero. Gradients and optimizer state remain allocated.")
        rules = ()
    frozen_vision = set()
    if train.vision_training is not None:
        if model.family != "inkling2_loop" or not shapes.layouts:
            pending.append("Resolve vision backbone and connector training groups before counting active weights.")
            return _Inventory()
        # Mini declares the nested merger as its connector. SFT trains both
        # groups by default while RL inherits the frozen vision policy.
        for group in ("backbone", "connector"):
            if train.vision_training.lr_multiplier_for(group, frozen_by_default=rl is not None) is None:
                frozen_vision.add(group)
    if not shapes.layouts:
        pending.append("Per-tensor layouts are needed for collective staging, export chunks and optimizer roles.")
        if model.freeze_router:
            return _Inventory()
        if rules:
            if tuple(rules) != ("vision_encoder",) or len(shapes.local_vision_parameters) != len(local):
                return _Inventory()
            local = tuple(n - v for n, v in zip(local, shapes.local_vision_parameters, strict=True))
        return _Inventory(active=local)

    patterns = compile_freeze_patterns(rules)
    active, muon = [0] * mesh.dp_shard, [0] * mesh.dp_shard
    experts = active_experts = largest_gather = largest_export = 0
    for layout in shapes.layouts:
        numel = prod(layout.shape)
        live = 0
        for name in layout.names:
            expert = ".routed_experts." in name
            width = mesh.edp_shard if expert else mesh.dp_shard
            if width > 1:
                largest_gather = max(largest_gather, numel // mesh.ep if expert else numel)
            if expert:
                experts += numel
            if frozen_vision and name.startswith("vision_encoder."):
                group = "connector" if name.startswith("vision_encoder.merger.") else "backbone"
                if group in frozen_vision:
                    continue
            if (model.freeze_router and name.endswith(".router.gate.weight")) or any(p.search(name) for p in patterns):
                continue
            live += 1
            largest_export = max(largest_export, numel)
            if expert:
                active_experts += numel
        for shard in range(mesh.dp_shard):
            size = prod(layout.local_shape(shard)) * live
            active[shard] += size
            if layout.muon_matrix_shape:
                muon[shard] += size
    return _Inventory(tuple(active), tuple(muon), experts, active_experts, largest_gather, largest_export)


def _optimizer(train, model, inventory, moment_width, assumptions, pending):
    if train.optimizer.name == "AdamW":
        return tuple(n * 2 * moment_width for n in inventory.active)
    if (
        train.optimizer.name == "DistMuon"
        and model.name == "inkling2_loop/Mini"
        and inventory.muon
        and any(inventory.muon)
    ):
        assumptions.append("Mini DistMuon uses one FP32 momentum per candidate element and AdamW pairs elsewhere.")
        pending.append("Confirm DistMuon candidate ownership, redistribution and Newton–Schulz workspace on workers.")
        return tuple(m * 4 + (n - m) * 2 * moment_width for n, m in zip(inventory.active, inventory.muon, strict=True))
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
        buffers.append(_bytes(inventory.largest_gather, max(compute, reduction)))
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
        inputs = _bytes(residual, shapes.effective_layers)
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
    weights = _bytes(shapes.global_parameters, 2)
    payload = sum(inventory.active) * 2 if inventory.active else None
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
) -> CostReport:
    """Estimate local bytes from an already resolved allocation. Only storage floors reject a candidate."""
    pending = [
        "Measure per-device allocated and reserved peaks, allocator overhead and available capacity on the workers.",
        "Verify device support and measure collective latency, workspace and overlap on the actual interconnect.",
    ]
    assumptions = [
        "Bytes use decimal GPU capacity. Only mandatory resident trainer master weights form the capacity floor.",
        "Warm gradients use master precision. AdamW counts two moments per active element, excluding step counters. "
        "BF16 state uses two bytes per moment. Native state follows parameter storage.",
        "Training counts one hidden block input per effective layer visit for one full microbatch. "
        "Logits, intra-block temporaries, padding overhead and allocator reservations are excluded.",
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
    reduction = 4 if model.reduce_dtype == "fp32" else 2
    moment = 2 if train.optimizer.state_dtype == "bf16" else master
    if model.dtype == "mxfp8":
        pending.append("MXFP8 uses a BF16 compute reference. Measure packed weights, scales and conversion workspaces.")
    inventory = _inventory(model, train, shapes, mesh, rl, assumptions, pending)
    optimizer = _optimizer(train, model, inventory, moment, assumptions, pending)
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
        weight = grad = state = host = host_grad = 0
        if rank is not None:
            shard = rank % mesh.dp_shard
            weight = shapes.local_parameters[shard] * master if shapes.local_parameters else None
            grad = inventory.active[shard] * master if inventory.active else None
            state = optimizer[shard] if optimizer else None
            if model.cpu_offload:
                host, host_grad = _sum(weight, state), grad
                weight = grad = state = 0
            elif fraction and state is not None:
                host = ceil(state * fraction)
                state -= host
            if capacity is not None and weight is not None and weight > capacity:
                violations.append(
                    f"Trainer rank {rank} on device {device} needs at least {weight} bytes for "
                    f"model.param_dtype={model.param_dtype} weights. cluster.gpu_memory_gb allows "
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
            RankCost(device, rank, replica, weight, target, payload if replica is not None else 0, tuple(phases))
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
