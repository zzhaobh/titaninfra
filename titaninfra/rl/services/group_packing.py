"""Build one TorchTitan policy batch and expose its data-parallel columns."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.services.policy_age import sample_loss_tokens
from titaninfra.rl.token_counts import single_objective_count

if TYPE_CHECKING:
    from torchtitan.rl.observability.metrics import Metric
    from torchtitan.rl.trainer.batcher import Batcher, TrainerStepBatch, TrainingMicrobatch
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    from titaninfra.config import ExpertReplayConfig

type PackedGrid = tuple[tuple[tuple[TrainingMicrobatch, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class GroupPackingInput:
    """One admitted group and its already converted training samples."""

    group_id: str
    behavior_version: int
    sample_group: TrainingSampleGroup


@dataclass(frozen=True, slots=True)
class PackedBatchLayout:
    dp_degree: int
    num_pp_microbatches: int
    slots_per_rank: int
    num_microbatch_groups: int


@dataclass(frozen=True, slots=True)
class PackedBatchManifest:
    update_key: Any
    batch_index: int
    group_ids: tuple[str, ...]
    behavior_versions: tuple[int, ...]
    layout: PackedBatchLayout
    loss_tokens: int
    routing_tokens: int
    packed_group_ids: tuple[str, ...]
    rank_loss_tokens: tuple[int, ...]
    rank_routing_tokens: tuple[int, ...]
    loss_tokens_by_behavior_version: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class PackedRankBatch:
    """One local DP column and the global normalizers shared by all ranks."""

    manifest: PackedBatchManifest
    dp_rank: int
    microbatch_groups: tuple[tuple[TrainingMicrobatch, ...], ...]
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor
    metrics: tuple[Metric, ...]


@dataclass(frozen=True, slots=True)
class PackedGroupBatch:
    """The global grid remains with its builder; trainers receive their column."""

    manifest: PackedBatchManifest
    microbatch_groups: PackedGrid
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor
    metrics: tuple[Metric, ...]

    def column(self, dp_rank: int) -> PackedRankBatch:
        if type(dp_rank) is not int or not 0 <= dp_rank < self.manifest.layout.dp_degree:
            raise ValueError(f"no packed column for DP rank {dp_rank!r}")
        return PackedRankBatch(
            manifest=self.manifest,
            dp_rank=dp_rank,
            microbatch_groups=tuple(tuple(row[dp_rank] for row in group) for group in self.microbatch_groups),
            global_loss_token_counts=self.global_loss_token_counts,
            global_routing_token_counts=self.global_routing_token_counts,
            metrics=self.metrics,
        )


class LocalGroupBatchBuilder:
    """Adapt the pinned Batcher without changing its packing or token shifts.

    Call once per dispatch on the component that owns admitted groups. Sample
    conversion uses the existing trainer bridge before this boundary. Each
    dispatch owns its Batcher, so a partial batch or failed build leaves no
    buffered samples for the next dispatch.
    """

    def __init__(
        self,
        *,
        batcher_factory: Callable[..., Batcher],
        batcher_kwargs: Mapping[str, Any],
        dp_shard: int | None = None,
        balance: bool = False,
        spread_sparse: bool = False,
    ) -> None:
        self._factory = batcher_factory
        self._kwargs = dict(batcher_kwargs)
        if self._kwargs.get("rdma_min_tensor_bytes") is not None:
            raise ValueError("LocalGroupBatchBuilder requires rdma_min_tensor_bytes=None")
        self._kwargs["rdma_min_tensor_bytes"] = None
        self._dp_degree = self._kwargs["dp_degree"]
        self._slots = self._kwargs["num_tokens_per_microbatch_per_dp_rank"]
        self._context = self._kwargs["max_context_length"]
        self._pp = self._kwargs.get("num_pp_microbatches", 1)
        if any(
            type(value) is not int or value < 1 for value in (self._dp_degree, self._slots, self._context, self._pp)
        ):
            raise ValueError("packed DP degree, token slots, context and PP microbatches must be positive integers")
        if self._context > self._slots:
            raise ValueError("packed context exceeds the token capacity per DP rank")
        if balance and self._pp != 1:
            raise ValueError("packed row balancing requires one PP microbatch per group")
        if (balance or spread_sparse) and (type(dp_shard) is not int or 2 * dp_shard != self._dp_degree):
            raise ValueError("packed row balancing and spreading require two complete HSDP replicas")
        self._dp_shard = dp_shard
        self._balance = balance
        self._spread_sparse = spread_sparse
        self._expert_replay = self._kwargs.get("expert_replay")

    def build(
        self,
        *,
        update_key: Any,
        batch_index: int,
        groups: Sequence[GroupPackingInput],
    ) -> PackedGroupBatch:
        """Pack admitted groups once, using the exact dispatch prompt count."""
        if type(batch_index) is not int or batch_index < 0:
            raise ValueError("batch_index must be a nonnegative integer")
        groups = tuple(groups)
        if not groups:
            raise ValueError("packing requires at least one admitted group")
        limit = self._kwargs.get("num_prompts_per_train_step", len(groups))
        if len(groups) > limit:
            raise ValueError(f"packing received {len(groups)} admitted groups for a limit of {limit}")

        batcher = self._factory(**{**self._kwargs, "num_prompts_per_train_step": len(groups)})
        upstream_ids, loss_by_version, expected_routing = self._validate_groups(groups, batcher)
        batch = None
        for index, group in enumerate(groups):
            batch, trainable = batcher.add_training_samples(training_sample_group=group.sample_group)
            if not trainable or (batch is not None) != (index == len(groups) - 1):
                raise ValueError("the pinned Batcher did not pack exactly the admitted groups")
        if batch is None or tuple(batch.group_ids) != tuple(sorted(upstream_ids)):
            raise ValueError("the packed group IDs disagree with the dispatch")

        grid = self._arrange_grid(batch)
        rank_loss, rank_routing = self._validate_grid(grid)
        loss = _count(batch.global_loss_token_counts, "global loss tokens")
        routing = _count(batch.global_routing_token_counts, "global routing tokens")
        if (loss, routing) != (sum(rank_loss), sum(rank_routing)):
            raise ValueError("packed DP columns disagree with the global token counts")
        if (loss, routing) != (sum(loss_by_version.values()), expected_routing):
            raise ValueError("packed token counts disagree with the admitted samples")

        manifest = PackedBatchManifest(
            update_key=update_key,
            batch_index=batch_index,
            group_ids=tuple(group.group_id for group in groups),
            behavior_versions=tuple(group.behavior_version for group in groups),
            layout=PackedBatchLayout(self._dp_degree, self._pp, self._slots, len(grid)),
            loss_tokens=loss,
            routing_tokens=routing,
            packed_group_ids=tuple(upstream_ids[group_id] for group_id in batch.group_ids),
            rank_loss_tokens=rank_loss,
            rank_routing_tokens=rank_routing,
            loss_tokens_by_behavior_version=tuple(sorted(loss_by_version.items())),
        )
        return PackedGroupBatch(
            manifest,
            grid,
            batch.global_loss_token_counts,
            batch.global_routing_token_counts,
            tuple(batch.metrics),
        )

    def _validate_groups(
        self, groups: Sequence[GroupPackingInput], batcher: Batcher
    ) -> tuple[dict[int, str], dict[int, int], int]:
        """Reject inputs that the pinned Batcher would silently drop or relabel."""
        ids: set[str] = set()
        upstream_ids: dict[int, str] = {}
        loss_by_version: dict[int, int] = {}
        routing = 0
        for group in groups:
            if not isinstance(group.group_id, str) or not group.group_id or group.group_id in ids:
                raise ValueError(f"duplicate or invalid admitted group ID {group.group_id!r}")
            if type(group.behavior_version) is not int or group.behavior_version < 0:
                raise ValueError(f"group {group.group_id!r} needs a nonnegative behavior version")
            converted = group.sample_group
            if converted.group_id in upstream_ids or not converted.training_samples:
                raise ValueError(f"group {group.group_id!r} needs unique, nonempty training samples")
            for sample in converted.training_samples:
                if sample.rollout_id.group_id != converted.group_id:
                    raise ValueError(f"sample in group {group.group_id!r} belongs to a different group")
                if (sample.min_policy_version, sample.max_policy_version) != (group.behavior_version,) * 2:
                    raise ValueError(f"sample in group {group.group_id!r} disagrees with its behavior version")
                if not 1 <= batcher.num_tokens_to_pack(sample) <= self._context:
                    raise ValueError(f"sample in group {group.group_id!r} is outside the packed context")
                # Match the pinned builder's label shift and float32 behavior-logprob packing.
                routing += len(sample.token_ids) - 1
                version = group.behavior_version
                loss_by_version[version] = loss_by_version.get(version, 0) + sample_loss_tokens(sample)
            ids.add(group.group_id)
            upstream_ids[converted.group_id] = group.group_id
        return upstream_ids, loss_by_version, routing

    def _arrange_grid(self, batch: TrainerStepBatch) -> PackedGrid:
        # The explicit local transport checked at binding guarantees the leaf type.
        packed = cast("list[list[list[TrainingMicrobatch]]]", batch.microbatch_groups)
        if not packed:
            raise ValueError("the Batcher returned no accumulation groups")
        if any(len(group) != self._pp for group in packed):
            raise ValueError("packed group has an unexpected number of PP microbatches")
        if any(len(row) != self._dp_degree for group in packed for row in group):
            raise ValueError("packed row has an unexpected number of DP columns")
        grid = tuple(tuple(tuple(row) for row in group) for group in packed)
        shard = self._dp_shard
        if self._spread_sparse and shard is not None:
            from titaninfra.rl.services.trainer import _spread_sparse_row

            grid = tuple(tuple(tuple(_spread_sparse_row(row, dp_shard=shard)) for row in group) for group in grid)
        if self._balance and shard is not None:
            from titaninfra.rl.diagnostics.packing_balance import balance_rows

            rows, _ = balance_rows((group[0] for group in grid), dp_shard=shard)
            grid = tuple((tuple(row),) for row in rows)
        return grid

    def _validate_grid(self, grid: PackedGrid) -> tuple[tuple[int, ...], tuple[int, ...]]:
        loss_by_rank = [0] * self._dp_degree
        routing_by_rank = [0] * self._dp_degree
        for group in grid:
            for row in group:
                for rank, leaf in enumerate(row):
                    loss, routing = _validate_leaf(leaf, slots=self._slots, expert_replay=self._expert_replay)
                    loss_by_rank[rank] += loss
                    routing_by_rank[rank] += routing
        return tuple(loss_by_rank), tuple(routing_by_rank)


def validate_packed_rank_batch(
    batch: PackedRankBatch,
    *,
    dp_rank: int,
    dp_degree: int,
    num_pp_microbatches: int,
    slots_per_rank: int,
    expert_replay: ExpertReplayConfig | None,
) -> None:
    """Check a received column against the initialized trainer before backward."""
    manifest = batch.manifest
    if batch.dp_rank != dp_rank or not 0 <= dp_rank < dp_degree:
        raise ValueError("packed DP column does not match the local trainer rank")
    layout = manifest.layout
    if (layout.dp_degree, layout.num_pp_microbatches, layout.slots_per_rank) != (
        dp_degree,
        num_pp_microbatches,
        slots_per_rank,
    ):
        raise ValueError("received packed layout does not match the bound trainer mesh")
    if not batch.microbatch_groups or len(batch.microbatch_groups) != layout.num_microbatch_groups:
        raise ValueError("received packed batch has an unexpected number of accumulation groups")
    if any(len(group) != num_pp_microbatches for group in batch.microbatch_groups):
        raise ValueError("received packed group has an unexpected number of PP microbatches")

    versions = manifest.behavior_versions
    counts = manifest.loss_tokens_by_behavior_version
    if (
        len(versions) != len(manifest.group_ids)
        or any(type(version) is not int or version < 0 for version in versions)
        or any(type(version) is not int or type(count) is not int or count < 0 for version, count in counts)
        or len(counts) != len(set(versions))
        or {version for version, _ in counts} != set(versions)
        or sum(count for _, count in counts) != manifest.loss_tokens
    ):
        raise ValueError("received behavior version counts disagree with the admitted groups or loss denominator")

    local_loss = local_routing = 0
    for group in batch.microbatch_groups:
        for leaf in group:
            loss, routing = _validate_leaf(leaf, slots=slots_per_rank, expert_replay=expert_replay)
            local_loss += loss
            local_routing += routing
    for name, count, global_expected, local_expected, by_rank in (
        ("loss", batch.global_loss_token_counts, manifest.loss_tokens, local_loss, manifest.rank_loss_tokens),
        (
            "routing",
            batch.global_routing_token_counts,
            manifest.routing_tokens,
            local_routing,
            manifest.rank_routing_tokens,
        ),
    ):
        if (
            len(by_rank) != dp_degree
            or by_rank[dp_rank] != local_expected
            or sum(by_rank) != global_expected
            or _count(count, f"global {name} tokens") != global_expected
        ):
            raise ValueError(f"received {name} counts do not match the DP column and global manifest")


def _validate_leaf(
    leaf: TrainingMicrobatch, *, slots: int, expert_replay: ExpertReplayConfig | None
) -> tuple[int, int]:
    for name in (
        "input",
        "labels",
        "positions",
        "loss_mask",
        "padding_mask",
        "generator_logprobs",
        "advantages",
        "temperature",
    ):
        value = getattr(leaf, name)
        if value.device.type != "cpu" or value.shape != (slots,):
            raise ValueError(f"packed {name} must match the bound CPU token layout")
    loss_mask, padding = leaf.loss_mask, leaf.padding_mask
    if loss_mask.dtype != torch.bool or padding.dtype != torch.bool or (loss_mask & padding).any():
        raise ValueError("invalid packed loss and padding masks")
    loss = _count(leaf.loss_token_counts, "local loss tokens")
    routing = _count(leaf.routing_token_counts, "local routing tokens")
    if loss != int((loss_mask & torch.isfinite(leaf.generator_logprobs)).sum()):
        raise ValueError("packed loss count disagrees with the effective action mask")
    if routing != int((~padding).sum()):
        raise ValueError("packed routing count disagrees with the padding mask")
    spec = expert_replay
    if spec is not None and spec.enabled:
        replay = leaf.model_kwargs.get("routed_experts")
        if not isinstance(replay, RoutedExpertsReplayInput):
            raise ValueError("packed R3 requires the native routed expert payload on each DP rank")
        routes = replay.tensor
        if (
            routes.device.type != "cpu"
            or routes.shape != (slots, spec.num_route_layers, spec.top_k)
            or routes.dtype not in (torch.int16, torch.int32)
        ):
            raise ValueError("packed R3 routes disagree with the bound token and expert layout")
        smallest, largest = torch.aminmax(routes.flatten(1), dim=1)
        if (padding & ((smallest != -1) | (largest != -1))).any():
            raise ValueError("packed R3 padding requires sentinel routes")
        if (~padding & ((smallest < 0) | (largest >= spec.num_experts))).any():
            raise ValueError("packed R3 live rows require valid expert IDs")
    return loss, routing


def _count(value: torch.Tensor, name: str) -> int:
    if value.device.type != "cpu" or value.dtype != torch.int64:
        raise ValueError(f"{name} must be a CPU int64 count")
    count = int(single_objective_count(value, name))
    if count < 0:
        raise ValueError(f"{name} cannot be negative")
    return count
