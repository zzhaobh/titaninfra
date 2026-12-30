"""Assign each Grain row to one dense DP rank, independent of model partitioning."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torchtitan.components.data.types import TrainingMicrobatch
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from titaninfra.data.grain_workers import Group


@dataclass(frozen=True)
class Member:
    """One rank's ordered global peers, including itself, on each dense axis."""

    dp: tuple[int, ...]
    cp: tuple[int, ...]
    tp: tuple[int, ...]
    pp: tuple[int, ...]
    cp_name: str | None = None
    private_channel: bool = False

    @property
    def axes(self):
        return self.dp, self.cp, self.tp, self.pp


def columns(members: list[Member], *, dp: int, tp: int, pp: int) -> tuple[tuple[int, ...], ...]:
    """Prove the Cartesian mesh before creating groups or broadcasting data.

    The first rank in each column owns a complete pre-shard input. PP can
    be outermost. EP overlays DP-shard, CP and TP, so it adds no data axis.
    """
    if not members:
        raise ValueError("empty Grain mesh")
    sizes = (dp, len(members[0].cp), tp, pp)
    if any(type(n) is not int or n < 1 for n in sizes) or prod(sizes) != len(members):
        raise ValueError("invalid dense world DP x CP x TP x PP dimensions")
    lookup = {}
    for rank, member in enumerate(members):
        if tuple(map(len, member.axes)) != sizes or any(rank not in a for a in member.axes):
            raise ValueError("inconsistent dense mesh dimensions or membership")
        coordinate = tuple(a.index(rank) for a in member.axes)
        if coordinate in lookup:
            raise ValueError("duplicate dense mesh coordinate")
        lookup[coordinate] = rank

    for coord, rank in lookup.items():
        for axis, peers in enumerate(members[rank].axes):
            for i, peer in enumerate(peers):
                if type(peer) is not int or lookup[(*coord[:axis], i, *coord[axis + 1 :])] != peer:
                    raise ValueError("inconsistent DP x CP x TP x PP mesh")
                if axis == 1 and members[peer].cp_name != members[rank].cp_name:
                    raise ValueError("inconsistent CP group identity")

    return tuple(
        tuple(lookup[(i, *position)] for position in product(*(range(n) for n in sizes[1:]))) for i in range(dp)
    )


@dataclass(frozen=True)
class Delivery:
    owners: tuple[int, ...]
    channel: dist.ProcessGroup | None
    cp_group: dist.ProcessGroup | None
    tp_rank: int


def bind_delivery(
    group: Group,
    *,
    context: ParallelismContext | None,
    dp: int,
    dp_rank: int,
    dp_ranks,
    cp_group: dist.ProcessGroup | None,
    tp: int,
    pp: int,
) -> Delivery:
    """Resolve mesh peers on the control channel, then bind CPU delivery."""
    rank = group.rank

    def dimensions():
        if context is not None and group.size > 1:
            if (
                (context.dp_replicate * context.dp_shard, context.tp, context.pp) != (dp, tp, pp)
                or dp * context.cp * tp * pp != group.size
            ):
                raise ValueError("configured layout differs from dense world DP mesh")
        return dp, tp, pp, context is not None, cp_group is not None

    group.agree(dimensions)
    if dp == group.size and tp == pp == 1 and cp_group is None:
        # Plain DP checks rank and peers in the loader's collective preflight.
        return Delivery(tuple(range(group.size)), None, None, 0)

    def membership():
        nonlocal cp_group
        if context is not None:

            def native(axis, size):
                return context.get_mesh(axis).get_group() if size > 1 else None

            native_cp = native("cp", context.cp)
            if cp_group is not None and cp_group is not native_cp:
                raise ValueError("inconsistent CP group identity")
            cp_group = native_cp
            dense = native("dp", dp)
            peers = (rank,) if dense is None else tuple(dist.get_process_group_ranks(dense))
            if dp_ranks is not None and tuple(dp_ranks) != peers:
                raise ValueError("dp_ranks differ from the trainer mesh")
            tensor, pipeline = native("tp", tp), native("pp", pp)
        else:
            if tp != 1 or pp != 1:
                raise ValueError("TP and PP require the trainer's dense mesh")
            if cp_group is None:
                from torchtitan.distributed.context_parallel import spmd_mesh_group

                cp_group = spmd_mesh_group("cp")
            if cp_group is None or cp_group.size() < 2:
                raise ValueError("require dense world DP or an explicit trainer mesh")
            if dp_ranks is None and dp != 1:
                raise ValueError("CP delivery requires dp_ranks for multi-rank DP")
            peers = (rank,) if dp_ranks is None else tuple(dp_ranks)
            tensor = pipeline = None

        if type(dp_rank) is not int or not 0 <= dp_rank < len(peers) or peers[dp_rank] != rank:
            raise ValueError("logical data rank differs from the trainer mesh")

        def partners(axis):
            return (rank,) if axis is None else tuple(dist.get_process_group_ranks(axis))

        return Member(
            peers,
            partners(cp_group),
            partners(tensor),
            partners(pipeline),
            None if cp_group is None else cp_group.group_name,
            cp_group is not None and group._needs_host(cp_group),
        )

    mesh = group.collect(membership)
    partition = columns(mesh, dp=dp, tp=tp, pp=pp)
    channel = cp_group
    # All ranks create subgroups in the same order, including non-members.
    for column in partition:
        if tp * pp > 1 or any(mesh[r].private_channel for r in column):
            host = group.host_group(column)
            if rank in column:
                channel = host
    return Delivery(tuple(col[0] for col in partition), channel, cp_group, mesh[rank].tp.index(rank))


def pipeline_groups(batches: list[TrainingMicrobatch], width: int) -> list[list[TrainingMicrobatch]]:
    """Pass one full schedule invocation per accumulation group to TorchTitan."""
    if type(width) is not int or width < 1 or not batches or len(batches) % width:
        raise ValueError("incomplete pipeline microbatch group")
    return [batches[i : i + width] for i in range(0, len(batches), width)]


def _compact_records(batch, lengths, width, slots):
    """Gather independently shifted records in order. Pixels and grids are already flat and ordered."""
    kwargs = batch.model_kwargs
    loss = kwargs["loss_kwargs"]
    if kwargs.keys() - {"loss_kwargs", "special_tokens", "pixel_values", "grid_thw"} or loss.keys() - {
        "loss_weights",
        "stream_ids",
        "block_type_ids",
        "mtp_target_mask",
    }:
        raise ValueError("unknown Grain record payload")
    offsets = torch.arange(width).expand(len(lengths), -1)
    padding = offsets >= torch.tensor(lengths)[:, None]
    if not torch.equal(batch.padding_mask, padding.flatten()) or not torch.equal(
        batch.positions, offsets.masked_fill(padding, -1).flatten()
    ):
        raise ValueError("Grain record boundaries differ from the sealed rows")

    # Keep original padding values for every token-aligned field. Do not
    # re-shift a concatenated wire: that would route each internal EOS.
    live = (~batch.padding_mask).nonzero().flatten()
    index = live
    if slots > len(live):
        index = torch.cat((live, batch.padding_mask.nonzero().flatten()[: slots - len(live)]))

    def take(tensor):
        if tensor.shape != batch.input.shape:
            raise ValueError("Grain record token axis mismatch")
        return tensor.index_select(0, index)

    return replace(
        batch,
        input=take(batch.input),
        labels=take(batch.labels),
        positions=take(batch.positions),
        padding_mask=take(batch.padding_mask),
        model_kwargs={**kwargs, "loss_kwargs": {key: take(value) for key, value in loss.items()}},
    )


def compact_record_groups(
    groups,
    *,
    loader,
    update,
    isolation: Literal["flex", "varlen"] | None = None,
    variable_length: bool = False,
    loss_num_chunks: int = 1,
):
    """Compact the delivered records before the model's position adapter.

    By default all peers must fit one common row. Only a caller with
    verified support for uneven rank lengths can request local extents.
    The loss wrapper still splits each local tensor into equal chunks.
    """
    # A prefetched producer may already hold a different step. Only
    # compact where the consumer can verify its own active ledger.
    check_ledger = getattr(loader, "_matches_prepared_ledger", None)
    if isolation not in ("flex", "varlen") or not callable(check_ledger):
        return groups
    if (isolation == "varlen") != loader.cfg.varlen:
        raise ValueError("Grain document isolation disagrees with the bound attention backend")
    if not loader.supports_record_layout:
        return groups
    if type(variable_length) is not bool or type(loss_num_chunks) is not int or loss_num_chunks < 1:
        raise ValueError("invalid Grain compaction shape or loss chunk count")
    plan, grid = loader.pending, loader.record_placement
    if (
        loader.info is not update
        or loader.drawn != update.gas
        or len(groups) != update.gas
        or plan is None
        or len(plan.rows) != loader.record_batch_size
        or not grid
        or len(grid) != loader.dp_size
        or not check_ledger()
    ):
        raise ValueError("Grain compaction requires the active, fully drawn update")
    result = groups
    for index, (group, batch, wave) in enumerate(zip(groups, loader.batches, zip(*grid, strict=True), strict=True)):
        if len(group) != 1 or group[0] is not batch:
            raise ValueError("Grain compaction received a different microbatch")
        # Keep every participant, including a dummy, on its original
        # collective schedule. Each sealed slot refers to a logical record.
        if any(None in ids or not ids for ids in wave):
            continue
        lengths = [plan.rows[i].input_tokens for i in wave[loader.dp_rank]]
        if variable_length:
            live = sum(lengths)
            slots = live + (-live % loss_num_chunks)
            if slots >= batch.input.numel() or slots - live > loader.size:
                continue
        else:
            slots = loader.size
            if slots % loss_num_chunks or any(sum(plan.rows[i].input_tokens for i in ids) > slots for ids in wave):
                continue
        if result is groups:
            result = list(groups)
        result[index] = [_compact_records(batch, lengths, loader.size, slots)]
    return result


def loss_by_dp(parts: list[tuple[float | None, int, int]], dp: int, cp: int) -> list[float]:
    """Sum CP shards once, after TP replicas and earlier PP stages opt out."""
    if any(type(size) is not int or size < 1 for size in (dp, cp)):
        raise ValueError("invalid DP or CP dimensions for Grain loss")
    losses = [0.0] * dp
    counts = [0] * dp
    for loss, owner, _ in parts:
        if type(owner) is not int or not 0 <= owner < dp:
            raise ValueError("invalid DP owner for Grain loss")
        if loss is not None:
            losses[owner] += loss
            counts[owner] += 1
    if counts != [cp] * dp:
        raise ValueError("invalid TP, PP or CP contribution count for Grain loss")
    return losses
