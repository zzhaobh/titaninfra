"""Deliver packed policy columns to the bound Monarch trainer DP shards."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterable
    from typing import Self

    from titaninfra.rl.services.group_packing import PackedBatchManifest, PackedGroupBatch, PackedRankBatch


class _Replies[T](Protocol):
    def values(self) -> Iterable[T]: ...


class _RankEndpoint(Protocol):
    def call(self) -> Awaitable[_Replies[int]]: ...


class _PackedEndpoint(Protocol):
    def call(self, batch: PackedRankBatch, expected_version: int, /) -> Awaitable[_Replies[Mapping[str, object]]]: ...


class PackedTrainerActorMesh(Protocol):
    get_dp_rank: _RankEndpoint
    accumulate_packed_stream: _PackedEndpoint

    def flatten(self, name: str) -> Self: ...
    def split(self, **kwargs: object) -> Self: ...
    def slice(self, **kwargs: object) -> Self: ...
    def size(self) -> int: ...


@dataclass(frozen=True, slots=True)
class PackedDispatchReceipt:
    group_ids: tuple[str, ...]
    batch_index: int
    loss_tokens: int
    routing_tokens: int

    @classmethod
    def from_manifest(cls, manifest: PackedBatchManifest) -> PackedDispatchReceipt:
        return cls(manifest.group_ids, manifest.batch_index, manifest.loss_tokens, manifest.routing_tokens)

    def check(self, value: Mapping[str, object], *, dp_rank: int) -> None:
        if (
            not isinstance(value, Mapping)
            or value.get("group_ids") != self.group_ids
            or any(
                type(value.get(field)) is not int or value[field] != expected
                for field, expected in (
                    ("batch_index", self.batch_index),
                    ("loss_tokens", self.loss_tokens),
                    ("routing_tokens", self.routing_tokens),
                )
            )
        ):
            raise RuntimeError(f"trainer DP shard {dp_rank} returned a different packed dispatch receipt")


class PackedGroupDistributor:
    """Use the pinned TorchTitan actor mesh order (PP, DP, CP, TP).

    Bind after trainer initialization. Each shard receives one column, even
    when that column is padding-only. Ranks across CP, TP or PP within a
    shard share the column. Callers must serialize dispatch with the other
    trainer collective operations.
    """

    def __init__(self, shards: tuple[PackedTrainerActorMesh, ...], *, num_pp_microbatches: int) -> None:
        self._shards = shards
        self._num_pp_microbatches = num_pp_microbatches
        self._dispatching = False

    @classmethod
    async def bind(
        cls,
        actor: PackedTrainerActorMesh,
        *,
        dp_degree: int,
        pp_degree: int,
        num_pp_microbatches: int,
    ) -> PackedGroupDistributor:
        if any(type(value) is not int or value < 1 for value in (dp_degree, pp_degree, num_pp_microbatches)):
            raise ValueError("bound trainer mesh dimensions must be positive integers")
        ranks = actor.flatten("rank")
        total = ranks.size()
        if total < dp_degree * pp_degree or total % (dp_degree * pp_degree):
            raise ValueError("trainer actor count does not divide into the requested PP and DP mesh")
        shaped = ranks.split(rank=("pp", "dp", "cp_tp"), pp=pp_degree, dp=dp_degree)
        shards = tuple(shaped.slice(dp=rank) for rank in range(dp_degree))
        for rank, shard in enumerate(shards):
            reported = tuple((await shard.get_dp_rank.call()).values())
            if len(reported) != total // dp_degree or any(
                type(value) is not int or value != rank for value in reported
            ):
                raise RuntimeError(f"trainer DP shard {rank} reported ranks {reported!r}")
        return cls(shards, num_pp_microbatches=num_pp_microbatches)

    async def dispatch(self, batch: PackedGroupBatch, *, expected_version: int) -> PackedDispatchReceipt:
        """Send every DP column and check every forward/backward reply."""
        if self._dispatching:
            raise RuntimeError("a packed trainer dispatch is already in flight")
        manifest = batch.manifest
        if (
            manifest.layout.dp_degree != len(self._shards)
            or manifest.layout.num_pp_microbatches != self._num_pp_microbatches
        ):
            raise ValueError("packed layout does not match the trainer actor mesh")
        if (
            type(expected_version) is not int
            or expected_version < 0
            or any(
                type(version) is not int or not 0 <= version <= expected_version
                for version in manifest.behavior_versions
            )
        ):
            raise ValueError("invalid packed dispatch policy version")
        columns = tuple(batch.column(rank) for rank in range(len(self._shards)))
        receipt = PackedDispatchReceipt.from_manifest(manifest)

        self._dispatching = True
        try:
            calls = asyncio.gather(
                *(
                    self._dispatch_column(shard, column, expected_version, receipt)
                    for shard, column in zip(self._shards, columns, strict=True)
                ),
                return_exceptions=True,
            )
            cancelled = None
            while True:
                # Cancelling a local Monarch waiter does not confirm that the
                # remote reader has stopped. Keep waiting for every reply.
                try:
                    results = await asyncio.shield(calls)
                    break
                except asyncio.CancelledError as error:
                    cancelled = error
            if cancelled is not None:
                raise cancelled
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            self._dispatching = False
        return receipt

    @staticmethod
    async def _dispatch_column(
        shard: PackedTrainerActorMesh,
        column: PackedRankBatch,
        expected_version: int,
        receipt: PackedDispatchReceipt,
    ) -> None:
        replies = tuple((await shard.accumulate_packed_stream.call(column, expected_version)).values())
        if len(replies) != shard.size():
            raise RuntimeError(f"trainer DP shard {column.dp_rank} returned an unexpected number of packed replies")
        for reply in replies:
            receipt.check(reply, dp_rank=column.dp_rank)
