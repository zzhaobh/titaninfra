"""Finite selection in source coordinates, before packing or rank placement."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING

from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import digest

if TYPE_CHECKING:
    from titaninfra.config import StreamConfig


def draw_stream(streams: Sequence[str], weights: Sequence[float], seed: int, epoch: int, draw: int) -> str:
    """A draw includes the attempt that discovers an exhausted stream."""
    return random.Random(digest(("mix-v1", seed, epoch, draw))).choices(streams, weights=weights)[0]


def source_index(size: int, ordinal: int, sid: str, seed: int, epoch: int, shuffle: bool) -> int:
    """Grain shuffle-v1. Cycle-walk an even-bit Feistel permutation without an index vector."""
    if not 0 <= ordinal < size:
        raise ValueError("invalid source ordinal")
    if not shuffle:
        return ordinal
    bits = max(1, ((size - 1).bit_length() + 1) // 2)
    mask = (1 << bits) - 1
    i = ordinal
    while True:
        left, right = i >> bits, i & mask
        for j in range(6):
            left, right = right, left ^ (int(digest(("shuffle-v1", seed, sid, epoch, j, right)), 16) & mask)
        i = (left << bits) | right
        if i < size:
            return i


def check_business_id(seen: set, sid: str, business_id: str | int | None) -> None:
    if business_id is not None:
        if business_id in seen:
            raise ValueError(f"duplicate business ID {sid} {business_id}")
        seen.add(business_id)


def quota_count(config: StreamConfig, sid: str, admitted: int) -> int:
    if (config.choose is None) == (config.repeat is None):
        raise ValueError("select exactly one finite record quota: choose or repeat")
    count = config.choose or math.ceil(admitted * Decimal(str(config.repeat)))
    if not admitted or config.choose and count > admitted:
        raise ValueError(f"selection shortfall {sid} admitted={admitted} quota={count}")
    return count


def repeat_passes[Record](
    admitted: Sequence[Record], count: int, seed: int, shuffle: bool, occurrence: Callable[[Record], Occurrence]
) -> Iterator[tuple[int, Sequence[Record]]]:
    """The first pass keeps original ordinals, subsequent passes reindex admitted records."""
    if not admitted:
        raise ValueError("no admitted records")
    remaining = count - len(admitted)
    epoch = 1

    def key(item: Record):
        o = occurrence(item)
        return digest((seed, o.stream_id, epoch, o.index))

    while remaining > 0:
        order = sorted(admitted, key=key) if shuffle else admitted
        yield epoch, order if remaining >= len(order) else order[:remaining]
        remaining -= len(order)
        epoch += 1


def select_records(
    config: StreamConfig,
    *,
    size: int,
    snapshot: str,
    seed: int,
    shuffle: bool,
    admitted: Mapping[int, str | int | None],
    sid: str | None = None,
    business_ids: Mapping[int, str | int | None] | None = None,
    ordered: bool = False,
) -> tuple[Occurrence, ...]:
    """When already probed in seeded order, reuse the complete business-ID ledger's order."""
    sid = config.resolve_stream_id() if sid is None else sid
    ids = admitted if business_ids is None else business_ids
    if ordered and (business_ids is None or len(ids) != size):
        raise ValueError("ordered selection requires the complete source ledger")
    if any(type(i) is not int or not 0 <= i < size for i in ids) or any(
        type(i) is not int or i not in ids or ids[i] != value for i, value in admitted.items()
    ):
        raise ValueError(f"invalid source identity {sid}")
    seen = set()
    first = []
    order = ids if ordered else (source_index(size, i, sid, seed, 0, shuffle) for i in range(size))
    for ordinal, index in enumerate(order):
        check_business_id(seen, sid, ids.get(index))
        if index in admitted:
            first.append(Occurrence(snapshot, sid, 0, ordinal, index))
    count = quota_count(config, sid, len(first))
    selected = first[:count]
    for epoch, order in repeat_passes(first, count, seed, shuffle, lambda o: o):
        selected.extend(o._replace(epoch=epoch, ordinal=i) for i, o in enumerate(order))
    return tuple(selected)


def verify_disjoint(selections: Iterable[Iterable[Occurrence]]) -> None:
    """Repeats within a stream are intentional. Cross-stream physical reuse is an error."""
    physical = set()
    for occurrences in selections:
        ids = {(o.snapshot, o.index) for o in occurrences}
        if ids & physical:
            raise ValueError("duplicate physical selection")
        physical.update(ids)
