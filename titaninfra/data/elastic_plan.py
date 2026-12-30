"""Canonical post-shift updates and independent execution grids."""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, NamedTuple


def _count(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True, slots=True)
class PackedRow:
    """One real row. The producer hashes ordered occurrences, spans, transforms and media into content_digest."""

    row_id: int
    stream_id: str
    content_digest: str
    input_tokens: int
    loss_tokens: int
    trajectories: int
    segment_squares: int = 0
    visual_patches: int = 0

    def __post_init__(self) -> None:
        _count("row_id", self.row_id)
        _count("input_tokens", self.input_tokens, 1)
        for name in ("loss_tokens", "trajectories", "segment_squares", "visual_patches"):
            _count(name, getattr(self, name))
        if max(self.loss_tokens, self.trajectories) > self.input_tokens:
            raise ValueError(f"row_id={self.row_id}: loss_tokens and trajectories cannot exceed input_tokens")
        for name in ("stream_id", "content_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True, slots=True)
class StepPlan:
    """An ordered update; use build_step_plan to enforce a run's fixed budget."""

    step: int
    rows: tuple[PackedRow, ...]
    global_input_tokens: int = field(init=False)
    global_loss_tokens: int = field(init=False)
    global_trajectories: int = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        _count("step", self.step)
        if not isinstance(self.rows, tuple) or not self.rows:
            raise ValueError("rows must be a nonempty tuple")
        identities = []
        previous = -1
        for r in self.rows:
            if r.row_id <= previous:
                raise ValueError(f"step={self.step}: row_id={r.row_id} must follow {previous} in increasing order")
            previous = r.row_id
            identities.append((r.row_id, r.stream_id, r.content_digest, r.input_tokens, r.loss_tokens, r.trajectories))
        inputs = sum(r.input_tokens for r in self.rows)
        labels = sum(r.loss_tokens for r in self.rows)
        if not labels:
            raise ValueError(
                f"zero supervision: step={self.step} target={inputs} reachable={inputs} last={self.rows[-1]}"
            )
        payload = json.dumps((1, self.step, identities), separators=(",", ":"))
        object.__setattr__(self, "global_input_tokens", inputs)
        object.__setattr__(self, "global_loss_tokens", labels)
        object.__setattr__(self, "global_trajectories", sum(r.trajectories for r in self.rows))
        object.__setattr__(self, "digest", sha256(payload.encode()).hexdigest())


class ShortWindow(ValueError):
    """Retry from the same cursor with more lookahead."""


class Crossing(ValueError):
    """Reaching the next boundary requires overshooting the budget."""


class FiniteTail(ValueError):
    """A verified nonempty suffix cannot fill an update."""


def _prefix(
    rows: Iterable[PackedRow],
    step: int,
    target: int,
    *,
    count_rows: bool = False,
    group_rows: int = 1,
    denominator: int = 1,
    max_rows: int | None = None,
) -> StepPlan | tuple[PackedRow, ...]:
    """Stop at an exact boundary or the nearest allowed group to target / denominator."""
    _count("group_rows", group_rows, 1)
    _count("denominator", denominator, 1)
    if type(count_rows) is not bool or (count_rows and group_rows != 1):
        raise ValueError("count_rows requires individual rows")
    if max_rows is None:
        _count("target", target, 1)
        if denominator != 1:
            raise ValueError("a fractional group target requires max_rows")
    else:
        _count("max_rows", max_rows, group_rows)
        if group_rows == 1 or max_rows % group_rows:
            raise ValueError("max_rows must reserve a positive number of complete groups")
        if type(target) is not int:
            raise ValueError("the remaining group target must be an integer numerator")
    prefix = []
    total = 0
    lower = 0
    for row in rows:
        after = total + (1 if count_rows else row.input_tokens)
        if group_rows > 1:
            # Positive row lengths can prove the previous nonempty group wins
            # even before the next group is complete. Replay it from probes.
            if lower and (lower + after) * denominator >= 2 * target:
                raise Crossing(f"crossing: {step=} {target=} shorter grouped prefix={lower}")
            prefix.append(row)
            total = after
            if len(prefix) % group_rows == 0:
                # Take at least one group even after a finite overshoot.
                # Never probe into the rows reserved for later updates.
                if total * denominator >= target or len(prefix) == max_rows:
                    return StepPlan(step, tuple(prefix))
                lower = total
            continue
        if after > target:
            raise Crossing(f"crossing: {step=} {target=} reachable={total},{after} offending={row}")
        prefix.append(row)
        if after == target:
            return StepPlan(step, tuple(prefix))
        total = after
    return tuple(prefix)


def _incomplete(prefix: tuple[PackedRow, ...], step: int, target: int, finite: bool) -> ValueError:
    total = sum(row.input_tokens for row in prefix)
    last = prefix[-1] if prefix else None
    detail = f"{step=} {target=} reachable={total} {last=}"
    if not finite:
        return ShortWindow(f"short window: {detail}")
    if prefix:
        return FiniteTail(f"finite tail: {detail}")
    return ValueError(f"exhausted: {detail}")


def build_step_plan(rows: Iterable[PackedRow], *, step: int, target: int, finite: bool = False) -> StepPlan:
    """Probe a replayable window. Set finite only if its end is known to be EOF.

    Iterators advance through the deciding row. The caller retains pending rows
    and owns commit; a short window can be retried with more lookahead.
    """
    _count("step", step)
    _count("target", target, 1)
    result = _prefix(rows, step, target)
    if isinstance(result, StepPlan):
        return result
    raise _incomplete(result, step, target, finite)


def _placement_costs(plan: StepPlan) -> list[tuple[int, int]]:
    # Both shares have a common denominator (total_work * global_input_tokens).
    work = [r.input_tokens + r.segment_squares + r.visual_patches for r in plan.rows]
    total_work = sum(work)
    return [(r.input_tokens * total_work, work[i] * plan.global_input_tokens) for i, r in enumerate(plan.rows)]


def _rank_stripes(
    order: list[int], costs: list[tuple[int, int]], dp: int,
) -> Iterator[tuple[int, int, int]]:
    """Assign each stripe once per rank, favoring lighter accumulated loads."""
    loads = [(0, 0)] * dp

    def projected(rank: int, index: int) -> tuple[int, int, int]:
        tokens = loads[rank][0] + costs[index][0]
        compute = loads[rank][1] + costs[index][1]
        return max(tokens, compute), tokens + compute, rank

    for offset in range(0, len(order), dp):
        available = set(range(dp))
        for index in order[offset : offset + dp]:
            rank = min(available, key=lambda r, i=index: projected(r, i))
            available.remove(rank)
            tokens, compute = loads[rank]
            loads[rank] = tokens + costs[index][0], compute + costs[index][1]
            yield rank, offset // dp, index


def place_record_pairs(plan: StepPlan, *, dp: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Pair extremes within one sealed update of complete, two-record microbatches."""
    _count("dp", dp, 1)
    if len(plan.rows) % (2 * dp):
        raise ValueError("Balanced record pairs require complete DP waves")
    costs = _placement_costs(plan)
    # Length comes first for one-row fit. For equal lengths, pair expensive
    # attention and vision work with cheaper records. Both stable sorts take
    # ties in increasing logical row_id, including repeated source records.
    shortest = iter(sorted(range(len(costs)), key=costs.__getitem__))
    used = set()
    pairs = []
    for i in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
        if i in used:
            continue
        used.add(i)
        j = next(index for index in shortest if index not in used)
        used.add(j)
        pairs.append((min(i, j), max(i, j)))

    # Group similar summed lengths so a long pair need not force another
    # wave to expand. Use the same token and compute shares for rank loads.
    totals = [(costs[i][0] + costs[j][0], costs[i][1] + costs[j][1]) for i, j in pairs]
    order = sorted(range(len(pairs)), key=lambda i: (-totals[i][0], -totals[i][1], pairs[i]))
    grid: list[list[tuple[int, int]]] = [[] for _ in range(dp)]
    for rank, _, index in _rank_stripes(order, totals, dp):
        grid[rank].append(pairs[index])
    return tuple(tuple(waves) for waves in grid)


def place_rows(
    plan: StepPlan, *, dp: int, local_batch_size: int = 1, pipeline_microbatches: int = 1
) -> tuple[tuple[tuple[int | None, ...], ...], ...]:
    """Return [rank][microbatch][slot] indices into plan.rows; None denotes dummy work.

    Each stripe contributes at most one row per rank. Pair heavier rows with
    lighter accumulated loads, keeping similar costs in the same wave.
    """
    _count("dp", dp, 1)
    _count("local_batch_size", local_batch_size, 1)
    _count("pipeline_microbatches", pipeline_microbatches, 1)
    group_size = dp * local_batch_size * pipeline_microbatches
    groups = (len(plan.rows) + group_size - 1) // group_size
    slots = groups * pipeline_microbatches * local_batch_size

    costs = _placement_costs(plan)
    order = sorted(range(len(costs)), key=lambda i: (-max(costs[i]), -sum(costs[i]), plan.rows[i].row_id))
    grid: list[list[int | None]] = [[None] * slots for _ in range(dp)]
    for rank, stripe, index in _rank_stripes(order, costs, dp):
        grid[rank][stripe] = index
    return tuple(
        tuple(tuple(rank[i : i + local_batch_size]) for i in range(0, slots, local_batch_size)) for rank in grid
    )


@dataclass(frozen=True, slots=True)
class Cursor:
    """Committed progress for a fixed source, budget and policy. Offset counts rows within epoch."""

    step: int = 0
    epoch: int = 0
    offset: int = 0
    last_row_id: int = -1

    def __post_init__(self) -> None:
        _count("step", self.step)
        _count("epoch", self.epoch)
        _count("offset", self.offset)
        _count("last_row_id", self.last_row_id, -1 if self.step == 0 else 0)
        if not self.step:
            if (self.epoch, self.offset, self.last_row_id) != (0, 0, -1):
                raise ValueError("step=0 requires the initial cursor")
            return
        if not self.offset or (not self.epoch and self.offset < self.step):
            raise ValueError("cursor offset inconsistent with committed steps")
        # Each prior epoch and each update consumed at least one row. IDs may have gaps.
        if self.last_row_id + 1 < max(self.step, self.epoch + self.offset):
            raise ValueError("cursor last_row_id too small for committed progress")


class Counts(NamedTuple):
    input_tokens: int
    loss_tokens: int
    trajectories: int


@dataclass(frozen=True, slots=True)
class TailAudit:
    rows: tuple[PackedRow, ...]

    @property
    def by_stream(self) -> dict[str, Counts]:
        result: dict[str, Counts] = {}
        for r in self.rows:
            x, y, z = result.get(r.stream_id, Counts(0, 0, 0))
            result[r.stream_id] = Counts(x + r.input_tokens, y + r.loss_tokens, z + r.trajectories)
        return result

    @property
    def totals(self) -> Counts:
        return Counts(*(sum(column) for column in zip(*self.by_stream.values(), strict=True)))


class _EndEpoch:
    pass


END_EPOCH = _EndEpoch()
EpochSource = Callable[[int, int], Iterable[PackedRow | _EndEpoch]]


class StepScheduler:
    """One global planner. Source(epoch, offset) must replay the canonical suffix,
    include epoch in occurrence digests, and emit END_EPOCH only at verified global EOF.
    Ordinary iterator exhaustion means insufficient lookahead. A restored cursor
    replays any terminal audit from the last committed boundary.
    """

    def __init__(
        self,
        source: EpochSource,
        *,
        target: int,
        mode: Literal["strict", "drop_last", "infinite"] = "strict",
        cursor: Cursor | None = None,
        committed_input_tokens: int | None = None,
    ) -> None:
        _count("target", target, 1)
        if mode not in ("strict", "drop_last", "infinite"):
            raise ValueError(f"unknown mode: {mode}")
        self._source = source
        self._target = target
        self._mode = mode
        self._cursor = Cursor() if cursor is None else cursor
        if not isinstance(self._cursor, Cursor):
            raise TypeError("cursor must be a Cursor")
        if mode != "infinite" and self._cursor.epoch:
            raise ValueError("finite modes require epoch=0")
        # A rounded cumulative prefix can be above its nominal token target.
        if committed_input_tokens is None:
            committed_input_tokens = self._cursor.step * target
        else:
            _count("committed_input_tokens", committed_input_tokens)
        if self._cursor.epoch + self._cursor.offset > committed_input_tokens:
            raise ValueError("cursor exceeds committed input budget")
        self._pending: tuple[StepPlan, Cursor] | None = None
        self._done = False
        self._tail: TailAudit | None = None

    @property
    def cursor(self) -> Cursor:
        return self._cursor

    @property
    def tail(self) -> TailAudit | None:
        return self._tail

    def plan(self) -> StepPlan | None:
        return self._plan(self._target)

    def _plan(
        self, target: int, *, count_rows: bool = False, group_rows: int = 1,
        denominator: int = 1, max_rows: int | None = None,
    ) -> StepPlan | None:
        if max_rows is not None and self._mode != "strict":
            raise ValueError("a reserved row budget requires strict finite scheduling")
        if self._done:
            return None
        if self._pending:
            return self._pending[0]
        c = self._cursor
        epoch, offset, last = c.epoch, c.offset, c.last_row_id
        eof = False

        def candidates() -> Iterator[PackedRow]:
            nonlocal epoch, offset, last, eof
            while True:
                for row in self._source(epoch, offset):
                    if row is END_EPOCH:
                        break
                    if not isinstance(row, PackedRow):
                        raise TypeError("expected PackedRow or END_EPOCH")
                    if row.row_id <= last:
                        raise ValueError(f"step={c.step} {epoch=} {offset=} row_id={row.row_id} must exceed {last}")
                    last = row.row_id
                    offset += 1
                    yield row
                else:
                    return
                if self._mode != "infinite":
                    eof = True
                    return
                if not offset:
                    raise ValueError(f"empty epoch={epoch} step={c.step}")
                epoch, offset = epoch + 1, 0

        # A repeated no_pack update stops at a record boundary. StepPlan
        # still measures the actual post-shift tokens of the selected rows.
        result = _prefix(
            candidates(), c.step, target, count_rows=count_rows, group_rows=group_rows,
            denominator=denominator, max_rows=max_rows,
        )
        if isinstance(result, StepPlan):
            self._pending = result, Cursor(c.step + 1, epoch, offset, last)
            return result
        if not eof or (result and self._mode == "strict"):
            raise _incomplete(result, c.step, target, eof)
        if not c.step:
            total = sum(r.input_tokens for r in result)
            raise ValueError(f"no trainable steps: exhausted step=0 target={target} reachable={total}")
        if result:
            self._tail = TailAudit(result)
        self._done = True
        return None

    def ack(self, plan: StepPlan) -> None:
        if self._pending is None or self._pending[0] is not plan:
            raise ValueError("expected this scheduler's pending plan")
        self._cursor = self._pending[1]
        self._pending = None
