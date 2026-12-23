"""Conservative workload balancing after the RL microbatch grid is packed."""

from math import prod

_PRESSURE = ("routing_tokens", "image_patches", "loss_tokens")
_METRICS = ("rank_total_peak", "rank_total_tail", "replica_total_peak", "replica_total_tail", "row_replica_tail_sum")


def _count(value):
    if hasattr(value, "reshape"):
        flat = value.reshape(-1)
        if not len(flat):
            raise ValueError("empty token-count vector")
        value = flat[0].item()
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer packed token counts")
    return value


def _pressure(leaf):
    routing = _count(leaf.routing_token_counts)
    loss = _count(leaf.loss_token_counts)
    kwargs = leaf.model_kwargs
    grid = kwargs.get("grid_thw")
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    patches = 0
    if grid is not None:
        for row in grid:
            if len(row) != 3 or any(type(cell) is not int or cell < 1 for cell in row):
                raise ValueError("invalid packed vision grid")
            patches += prod(row)
    if loss > routing or (patches and not routing) or (kwargs.get("pixel_values") is not None and not patches):
        raise ValueError("packed loss, routing and image counts are inconsistent")
    return routing, patches, loss


def _axis(rows, axis, shard):
    local = [tuple(leaf[axis] for leaf in row) for row in rows]
    rank_totals = tuple(map(sum, zip(*local, strict=True)))
    per_row = [(sum(row[:shard]), sum(row[shard:])) for row in local]
    replica_totals = tuple(map(sum, zip(*per_row, strict=True)))
    row_replica_peaks = tuple(map(max, per_row))
    return {
        "rank_totals": rank_totals,
        "replica_totals": replica_totals,
        "rank_total_peak": max(rank_totals),
        "rank_total_tail": max(rank_totals) - min(rank_totals),
        "replica_total_peak": max(replica_totals),
        "replica_total_tail": max(replica_totals) - min(replica_totals),
        "rank_microbatch_peak": max(map(max, local)),
        "row_replica_peaks": row_replica_peaks,
        "row_replica_tail_sum": sum(abs(a - b) for a, b in per_row),
    }


def _without_regression(before, after):
    improved = False
    for old, new in zip(before, after, strict=True):
        if any(new[key] > old[key] for key in _METRICS) or any(
            value > prior for prior, value in zip(old["row_replica_peaks"], new["row_replica_peaks"], strict=True)
        ):
            return False
        improved |= any(new[key] < old[key] for key in _METRICS)
    return improved


def _swapped(row, indices, shard):
    result = list(row)
    for i in indices:
        result[i], result[i + shard] = result[i + shard], result[i]
    return tuple(result)


def balance_rows(rows, *, dp_shard):
    """Try deterministic same-coordinate swaps between two HSDP replicas.

    Each output row contains the exact original leaf objects in a different
    column order. All phases, rows, sample groups and token denominators must
    stay with the caller. Run this on the full replicated packing plan before
    selecting the local DP column, moving batches to devices or preparing any
    rank-dependent masks. The report gives workload proxies, not GPU memory
    or time estimates. In particular, fixed tensor sizes and the worst
    per-microbatch rank load are unchanged by a permutation.
    """
    if type(dp_shard) is not int or dp_shard < 1:
        raise ValueError("dp_shard must be a positive integer")
    rows = tuple(tuple(row) for row in rows)
    if any(len(row) != 2 * dp_shard for row in rows):
        raise ValueError("packing balance requires two complete HSDP replica groups")
    report = {
        "changed": False,
        "scope": "routing tokens, vision grid patches and supervised tokens; not memory or elapsed time",
        "before": {},
        "after": {},
        "permutations": [],
    }
    if not rows:
        return rows, report

    pressure = [tuple(map(_pressure, row)) for row in rows]
    order = [tuple(range(2 * dp_shard)) for row in rows]
    metrics = [_axis(pressure, axis, dp_shard) for axis in range(len(_PRESSURE))]
    start = metrics
    moves = tuple((i,) for i in range(dp_shard))
    if dp_shard > 1:
        # A whole replica swap can improve cross-row balance even when any
        # single-coordinate swap would increase this row's replica peak.
        moves += (tuple(range(dp_shard)),)

    for _ in range(2):
        changed = False
        for index in range(len(rows)):
            for move in moves:
                candidate = _swapped(pressure[index], move, dp_shard)
                if candidate == pressure[index]:
                    continue
                previous = pressure[index]
                pressure[index] = candidate
                proposed = [_axis(pressure, axis, dp_shard) for axis in range(len(_PRESSURE))]
                if _without_regression(metrics, proposed):
                    order[index] = _swapped(order[index], move, dp_shard)
                    metrics = proposed
                    changed = True
                else:
                    pressure[index] = previous
        if not changed:
            break

    output = tuple(tuple(row[column] for column in permutation) for row, permutation in zip(rows, order, strict=True))
    report.update(
        changed=metrics != start,
        before=dict(zip(_PRESSURE, start, strict=True)),
        after=dict(zip(_PRESSURE, metrics, strict=True)),
        permutations=order,
    )
    return output, report
