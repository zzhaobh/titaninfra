"""Local BF16 snapshots and bounded rank-zero checkpoint patches."""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from titaninfra.rl.weights.hf_source import KimiHFWeightSource

# Per rank: 64 MiB of BF16 values (33,554,432 elements) and an int32
# index packing buffer of 2 * _BUCKET bytes (128 MiB). Rank 0 gathers up to
# world * _BUCKET * 3 bytes per bucket (768 MiB for four ranks), before concatenation.
# vLLM batches materialization separately via _DEFAULT_PATCH_CHUNK_BYTES (512 MiB).
_BUCKET = 64 << 20
_EXPERT = re.compile(r'(?:^|\.)experts\.(\d+)\.(?:gate|up|down)_proj\.weight$')


@dataclass(frozen=True)
class Patch:
    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]


def _rows(value, adapter, expert, rank, *, key='<unnamed>', row_dim=0):
    if not hasattr(value, 'placements'):
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'{key}: missing row placements')
        return 0, value.shape[row_dim], rank == 0
    mesh = value.device_mesh
    coords = mesh.get_coordinate()
    shards = []
    owner = True
    for axis, (p, coord) in enumerate(zip(value.placements, coords, strict=True)):
        if isinstance(p, Replicate) or (isinstance(p, Shard) and not isinstance(p, _StridedShard)
                                        and p.dim != row_dim and mesh.mesh.size(axis) == 1):
            owner &= coord == 0
        elif isinstance(p, (Shard, _StridedShard)) and p.dim == row_dim:
            shards.append((p, coord, mesh.mesh.size(axis)))
        else:
            raise ValueError(f'{key}: expected whole rows/experts on dim {row_dim}, got {p}')
    rows = value.shape[row_dim]
    if not shards:
        return 0, rows, owner
    strided = isinstance(shards[0][0], _StridedShard)
    if strided:
        if (row_dim or len(shards) != 2 or isinstance(shards[1][0], _StridedShard)
                or shards[0][0].split_factor != shards[1][2]):
            raise ValueError(f'{key}: unsupported strided row layout')
    elif len(shards) != 1:
        raise ValueError(f'{key}: unsupported nested row layout')
    if expert or strided:
        delegate = getattr(adapter, '_language', adapter)
        try:
            start, end = delegate._caculate_indices_from_placements(0, rows, value.placements, mesh)
        except (AttributeError, AssertionError, NotImplementedError, ValueError) as exc:
            raise ValueError(f'{key}: unsupported grouped row placement') from exc
    else:
        _, index, degree = shards[0]
        width = (rows + degree - 1) // degree
        start, end = min(rows, index * width), min(rows, (index + 1) * width)
    return start, end, owner


def _gather(data, width, world, rank):
    if world == 1:
        return [data]
    padded = data.new_zeros(width)
    padded[:data.numel()].copy_(data)
    result = [torch.empty_like(padded) for _ in range(world)] if rank == 0 else None
    dist.gather(padded, gather_list=result, dst=0)
    return result


class SparseDeltaWeightSource(KimiHFWeightSource):
    """Yield one bucket per iteration on every rank; peers yield empty lists.

    The rank-zero receipt reports ULP samples from rank zero's local views
    (roughly 1/dp_shard of dense rows and its local experts), not full tensors.
    Delta counts cover all ranks.
    """

    def __init__(self, *, patch_type=Patch, sparse_cpu_offload=True, **kwargs):
        self._patch_type = patch_type
        super().__init__(**kwargs)
        if self._transfer_dtype != torch.bfloat16:
            raise ValueError('sparse transfer requires bfloat16')
        self.offload = sparse_cpu_offload
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self._snapshot = None
        self._metrics = None
        self._views = {}
        self._shapes = {m.name: m.shape for m in self.metadata}
        if not self._shapes:
            raise ValueError('empty sparse export')
        for component in self._plan:
            if component.trainable_hf_keys:
                self._map_component(component)
        self.device = next(iter(self._views.values()))[0].device if self._views else (
            torch.device('cuda') if self.world > 1 and dist.get_backend() == 'nccl' else torch.device('cpu')
        )

    def _map_component(self, component):
        inputs = {
            key: torch.empty(tuple(self._state_dict[key].shape), dtype=self._transfer_dtype, device='meta')
            for key in component.titan_keys
        }
        converted = self._convert(component.component_id, inputs)
        origins = {id(t): k for k, t in inputs.items()}
        segments = {k: [] for k in inputs}
        for name in component.trainable_hf_keys:
            t = converted[name]
            shape = self._shapes[name]
            size = math.prod(shape)
            if not 0 < size <= 2**31 or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f'{name}: unsupported shape or non-row layout '
                    '(fused conversions must produce contiguous row-major slices)'
                )
            key = origins.get(id(t if t._base is None else t._base))
            if key is None:
                raise ValueError(f'{name}: unknown fused conversion')
            value = self._state_dict[key]
            if value.dtype != torch.float32:
                raise ValueError(f'{key}: expected FP32 master')
            expert = _EXPERT.search(name)
            # Stacked gate/up matrices shard the row axis of each HF projection.
            stacked = not expert and len(shape) == 2 and tuple(value.shape) == (2, *shape)
            row_dim = 1 if stacked else 0
            start, end, owner = _rows(value, self._adapter, expert, self.rank,
                                      key=f'{key} -> {name}', row_dim=row_dim)
            local = value.to_local() if hasattr(value, 'to_local') else value
            expected = list(value.shape)
            expected[row_dim] = end - start
            if list(local.shape) != expected or not local.is_contiguous():
                raise ValueError(f'{key}: expected contiguous complete rows')
            offset = t.storage_offset()
            segments[key].append((offset, offset + size))
            if expert:
                index = int(expert[1])
                stride = math.prod(value.shape[1:])
                if (len(shape) != 2 or len(value.shape) < 3 or offset // stride != index
                        or offset % stride + size > stride):
                    raise ValueError(f'{name}: incomplete or reordered expert')
                if not start <= index < end:
                    continue
                view = local.view(-1).narrow(0, offset - start * stride, size).view(shape)
                base = 0
            elif stacked:
                if offset not in (0, size):
                    raise ValueError(f'{key} -> {name}: unaligned projection offset {offset}')
                view, base = local[offset // size], start * shape[1]
            elif shape == tuple(value.shape) and len(shape) in (1, 2) and t is inputs[key]:
                view, base = local, start * math.prod(shape[1:])
            else:
                raise ValueError(f'{key}: unsupported fused row conversion')
            if owner and view.numel():
                self._views[name] = view.detach(), base
        for key, ranges in segments.items():
            cursor = 0
            for left, right in sorted(ranges):
                if left != cursor:
                    raise ValueError(f'{key}: overlapping or missing expert coordinates')
                cursor = right
            if cursor != inputs[key].numel():
                raise ValueError(f'{key}: unmapped master elements')

    @property
    def seeded(self):
        return self._snapshot is not None

    @contextmanager
    def publish_transaction(self):
        previous = self._snapshot, self._metrics
        with super().publish_transaction():
            try:
                yield
            except BaseException:
                self._snapshot, self._metrics = previous
                raise

    @contextmanager
    def collective_step(self):
        """Propagate local sampling or sender failures before the next collective."""
        if self.world == 1:
            yield
            return
        failed = torch.zeros(1, dtype=torch.int32, device=self.device)
        try:
            yield
        except BaseException:
            dist.all_reduce(failed.fill_(1))
            raise
        dist.all_reduce(failed)
        if failed.item():
            raise RuntimeError('sparse publish failed on another trainer rank')

    def consume_last_delta_metrics(self):
        metrics, self._metrics = self._metrics, None
        return metrics

    def prime(self):
        return self._publish(True)

    def diff(self):
        if not self.seeded:
            raise RuntimeError('prime before diff')
        return self._publish(False)

    def _publish(self, seed):
        pending = {}
        changed = zeros = 0
        self._ulp.begin_pass()
        try:
            for component in self._plan:
                names = component.trainable_hf_keys
                if not names:
                    continue
                with self.collective_step():
                    current = {}
                    masks = {}
                    counts = torch.zeros(len(names), device=self.device, dtype=torch.int64)
                    for i, name in enumerate(names):
                        if name not in self._views:
                            continue
                        master, _ = self._views[name]
                        served = master.bfloat16()
                        current[name] = served
                        if self.offload and served.is_cuda:
                            snapshot = torch.empty_like(served, device='cpu', pin_memory=True)
                            snapshot.copy_(served, non_blocking=True)
                            pending[name] = snapshot
                        else:
                            pending[name] = served
                        if seed:
                            counts[i] = served.numel()
                        else:
                            old = self._snapshot[name].to(served.device, non_blocking=True)
                            mask = served.view(torch.int16) != old.view(torch.int16)
                            masks[name] = mask.flatten()
                            counts[i] = mask.sum()
                    self._ulp.observe_component(
                        (name, tuple(t.shape), self._views[name][0], t) for name, t in current.items()
                    )
                table = [torch.empty_like(counts) for _ in range(self.world)]
                if self.world > 1:
                    dist.all_gather(table, counts)
                else:
                    table = [counts]
                sizes = torch.stack(table).cpu().tolist()
                totals = list(map(sum, zip(*sizes, strict=True)))
                if seed and totals != [math.prod(self._shapes[n]) for n in names]:
                    raise ValueError('sparse seed ownership does not cover HF shapes')
                changed += sum(totals)
                zeros += totals.count(0)
                if any(totals):
                    yield from self._chunks(names, sizes, current, masks, seed)
                del current, masks
            with self.collective_step():
                self._ulp.finish_pass()
        except BaseException:
            self._ulp.abort_pass()
            raise
        self._snapshot = pending
        self._metrics = dict(changed_bf16_elements=changed, zero_change_keys=zeros,
                             changed_bf16_ratio=changed / sum(map(math.prod, self._shapes.values())),
                             sparse_wire_bytes=6 * changed)

    def _chunks(self, names, sizes, current, masks, seed):
        limit = max(1, _BUCKET // 2)  # Two bytes per BF16 value on each rank.
        # Each rank packs in metadata order. The count table is also the
        # decoder for every bucket, including keys spanning bucket boundaries.
        lengths = list(map(sum, sizes))
        ends = []
        for row in sizes:
            cursor = 0
            spans = []
            for name, count in zip(names, row, strict=True):
                if count:
                    spans.append((name, cursor, cursor + count))
                    cursor += count
            ends.append(spans)
        indices = {}
        for pos in range(0, max(lengths), limit):
            width = min(limit, max(lengths) - pos)
            ids = torch.empty(width, device=self.device, dtype=torch.int32)
            vals = torch.empty(width, device=self.device, dtype=torch.bfloat16)
            for name, a, b in ends[self.rank]:
                left, right = max(pos, a), min(pos + width, b)
                if left >= right:
                    continue
                dest = slice(left-pos, right-pos)
                base = self._views[name][1]
                flat = current[name].flatten()
                if seed:
                    ids[dest] = torch.arange(base+left-a, base+right-a, dtype=torch.int32, device=self.device)
                    vals[dest] = flat[left-a:right-a]
                else:
                    if name not in indices:
                        indices[name] = masks[name].nonzero().flatten()
                    idx = indices[name][left-a:right-a]
                    ids[dest] = idx + base
                    vals[dest] = flat[idx]
                    if right == b:
                        del indices[name]
            all_ids = _gather(ids, width, self.world, self.rank)
            all_vals = _gather(vals, width, self.world, self.rank)
            if self.rank == 0:
                by_key = {}
                for rank, spans in enumerate(ends):
                    for name, a, b in spans:
                        left, right = max(pos, a), min(pos+width, b)
                        if left < right:
                            sl = slice(left-pos, right-pos)
                            by_key.setdefault(name, []).append((all_ids[rank][sl], all_vals[rank][sl]))
            patches = []
            with self.collective_step():
                if self.rank == 0:
                    for name, parts in by_key.items():
                        i, v = zip(*parts, strict=True)
                        patches.append(self._patch_type(
                            name=name, indices=torch.cat(i), values=torch.cat(v),
                            full_shape=self._shapes[name],
                        ))
            yield patches
