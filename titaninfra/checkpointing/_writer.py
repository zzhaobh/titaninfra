"""Bound CPU staging for synchronous distributed checkpoints."""

import math
from dataclasses import replace

import torch
import torch.distributed.checkpoint as dcp


class BoundedFileSystemWriter(dcp.FileSystemWriter):
    """Limit CPU staging per native shard until PyTorch issue 195982 is fixed."""

    # The pinned TORCH_SAVE writer retains CPU copies until the file closes.
    # Count local chunks, not global DTensor shapes. Never split a single item.
    _shard_bytes = 1 << 30

    def finish(self, metadata, results) -> None:
        # Intermediate suffixes count items, so a gap is not evidence of a
        # missing part. Check the actual write receipts before publishing.
        expected = {item.storage_data.relative_path for rank in results for item in rank}
        if len(expected) > 1:
            missing = expected.difference(p.name for p in self.path.iterdir())
            if missing:
                raise FileNotFoundError(f"Missing DCP parts before metadata publication: {sorted(missing)}")
        super().finish(metadata, results)

    def write_data(self, plan, planner):
        start = size = 0
        results = []
        for index, item in enumerate(plan.items):
            tensor = item.tensor_data
            n = 0 if tensor is None else math.prod(tensor.chunk.sizes) * tensor.properties.dtype.itemsize
            if size and size + n > self._shard_bytes:
                prefix = replace(plan.storage_data, prefix=f"{plan.storage_data.prefix}{start}_")
                part = replace(plan, storage_data=prefix, items=plan.items[start:index])
                results.extend(super().write_data(part, planner).wait())
                start, size = index, 0
            size += n
        if not start:
            return super().write_data(plan, planner)
        results.extend(super().write_data(replace(plan, items=plan.items[start:]), planner).wait())
        done = torch.futures.Future()
        done.set_result(results)
        return done
