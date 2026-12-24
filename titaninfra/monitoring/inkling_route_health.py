"""Rank-local, per-visit route health over complete native training forwards."""

from functools import partial

import spmd_types as spmd
import torch
import torch_remat as remat
from torch.distributed.tensor import DTensor

from titaninfra.monitoring.moe_health import route_assignment_metrics

_MAX_LOOP_POSITIONS = 64


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class InklingRouteHealth:
    """Count rank-local dispatch and compare adjacent passes within a forward.

    Only sampled Boolean maps survive a router hook. Only integer totals
    survive the forward. Fixed-input checkpoint comparisons belong to eval.
    """

    def __init__(self, model, *, loop_drift: bool = True):
        self.enabled = True
        self._loop_drift = loop_drift
        layers = model.get_submodule("layers")
        loop = model.loop
        if not 0 < loop.start < loop.end <= len(layers) or loop.passes != 3:
            raise ValueError("expected Inkling's three-pass recurrent core")
        routers = [layers[str(index)].feed_forward.router for index in range(len(layers))]
        specs = {(router.num_experts, router.top_k) for router in routers}
        if len(specs) != 1 or len({id(router) for router in routers}) != len(routers):
            raise ValueError("expected distinct Inkling routers with a shared expert/top-k shape")
        self._experts, self._top_k = specs.pop()
        self._loop = range(loop.start, loop.end)
        self._samples = None
        self._expected = tuple(loop.passes if loop.start <= i < loop.end else 1 for i in range(len(layers)))
        self._keys = tuple((i, visit) for i, count in enumerate(self._expected) for visit in range(count))
        self._index = {key: index for index, key in enumerate(self._keys)}
        self._committed = self._pending = self._mask = None
        self._visits = []
        self._hooks = [
            model.register_forward_pre_hook(self._start, with_kwargs=True),
            model.register_forward_hook(self._finish, always_call=True),
            *(
                router.register_forward_hook(partial(self._observe, index), with_kwargs=True)
                for index, router in enumerate(routers)
            ),
        ]

    @spmd.no_typecheck()
    def _start(self, model, _args, kwargs):
        if not self.enabled or not model.training or not torch.is_grad_enabled() or remat.is_recomputing():
            return
        if self._pending is not None:
            raise ValueError("nested Inkling training forward cannot be assigned a router pass")
        mask = _local(kwargs.get("padding_mask"))
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 1:
            raise ValueError("Inkling route health requires the native packed padding mask")
        self._mask = mask
        if self._loop_drift:
            self._stride = max(1, (mask.numel() + _MAX_LOOP_POSITIONS - 1) // _MAX_LOOP_POSITIONS)
            positions = mask[:: self._stride].numel()
            self._samples = mask.new_empty((3, len(self._loop), positions, self._experts))
        # Only sampled forwards need an extra row for adjacent-pass totals.
        shape = (len(self._keys) + int(self._loop_drift), self._experts + 2)
        self._pending = torch.zeros(shape, dtype=torch.int64, device=mask.device)
        if self._committed is None:
            self._committed = torch.zeros_like(self._pending)
        self._visits = [0] * len(self._expected)

    @torch.no_grad()
    @spmd.no_typecheck()
    def _observe(self, layer, _router, _args, kwargs, output):
        if self._pending is None or remat.is_recomputing():
            return
        visit = self._visits[layer]
        if visit >= self._expected[layer]:
            raise ValueError(f"unexpected router visit {layer}/{visit}")
        mask = _local(kwargs.get("padding_mask_T"))
        mapping = _local(output[2])
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.shape != self._mask.shape
            or mask.device != self._mask.device
            or mapping.dtype != torch.bool
            or mapping.shape != (mask.numel(), self._experts)
            or mapping.device != mask.device
        ):
            raise ValueError(f"router map or padding mask changed shape at {layer}/{visit}")
        counters = self._pending[self._index[layer, visit]]
        counters[: self._experts].copy_((mapping & ~mask[:, None]).sum(dim=0))
        counters[-2].copy_((~mask).sum())
        counters[-1].copy_((mask != self._mask).any())
        if self._samples is not None and layer in self._loop:
            self._samples[visit, layer - self._loop.start].copy_(mapping[:: self._stride])
        self._visits[layer] += 1

    @torch.no_grad()
    @spmd.no_typecheck()
    def _finish(self, _model, _args, output):
        if self._pending is None:
            return
        pending, mask, samples = self._pending, self._mask, self._samples
        self._pending = self._mask = self._samples = None
        if output is None:
            return
        if tuple(self._visits) != self._expected:
            raise ValueError("incomplete Inkling native router forward")
        if samples is not None:
            # Count newly selected experts. Slot permutations leave the map unchanged.
            valid = ~mask[:: self._stride]
            entered = samples[1:] & ~samples[:-1]
            entered.logical_and_(valid[:, None])
            pending[-1, :2].copy_(entered.sum(dim=(1, 2, 3)))
            pending[-1, 2].copy_(valid.sum())
        self._committed.add_(pending)

    @torch.no_grad()
    def take_counts(self):
        if self._pending is not None:
            raise ValueError("cannot collect an unfinished Inkling router forward")
        counts, self._committed = self._committed, None
        return counts

    def collect(self):
        counts = self.take_counts()
        return {} if counts is None else self.summarize(counts.cpu())

    def valid_assignments(self, counts):
        return int(counts[: len(self._keys), : self._experts].sum())

    def summarize(self, counts):
        transitions = counts[-1] if self._loop_drift else None
        counts = counts[: len(self._keys)]
        if counts[:, -1].any() or not torch.equal(counts[:, -2], counts[0, -2].expand_as(counts[:, -2])):
            raise ValueError("router visits do not share the same native padding mask and denominator")
        metrics = {}
        if transitions is not None and (sampled := int(transitions[2])):
            metrics["moe_local/loop_sampled_tokens"] = sampled
            assignments = sampled * len(self._loop) * self._top_k
            for visit in range(2):
                metrics[f"moe_local/loop_set_drift_{visit}_{visit + 1}"] = int(transitions[visit]) / assignments
        for (layer, visit), row in zip(self._keys, counts, strict=True):
            valid = int(row[-2])
            summary = route_assignment_metrics(row[: self._experts], valid_tokens=valid, top_k=self._top_k)
            if valid:
                prefix = f"moe_local/layer_{layer}/pass_{visit}"
                metrics[f"{prefix}/valid_tokens"] = valid
                metrics[f"{prefix}/expert_assignments"] = valid * self._top_k
                metrics.update({f"{prefix}/{metric}": value for metric, value in summary.items() if value is not None})
        return metrics

    def remove_hooks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
