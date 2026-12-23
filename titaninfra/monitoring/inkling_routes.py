"""Fixed-input Inkling expert routing diagnostics for one evaluation forward."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from titaninfra.monitoring.moe_health import route_assignment_metrics


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@dataclass
class InklingRouteCapture:
    input_id: str
    num_experts: int
    top_k: int
    routes: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    padding_mask: torch.Tensor | None = None
    device: torch.device | None = None
    complete: bool = False


@contextmanager
def capture_inkling_routes(model, *, input_id: str):
    """Capture valid raw top-k IDs on one eval-only `model(..., padding_mask=...)`.

    Supply a stable identity for the exact local shard, including the fixed
    inputs and their order. Pass numbers are zero-based. Non-loop layers have
    one visit at pass zero. Keep the returned capture for a later comparison.
    """
    if not isinstance(input_id, str) or not input_id:
        raise ValueError("Inkling route capture requires a stable, nonempty local input identity")
    if model.training:
        raise ValueError("Inkling route capture requires model.eval()")
    loop = model.loop
    layers = model.get_submodule("layers")
    if not 0 < loop.start < loop.end <= len(layers) or loop.passes != 3:
        raise ValueError("expected an Inkling model with a three-pass recurrent core")
    routers = [layers[str(index)].feed_forward.router for index in range(len(layers))]
    specs = {(router.num_experts, router.top_k) for router in routers}
    if len({id(router) for router in routers}) != len(routers) or len(specs) != 1:
        raise ValueError("Inkling route capture requires independent routers with matching dimensions")
    num_experts, top_k = specs.pop()
    if num_experts < 2 or not 0 < top_k <= num_experts or any(router.training for router in routers):
        raise ValueError("invalid Inkling eval router configuration")

    capture = InklingRouteCapture(input_id, num_experts, top_k)
    expect = [loop.passes if loop.start <= index < loop.end else 1 for index in range(len(layers))]
    visits = [0] * len(layers)
    masks = {}
    root_mask = None
    active = False

    def start(_module, _args, kwargs):
        nonlocal active, root_mask
        if _module.training or torch.is_grad_enabled():
            raise ValueError("Inkling route capture requires an eval-only forward under no_grad")
        if root_mask is not None:
            raise ValueError("Inkling route capture accepts one policy forward")
        mask = _local(kwargs.get("padding_mask"))
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 1:
            raise ValueError("Inkling route capture requires a flat Boolean padding_mask")
        root_mask = mask.detach().clone()
        capture.device = mask.device
        active = True

    def stop(_module, _args, _output):
        nonlocal active
        active = False

    def observe(index, _router, _args, kwargs, output):
        if not active:
            raise ValueError("Inkling router ran outside the captured forward")
        visit = visits[index]
        if visit == expect[index]:
            raise ValueError(f"unexpected extra Inkling router execution at physical layer {index}")
        ids = _local(output[1])
        routed_mask = _local(kwargs.get("padding_mask_T"))
        if (
            not isinstance(routed_mask, torch.Tensor)
            or routed_mask.dtype != torch.bool
            or routed_mask.shape != root_mask.shape
            or routed_mask.device != root_mask.device
            or ids.shape != (root_mask.numel(), top_k)
            or ids.device != root_mask.device
            or ids.dtype != torch.int64
        ):
            raise ValueError(f"Inkling router output or padding mask has changed at physical layer {index}")
        masks[id(routed_mask)] = routed_mask
        # Keep routes on the original device while the model runs. The capture
        # is moved to CPU once the forward ends, outside the hook hot path.
        capture.routes[index, visit] = ids.detach().clone()
        visits[index] += 1

    with ExitStack() as stack, torch.no_grad():
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        stack.callback(model.register_forward_hook(stop, always_call=True).remove)
        for index, router in enumerate(routers):
            stack.callback(router.register_forward_hook(partial(observe, index), with_kwargs=True).remove)
        yield capture

    if visits != expect or root_mask is None or active:
        raise ValueError(f"Incomplete Inkling router visit coverage: observed {visits}, expected {expect}")
    if any(not torch.equal(mask, root_mask) for mask in masks.values()):
        raise ValueError("Inkling router padding mask differs from the fixed probe mask")
    capture.padding_mask = root_mask.cpu()
    capture.routes = {key: ids[~root_mask].cpu() for key, ids in capture.routes.items()}
    capture.complete = True


def _local_statistics(capture, baseline):
    if not capture.complete or (baseline is not None and not baseline.complete):
        raise ValueError("Inkling route reports require completed captures")
    visits = tuple(sorted(capture.routes))
    dims = (capture.num_experts, capture.top_k)
    valid = int((~capture.padding_mask).sum())
    if baseline is not None and (
        baseline.input_id != capture.input_id
        or baseline.routes.keys() != capture.routes.keys()
        or (baseline.num_experts, baseline.top_k) != dims
        or not torch.equal(baseline.padding_mask, capture.padding_mask)
    ):
        raise ValueError("Inkling route baseline input identity, mask or router layout differs")
    statistics = torch.zeros((len(visits), capture.num_experts + 3), dtype=torch.int64)
    for row, key in zip(statistics, visits, strict=True):
        current = _checked_routes(capture.routes[key], dims, valid)
        row[: capture.num_experts] = torch.bincount(current.flatten().long(), minlength=capture.num_experts)
        row[-3] = valid
        if baseline is not None and valid:
            initial = _checked_routes(baseline.routes[key], dims, valid)
            row[-2] = (initial != current).any(dim=-1).sum()
            overlap = (initial.unsqueeze(-1) == current.unsqueeze(-2)).sum()
            row[-1] = valid * capture.top_k - overlap
    return (visits, dims, baseline is not None), valid, statistics


def _checked_routes(routes, dims, valid):
    experts, top_k = dims
    if routes.shape != (valid, top_k) or ((routes < 0) | (routes >= experts)).any():
        raise ValueError("invalid Inkling expert IDs for the fixed mask and top-k")
    sorted_routes = routes.sort(dim=-1).values
    if (sorted_routes[:, 1:] == sorted_routes[:, :-1]).any():
        raise ValueError("duplicate Inkling expert ID within one token's top-k")
    return sorted_routes


def summarize_inkling_routes(capture, baseline=None, *, group=None):
    """Return JSON-safe per-layer and per-pass metrics from fixed probe positions.

    With an explicit process group, ranks must supply disjoint probe shards
    and retain the same local shard and mask for their own baselines. The
    report is identical on participating ranks. Only counters are reduced.
    """
    if group is None:
        signature, _, statistics = _local_statistics(capture, baseline)
        rank_count = 1
    else:
        # Propagate an invalid local comparison before any tensor collective.
        try:
            signature, valid, statistics = _local_statistics(capture, baseline)
            witness = (signature, capture.input_id if valid else None, None)
        except (ValueError, TypeError, RuntimeError, AttributeError) as error:
            witness = (None, None, str(error))
        rank_count = dist.get_world_size(group)
        witnesses = [None] * rank_count
        dist.all_gather_object(witnesses, witness, group=group)
        if errors := [failure for _, _, failure in witnesses if failure is not None]:
            raise ValueError(f"Inkling route comparison has invalid local evidence: {errors[0]}")
        if any(observed != signature for observed, _, _ in witnesses):
            raise ValueError("Inkling route ranks disagree on visit layout or baseline availability")
        identities = [identity for _, identity, _ in witnesses if identity is not None]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate nonempty Inkling probe identity across ranks")
        if dist.get_backend(group) == "nccl":
            statistics = statistics.to(capture.device)
        dist.all_reduce(statistics, group=group)
        statistics = statistics.cpu()

    visits, (experts, top_k), paired = signature
    rows = []
    for (layer, visit), counters in zip(visits, statistics, strict=True):
        counts = counters[:experts]
        valid, changed, replaced = counters[-3:].tolist()
        rows.append(
            {
                "physical_layer": layer,
                "pass": visit,
                "valid_tokens": valid,
                "expert_assignments": counts.tolist(),
                **route_assignment_metrics(counts, valid_tokens=valid, top_k=top_k),
                "topk_set_changed_fraction": changed / valid if paired and valid else None,
                "topk_set_drift": replaced / (valid * top_k) if paired and valid else None,
            }
        )
    return {"rank_count": rank_count, "num_experts": experts, "top_k": top_k, "visits": rows}
