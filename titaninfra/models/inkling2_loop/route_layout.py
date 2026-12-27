"""Physical routers and per-layer visits shared by training and fixed-input probes."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed.tensor import DTensor


def local_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@dataclass(frozen=True, slots=True)
class RouterLayout:
    routers: tuple[nn.Module, ...]
    core: range
    visits: tuple[int, ...]
    num_experts: int
    top_k: int

    @classmethod
    def from_model(cls, model) -> "RouterLayout":
        layers = model.get_submodule("layers")
        loop = model.loop
        if not 0 < loop.start < loop.end <= len(layers) or loop.passes != 3:
            raise ValueError("expected Inkling's three-pass recurrent core")
        routers = tuple(layers[str(index)].feed_forward.router for index in range(len(layers)))
        specs = {(router.num_experts, router.top_k) for router in routers}
        if len(specs) != 1 or len({id(router) for router in routers}) != len(routers):
            raise ValueError("expected distinct Inkling routers with a shared expert/top-k shape")
        num_experts, top_k = specs.pop()
        if num_experts < 2 or not 0 < top_k <= num_experts:
            raise ValueError("invalid Inkling router expert count or top-k")
        core = range(loop.start, loop.end)
        visits = tuple(loop.passes if index in core else 1 for index in range(len(routers)))
        return cls(routers, core, visits, num_experts, top_k)
