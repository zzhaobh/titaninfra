"""Opt-in NVTX scopes for eager Mini MoE modules during a Grain capture.

The scopes describe Python module calls. The routed-experts scope includes
dispatch, expert computation, and combine. Dispatch and combine are plain
methods on the stock dispatcher. The activation is a callable rather than
an nn.Module. These operations have no independent module hooks.
Remat labels cover calls observed during torch_remat replay. They do not
identify saved regions, individual replayed operations, or backward kernels.
"""

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from threading import get_ident
from typing import TYPE_CHECKING

from titaninfra.profiling import grain_nsys

if TYPE_CHECKING:
    from torch.nn import Module


def _mini_layers(model_parts):
    from torchtitan.models.common.moe import MoE, RoutedExperts

    from titaninfra.models.inkling2_loop.model import Inkling2Mini

    parts = tuple(model_parts)
    if len(parts) != 1 or not isinstance(parts[0], Inkling2Mini):
        raise ValueError("Grain MoE markers require one Inkling2Mini model part")
    for name, block in parts[0].layers.items():
        moe = block.feed_forward
        if not isinstance(moe, MoE) or not isinstance(moe.routed_experts, RoutedExperts):
            raise ValueError(f"Grain MoE markers require stock RoutedExperts at Mini layer {name}")
        yield int(name), moe


@dataclass
class _Span:
    module: "Module"
    context: AbstractContextManager
    prefix: str


class _MoeMarkers:
    def __init__(self, is_recomputing: Callable[[], bool]):
        self._is_recomputing = is_recomputing
        self._thread = None
        self._wave = None
        self._spans = []
        self._calls = Counter()

    @contextmanager
    def wave(self, index: int):
        """Scope one captured forward/backward wave on the calling thread."""
        if self._wave is not None:
            raise ValueError("Grain MoE marker waves must not overlap")
        self._wave = index
        self._thread = get_ident()
        try:
            yield
        finally:
            # PyTorch's always_call hooks cover Exception. Keep the NVTX stack
            # balanced on BaseException as well, before the enclosing wave ends.
            try:
                with ExitStack() as cleanup:
                    for span in self._spans:
                        cleanup.push(span.context)
            finally:
                self._spans.clear()
                self._calls.clear()
                self._wave = self._thread = None

    def _on_wave_thread(self) -> bool:
        # NVTX push/pop is thread-local. Backward callbacks on another host
        # thread are outside the scope of this instrumentation.
        return self._thread == get_ident()

    def _open(self, module, prefix, component):
        context = grain_nsys.phase(f"{prefix}_{component}", wave=self._wave)
        context.__enter__()
        self._spans.append(_Span(module, context, prefix))

    def _pre_moe(self, layer, module):
        if not self._on_wave_thread():
            return
        mode = "recompute" if self._is_recomputing() else "forward"
        key = (layer, mode)
        index = self._calls[key]
        self._calls[key] += 1
        self._open(module, f"moe_{mode}_layer_{layer}_call_{index}", "feed_forward")

    def _pre_component(self, moe, module, component):
        if not self._on_wave_thread():
            return
        for span in reversed(self._spans):
            if span.module is moe:
                self._open(module, span.prefix, component)
                return

    def _post(self, module, _args, _output):
        if self._on_wave_thread() and self._spans and self._spans[-1].module is module:
            self._spans.pop().context.__exit__(None, None, None)

    def _register_layer(self, stack, layer, moe):
        def register(module, pre):
            stack.callback(module.register_forward_pre_hook(pre, prepend=True).remove)
            stack.callback(module.register_forward_hook(self._post, always_call=True).remove)

        def register_component(module, name):
            def pre(observed_module, _args):
                self._pre_component(moe, observed_module, name)

            register(module, pre)

        def pre_moe(module, _args):
            self._pre_moe(layer, module)

        register(moe, pre_moe)
        register_component(moe.router, "router")
        routed = moe.routed_experts
        register_component(routed, "routed_experts")
        register_component(routed.w13, "w13")
        register_component(routed.w2, "w2")


@contextmanager
def attach_moe_markers(model_parts, *, enabled: bool = False):
    """Yield a wave marker for an explicitly enabled, profiled Mini worker.

    Enter only inside a selected Grain capture_step after parallelization.
    Hooks are installed until the context exits. Enter `markers.wave(index)`
    inside the enclosing Grain forward/backward phase. Per-layer call
    counters reset on each wave.
    Forward and recompute counters are independent, since replay can omit
    operations and run the original visits in a different order.
    """
    if not enabled:
        yield None
        return

    from torch_remat import is_recomputing

    markers = _MoeMarkers(is_recomputing)
    with ExitStack() as handles:
        for layer, moe in _mini_layers(model_parts):
            markers._register_layer(handles, layer, moe)
        yield markers
