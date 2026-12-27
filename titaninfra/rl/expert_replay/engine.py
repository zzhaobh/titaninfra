# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""R3 expert-replay training engine (Task 4).

``ExpertReplayEngineMixin`` owns the base-agnostic delegation logic so the
orchestration contract is testable with a fake superclass on a CPU-only host
(the same documented local boundary as Task 2/3). Its synchronous
``_non_pp_forward_backward_microbatch`` override matches the real upstream
parent signature (a plain ``def`` returning the loss tensor — not async):
the ``routed_experts`` container is popped out of ``model_kwargs`` before the
model forward, the packed routes move to the input device, exactly one
``ReplayState`` activates around ONE parent delegation, every expected MoE
layer must consume its recorded column before the loss returns, and the
context always resets (normal return or exception — ``activate_replay``
guarantees the reset; a parent exception propagates unchanged). Tuple/MTP
microbatch inputs, MTP model configs, a missing ``routed_experts`` kwarg and a
wrong container type all fail loudly: native fallback is forbidden.

The mixin also owns the bounded per-step observability the trainer service
merges into the step manifest: total route rows, packed padding rows,
consumed layer forwards, ONE SHA-256 digest over the canonical packed
route bytes (the C-contiguous CPU tensor exactly as the
:class:`~titaninfra.rl.expert_replay.batcher.ExpertReplayBatcher` packed it),
plus the native-vs-replay route-mismatch counts per microbatch (compared
rows, mismatched rows and the total-counts-derived mismatch rate; only
counts reach the accumulator — the raw ID rows never leave the replay
state). The CPU padding count identifies empty microbatches before the
device move. Other microbatches compare native routes on the router device.
``drain_expert_replay_metrics`` returns the snapshot and resets it — the
raw arrays never leave the engine.

``ExpertReplayTrainingEngine`` composes the mixin with
``titaninfra.engine.train_step.TitanInfraTrainingEngine`` and exists only
where torchtitan is installed; the RL trainer service selects it (via
``_select_engine_base``) only when ``algorithm.expert_replay.enabled``, with
the expected-layer tuple produced by
:func:`~titaninfra.rl.expert_replay.transform.apply_expert_replay_transform`
applied to the model config BEFORE the GPU model is built.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.state import ReplayState, activate_replay

__all__ = [
    "ExpertReplayEngineMixin",
    "ExpertReplayTrainingEngine",
    "replay_microbatch",
]


def _validate_expected_layers(layers: Any) -> tuple[int, ...]:
    """The ReplayState expectation: a non-empty tuple of unique non-negative ints."""
    if not isinstance(layers, tuple):
        raise ValueError(f"expert_replay_expected_layers must be a tuple, got {type(layers).__name__}.")
    if not layers:
        raise ValueError("expert_replay_expected_layers must be a non-empty tuple of MoE layer indices.")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in layers):
        raise ValueError(f"expert_replay_expected_layers must contain ints, got {layers!r}.")
    if any(index < 0 for index in layers):
        raise ValueError(f"expert_replay_expected_layers must be non-negative, got {layers!r}.")
    if len(set(layers)) != len(layers):
        raise ValueError(f"expert_replay_expected_layers must be unique, got {layers!r}.")
    return layers


class _ReplayStepAccumulator:
    """Bounded per-step counters; one snapshot, then drained and reset.

    Hashes and counts run on the CPU tensor BEFORE the ``.to(device)`` move,
    so replay observability never touches accelerator memory or carries the
    raw array out of the engine. The native-vs-replay route counters receive
    only per-microbatch COUNTS from the state's read-only interface — raw ID
    rows never reach the accumulator.
    """

    __slots__ = (
        "_num_route_rows",
        "_num_padding_rows",
        "_num_consumed_layers",
        "_num_native_route_rows",
        "_num_route_mismatch_rows",
        "_hasher",
        "_compare_native_routes",
    )

    def __init__(self, *, compare_native_routes: bool = True) -> None:
        self._compare_native_routes = compare_native_routes
        self._num_route_rows = 0
        self._num_padding_rows = 0
        self._num_consumed_layers = 0
        self._num_native_route_rows = 0
        self._num_route_mismatch_rows = 0
        self._hasher = hashlib.sha256()

    def prepare_state(
        self, container: RoutedExpertsReplayInput, device: torch.device, expected_layers: tuple[int, ...]
    ) -> ReplayState:
        """Count the packed CPU rows once, before moving this microbatch to the router."""
        canonical = container.tensor.contiguous()
        self._hasher.update(canonical.numpy().tobytes())
        rows = int(canonical.shape[0])
        padding = int((canonical == -1).all(dim=(1, 2)).sum().item())
        self._num_route_rows += rows
        self._num_padding_rows += padding
        state = ReplayState(
            routes=container.to(device),
            expected_layer_indices=expected_layers,
            compare_native_routes=self._compare_native_routes,
        )
        if not state.compare_native_routes:
            return state
        # Only the exact packed input can prove that every visit is empty.
        # The loss mask and cumulative step counts cannot establish this.
        state._native_stats().padding_only = (
            padding == rows and type(container) is RoutedExpertsReplayInput and type(container.tensor) is torch.Tensor
        )
        return state

    def note_consumed_layers(self, count: int) -> None:
        self._num_consumed_layers += count

    def note_native_route_rows(self, num_rows: int, num_mismatch_rows: int) -> None:
        """Accumulate one microbatch's native-vs-replay route counts."""
        if num_mismatch_rows > num_rows:
            raise ValueError(
                f"route mismatch rows ({num_mismatch_rows}) exceed compared rows ({num_rows}); "
                "the per-microbatch counts are inconsistent."
            )
        self._num_native_route_rows += num_rows
        self._num_route_mismatch_rows += num_mismatch_rows

    @property
    def empty(self) -> bool:
        return self._num_route_rows == 0

    def snapshot(self) -> dict[str, Any]:
        required = {
            "expert_replay/num_route_rows": self._num_route_rows,
            "expert_replay/num_padding_rows": self._num_padding_rows,
            "expert_replay/num_consumed_layers": self._num_consumed_layers,
            "expert_replay/routes_sha256": self._hasher.hexdigest(),
        }
        if not self._compare_native_routes:
            return required
        num_native_route_rows = self._num_native_route_rows
        return {
            **required,
            "expert_replay/num_native_route_rows": num_native_route_rows,
            "expert_replay/num_route_mismatch_rows": self._num_route_mismatch_rows,
            # Derived from the TOTAL counts — never an average of per-layer or
            # per-microbatch rates.
            "expert_replay/route_mismatch_rate": (
                self._num_route_mismatch_rows / num_native_route_rows
                if num_native_route_rows > 0
                else None
            ),
        }


@contextmanager
def replay_microbatch(
    inputs: torch.Tensor | tuple[torch.Tensor, ...],
    model_kwargs: dict[str, Any],
    expected_layers: tuple[int, ...],
    accumulator: _ReplayStepAccumulator | None = None,
    *,
    compare_native_routes: bool | None = None,
) -> Iterator[None]:
    """Use the accumulator's audit policy, or the standalone caller's explicit request."""
    if compare_native_routes is not None:
        if accumulator is not None:
            raise ValueError("the replay accumulator owns the native route comparison policy")
        if not isinstance(compare_native_routes, bool):
            raise TypeError("compare_native_routes must be a bool")
    if isinstance(inputs, tuple):
        raise ValueError(
            "expert replay does not support tuple/MTP microbatch inputs: the recorded "
            "routes align exactly one row per packed input position of a single input tensor."
        )
    try:
        container = model_kwargs.pop("routed_experts")
    except KeyError:
        raise RuntimeError(
            "expert replay is enabled but this microbatch carries no 'routed_experts' "
            "model kwarg; the ExpertReplayBatcher must pack the recorded routes for "
            "every microbatch."
        ) from None
    if not isinstance(container, RoutedExpertsReplayInput):
        raise TypeError(
            "model_kwargs['routed_experts'] must be a RoutedExpertsReplayInput, got "
            f"{type(container).__name__}; native fallback is forbidden."
        )
    state = (
        accumulator.prepare_state(container, inputs.device, expected_layers)
        if accumulator is not None
        else ReplayState(
            routes=container.to(inputs.device),
            expected_layer_indices=expected_layers,
            compare_native_routes=True if compare_native_routes is None else compare_native_routes,
        )
    )
    with activate_replay(state):
        yield
    if not state.all_layers_consumed():
        raise RuntimeError(
            "expert replay closure violated: MoE layer(s) "
            f"{state.unconsumed_layer_indices} did not consume their recorded routes "
            f"column; expected exactly one consumption per layer in {expected_layers}. Native fallback is forbidden."
        )
    if accumulator is not None:
        accumulator.note_consumed_layers(len(state.consumed_layer_indices))
        if state.compare_native_routes:
            accumulator.note_native_route_rows(state.native_route_rows, state.native_mismatch_rows)


class ExpertReplayEngineMixin:
    """Non-PP microbatch replay delegation and bounded observability (R3).

    Composed with ``TitanInfraTrainingEngine`` (or a fake superclass in
    tests). Construction requires the non-pipeline, non-context-parallel
    eager configuration (pp=cp=1), an MTP-free model config, and tuple/MTP
    non-PP microbatch inputs are rejected loudly in the override — native
    fallback is forbidden on every path.
    """

    _expert_replay_expected_layers: tuple[int, ...]
    _expert_replay_accumulator: _ReplayStepAccumulator

    def _new_replay_accumulator(self) -> _ReplayStepAccumulator:
        return _ReplayStepAccumulator(compare_native_routes=self.compare_native_routes)

    def __init__(self, *args: Any, expert_replay_expected_layers: tuple[int, ...], **kwargs: Any) -> None:
        self.compare_native_routes = True
        self._expert_replay_expected_layers = _validate_expected_layers(expert_replay_expected_layers)
        super().__init__(*args, **kwargs)
        model_config = getattr(self, "model_config", None)
        if getattr(model_config, "mtp_layers", None):
            raise ValueError(
                "expert replay does not support MTP models (model_config.mtp_layers is "
                "non-empty); the recorded routes align exactly one row per packed input "
                "position of the main decoder."
            )
        # PP/CP hard boundary: PP schedules never reach the non-PP override
        # (the model would receive an unexpected 'routed_experts' kwarg
        # mid-step), and CP shards the inputs per rank while the recorded
        # routes cover the full packed sequence, so replay rows would
        # misalign with tokens — potentially silent mis-routing. Both are
        # configuration errors and fail loudly at construction.
        parallelism_context = getattr(self, "parallelism_context", None)
        if parallelism_context is not None:
            if bool(getattr(parallelism_context, "pp_enabled", False)):
                raise ValueError(
                    "expert replay supports only the non-pipeline eager path (pp=1): "
                    "pipeline schedules never reach _non_pp_forward_backward_microbatch, "
                    "so the recorded routes would never be consumed."
                )
            if bool(getattr(parallelism_context, "cp_enabled", False)):
                raise ValueError(
                    "expert replay does not support context parallelism (cp=1 required): "
                    "the recorded routes cover the full packed sequence while CP shards "
                    "the inputs per rank, so replay rows would misalign with tokens."
                )
        self._expert_replay_accumulator = self._new_replay_accumulator()

    def _non_pp_forward_backward_microbatch(
        self,
        *,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        model_kwargs: dict[str, Any],
        loss_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        with replay_microbatch(
            inputs, model_kwargs, self._expert_replay_expected_layers, self._expert_replay_accumulator
        ):
            return super()._non_pp_forward_backward_microbatch(
                inputs=inputs,
                labels=labels,
                model_kwargs=model_kwargs,
                loss_kwargs=loss_kwargs,
            )

    def forward_backward(
        self,
        *,
        microbatch_groups: list[Any],
        global_loss_token_counts: Any,
        global_routing_token_counts: Any,
    ) -> Any:
        # Per-step isolation: counters accumulated by a failed or abandoned
        # step never leak into the next committed step's drain.
        self._expert_replay_accumulator = self._new_replay_accumulator()
        return super().forward_backward(
            microbatch_groups=microbatch_groups,
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
        )

    def begin_update(self, provisional_denominator: int) -> None:
        super().begin_update(provisional_denominator)
        self._expert_replay_accumulator = self._new_replay_accumulator()

    def abort_update(self) -> None:
        super().abort_update()
        self._expert_replay_accumulator = self._new_replay_accumulator()

    def drain_expert_replay_metrics(self) -> dict[str, Any]:
        """Return this step's replay counters and reset them (bounded drain).

        Called at most once per committed step by the trainer service, inside
        its pre-commit extraction window. The raw packed arrays never leave
        the engine — only counts and one SHA-256 digest over the canonical
        packed route bytes.
        """
        accumulator = self._expert_replay_accumulator
        self._expert_replay_accumulator = self._new_replay_accumulator()
        if accumulator.empty:
            return {}
        return accumulator.snapshot()


try:
    from titaninfra.engine import train_step as _train_step
except ImportError:  # pragma: no cover - titaninfra.engine unavailable
    _train_step = None

_BaseTitanInfraEngine = (
    getattr(_train_step, "TitanInfraTrainingEngine", None) if _train_step is not None else None
)

if _BaseTitanInfraEngine is not None:

    class ExpertReplayTrainingEngine(ExpertReplayEngineMixin, _BaseTitanInfraEngine):
        """TitanInfraTrainingEngine replaying recorded MoE routes per microbatch.

        Selected by the RL trainer service only when expert replay is enabled;
        the disabled run keeps the plain TitanInfraTrainingEngine with the
        exact legacy behavior. Eager non-PP microbatches only (pp=cp=1):
        tuple/MTP inputs, MTP model configs and PP/CP parallelism fail loudly
        at construction or in the override instead of degrading to native
        routing.
        """
