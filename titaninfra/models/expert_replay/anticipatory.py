"""Bounded anticipatory routing for an isolated CPU pretraining probe.

The caller restores one authenticated FULL snapshot before entering this
window. A restart discards the window and rebuilds it from that snapshot.
The one-update lag and two-update tail are provisional probe choices.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torchtitan.models.common.moe import TokenChoiceTopKRouter

from titaninfra.monitoring.loss_spike import LossSpike, PendingSpike

if TYPE_CHECKING:
    from torchtitan.components.data.types import TokenizedTrainingMicrobatch

    from titaninfra.data.grain_loader import Update
    from titaninfra.data.grain_workers import Group


class PretrainingRouter(TokenChoiceTopKRouter):
    """Preserve native score gathering, gradients, dispatch and load balancing."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        pass

    def _select_experts(self, scores_TE: Tensor, expert_bias_E: Tensor | None = None, **router_kwargs) -> Tensor:
        native = super()._select_experts(scores_TE, expert_bias_E, **router_kwargs)
        frame = _active.get()
        if frame is None:
            return native
        return frame.select(self, native, router_kwargs.get("padding_mask_T"))


@dataclass(frozen=True, slots=True)
class _Visit:
    layer: str
    visit: int
    experts: int
    ids: Tensor


class _Batch(NamedTuple):
    update: str
    rank: int
    tokens: str


@dataclass(frozen=True, slots=True)
class _Prediction:
    origin: str
    version: int
    batch: _Batch
    visits: tuple[_Visit, ...]
    seal: str


def _seal(origin: str, version: int, batch: _Batch, visits: tuple[_Visit, ...]) -> str:
    """Frozen records still contain mutable tensors. Seal the ordered CPU rows locally."""
    from titaninfra.data.grain_packing import digest, tensor_id

    entries = [(v.layer, v.visit, v.experts, tensor_id(v.ids)) for v in visits]
    return digest((origin, version, batch, entries))


def _routers(model: nn.Module) -> dict[PretrainingRouter, str]:
    layers = {}
    for name, module in model.named_modules():
        if not isinstance(module, TokenChoiceTopKRouter):
            continue
        # Hash layers are token lookups. Their ordinary native dispatch is
        # still needed to produce inputs for later learned routers.
        if getattr(module, "hash", False) and isinstance(getattr(module, "tid2eid", None), Tensor):
            continue
        if type(module) is not PretrainingRouter or not module.training:
            raise ValueError("unsupported or inactive learned router")
        layers[module] = name
    if not model.training or not layers:
        raise ValueError("expected a training model with learned pretraining routers")
    return layers


def _geometry(model: nn.Module) -> tuple[tuple[str, int, int], ...]:
    return tuple((name, layer.num_experts, layer.top_k) for layer, name in _routers(model).items())


class _Frame:
    """A single forward. Flattened token rows follow the sealed Grain batch."""

    def __init__(self, model: nn.Module, padding: Tensor, prediction: _Prediction | None):
        self.layers = _routers(model)
        self.padding = padding.flatten()
        self.prediction = prediction
        self.counts: Counter[str] = Counter()
        self.seen: list[_Visit] = []

    def select(self, router: PretrainingRouter, native: Tensor, padding: Tensor | None) -> Tensor:
        layer = self.layers.get(router)
        if (
            layer is None
            or not router.training
            or native.shape != (self.padding.numel(), router.top_k)
            or (padding is None and self.padding.any())
            or (padding is not None and not torch.equal(padding, self.padding))
        ):
            raise ValueError("router token rows or padding differ from the Grain batch")
        index = len(self.seen)
        visit = self.counts[layer]
        self.counts[layer] += 1
        if self.prediction is None:
            self.seen.append(_Visit(layer, visit, router.num_experts, native.detach().clone()))
            return native
        if index >= len(self.prediction.visits):
            raise ValueError("additional router visit")
        saved = self.prediction.visits[index]
        if (
            (saved.layer, saved.visit, saved.experts) != (layer, visit, router.num_experts)
            or saved.ids.shape != native.shape
            or saved.ids.dtype != torch.long
            or ((saved.ids < 0) | (saved.ids >= router.num_experts)).any()
        ):
            raise ValueError("stale router visit or invalid expert IDs")
        self.seen.append(saved)
        return torch.where(self.padding[:, None], native, saved.ids)

    def run(self, model: nn.Module, batch: TokenizedTrainingMicrobatch):
        if _active.get() is not None:
            raise RuntimeError("nested anticipatory forward")
        token = _active.set(self)
        try:
            output = model(batch)
            if set(self.counts) != set(self.layers.values()) or (
                self.prediction is not None and len(self.seen) != len(self.prediction.visits)
            ):
                raise ValueError("missing router visit")
            return output
        finally:
            _active.reset(token)


_active: ContextVar[_Frame | None] = ContextVar("pretraining_anticipation", default=None)


def _identity(update: Update, batch: TokenizedTrainingMicrobatch, step: int, group: Group) -> _Batch:
    from titaninfra.data.grain_loader import _batch_id
    from titaninfra.data.grain_packing import digest

    if (
        type(update.step) is not int
        or update.step != step
        or update.gas != 1
        or batch.model_kwargs
        or batch.padding_mask.dtype != torch.bool
        or batch.input.shape != batch.padding_mask.shape
        or batch.input.shape != batch.labels.shape
        or batch.input.shape != batch.positions.shape
        or update.physical_slots != batch.input.numel() * group.size
        or len(update.rank_inputs) != group.size
        or len(update.rank_losses) != group.size
        or sum(update.rank_inputs) != update.global_input_tokens
        or sum(update.rank_losses) != update.global_loss_tokens
        or update.rank_inputs[group.rank] != int((~batch.padding_mask).sum())
        or update.rank_inputs[group.rank] != int(batch.routing_token_counts.sum())
        or update.rank_losses[group.rank] != int(batch.labels.ne(-100).sum())
        or update.rank_losses[group.rank] != int(batch.loss_token_counts)
        or group.size == 2
        and (update.rank_inputs != (batch.input.numel(),) * 2 or update.rank_losses != update.rank_inputs)
        or update.global_loss_tokens <= 0
        or not re.fullmatch("[a-f0-9]{64}", update.plan_digest)
        or not update.row_hashes
        or digest(update.row_hashes) != update.realized_digest
    ):
        raise ValueError("expected the next single-rank or DP2 text microbatch with matching Grain identity")
    # The plan and row hashes alone omit the mutable per-stream ledger and
    # accounting fields. Bind the complete update as Grain does at commit.
    return _Batch(digest(asdict(update)), group.rank, _batch_id(batch))


class RouteWindow:
    """Ephemeral replay from a confirmed spike, after cursor and RNG recovery.

    Grain update indices are zero-based. At restored version v, use the
    current model to predict routes for update v+1, then train update v.
    The first update uses native routing. At each subsequent update the
    prediction is exactly one optimizer version behind the live model.
    """

    def __init__(
        self,
        model: nn.Module,
        spike: LossSpike | PendingSpike,
        *,
        stage: str,
        ready_sha256: str,
        version: int,
        cursor_step: int,
        scheduler_step: int,
    ):
        from titaninfra.data.grain_workers import Group

        self._group = Group()
        if torch.distributed.is_initialized() and (torch.distributed.get_backend() != "gloo" or self._group.size != 2):
            raise ValueError("only local CPU and replicated Gloo DP2 probes are supported")

        event = spike if isinstance(spike, PendingSpike) else None
        if event is not None:
            spike = event.signal

        def recovery():
            if (
                stage != "pretrain"
                or not isinstance(spike, LossSpike)
                or not isinstance(ready_sha256, str)
                or not re.fullmatch("[a-f0-9]{64}", ready_sha256)
                or (event is not None and event.origin != ready_sha256)
                or any(type(x) is not int or x < 0 for x in (version, cursor_step, scheduler_step))
                or version != spike.step - 2
                or version != cursor_step
                or version != scheduler_step
            ):
                raise ValueError("require a pretraining spike with aligned FULL recovery two steps before it")
            # The probe brackets a local forward between two consensus points.
            # No collective, sharded weights or DDP hooks may run inside it.
            if any(
                t.device.type != "cpu" or hasattr(t, "placements") for t in (*model.parameters(), *model.buffers())
            ) or any(isinstance(module, nn.parallel.DistributedDataParallel) for module in model.modules()):
                raise ValueError("only plain local CPU modules are supported")
            return ready_sha256, version, spike, event, _geometry(model)

        self._geometry = self._group.agree(recovery)[-1]
        self._model = model
        self._origin = ready_sha256
        self._version = version
        self._start = version
        self._spike = spike
        self._event = event
        self._stop = spike.step + 2
        self._predictions: dict[int, _Prediction] = {}
        self._prepared = False
        self._failed = False

    @property
    def done(self) -> bool:
        return self._version == self._stop

    @property
    def needs_lookahead(self) -> bool:
        target = self._version + 1
        return target < self._stop and target not in self._predictions

    def _check_version(self, version: int) -> None:
        if self.done or self._prepared or self._failed or type(version) is not int or version != self._version:
            raise ValueError("stale model version or closed routing window")
        if _geometry(self._model) != self._geometry:
            raise ValueError("stale router geometry")

    def lookahead(self, version: int, update: Update, batch: TokenizedTrainingMicrobatch) -> None:
        """Read only an independent future batch. Isolate the probe's RNG and buffers."""

        def predict():
            nonlocal candidate
            self._check_version(version)
            if not self.needs_lookahead:
                raise ValueError("unexpected or duplicate lookahead")
            identity = _identity(update, batch, version + 1, self._group)
            if version == self._start and update.global_loss_tokens != self._spike.loss_tokens:
                raise ValueError("future batch denominator differs from the triggering update")
            if version == self._start and self._event is not None:
                from titaninfra.checkpointing.grain import update_digest

                if update_digest(update) != self._event.batch:
                    raise ValueError("future batch differs from the pending spike")
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            try:
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    # Deep copying is limited to this small CPU reference.
                    probe = deepcopy(self._model)
                    frame = _Frame(probe, batch.padding_mask, None)
                    frame.run(probe, deepcopy(batch))
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
            visits = tuple(frame.seen)
            candidate = _Prediction(
                self._origin, version, identity, visits, _seal(self._origin, version, identity, visits)
            )
            return "predict", identity.update, tuple((v.layer, v.visit, v.experts) for v in visits)

        # Exchange only shared coordinates. Token identities and ordered IDs
        # are rank-local and must never be copied from another DP rank.
        candidate = None
        self._group.agree(predict)
        assert candidate is not None
        self._predictions[version + 1] = candidate

    def forward(self, version: int, update: Update, batch: TokenizedTrainingMicrobatch):
        """Run exactly one training forward. Discard the window after a failed update."""

        def admit():
            self._check_version(version)
            identity = _identity(update, batch, version, self._group)
            if self.needs_lookahead:
                raise ValueError("missing future batch prediction")
            if version != self._start:
                prediction = self._predictions.get(version)
                if (
                    prediction is None
                    or (prediction.origin, prediction.version, prediction.batch)
                    != (self._origin, version - 1, identity)
                    or prediction.seal != _seal(self._origin, version - 1, identity, prediction.visits)
                ):
                    raise ValueError("missing or stale route prediction")
            return "admit", identity.update

        def train():
            nonlocal output
            if version == self._start:
                output = self._model(batch)
            else:
                output = _Frame(self._model, batch.padding_mask, self._predictions[version]).run(self._model, batch)
            return "forward", version

        # Refuse stale rows on all peers before any live router mutates its
        # counters. A failure inside the forward requires a fresh recovery.
        self._group.agree(admit)
        output = None
        self._failed = True
        self._group.agree(train)
        self._failed = False
        self._prepared = True
        return output

    def commit(self, *, cursor_step: int, scheduler_step: int) -> None:
        """Advance only after the optimizer, scheduler and Grain ledger commit."""

        def committed():
            if not self._prepared or any(
                type(x) is not int or x != self._version + 1 for x in (cursor_step, scheduler_step)
            ):
                raise ValueError("uncommitted or misaligned route update")
            return "commit", cursor_step

        self._group.agree(committed)
        self._predictions.pop(self._version, None)
        self._version += 1
        self._prepared = False
