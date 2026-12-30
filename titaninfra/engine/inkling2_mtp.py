"""Detached Mini DSpark lifecycle for ordinary pretraining and SFT."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from titaninfra.models.inkling2_loop.draft_taps import DraftTaps, capture_draft_taps
from titaninfra.speculative.draft import DetachedDraft, DraftRows, supervised_draft_rows

if TYPE_CHECKING:
    from titaninfra.config import AdamWConfig, DistMuonConfig, MTPConfig


def warm_start_grain_draft(engine, selection, *, loaded: bool) -> None:
    """Import a paired decoder once. A full DCP already restored the private state."""
    if selection.info is not None:
        return
    if not (loaded and selection.hf and selection.model_only and selection.path and engine.num_completed_steps == 0):
        raise ValueError("Grain draft warm start requires a fresh HF target at step zero")
    if getattr(engine, "draft_only", False) is True:
        from titaninfra.speculative.checkpoint import warm_start_draft_only

        runtime = engine.mini_draft.draft
        warm_start_draft_only(
            Path(runtime.config.warm_start_path),
            runtime,
            hf_path=selection.path,
            manifest_sha256=runtime.config.warm_start_manifest_sha256,
            target_snapshot_sha256=engine.draft_target_sha256,
            target_inventory=getattr(engine, "draft_target_inventory", None),
        )
    else:
        engine.mini_draft.warm_start(selection.path)


class SupervisedDraft:
    """One detached optimizer transaction per successful target update.

    Register this object as extra state before engine initialization. Materialize
    its private decoder after the main model is built and before checkpoint load.
    """

    def __init__(
        self, config: MTPConfig, *, optimizer: AdamWConfig | DistMuonConfig | None = None, grain: bool = False
    ) -> None:
        if not config.detached or (not grain and config.warm_start_path is not None):
            raise ValueError("Mini supervision requires a raw DSpark asset. Draft transfer requires Grain")
        self.draft = DetachedDraft(config, optimizer=optimizer)
        self.grain = grain
        self._model: torch.nn.Module | None = None
        self._taps: list[DraftTaps] | None = None
        self._inputs: list[dict[str, torch.Tensor | None]] = []
        self._recording = False

    # In offline training this is the only update owner. TorchTitan binds
    # the checkpointer before private state exists and metrics afterwards.
    lr_schedulers = None
    ema = None

    @property
    def optimizers(self):
        optimizer = self.draft.optimizer
        if optimizer is None:
            return None
        return getattr(optimizer, "optimizers", (optimizer,))

    def initialize(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.draft.initialize(self.device)

    def warm_start(self, target: Path) -> None:
        """Verify one shared target snapshot and load the pinned decoder on every rank."""
        from titaninfra.data.grain_workers import Group
        from titaninfra.speculative.checkpoint import hash_target_snapshot, warm_start_sft_draft

        config = self.draft.config
        path, pin = config.warm_start_path, config.warm_start_manifest_sha256
        if not self.grain or path is None or pin is None:
            raise ValueError("Grain draft warm start requires the export path and manifest SHA-256")
        group = Group()
        snapshot = group.leader(lambda: hash_target_snapshot(target))

        def load():
            warm_start_sft_draft(
                Path(path), self.draft, manifest_sha256=pin, target_snapshot_sha256=snapshot, require_transfer=True
            )
            return self.receipt(0)

        group.agree(load)

    @contextmanager
    def capture(self, model: torch.nn.Module, expected_version: int) -> Iterator[None]:
        self.receipt(expected_version)
        try:
            with capture_draft_taps(model) as taps:
                self._taps = taps
                self._model = model
                self._recording = True
                yield
        except BaseException:
            self._reset()
            raise
        finally:
            self._recording = False

    def record(
        self, *, labels: torch.Tensor, positions: torch.Tensor, padding_mask: torch.Tensor,
        loss_weights: torch.Tensor | None = None,
        mtp_target_mask: torch.Tensor | None = None,
    ) -> None:
        """Record each local shifted microbatch in outer forward order."""
        if not self._recording:
            raise RuntimeError("Mini supervision requires an active capture")
        self._inputs.append(dict(labels=labels, positions=positions, padding_mask=padding_mask,
                                 loss_weights=loss_weights, mtp_target_mask=mtp_target_mask))

    def _reset(self) -> None:
        self._inputs.clear()
        self._taps = None
        self._model = None

    def update(self, model: torch.nn.Module, expected_version: int) -> dict[str, float | int | str]:
        """Step the private optimizer before the target update, with all ranks participating."""
        if self._recording:
            raise RuntimeError("finish the target backward before the draft update")

        def prepare() -> list[DraftRows]:
            if self._model is not model or self._taps is None or not self._inputs:
                raise RuntimeError("missing Mini capture for this model")
            return [
                supervised_draft_rows(taps=tap, **inputs)
                for inputs, tap in zip(self._inputs, self._taps, strict=True)
            ]

        try:
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                return self.draft.update_rows(model, prepare, expected_version)
        finally:
            self._reset()

    def commit(self, policy_version: int) -> int:
        """Seal the version pair only after the target optimizer succeeded."""
        return self.draft.commit(policy_version)

    def abort(self) -> None:
        """A partial target step requires a fresh restore of both optimizers."""
        self._reset()
        self.draft.failed = True

    def receipt(self, policy_version: int) -> dict[str, int | str]:
        if self._taps is not None:
            raise RuntimeError("Mini capture is not committed")
        return self.draft.receipt(policy_version)

    def _rng_state(self) -> dict[str, torch.Tensor]:
        # A replicated DCP key would otherwise restore rank zero's RNG on every
        # trainer. All ranks enter synchronous full-preload checkpointing.
        states = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            states["cuda"] = torch.cuda.get_rng_state(self.device)
        world = dist.get_world_size() if dist.is_initialized() else 1
        for key, local in states.items():
            if world == 1:
                states[key] = local.unsqueeze(0)
            else:
                gathered = torch.empty(world * local.numel(), dtype=torch.uint8, device=self.device)
                dist.all_gather_into_tensor(gathered, local.to(self.device))
                states[key] = gathered.view(world, -1).cpu()
        return states

    def state_dict(self) -> dict[str, Any]:
        self.receipt(self.draft.policy_version)
        state = self.draft.state_dict()
        # Grain already persists and verifies the rank-specific RNG streams.
        if not self.grain:
            state["rng"] = self._rng_state()
            state["rng_world_size"] = state["rng"]["cpu"].size(0)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.receipt(self.draft.policy_version)
        rng_fields = {"rng", "rng_world_size"}
        if rng_fields.intersection(state) != (set() if self.grain else rng_fields):
            raise ValueError("Mini checkpoint RNG owner changed")
        self.draft.load_state_dict({key: value for key, value in state.items() if key not in rng_fields})
        if not self.grain:
            self.draft.failed = True
            rank = dist.get_rank() if dist.is_initialized() else 0
            world = dist.get_world_size() if dist.is_initialized() else 1
            rng = state["rng"]
            expected = {"cpu", "cuda"} if self.device.type == "cuda" else {"cpu"}
            if (state["rng_world_size"] != world or set(rng) != expected
                    or any(v.ndim != 2 or v.size(0) != world for v in rng.values())):
                raise ValueError("Mini checkpoint RNG layout differs from this trainer mesh")
            torch.set_rng_state(rng["cpu"][rank].cpu())
            if "cuda" in rng:
                torch.cuda.set_rng_state(rng["cuda"][rank].cpu(), self.device)
            self.draft.failed = False
