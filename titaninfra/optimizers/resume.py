"""Keep live optimizer settings and apply the resumed schedule before the next step."""

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torchtitan.components.optim import DistMuon
from torchtitan.components.optim import OptimizersContainer as _OptimizersContainer
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as _LRSchedulersContainer

from titaninfra.config._optimizer_manifest import MLA_KDA_DIST_MUON_KEY
from titaninfra.optimizers._dist_muon_state import MatrixCheckpoint, optimizer_label, validate_fqn_momentum

logger = logging.getLogger(__name__)


def current_learning_rates(schedulers: Iterable[LRScheduler]) -> dict[str, float]:
    """Snapshot live group LRs before the optimizer and scheduler advance."""
    rates: dict[str, list[float]] = defaultdict(list)
    for scheduler in schedulers:
        optimizer = scheduler.optimizer
        host_lrs = None
        for index, group in enumerate(optimizer.param_groups):
            if not group["params"]:
                continue
            rate = group["lr"]
            if isinstance(rate, Tensor) and rate.device.type != "cpu":
                # Captured optimizers update a device tensor in place. TorchTitan
                # retains the corresponding host values on step and restore.
                if host_lrs is None:
                    read_host_lrs = getattr(scheduler, "get_last_host_lrs", None)
                    if read_host_lrs is None:
                        raise RuntimeError("device learning rates require a host mirror")
                    host_lrs = read_host_lrs()
                rate = host_lrs[index]
                if isinstance(rate, Tensor):
                    raise TypeError("captured learning rates require a host scalar")
            rates[optimizer_label(optimizer)].append(float(rate))

    # A layer override may create another optimizer or another group in one
    # optimizer. Give either representation one stable, flat group index.
    metrics = {}
    for name, values in rates.items():
        if len(values) == 1:
            metrics[f"lr/{name}"] = values[0]
        else:
            for index, value in enumerate(values):
                metrics[f"lr/{name}/{index}"] = value
    return metrics


class OptimizersContainer(_OptimizersContainer):
    """Load FQN-keyed moments with the current recipe's parameter groups."""

    @dataclass(kw_only=True, slots=True)
    class Config(_OptimizersContainer.Config):
        grain_mla_kda: bool = False
        """Bind the named FlexShard recipe to Grain's schedule and optimizer marker."""

    _matrix_checkpoint: MatrixCheckpoint | None = None
    _checkpoint_key: str | None = None
    _restored_rates: tuple[float, ...] | None = None

    @staticmethod
    def _build_param_group(model, optimizer_config, claimed):
        if getattr(optimizer_config, "dist_muon_layout", None) == "mla_kda":
            return optimizer_config.parameter_group(model, claimed)
        return _OptimizersContainer._build_param_group(model, optimizer_config, claimed)

    def __init__(self, config, *, model_parts, parallelism_context=None, enable_accelerator_graph=False):
        named = any(getattr(c, "dist_muon_layout", None) == "mla_kda" for c in config.optimizers)
        grain = getattr(config, "grain_mla_kda", False)
        if grain and (
            not named
            or enable_accelerator_graph
            or len(model_parts) != 1
            or any(getattr(parallelism_context, axis, 1) != 1 for axis in ("cp", "tp", "pp"))
        ):
            raise ValueError("MLA/KDA Grain requires named matrices on one eager model part with CP=TP=PP=1")
        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            enable_accelerator_graph=enable_accelerator_graph,
        )
        if named:
            from titaninfra.optimizers.dist_muon_core import bind_update_receipt

            checkpoint = MatrixCheckpoint.capture(config.optimizers, self.optimizers, parallelism_context)
            if grain:
                # The same bound recipe covers both backends. Grain stores only its
                # digest, never the preload execution tag or first-FQN marker.
                self.dist_muon_layout = "mla_kda"
                self._checkpoint_key = MLA_KDA_DIST_MUON_KEY
                self._checkpoint_digest = checkpoint.tag.rsplit("_", 1)[-1]
                checkpoint = replace(checkpoint, marker=None)
            self._matrix_checkpoint = checkpoint
            self.register_step_pre_hook(self._check_rates)
            bind_update_receipt(self)

    def _check_rates(self, _optimizer, _args, _kwargs) -> None:
        # DCP may restore optimizer and scheduler in either order.
        if self._restored_rates is not None:
            rates = tuple(float(g["lr"]) for opt in self.optimizers for g in opt.param_groups)
            if self._restored_rates != rates:
                raise ValueError("Restored DistMuon learning rates disagree with the resumed scheduler")
            self._restored_rates = None

    @property
    def dist_muon_execution_tag(self) -> str | None:
        if self._checkpoint_key == MLA_KDA_DIST_MUON_KEY:
            return None
        return self._matrix_checkpoint.tag if self._matrix_checkpoint else None

    def state_dict(self) -> dict[str, Any]:
        flat = super().state_dict()
        if self._checkpoint_key == MLA_KDA_DIST_MUON_KEY:
            flat[self._checkpoint_key] = self._checkpoint_digest
        elif self._matrix_checkpoint and self._matrix_checkpoint.marker:
            flat[self._matrix_checkpoint.marker] = self._matrix_checkpoint.tag
        return flat

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        flat = state_dict.copy()
        if self._matrix_checkpoint:
            owners = {key for key in flat if key.startswith("titaninfra.dist_muon.")}
            if self._checkpoint_key == MLA_KDA_DIST_MUON_KEY:
                if (
                    owners != {self._checkpoint_key}
                    or flat.pop(self._checkpoint_key) != self._checkpoint_digest
                    or any(key.endswith("_dist_muon_container_recipe_sha256") for key in flat)
                ):
                    raise ValueError("MLA/KDA Grain requires the same DistMuon backend, groups, layout and mesh")
            elif owners:
                raise ValueError("A Grain matrix optimizer cannot restore into a preload DistMuon container")
            self._matrix_checkpoint.validate(self.optimizers, state_dict)
        for model in getattr(self, "model_parts", ()):
            # Compatibility-only prediction slots can be present on inactive models.
            if getattr(getattr(model, "config", None), "mtp_layers", None):
                from titaninfra.speculative.mtp import validate_prediction_rates

                validate_prediction_rates(model, self.optimizers, state_dict)
        # TorchTitan 0.5 reads each group's settings from its first FQN. Overlay
        # only those entries, leaving caller-owned metadata and tensors intact.
        # Let TorchTitan handle dtype, placement and optimizer-specific hooks.
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                if isinstance(optimizer, DistMuon) and self._matrix_checkpoint is None:
                    validate_fqn_momentum(group, state_dict, bound=False)
                prefix = f"param_groups.{group['param_names'][0]}."
                changed = []
                for name, value in group.items():
                    if name in ("params", "param_names", "capturable"):
                        continue
                    key = prefix + name
                    if name != "lr" and key in flat and flat[key] != value:
                        changed.append(name)
                    flat[key] = value
                if changed:
                    logger.warning("Using configured %s for %s", ", ".join(changed), prefix)
        super().load_state_dict(flat)
        if self._matrix_checkpoint:
            self._restored_rates = tuple(
                float(state_dict[f"param_groups.{g['param_names'][0]}.lr"])
                for opt in self.optimizers
                for g in opt.param_groups
            )


class LRSchedulersContainer(_LRSchedulersContainer):
    """Synchronize the scheduler's recomputed rates with the live optimizer."""

    @dataclass(kw_only=True, slots=True)
    class Config(_LRSchedulersContainer.Config):
        pass

    def get_metrics(self) -> dict[str, float]:
        return current_learning_rates(self.schedulers)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        # Optimizer.step runs before scheduler.step. Keep graph-captured LR
        # tensors at the same address and use the newly computed host values.
        for scheduler in self.schedulers:
            for group, rate in zip(scheduler.optimizer.param_groups, scheduler.get_last_host_lrs(), strict=True):
                if isinstance(group["lr"], Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate
