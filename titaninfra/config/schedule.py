"""Resolve optional monitoring and independent checkpoints by absolute optimizer update."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict, Field

from titaninfra.config._base import ConfigModel
from titaninfra.config.diagnostics import ProfilingConfig, RLDiagnosticsConfig
from titaninfra.config.monitoring import (
    CheckpointSchedule,
    LoggingConfig,
    MetricsConfig,
    PeriodicDiagnosticsConfig,
    ProbeConfig,
)

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


@dataclass(frozen=True, slots=True)
class Due:
    metrics: bool
    moe_health: bool
    ep_reduce: bool
    sv_entropy: bool
    weight_norm: bool
    checkpoint: bool


def _has_metrics(metrics: MetricsConfig, probes: PeriodicDiagnosticsConfig, rl: RLDiagnosticsConfig) -> bool:
    return (
        metrics.enabled
        or probes.resources.enabled
        or probes.block_metrics.enabled
        or probes.moe_health.enabled
        or probes.sv_entropy.enabled
        or probes.weight_norm.enabled
        or rl.block_metrics
        or rl.logprob_ulp
        or rl.parity.mode != "off"
    )


class Schedule(ConfigModel):
    """Resolved update policy. The checkpoint schedule is independent of all monitoring switches."""

    model_config = ConfigDict(frozen=True, strict=True)

    enabled: bool = True
    tensorboard: bool = True
    wandb: bool = False
    trackio: bool = False
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)
    rl: RLDiagnosticsConfig = Field(default_factory=RLDiagnosticsConfig)

    metrics: MetricsConfig
    diagnostics: PeriodicDiagnosticsConfig
    checkpoint: CheckpointSchedule

    @property
    def has_metrics(self) -> bool:
        """Whether scalars or an independent probe can contribute metrics, including journal-only runs."""
        return self.enabled and _has_metrics(self.metrics, self.diagnostics, self.rl)

    def due(self, step: int, *, final: bool = False) -> Due:
        if type(step) is not int or step < 1:
            raise ValueError("step must be a positive integer")
        if type(final) is not bool:
            raise ValueError("final must be a boolean")
        probes = self.diagnostics
        moe = probes.moe_health
        save = self.checkpoint
        # Local and reduced windows may end on different updates. Drain
        # each on the last commit without arming an extra sampled probe.
        last_window = final and self.enabled and moe.enabled and moe.mode == "window"

        def sampled(probe: ProbeConfig) -> bool:
            return self.enabled and probe.enabled and step % (probe.interval or probes.interval) == probe.offset

        return Due(
            metrics=self.enabled and self.metrics.enabled and step % self.metrics.interval == 0,
            moe_health=sampled(moe) or last_window,
            ep_reduce=self.enabled
            and moe.enabled
            and moe.ep_reduce_interval > 0
            and (step % moe.ep_reduce_interval == 0 or last_window),
            sv_entropy=sampled(probes.sv_entropy),
            weight_norm=sampled(probes.weight_norm),
            checkpoint=save.enabled
            and (step % save.interval == 0 or (save.save_first and step == 1) or (save.save_last and final)),
        )


_MIRRORS = {
    "log_interval": "logging.metrics.interval",
    "ckpt_interval": "logging.checkpoint.interval",
    "enable_first_step_checkpoint": "logging.checkpoint.save_first",
    "keep_latest_k": "logging.checkpoint.keep_latest_k",
    "logging.save_weights": "logging.checkpoint.enabled",
    "enable_wandb": "logging.wandb.enabled",
    "wandb_mode": "logging.wandb.mode",
    "wandb_project": "logging.project",
}


def _choose(new: ConfigModel, old: ConfigModel, legacy_path: str) -> Any:
    path = _MIRRORS[legacy_path]
    field = path.rsplit(".", 1)[-1]
    key = legacy_path.rsplit(".", 1)[-1]
    value = getattr(new, field)
    legacy = getattr(old, key, value)
    if field in new.model_fields_set and value is not None:
        if key in getattr(old, "model_fields_set", ()) and value != legacy:
            raise ValueError(
                f"{legacy_path}={legacy!r} conflicts with {path}={value!r}. Set matching values or supply only one."
            )
        return value
    return legacy


def resolve_schedule(train: TrainConfig, *, effective: bool = True, rl: bool = False) -> Schedule:
    """Resolve a fresh plan, or materialize requested intervals for a lossless recipe export."""
    log = getattr(train, "logging", None)
    if not isinstance(log, LoggingConfig):
        log = LoggingConfig() if log is None else LoggingConfig.model_validate(log, from_attributes=True)

    active = log.enabled or not effective
    metrics = log.metrics or MetricsConfig()
    # RL historically emitted every committed update unless it had an explicit metrics schedule.
    interval = 1 if rl and log.metrics is None else _choose(metrics, train, "log_interval")
    metrics = metrics.model_copy(update={"enabled": active and metrics.enabled, "interval": interval})
    if rl and effective and metrics.enabled and metrics.stream_loss:
        raise ValueError("train.logging.metrics.stream_loss is only supported for pretraining, CPT and SFT")
    probes = log.diagnostics or PeriodicDiagnosticsConfig()
    independent = log.metrics is not None or log.diagnostics is not None
    moe = probes.moe_health
    probes = probes.model_copy(
        update={
            "moe_health": {
                "enabled": active and moe.enabled,
                "mode": moe.mode if independent else "window",
                "interval": moe.interval or (probes.interval if independent else interval),
                "loop_drift": active and moe.loop_drift,
                "ep_reduce_interval": moe.ep_reduce_interval if active else 0,
            },
            "sv_entropy": {
                "enabled": active and probes.sv_entropy.enabled,
                "interval": probes.sv_entropy.interval or probes.interval,
            },
            "weight_norm": {
                "enabled": active and probes.weight_norm.enabled,
                "interval": probes.weight_norm.interval or probes.interval,
            },
            "resources": probes.resources
            if active
            else {
                "enabled": False,
                "training_memory": False,
                "vllm_scrape": False,
            },
            "block_metrics": probes.block_metrics if active else {"enabled": False},
        }
    )
    # The deterministic served-weight verification sample is a safety input.
    diagnostics = log.rl if active else RLDiagnosticsConfig(weight_ulp_sample_size=log.rl.weight_ulp_sample_size)
    report = not effective or _has_metrics(metrics, probes, diagnostics)
    wandb = log.wandb.enabled if log.wandb is not None else getattr(train, "enable_wandb", False)
    tensorboard = report and log.tensorboard.enabled
    wandb = report and wandb and getattr(train, "wandb_mode", None) != "disabled"
    trackio = report and log.trackio is not None and log.trackio.enabled
    if effective and not (tensorboard or wandb or trackio) and diagnostics.metric_queue is not None:
        diagnostics = diagnostics.model_copy(update={"metric_queue": None})
    save = log.checkpoint or CheckpointSchedule()
    return Schedule(
        enabled=log.enabled,
        tensorboard=tensorboard,
        wandb=wandb,
        trackio=trackio,
        profiling=log.profiling if active else ProfilingConfig(),
        metrics=metrics,
        diagnostics=probes,
        rl=diagnostics,
        checkpoint=CheckpointSchedule(
            enabled=_choose(save, log, "logging.save_weights"),
            interval=_choose(save, train, "ckpt_interval"),
            save_first=_choose(save, train, "enable_first_step_checkpoint"),
            save_last=save.save_last,
            keep_latest_k=_choose(save, train, "keep_latest_k"),
        ),
    )


def validate_model_schedule(model: ModelConfig, train: TrainConfig) -> None:
    """Check ordinary training probes against the model before allocating workers."""
    plan = resolve_schedule(train)
    if not plan.enabled:
        return
    requested = getattr(getattr(train, "logging", None), "rl", None)
    if requested is not None and requested != RLDiagnosticsConfig():
        raise ValueError("train.logging.rl is only supported with RLConfig")

    if plan.metrics.enabled and plan.metrics.stream_loss:
        from titaninfra.monitoring.stream_loss import stream_loss_skip_reason

        if reason := stream_loss_skip_reason(train, model):
            raise ValueError(f"train.logging.metrics.stream_loss=True is unsupported. {reason}")

    probes = plan.diagnostics
    active = [name for name in ("moe_health", "sv_entropy", "weight_norm") if getattr(probes, name).enabled]
    if not active:
        return
    # Heterogeneous pipeline stages do not share the WORLD sample inventory,
    # complete parameter set or a single owner for all routed layers.
    if model.pp > 1:
        raise ValueError(
            f"Scheduled diagnostics {', '.join(active)} require PP1 (got pp={model.pp}). "
            "Pipeline stages have different model parts and cannot produce these whole-model observations."
        )
    if probes.moe_health.enabled and model.family == "inkling2_loop":
        if model.tp > 1 or model.cp > 1:
            raise ValueError("Inkling route health requires TP1, CP1 and PP1")
        if probes.moe_health.ep_reduce_interval:
            logging.getLogger(__name__).warning(
                "Inkling per-pass MoE health is rank-local on EP%d. "
                "ep_reduce_interval=%d will not produce global reductions.",
                model.ep,
                probes.moe_health.ep_reduce_interval,
            )


def apply_schedule(train: TrainConfig) -> None:
    """Expose the resolved values to legacy consumers without changing explicit recipe inputs."""
    plan = resolve_schedule(train)
    save = plan.checkpoint
    object.__setattr__(train, "log_interval", plan.metrics.interval)
    object.__setattr__(train, "ckpt_interval", save.interval)
    object.__setattr__(train, "enable_first_step_checkpoint", save.save_first)
    object.__setattr__(train, "keep_latest_k", save.keep_latest_k)
    object.__setattr__(train.logging, "save_weights", save.enabled)


def _merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            value = _merge(result[key], value)
        result[key] = value
    return result


_MISSING = object()


def _input(data: Any, path: str) -> Any:
    """Look up an explicit input in a raw patch or a typed replacement."""
    for name in path.split("."):
        if isinstance(data, Mapping):
            data = data.get(name, _MISSING)
        elif isinstance(data, ConfigModel) and name in data.model_fields_set:
            data = getattr(data, name)
        else:
            return _MISSING
    return data


def merge_schedule_update(data: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Apply a train edit, rebasing only matching mirrors already present in the recipe."""
    base = dict(data)
    patch = dict(update)
    if "logging" in data:
        base["logging"] = deepcopy(data["logging"])

    for old_path, path in _MIRRORS.items():
        old = _input(data, old_path)
        if old is _MISSING:
            continue
        # A typed replacement (or None) replaces the whole policy. Its previous
        # scalar mirrors can be present only because a full manifest was read.
        # Keep standalone scalar recipes and merge dictionary patches in place.
        parent = path.rsplit(".", 1)[0]
        if parent in {"logging.metrics", "logging.checkpoint"} and isinstance(_input(data, parent), Mapping):
            replacement = _input(patch, parent)
            if (isinstance(patch.get("logging"), LoggingConfig)
                    or replacement is None or isinstance(replacement, ConfigModel)):
                prefix, _, key = old_path.rpartition(".")
                owner = _input(base, prefix) if prefix else base
                owner.pop(key, None)
                continue
        nested = _input(data, path)
        if (
            old_path == "wandb_project"
            and nested is _MISSING
            and any(data.get("logging", {}).get(key) is not None for key in ("experiment_name", "wandb", "trackio"))
        ):
            nested = "titaninfra"
        if old != nested:
            continue
        left, right = _input(patch, old_path), _input(patch, path)
        if (left is _MISSING) == (right is _MISSING):
            continue
        # A full manifest contains both paths. Keep them in sync across
        # successive single-sided edits and validate both when both change.
        target, value = (path, left) if right is _MISSING else (old_path, right)
        prefix, _, key = target.rpartition(".")
        owner = _input(base, prefix) if prefix else base
        if value is None:
            owner.pop(key, None)
        else:
            owner[key] = value

    if isinstance(patch.get("logging"), Mapping):
        patch["logging"] = _merge(base.get("logging", {}), patch["logging"])
    return base | patch
