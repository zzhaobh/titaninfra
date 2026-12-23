"""Resolve legacy training controls once and plan work by absolute optimizer update."""

import logging
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from titaninfra.monitoring.config import (
    CheckpointSchedule,
    MetricsConfig,
    PeriodicDiagnosticsConfig,
)


@dataclass(frozen=True, slots=True)
class Due:
    metrics: bool
    moe_health: bool
    ep_reduce: bool
    sv_entropy: bool
    weight_norm: bool
    checkpoint: bool


class Schedule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics: MetricsConfig
    diagnostics: PeriodicDiagnosticsConfig
    checkpoint: CheckpointSchedule

    def due(self, step: int, *, final: bool = False) -> Due:
        if type(step) is not int or step < 1:
            raise ValueError("step must be a positive integer")
        if type(final) is not bool:
            raise ValueError("final must be a boolean")
        probes = self.diagnostics
        moe = probes.moe_health
        save = self.checkpoint

        def sampled(probe):
            return probe.enabled and step % (probe.interval or probes.interval) == probe.offset

        return Due(
            metrics=step % self.metrics.interval == 0,
            moe_health=sampled(moe),
            ep_reduce=moe.enabled and moe.ep_reduce_interval > 0 and step % moe.ep_reduce_interval == 0,
            sv_entropy=sampled(probes.sv_entropy),
            weight_norm=sampled(probes.weight_norm),
            checkpoint=save.enabled
            and (step % save.interval == 0 or (save.save_first and step == 1) or (save.save_last and final)),
        )


def _choose(new, field, old, key, default=None):
    legacy = getattr(old, key)
    value = getattr(new, field)
    if field in new.model_fields_set and value is not None:
        if key in old.model_fields_set and value != legacy:
            raise ValueError(f"conflicting logging.{field} and {key}")
        return value
    return legacy if key in old.model_fields_set or default is None else default


def resolve_schedule(train) -> Schedule:
    log = train.logging
    old = train.diagnostics
    metrics = log.metrics or MetricsConfig()
    interval = _choose(metrics, "interval", train, "log_interval")
    diagnostics = log.diagnostics or PeriodicDiagnosticsConfig()
    moe = diagnostics.moe_health
    sv = diagnostics.sv_entropy
    norm = diagnostics.weight_norm
    save = log.checkpoint or CheckpointSchedule()
    default = diagnostics.interval
    independent = log.metrics is not None or log.diagnostics is not None
    return Schedule(
        metrics=MetricsConfig(interval=interval, flush_interval_seconds=metrics.flush_interval_seconds),
        diagnostics=PeriodicDiagnosticsConfig(
            interval=default,
            resources=_choose(diagnostics, "resources", old, "resources"),
            moe_health={
                "mode": moe.mode if independent else "window",
                "enabled": _choose(moe, "enabled", old, "enable_moe_health_monitor"),
                "interval": moe.interval or (default if independent else interval),
                "offset": moe.offset,
                "ep_reduce_interval": _choose(moe, "ep_reduce_interval", old, "moe_health_ep_reduce_interval"),
            },
            sv_entropy={
                **sv.model_dump(),
                "enabled": _choose(sv, "enabled", old, "enable_sv_entropy_monitor"),
                "interval": _choose(sv, "interval", old, "sv_entropy_interval", default),
                "max_layers": _choose(sv, "max_layers", old, "sv_entropy_max_layers"),
            },
            weight_norm={**norm.model_dump(), "interval": norm.interval or default},
        ),
        checkpoint=CheckpointSchedule(
            enabled=_choose(save, "enabled", log, "save_weights"),
            interval=_choose(save, "interval", train, "ckpt_interval"),
            save_first=_choose(save, "save_first", train, "enable_first_step_checkpoint"),
            save_last=save.save_last,
            keep_latest_k=_choose(save, "keep_latest_k", train, "keep_latest_k"),
        ),
    )


def validate_model_schedule(model, train) -> None:
    """Validate only the independent dispatcher, before building distributed model parts."""
    log = getattr(train, "logging", None)
    if getattr(log, "metrics", None) is None and getattr(log, "diagnostics", None) is None:
        return

    probes = resolve_schedule(train).diagnostics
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


def apply_schedule(train):
    """Expose the resolved values to legacy consumers without changing explicit recipe inputs."""
    plan = resolve_schedule(train)
    save = plan.checkpoint
    probes = plan.diagnostics
    object.__setattr__(train, "log_interval", plan.metrics.interval)
    object.__setattr__(train, "ckpt_interval", save.interval)
    object.__setattr__(train, "enable_first_step_checkpoint", save.save_first)
    object.__setattr__(train, "keep_latest_k", save.keep_latest_k)
    object.__setattr__(train.logging, "save_weights", save.enabled)
    object.__setattr__(train.logging, "resources", probes.resources)
    object.__setattr__(train.diagnostics, "resources", probes.resources)
    object.__setattr__(train.diagnostics, "enable_moe_health_monitor", probes.moe_health.enabled)
    object.__setattr__(train.diagnostics, "moe_health_ep_reduce_interval", probes.moe_health.ep_reduce_interval)
    object.__setattr__(train.diagnostics, "enable_sv_entropy_monitor", probes.sv_entropy.enabled)
    object.__setattr__(train.diagnostics, "sv_entropy_interval", probes.sv_entropy.interval)
    object.__setattr__(train.diagnostics, "sv_entropy_max_layers", probes.sv_entropy.max_layers)


def _merge(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, BaseModel):
            value = value.model_dump(exclude_unset=True)
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = _merge(result[key], value)
        result[key] = value
    return result


def preset(name, overrides):
    policies = {
        "smoke": (1, 0, 0, 0, 0, 0, 0),
        "debug": (1, 5, 10, 20, 5, 1, 0),
        "research": (1, 50, 100, 100, 50, 5, 500),
        "production": (5, 100, 500, 500, 200, 10, 2000),
    }
    if name not in policies:
        raise ValueError(f"unknown logging preset {name!r}")
    metrics, local, ep, sv, norm, resources, save = policies[name]
    base = {"metrics": {"interval": metrics}, "checkpoint": {"enabled": bool(save)}}
    if save:
        base["checkpoint"]["interval"] = save
    if local:
        base["diagnostics"] = {
            "interval": local,
            "moe_health": {"enabled": True, "ep_reduce_interval": ep},
            "sv_entropy": {"enabled": True, "interval": sv, "asynchronous": True},
            "weight_norm": {"enabled": True, "interval": norm},
            "resources": {"enabled": True, "interval_seconds": resources},
        }
        base["trackio"] = {"enabled": True}
    return _merge(base, overrides)
