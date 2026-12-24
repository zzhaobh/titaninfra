"""Move verified historical monitoring sections to the typed logging policy."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from titaninfra.config.diagnostics import BlockMetricsConfig, ProfilingConfig, RLDiagnosticsConfig
from titaninfra.config.monitoring import PeriodicDiagnosticsConfig, ResourceMonitorConfig

_PROFILE = {
    "enable_profiling": "kineto",
    "profile_memory": "memory_snapshot",
    "profile_freq": "profile_freq",
    "profile_active": "profile_active",
    "profile_warmup": "profile_warmup",
    "profile_skip_first": "profile_skip_first",
    "profile_export_dir": "profile_export_dir",
    "profile_with_stack": "profile_with_stack",
    "profile_with_flops": "profile_with_flops",
}
_PROBES = {
    "enable_sv_entropy_monitor": ("sv_entropy", "enabled"),
    "sv_entropy_interval": ("sv_entropy", "interval"),
    "sv_entropy_max_layers": ("sv_entropy", "max_layers"),
    "enable_moe_health_monitor": ("moe_health", "enabled"),
    "moe_health_ep_reduce_interval": ("moe_health", "ep_reduce_interval"),
}
_TRAIN = {*_PROBES, *_PROFILE, "block_metrics"}
# The old combined model serialized explicitly supplied defaults even
# though RL rejected every active ordinary-training probe.
_INACTIVE_RL_DEFAULTS = {
    "enable_sv_entropy_monitor": False,
    "sv_entropy_interval": 100,
    "sv_entropy_max_layers": 4,
    "enable_moe_health_monitor": False,
    "moe_health_ep_reduce_interval": 0,
    "enable_profiling": False,
    "profile_freq": 100,
    "profile_active": 2,
    "profile_warmup": 3,
    "profile_skip_first": 5,
    "profile_export_dir": "profile_traces",
    "profile_memory": False,
    "profile_with_stack": False,
    "profile_with_flops": True,
}


def _section(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a mapping for archived {name}")
    return deepcopy(dict(value))


def _merge(section: dict[str, Any], key: str, value: Any) -> None:
    if key in section and (type(section[key]) is not type(value) or section[key] != value):
        raise ValueError(f"conflicting archived monitoring values for {key}")
    section[key] = value


def _move_resources(source: dict[str, Any], probes: dict[str, Any]) -> None:
    if "resources" in source:
        resource = ResourceMonitorConfig.model_validate(source.pop("resources"))
        if "resources" in probes and ResourceMonitorConfig.model_validate(probes["resources"]) != resource:
            raise ValueError("conflicting archived monitoring values for resources")
        probes["resources"] = resource.model_dump()


def migrate_monitoring(fields: Mapping[str, Any], *, rl: Any = ...) -> dict[str, Any]:
    """Read only known old inputs. Preserve the signed source and reject conflicting owners."""
    train = dict(fields)
    logging = _section(train.get("logging", {}), "train.logging")
    legacy = _section(train.pop("diagnostics", {}), "train.diagnostics")
    for key in _TRAIN & train.keys():
        _merge(legacy, key, train.pop(key))
    probes = _section(logging.get("diagnostics", {}), "train.logging.diagnostics")
    independent = "metrics" in logging or "diagnostics" in logging
    _move_resources(logging, probes)
    _move_resources(legacy, probes)
    if "block_metrics" in legacy:
        block = legacy.pop("block_metrics")
        if isinstance(block, bool):
            block = {"enabled": block}
        _merge(probes, "block_metrics", BlockMetricsConfig.model_validate(block).model_dump())
    for key, (probe, field) in _PROBES.items():
        if key in legacy:
            values = _section(probes.get(probe, {}), probe)
            _merge(values, field, legacy.pop(key))
            probes[probe] = values
    if not independent and "moe_health" in probes:
        # Historical window counters accumulated until the scalar report.
        probes["moe_health"].update(mode="window", interval=train.get("log_interval", 10))
    if settings := {field: legacy.pop(key) for key, field in _PROFILE.items() if key in legacy}:
        if "profiling" in logging:
            raise ValueError("duplicate archived profiling policy")
        logging["profiling"] = ProfilingConfig.model_validate(settings).model_dump(exclude_unset=True)
    if legacy:
        raise ValueError(f"unsupported archived train.diagnostics fields {sorted(legacy)}")
    if rl is not ...:
        if "rl" in logging:
            raise ValueError("duplicate archived RL diagnostics policy")
        options = _section(rl, "RL diagnostics")
        _move_resources(options, probes)
        for name, default in _INACTIVE_RL_DEFAULTS.items():
            if name in options:
                value = options.pop(name)
                if type(value) is not type(default) or value != default:
                    raise ValueError(f"unsupported archived RL diagnostics setting {name}")
        if isinstance(options.get("block_metrics"), Mapping):
            block = BlockMetricsConfig.model_validate(options["block_metrics"])
            if not (block.loss and block.token_counts):
                raise ValueError("RL requires boolean block_metrics")
            options["block_metrics"] = block.enabled
        logging["rl"] = RLDiagnosticsConfig.model_validate(options).model_dump(exclude_unset=True)
    if probes:
        # Old resolved dumps predate these fields. The parent still checks
        # completeness and provenance of every inherited interval.
        if "_inherited_intervals" in logging:
            if isinstance(probes.get("moe_health"), dict):
                probes["moe_health"].setdefault("loop_drift", True)
            probes.setdefault("block_metrics", BlockMetricsConfig().model_dump())
        PeriodicDiagnosticsConfig.model_validate(probes)
        logging["diagnostics"] = probes
    if logging:
        train["logging"] = logging
    return train
