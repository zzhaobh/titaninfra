"""Read optimizer and scheduler inputs from verified flat training manifests."""

from collections.abc import Mapping
from typing import Any

from titaninfra.config.optimizer import _MUON_REQUIRED_FIELDS, MuonAdamWConfig

# Fixed historical keys only. Adding a field to a current recipe must never
# make the same spelling valid in an older manifest.
_OPTIMIZER_FIELDS = (
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "layer_lr_overrides",
    "adamw_moment_cpu_offload_fraction",
    *_MUON_REQUIRED_FIELDS,
    "muon_qk_clip_tau",
    "muon_ns_inductor_deterministic",
    "dist_muon_compile_ns",
    "dist_muon_ns_backend",
    "max_nccl_ctas_for_comms",
)
_SCHEDULER_FIELDS = ("warmup_steps", "warmup_ratio", "min_lr_ratio", "decay_ratio")


def _discard_exact(data: dict[str, Any], key: str, default: Any) -> None:
    # Reject near matches such as True for 1 or 5.0 for an integer step count.
    if key in data and type(data[key]) is type(default) and data[key] == default:
        del data[key]


def _migrate_inactive_defaults(data: dict[str, Any]) -> None:
    name = data["optimizer_name"]
    if name == "AdamW" and all(key in data for key in _MUON_REQUIRED_FIELDS):
        # The two-step action SFT archive copied the AdamW rate into its
        # unused matrix settings, both before and after its Grain restart.
        if (
            data.get("data_loading") == "streaming"
            and data.get("lr") == data.get("muon_lr") == 5e-6
            and data.get("seq_len") == 2048
            and data.get("global_batch_size") == 8
            and data.get("local_batch_size") == 1
            and data.get("steps") == 2
            and data.get("warmup_steps") == 0
            and data.get("grain_budget_policy") == "cumulative"
            and data.get("grain_end_policy") == "infinite"
            and data.get("optimizer_state_dtype") == "bf16"
            and data.get("freeze_params") is None
        ):
            del data["muon_lr"]
        # An incomplete block or a nondefault value goes through the normal
        # extra-field checks on the AdamW branch.
        for key in (*_MUON_REQUIRED_FIELDS, "muon_qk_clip_tau"):
            _discard_exact(data, key, MuonAdamWConfig.model_fields[key].default)
    if name in ("MuonAdamW", "DistMuon"):
        _discard_exact(data, "adamw_moment_cpu_offload_fraction", 0.0)
    if name == "MuonAdamW":
        for key in ("dist_muon_compile_ns", "dist_muon_ns_backend", "max_nccl_ctas_for_comms"):
            _discard_exact(data, key, None)
    if name == "DistMuon":
        _discard_exact(data, "muon_qk_clip_tau", None)
        if data.get("dist_muon_compile_ns") is None:
            # K3 used named matrices and match_rms_adamw even when its full
            # export still recorded MuonAdamW's selection and scaling defaults.
            _discard_exact(data, "muon_scale_factor", 1.0)
            _discard_exact(data, "muon_include_router", False)
            _discard_exact(data, "muon_gather_mode", False)
            _discard_exact(data, "muon_min_ndim_size", 4096)


def migrate_optimization(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Move only saved inputs, preserving omissions and the caller's original payload."""
    data = dict(fields)
    if "optimizer" in data or "scheduler" in data:
        # Mixed layouts must fail validation even if the two copies agree.
        return data
    if "optimizer_name" in data:
        _migrate_inactive_defaults(data)
        optimizer = {"name": data.pop("optimizer_name")}
        if "optimizer_implementation" in data:
            optimizer["implementation"] = data.pop("optimizer_implementation")
        if "optimizer_state_dtype" in data:
            optimizer["state_dtype"] = data.pop("optimizer_state_dtype")
        optimizer.update({key: data.pop(key) for key in _OPTIMIZER_FIELDS if key in data})
        data["optimizer"] = optimizer
    if "lr_decay_type" in data:
        scheduler = {"name": data.pop("lr_decay_type")}
        scheduler.update({key: data.pop(key) for key in _SCHEDULER_FIELDS if key in data})
        data["scheduler"] = scheduler
    return data
