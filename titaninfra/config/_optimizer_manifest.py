"""Read optimizer and scheduler inputs from verified training manifests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from titaninfra.config.optimizer import _MUON_REQUIRED_FIELDS, MuonAdamWConfig

if TYPE_CHECKING:
    from titaninfra.config._dist_muon import ResolvedDistMuon
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


# A separate DCP marker keeps the general matrix layout disjoint from the
# historical Loop and vision layouts even when the Muon settings agree.
MATRIX_DIST_MUON_KEY = "titaninfra.dist_muon.matrix.v1"
QKV_DIST_MUON_KEY = "titaninfra.dist_muon.qkv.v1"
V4_DIST_MUON_KEY = "titaninfra.dist_muon.v4_hybrid.v1"
MLA_KDA_DIST_MUON_KEY = "titaninfra.dist_muon.mla_kda.v1"
MATRIX_DIST_MUON_KEYS = {
    "matrix": MATRIX_DIST_MUON_KEY,
    "qkv": QKV_DIST_MUON_KEY,
    "v4_hybrid": V4_DIST_MUON_KEY,
    "mla_kda": MLA_KDA_DIST_MUON_KEY,
}


def matrix_dist_muon_recipe(
    train: TrainConfig, resolved: ResolvedDistMuon, model: ModelConfig | None = None
) -> dict[str, object]:
    """The physical group digest is checked separately against the bound optimizer."""
    from titaninfra.config._dist_muon import muon_recipe

    optimizer = train.optimizer
    if not train.uses_grain or optimizer.name != "DistMuon" or resolved.layout not in MATRIX_DIST_MUON_KEYS:
        raise ValueError("Matrix DistMuon recovery requires its resolved Grain layout.")
    muon = muon_recipe(train, resolved=resolved)
    recipe: dict[str, object] = {
        "layout": resolved.layout,
        "compile_ns": resolved.compile_ns,
        "ns_backend": resolved.ns_backend,
        "implementation": optimizer.implementation,
        "muon": muon,
    }
    if resolved.layout == "mla_kda":
        if (
            optimizer.has_matrix_threshold
            or resolved.compile_ns
            or resolved.ns_backend != optimizer.dist_muon_ns_backend
        ):
            raise ValueError("MLA/KDA recovery requires the resolved eager named-matrix optimizer")
        # Selection uses the named head and expert layouts, never a matrix size cutoff.
        muon.pop("muon_min_ndim_size")
        recipe["adjust_lr_fn"] = "match_rms_adamw"
    elif resolved.layout == "v4_hybrid":
        from titaninfra.config._decoder import v4_matrix_layout

        shape = v4_matrix_layout(model) if model is not None else None
        if shape is None:
            raise ValueError("V4 hybrid DistMuon recovery requires the released hash routing layout.")
        recipe.update(ns_schedule="hybrid-8+2", momentum_rule="raw-sum", hash_routes=shape.hash_routes())
    return recipe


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
            # The historical builder selected K3 when the compile flag was absent.
            if data.get("dist_muon_ns_backend") is None:
                data["dist_muon_ns_backend"] = "torchtitan"
            # K3 used named matrices and match_rms_adamw even when its full
            # export still recorded MuonAdamW's selection and scaling defaults.
            _discard_exact(data, "muon_scale_factor", 1.0)
            _discard_exact(data, "muon_include_router", False)
            _discard_exact(data, "muon_gather_mode", False)
            _discard_exact(data, "muon_min_ndim_size", 4096)
            if "muon_min_ndim_size" in data or "muon_gather_mode" in data:
                raise _invalid_saved_optimizer("invalid saved K3 muon_min_ndim_size or muon_gather_mode")
        else:
            # Legacy full-matrix records had to declare both roles explicitly.
            # Do not repair an incomplete archive with today's defaults.
            _require_saved_matrix_settings(data, data.get("freeze_params"))


def _require_saved_matrix_settings(settings: Mapping[str, Any], frozen: object) -> None:
    missing = [key for key in _MUON_REQUIRED_FIELDS if key not in settings]
    if missing:
        raise _invalid_saved_optimizer(f"Mini DistMuon requires explicit Muon settings: {', '.join(missing)}")

    # These flat or backend-less archives predate the general matrix
    # layout. They never described an unfrozen text decoder.
    if frozen not in (["vision_encoder"], ("vision_encoder",)):
        raise _invalid_saved_optimizer("legacy full-matrix DistMuon requires freeze_params=['vision_encoder']")


def _invalid_saved_optimizer(message: str) -> ValidationError:
    return ValidationError.from_exception_data(
        "TrainConfig",
        [
            {
                "type": "value_error",
                "loc": ("optimizer", "DistMuon"),
                "input": None,
                "ctx": {"error": ValueError(message)},
            }
        ],
    )


def migrate_optimization(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Move only saved inputs, preserving omissions and the caller's original payload."""
    data = dict(fields)
    if "optimizer" in data or "scheduler" in data:
        # Mixed layouts must fail validation even if the two copies agree.
        opt = data.get("optimizer")
        if (
            isinstance(opt, Mapping) and opt.get("name") == "DistMuon"
            and data.get("data_loading", "streaming") == "streaming"
            and "muon_min_ndim_size" not in opt
        ):
            # The hybrid schedule always seals its threshold. Missing it
            # cannot turn a partial hybrid export into a named K3 recipe.
            if "muon_gather_mode" in opt or opt.get("muon_scale_factor") == 0.18:
                raise _invalid_saved_optimizer("missing saved Grain DistMuon matrix selection")
            # Named Grain recipes always recorded their backend, including
            # TorchTitan. Only preload predates this field on the K3 path.
            if opt.get("dist_muon_ns_backend") is None and opt.get("dist_muon_compile_ns") is None:
                raise _invalid_saved_optimizer("missing saved Grain DistMuon named-matrix backend")
        if isinstance(opt, Mapping) and opt.get("name") == "DistMuon" and opt.get("dist_muon_ns_backend") is None:
            if opt.get("dist_muon_compile_ns") is None:
                if "muon_min_ndim_size" in opt or "muon_gather_mode" in opt:
                    raise _invalid_saved_optimizer(
                        "ambiguous legacy DistMuon manifest with a threshold but no backend or compile mode"
                    )
                data["optimizer"] = {**opt, "dist_muon_ns_backend": "torchtitan"}
            else:
                _require_saved_matrix_settings(opt, data.get("freeze_params"))
        return data
    if "optimizer_name" in data:
        if (
            data["optimizer_name"] == "DistMuon" and data.get("dist_muon_compile_ns") is None
            and data.get("data_loading", "streaming") == "streaming"
        ):
            raise _invalid_saved_optimizer("legacy named-matrix DistMuon requires full_preload")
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
