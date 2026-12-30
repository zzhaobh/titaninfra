"""Typed optimizer choices for ordinary training and RL."""

import math
import re
from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_serializer, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config._decoder import DistMuonLayout

DistMuonBackend = Literal["titaninfra", "torchtitan"]

_MUON_REQUIRED_FIELDS = (
    "muon_lr",
    "muon_momentum",
    "muon_nesterov",
    "muon_ns_steps",
    "muon_weight_decay",
    "muon_min_ndim_size",
    "muon_scale_factor",
    "muon_ns_dtype",
    "muon_gather_mode",
    "muon_include_router",
)


class _AdamGroups(ConfigModel):
    """AdamW groups, including the non-Muon parameters of a matrix optimizer."""

    lr: float = Field(..., strict=True, gt=0, description="Base learning rate for AdamW groups.")
    beta1: float = Field(..., ge=0, lt=1, description="Adam decay rate for the first moment.")
    beta2: float = Field(..., ge=0, lt=1, description="Adam decay rate for the second moment.")
    eps: float = Field(..., gt=0, description="Adam denominator constant for numerical stability.")
    weight_decay: float = Field(..., ge=0, description="Decoupled weight decay for AdamW groups.")
    implementation: Literal["fused", "foreach", "for-loop", "fused_opt_states_bf16"] = Field(
        default="fused",
        description=(
            "AdamW implementation. The fused implementation supports both moment policies. "
            "foreach and for-loop require state_dtype='fp32'. fused_opt_states_bf16 requires state_dtype='bf16'."
        ),
    )
    state_dtype: Literal["fp32", "bf16"] = Field(
        ...,
        description=(
            "AdamW moment policy. fp32 follows the parameter dtype. bf16 stores both moments in BF16 with FP32 "
            "master weights for fused TorchTitan AdamW groups, including those in DistMuon. MuonAdamW requires fp32. "
            "Newton-Schulz precision is independent."
        ),
    )
    layer_lr_overrides: dict[str, float] | None = Field(
        default=None,
        description=(
            "Ordered Python regular expressions and nonnegative multipliers for scheduled group learning rates. "
            "The first search match wins. Zero gives the matching group a zero rate."
        ),
    )

    @field_validator("layer_lr_overrides", mode="before")
    @classmethod
    def _validate_layer_lr_overrides(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        for pattern, multiplier in value.items():
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError("layer_lr_overrides requires nonempty parameter patterns")
            try:
                re.compile(pattern)
            except (re.error, OverflowError) as exc:
                raise ValueError(f"invalid layer_lr_overrides pattern {pattern!r}: {exc}") from exc
            if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier < 0:
                raise ValueError("layer_lr_overrides multipliers must be finite nonnegative numbers")
        return value

    @model_validator(mode="after")
    def _validate_adam_moments(self) -> Self:
        fused = self.implementation in ("fused", "fused_opt_states_bf16")
        if isinstance(self, AdamWConfig) and self.adamw_moment_cpu_offload_fraction and not fused:
            raise ValueError(
                "adamw_moment_cpu_offload_fraction requires fused Grain AdamW on CUDA, "
                f"got implementation={self.implementation!r}"
            )
        if self.state_dtype == "bf16":
            if isinstance(self, MuonAdamWConfig):
                raise ValueError("MuonAdamW uses native AdamW and requires state_dtype='fp32'")
            if not fused:
                raise ValueError(
                    "state_dtype='bf16' requires implementation='fused' or 'fused_opt_states_bf16', "
                    f"got {self.implementation!r}"
                )
        elif self.implementation == "fused_opt_states_bf16":
            raise ValueError(
                f"implementation='fused_opt_states_bf16' requires state_dtype='bf16', got {self.state_dtype!r}"
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info):
        def selected(key: str) -> bool:
            return (info.include is None or key in info.include) and not (info.exclude and key in info.exclude)

        values = handler(self)
        if isinstance(self, DistMuonConfig) and info.exclude_defaults:
            # The original data-dependent defaults stayed in declaration order, before
            # Mini's explicit settings were appended. Preserve those compact JSON bytes.
            for key, value in (
                ("muon_scale_factor", self.muon_scale_factor),
                ("muon_include_router", self.muon_include_router),
            ):
                if selected(key) and (not info.exclude_unset or key in self.model_fields_set):
                    values[key] = value
            values = {key: values[key] for key in type(self).model_fields if key in values}
        if isinstance(self, DistMuonConfig) and not self.has_matrix_threshold:
            # K3 selects matrices by name. A full dump must not request Mini's selection controls.
            values.pop("muon_min_ndim_size", None)
            values.pop("muon_gather_mode", None)
        elif isinstance(self, _MuonGroups) and info.exclude_defaults:
            # Even values equal to the defaults are mandatory recipe inputs.
            for key in _MUON_REQUIRED_FIELDS:
                if selected(key):
                    values[key] = vars(self)[key]
        if isinstance(self, DistMuonConfig):
            # Missing backend on a saved named-matrix recipe identifies historical
            # TorchTitan math. Sparse exports must carry the new backend too.
            if selected("dist_muon_ns_backend"):
                if info.exclude_defaults or info.exclude_unset:
                    values.pop("dist_muon_ns_backend", None)
                values["dist_muon_ns_backend"] = self.dist_muon_ns_backend
            if self.has_matrix_threshold:
                for key in ("muon_gather_mode", "muon_include_router"):
                    if key not in self.model_fields_set:
                        values.pop(key, None)
        if selected("name"):
            values["name"] = self.name
        return values


class AdamWConfig(_AdamGroups):
    """Use AdamW for every trainable parameter with fused updates by default."""

    name: Literal["AdamW"] = Field(default="AdamW", description="Optimizer tag for AdamW.")
    adamw_moment_cpu_offload_fraction: float = Field(
        default=0.0,
        strict=True,
        ge=0,
        le=1,
        exclude_if=lambda value: value == 0,
        description=(
            "Fraction of local AdamW moment bytes to place in pinned CPU memory, rounded up to whole parameters. "
            "Zero disables it. Requires fused Grain AdamW on contiguous CUDA parameters and model.cpu_offload=False."
        ),
    )


class _MuonGroups(_AdamGroups):
    """Matrix updates with a separate AdamW learning rate and decay for the remaining groups."""

    muon_lr: float = Field(default=0.02, strict=True, gt=0, description="Base learning rate for Muon matrix groups.")
    muon_momentum: float = Field(default=0.95, ge=0, lt=1, description="Exponential decay factor for Muon momentum.")
    muon_nesterov: bool = Field(default=True, description="Use Nesterov momentum for Muon.")
    muon_ns_steps: int = Field(default=5, ge=1, le=20, description="Number of Newton-Schulz iterations.")
    muon_weight_decay: float = Field(default=0.0, ge=0, description="Decoupled weight decay for Muon matrix groups.")
    muon_min_ndim_size: int = Field(
        default=4096,
        ge=1,
        description="Minimum elements per MuonAdamW tensor. Mini and Kimi-VL DistMuon require 4096. Omit for K3.",
    )
    muon_ns_dtype: Literal["bf16", "fp32"] = Field(
        default="bf16", description="Newton-Schulz compute precision. K3 DistMuon requires bf16."
    )
    muon_gather_mode: bool = Field(
        default=False,
        description=(
            "Gather sharded 2D MuonAdamW matrices before Newton-Schulz. "
            "When enabled, each local expert projection must be complete. False uses BlockMuon. "
            "Mini and Kimi-VL DistMuon use True for whole logical matrices by default. Omit for K3."
        ),
    )
    muon_ns_inductor_deterministic: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Pin the Inductor deterministic option for MuonAdamW or compiled Mini DistMuon kernels. "
            "Omission preserves the historical compiler behavior and checkpoint identity."
        ),
    )

    def _require_muon_settings(self) -> None:
        required = _MUON_REQUIRED_FIELDS
        if isinstance(self, DistMuonConfig):
            required = tuple(field for field in required if field not in ("muon_gather_mode", "muon_include_router"))
        missing = [field for field in required if field not in self.model_fields_set]
        if missing:
            optimizer = "DistMuon with muon_min_ndim_size" if isinstance(self, DistMuonConfig) else "MuonAdamW"
            raise ValueError(f"{optimizer} requires explicit Muon settings: {', '.join(missing)}")


class MuonAdamWConfig(_MuonGroups):
    """Select matrices by size and use native AdamW for the remaining parameters."""

    name: Literal["MuonAdamW"] = Field(default="MuonAdamW", description="Optimizer tag for Muon with native AdamW.")
    muon_scale_factor: float = Field(
        default=1.0, gt=0, description="Multiply the Muon update by this factor times sqrt(max(m, n))."
    )
    muon_include_router: bool = Field(default=False, description="Use Muon for eligible MoE router gates.")
    muon_qk_clip_tau: float | None = Field(
        default=None,
        gt=0,
        strict=True,
        description=(
            "Optional threshold on the per-head product of query and key weight norms divided by the square root "
            "of the head width. Requires supported trainable Q/K projections. Omit for Kimi K2.7 and DeepSeek V4."
        ),
    )

    @model_validator(mode="after")
    def _validate_muon(self) -> Self:
        self._require_muon_settings()
        return self


class DistMuonConfig(_MuonGroups):
    """Prefer this optimizer for new distributed Muon runs on supported Kimi and Mini layouts.

    FlexShard assigns whole logical matrices to Newton-Schulz updates.
    Resume an existing run with the optimizer and layout saved in its checkpoint.
    """

    name: Literal["DistMuon"] = Field(default="DistMuon", description="Optimizer tag for distributed Muon.")
    dist_muon_compile_ns: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Omit or set False for eager Newton-Schulz. True requests compiled TitanInfra kernels on Mini EP4. "
            "Mini EP8, Kimi-VL, K3, V4 and the TorchTitan reference require eager BF16."
        ),
    )
    dist_muon_ns_backend: DistMuonBackend | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "TitanInfra uses 8+2 Newton-Schulz for V4 hybrid. The TorchTitan reference is available on "
            "Mini and K3 with eager BF16. Resume with the saved backend."
        ),
    )
    muon_scale_factor: float = Field(
        default=0.2,
        gt=0,
        description="The V4 hybrid layout fixes this at 0.18. Mini and Kimi-VL require an explicit 0.2.",
    )
    muon_include_router: bool = Field(
        default=True,
        description="K3 and V4 use Muon for routers. Mini and Kimi-VL use AdamW. Omit for the layout default.",
    )
    max_nccl_ctas_for_comms: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=2**31 - 1,
        exclude_if=lambda value: value is None,
        description=(
            "Maximum NCCL thread blocks for DistMuon matrix transfers. Zero disables the cap. "
            "Omission preserves the K3 cap of eight and leaves Mini and Kimi-VL uncapped."
        ),
    )

    @property
    def has_matrix_threshold(self) -> bool:
        """Preserve the difference between a supplied threshold and a named-matrix recipe."""
        return "muon_min_ndim_size" in self.model_fields_set

    def _for_layout(self, layout: DistMuonLayout) -> Self:
        """Bind V4 defaults only after verifying the decoder's projection inventory."""
        if layout != "v4_hybrid" or self.has_matrix_threshold:
            return self
        # ConfigModel revalidates only supplied fields, preserving explicit rates
        # and rejecting conflicting K3 defaults from an unpaired full export.
        try:
            return self.model_copy(update={"muon_min_ndim_size": 1})
        except ValueError as exc:
            raise ValueError(
                "V4 hybrid DistMuon requires muon_min_ndim_size=1. Set it explicitly before exporting "
                f"an unpaired TrainConfig and check the conflicting Muon settings. {exc}"
            ) from exc

    @field_validator("dist_muon_ns_backend")
    @classmethod
    def _backend(cls, value: DistMuonBackend | None) -> DistMuonBackend:
        return value or "titaninfra"

    @model_validator(mode="after")
    def _validate_dist_muon(self) -> Self:
        if self.dist_muon_ns_backend == "torchtitan" and (
            self.dist_muon_compile_ns or self.muon_ns_dtype != "bf16" or self.muon_ns_inductor_deterministic is not None
        ):
            raise ValueError("the torchtitan DistMuon reference requires eager BF16 Newton-Schulz")
        if not self.dist_muon_compile_ns and self.muon_ns_inductor_deterministic is not None:
            raise ValueError("muon_ns_inductor_deterministic requires compiled Mini DistMuon")

        # These are disjoint sets of valid optimizer inputs. Only the paired
        # model can select an adapter and admit the requested matrix policy.
        if self.has_matrix_threshold and self.muon_min_ndim_size == 1:
            # Grain's named matrices include small mHC maps and positional biases.
            # The paired decoder must also prove the exact V4 projection structure.
            for name, value in (
                ("muon_gather_mode", True),
                ("muon_include_router", True),
                ("muon_nesterov", True),
                ("muon_ns_dtype", "bf16"),
                ("muon_scale_factor", 0.18),
                ("muon_ns_steps", 10),
            ):
                if name in self.model_fields_set and getattr(self, name) != value:
                    raise ValueError(f"V4 hybrid DistMuon requires {name}={value!r}")
                object.__setattr__(self, name, value)
            if "muon_lr" not in self.model_fields_set:
                object.__setattr__(self, "muon_lr", self.lr)
            if "muon_weight_decay" not in self.model_fields_set:
                object.__setattr__(self, "muon_weight_decay", self.weight_decay)
            if self.dist_muon_ns_backend != "titaninfra" or self.dist_muon_compile_ns or self.max_nccl_ctas_for_comms:
                raise ValueError("V4 hybrid DistMuon requires uncapped TitanInfra eager BF16 NS")
            return self
        if not self.has_matrix_threshold:
            if "muon_gather_mode" in self.model_fields_set:
                raise ValueError(
                    "K3 DistMuon selects named matrices with FlexShard. Omit muon_gather_mode and muon_min_ndim_size."
                )
            if self.muon_scale_factor != 0.2 or self.muon_ns_dtype != "bf16" or not self.muon_include_router:
                raise ValueError(
                    "K3 DistMuon fixes muon_scale_factor=0.2, muon_ns_dtype='bf16' and muon_include_router=True"
                )
            return self

        self._require_muon_settings()
        if (
            self.muon_scale_factor != 0.2
            or ("muon_gather_mode" in self.model_fields_set and not self.muon_gather_mode)
            or ("muon_include_router" in self.model_fields_set and self.muon_include_router)
            or self.muon_min_ndim_size != 4096
        ):
            raise ValueError("Mini/Kimi-VL DistMuon need full matrices, scale 0.2, threshold 4096 and AdamW routers")
        # Both threshold-based adapters use the same roles. A train-only
        # checkpoint header needs the effective values before receiving a model.
        if "muon_gather_mode" not in self.model_fields_set:
            object.__setattr__(self, "muon_gather_mode", True)
        if "muon_include_router" not in self.model_fields_set:
            object.__setattr__(self, "muon_include_router", False)
        return self
