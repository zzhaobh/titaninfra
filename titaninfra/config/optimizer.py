"""Typed optimizer choices for ordinary training and RL."""

import math
import re
from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_serializer, model_validator

from titaninfra.config._base import ConfigModel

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
        if isinstance(self, DistMuonConfig) and self.dist_muon_compile_ns is None:
            # K3 selects matrices by name. A full dump must not request Mini's selection controls.
            values.pop("muon_min_ndim_size", None)
            values.pop("muon_gather_mode", None)
        elif isinstance(self, _MuonGroups) and info.exclude_defaults:
            # Even values equal to the defaults are mandatory recipe inputs.
            for key in _MUON_REQUIRED_FIELDS:
                if selected(key):
                    values[key] = vars(self)[key]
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
        description="Minimum elements per eligible MuonAdamW tensor. Mini DistMuon requires 4096. Omit for K3.",
    )
    muon_ns_dtype: Literal["bf16", "fp32"] = Field(
        default="bf16", description="Newton-Schulz compute precision. K3 DistMuon requires bf16."
    )
    muon_gather_mode: bool = Field(
        default=False,
        description=(
            "Gather sharded 2D MuonAdamW matrices before Newton-Schulz. "
            "When enabled, each local expert projection must be complete. False uses BlockMuon. "
            "Mini DistMuon requires True for whole logical matrices. Omit for K3."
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
        missing = [field for field in _MUON_REQUIRED_FIELDS if field not in self.model_fields_set]
        if missing:
            optimizer = "Mini DistMuon" if isinstance(self, DistMuonConfig) else "MuonAdamW"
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
    """Prefer this optimizer for new distributed Muon runs on supported Kimi K3 and Mini layouts.

    FlexShard assigns whole logical matrices to Newton-Schulz updates.
    Resume an existing run with the optimizer and layout saved in its checkpoint.
    """

    name: Literal["DistMuon"] = Field(default="DistMuon", description="Optimizer tag for distributed Muon.")
    dist_muon_compile_ns: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Omit for K3. For Mini text Grain SFT or GRPO choose False for eager or True for compiled Newton-Schulz. "
            "EP8 on DP 1x8 requires eager BF16. EP4 on HSDP 2x4 uses a distinct checkpoint layout."
        ),
    )
    dist_muon_ns_backend: Literal["titaninfra", "torchtitan"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Mini Newton-Schulz backend. Omission selects the TitanInfra quintic recipe. "
            "The TorchTitan reference requires eager BF16. Resume with the same backend."
        ),
    )
    # Only K3 may omit these fields. Mini checks explicit inputs in _require_muon_settings.
    muon_scale_factor: float = Field(
        default=0.2,
        gt=0,
        description="K3 uses match_rms_adamw with scale 0.2. Mini requires an explicit 0.2.",
    )
    muon_include_router: bool = Field(
        default=True,
        description="K3 updates router gates with Muon. Mini requires False to keep routers on AdamW.",
    )
    max_nccl_ctas_for_comms: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=2**31 - 1,
        exclude_if=lambda value: value is None,
        description=(
            "Maximum NCCL thread blocks for DistMuon matrix transfers. Zero disables the cap. "
            "Omission preserves the K3 cap of eight and leaves Mini uncapped."
        ),
    )

    @model_validator(mode="after")
    def _validate_dist_muon(self) -> Self:
        if self.dist_muon_compile_ns is None:
            if self.muon_scale_factor != 0.2 or self.muon_ns_dtype != "bf16" or not self.muon_include_router:
                raise ValueError(
                    "K3 DistMuon fixes muon_scale_factor=0.2, muon_ns_dtype='bf16' and muon_include_router=True"
                )
            if self.model_fields_set.intersection(("muon_gather_mode", "muon_min_ndim_size")):
                raise ValueError(
                    "K3 DistMuon selects named matrices with FlexShard. Omit muon_gather_mode and muon_min_ndim_size."
                )
            if self.dist_muon_ns_backend is not None:
                raise ValueError("dist_muon_ns_backend requires an explicit Mini dist_muon_compile_ns setting")
            if self.muon_ns_inductor_deterministic is not None:
                raise ValueError("muon_ns_inductor_deterministic requires MuonAdamW or compiled Mini DistMuon")
            return self

        if self.dist_muon_ns_backend == "torchtitan" and (
            self.dist_muon_compile_ns or self.muon_ns_dtype != "bf16" or self.muon_ns_inductor_deterministic is not None
        ):
            raise ValueError("the torchtitan DistMuon reference requires eager BF16 Newton-Schulz")
        self._require_muon_settings()
        if (
            self.muon_scale_factor != 0.2
            or not self.muon_gather_mode
            or self.muon_include_router
            or self.muon_min_ndim_size != 4096
        ):
            raise ValueError("Mini DistMuon needs full matrices, scale 0.2, threshold 4096 and AdamW routers")
        if not self.dist_muon_compile_ns and self.muon_ns_inductor_deterministic is not None:
            raise ValueError("muon_ns_inductor_deterministic requires compiled Mini DistMuon")
        return self
