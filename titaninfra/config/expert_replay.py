"""Model topology and retention settings for MoE expert replay."""

from __future__ import annotations

from pydantic import ConfigDict, Field, model_serializer, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config._decoder import KIMI_VL_REPLAY, ReplayLayout, replay_layout


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}.")
    return value


def num_layer_visits(
    num_layers: int,
    *,
    loop_start: int | None = None,
    loop_end: int | None = None,
    loop_passes: int | None = None,
) -> int:
    """Return the number of route columns needed for one forward pass."""
    _validate_loop_bounds(num_layers, loop_start, loop_end, loop_passes)
    if loop_start is None:
        return num_layers
    assert loop_end is not None and loop_passes is not None
    return num_layers + (loop_passes - 1) * (loop_end - loop_start)


def _validate_loop_bounds(
    num_layers: int,
    loop_start: int | None,
    loop_end: int | None,
    loop_passes: int | None,
) -> None:
    _check_int("num_layers", num_layers)
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if loop_start is None and loop_end is None and loop_passes is None:
        return
    if loop_start is None or loop_end is None or loop_passes is None:
        raise ValueError(
            "loop_start, loop_end and loop_passes must be either all None or all set, "
            f"got ({loop_start}, {loop_end}, {loop_passes})."
        )
    for name, value in (("loop_start", loop_start), ("loop_end", loop_end), ("loop_passes", loop_passes)):
        _check_int(name, value)
    if not 0 < loop_start < loop_end <= num_layers:
        raise ValueError(
            f"loop bounds must satisfy 0 < loop_start < loop_end <= num_layers ({num_layers}), "
            f"got loop_start={loop_start}, loop_end={loop_end}."
        )
    if loop_passes < 2:
        raise ValueError(f"A recurrent loop needs loop_passes >= 2, got {loop_passes}.")


class ExpertReplayConfig(ConfigModel):
    """Algorithm-owned switch for MoE routed-expert capture (R3).

    A standalone client has no model context. At the RL recipe boundary,
    an omitted switch enables replay for MoE policies. Explicit False
    retains a non-replay diagnostic or a previously resolved archive.
    The standalone topology matches the
    pinned Kimi-VL-A3B non-loop model (27 hidden layers including dense layer 0
    on the wire, top-k 6, 64 logical experts); the runtime derives the vLLM
    ``--enable-return-routed-experts`` flag from this single source of truth.

    ``num_hidden_layers`` is the number of PHYSICAL decoder layers. On the wire
    and inside trainer ``routes`` tensors, the middle axis has ``num_route_layers``
    entries: equal to ``num_hidden_layers`` for non-loop models, and equal to
    ``num_layer_visits`` (physical layers plus extra loop passes over
    ``[loop_start, loop_end)``) for looped models. Each loop pass of a repeated
    physical layer therefore occupies its own distinct route slot column.

    ``record_artifacts`` gates retention of the full base64 artifact in raw
    rollout JSONL, independently of the always-on lightweight counts/digests.
    """

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(
        default=False,
        strict=True,
        description=(
            "RLConfig enables replay by default for MoE policies and resolves the model's router geometry. "
            "Set false explicitly for historical replay or a controlled non-R3 comparison. "
            "Standalone clients without a policy start disabled."
        ),
    )
    num_hidden_layers: int = Field(default=KIMI_VL_REPLAY.decoder.layers, strict=True, ge=1)
    top_k: int = Field(default=KIMI_VL_REPLAY.decoder.top_k, strict=True, ge=1)
    num_experts: int = Field(default=KIMI_VL_REPLAY.decoder.experts, strict=True, ge=1)
    record_artifacts: bool = Field(
        default=False,
        strict=True,
        description=(
            "Retain the full base64 route payload in recorded rollouts for exact R3 replay. "
            "False stores only lightweight diagnostics. True increases archive and writer costs."
        ),
    )
    loop_start: int | None = Field(default=None, strict=True, ge=1)
    loop_end: int | None = Field(default=None, strict=True, ge=2)
    loop_passes: int | None = Field(default=None, strict=True, ge=2)

    @model_serializer(mode="wrap")
    def _serialize_replay(self, handler):
        # Algorithms can cross a dict/JSON boundary before the policy is known.
        # Do not turn standalone defaults into a user opt-out or a Kimi topology
        # override on a different model. Resolved policies pin their switch.
        values = handler(self)
        if "enabled" not in self.model_fields_set:
            return {key: value for key, value in values.items() if key in self.model_fields_set}
        return values

    @model_validator(mode="after")
    def _validate_loop_topology(self) -> ExpertReplayConfig:
        if self.top_k > self.num_experts:
            raise ValueError(
                f"expert_replay.top_k={self.top_k} must not exceed expert_replay.num_experts={self.num_experts}"
            )
        if self.record_artifacts and "enabled" in self.model_fields_set and not self.enabled:
            raise ValueError("expert_replay.record_artifacts=True requires expert_replay.enabled=True")
        # The visit count also validates all loop bounds.
        _ = self.num_route_layers
        return self

    @property
    def num_route_layers(self) -> int:
        """Number of layer-visit columns in each captured route row."""
        return num_layer_visits(
            self.num_hidden_layers,
            loop_start=self.loop_start,
            loop_end=self.loop_end,
            loop_passes=self.loop_passes,
        )

    def _check_layout(self, model, layout: ReplayLayout, *, bound: bool) -> dict[str, int | None]:
        """Check supplied constraints at resolution and every pinned field at worker binding."""
        shape, loop = layout.decoder, layout.loop
        if model.moe_top_k not in (None, shape.top_k):
            raise ValueError(
                f"model.moe_top_k={model.moe_top_k} changes the replay row width. "
                f"Set model.moe_top_k={shape.top_k} or omit it to match algorithm.expert_replay.top_k."
            )
        expected = {
            "num_hidden_layers": shape.layers,
            "top_k": shape.top_k,
            "num_experts": shape.experts,
            "loop_start": loop.start if loop else None,
            "loop_end": loop.end if loop else None,
            "loop_passes": loop.passes if loop else None,
        }
        for key, value in expected.items():
            if (bound or key in self.model_fields_set) and getattr(self, key) != value:
                reason = "loop bounds" if key.startswith("loop_") else "topology"
                raise ValueError(
                    f"expert_replay {reason} for {model.name} require {key}={value}, got {getattr(self, key)}."
                )
        return expected

    def resolve_policy(self, model) -> ExpertReplayConfig:
        """Pin the verified wire layout without treating standalone defaults as user overrides."""
        if "enabled" in self.model_fields_set and not self.enabled:
            return self
        layout = replay_layout(model)
        if layout is None:
            if self.enabled or model.ep > 1 or model.is_moe_model():
                raise ValueError(
                    "algorithm.expert_replay supports only kimi_k2_7/Kimi-VL-A3B and inkling2_loop/Mini. "
                    f"No verified R3 topology for {model.name!r}"
                )
            if self.record_artifacts:
                raise ValueError("expert_replay.record_artifacts requires a supported MoE policy")
            return self
        topology = self._check_layout(model, layout, bound=False)
        if self.enabled and all(getattr(self, key) == value for key, value in topology.items()):
            return self
        return type(self).model_validate({**topology, **self.model_dump(exclude_unset=True), "enabled": True})

    def verify_binding(self, model, *, layer_count: int, routed_slots: tuple[int, ...]) -> None:
        """The transform validates each router and loop. Also check the dense prefix and both edges."""
        layout = replay_layout(model)
        if not self.enabled or layout is None:
            raise ValueError(f"No enabled and verified R3 topology for {model.name!r}")
        self._check_layout(model, layout, bound=True)
        if layer_count != self.num_hidden_layers:
            raise ValueError(f"expert_replay expected {self.num_hidden_layers} physical layers, got {layer_count}")
        expected = tuple(range(layout.first_router, self.num_route_layers))
        if routed_slots != expected:
            raise ValueError(f"expert_replay expected routed slots {expected}, got {routed_slots}")

    @classmethod
    def from_model_config(
        cls,
        model_config,
        *,
        enabled: bool = True,
        record_artifacts: bool = False,
    ) -> ExpertReplayConfig:
        """Build a topology-pinned spec from a resolved model config.

        All MoE routers must share one ``top_k`` and ``num_experts``. Physical
        layer count comes from ``len(model_config.layers)`` and loop bounds
        from ``model_config.loop`` when present.
        """
        from torchtitan.models.common.moe import TokenChoiceTopKRouter

        layers = getattr(model_config, "layers", None)
        if layers is None or len(layers) < 1:
            raise ValueError("model_config.layers must be a non-empty sequence.")
        routers = [cfg for _, cfg, _, _ in model_config.traverse(TokenChoiceTopKRouter.Config)]
        if not routers:
            raise ValueError("model_config has no TokenChoiceTopKRouter.Config MoE routers.")
        top_ks = {router.top_k for router in routers}
        expert_counts = {router.num_experts for router in routers}
        if len(top_ks) != 1 or len(expert_counts) != 1:
            raise ValueError(
                "expert replay requires uniform top_k and num_experts across MoE routers, "
                f"got top_k values {sorted(top_ks)} and expert counts {sorted(expert_counts)}."
            )
        loop = getattr(model_config, "loop", None)
        return cls(
            enabled=enabled,
            num_hidden_layers=len(layers),
            top_k=next(iter(top_ks)),
            num_experts=next(iter(expert_counts)),
            record_artifacts=record_artifacts,
            loop_start=loop.start if loop is not None else None,
            loop_end=loop.end if loop is not None else None,
            loop_passes=loop.passes if loop is not None else None,
        )
