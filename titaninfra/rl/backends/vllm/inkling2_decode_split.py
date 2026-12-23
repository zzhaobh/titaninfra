"""Opt-in native Mini decode planner control for the pinned vLLM worker."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Any

_STATE = "_titaninfra_inkling2_decode_split"
_LAYERS = 24
_KINDS = ("local", "global")


def _target_attention(worker):
    import torch
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    from titaninfra.rl.backends.vllm.inkling2_rl.model import Inkling2LoopForRL

    model = worker.model_runner.get_model()
    model_config = worker.model_config
    parallel = worker.parallel_config
    if (
        version("vllm").split("+", 1)[0] != "0.35.0"
        or type(model) is not Inkling2LoopForRL
        or model.inkling_bf16 is not True
        or model_config.dtype != torch.bfloat16
        or model_config.enforce_eager is not True
        or parallel.tensor_parallel_size != 1
        or parallel.world_size != 1
        or not str(worker.device).startswith("cuda")
        or torch.cuda.get_device_capability(worker.device) != (9, 0)
        or (model.text_config.hidden_size, model.text_config.num_hidden_layers, model.text_config.n_routed_experts)
        != (2304, _LAYERS, 128)
    ):
        raise ValueError("Single-split control requires the native vLLM 0.35.0 eager TP1 SM90 BF16 Mini target")
    layers = tuple(layer.attn for layer in model.get_language_model().model.layers)
    if (
        len(layers) != _LAYERS
        or len({id(layer) for layer in layers}) != _LAYERS
        or any(type(layer) is not Inkling2Attention or type(layer.is_local) is not bool for layer in layers)
        or {layer.is_local for layer in layers} != {True, False}
    ):
        raise ValueError("Expected all 24 distinct native target attention instances")
    return layers


def _wrap_decode_plan(original, histogram):
    def plan(md, num_tokens):
        num_decodes, num_decode_tokens, splits = original(md, num_tokens)
        if any(type(value) is not int or value < 0 for value in (num_decodes, num_decode_tokens, splits)):
            raise ValueError("Unexpected native plan tuple")
        effective = min(splits, 1)
        histogram[splits, effective] += 1
        return num_decodes, num_decode_tokens, effective

    return plan


@dataclass
class _LayerPlan:
    layer: Any
    kind: str
    histogram: Counter[tuple[int, int]] = field(default_factory=Counter)
    wrapper: Callable = field(init=False)

    def __post_init__(self):
        self.wrapper = _wrap_decode_plan(self.layer._plan_decode, self.histogram)

    def read(self, index):
        native, effective = Counter(), Counter()
        for (before, after), count in self.histogram.copy().items():
            native[str(before)] += count
            effective[str(after)] += count
        return {
            "layer": index,
            "kind": self.kind,
            "calls": sum(native.values()),
            "native_splits": dict(native),
            "effective_splits": dict(effective),
        }


def install_decode_split(worker) -> int:
    """Patch this worker's target instances once; preserve native selection and the zero fallback."""
    layers = _target_attention(worker)
    if hasattr(worker, _STATE) or any("_plan_decode" in vars(layer) for layer in layers):
        raise ValueError("Unexpected existing target planner override")
    plans = [_LayerPlan(layer, "local" if layer.is_local else "global") for layer in layers]
    try:
        for plan in plans:
            plan.layer._plan_decode = plan.wrapper
        setattr(worker, _STATE, plans)
    except BaseException:
        _clear_owned_plans(worker, plans)
        raise
    return len(plans)


def _installed_plans(worker):
    plans = getattr(worker, _STATE, None)
    if plans is None:
        raise ValueError("Target planner control is not installed")
    return plans


def _summary(plans, *, restored):
    if any(vars(plan.layer).get("_plan_decode") is not plan.wrapper for plan in plans):
        raise ValueError("Target planner override changed while installed")
    layers = [plan.read(index) for index, plan in enumerate(plans)]
    by_kind = {}
    for name in ("native_splits", "effective_splits"):
        counts = {kind: Counter() for kind in _KINDS}
        for row in layers:
            counts[row["kind"]].update(row[name])
        by_kind[f"{name}_by_kind"] = {kind: dict(values) for kind, values in counts.items()}
    return {"layers": layers, **by_kind, "restored": restored}


def read_decode_split(worker) -> dict:
    """Read the installed planners' counters without resampling, resetting or modifying them."""
    return _summary(_installed_plans(worker), restored=False)


def _clear_owned_plans(worker, plans):
    for plan in plans:
        if vars(plan.layer).get("_plan_decode") is plan.wrapper:
            del plan.layer._plan_decode
    if getattr(worker, _STATE, None) is plans:
        delattr(worker, _STATE)


def restore_decode_split(worker) -> dict:
    """Restore the owned overrides even if one planner was independently changed."""
    plans = _installed_plans(worker)
    try:
        return _summary(plans, restored=True)
    finally:
        _clear_owned_plans(worker, plans)


def worker_decode_split(worker, install: bool) -> int | dict:
    """Compatibility dispatcher for the isolated trace worker's boolean RPC."""
    if type(install) is not bool:
        raise ValueError("Expected boolean planner control")
    return install_decode_split(worker) if install else restore_decode_split(worker)


def _valid_native_histogram(hist):
    return isinstance(hist, dict) and all(
        type(key) is str
        and key.isascii()
        and key.isdecimal()
        and str(int(key)) == key
        and type(count) is int
        and count > 0
        for key, count in hist.items()
    )


def validate_split_evidence(evidence, *, restored=True, require_effective=False, require_intervention=True) -> None:
    """Validate observed splits; trace comparisons require a real intervention of each kind by default."""
    if not isinstance(evidence, dict) or evidence.get("restored") is not restored:
        raise ValueError("Missing native target planner restoration proof")
    layers = evidence.get("layers")
    if (
        not isinstance(layers, list)
        or len(layers) != _LAYERS
        or any(not isinstance(row, dict) or type(row.get("layer")) is not int for row in layers)
        or [row["layer"] for row in layers] != list(range(_LAYERS))
    ):
        raise ValueError("Missing native target planner layer coverage")
    native = {kind: Counter() for kind in _KINDS}
    effective = {kind: Counter() for kind in _KINDS}
    if {row.get("kind") for row in layers if isinstance(row.get("kind"), str)} != set(_KINDS):
        raise ValueError("Missing native target planner layer kind coverage")
    has_effective = (
        require_effective
        or not require_intervention
        or "effective_splits_by_kind" in evidence
        or any("effective_splits" in row for row in layers)
    )
    for row in layers:
        hist = row.get("native_splits")
        kind = row.get("kind")
        if (
            kind not in _KINDS
            or not _valid_native_histogram(hist)
            or type(row.get("calls")) is not int
            or row["calls"] != sum(hist.values())
            or (require_intervention and not any(int(key) > 0 for key in hist))
        ):
            raise ValueError("Missing or malformed native target planner call evidence")
        native[kind].update(hist)
        if has_effective:
            expected = Counter()
            for key, count in hist.items():
                expected[str(min(int(key), 1))] += count
            actual = row.get("effective_splits")
            if not _valid_native_histogram(actual) or actual != dict(expected):
                raise ValueError("Missing or inconsistent effective split distribution")
            effective[kind].update(actual)
    if (
        require_intervention and any(not any(int(key) > 1 for key in hist) for hist in native.values())
    ) or evidence.get("native_splits_by_kind") != {kind: dict(hist) for kind, hist in native.items()}:
        raise ValueError("Missing native multi-split intervention or inconsistent planner distribution")
    if has_effective and evidence.get("effective_splits_by_kind") != {
        kind: dict(hist) for kind, hist in effective.items()
    }:
        raise ValueError("Missing or inconsistent effective split distribution by layer kind")
