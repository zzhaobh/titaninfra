"""Contract tests for the R3 expert-replay training engine integration (Task 4).

Expected production surface:

* ``titaninfra.rl.expert_replay.engine.ExpertReplayEngineMixin`` — the
  base-agnostic delegation logic (locally testable with a fake superclass).
  Its synchronous ``_non_pp_forward_backward_microbatch`` override (matching
  the real upstream parent signature, which is a plain ``def`` — NOT async)
  pops the ``routed_experts`` container out of ``model_kwargs`` before the
  model forward, moves the packed routes to the input device, activates
  exactly one ``ReplayState`` around a single parent delegation, asserts
  every expected MoE layer consumed its recorded column on success, and
  always resets the replay context (normal return or exception). Tuple/MTP
  microbatch inputs, MTP model configs, a missing ``routed_experts`` kwarg
  and a wrong container type all fail loudly — native fallback is forbidden.
  The mixin also owns the bounded per-step counters (total route rows, packed
  padding rows, consumed layer forwards and ONE SHA-256 digest over the
  canonical packed route bytes, computed on CPU before the device move) that
  ``drain_expert_replay_metrics`` returns and resets for the trainer service.
* ``titaninfra.rl.expert_replay.engine.ExpertReplayTrainingEngine`` — the
  mixin composed with ``titaninfra.engine.train_step.TrainingEngine``
  (defined only where torchtitan is installed; on this CPU host the base is
  absent and only the mixin tests run — same documented boundary as Task 2/3).
* ``titaninfra.rl.services.trainer`` — when ``algorithm.expert_replay.enabled``
  the real engine factory applies ``apply_expert_replay_transform`` to the
  resolved model spec BEFORE model construction, selects
  ``ExpertReplayTrainingEngine`` as the base of the existing explicit-freeze
  subclass, and passes the returned expected-layer tuple to the engine; the
  disabled path keeps the legacy engine/Batcher/kwargs untouched. Each
  committed step merges the engine drain into the manifest under
  ``expert_replay/*`` with a sample count read from the real upstream
  ``train_batch/num_training_samples`` batch metric (never fabricated);
  engines without the drain seam (disabled replay) add no keys at all.
* ``titaninfra.rl.diagnostics.rollouts.rollout_json_records`` — records carry the
  base64-encoded artifact bytes under ``routed_experts`` only when
  ``record_artifacts=True``; the default adds no field and never emits the
  raw array. ``titaninfra.rl.trainer`` threads
  ``config.algorithm.expert_replay.record_artifacts`` into the training
  writer. Frozen evaluation pairs samples without encoding route payloads.

Scope limits (deliberate): the fake superclass proves orchestration and
cleanup contracts only; real GPU numerics of the replayed forward/backward
stay on the GPU dev node
(``tests/rl/test_expert_replay_router.py`` owns the router numerics).
"""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.expert_replay import decode_routed_experts
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.engine import ExpertReplayEngineMixin
from titaninfra.rl.expert_replay.state import (
    ReplayState,
    current_replay_state,
)
from titaninfra.rl.services.trainer import RLTrainerService
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Turn,
)

_LAYERS = 27
_TOP_K = 6
_NUM_EXPERTS = 64
_MOE_LAYER_INDICES = tuple(range(1, 27))
_EXPECTED_LAYERS = (1, 2, 3)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


def _routes(num_tokens: int, *, num_real: int | None = None) -> torch.Tensor:
    """Legal packed routes: real expert ids on the leading rows, -1 padding."""
    generator = torch.Generator().manual_seed(7)
    routes = torch.randint(0, _NUM_EXPERTS, (num_tokens, _LAYERS, _TOP_K), generator=generator, dtype=torch.int16)
    if num_real is not None:
        routes[num_real:] = -1
    return routes


@pytest.mark.parametrize("case", ["native", "replay", "missing", "invalid", "unconsumed", "exception"])
def test_old_policy_replay_scope(case):
    pytest.importorskip("torchtitan")
    from contextlib import nullcontext

    from torchtitan.components.loss import ChunkedLossWrapper

    from titaninfra.rl.services.old_policy import OldPolicyMixin

    inputs = torch.ones(4, 3)
    routes = _routes(4)
    kwargs = {}
    if case not in ("missing", "native"):
        kwargs["routed_experts"] = routes if case == "invalid" else RoutedExpertsReplayInput(routes)

    def model(x):
        state = current_replay_state()
        if case == "native":
            assert state is None
        else:
            assert state.expected_layer_indices == _EXPECTED_LAYERS
            assert torch.equal(state.routes, routes)
            if case == "exception":
                raise RuntimeError("model failed")
            if case != "unconsumed":
                for index in _EXPECTED_LAYERS:
                    state.mark_consumed(index)
        return x

    class Engine(OldPolicyMixin):
        device = "cpu"
        parallelism_context = SimpleNamespace(activate_spmd=nullcontext)
        model_parts = [model]
        ntokens_seen = 0
        _forward_backward_num_flops = 0

        def _preprocess_microbatch_groups(self, groups, *, global_routing_token_counts):
            return [(inputs, torch.arange(4), kwargs, {})]

    engine = Engine()
    if case != "native":
        engine._expert_replay_expected_layers = _EXPECTED_LAYERS
    engine.loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2))
    engine.loss_fn.set_lm_head(torch.nn.Linear(3, 5))
    original = engine.loss_fn.loss_fn
    errors = {
        "missing": (RuntimeError, "routed_experts"),
        "invalid": (TypeError, "RoutedExpertsReplayInput"),
        "unconsumed": (RuntimeError, "closure violated"),
        "exception": (RuntimeError, "model failed"),
    }
    mb = SimpleNamespace(loss_mask=torch.ones(4, dtype=torch.bool))
    with pytest.raises(errors[case][0], match=errors[case][1]) if case in errors else nullcontext():
        scores = engine.forward_old_logprobs(microbatch_groups=[[mb]], global_routing_token_counts=torch.tensor([4]))
        assert scores[0][0].shape == (4,)
    assert current_replay_state() is None
    assert engine.loss_fn.loss_fn is original


@pytest.mark.parametrize("real", [0, 2, 4])
def test_tis_old_policy_honors_route_monitoring(monkeypatch, real):
    pytest.importorskip("torchtitan")
    from contextlib import nullcontext

    from torchtitan.components.loss import ChunkedLossWrapper

    from tests.rl.test_expert_replay_router import _build_replay_pair
    from titaninfra.rl.services import old_policy

    native, replay, _ = _build_replay_pair()
    slot = replay.replay_layer_index
    packed = torch.full((4, slot + 1, replay.top_k), -1, dtype=torch.int16)
    packed[:real, slot] = torch.arange(replay.top_k).flip(0)
    padding = torch.tensor([False, True, False, False])
    scores = torch.arange(replay.num_experts, dtype=torch.float32).repeat(4, 1)
    expected = native._select_experts(scores, padding_mask_T=padding)
    recorded = (torch.arange(4) < real) & ~padding
    expected[recorded] = packed[recorded, slot].long()

    def model(x):
        state = current_replay_state()
        chosen = replay._select_experts(scores, padding_mask_T=padding)
        assert torch.equal(chosen, expected)
        if engine.compare_native_routes:
            assert state.native_route_rows == int(recorded.sum())
        else:
            assert state._native_route_stats is None
        return x + chosen[:, :3].float() / replay.num_experts

    class Engine(old_policy.OldPolicyMixin):
        device = "cpu"
        parallelism_context = SimpleNamespace(activate_spmd=nullcontext)
        model_parts = [model]
        ntokens_seen = 0
        _forward_backward_num_flops = 0
        _expert_replay_expected_layers = (slot,)

        def _preprocess_microbatch_groups(self, groups, *, global_routing_token_counts):
            kwargs = {"routed_experts": RoutedExpertsReplayInput(packed)}
            return [(torch.ones(4, 3), torch.arange(4), kwargs, {})]

    engine = Engine()
    engine.loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2))
    engine.loss_fn.set_lm_head(torch.nn.Linear(3, 5))
    original = engine.loss_fn.loss_fn
    mask = torch.tensor([False, False, True, False])
    mb = SimpleNamespace(loss_mask=mask.clone())

    def score(compare):
        engine.compare_native_routes = compare
        return engine.forward_old_logprobs(microbatch_groups=[[mb]], global_routing_token_counts=torch.tensor([4]))[0][0]

    def unexpected(*args, **kwargs):
        pytest.fail("optional TIS native route comparison ran")

    audited = score(True)
    monkeypatch.setattr(ReplayState, "note_native_route_rows", unexpected)
    assert torch.equal(score(False), audited)
    assert torch.equal(mb.loss_mask, mask)

    def nonfinite(logits, labels, **kwargs):
        values = torch.zeros_like(labels, dtype=torch.float32)
        values[labels == 0] = torch.nan  # Even a masked-out position must be finite.
        return values

    monkeypatch.setattr(old_policy, "compute_logprobs", nonfinite)
    with pytest.raises(old_policy.TrainerStateError, match="finite fp32"):
        score(False)
    assert current_replay_state() is None
    assert engine.loss_fn.loss_fn is original


def test_standalone_replay_preserves_audit_default_and_rejects_conflicting_requests():
    from titaninfra.rl.expert_replay.engine import _ReplayStepAccumulator, replay_microbatch

    inputs = torch.ones(4, 3)
    routes = RoutedExpertsReplayInput(_routes(4))
    kwargs = {"routed_experts": routes}
    counts = _ReplayStepAccumulator(compare_native_routes=False)
    with pytest.raises(ValueError, match="accumulator owns"), replay_microbatch(
        inputs, kwargs, (1,), counts, compare_native_routes=True
    ):
        pass
    with pytest.raises(TypeError, match="must be a bool"), replay_microbatch(
        inputs, kwargs, (1,), compare_native_routes=1
    ):
        pass
    assert kwargs["routed_experts"] is routes
    with replay_microbatch(inputs, kwargs, (1,)):
        state = current_replay_state()
        assert state.compare_native_routes is True
        state.mark_consumed(1)


class _RecordingReplayInput(RoutedExpertsReplayInput):
    """Container recording every ``to(device)`` request (module-level list —
    the frozen dataclass cannot carry instance recording state)."""

    seen_devices: list = []

    def to(self, device, **kwargs):  # noqa: D102 - contract tested below
        type(self).seen_devices.append(device)
        return super().to(device, **kwargs)


class _FakeBaseEngine:
    """The exact parent surface the mixin delegates to, recording everything.

    ``consumed_layers`` controls how many of the state's expected layers the
    parent "forward/loss/backward" consumes; ``raise_in_parent`` simulates a
    mid-step failure with the original exception.
    """

    def __init__(
        self,
        *,
        raise_in_parent: Exception | None = None,
        consumed_layers: int | None = None,
        parent_hook=None,
    ):
        self.model_config = SimpleNamespace(mtp_layers=None)
        self.raise_in_parent = raise_in_parent
        self.consumed_layers = consumed_layers
        self._parent_hook = parent_hook
        self.hook_states: list[ReplayState | None] = []
        self.parent_calls: list[dict] = []
        self.state_seen_in_parent: ReplayState | None = None
        self.loss = torch.tensor(3.25)

    def _non_pp_forward_backward_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs):
        self.parent_calls.append(
            {
                "inputs": inputs,
                "labels": labels,
                "model_kwargs": dict(model_kwargs),
                "loss_kwargs": loss_kwargs,
            }
        )
        if self.raise_in_parent is not None:
            raise self.raise_in_parent
        state = current_replay_state()
        self.state_seen_in_parent = state
        assert state is not None, "the replay state must be active during the parent forward/loss/backward"
        if self._parent_hook is not None:
            self.hook_states.append(current_replay_state())
            self._parent_hook(state)
        consumed = len(state.expected_layer_indices) if self.consumed_layers is None else self.consumed_layers
        for layer_index in state.expected_layer_indices[:consumed]:
            state.mark_consumed(layer_index)
        return self.loss

    def forward_backward(self, *, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        self.parent_calls.append({"forward_backward": microbatch_groups})
        return SimpleNamespace(loss=self.loss, num_flops=0, loss_metrics=[])


class _FakeReplayEngine(ExpertReplayEngineMixin, _FakeBaseEngine):
    """The mixin under test composed with the fake parent (runs locally)."""

    def __init__(self, **kwargs):
        expected = kwargs.pop("expert_replay_expected_layers", _EXPECTED_LAYERS)
        super().__init__(expert_replay_expected_layers=expected, **kwargs)


def _engine(**kwargs) -> _FakeReplayEngine:
    return _FakeReplayEngine(**kwargs)


def _inputs(device: str = "cpu") -> torch.Tensor:
    return torch.zeros(4, 3, device=device)


def _model_kwargs(container) -> dict:
    return {"routed_experts": container, "positions": torch.arange(4)}


# ---------------------------------------------------------------------------
# Engine delegation and cleanup (pure torch + fake superclass: runs locally)
# ---------------------------------------------------------------------------


def test_container_is_removed_before_the_parent_forward():
    engine = _engine()
    container = RoutedExpertsReplayInput(_routes(4, num_real=4))

    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(container), loss_kwargs={}
    )

    (call,) = engine.parent_calls
    assert "routed_experts" not in call["model_kwargs"]
    assert call["model_kwargs"]["positions"] is not None  # unrelated kwargs pass through verbatim


def test_routes_are_moved_to_the_input_device_before_forward():
    _RecordingReplayInput.seen_devices.clear()
    engine = _engine()
    container = _RecordingReplayInput(_routes(4, num_real=4))
    inputs = _inputs()

    engine._non_pp_forward_backward_microbatch(
        inputs=inputs, labels=_inputs(), model_kwargs=_model_kwargs(container), loss_kwargs={}
    )

    assert _RecordingReplayInput.seen_devices == [inputs.device]
    assert engine.state_seen_in_parent is not None
    assert engine.state_seen_in_parent.routes.device == inputs.device


def test_replay_state_is_active_during_forward_and_reset_after_return():
    seen: list[ReplayState | None] = []
    engine = _engine(parent_hook=lambda state: seen.append(current_replay_state()))

    loss = engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
    )

    assert seen == [engine.state_seen_in_parent]
    assert seen[0] is not None  # active through the parent's forward/loss/backward
    assert engine.hook_states[0] is seen[0]
    assert current_replay_state() is None  # reset after normal return
    assert loss is engine.loss  # the parent loss passes through verbatim


def test_every_expected_layer_consumes_exactly_once_and_closure_is_asserted():
    engine = _engine()
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
    )
    assert engine.state_seen_in_parent.all_layers_consumed()
    assert engine.state_seen_in_parent.consumed_layer_indices == _EXPECTED_LAYERS


def test_parent_exception_propagates_unchanged_and_resets_context():
    boom = RuntimeError("mid-step backward failure")
    engine = _engine(raise_in_parent=boom)

    with pytest.raises(RuntimeError, match="mid-step backward failure") as excinfo:
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
        )

    assert excinfo.value is boom  # the original exception, never wrapped
    assert current_replay_state() is None


def test_incomplete_consumption_fails_loud_instead_of_native_fallback():
    engine = _engine(consumed_layers=len(_EXPECTED_LAYERS) - 1)

    with pytest.raises(RuntimeError, match="did not consume") as excinfo:
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
        )

    assert "Native fallback" in str(excinfo.value)
    assert current_replay_state() is None


def test_double_consumption_inside_the_parent_propagates_and_resets():
    def double_consume(state: ReplayState) -> None:
        for layer_index in state.expected_layer_indices:
            state.mark_consumed(layer_index)
        state.mark_consumed(state.expected_layer_indices[0])  # router bug: second consumption

    engine = _engine(parent_hook=double_consume)

    with pytest.raises(RuntimeError, match="exactly once"):
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
        )
    assert current_replay_state() is None


def test_missing_routed_experts_kwarg_fails_loud():
    engine = _engine()
    with pytest.raises(RuntimeError, match="routed_experts"):
        engine._non_pp_forward_backward_microbatch(inputs=_inputs(), labels=_inputs(), model_kwargs={}, loss_kwargs={})
    assert current_replay_state() is None


def test_tuple_inputs_are_rejected_as_mtp():
    engine = _engine()
    container = RoutedExpertsReplayInput(_routes(4))
    with pytest.raises(ValueError, match="tuple/MTP"):
        engine._non_pp_forward_backward_microbatch(
            inputs=(_inputs(), _inputs()), labels=_inputs(), model_kwargs=_model_kwargs(container), loss_kwargs={}
        )
    assert "routed_experts" in _model_kwargs(container)  # untouched: rejected before the pop
    assert current_replay_state() is None


def test_wrong_container_type_is_rejected():
    engine = _engine()
    with pytest.raises(TypeError, match="RoutedExpertsReplayInput"):
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(), labels=_inputs(), model_kwargs={"routed_experts": _routes(4)}, loss_kwargs={}
        )
    assert current_replay_state() is None


def test_mtp_model_config_is_rejected_at_construction():
    class _MTPBase(_FakeBaseEngine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.model_config = SimpleNamespace(mtp_layers=[object()])

    class _MTPReplayEngine(ExpertReplayEngineMixin, _MTPBase):
        def __init__(self, **kwargs):
            super().__init__(expert_replay_expected_layers=_EXPECTED_LAYERS)

    with pytest.raises(ValueError, match="MTP"):
        _MTPReplayEngine()


def _parallelism_engine(**context_flags):
    """A replay engine whose fake parent reports the given parallelism flags."""

    class _ParallelBase(_FakeBaseEngine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.parallelism_context = SimpleNamespace(
                pp_enabled=context_flags.get("pp", False),
                cp_enabled=context_flags.get("cp", False),
            )

    class _ParallelReplayEngine(ExpertReplayEngineMixin, _ParallelBase):
        def __init__(self, **kwargs):
            super().__init__(expert_replay_expected_layers=_EXPECTED_LAYERS)

    return _ParallelReplayEngine()


def test_pp_parallelism_is_rejected_at_engine_construction():
    with pytest.raises(ValueError, match="pp=1"):
        _parallelism_engine(pp=True)


def test_cp_parallelism_is_rejected_at_engine_construction():
    with pytest.raises(ValueError, match="cp=1"):
        _parallelism_engine(cp=True)


def test_pp_cp_free_engine_constructs_normally():
    engine = _parallelism_engine()
    assert engine.drain_expert_replay_metrics() == {}


@pytest.mark.parametrize(
    "layers,match",
    [
        ((), "non-empty"),
        ([1, 2], "tuple"),
        ((1, 1), "unique"),
        ((-1,), "non-negative"),
        (("1",), "int"),
    ],
)
def test_expected_layers_are_validated_at_construction(layers, match):
    with pytest.raises(ValueError, match=match):
        _FakeReplayEngine(expert_replay_expected_layers=layers)


# ---------------------------------------------------------------------------
# Bounded observability: rows / padding / consumed layers / one SHA-256 digest
# ---------------------------------------------------------------------------


def _canonical_bytes(routes: torch.Tensor) -> bytes:
    return routes.contiguous().numpy().tobytes()


def test_drain_reports_rows_padding_consumed_layers_and_one_digest():
    engine = _engine()
    routes_a = _routes(6, num_real=4)  # 2 padding rows
    routes_b = _routes(5, num_real=1)  # 4 padding rows

    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(routes_a)), loss_kwargs={}
    )
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(routes_b)), loss_kwargs={}
    )

    expected = hashlib.sha256()
    expected.update(_canonical_bytes(routes_a))
    expected.update(_canonical_bytes(routes_b))

    drained = engine.drain_expert_replay_metrics()
    assert drained == {
        "expert_replay/num_route_rows": 11,
        "expert_replay/num_padding_rows": 6,
        "expert_replay/num_consumed_layers": 2 * len(_EXPECTED_LAYERS),
        "expert_replay/routes_sha256": expected.hexdigest(),
        # The fake parent consumes layers without transformed routers, so no
        # native-vs-replay rows were noted: counts are zero, the rate is None.
        "expert_replay/num_native_route_rows": 0,
        "expert_replay/num_route_mismatch_rows": 0,
        "expert_replay/route_mismatch_rate": None,
    }
    # Never the raw array: every value is a bounded scalar/digest string/None.
    for value in drained.values():
        assert isinstance(value, (int, float, str)) or value is None
        json.dumps(value)


def _route_note_hook(*, num_mismatch_rows: int, raise_after_note: bool = False):
    """A parent hook simulating the transformed routers: it notes ONE MoE
    layer's native-vs-replay rows on the active state (the real routers each
    note their own layer; one layer suffices for the aggregation contract)."""

    def hook(state: ReplayState) -> None:
        layer = state.expected_layer_indices[0]
        replay_TK = state.routes[:, layer, :]
        native_TK = replay_TK.to(torch.int64).clone()
        for row in range(num_mismatch_rows):
            native_TK[row] = (native_TK[row] + 31) % _NUM_EXPERTS  # a different expert SET
        state.note_native_route_rows(layer, native_TK, replay_TK)
        if raise_after_note:
            raise RuntimeError("boom after noting route rows")

    return hook


def test_drain_aggregates_route_mismatch_counts_and_derives_the_rate_from_totals():
    """Two microbatches with per-layer notes drain as TOTAL counts; the rate is
    total_mismatch / total_rows — never an average of per-layer/per-microbatch
    rates ((1/4 + 1/1) / 2 == 0.625 would be the wrong answer)."""
    engine = _engine(parent_hook=_route_note_hook(num_mismatch_rows=1))
    routes_a = _routes(6, num_real=4)  # 4 real rows, 1 mismatching set
    routes_b = _routes(5, num_real=1)  # 1 real row, 1 mismatching set

    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(routes_a)), loss_kwargs={}
    )
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(routes_b)), loss_kwargs={}
    )

    drained = engine.drain_expert_replay_metrics()
    assert drained["expert_replay/num_native_route_rows"] == 5
    assert drained["expert_replay/num_route_mismatch_rows"] == 2
    assert drained["expert_replay/route_mismatch_rate"] == pytest.approx(2 / 5)
    assert drained["expert_replay/route_mismatch_rate"] != pytest.approx((1 / 4 + 1 / 1) / 2)


def test_route_mismatch_counters_from_a_failed_microbatch_do_not_leak():
    """A parent failure AFTER the hook noted route rows must not leak the
    native-route counts into a later step (the engine only reads the state's
    counters on the success path; the next forward_backward resets anyway)."""
    engine = _engine(parent_hook=_route_note_hook(num_mismatch_rows=1, raise_after_note=True))

    with pytest.raises(RuntimeError, match="boom after noting"):
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(),
            labels=_inputs(),
            model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(6, num_real=4))),
            loss_kwargs={},
        )
    assert current_replay_state() is None

    engine.forward_backward(microbatch_groups=[["mb"]], global_loss_token_counts=1, global_routing_token_counts=1)
    assert engine.drain_expert_replay_metrics() == {}

    engine._parent_hook = _route_note_hook(num_mismatch_rows=0)
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(),
        labels=_inputs(),
        model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(3, num_real=3))),
        loss_kwargs={},
    )
    drained = engine.drain_expert_replay_metrics()
    assert drained["expert_replay/num_native_route_rows"] == 3
    assert drained["expert_replay/num_route_mismatch_rows"] == 0
    assert drained["expert_replay/route_mismatch_rate"] == 0.0


def test_drain_is_bounded_one_snapshot_then_empty():
    engine = _engine()
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
    )

    first = engine.drain_expert_replay_metrics()
    assert first
    assert engine.drain_expert_replay_metrics() == {}
    assert engine.drain_expert_replay_metrics() == {}


def test_forward_backward_resets_the_accumulator_per_step():
    engine = _engine()
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
    )
    engine.forward_backward(microbatch_groups=[["mb"]], global_loss_token_counts=1, global_routing_token_counts=1)
    assert engine.drain_expert_replay_metrics() == {}


def test_failed_step_counters_do_not_leak_into_the_next_drain():
    engine = _engine()
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(), labels=_inputs(), model_kwargs=_model_kwargs(RoutedExpertsReplayInput(_routes(4))), loss_kwargs={}
    )
    engine.drain_expert_replay_metrics()  # drained but never committed upstream
    engine.forward_backward(microbatch_groups=[["mb"]], global_loss_token_counts=1, global_routing_token_counts=1)
    assert engine.drain_expert_replay_metrics() == {}


def test_failed_microbatch_counters_are_isolated_by_the_next_forward_backward():
    """A parent failure AFTER note_routes must not leak rows/digest into the
    next step: the next forward_backward resets the accumulator, the drain
    is empty, and a fresh microbatch reports only its own counts."""
    boom = RuntimeError("mid-step failure after routes were noted")
    engine = _engine(raise_in_parent=boom)
    failed_routes = _routes(6, num_real=4)

    with pytest.raises(RuntimeError, match="mid-step failure"):
        engine._non_pp_forward_backward_microbatch(
            inputs=_inputs(),
            labels=_inputs(),
            model_kwargs=_model_kwargs(RoutedExpertsReplayInput(failed_routes)),
            loss_kwargs={},
        )

    engine.forward_backward(
        microbatch_groups=[["mb"]], global_loss_token_counts=1, global_routing_token_counts=1
    )
    assert engine.drain_expert_replay_metrics() == {}  # no old rows, no old digest

    fresh_routes = _routes(3, num_real=3)
    engine.raise_in_parent = None
    engine._non_pp_forward_backward_microbatch(
        inputs=_inputs(),
        labels=_inputs(),
        model_kwargs=_model_kwargs(RoutedExpertsReplayInput(fresh_routes)),
        loss_kwargs={},
    )
    drained = engine.drain_expert_replay_metrics()
    assert drained["expert_replay/num_route_rows"] == 3
    assert drained["expert_replay/num_padding_rows"] == 0
    assert drained["expert_replay/num_consumed_layers"] == len(_EXPECTED_LAYERS)
    assert drained["expert_replay/routes_sha256"] == hashlib.sha256(
        _canonical_bytes(fresh_routes)
    ).hexdigest()


# ---------------------------------------------------------------------------
# Real engine composition (torchtitan present: GPU dev node only)
# ---------------------------------------------------------------------------


def _torchtitan_or_skip():
    return pytest.importorskip("torchtitan")


def test_real_engine_is_a_titaninfra_engine_with_a_sync_microbatch_override():
    _torchtitan_or_skip()
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine

    assert issubclass(ExpertReplayTrainingEngine, TrainingEngine)
    assert not inspect.iscoroutinefunction(ExpertReplayTrainingEngine._non_pp_forward_backward_microbatch)
    assert not inspect.iscoroutinefunction(TrainingEngine._non_pp_forward_backward_microbatch)
    parent = inspect.signature(TrainingEngine._non_pp_forward_backward_microbatch)
    override = inspect.signature(ExpertReplayTrainingEngine._non_pp_forward_backward_microbatch)
    assert list(override.parameters) == list(parent.parameters)


# ---------------------------------------------------------------------------
# Trainer service: engine drain merged into the manifest (CPU fakes)
# ---------------------------------------------------------------------------


_GROUP_SIZE = 2
_NUM_PROMPTS = 2


def _model(**overrides):
    kwargs = {"name": "kimi_k2_7/Kimi-VL-A3B"}
    kwargs.update(overrides)
    return make_test_model_config(**kwargs)


def _train(**overrides):
    kwargs = dict(
        steps=2,
        global_batch_size=_GROUP_SIZE * _NUM_PROMPTS,
        seq_len=2048,
        freeze_params=(),
        ckpt_interval=1,
    )
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _algorithm(**overrides):
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        # The ordinary fake batches have no captured expert-route artifacts.
        expert_replay=ExpertReplayConfig(enabled=False),
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _config(**overrides) -> RLConfig:
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_algorithm(),
        environment=FunctionEnvConfig(
            dataset=_DATASET_PATH,
            rollout_fn=_ROLLOUT_FN_PATH,
            max_turns=1,
            timeout_seconds=30,
        ),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=RolloutConfig(
            temperature=1,
            top_p=1,
            top_k=0,
            max_prompt_tokens=1024,
            max_response_tokens=256,
            logprobs_mode="processed_logprobs",
            seed=42,
        ),
        resources=DisjointGPUConfig(
            trainer_gpus=2,
            generator_gpus=1,
            rollout_workers=1,
            max_concurrent_rollouts=8,
        ),
        generator=RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)


def _replay_config(ckpt_root: str, **overrides) -> RLConfig:
    return _config(
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
            enable_prefix_caching=True,
        ),
        train=_train(ckpt_subdir=ckpt_root),
        **overrides,
    )


def _completion(request_id: str, policy_version: int = 0) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _groups(*group_ids: str) -> list[RolloutGroup]:
    return [
        RolloutGroup(
            group_id=group_id,
            sample_id="s1",
            rollouts=tuple(
                Rollout(
                    sample_id="s1",
                    policy_version=0,
                    status=RolloutStatus.COMPLETED,
                    turns=(Turn(completion=_completion(f"{group_id}-{i}"), prompt_token_ids=(10, 11)),),
                    reward=RubricOutput(reward=reward),
                )
                for i, reward in enumerate((1.0, 0.0))
            ),
        )
        for group_id in group_ids
    ]


class _FakeParam:
    def __init__(self, requires_grad: bool):
        self.requires_grad = requires_grad

    def requires_grad_(self, value: bool = True):
        self.requires_grad = value
        return self


class _FakeModelPart:
    def __init__(self):
        self._named = {
            "vision_tower.blocks.0.weight": _FakeParam(False),
            "projector.mlp.weight": _FakeParam(False),
        }

    def named_parameters(self):
        yield from self._named.items()


class _FakeMesh:
    def __init__(self, size: int, local_rank: int):
        self._size = size
        self._local_rank = local_rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._local_rank


class _FakeParallelismContext:
    def __init__(self):
        self.dp_size = 1
        self.dp_rank = 0
        self.dp_enabled = True
        self.pp = 1
        self._dp_mesh = _FakeMesh(1, 0)

    def get_optional_mesh(self, name: str):
        return self._dp_mesh if name == "dp" else None


class _FakeBatchMetric:
    def __init__(self, key: str, value):
        self.key = key
        self.value = value


class _FakeBatch:
    def __init__(self, num_groups: int, *, metrics=()):
        self.microbatch_groups = [
            [[SimpleNamespace(preprocess_images=lambda: self)]] for _ in range(num_groups)
        ]
        self.global_loss_token_counts = 1
        self.global_routing_token_counts = 1
        self.metrics = list(metrics)


class _FakeBatcher:
    def __init__(self, num_prompts_per_train_step: int, *, metrics=()):
        self.num_prompts_per_train_step = num_prompts_per_train_step
        self._metrics = metrics
        self._pending = 0
        self.released = 0

    def add_training_samples(self, *, training_sample_group):
        self._pending += 1
        if self._pending >= self.num_prompts_per_train_step:
            return _FakeBatch(self.num_prompts_per_train_step, metrics=self._metrics), True
        return None, True

    async def maybe_release_oldest_batch(self):
        self.released += 1


class _ServiceFakeEngine:
    """The service-driveable engine surface, optionally with the replay drain."""

    def __init__(self, *, drained: dict | None = None, with_drain: bool = True):
        self.num_completed_steps = 0
        self.parallelism_context = _FakeParallelismContext()
        self.optim = SimpleNamespace(optimizers=[])
        self.model_parts = [_FakeModelPart()]
        self._drained = dict(drained or {})
        self.drain_calls = 0
        if with_drain:
            self.drain_expert_replay_metrics = self._drain

    def _drain(self) -> dict:
        self.drain_calls += 1
        snapshot = dict(self._drained)
        self._drained.clear()
        return snapshot

    def initialize(self, *, hf_assets_path, extra_states=None, create_seed_checkpoint=False):
        self.extra_states = dict(extra_states or {})

    def load_checkpoint(self):
        pass

    def forward_backward(self, *, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        return SimpleNamespace(loss=torch.tensor(1.0), num_flops=0, loss_metrics=[])

    def optim_step(self):
        self.num_completed_steps += 1
        return torch.tensor(0.1)

    def close(self):
        pass


def test_replay_engine_registration_preserves_checkpoint_participants():
    engine = _ServiceFakeEngine()
    recorded = {"policy_version": 1, "data_cursor": 2}
    resume = SimpleNamespace(loaded=recorded)
    other = object()
    engine.initialize(hf_assets_path="unused", extra_states={"resume": resume, "other": other})
    assert engine.extra_states["resume"] is resume
    assert resume.loaded is recorded
    assert engine.extra_states["other"] is other


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def _make_service(monkeypatch, tmp_path, *, config: RLConfig, drained: dict | None = None, with_drain: bool = True, batch_metrics=()):
    hf_dir = tmp_path / "hf-ckpt"
    hf_dir.mkdir(exist_ok=True)
    index = {
        "metadata": {},
        "weight_map": {"language_model.block.0.weight": "model-00001-of-00001.safetensors"},
    }
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    engine = _ServiceFakeEngine(drained=drained, with_drain=with_drain)
    batcher = _FakeBatcher(config.algorithm.num_prompts_per_step, metrics=batch_metrics)
    service = RLTrainerService(
        config,
        str(hf_dir),
        engine_factory=lambda cfg, path: engine,
        batcher_factory=lambda **kwargs: batcher,
        weight_client_factory=lambda generator_config: object(),
        transfer_factory=lambda **kwargs: SimpleNamespace(shutdown=lambda: None),
        group_bridge=lambda group, algorithm: group,
    )
    return SimpleNamespace(service=service, engine=engine, batcher=batcher)


def test_train_with_metrics_merges_the_bounded_drain_with_a_real_sample_count(monkeypatch, tmp_path):
    drained = {
        "expert_replay/num_route_rows": 11,
        "expert_replay/num_padding_rows": 6,
        "expert_replay/num_consumed_layers": 52,
        "expert_replay/routes_sha256": "a" * 64,
        "expert_replay/num_native_route_rows": 9,
        "expert_replay/num_route_mismatch_rows": 1,
        "expert_replay/route_mismatch_rate": 1 / 9,
    }
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_replay_config(str(tmp_path / "rl-ckpt")),
        drained=drained,
        batch_metrics=[_FakeBatchMetric("train_batch/num_training_samples", 4.0)],
    )
    _run(fakes.service.initialize())

    result = _run(fakes.service.train_with_metrics(_groups("g0", "g1"), expected_version=0))

    assert result.metrics["expert_replay/num_samples"] == 4  # real upstream batch metric
    for key, value in drained.items():
        assert result.metrics[key] == value
    assert fakes.engine.drain_calls == 1  # exactly one bounded drain per committed step
    assert fakes.engine._drained == {}
    json.dumps(result.metrics)


def test_train_with_metrics_omits_sample_count_rather_than_fabricating(monkeypatch, tmp_path):
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_replay_config(str(tmp_path / "rl-ckpt")),
        drained={"expert_replay/num_route_rows": 3},
        batch_metrics=[],  # no upstream sample-count metric on this batch
    )
    _run(fakes.service.initialize())

    result = _run(fakes.service.train_with_metrics(_groups("g0", "g1"), expected_version=0))

    assert "expert_replay/num_samples" not in result.metrics
    assert result.metrics["expert_replay/num_route_rows"] == 3


def test_disabled_engine_emits_no_expert_replay_keys(monkeypatch, tmp_path):
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt"))),
        with_drain=False,  # legacy TrainingEngine surface
    )
    _run(fakes.service.initialize())

    result = _run(fakes.service.train_with_metrics(_groups("g0", "g1"), expected_version=0))

    assert not any(key.startswith("expert_replay/") for key in result.metrics)


def test_partial_batch_keeps_the_replay_manifest_and_batcher_kwargs(monkeypatch, tmp_path):
    batch_metrics = [_FakeBatchMetric("train_batch/num_training_samples", 2.0)]
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_replay_config(str(tmp_path / "rl-ckpt")),
        drained={"expert_replay/num_route_rows": 2},
        batch_metrics=batch_metrics,
    )

    factory_calls: list[dict] = []

    def recording_factory(**kwargs):
        factory_calls.append(kwargs)
        return _FakeBatcher(kwargs["num_prompts_per_train_step"], metrics=batch_metrics)

    fakes.service._batcher_factory = recording_factory
    _run(fakes.service.initialize())

    result = _run(fakes.service.train_with_metrics(_groups("g0"), expected_version=0))

    assert result.policy_version == 1
    assert factory_calls[1]["num_prompts_per_train_step"] == 1
    assert factory_calls[1]["expert_replay"] is fakes.service._config.algorithm.expert_replay
    assert result.metrics["expert_replay/num_samples"] == 2
    assert result.metrics["expert_replay/num_route_rows"] == 2


# ---------------------------------------------------------------------------
# Diagnostics gating: base64 artifact bytes only under record_artifacts=True
# ---------------------------------------------------------------------------


def _artifact_payload(rows: int = 4) -> np.ndarray:
    return np.arange(rows * _LAYERS * _TOP_K, dtype=np.uint8).reshape(rows, _LAYERS, _TOP_K) % _NUM_EXPERTS


def _artifact(rows: int = 4):
    import io

    buffer = io.BytesIO()
    np.save(buffer, _artifact_payload(rows))
    return decode_routed_experts(
        base64.b64encode(buffer.getvalue()).decode("ascii"),
        rows=rows,
        spec=ExpertReplayConfig(enabled=True),
    )


def _artifact_group(artifact=None) -> RolloutGroup:
    completion = _completion("req-a")
    if artifact is not None:
        completion = Completion(
            token_ids=completion.token_ids,
            behavior_logprobs=completion.behavior_logprobs,
            finish_reason=completion.finish_reason,
            policy_version=completion.policy_version,
            request_id=completion.request_id,
            message=completion.message,
            routed_experts=artifact,
        )
    return RolloutGroup(
        group_id="g1",
        sample_id="s1",
        rollouts=(
            Rollout(
                sample_id="s1",
                policy_version=0,
                status=RolloutStatus.COMPLETED,
                turns=(Turn(completion=completion, prompt_token_ids=(1, 2)),),
                reward=RubricOutput(reward=1.0),
            ),
        ),
    )


def test_rollout_records_emit_base64_artifact_bytes_only_when_record_artifacts_is_on():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    artifact = _artifact()
    groups = [_artifact_group(artifact)]

    default_records = rollout_json_records(groups)
    assert "routed_experts" not in default_records[0]

    off_records = rollout_json_records(groups, record_artifacts=False)
    assert "routed_experts" not in off_records[0]

    on_records = rollout_json_records(groups, record_artifacts=True)
    encoded = on_records[0]["routed_experts"]
    assert isinstance(encoded, str)
    decoded = np.load(io.BytesIO(base64.b64decode(encoded)), allow_pickle=False)
    np.testing.assert_array_equal(decoded, _artifact_payload())
    assert decoded.flags.writeable  # fresh decode for the consumer, artifact untouched
    json.dumps(on_records)


@pytest.mark.parametrize("observed", [None, 0, 1])
def test_salted_r3_archive_distinguishes_no_measurement_from_zero_hits(observed):
    from dataclasses import replace

    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    group = _artifact_group(_artifact())
    assert "prefix_cache" not in rollout_json_records([group], record_artifacts=True)[0]
    (rollout,) = group.rollouts
    (turn,) = rollout.turns
    salt = "isolated-namespace-for-a-single-prompt"
    completion = replace(turn.completion, cache_salt=salt, cached_tokens=observed)
    changed = replace(rollout, turns=(replace(turn, completion=completion),))
    groups = [replace(group, rollouts=(changed,))]
    assert "prefix_cache" not in rollout_json_records(groups)[0]
    row = rollout_json_records(groups, record_artifacts=True)[0]
    lightweight = rollout_json_records(groups, record_cache=True)[0]
    assert lightweight["prefix_cache"] == row["prefix_cache"]
    assert "routed_experts" not in lightweight and salt not in str(lightweight)
    with pytest.raises(ValueError, match="record_cache"):
        rollout_json_records(groups, record_cache=1)
    assert row["prefix_cache"] == {
        "salt_sha256": hashlib.sha256(salt.encode("utf-8")).hexdigest(),
        "cached_tokens": observed,
    }
    assert salt not in json.dumps(row)


def test_rollout_records_emit_null_artifact_for_completions_without_one():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    records = rollout_json_records([_artifact_group(None)], record_artifacts=True)
    assert records[0]["routed_experts"] is None


def test_rollout_records_reject_a_non_bool_record_artifacts_flag():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    with pytest.raises(ValueError, match="record_artifacts"):
        rollout_json_records([], record_artifacts="yes")


def test_append_rollout_records_writes_artifacts_only_when_flagged(tmp_path):
    from titaninfra.rl.trainer import _append_rollout_records

    artifact = _artifact()
    groups = (_artifact_group(artifact),)

    _append_rollout_records(tmp_path, groups, record_artifacts=False)
    off_lines = (tmp_path / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    assert off_lines and all("routed_experts" not in json.loads(line) for line in off_lines)

    _append_rollout_records(tmp_path, groups, record_artifacts=True)
    lines = (tmp_path / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    flagged = [json.loads(line) for line in lines[len(off_lines):]]
    assert flagged[0]["routed_experts"] == base64.b64encode(artifact.data).decode("ascii")


# ---------------------------------------------------------------------------
# Static wiring: engine selection, freeze base, observability, flag threading
# ---------------------------------------------------------------------------


def _service_source_path() -> Path:
    spec = importlib.util.find_spec("titaninfra.rl.services.trainer")
    assert spec is not None and spec.origin, "titaninfra.rl.services.trainer module missing"
    return Path(spec.origin)


def _rl_trainer_source_path() -> Path:
    spec = importlib.util.find_spec("titaninfra.rl.trainer")
    assert spec is not None and spec.origin, "titaninfra.rl.trainer module missing"
    return Path(spec.origin)


def _function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _names_in(node: ast.AST) -> set[str]:
    # Exclude only postponed annotations. The value of an annotated assignment
    # can still bypass replay selection, even if it uses the same name.
    runtime = set(ast.walk(node))
    for parent in ast.walk(node):
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotation = parent.returns
        elif isinstance(parent, (ast.arg, ast.AnnAssign)):
            annotation = parent.annotation
        else:
            continue
        if annotation is not None:
            runtime.difference_update(ast.walk(annotation))
    names = {n.id for n in runtime if isinstance(n, ast.Name)} | {
        n.attr for n in runtime if isinstance(n, ast.Attribute)
    }
    names |= {keyword.arg for keyword in runtime if isinstance(keyword, ast.keyword) and keyword.arg}
    return names


def test_factory_wiring_distinguishes_annotations_from_hardcoded_engines():
    def names(base):
        return _names_in(ast.parse(
            "def factory(engine_base_cls: type[TrainingEngine]) -> TrainingEngine:\n"
            f"    engine_cls: type[TrainingEngine] = {base}\n"
            "    return engine_cls()\n"
        ))

    assert "TrainingEngine" not in names("engine_base_cls")
    assert "TrainingEngine" in names("TrainingEngine")
    assert "TrainingEngine" in names("train_step.TrainingEngine")


def _dotted_name(call: ast.Call) -> str:
    func = call.func
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def test_real_engine_factory_applies_the_transform_before_selecting_the_engine():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")
    factory_names = _names_in(factory)
    assert "_select_engine_base" in factory_names, (
        "the real factory must select the engine base through the replay-aware helper"
    )
    assert "engine_base_cls" in factory_names
    assert "engine_extra_kwargs" in factory_names
    assert "TrainingEngine" not in factory_names, (
        "the factory itself must not hardcode the engine base; the helper owns the selection"
    )

    helper = _function_node(tree, "_select_engine_base")
    helper_names = _names_in(helper)
    assert "apply_expert_replay_transform" in helper_names, (
        "the selection helper must apply the R3 router-substitution transform when enabled"
    )
    assert "ExpertReplayTrainingEngine" in helper_names
    assert {"model", "pp", "cp"} <= helper_names, (
        "the helper must guard the pp/cp boundary from the recipe before any engine work"
    )
    assert any(
        isinstance(node, ast.Constant) and node.value == "expert_replay_expected_layers"
        for node in ast.walk(helper)
    ), "the helper must pass the expected-layer tuple to the engine constructor"

    transform_calls = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call) and _dotted_name(node).endswith("apply_expert_replay_transform")
    ]
    assert len(transform_calls) == 1, "the transform is applied exactly once, before model construction"
    replay_returns = [
        node for node in ast.walk(helper)
        if isinstance(node, ast.Return) and "expected_layers" in _names_in(node)
    ]
    assert replay_returns and all(node.lineno > transform_calls[0].lineno for node in replay_returns), (
        "the transform must run before the selected replay engine is returned"
    )

    selections = [
        node for node in ast.walk(factory)
        if isinstance(node, ast.Call) and _dotted_name(node) == "_select_engine_base"
    ]
    engine_calls = [
        node
        for node in ast.walk(factory)
        if isinstance(node, ast.Call) and _dotted_name(node) == "engine_cls"
    ]
    assert len(engine_calls) == 1
    assert len(selections) == 1 and selections[0].lineno < engine_calls[0].lineno
    assert any(
        isinstance(node, ast.ClassDef)
        and node.name == "_RLExplicitFreezeEngine"
        and any(isinstance(base, ast.Name) and base.id == "engine_base_cls" for base in node.bases)
        for node in ast.walk(factory)
    ), "the explicit-freeze subclass must extend the selected replay-aware base"
    assert any(
        keyword.arg is None
        and isinstance(keyword.value, ast.Name)
        and keyword.value.id == "engine_extra_kwargs"
        for keyword in engine_calls[0].keywords
    ), "the engine constructor must forward the extra replay kwargs (**engine_extra_kwargs)"


def test_service_merges_the_engine_drain_before_the_optimizer_commits():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    train_fn = _function_node(tree, "train_with_metrics")
    names = _names_in(train_fn)
    assert "_extract_expert_replay_metrics" in names
    assert any(
        isinstance(node, ast.Constant) and node.value == "drain_expert_replay_metrics"
        for node in ast.walk(_function_node(tree, "_extract_expert_replay_metrics"))
    ), "the extractor must call the engine's bounded drain seam"
    assert any(
        isinstance(node, ast.Constant) and node.value == "train_batch/num_training_samples"
        for node in ast.walk(_function_node(tree, "_training_sample_count"))
    ), "the sample count must come from the real upstream batch metric"
    # The drain lands in the pre-commit extraction window, before optim_step.
    extractor_call = next(
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_extract_expert_replay_metrics"
    )
    optim_calls = [
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_optim_step"
    ]
    assert extractor_call.lineno < min(node.lineno for node in optim_calls)


def test_rl_trainer_threads_record_artifacts_only_into_training_records():
    tree = ast.parse(_rl_trainer_source_path().read_text(encoding="utf-8"), filename="rl_trainer.py")
    writer = _function_node(tree, "_append_rollout_records")
    raw, = [
        node for node in ast.walk(writer)
        if isinstance(node, ast.Call) and _dotted_name(node).endswith("rollout_json_records")
    ]
    flags = {kw.arg: ast.unparse(kw.value) for kw in raw.keywords}
    assert flags["record_artifacts"] == "record_artifacts"
    append, = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _dotted_name(node).endswith("_append_rollout_records")
    ]
    arguments = {kw.arg: ast.unparse(kw.value) for kw in append.keywords}
    assert arguments["record_artifacts"] == "config.algorithm.expert_replay.record_artifacts"
    evaluation = _function_node(tree, "_evaluate")
    assert "rollout_json_records" not in _names_in(evaluation)
    assert "pairing_records" in _names_in(evaluation)


# ---------------------------------------------------------------------------
# Real selection against the pinned Kimi config (torchtitan present: GPU dev node only)
# ---------------------------------------------------------------------------


def test_real_selection_returns_replay_engine_and_pinned_moe_layers():
    pytest.importorskip("torchtitan")
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.trainer import _select_engine_base

    disabled_cls, disabled_kwargs = _select_engine_base(_config(), model_registry("kimi_vl_a3b"))
    assert disabled_cls is TrainingEngine
    assert disabled_kwargs == {}

    enabled_cls, enabled_kwargs = _select_engine_base(
        _replay_config("/nonexistent-ckpt"), model_registry("kimi_vl_a3b")
    )
    from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine

    assert enabled_cls is ExpertReplayTrainingEngine
    assert enabled_kwargs["expert_replay_expected_layers"] == _MOE_LAYER_INDICES


def test_real_selection_detects_moe_even_when_a_flavor_name_looks_dense():
    pytest.importorskip("torchtitan")
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.trainer import _select_engine_base

    data = _config().model_dump()
    data["model"].update(name="qwen3/8B", ep=1)
    data["algorithm"].pop("expert_replay")
    config = RLConfig.model_validate_json(RLConfig.model_validate(data).model_dump_json())
    with pytest.raises(ValueError, match="no verified expert_replay topology"):
        _select_engine_base(config, model_registry("kimi_vl_a3b"))


def test_real_selection_composes_tis_with_replay():
    pytest.importorskip("torchtitan")
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.old_policy import OldPolicyMixin
    from titaninfra.rl.services.trainer import _select_engine_base

    data = _replay_config("/nonexistent-ckpt").model_dump(mode="python")
    data["algorithm"]["tis"] = {}
    engine, kwargs = _select_engine_base(RLConfig(**data), model_registry("kimi_vl_a3b"))
    assert issubclass(engine, OldPolicyMixin)
    assert issubclass(engine, ExpertReplayEngineMixin)
    assert kwargs["expert_replay_expected_layers"] == _MOE_LAYER_INDICES


def test_real_selection_rejects_an_mtp_model():
    pytest.importorskip("torchtitan")
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.trainer import _select_engine_base

    model_cfg = model_registry("kimi_vl_a3b")
    model_cfg.mtp_layers = [object()]  # architecture disagreement: MTP layers present
    with pytest.raises(ValueError, match="MTP"):
        _select_engine_base(_replay_config("/nonexistent-ckpt"), model_cfg)


def test_real_selection_rejects_pp_and_cp_before_any_engine_work():
    """The PP/CP guard fires before the transform import (no torchtitan on
    this host) and before any engine construction: a real recipe with pp>1 /
    cp>1 fails loudly on both branches while pp=cp=1 passes this stage."""
    from titaninfra.rl.services.trainer import _select_engine_base

    fake_spec = SimpleNamespace(mtp_layers=None)  # transform never reached

    with pytest.raises(ValueError, match="pp=1"):
        _select_engine_base(
            _replay_config("/nonexistent-ckpt", model=_model(pp=2)), fake_spec
        )
    with pytest.raises(ValueError, match="cp=1"):
        _select_engine_base(
            _replay_config("/nonexistent-ckpt", model=_model(cp=2)), fake_spec
        )
