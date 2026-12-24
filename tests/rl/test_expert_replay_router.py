"""Contract tests for the R3 router substitution and replay context (Task 3).

Expected production surface:

* ``titaninfra.rl.expert_replay.state.ReplayState`` — frozen carrier of one
  microbatch's packed routes ``(num_microbatch_tokens, num_hidden_layers,
  top_k)`` (``-1`` on every padding row, signed dtype) plus the expected MoE
  global layer indices; ``activate_replay(state)`` is the only way to make it
  visible to transformed routers, and it always resets (return or exception).
* ``titaninfra.models.expert_replay.router.ExpertReplayRouter`` — exact
  ``DeepSeekV3Router`` subclass whose ``Config`` adds ``replay_layer_index``.
  Its ``_select_experts`` requires an active state, validates the recorded
  column, marks the layer consumed exactly once, and returns
  ``torch.where(padding_row, native_ids, replay_ids)`` so the upstream
  forward keeps gathering CURRENT gate scores (gradients stay live).
* ``titaninfra.rl.expert_replay.transform.apply_expert_replay_transform`` —
  config-tree rewrite (no upstream edits) turning each Kimi
  ``layers.N.feed_forward.router`` config of the two verified exact types —
  the production upstream ``TokenChoiceTopKRouter.Config`` (real
  ``kimi_k2_7/Kimi-VL-A3B`` spec) or ``DeepSeekV3Router.Config`` (DeepSeek
  compatible flavors) — into an ``ExpertReplayRouter.Config(
  replay_layer_index=N)`` and returning the MoE global layer indices
  ``(1, ..., 26)`` for the pinned topology.

Local-environment note: the upstream torchtitan import chain
(``torch_remat`` / grain / renderers) is not installed on this CPU host, so
tests importing ``torchtitan.models`` or ``titaninfra.models`` fail here with
``ModuleNotFoundError``; that is the previously documented
missing-local-TorchTitan boundary (same as Task 2), not a code defect —
rerun on the GPU dev node. Only the pure-``ReplayState`` tests run locally.
"""

from __future__ import annotations

import dataclasses
import types

import pytest
import torch

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay.state import (
    ReplayState,
    activate_replay,
    current_replay_state,
)

_LAYERS = 27
_TOP_K = 6
_NUM_EXPERTS = 64
_MOE_LAYER_INDICES = tuple(range(1, 27))
_ROUTER_LAYER = 5  # arbitrary MoE layer consumed by the numerics tests


def _valid_routes(num_tokens: int, *, dtype: torch.dtype = torch.int16) -> torch.Tensor:
    """Legal recorded routes: every layer column valid for every row."""
    generator = torch.Generator().manual_seed(97)
    return torch.randint(0, _NUM_EXPERTS, (num_tokens, _LAYERS, _TOP_K), generator=generator, dtype=dtype)


def _kimi_model_config():
    """The exact pinned Kimi-VL-A3B model config (config objects only)."""
    from titaninfra.models.deepseek_v3 import model_registry

    return model_registry("kimi_vl_a3b")


def _build_replay_pair(layer_index: int = _ROUTER_LAYER):
    """A native ``DeepSeekV3Router`` plus the transformed ``ExpertReplayRouter``
    for the exact same Kimi config, sharing identical gate weights."""
    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    native_cfg = model_cfg.layers[layer_index].feed_forward.router
    indices = apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))
    replay_cfg = model_cfg.layers[layer_index].feed_forward.router
    assert type(replay_cfg) is ExpertReplayRouter.Config

    native = DeepSeekV3Router(native_cfg)
    replay = ExpertReplayRouter(replay_cfg)
    with torch.no_grad():
        replay.gate.weight.copy_(native.gate.weight)
    return native, replay, indices


def _expected_selected_scores(router, x_TD: torch.Tensor, ids_TK: torch.Tensor) -> torch.Tensor:
    """The upstream-forward reference: current scores gathered at ``ids_TK``,
    then route-normalized and scaled (no detach anywhere)."""
    scores_TE = router.score_func(router.gate(x_TD))
    selected_TK = scores_TE.gather(dim=-1, index=ids_TK)
    if router.route_norm:
        selected_TK = selected_TK / (selected_TK.sum(dim=-1, keepdim=True) + router.route_norm_epsilon)
    return selected_TK * router.route_scale


# ---------------------------------------------------------------------------
# ReplayState construction and context (pure torch: runs locally)
# ---------------------------------------------------------------------------


def test_replay_state_rejects_non_rank3_routes():
    with pytest.raises(ValueError, match="rank-3"):
        ReplayState(
            routes=torch.zeros(4, _LAYERS, dtype=torch.int16),
            expected_layer_indices=_MOE_LAYER_INDICES,
        )


def test_replay_state_rejects_non_integer_routes():
    with pytest.raises(ValueError, match="signed integer"):
        ReplayState(
            routes=torch.zeros(4, _LAYERS, _TOP_K, dtype=torch.float32),
            expected_layer_indices=_MOE_LAYER_INDICES,
        )


@pytest.mark.parametrize(
    "expected,match",
    [
        ((), "non-empty"),
        ((1, 1, 2), "unique"),
        ((-1,), "non-negative"),
    ],
)
def test_replay_state_rejects_bad_expected_layers(expected, match):
    with pytest.raises(ValueError, match=match):
        ReplayState(routes=_valid_routes(4), expected_layer_indices=expected)


def test_replay_state_rejects_expected_layer_beyond_routes():
    with pytest.raises(ValueError, match="layer dimension"):
        ReplayState(routes=_valid_routes(4), expected_layer_indices=(1, 27))


def test_replay_state_consumption_interface_is_read_only_sorted():
    state = ReplayState(routes=_valid_routes(2), expected_layer_indices=(2, 1, 3))
    assert state.consumed_layer_indices == ()
    assert state.unconsumed_layer_indices == (1, 2, 3)
    assert not state.all_layers_consumed()

    state.mark_consumed(3)
    state.mark_consumed(1)
    assert state.consumed_layer_indices == (1, 3)
    assert state.unconsumed_layer_indices == (2,)
    assert not state.all_layers_consumed()

    state.mark_consumed(2)
    assert state.all_layers_consumed()
    assert state.unconsumed_layer_indices == ()


def test_replay_state_rejects_consuming_an_unexpected_layer():
    state = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1, 2))
    with pytest.raises(ValueError, match="not in this replay state"):
        state.mark_consumed(9)


def test_replay_state_rejects_double_consumption():
    state = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1,))
    state.mark_consumed(1)
    with pytest.raises(RuntimeError, match="exactly once"):
        state.mark_consumed(1)


def test_activate_replay_resets_after_normal_return():
    state = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1,))
    assert current_replay_state() is None
    with activate_replay(state) as active:
        assert active is state
        assert current_replay_state() is state
    assert current_replay_state() is None


def test_activate_replay_resets_after_context_exception():
    state = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1,))
    with pytest.raises(RuntimeError, match="boom"):
        with activate_replay(state):
            raise RuntimeError("boom")
    assert current_replay_state() is None


def test_activate_replay_rejects_nesting():
    first = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1,))
    second = ReplayState(routes=_valid_routes(2), expected_layer_indices=(1,))
    with activate_replay(first):
        with pytest.raises(RuntimeError, match="already active"):
            with activate_replay(second):
                pass  # pragma: no cover - must not be reached
    assert current_replay_state() is None


# ---------------------------------------------------------------------------
# Native-vs-replay route mismatch counters (pure torch: runs locally)
#
# Unit of counting: one row = one REAL token x one MoE layer's top-k. Padding
# rows (recorded top-k all -1) never count. Comparison is SET semantic per
# row: the two top-k rows are sorted before comparison, so a different ORDER
# with the same expert set is NOT a mismatch; repeated IDs and all-expert-0
# rows are legal data. Each layer counts at most once per state.
# ---------------------------------------------------------------------------


def _state_with_routes(routes: torch.Tensor, layers=_MOE_LAYER_INDICES) -> ReplayState:
    return ReplayState(routes=routes, expected_layer_indices=layers)


def _note(
    state: ReplayState,
    layer: int,
    native_TK: torch.Tensor,
    replay_TK: torch.Tensor | None = None,
) -> None:
    """Note one layer through the production-shaped call (replay defaults to
    the state's own recorded column for that layer)."""
    if replay_TK is None:
        replay_TK = state.routes[:, layer, :]
    state.note_native_route_rows(layer, native_TK, replay_TK)


def test_same_set_in_different_top_k_order_is_not_a_mismatch():
    routes = _valid_routes(3)
    state = _state_with_routes(routes)
    replay_TK = routes[:, _ROUTER_LAYER, :]

    native_TK = torch.flip(replay_TK, dims=(-1,)).to(torch.int64)  # same sets, reversed order
    _note(state, _ROUTER_LAYER, native_TK)

    assert state.native_route_rows == 3
    assert state.native_mismatch_rows == 0
    assert state.native_mismatch_rate == 0.0


def test_different_sets_count_rows_mismatches_and_rate():
    routes = _valid_routes(4)
    state = _state_with_routes(routes)
    replay_TK = routes[:, _ROUTER_LAYER, :]

    native_TK = replay_TK.to(torch.int64).clone()
    native_TK[1] = (native_TK[1] + 17) % _NUM_EXPERTS  # rows 0,2,3 identical sets; row 1 differs
    _note(state, _ROUTER_LAYER, native_TK)

    assert state.native_route_rows == 4
    assert state.native_mismatch_rows == 1
    assert state.native_mismatch_rate == pytest.approx(0.25)


def test_all_zero_and_repeated_recorded_ids_are_legal_rows():
    routes = torch.zeros(3, _LAYERS, _TOP_K, dtype=torch.int16)
    state = _state_with_routes(routes)
    replay_TK = routes[:, _ROUTER_LAYER, :]

    # Identical all-zero rows match; a repeated-ID recorded row only mismatches
    # when the native SET differs from {3}x6.
    native_TK = torch.zeros(3, _TOP_K, dtype=torch.int64)
    native_TK[2] = 3
    _note(state, _ROUTER_LAYER, native_TK, replay_TK)

    assert state.native_route_rows == 3
    assert state.native_mismatch_rows == 1  # only the repeated-ID row 1 -> row 2 differs
    assert state.native_mismatch_rate == pytest.approx(1 / 3)


def test_padding_rows_are_excluded_from_route_counts():
    routes = _valid_routes(4)
    routes[2:] = -1  # rows 2 and 3 are padding on every layer
    state = _state_with_routes(routes)

    native_TK = torch.full((4, _TOP_K), 33, dtype=torch.int64)  # differs everywhere, padding included
    _note(state, _ROUTER_LAYER, native_TK)

    assert state.native_route_rows == 2  # only the two real rows count
    assert state.native_mismatch_rows == 2
    assert state.native_mismatch_rate == 1.0


def test_all_padding_layer_counts_zero_rows_and_rate_is_none():
    routes = torch.full((3, _LAYERS, _TOP_K), -1, dtype=torch.int16)
    state = _state_with_routes(routes)

    _note(state, _ROUTER_LAYER, torch.zeros(3, _TOP_K, dtype=torch.int64))

    assert state.native_route_rows == 0
    assert state.native_mismatch_rows == 0
    assert state.native_mismatch_rate is None


def test_multiple_layers_accumulate_counts_and_one_rate():
    routes = _valid_routes(4)
    state = _state_with_routes(routes)

    for layer in (1, 2, 3):
        replay_TK = routes[:, layer, :]
        native_TK = replay_TK.to(torch.int64).clone()
        native_TK[:2] = (native_TK[:2] + 5) % _NUM_EXPERTS  # 2 mismatching rows per layer
        _note(state, layer, native_TK)

    assert state.native_route_rows == 12  # 4 real rows x 3 layers
    assert state.native_mismatch_rows == 6
    assert state.native_mismatch_rate == pytest.approx(0.5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("inspect_midway", [False, True])
def test_native_counts_read_once_per_observed_window(monkeypatch, device, inspect_midway):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # One differing multiset, all-zero legal IDs, an order-only change, and
    # a masked row that would be a mismatch without the final exclusion.
    replay = torch.tensor([[2, 2], [0, 0], [1, 2], [-1, -1]], dtype=torch.int16, device=device)
    native = torch.tensor([[2, 1], [0, 0], [2, 1], [8, 9]], dtype=torch.int64, device=device)
    state = _state_with_routes(replay[:, None, :].repeat(1, 48, 1), layers=tuple(range(48)))
    reads = []
    cpu = torch.Tensor.cpu
    getitem = torch.Tensor.__getitem__

    def read(tensor):
        reads.append((tensor.shape, tensor.dtype))
        return cpu(tensor)

    def index(tensor, key):
        if isinstance(key, torch.Tensor) and key.dtype == torch.bool:
            pytest.fail("route stats gathered a variable number of rows")
        return getitem(tensor, key)

    monkeypatch.setattr(torch.Tensor, "cpu", read)
    monkeypatch.setattr(torch.Tensor, "__getitem__", index)
    monkeypatch.setattr(torch.Tensor, "item", lambda _: pytest.fail("per-visit scalar read"))
    assert state.native_mismatch_rate is None
    for slot in range(48):
        _note(state, slot, native)
        if inspect_midway and slot == 15:
            assert not reads
            assert state.native_mismatch_rows == 16
            assert state.native_route_rows == 48
    assert len(reads) == int(inspect_midway)
    assert state.native_route_rows == 144
    assert state.native_mismatch_rows == 48
    assert state.native_mismatch_rate == pytest.approx(1 / 3)
    assert reads == [((2,), torch.int64)] * (1 + int(inspect_midway))


def test_native_route_note_rejects_an_unexpected_layer():
    state = _state_with_routes(_valid_routes(2), layers=(1, 2, 3))
    ids = torch.zeros(2, _TOP_K, dtype=torch.int64)
    with pytest.raises(ValueError, match="not in this replay state"):
        _note(state, 9, ids)


def test_native_route_note_rejects_a_repeated_layer_count():
    state = _state_with_routes(_valid_routes(2))
    ids = torch.zeros(2, _TOP_K, dtype=torch.int64)
    _note(state, _ROUTER_LAYER, ids)
    with pytest.raises(RuntimeError, match="exactly once"):
        _note(state, _ROUTER_LAYER, ids)


@pytest.mark.parametrize(
    "native,missing_match",
    [
        (torch.zeros(2, _TOP_K + 1, dtype=torch.int64), "shape"),  # top-k drift
        (torch.zeros(3, _TOP_K, dtype=torch.int64), "shape"),  # token-row drift
        (torch.zeros(2, 1, _TOP_K, dtype=torch.int64), "shape"),  # not rank-2
    ],
)
def test_native_route_note_rejects_shape_mismatches_loudly(native, missing_match):
    state = _state_with_routes(_valid_routes(2))
    with pytest.raises(ValueError, match=missing_match):
        _note(state, _ROUTER_LAYER, native)


def test_native_route_note_rejects_device_mismatch_loudly():
    state = _state_with_routes(_valid_routes(2))
    native_meta = torch.zeros(2, _TOP_K, dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="live on"):
        _note(state, _ROUTER_LAYER, native_meta)


# ---------------------------------------------------------------------------
# Router replay semantics (need the real upstream classes: GPU dev node)
# ---------------------------------------------------------------------------


def test_replay_ids_scores_and_gate_gradient_match_current_gate_reference():
    """Record native IDs at the current weights, perturb the gate, then replay:
    real rows must return the recorded IDs, padding rows the current native
    top-k, selected scores the CURRENT scores gathered at those IDs and
    normalized/scaled, and the gate gradient an independent gather reference."""
    native, replay, indices = _build_replay_pair()
    assert indices == _MOE_LAYER_INDICES
    dim = native.gate.in_features
    num_tokens, num_real = 8, 5
    generator = torch.Generator().manual_seed(20261130)
    x_TD = torch.randn(num_tokens, dim, generator=generator)
    padding_mask_T = torch.arange(num_tokens) >= num_real

    # 1. Native pass at the recorded (pre-perturbation) weights.
    with torch.no_grad():
        saved_ids_TK = native(x_TD)[1]
    routes = torch.full((num_tokens, _LAYERS, _TOP_K), -1, dtype=torch.int16)
    routes[:num_real, :, :] = saved_ids_TK[:num_real].unsqueeze(1)

    # 2. Perturb the CURRENT gate identically on both routers.
    with torch.no_grad():
        delta = 0.05 * torch.randn(native.gate.weight.shape, generator=generator)
        native.gate.weight.add_(delta)
        replay.gate.weight.add_(delta)

    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    weight_TK = torch.randn(num_tokens, _TOP_K, generator=generator)
    with activate_replay(state):
        scores_TK, ids_TK, _ = replay(x_TD, padding_mask_T=padding_mask_T)
    (scores_TK * weight_TK).sum().backward()

    # Real rows replay the recorded IDs verbatim ...
    assert torch.equal(ids_TK[:num_real], saved_ids_TK[:num_real])
    # ... padding rows fall back to the CURRENT native top-k ...
    with torch.no_grad():
        native_ids_TK = native(x_TD, padding_mask_T=padding_mask_T)[1]
    assert torch.equal(ids_TK[num_real:], native_ids_TK[num_real:])
    # ... and the recording really overrode the perturbed gate on real rows.
    assert not torch.equal(ids_TK[:num_real], native_ids_TK[:num_real])

    # Selected scores are the current scores gathered at the replayed IDs,
    # normalized and scaled exactly like the upstream router forward.
    torch.testing.assert_close(scores_TK, _expected_selected_scores(replay, x_TD, ids_TK))

    # The gate gradient equals an independent reference that gathers the
    # CURRENT scores at the replayed IDs (no detach, no replayed scores).
    ref_scores_TK = _expected_selected_scores(replay, x_TD, ids_TK)
    ref_grad = torch.autograd.grad((ref_scores_TK * weight_TK).sum(), replay.gate.weight)
    assert replay.gate.weight.grad is not None
    torch.testing.assert_close(replay.gate.weight.grad, ref_grad[0])

    assert state.consumed_layer_indices == (_ROUTER_LAYER,)
    assert not state.all_layers_consumed()


def test_router_notes_native_route_rows_after_computing_native_ids():
    """The replay forward itself populates the state's bounded route counters:
    at UNPERTURBED weights the recorded sets equal the native top-k sets (0
    mismatches, real rows only); after a gate perturbation the native sets on
    real rows move, so mismatches appear — bounded counts, never raw IDs."""
    native, replay, _ = _build_replay_pair()
    dim = native.gate.in_features
    num_tokens, num_real = 8, 5
    generator = torch.Generator().manual_seed(20261201)
    x_TD = torch.randn(num_tokens, dim, generator=generator)
    padding_mask_T = torch.arange(num_tokens) >= num_real

    with torch.no_grad():
        saved_ids_TK = native(x_TD)[1]
    routes = torch.full((num_tokens, _LAYERS, _TOP_K), -1, dtype=torch.int16)
    routes[:num_real, :, :] = saved_ids_TK[:num_real].unsqueeze(1)

    # 1. Replay at the SAME (recorded) weights: native and replay sets agree.
    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    with activate_replay(state):
        replay(x_TD, padding_mask_T=padding_mask_T)
    assert state.native_route_rows == num_real  # padding rows excluded
    assert state.native_mismatch_rows == 0
    assert state.native_mismatch_rate == 0.0

    # 2. Perturb the CURRENT gate: native top-k on real rows move.
    with torch.no_grad():
        replay.gate.weight.add_(0.2 * torch.randn(replay.gate.weight.shape, generator=generator))
    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    with activate_replay(state):
        replay(x_TD, padding_mask_T=padding_mask_T)
    assert state.native_route_rows == num_real
    assert 0 < state.native_mismatch_rows <= num_real
    assert state.native_mismatch_rate == pytest.approx(state.native_mismatch_rows / state.native_route_rows)


def test_all_zero_recorded_ids_are_valid_routing():
    """An all-expert-0 recording (whole array) is legal rollout data: it must
    replay verbatim through the real router forward — never treated as
    padding, never rejected — with scores/gradients on the current gate."""
    native, replay, _ = _build_replay_pair()
    dim = native.gate.in_features
    num_tokens = 4
    generator = torch.Generator().manual_seed(11)
    x_TD = torch.randn(num_tokens, dim, generator=generator)
    routes = torch.zeros(num_tokens, _LAYERS, _TOP_K, dtype=torch.int16)

    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    weight_TK = torch.randn(num_tokens, _TOP_K, generator=generator)
    with activate_replay(state):
        scores_TK, ids_TK, routing_map_TE = replay(x_TD)
    (scores_TK * weight_TK).sum().backward()

    assert (ids_TK == 0).all()  # replayed verbatim, not padding, not an error
    assert routing_map_TE[:, 0].all()
    torch.testing.assert_close(scores_TK, _expected_selected_scores(replay, x_TD, ids_TK))
    ref_scores_TK = _expected_selected_scores(replay, x_TD, ids_TK)
    ref_grad = torch.autograd.grad((ref_scores_TK * weight_TK).sum(), replay.gate.weight)
    torch.testing.assert_close(replay.gate.weight.grad, ref_grad[0])
    assert state.consumed_layer_indices == (_ROUTER_LAYER,)


def test_zero_expert_ids_in_distinct_rows_and_dense_columns_are_replayed():
    """Expert id 0 is a legal recorded index (never confused with padding),
    and an all-zero DENSE layer column (layer 0, never consumed by any
    transformed router) is carried along without effect."""
    native, replay, _ = _build_replay_pair()
    dim = native.gate.in_features
    num_tokens = 4
    generator = torch.Generator().manual_seed(11)
    x_TD = torch.randn(num_tokens, dim, generator=generator)
    routes = torch.zeros(num_tokens, _LAYERS, _TOP_K, dtype=torch.int16)
    # Distinct real rows that include expert 0; valid routing.
    routes[:, 1:, :] = torch.arange(_TOP_K, dtype=torch.int16).reshape(1, 1, _TOP_K)
    # Dense layer 0 keeps an all-zero column; no MoE router consumes it.

    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    with activate_replay(state):
        scores_TK, ids_TK, routing_map_TE = replay(x_TD)

    assert (ids_TK == torch.arange(_TOP_K, dtype=torch.int64)).all()
    assert routing_map_TE[:, : _TOP_K - 1].all()  # experts 0..4 selected
    torch.testing.assert_close(scores_TK, _expected_selected_scores(replay, x_TD, ids_TK))
    assert state.consumed_layer_indices == (_ROUTER_LAYER,)


def test_untransformed_router_stays_native_without_any_replay_state():
    """No global switch: a plain DeepSeekV3Router keeps working untouched."""
    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router

    model_cfg = _kimi_model_config()
    router = DeepSeekV3Router(model_cfg.layers[_ROUTER_LAYER].feed_forward.router)
    x_TD = torch.randn(3, router.gate.in_features)
    with torch.no_grad():
        ids_first = router(x_TD)[1]
        ids_second = router(x_TD)[1]
    assert torch.equal(ids_first, ids_second)
    assert current_replay_state() is None


def test_missing_replay_state_fails_loud():
    _, replay, _ = _build_replay_pair()
    x_TD = torch.randn(3, replay.gate.in_features)

    with pytest.raises(RuntimeError, match="active expert replay state"):
        replay(x_TD)
    assert current_replay_state() is None


def test_each_moe_layer_replays_its_own_column_exactly_once():
    """Layer->column alignment: every transformed router must return exactly
    its OWN routes column. Distinct per-layer columns discriminate an
    off-by-one column selection, which a consumption-only closure check
    cannot catch. One forward per layer also pins the exactly-once rule."""
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    indices = apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))
    routers = [ExpertReplayRouter(model_cfg.layers[i].feed_forward.router) for i in indices]
    num_tokens = 3
    generator = torch.Generator().manual_seed(13)
    x_TD = torch.randn(num_tokens, routers[0].gate.in_features, generator=generator)
    routes = _valid_routes(num_tokens)  # a distinct recorded column per layer
    state = ReplayState(routes=routes, expected_layer_indices=indices)

    with activate_replay(state):
        for router in routers:
            layer_index = router.replay_layer_index
            ids_TK = router(x_TD)[1]
            assert torch.equal(ids_TK, routes[:, layer_index, :].to(torch.int64))

    assert state.all_layers_consumed()
    assert state.consumed_layer_indices == _MOE_LAYER_INDICES
    assert state.unconsumed_layer_indices == ()


def test_repeated_consumption_fails_loud():
    _, replay, _ = _build_replay_pair()
    num_tokens = 3
    generator = torch.Generator().manual_seed(17)
    x_TD = torch.randn(num_tokens, replay.gate.in_features, generator=generator)
    state = ReplayState(routes=_valid_routes(num_tokens), expected_layer_indices=_MOE_LAYER_INDICES)

    with activate_replay(state):
        replay(x_TD)
        with pytest.raises(RuntimeError, match="exactly once"):
            replay(x_TD)


def test_unexpected_router_layer_fails_loud():
    """A transformed router whose layer is not in the state's expectation
    cannot consume an arbitrary column."""
    _, replay, _ = _build_replay_pair(layer_index=_ROUTER_LAYER)
    num_tokens = 3
    generator = torch.Generator().manual_seed(19)
    x_TD = torch.randn(num_tokens, replay.gate.in_features, generator=generator)
    state = ReplayState(routes=_valid_routes(num_tokens), expected_layer_indices=(1, 2, 3))

    with activate_replay(state):
        with pytest.raises(ValueError, match="not in this replay state"):
            replay(x_TD)


@pytest.mark.parametrize(
    "column_TK,match",
    [
        # Out-of-range expert ID (num_experts == 64).
        (torch.tensor([[64, 1, 2, 3, 4, 5]], dtype=torch.int16), "num_experts"),
        # Negative ID that is not the all -1 padding pattern.
        (torch.tensor([[-2, 1, 2, 3, 4, 5]], dtype=torch.int16), "non-negative"),
        # Mixed -1 and real IDs in one row.
        (torch.tensor([[7, -1, 2, 3, 4, 5]], dtype=torch.int16), "non-negative"),
        # Repeated IDs and all-expert-0 rows are legal data (see the
        # all-zero test), so they are deliberately absent here.
        # All -1 row is legal padding: asserted below, not here.
    ],
)
def test_invalid_recorded_ids_fail_loud(column_TK, match):
    _, replay, _ = _build_replay_pair()
    num_tokens = 4
    generator = torch.Generator().manual_seed(23)
    x_TD = torch.randn(num_tokens, replay.gate.in_features, generator=generator)
    routes = _valid_routes(num_tokens)
    routes[0, _ROUTER_LAYER, :] = column_TK[0]

    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)
    with activate_replay(state):
        with pytest.raises(ValueError, match=match):
            replay(x_TD)


def test_recorded_token_count_mismatch_fails_loud():
    _, replay, _ = _build_replay_pair()
    generator = torch.Generator().manual_seed(29)
    x_TD = torch.randn(4, replay.gate.in_features, generator=generator)
    state = ReplayState(routes=_valid_routes(5), expected_layer_indices=_MOE_LAYER_INDICES)

    with activate_replay(state):
        with pytest.raises(ValueError, match="token rows"):
            replay(x_TD)


def test_recorded_top_k_mismatch_fails_loud():
    _, replay, _ = _build_replay_pair()
    generator = torch.Generator().manual_seed(31)
    x_TD = torch.randn(4, replay.gate.in_features, generator=generator)
    bad = torch.randint(0, _NUM_EXPERTS, (4, _LAYERS, _TOP_K - 1), dtype=torch.int16)
    state = ReplayState(routes=bad, expected_layer_indices=_MOE_LAYER_INDICES)

    with activate_replay(state):
        with pytest.raises(ValueError, match="top-k"):
            replay(x_TD)


def test_recorded_routes_device_mismatch_fails_loud():
    """routes must live on the same device as the router scores; the engine
    (Task 4) owns moving them onto the input device before forward. A
    meta-device routes tensor exercises the check on any host without a
    second real device."""
    _, replay, _ = _build_replay_pair()
    generator = torch.Generator().manual_seed(37)
    x_TD = torch.randn(4, replay.gate.in_features, generator=generator)
    routes = torch.full((4, _LAYERS, _TOP_K), -1, dtype=torch.int16, device="meta")
    state = ReplayState(routes=routes, expected_layer_indices=_MOE_LAYER_INDICES)

    with activate_replay(state):
        with pytest.raises(ValueError, match="live on"):
            replay(x_TD)


# ---------------------------------------------------------------------------
# Config transformation (no upstream edits)
# ---------------------------------------------------------------------------


def test_transform_accepts_the_production_kimi_k2_7_model_spec():
    """Real production shape — the actual observed capture failure: the RL trainer
    resolves the model through ``titaninfra.engine.pretrain._load_model_spec``,
    whose ``KimiK25Model.Config`` carries exact upstream
    ``TokenChoiceTopKRouter.Config`` routers (not DeepSeekV3Router.Config).
    The transform must accept that type verbatim and leave the DeepSeek
    group-limit fields at their None defaults, so the native selection path
    is exactly the upstream base top-k."""
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _load_model_spec("kimi_k2_7", "Kimi-VL-A3B")
    first_router = model_cfg.layers[1].feed_forward.router
    assert type(first_router) is TokenChoiceTopKRouter.Config  # production invariant

    indices = apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))
    assert indices == _MOE_LAYER_INDICES

    for i in _MOE_LAYER_INDICES:
        new_cfg = model_cfg.layers[i].feed_forward.router
        assert type(new_cfg) is ExpertReplayRouter.Config
        assert new_cfg.replay_layer_index == i
        # Cloned from a plain TokenChoiceTopKRouter.Config: the DeepSeek
        # group-limit fields stay at their None defaults.
        assert new_cfg.num_expert_groups is None
        assert new_cfg.num_limited_groups is None

    # The built module is the replay router, and with the group fields at
    # None its NATIVE selection path (the DeepSeekV3Router implementation
    # with group limiting disabled) equals the upstream base router's —
    # compare the parent-class method directly since the replay override
    # requires an active state.
    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router

    replay_router = model_cfg.layers[1].feed_forward.router.build()
    assert type(replay_router) is ExpertReplayRouter
    assert replay_router.num_expert_groups is None
    assert replay_router.num_limited_groups is None
    base_router = TokenChoiceTopKRouter.Config(
        num_experts=first_router.num_experts,
        gate=first_router.gate,
        score_func=first_router.score_func,
        top_k=first_router.top_k,
        route_norm=first_router.route_norm,
        route_norm_epsilon=first_router.route_norm_epsilon,
        route_scale=first_router.route_scale,
    ).build()
    generator = torch.Generator().manual_seed(41)
    for _ in range(3):
        scores_TE = torch.rand(5, first_router.num_experts, generator=generator)
        assert torch.equal(
            DeepSeekV3Router._select_experts(replay_router, scores_TE),
            base_router._select_experts(scores_TE),
        )


def test_transform_swaps_exactly_the_kimi_moe_routers():
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    originals = {i: model_cfg.layers[i].feed_forward.router for i in _MOE_LAYER_INDICES}
    indices = apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))

    assert indices == _MOE_LAYER_INDICES
    assert len(indices) == 26
    for i in _MOE_LAYER_INDICES:
        new_cfg = model_cfg.layers[i].feed_forward.router
        # Exact class: the config now owns an ExpertReplayRouter.
        assert type(new_cfg) is ExpertReplayRouter.Config
        assert new_cfg.replay_layer_index == i
        # Every original init field is carried over (nothing silently dropped).
        for f in dataclasses.fields(originals[i]):
            assert getattr(new_cfg, f.name) == getattr(originals[i], f.name), (
                f"layers.{i}.feed_forward.router lost or changed field {f.name!r}"
            )
        # Nested configs are carried over by reference (shallow clone).
        assert new_cfg.gate is originals[i].gate
        assert type(new_cfg.score_func) is type(originals[i].score_func)
    # The dense first layer never owns a router and stays untouched.
    assert not hasattr(model_cfg.layers[0].feed_forward, "router")


def test_transform_rejects_aux_loss_routers():
    from torchtitan.models.common.aux_loss import AuxLoss

    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    router_cfg = model_cfg.layers[2].feed_forward.router
    router_cfg.aux_loss = AuxLoss.Config(coeff=1e-3)

    with pytest.raises(ValueError, match="auxiliary-loss"):
        apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))


def test_transform_rejects_unknown_router_subclass():
    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    class OddRouter(DeepSeekV3Router):
        # Own Config dataclass (upstream RoundRobinTokenChoiceTopKRouter
        # pattern): without it, OddRouter.Config IS DeepSeekV3Router.Config
        # and the exact-type rejection below could never trigger.
        @dataclasses.dataclass(kw_only=True, slots=True)
        class Config(DeepSeekV3Router.Config):
            pass

    model_cfg = _kimi_model_config()
    router_cfg = model_cfg.layers[2].feed_forward.router
    odd_cfg = OddRouter.Config(
        **{f.name: getattr(router_cfg, f.name) for f in dataclasses.fields(router_cfg) if f.init}
    )
    model_cfg.layers[2].feed_forward.router = odd_cfg

    with pytest.raises(ValueError, match="subclass"):
        apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))


def test_transform_rejects_missing_moe_layer_as_noncontiguous():
    """Dropping one MoE layer (dense replacement) leaves an index gap."""
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    model_cfg.layers[3].feed_forward = model_cfg.layers[0].feed_forward

    with pytest.raises(ValueError, match="contiguous"):
        apply_expert_replay_transform(model_cfg, ExpertReplayConfig(enabled=True))


@pytest.mark.parametrize(
    "spec,match",
    [
        (ExpertReplayConfig(enabled=True, top_k=5), "disagrees with the expert"),
        (ExpertReplayConfig(enabled=True, num_experts=63), "disagrees with the expert"),
        (ExpertReplayConfig(enabled=True, num_hidden_layers=26), "exceeds"),
    ],
)
def test_transform_rejects_spec_architecture_mismatch(spec, match):
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    with pytest.raises(ValueError, match=match):
        apply_expert_replay_transform(model_cfg, spec)


def test_transform_rejects_non_spec_objects():
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    with pytest.raises(ValueError, match="ExpertReplayConfig"):
        apply_expert_replay_transform(_kimi_model_config(), object())


def test_transform_rejects_unexpected_fqn_or_missing_parent():
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    router_cfg = DeepSeekV3Router.Config(
        num_experts=_NUM_EXPERTS,
        gate=HiMidLoLinear.Config(in_features=8, out_features=_NUM_EXPERTS),
        score_func=Sigmoid.Config(),
        top_k=_TOP_K,
    )
    entries = [("decoder.blocks.1.router", router_cfg, types.SimpleNamespace(), "router")]
    with pytest.raises(ValueError, match="layers.N.feed_forward.router"):
        apply_expert_replay_transform(_FakeConfig(entries), ExpertReplayConfig(enabled=True))

    root_only = [(("", router_cfg, None, None))]
    with pytest.raises(ValueError, match="layers.N.feed_forward.router"):
        apply_expert_replay_transform(_FakeConfig(root_only), ExpertReplayConfig(enabled=True))


def test_transform_rejects_duplicate_layer_indices():
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    def _entry():
        cfg = DeepSeekV3Router.Config(
            num_experts=_NUM_EXPERTS,
            gate=HiMidLoLinear.Config(in_features=8, out_features=_NUM_EXPERTS),
            score_func=Sigmoid.Config(),
            top_k=_TOP_K,
        )
        return ("layers.1.feed_forward.router", cfg, types.SimpleNamespace(), "router")

    first, second = _entry(), _entry()
    with pytest.raises(ValueError, match="duplicate"):
        apply_expert_replay_transform(_FakeConfig([first, second]), ExpertReplayConfig(enabled=True))


def test_transform_rejects_config_without_any_router():
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    with pytest.raises(ValueError, match="no"):
        apply_expert_replay_transform(_FakeConfig([]), ExpertReplayConfig(enabled=True))


def test_transform_rejects_an_already_transformed_config():
    """Applying the transform twice must fail loudly instead of stacking
    replay configs."""
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model_cfg = _kimi_model_config()
    spec = ExpertReplayConfig(enabled=True)
    apply_expert_replay_transform(model_cfg, spec)
    with pytest.raises(ValueError, match="subclass"):
        apply_expert_replay_transform(model_cfg, spec)


class _FakeConfig:
    """Minimal duck-typed model config exposing the traverse interface."""

    def __init__(self, entries):
        self._entries = entries

    def traverse(self, config_cls):
        return iter(self._entries)
