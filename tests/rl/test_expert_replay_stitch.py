"""RED-phase contract for the continuous multi-turn routed-experts stitch (R3 Task 5).

Expected production interface (``titaninfra.rl.expert_replay.stitch``):

* ``stitch_turn_artifacts(turns, *, num_layers, top_k)`` takes the existing
  :class:`~titaninfra.rl.types.Rollout` ``turns`` — every turn's
  ``Completion.routed_experts`` carrying one Task 1
  :class:`~titaninfra.rl.expert_replay.RoutedExpertsArtifact` — and returns ONE
  read-only C-contiguous NumPy array of shape ``(L - 1, num_layers, top_k)``
  where ``L`` is the length of the continuous multi-turn token stream the
  training bridge accumulates (turn 0 prompt + completion, then every EXTEND
  turn's ``prompt_token_ids[prefix_len:]`` + completion).

Row ownership: output row ``i`` is the routing of continuous input position
``i`` — exactly ``continuous_token_ids[:-1]``, never the loss field's ``[1:]``
shift. Turn 0 contributes ALL ``len(prompt0) + len(completion0) - 1`` artifact
rows; every later turn contributes the rows from the previous completion's
final-token boundary (row ``len(accumulated) - 1`` of its OWN artifact, since
the shared prefix repeats those positions) through its completion's
penultimate input row (its artifact's last row). Shared prefixes are never
duplicated and the previous turn's artifact never owns the boundary row — its
capture ends at its own penultimate input row.

Fail-loud contract (every violation raises ``ValueError`` before an array
exists): empty/non-``Turn`` input; non-positive ``num_layers``/``top_k``;
mixed artifact presence (all-or-none per turn — a rollout with NO artifacts
keeps the plain sample and never calls the stitch); a later turn that is not
``BridgeAction.EXTEND``, lacks ``prompt_prefix_len``, or whose
``prompt_token_ids[:prompt_prefix_len]`` diverges token-by-token from the
accumulated sequence; a missing prompt; assistant turns whose
``policy_version`` differs across turns; artifact row/layer/top-k shape
mismatch (padded or truncated captures included); mixed ``uint8``/``uint16``
dtypes; and forged artifacts whose recorded shape/dtype disagree with the
decoded payload or whose payload is not a rank-3 ``uint8``/``uint16`` array.
All-zero routing rows are LEGAL captured routing, never treated as missing.
"""

import ast
import base64
import io
from pathlib import Path

import numpy as np
import pytest

import titaninfra.rl.expert_replay.stitch as stitch_module
from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay import RoutedExpertsArtifact, decode_routed_experts
from titaninfra.rl.expert_replay.stitch import stitch_turn_artifacts
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

_LAYERS = 2
_TOP_K = 2


def _routing(rows: int, value: int, dtype=np.uint8) -> np.ndarray:
    return np.full((rows, _LAYERS, _TOP_K), value, dtype=dtype)


def _artifact(payload: np.ndarray) -> RoutedExpertsArtifact:
    """Encode a routing array through the real Task 1 wire decoder."""
    buffer = io.BytesIO()
    np.save(buffer, payload)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    spec = ExpertReplayConfig(
        enabled=True,
        num_hidden_layers=payload.shape[1],
        top_k=payload.shape[2],
        num_experts=64,
    )
    return decode_routed_experts(encoded, rows=payload.shape[0], spec=spec)


def _forged_artifact(
    payload: np.ndarray, *, shape=None, dtype=None
) -> RoutedExpertsArtifact:
    """Hand-build an artifact bypassing the wire decoder's cross-checks."""
    buffer = io.BytesIO()
    np.save(buffer, payload)
    return RoutedExpertsArtifact(
        data=buffer.getvalue(),
        shape=payload.shape if shape is None else shape,
        dtype=payload.dtype.name if dtype is None else dtype,
    )


def _completion(**overrides) -> Completion:
    kwargs = dict(
        token_ids=(12, 13),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=3,
        request_id="r1",
        message={"role": "assistant", "content": "4"},
    )
    kwargs.update(overrides)
    return Completion(**kwargs)


def _turn0(artifact=None, *, prompt_token_ids=(10, 11), **completion_overrides) -> Turn:
    return Turn(
        completion=_completion(routed_experts=artifact, **completion_overrides),
        prompt_token_ids=prompt_token_ids,
    )


def _turn1(
    artifact=None,
    *,
    prompt_token_ids=(10, 11, 12, 13, 14, 15),
    prompt_prefix_len=4,
    bridge_action="extend",
    **completion_overrides,
) -> Turn:
    completion_kwargs = dict(
        token_ids=(16, 17), behavior_logprobs=(-0.4, -0.5), request_id="r2"
    )
    completion_kwargs.update(completion_overrides)
    return Turn(
        completion=_completion(routed_experts=artifact, **completion_kwargs),
        prompt_token_ids=prompt_token_ids,
        prompt_prefix_len=prompt_prefix_len,
        bridge_action=bridge_action,
    )


def _turn2(artifact=None, **completion_overrides) -> Turn:
    completion_kwargs = dict(
        token_ids=(20, 21), behavior_logprobs=(-0.6, -0.7), request_id="r3"
    )
    completion_kwargs.update(completion_overrides)
    return Turn(
        completion=_completion(routed_experts=artifact, **completion_kwargs),
        prompt_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
        prompt_prefix_len=8,
        bridge_action="extend",
    )


def _rollout(turns) -> Rollout:
    return Rollout(
        sample_id="s1",
        policy_version=3,
        status=RolloutStatus.COMPLETED,
        turns=turns,
    )


def _two_turn_chain() -> tuple[Turn, Turn]:
    """P0=(10,11) C0=(12,13) then delta (14,15) + C1=(16,17).

    Continuous stream (10,11,12,13,14,15,16,17): L=8, so 7 stitched rows —
    artifact rows 3 (turn 0) + 4 (turn 1: 2 delta + 2 completion).
    """
    return (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2))),
    )


def _three_turn_chain() -> tuple[Turn, Turn, Turn]:
    """The two-turn chain plus delta (18,19) + C2=(20,21): L=12, 11 rows."""
    return (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2))),
        _turn2(_artifact(_routing(11, 3))),
    )


def _stitch(turns) -> np.ndarray:
    return stitch_turn_artifacts(turns, num_layers=_LAYERS, top_k=_TOP_K)


def _expected_rows(values: list[int]) -> np.ndarray:
    flat = np.array(values, dtype=np.uint8)
    return np.broadcast_to(flat[:, None, None], (len(values), _LAYERS, _TOP_K))


# ---------------------------------------------------------------------------
# Row ownership: single-turn degeneration, boundary rows, exact coverage
# ---------------------------------------------------------------------------


def test_single_turn_degenerates_to_the_full_artifact_rows():
    payload = np.arange(4 * _LAYERS * _TOP_K, dtype=np.uint8).reshape(4, _LAYERS, _TOP_K)
    turns = (
        _turn0(
            _artifact(payload),
            token_ids=(12, 13, 14),
            behavior_logprobs=(-0.2, -0.3, -0.4),
        ),
    )
    stitched = _stitch(turns)
    assert stitched.shape == (4, _LAYERS, _TOP_K)
    assert stitched.dtype == np.uint8
    np.testing.assert_array_equal(stitched, payload)


def test_two_turn_chain_takes_the_boundary_row_from_the_next_turn():
    stitched = _stitch(_two_turn_chain())

    assert stitched.shape == (7, _LAYERS, _TOP_K)
    np.testing.assert_array_equal(stitched, _expected_rows([1, 1, 1, 2, 2, 2, 2]))
    # Row 3 describes the LAST token of completion 0 (continuous position 3).
    # Turn 0's artifact ends at its own penultimate input row, so only turn 1's
    # capture owns that boundary row — value 2, never a duplicated value 1.
    np.testing.assert_array_equal(stitched[3], np.full((_LAYERS, _TOP_K), 2, dtype=np.uint8))


def test_three_turn_chain_covers_every_continuous_position_exactly_once():
    stitched = _stitch(_three_turn_chain())

    # Continuous stream (10..21) has L=12 tokens: exactly L-1 rows, each turn's
    # shared prefix rows dropped (turn 1 keeps 4 of 7, turn 2 keeps 4 of 11).
    assert stitched.shape == (11, _LAYERS, _TOP_K)
    np.testing.assert_array_equal(
        stitched, _expected_rows([1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    )


def test_turn_zero_rows_keep_wire_order_without_the_loss_shift():
    payload0 = np.arange(3 * _LAYERS * _TOP_K, dtype=np.uint8).reshape(3, _LAYERS, _TOP_K)
    turns = (_turn0(_artifact(payload0)), _turn1(_artifact(_routing(7, 60))))

    stitched = _stitch(turns)

    # Output row 0 is the routing of the FIRST prompt token: artifact row 0,
    # not row 1 — routing rows never take the loss field's [1:] shift.
    np.testing.assert_array_equal(stitched[:3], payload0)
    np.testing.assert_array_equal(stitched[3:], _routing(4, 60))


def test_empty_delta_and_single_token_completion_still_contribute_the_boundary_row():
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(
            _artifact(_routing(4, 2)),
            token_ids=(16,),
            behavior_logprobs=(-0.4,),
            prompt_token_ids=(10, 11, 12, 13),
            prompt_prefix_len=4,
        ),
    )
    stitched = _stitch(turns)
    # Stream (10,11,12,13,16): L=5 -> 4 rows; turn 1 owns only the boundary row.
    assert stitched.shape == (4, _LAYERS, _TOP_K)
    np.testing.assert_array_equal(stitched, _expected_rows([1, 1, 1, 2]))


def test_row_count_matches_the_training_bridge_stream_including_masked_spans():
    from titaninfra.rl.training import rollout_to_training_sample

    sample = rollout_to_training_sample(_rollout(turns=(_turn0(), _turn1(), _turn2())), 1.0)
    stitched = _stitch(_three_turn_chain())

    # The bridge stream has prompt/delta positions with loss_mask False, yet
    # routing covers them: rows == token count - 1, not masked count - 1.
    assert not sample.loss_mask.all()
    assert sample.token_ids.size == 12
    assert stitched.shape[0] == sample.token_ids.size - 1


def test_mask_and_provenance_do_not_change_routing_coverage():
    behavior = _stitch(_two_turn_chain())
    rendered = _stitch(
        (
            _turn0(_artifact(_routing(3, 1))),
            _turn1(_artifact(_routing(7, 2)), provenance="rendered"),
        )
    )
    np.testing.assert_array_equal(behavior, rendered)


def test_accepts_rollout_turns_and_lists():
    rollout = _rollout(turns=_two_turn_chain())
    from_rollout = _stitch(rollout.turns)
    from_list = _stitch(list(_two_turn_chain()))
    np.testing.assert_array_equal(from_rollout, from_list)
    np.testing.assert_array_equal(from_rollout, _expected_rows([1, 1, 1, 2, 2, 2, 2]))


def test_uint16_artifacts_stitch_to_uint16():
    turns = (
        _turn0(_artifact(_routing(3, 1, dtype=np.uint16))),
        _turn1(_artifact(_routing(7, 2, dtype=np.uint16))),
    )
    stitched = _stitch(turns)
    assert stitched.dtype == np.uint16
    np.testing.assert_array_equal(
        stitched,
        np.broadcast_to(
            np.array([1, 1, 1, 2, 2, 2, 2], dtype=np.uint16)[:, None, None],
            (7, _LAYERS, _TOP_K),
        ),
    )


def test_all_zero_routing_rows_are_legal_captures():
    turns = (_turn0(_artifact(_routing(3, 0))), _turn1(_artifact(_routing(7, 0))))
    stitched = _stitch(turns)
    assert stitched.shape == (7, _LAYERS, _TOP_K)
    assert stitched.dtype == np.uint8
    assert not stitched.any()


def test_stitched_output_is_read_only_c_contiguous_and_fresh():
    chain = _two_turn_chain()
    stitched = _stitch(chain)

    assert not stitched.flags.writeable
    assert stitched.flags.c_contiguous
    with pytest.raises(ValueError):
        stitched[0, 0, 0] = 9
    for turn in chain:
        assert not np.shares_memory(stitched, turn.completion.routed_experts.to_numpy())


def test_stitch_does_not_mutate_the_captured_artifacts():
    chain = _two_turn_chain()
    before = [turn.completion.routed_experts.to_numpy().copy() for turn in chain]
    _stitch(chain)
    for turn, snapshot in zip(chain, before, strict=True):
        np.testing.assert_array_equal(turn.completion.routed_experts.to_numpy(), snapshot)


def _fortran_artifact(payload: np.ndarray) -> RoutedExpertsArtifact:
    """A hand-made artifact whose ``.npy`` payload is Fortran-order.

    The production wire decoder re-serializes C-contiguous, so only a
    hand-built record can carry an F-order payload; ``np.load`` preserves the
    stored order, so the stitch must normalize it explicitly.
    """
    buffer = io.BytesIO()
    np.save(buffer, np.asfortranarray(payload))
    return RoutedExpertsArtifact(
        data=buffer.getvalue(),
        shape=payload.shape,
        dtype=payload.dtype.name,
    )


def test_fortran_order_artifacts_stitch_to_c_contiguous_with_unchanged_values():
    """Hand-made F-order payloads normalize to the same C-contiguous output."""
    c_chain = _two_turn_chain()
    f_chain = (
        _turn0(_fortran_artifact(_routing(3, 1))),
        _turn1(_fortran_artifact(_routing(7, 2))),
    )
    assert not f_chain[0].completion.routed_experts.to_numpy().flags.c_contiguous

    from_f = _stitch(f_chain)
    from_c = _stitch(c_chain)

    assert from_f.flags.c_contiguous
    assert not from_f.flags.writeable
    assert from_f.dtype == from_c.dtype
    np.testing.assert_array_equal(from_f, from_c)
    for turn in f_chain:
        assert not np.shares_memory(from_f, turn.completion.routed_experts.to_numpy())


def test_single_turn_fortran_order_artifact_stitches_to_c_contiguous():
    payload = np.arange(3 * _LAYERS * _TOP_K, dtype=np.uint8).reshape(3, _LAYERS, _TOP_K)
    stitched = _stitch((_turn0(_fortran_artifact(payload)),))
    assert stitched.flags.c_contiguous
    assert not stitched.flags.writeable
    np.testing.assert_array_equal(stitched, payload)


def test_stitch_module_imports_no_backends():
    banned = {"monarch", "torchstore", "verl", "vllm", "torch"}
    tree = ast.parse(
        Path(stitch_module.__file__).read_text(encoding="utf-8"),
        filename=str(stitch_module.__file__),
    )
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            roots = [node.module.split(".")[0]]
        else:
            continue
        violations.extend(root for root in roots if root in banned)
    assert not violations, f"stitch must stay NumPy-only, found imports: {violations}"


# ---------------------------------------------------------------------------
# Fail-loud input and combination validation
# ---------------------------------------------------------------------------


def test_empty_turns_are_rejected():
    with pytest.raises(ValueError, match="at least one turn"):
        _stitch(())


def test_non_turn_entries_are_rejected():
    with pytest.raises(ValueError, match="Turn"):
        _stitch((_turn0(_artifact(_routing(3, 1))), _completion()))


@pytest.mark.parametrize("value", (0, -1, True, 2.0, "2"))
def test_num_layers_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="num_layers"):
        stitch_turn_artifacts(_two_turn_chain(), num_layers=value, top_k=_TOP_K)


@pytest.mark.parametrize("value", (0, -1, True, 2.0, "2"))
def test_top_k_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="top_k"):
        stitch_turn_artifacts(_two_turn_chain(), num_layers=_LAYERS, top_k=value)


def test_all_missing_artifacts_are_rejected():
    with pytest.raises(ValueError, match="all-or-none"):
        _stitch((_turn0(), _turn1()))


@pytest.mark.parametrize("missing", (0, 1))
def test_mixed_artifact_presence_is_rejected(missing):
    turns = [_turn0(_artifact(_routing(3, 1))), _turn1(_artifact(_routing(7, 2)))]
    turns[missing] = (_turn0(), _turn1())[missing]
    with pytest.raises(ValueError, match="all-or-none"):
        _stitch(tuple(turns))


@pytest.mark.parametrize("bridge_action", (None, "full_render", "reject"))
def test_non_extend_later_turns_are_rejected(bridge_action):
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2)), bridge_action=bridge_action),
    )
    with pytest.raises(ValueError, match="EXTEND"):
        _stitch(turns)


def test_missing_prompt_prefix_len_is_rejected():
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2)), prompt_prefix_len=None),
    )
    with pytest.raises(ValueError, match="prompt_prefix_len"):
        _stitch(turns)


@pytest.mark.parametrize("prompt_prefix_len", (0, 3, 5))
def test_wrong_prompt_prefix_len_is_rejected(prompt_prefix_len):
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2)), prompt_prefix_len=prompt_prefix_len),
    )
    with pytest.raises(ValueError, match="prefix"):
        _stitch(turns)


def test_prefix_token_mismatch_is_rejected_token_by_token():
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2)), prompt_token_ids=(10, 11, 12, 99, 14, 15)),
    )
    with pytest.raises(ValueError, match="prefix"):
        _stitch(turns)


def test_missing_prompt_token_ids_on_turn_zero_is_rejected():
    turns = (_turn0(_artifact(_routing(1, 1)), prompt_token_ids=()),)
    with pytest.raises(ValueError, match="prompt_token_ids"):
        _stitch(turns)


def test_missing_prompt_token_ids_on_a_later_turn_is_rejected():
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(
            _artifact(_routing(7, 2)), prompt_token_ids=(), prompt_prefix_len=0
        ),
    )
    with pytest.raises(ValueError, match="prompt_token_ids"):
        _stitch(turns)


def test_policy_version_mismatch_across_turns_is_rejected():
    turns = (
        _turn0(_artifact(_routing(3, 1))),
        _turn1(_artifact(_routing(7, 2)), policy_version=4),
    )
    with pytest.raises(ValueError, match="policy_version"):
        _stitch(turns)


# ---------------------------------------------------------------------------
# Fail-loud artifact validation: rows, shape, dtype, forged metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", (2, 5))
def test_artifact_row_count_mismatch_is_rejected(rows):
    # rows=5 is a PADDED capture (turn 0 owns exactly 3 rows): padding is
    # never mixed into the stitch; rows=2 is a truncated capture.
    turns = (_turn0(_artifact(_routing(rows, 1))), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="shape"):
        _stitch(turns)


@pytest.mark.parametrize("shape", ((3, 3, 2), (3, 2, 3)))
def test_artifact_layer_or_top_k_mismatch_is_rejected(shape):
    payload = np.full(shape, 1, dtype=np.uint8)
    turns = (_turn0(_artifact(payload)), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="shape"):
        _stitch(turns)


def test_later_turn_artifact_row_count_is_checked_against_its_own_prompt():
    # Turn 1's artifact must have len(prompt1) + len(completion1) - 1 = 7 rows;
    # a capture of turn 0's extent (3 rows) is rejected, not silently sliced.
    turns = (_turn0(_artifact(_routing(3, 1))), _turn1(_artifact(_routing(3, 2))))
    with pytest.raises(ValueError, match="shape"):
        _stitch(turns)


def test_mixed_dtypes_across_turns_are_rejected():
    turns = (
        _turn0(_artifact(_routing(3, 1, dtype=np.uint8))),
        _turn1(_artifact(_routing(7, 2, dtype=np.uint16))),
    )
    with pytest.raises(ValueError, match="dtype"):
        _stitch(turns)


def test_recorded_shape_disagreeing_with_the_payload_is_rejected():
    artifact = _forged_artifact(_routing(3, 1), shape=(99, _LAYERS, _TOP_K))
    turns = (_turn0(artifact), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="disagrees"):
        _stitch(turns)


def test_recorded_dtype_disagreeing_with_the_payload_is_rejected():
    artifact = _forged_artifact(_routing(3, 1), dtype="uint16")
    turns = (_turn0(artifact), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="disagrees"):
        _stitch(turns)


def test_forged_non_wire_payload_dtype_is_rejected():
    artifact = _forged_artifact(np.zeros((3, _LAYERS, _TOP_K), dtype=np.int32), dtype="uint8")
    turns = (_turn0(artifact), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="dtype"):
        _stitch(turns)


def test_forged_rank_two_payload_is_rejected():
    artifact = _forged_artifact(np.zeros((3, _LAYERS), dtype=np.uint8), shape=(3, _LAYERS, 1))
    turns = (_turn0(artifact), _turn1(_artifact(_routing(7, 2))))
    with pytest.raises(ValueError, match="rank-3"):
        _stitch(turns)
