import json

import pytest

from titaninfra.rl.diagnostics.parquet import (
    RolloutParquetWriter,
    iter_rollout_records,
    verified_rollout_parts,
)
from titaninfra.rl.diagnostics.rollouts import pairing_records
from titaninfra.rl.spec_decode import SpecDecodeMetrics
from titaninfra.rl.trainer import _append_rollout_records
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, Turn

_KEY = "spec_decode_metrics"
_ZERO = {
    "num_spec_tokens": 2,
    "num_spec_steps": 0,
    "num_draft_tokens": 0,
    "num_verified_draft_tokens": None,
    "num_accepted_draft_tokens": 0,
    "acceptance_histogram": [0, 0, 0],
}
_ACCEPTED = {
    "num_spec_tokens": 2,
    "num_spec_steps": 2,
    "num_draft_tokens": 4,
    "num_verified_draft_tokens": 4,
    "num_accepted_draft_tokens": 3,
    "acceptance_histogram": [0, 1, 1],
}


def _rollout(request_id, payload=None):
    completion = Completion(
        token_ids=(3, 4),
        behavior_logprobs=(-0.5, -0.75),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": "answer"},
        request_id=request_id,
        spec_decode_metrics=None if payload is None else SpecDecodeMetrics.from_payload(payload),
    )
    return Rollout("sample", 0, RolloutStatus.COMPLETED, (Turn(completion, (1, 2)),))


@pytest.fixture
def mixed_group():
    return RolloutGroup(
        "mixed",
        "sample",
        (
            _rollout("zero", _ZERO),
            _rollout("absent"),
            _rollout("accepted", _ACCEPTED),
            Rollout("sample", 0, RolloutStatus.ERROR_INFRA, ()),
        ),
    )


def _assert_mixed_rows(rows):
    assert [row["request_id"] for row in rows] == ["zero", "absent", "accepted", None]
    assert rows[0][_KEY] == _ZERO
    assert _KEY not in rows[1]
    assert rows[2][_KEY] == _ACCEPTED
    assert _KEY not in rows[3]


def test_spec_decode_metrics_rollout_jsonl(tmp_path, mixed_group):
    _append_rollout_records(tmp_path, (mixed_group,), record_artifacts=False)
    rows = [json.loads(line) for line in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
    _assert_mixed_rows(rows)
    assert all(_KEY not in row for row in pairing_records([mixed_group]))


@pytest.mark.parametrize("prompt_mode", ["full", "delta"])
def test_spec_decode_metrics_parquet_mixed_delivery(tmp_path, mixed_group, prompt_mode):
    pq = pytest.importorskip("pyarrow.parquet")
    legacy = RolloutGroup("legacy", "sample", (_rollout("legacy-request"),))
    writer = RolloutParquetWriter(tmp_path, capacity=2, prompt_mode=prompt_mode)
    writer.submit(1, (mixed_group,))
    writer.submit(2, (legacy,))
    writer.close()

    mixed_part, legacy_part = verified_rollout_parts(tmp_path, expected_steps=[1, 2])
    assert _KEY in pq.read_schema(mixed_part).names
    assert _KEY not in pq.read_schema(legacy_part).names
    rows = list(iter_rollout_records(tmp_path, expected_steps=[1, 2]))
    _assert_mixed_rows(rows[:4])
    assert rows[4]["request_id"] == "legacy-request"
    assert _KEY not in rows[4]
    assert [row["prompt_token_ids"] for row in rows] == [[1, 2], [1, 2], [1, 2], [], [1, 2]]
