"""Native per-request counters across generator launch, transport and the turn ledger."""

import asyncio
import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

from tests.rl._dspark_test_support import _factory_config
from tests.rl._dspark_test_support import snapshots as snapshots
from tests.rl.vllm_response_support import _config, _FakeTransport, _tokens_response
from titaninfra.config import RLConfig
from titaninfra.rl.agent.ledger import TurnLedger
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.runtime.monarch import _default_generator_server_spec
from titaninfra.rl.types import RolloutStatus, RubricOutput, Turn

_FLAG = "--per-request-spec-decode-metrics"
_COUNTS = {
    "num_spec_tokens": 2,
    "num_spec_steps": 1,
    "num_draft_tokens": 2,
    "num_verified_draft_tokens": 2,
    "num_accepted_draft_tokens": 0,
    "acceptance_histogram": [1, 0, 0],
}


def _generate(**extra):
    body = _tokens_response(request_id="generate-tokens-req-1") | extra
    transport = _FakeTransport(HttpResponse(status=200, headers={}, body=json.dumps(body).encode()))
    client = VLLMGenerateClient(_config(seed=123), transport=transport, detokenize=lambda _: "answer")
    return asyncio.run(client.generate("req-1", (5, 6)))


def test_request_summary_survives_sqlite_without_changing_the_action(tmp_path):
    reference = _generate()
    observed = _generate(metrics={"speculative_decoding": {**_COUNTS, "draft_acceptance_rate": 0.0}})
    assert observed.spec_decode_metrics.to_dict() == _COUNTS
    assert replace(observed, spec_decode_metrics=None, wall_time_ms=reference.wall_time_ms) == reference
    assert observed.request_id == "req-1"
    ledger = TurnLedger(tmp_path / "episode.sqlite")
    ledger.plan("s", "sample", observed.policy_version)
    ledger.claim("s", 0, observed.request_id)
    turn = Turn(observed, prompt_token_ids=(5, 6))
    ledger.commit("s", turn, status=RolloutStatus.COMPLETED, reward=RubricOutput(reward=1.0))
    restored = TurnLedger(ledger.path).load("s").turns[0].completion
    assert restored.spec_decode_metrics.to_dict() == _COUNTS
    assert restored == observed


@pytest.mark.parametrize("extra", [{}, {"metrics": None}, {"metrics": {}}, {"metrics": {"speculative_decoding": None}}])
def test_unobserved_request_does_not_imply_zero_acceptance(extra):
    assert _generate(**extra).spec_decode_metrics is None


@pytest.mark.parametrize(
    "metrics",
    [
        [],
        {"speculative_decoding": 0},
        {"speculative_decoding": {}},
        {"speculative_decoding": {**_COUNTS, "num_accepted_draft_tokens": True}},
    ],
)
def test_invalid_request_summary_is_not_used(metrics):
    with pytest.raises(VLLMResponseError, match="req-1.*metrics"):
        _generate(metrics=metrics)


@pytest.mark.parametrize("sink", ["record_rollouts", "rollout_parquet"])
@pytest.mark.parametrize("mode", ["factory", "online"])
def test_server_summary_requires_effective_logging(tmp_path, snapshots, sink, mode):
    raw, converted = snapshots
    config = _factory_config(tmp_path, mode=mode, mtp=raw if mode == "online" else None)
    data = config.model_dump()
    log = data["train"]["logging"]
    assert "spec_decode_metrics" not in log.setdefault("rl", {})
    for logging, collect, expected in ((True, False, False), (False, True, False), (True, True, True)):
        log["enabled"] = logging
        log["rl"].update(spec_decode_metrics=collect, record_rollouts=False, rollout_parquet=False)
        log["rl"][sink] = True
        resolved = RLConfig.model_validate(data)
        for replica in (0, 1):
            command, _, _ = _default_generator_server_spec(resolved, str(converted), replica, factory_draft=(raw, {}))
            assert command.count(_FLAG) == int(expected)
            if expected:
                assert command[command.index(_FLAG) + 1] == "summary"


@pytest.mark.parametrize(
    ("mode", "capture", "flag"), [(None, True, True), ("factory", False, True), ("factory", True, 1)]
)
def test_summary_rejects_unusable_configuration(tmp_path, mode, capture, flag):
    data = _factory_config(tmp_path, mode=mode).model_dump()
    data["train"]["logging"].setdefault("rl", {}).update(
        spec_decode_metrics=flag, record_rollouts=capture, rollout_parquet=False
    )
    with pytest.raises(ValidationError, match="spec_decode_metrics"):
        RLConfig.model_validate(data)
