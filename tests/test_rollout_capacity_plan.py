"""Verify one training draw against the managed TP1 server configuration on CPU."""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import (
    _DATASET_PATH,
    _algorithm,
    _generator,
    _make_config,
    _resources,
    _rollout,
    _train,
)
from titaninfra.config import ClusterConfig, ColocatedGPUConfig, EvaluationConfig, preflight
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN


def _check(config, *, backlog):
    before = config.model_dump_json()
    report = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=8))
    candidate = report.require_valid()
    cap = candidate.inputs.rollout_capacity
    assert candidate.inputs.rollout_slots == config.train.global_batch_size
    assert cap.serving_replicas == len(candidate.allocation.generator_device_ids)
    summary = report.summary()
    assert "rollout" in summary and f"max_num_seqs={cap.max_num_seqs}" in summary
    assert f"credit_backlog={backlog}" in summary
    payload = report.to_json()
    assert json.loads(payload)["candidates"][0]["inputs"]["rollout_capacity"] == asdict(cap)
    for secret in ("private-endpoint", "cache-secret", "73945824169937", "/private/run"):
        assert secret not in summary and secret not in payload

    from titaninfra.rl.runtime.monarch import _replica_generator_config

    for index in range(cap.serving_replicas):
        server = _replica_generator_config(config, index)
        assert server.gpu_memory_utilization == candidate.allocation.gpu_memory_utilization[index]
        assert server.max_num_seqs == cap.max_num_seqs
        assert server.max_num_batched_tokens == cap.max_num_batched_tokens
        assert server.max_tokens == cap.max_response_tokens
        assert (server.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN) == cap.max_model_len
    assert config.model_dump_json() == before
    return cap


def test_global_pool_rounds_up_per_server_without_inflating_the_shared_budget():
    config = _make_config(
        train=_train(global_batch_size=8, seq_len=4096, dump_folder="/private/run"),
        algorithm=_algorithm(num_prompts_per_step=4),
        resources=_resources(
            generator_gpus=3, global_rollout_pool=True, max_concurrent_rollouts=7, max_concurrent_rollout_groups=4
        ),
        generator=_generator(base_url="http://private-endpoint:18090", cache_salt="cache-secret"),
        rollout=_rollout(max_prompt_tokens=768, max_response_tokens=384),
    )
    cap = _check(config, backlog="possible")
    assert asdict(cap) == {
        "serving_replicas": 3,
        "rollout_workers": 1,
        "ready_groups": 4,
        "request_limit": 7,
        "global_credits": 7,
        "credits_per_replica": 3,
        "max_num_seqs": 3,
        "max_num_batched_tokens": None,
        "max_model_len": DEFAULT_SERVER_MAX_MODEL_LEN,
        "max_prompt_tokens": 768,
        "max_response_tokens": 384,
        "credit_backlog_possible": True,
    }
    assert config.generator.max_num_seqs is None
    with pytest.raises(FrozenInstanceError):
        cap.ready_groups = 5


def test_partial_sharing_uses_all_servers_and_caps_ready_groups_at_the_training_draw():
    config = _make_config(
        resources=ColocatedGPUConfig(
            gpus=4, trainer_gpus=2, global_rollout_pool=True, max_concurrent_rollouts=4, max_concurrent_rollout_groups=7
        ),
        evaluation=EvaluationConfig(dataset=_DATASET_PATH, sample_count=7, dataset_kwargs={"seed": 73945824169937}),
        generator=_generator(max_num_seqs=5, max_num_batched_tokens=32, max_model_len=1280),
    )
    cap = _check(config, backlog="none")
    assert (cap.serving_replicas, cap.ready_groups) == (4, 2)
    assert (cap.global_credits, cap.credits_per_replica, cap.max_num_seqs) == (4, 1, 5)
    assert (cap.max_num_batched_tokens, cap.max_model_len) == (32, 1280)
    assert cap.credit_backlog_possible is False  # Equality admits every sibling.


def test_independent_workers_expose_request_limit_without_claiming_shared_credits():
    config = _make_config(resources=_resources(generator_gpus=3, rollout_workers=2, max_concurrent_rollouts=5))
    cap = _check(config, backlog="independent")
    assert (cap.ready_groups, cap.rollout_workers, cap.request_limit, cap.max_num_seqs) == (1, 2, 5, 2)
    assert cap.global_credits is cap.credits_per_replica is cap.credit_backlog_possible is None


@pytest.mark.parametrize(
    "edit, reason",
    [
        ({"train": {"global_batch_size": 6}}, r"train\.global_batch_size.*2 \* 2"),
        ({"resources": {"rollout_workers": 2}}, r"global_rollout_pool.*exactly one"),
        ({"generator": {"max_num_seqs": 2}}, r"max_num_seqs=2.*at least 3.*max_concurrent_rollouts=7"),
        ({"generator": {"max_num_batched_tokens": 2}}, r"max_num_batched_tokens=2.*max_num_seqs=3"),
        ({"generator": {"max_num_seqs": 5, "max_num_batched_tokens": 4}}, r"max_num_batched_tokens=4.*max_num_seqs=5"),
    ],
)
def test_invalid_capacity_edits_fail_before_planning(edit, reason):
    config = _make_config(resources=_resources(generator_gpus=3, global_rollout_pool=True, max_concurrent_rollouts=7))
    with pytest.raises(ValidationError, match=reason):
        config.model_copy(update=edit)


def test_admission_recomputes_rollout_capacity_even_with_a_valid_checksum(tmp_path, monkeypatch):
    from titaninfra.planning.admission import admit, bind_report
    from titaninfra.planning.plan import digest

    config = _make_config(resources=_resources(global_rollout_pool=True, max_concurrent_rollouts=4))
    report = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=8))
    path = tmp_path / "plan.json"
    path.write_text(report.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    candidate, _ = bind_report(rl=config)
    assert candidate.inputs == report.require_valid().inputs

    for key, value in (("max_num_seqs", 5), ("credit_backlog_possible", 0), ("serving_replicas", 2), (None, None)):
        payload = json.loads(report.to_json())
        payload.pop("sha256")
        inputs = payload["candidates"][0]["inputs"]
        if key is None:
            inputs.pop("rollout_capacity")
        else:
            inputs["rollout_capacity"][key] = value
        path.write_text(json.dumps({**payload, "sha256": digest(payload)}))
        if key in ("serving_replicas", None):
            with pytest.raises(ValueError, match="rollout capacity"):
                admit(path, nodes="1", gpus_per_node=8, controller=True)
        else:
            with pytest.raises(ValueError, match="Worker inputs"):
                bind_report(rl=config)
