"""Synthetic canaries and fixed actions. No deployed servers or GPU claims."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from tests.rl.public_config_fixtures import _algorithm, _make_config
from tests.rl.test_lora_publication import REPLICAS, _cold, _fanout, _receipt, _step, _trainer
from tests.test_lora_checkpoint import LORA
from titaninfra.diagnostics import lora_publication as audit
from titaninfra.diagnostics.rl_attention import PolicyEvidence
from titaninfra.rl.diagnostics.lance_records import LanceDraw
from titaninfra.rl.lora_publication import merged_lora_publication, verify_merged_publication
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, Turn


def test_capability_uses_registered_projection_and_active_slot_not_flag(tmp_path, monkeypatch):
    source = tmp_path / "vllm"
    source.write_bytes(b"stand-in")
    monkeypatch.setattr(audit, "_BACKEND", {"vllm": hashlib.sha256(source.read_bytes()).hexdigest()})
    monkeypatch.setattr(
        audit.importlib.metadata, "distribution", lambda _: NS(version="0.35.0", locate_file=lambda _: tmp_path)
    )
    runner = NS(lora_config=object(), add_lora=lambda _: pytest.fail("readback cannot activate an adapter"))

    def probe():
        return audit.inspect_incremental_worker(runner, projections=("projection", "experts"), adapter_id=7)

    assert probe()["manager"] is False
    weights = NS(lora_a=torch.empty(2, 8), lora_b=torch.empty(8, 2))
    manager = NS(
        lora_index_to_id=[None, 7],
        list_adapters=lambda: {7: object()},
        _is_3d_moe_model=False,
        _enable_moe_shared_loras=False,
        _enable_mixed_moe_lora_format=True,
        modules={"projection": object(), "experts": object()},
        _get_lora_layer_weights=lambda _, path: weights if path == "projection" else None,
    )
    runner.lora_manager = NS(_adapter_manager=manager)
    runner.list_loras = lambda: {7}
    result = probe()
    assert result["active_slot"] == 1 and result["missing"] == ["experts"]
    assert result["projections"]["projection"]["a"] == [2, 8]
    assert not result["incremental_verified"]
    manager.lora_index_to_id[0] = 7
    with pytest.raises(ValueError, match="Inconsistent"):
        probe()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="audited"):
        probe()


def _action(snapshot, request, *, born=False, **changes):
    version = 0 if born else snapshot.version
    action = Completion(
        (3, 4),
        (-1.0, -2.0),
        "stop",
        version,
        {"role": "assistant", "content": ""},
        request,
        cache_salt=None if born else audit.cache_salt(snapshot, request),
        cached_tokens=0,
        weight_version_spans=((0, 2, version),),
        sampling_seed=71,
    )
    turn = Turn(replace(action, **changes), (1, 2))
    return Rollout("sample", version, RolloutStatus.COMPLETED, (turn,))


@pytest.fixture
def published(monkeypatch):
    model, options = _trainer()
    before = merged_lora_publication(model, LORA, version=1, **options)
    evidence = _receipt(before, _fanout(before, monkeypatch), _cold(model), previous=0)
    resident = verify_merged_publication(before, **evidence)
    _step(model, options["optimizers"])
    after = merged_lora_publication(model, LORA, version=2, **options)
    return before, after, resident


def test_every_receiver_needs_fresh_request_without_reused_cache(published):
    before, after, resident = published
    policy = PolicyEvidence(1, resident, "b" * 64, 1.0)
    cold = (replace(policy, version=0), _action(before, "born", born=True))
    assert audit.cache_salt(before, "same") != audit.cache_salt(after, "same")
    requests = {name: (policy, _action(before, name)) for name in REPLICAS}

    def check():
        return audit.verify_first_requests(
            before,
            receivers=REPLICAS,
            requests=requests,
            cold=cold,
            previous_requests={"old"},
            resident_sha256=resident,
        )

    result = check()
    assert set(result) == set(REPLICAS) and all(row["mae"] == 0 for row in result.values())
    for request, changes in (
        ("old", {}),
        ("first", {}),
        ("second", {"cached_tokens": 1}),
        ("second", {"cached_tokens": None}),
        ("second", {"cache_salt": audit.cache_salt(after, "second")}),
        ("second", {"weight_version_spans": ()}),
        ("second", {"sampling_seed": 72}),
        ("second", {"token_ids": (4, 3)}),
    ):
        requests["second"] = policy, _action(before, request, **changes)
        with pytest.raises(ValueError):
            check()
    complete = _action(before, "second")
    first = complete.turns[0]
    early = replace(first, completion=replace(first.completion, finish_reason="length", request_id="prior"))
    requests["second"] = policy, replace(complete, turns=(early, first))
    with pytest.raises(ValueError, match="complete trajectory"):
        check()
    del requests["second"]
    with pytest.raises(ValueError, match="Missing"):
        check()


def test_committed_actions_match_exact_supervision_and_same_version(published):
    before, after, resident = published
    policy = PolicyEvidence(1, resident, "c" * 64, 1.0)
    config = _make_config(algorithm=_algorithm(expert_replay={"enabled": False}))
    groups = []
    rows = {}
    for name in ("g0", "g1"):
        siblings = tuple(_action(before, f"{name}-{i}") for i in range(2))
        groups.append(RolloutGroup(name, "sample", siblings, (1.0, -1.0)))
        for i in range(2):
            rows[name, i] = dict(
                request_ids=[f"{name}-{i}"],
                input_ids=[1, 2, 3],
                labels=[2, 3, 4],
                positions=[0, 1, 2],
                padding_mask=[False, False, False],
                loss_mask=[False, True, True],
                action_indices=[1, 2],
                temperature=[0, 1, 1],
                advantages=[0, 1 - 2 * i, 1 - 2 * i],
                behavior_logprobs=[-1, -2],
                current_logprobs=[-1, -2],
            )
    draw = LanceDraw(1, tuple(groups), tuple(groups), None, 2, True, 2, True, rank_by_group={"g0": 0, "g1": 1})

    def check(trainer=policy, tokens=8):
        return audit.replay_merged_update(
            before,
            after,
            config,
            draw,
            rows,
            behavior=policy,
            trainer=trainer,
            resident_sha256=resident,
            expected_tokens=tokens,
        )

    rows["g0", 0]["current_logprobs"] = [-0.75, -2]
    result = check()
    assert result["count"] == 8 and result["over_0_1_fraction"] == 1 / 8 and result["mae"] == 0.25 / 8
    assert result["mean_excess"] == pytest.approx(0.15) and result["binding_clips"] == 1
    assert result["k3"] > 0 and result["ess_fraction"] < 1
    assert result["adapter_changed"] and result["master_changed"] and result["wire_changed"]
    with pytest.raises(ValueError, match="policy"):
        check(replace(policy, version=2))
    with pytest.raises(ValueError, match="count"):
        check(tokens=7)
    rows["g0", 0]["loss_mask"] = [True, False, True]
    with pytest.raises(ValueError, match="loss_mask"):
        check()


def test_async_age_uses_original_policy_and_excludes_all_turns_of_a_cutoff(published):
    before, after, resident = published
    old = PolicyEvidence(1, resident, "a" * 64, 1.0)
    new = replace(old, version=2, weights_sha256="d" * 64)
    action = _action(after, "new")
    turn = action.turns[0]
    early = replace(turn, completion=replace(turn.completion, request_id="cut", finish_reason="length"))
    partial = replace(action, turns=(early, turn))
    groups = (
        RolloutGroup("one", "sample", (_action(before, "old"), _action(before, "zero")), (1.0, 0.0)),
        RolloutGroup("two", "sample", (partial, action, _action(after, "other")), (None, 1.0, -1.0)),
    )
    draw = LanceDraw(2, groups, groups, None, 2, True, 3, True)
    requests = {"old": old, "zero": old, "new": new, "other": new}

    def check(max_age=1, tokens=8):
        return audit.committed_policy_ages(
            draw, verified={1: old, 2: new}, requests=requests, expected_tokens=tokens, max_age=max_age
        )

    assert check() == {"0": 4, "1": 4}
    with pytest.raises(ValueError, match="stale"):
        check(max_age=0)
    with pytest.raises(ValueError, match="denominator"):
        check(tokens=10)
    requests["old"] = new
    with pytest.raises(ValueError, match="mixed"):
        check()
