"""Requested native comparisons stay independent of ordered R3 and recipe identity."""

import hashlib
import json

import pytest
import torch

from tests.rl.test_replay_padding_counts import _batch
from titaninfra.rl.expert_replay.engine import ExpertReplayEngineMixin, _ReplayStepAccumulator
from titaninfra.rl.expert_replay.state import ReplayState, current_replay_state


def _unexpected(*args, **kwargs):
    pytest.fail("optional native route monitoring ran")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_optional_comparison_skips_work_without_changing_ids_or_padding(monkeypatch, device):
    from tests.rl.test_expert_replay_router import _build_replay_pair

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    native, replay, _ = _build_replay_pair()
    slot = replay.replay_layer_index
    packed = torch.full((3, slot + 1, replay.top_k), -1, dtype=torch.int16)
    packed[0, slot] = torch.arange(replay.top_k).flip(0)
    packed[1, slot] = 0
    scores = torch.arange(replay.num_experts, dtype=torch.float32, device=device).repeat(3, 1)
    expected = native._select_experts(scores)
    expected[:2] = packed[:2, slot].to(device)
    counts = _ReplayStepAccumulator(compare_native_routes=False)
    with monkeypatch.context() as patch:
        patch.setattr(ReplayState, "note_native_route_rows", _unexpected)
        patch.setattr(torch, "sort", _unexpected)
        patch.setattr(torch.Tensor, "cpu", _unexpected)
        with _batch(packed, (slot,), counts, device):
            state = current_replay_state()
            assert state._native_route_stats is None
            with pytest.raises(RuntimeError, match="not requested"):
                _ = state.native_route_rows
            actual = replay._select_experts(scores)
            with pytest.raises(RuntimeError, match="beyond"):
                replay._select_experts(scores)
    assert torch.equal(actual, expected)
    assert counts.snapshot() == {
        "expert_replay/num_route_rows": 3,
        "expert_replay/num_padding_rows": 1,
        "expert_replay/num_consumed_layers": 1,
        "expert_replay/routes_sha256": hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
    }
    with pytest.raises(RuntimeError, match="closure violated"), _batch(packed, (slot,), counts, device):
        pass
    for bad, reason in ((-1, "mixing"), (replay.num_experts, "num_experts")):
        packed[0, slot, 0] = bad
        with pytest.raises(ValueError, match=reason), _batch(packed, (slot,), counts, device):
            replay._select_experts(scores)


@pytest.mark.parametrize("compare", [True, False])
def test_value_and_policy_drains_are_independent_without_fabricated_zeroes(compare):
    from tests.rl.test_actor_critic_engine import _attach_value_head, _combined_engine, _replay_spec

    engine = _combined_engine()
    engine.compare_native_routes = compare
    engine.model_parts[0].note_native = compare
    _attach_value_head(engine)
    counts = torch.tensor([4])
    for real in (2, 0, 4):
        batch = _replay_spec(num_real=real)
        engine.forward_values(microbatch_groups=[[batch]], global_routing_token_counts=counts)
        engine.forward_backward(
            microbatch_groups=[[batch]], global_loss_token_counts=counts, global_routing_token_counts=counts
        )
        record = engine.drain_expert_replay_metrics()
        for prefix in ("expert_replay/", "expert_replay/value_"):
            assert record[prefix + "num_consumed_layers"] == 2
            assert record[prefix + "num_padding_rows"] == 4 - real
            assert record[prefix + "routes_sha256"] == hashlib.sha256(batch["routes"].numpy().tobytes()).hexdigest()
            for name in ("num_native_route_rows", "num_route_mismatch_rows", "route_mismatch_rate"):
                assert (prefix + name in record) == compare
            if compare:
                assert record[prefix + "num_native_route_rows"] == 2 * real
                assert record[prefix + "route_mismatch_rate"] == (0.0 if real else None)
        assert not engine.drain_expert_replay_metrics()


@pytest.mark.parametrize(
    ("logging", "audit", "compare"), [(True, False, True), (False, False, False), (False, True, True)]
)
def test_audit_request_is_local_to_service_and_preserves_recipe(tmp_path, logging, audit, compare):
    from tests.rl.test_expert_replay_engine import _FakeBatcher, _replay_config, _run, _ServiceFakeEngine
    from titaninfra.rl.services.trainer import RLTrainerService

    class Replay(ExpertReplayEngineMixin, _ServiceFakeEngine):
        pass

    config = _replay_config(str(tmp_path / "ckpt")).model_copy(update={"train": {"logging": {"enabled": logging}}})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": {"language_model.block.0.weight": "model-00001-of-00001.safetensors"}}
        )
    )
    archived = config.model_dump_json()
    engine = Replay(expert_replay_expected_layers=(1,), with_drain=False)
    service = RLTrainerService(
        config,
        str(tmp_path),
        require_native_route_audit=audit,
        engine_factory=lambda cfg, path: engine,
        batcher_factory=lambda **kw: _FakeBatcher(config.algorithm.num_prompts_per_step),
        weight_client_factory=lambda gen: object(),
        transfer_factory=lambda **kwargs: None,
        group_bridge=lambda group, algorithm: group,
    )
    _run(service.initialize())
    assert engine.compare_native_routes is compare
    fresh = engine._new_replay_accumulator()
    assert ("expert_replay/num_native_route_rows" in fresh.snapshot()) == compare
    assert config.model_dump_json() == archived
