"""Only a packed, fully padded CPU microbatch can omit native route comparisons."""

import hashlib

import pytest
import torch

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.engine import _ReplayStepAccumulator, replay_microbatch
from titaninfra.rl.expert_replay.state import ReplayState, current_replay_state


def _batch(routes, slots, accumulator, device="cpu"):
    return replay_microbatch(
        torch.zeros(len(routes), device=device),
        {"routed_experts": RoutedExpertsReplayInput(routes)},
        slots,
        accumulator,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_padding_only_still_validates_all_visits_without_sort_or_device_readback(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    slots = tuple(range(48))
    packed = torch.full((17, 48, 8), -1, dtype=torch.int16)
    native = torch.zeros((17, 8), dtype=torch.int64, device=device)
    accumulator = _ReplayStepAccumulator()
    item = torch.Tensor.item
    reads = []

    def scalar(tensor):
        reads.append(tensor.device.type)
        return item(tensor)

    monkeypatch.setattr(torch.Tensor, "item", scalar)
    monkeypatch.setattr(torch.Tensor, "cpu", lambda *_: pytest.fail("unexpected native count readback"))
    monkeypatch.setattr(torch, "sort", lambda *_a, **_kw: pytest.fail("unexpected sort of padding"))
    with _batch(packed, slots, accumulator, device):
        state = current_replay_state()
        assert state is not None
        with pytest.raises(ValueError, match="shape mismatch"):
            state.note_native_route_rows(0, native[:1], state.routes[:, 0])
        with pytest.raises(ValueError, match="expected MoE layers"):
            state.note_native_route_rows(48, native, state.routes[:, 0])
        for slot in slots:
            state.mark_visit_consumed(0, slot)
            state.note_native_route_rows(slot, native, state.routes[:, slot])
        with pytest.raises(RuntimeError, match="already noted"):
            state.note_native_route_rows(0, native, state.routes[:, 0])
        assert state.native_mismatch_rate is None
    assert reads == ["cpu"]
    assert accumulator.snapshot() == {
        "expert_replay/num_route_rows": 17,
        "expert_replay/num_padding_rows": 17,
        "expert_replay/num_consumed_layers": 48,
        "expert_replay/routes_sha256": hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
        "expert_replay/num_native_route_rows": 0,
        "expert_replay/num_route_mismatch_rows": 0,
        "expert_replay/route_mismatch_rate": None,
    }


def test_padding_cannot_bypass_router_selection_or_consumption():
    from tests.rl.test_expert_replay_router import _build_replay_pair

    native, replay, _ = _build_replay_pair()
    slot = replay.replay_layer_index
    packed = torch.full((3, slot + 1, replay.top_k), -1, dtype=torch.int16)
    scores = torch.arange(replay.num_experts, dtype=torch.float32).repeat(3, 1)
    with _batch(packed, (slot,), _ReplayStepAccumulator()):
        assert torch.equal(replay._select_experts(scores), native._select_experts(scores))
    with pytest.raises(RuntimeError, match="closure violated"), _batch(packed, (slot,), _ReplayStepAccumulator()):
        pass
    packed[0, slot, 0] = 0
    with pytest.raises(ValueError, match="mixing"), _batch(packed, (slot,), _ReplayStepAccumulator()):
        replay._select_experts(scores)


def test_padding_is_local_to_one_batch_and_manual_notes_keep_their_original_semantics():
    blank = torch.full((4, 2, 2), -1, dtype=torch.int16)
    partial = blank.clone()
    partial[-1, 1] = 0  # Repeated zero is a real route even if the first visit was fully padded.
    native = torch.ones(4, 2, dtype=torch.int64)
    accumulator = _ReplayStepAccumulator()
    for packed in (partial, blank, partial):
        with _batch(packed, (0, 1), accumulator):
            state = current_replay_state()
            assert state is not None
            for slot in (0, 1):
                state.mark_consumed(slot)
                state.note_native_route_rows(slot, native, state.routes[:, slot])
    metrics = accumulator.snapshot()
    assert metrics["expert_replay/num_padding_rows"] == 10
    assert metrics["expert_replay/num_native_route_rows"] == metrics["expert_replay/num_route_mismatch_rows"] == 2
    manual = ReplayState(blank, (1,))
    manual.note_native_route_rows(1, native, partial[:, 1])
    assert manual.native_route_rows == manual.native_mismatch_rows == 1


def test_overridden_transfer_cannot_claim_a_padding_only_device_tensor():
    class ReplacedInput(RoutedExpertsReplayInput):
        def to(self, device, **kwargs):
            return torch.zeros_like(self.tensor, device=device)

    packed = torch.full((2, 1, 2), -1, dtype=torch.int16)
    with replay_microbatch(torch.zeros(2), {"routed_experts": ReplacedInput(packed)}, (0,), _ReplayStepAccumulator()):
        state = current_replay_state()
        assert state is not None
        state.mark_consumed(0)
        state.note_native_route_rows(0, torch.ones(2, 2, dtype=torch.int64), state.routes[:, 0])
        assert state.native_route_rows == state.native_mismatch_rows == 2


def test_value_prepass_and_training_skip_empty_counts_independently(monkeypatch):
    from tests.rl.test_actor_critic_engine import _attach_value_head, _combined_engine, _replay_spec

    engine = _combined_engine()
    engine.model_parts[0].note_native = True
    _attach_value_head(engine)
    groups = [[_replay_spec(num_real=0)]]
    counts = torch.tensor([4])
    monkeypatch.setattr(torch, "sort", lambda *_a, **_kw: pytest.fail("unexpected value or train padding sort"))
    engine.forward_values(microbatch_groups=groups, global_routing_token_counts=counts)
    engine.forward_backward(
        microbatch_groups=groups, global_loss_token_counts=counts, global_routing_token_counts=counts
    )
    metrics = engine.drain_expert_replay_metrics()
    for prefix in ("expert_replay/", "expert_replay/value_"):
        assert metrics[prefix + "num_consumed_layers"] == 2
        assert metrics[prefix + "num_padding_rows"] == 4
        assert metrics[prefix + "num_native_route_rows"] == 0
        assert metrics[prefix + "route_mismatch_rate"] is None
    assert not engine.drain_expert_replay_metrics()
