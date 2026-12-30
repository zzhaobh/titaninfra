"""Local Grain cursor and native CPU router probes, independent of the DP MoE training gate."""

import json
import random
from contextlib import closing
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("torchtitan.models.common.moe")

from torchtitan.components.data.types import TokenizedTrainingMicrobatch  # noqa: E402
from torchtitan.models.common import HiMidLoLinear, Sigmoid  # noqa: E402
from torchtitan.models.common.moe import TokenChoiceTopKRouter  # noqa: E402

from titaninfra.config import StreamConfig  # noqa: E402
from titaninfra.data.elastic_plan import Counts  # noqa: E402
from titaninfra.data.grain_loader import GrainLoader, Update  # noqa: E402
from titaninfra.data.grain_packing import digest  # noqa: E402
from titaninfra.models.deepseek_v4.moe import DeepSeekV4Router  # noqa: E402
from titaninfra.models.expert_replay.anticipatory import PretrainingRouter, RouteWindow  # noqa: E402
from titaninfra.monitoring.loss_spike import PretrainingLoss  # noqa: E402


def _router(cls=PretrainingRouter, **kwargs):
    cfg = cls.Config(
        num_experts=3,
        gate=HiMidLoLinear.Config(in_features=3, out_features=3, bias=False),
        score_func=Sigmoid.Config(),
        top_k=2,
        route_scale=1.5,
        route_norm=True,
        **kwargs,
    )
    router = cfg.build()
    router.init_states(buffer_device=torch.device("cpu"))
    with torch.no_grad():
        router.gate.weight.copy_(torch.eye(3))
    return router


class _Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = _router()
        self.lookup = _router(DeepSeekV4Router, layer_id=0, n_hash_layers=1, vocab_size=128)
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor([[1.0, 0.5, -1.0], [-1.0, 1.0, 0.5], [0.5, -1.0, 1.0]]), freeze=False
        )
        self.visits = 2
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        # Draw from all three CPU streams, including on the error path.
        random.random()
        np.random.random()
        torch.rand(())
        x = self.embedding(batch.input % 3)
        _, lookup, _ = self.lookup(x, input_ids_T=batch.input, padding_mask_T=batch.padding_mask)
        learned = [self.router(x.roll(visit, -1), padding_mask_T=batch.padding_mask) for visit in range(self.visits)]
        return learned, lookup


def _signal(tokens=3):
    history = PretrainingLoss(17, (1.0,) * 16)
    _, signal = history.observe(step=18, global_ce=8.0, loss_tokens=tokens)
    assert signal is not None
    return signal


def _window(model, **overrides):
    params = dict(stage="pretrain", ready_sha256=digest("origin"), version=16, cursor_step=16, scheduler_step=16)
    return RouteWindow(model, _signal(), **(params | overrides))


def _pair(step):
    mask = torch.tensor([False, False, False, True])
    batch = TokenizedTrainingMicrobatch(
        input=torch.tensor([1, 2, 3, 0]),
        positions=torch.tensor([0, 1, 2, 0]),
        labels=torch.tensor([2, 3, 4, -100]),
        padding_mask=mask,
        loss_token_counts=torch.tensor(3),
        routing_token_counts=torch.tensor([3]),
    )
    hashes = (digest(["row", step]),)
    update = Update(
        step=step,
        gas=1,
        global_input_tokens=3,
        global_loss_tokens=3,
        global_trajectories=1,
        per_stream={},
        rank_inputs=(3,),
        rank_losses=(3,),
        physical_slots=4,
        in_row_padding=1,
        dummy_slots=0,
        plan_digest=digest(step),
        realized_digest=digest(hashes),
        row_hashes=hashes,
    )
    return update, batch


def _advance(model):
    window = _window(model)
    window.lookahead(16, *_pair(17))
    window.forward(16, *_pair(16))
    window.commit(cursor_step=17, scheduler_step=17)
    window.lookahead(17, *_pair(18))
    return window


def test_distinct_loop_visits_use_old_ordered_ids_live_gradients_and_native_hash_and_padding():
    model = _Loop()
    update, batch = _pair(17)
    previous, _ = deepcopy(model)(batch)
    assert not torch.equal(previous[0][1], previous[1][1])
    window = _advance(model)
    with torch.no_grad():
        model.router.gate.weight.neg_()
        model.embedding.weight.mul_(0.75)
        model.lookup.tid2eid.copy_((model.lookup.tid2eid + 1) % 3)
    ordinary, _ = deepcopy(model)(batch)
    actual, lookup = window.forward(17, update, batch)
    assert torch.equal(lookup, model.lookup.tid2eid[batch.input])
    assert model.calls == 2
    for visit, (scores, ids, routing_map) in enumerate(actual):
        assert torch.equal(ids[:3], previous[visit][1][:3])
        assert torch.equal(ids[3:], ordinary[visit][1][3:])
        assert not torch.equal(ids[:3], ordinary[visit][1][:3])
        assert routing_map.gather(-1, ids).all()
        x = model.embedding(batch.input % 3).roll(visit, -1)
        live = model.router.gate(x).sigmoid().gather(-1, ids)
        expected = live / live.sum(-1, keepdim=True) * 1.5
        torch.testing.assert_close(scores, expected)
        assert not torch.allclose(scores[:3], previous[visit][0][:3])
        params = (model.router.gate.weight, model.embedding.weight)
        actual_grads = torch.autograd.grad(scores[:3, 0].sum(), params, retain_graph=True)
        reference = torch.autograd.grad(expected[:3, 0].sum(), params)
        for grad, ref in zip(actual_grads, reference, strict=True):
            assert torch.count_nonzero(grad)
            torch.testing.assert_close(grad, ref)
    assert model.router.tokens_per_expert_E.sum() == 2 * 2 * 3 * 2
    assert model.lookup.tokens_per_expert_E.sum() == 2 * 3 * 2


@pytest.mark.parametrize(
    "field", ["input", "positions", "labels", "padding_mask", "plan", "realized", "origin", "version"]
)
def test_reject_stale_predictions_before_forward(field):
    model = _Loop()
    window = _advance(model)
    update, batch = _pair(17)
    if field in ("origin", "version"):
        value = digest("different snapshot") if field == "origin" else 15
        window._predictions[17] = replace(window._predictions[17], **{field: value})
    elif field == "plan":
        update = replace(update, plan_digest=digest("another plan"))
    elif field == "realized":
        hashes = (digest("another row"),)
        update = replace(update, realized_digest=digest(hashes), row_hashes=hashes)
    else:
        batch = replace(batch, **{field: getattr(batch, field).roll(1)})
    with pytest.raises(ValueError, match="stale route"):
        window.forward(17, update, batch)
    assert model.calls == 1


def test_changed_stream_ledger_cannot_reuse_predictions_for_identical_token_rows():
    model = _Loop()
    window = _window(model)
    update, batch = _pair(17)
    update.per_stream["first"] = Counts(3, 3, 1)
    window.lookahead(16, update, batch)
    window.forward(16, *_pair(16))
    window.commit(cursor_step=17, scheduler_step=17)
    window.lookahead(17, *_pair(18))
    # Update is frozen, but the ledger is not. Move the very same counts to
    # a different stream without changing the tokens, plan or row hashes.
    update.per_stream["second"] = update.per_stream.pop("first")
    with pytest.raises(ValueError, match="stale route"):
        window.forward(17, update, batch)
    assert model.calls == 1


@pytest.mark.parametrize("damage", ["duplicate", "order", "range", "count", "visit", "geometry"])
def test_changed_late_visit_fails_before_live_hash_or_learned_router_updates(damage):
    model = _Loop()
    window = _advance(model)
    prediction = window._predictions[17]
    first, last = prediction.visits
    if damage == "duplicate":
        last.ids[1, 0] = last.ids[1, 1]
    elif damage == "order":
        last.ids[0] = last.ids[0].flip(0)
    elif damage == "range":
        last.ids[0, 0] = model.router.num_experts
    elif damage == "count":
        window._predictions[17] = replace(prediction, visits=(first,))
    elif damage == "visit":
        window._predictions[17] = replace(prediction, visits=(last, first))
    else:
        model.router.top_k = 1
    before = _rng(), model.router.tokens_per_expert_E.clone(), model.lookup.tokens_per_expert_E.clone()
    with pytest.raises(ValueError, match="stale route"):
        window.forward(17, *_pair(17))
    assert model.calls == 1 and _rng() == before[0]
    assert torch.equal(model.router.tokens_per_expert_E, before[1])
    assert torch.equal(model.lookup.tokens_per_expert_E, before[2])


@pytest.mark.parametrize("visits", [1, 3])
def test_visit_count_drift_is_not_silent_and_scope_unwinds(visits):
    model = _Loop()
    window = _advance(model)
    model.visits = visits
    with pytest.raises(ValueError, match="router visit"):
        window.forward(17, *_pair(17))
    with pytest.raises(ValueError, match="uncommitted"):
        window.commit(cursor_step=18, scheduler_step=18)
    with pytest.raises(ValueError, match="closed"):
        window.forward(17, *_pair(17))
    assert len(model(_pair(17)[1])[0]) == visits


@pytest.mark.parametrize(
    "overrides",
    [{"stage": stage} for stage in ("rl", "sft", "cpt", "eval")]
    + [{"ready_sha256": ""}, {"cursor_step": 17}, {"scheduler_step": 15}, {"version": 17}],
)
def test_unsupported_stages_and_incomplete_recovery_are_rejected(overrides):
    with pytest.raises(ValueError, match="FULL recovery"):
        _window(_Loop(), **overrides)


def test_reject_validation_unadapted_and_hash_only_models():
    model = _Loop()
    with pytest.raises(ValueError, match="inactive"):
        _window(model.eval())
    model.train()
    model.router = _router(TokenChoiceTopKRouter)
    with pytest.raises(ValueError, match="unsupported"):
        _window(model)
    del model.router
    with pytest.raises(ValueError, match="learned pretraining routers"):
        _window(model)


def test_spike_denominator_and_single_microbatch_limits_are_checked_before_lookahead():
    model = _Loop()
    window = _window(model)
    update, batch = _pair(17)
    with pytest.raises(ValueError, match="single-rank"):
        window.lookahead(16, replace(update, gas=2), batch)
    with pytest.raises(ValueError, match="denominator"):
        window.lookahead(
            16,
            replace(update, global_loss_tokens=2, rank_losses=(2,)),
            replace(batch, labels=torch.tensor([2, 3, -100, -100]), loss_token_counts=torch.tensor(2)),
        )
    assert window.needs_lookahead and model.calls == 0


def _rng():
    numpy_state = np.random.get_state()
    return random.getstate(), numpy_state[1].tobytes(), numpy_state[2:], torch.random.get_rng_state().numpy().tobytes()


def test_failed_lookahead_is_isolated_and_no_duplicate_or_out_of_order_forward():
    model = _Loop()
    window = _window(model)
    with pytest.raises(ValueError, match="missing future"):
        window.forward(16, *_pair(16))
    with pytest.raises(ValueError, match="single-rank"):
        window.lookahead(16, *_pair(16))
    with pytest.raises(ValueError, match="version"):
        window.lookahead(15, *_pair(17))
    model.visits = 0
    before = _rng()
    with pytest.raises(ValueError, match="missing router"):
        window.lookahead(16, *_pair(17))
    assert window.needs_lookahead and model.calls == 0 and _rng() == before
    assert not model.lookup.tokens_per_expert_E.any()
    model.visits = 2
    window.lookahead(16, *_pair(17))
    assert model.calls == 0 and _rng() == before
    assert not model.router.tokens_per_expert_E.any() and not model.lookup.tokens_per_expert_E.any()
    with pytest.raises(ValueError, match="duplicate lookahead"):
        window.lookahead(16, *_pair(17))
    window.forward(16, *_pair(16))
    with pytest.raises(ValueError, match="version"):
        window.forward(16, *_pair(16))
    with pytest.raises(ValueError, match="misaligned"):
        window.commit(cursor_step=17, scheduler_step=16)


class _Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def _read(loader):
    update = loader.prepare_step()
    assert update.gas == 1
    return update, next(iter(loader))


def _train(model, optimizer, scheduler, loader, window=None):
    update, batch = _read(loader)
    optimizer.zero_grad(set_to_none=True)
    learned, _ = model(batch) if window is None else window.forward(scheduler.last_epoch, update, batch)
    sum(scores[:, 0].sum() for scores, _, _ in learned).backward()
    optimizer.step()
    scheduler.step()
    loader.commit(update.step)
    if window is not None:
        window.commit(cursor_step=loader.index, scheduler_step=scheduler.last_epoch)
    return int(batch.input[0])


def _training_state():
    model = _Loop()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
    return model, optimizer, scheduler


def test_restart_rebuilds_lookahead_from_grain_cursor_and_exits_after_tail(tmp_path):
    # Use a real local text stream. Production MoE requires DP2/8 and is
    # intentionally outside this CPU component test.
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"text": chr(65 + i) + "bcdef"}) + "\n" for i in range(24)))
    stream = StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    config = GrainLoader.Config(
        streams=[stream],
        processors=[_Text],
        asset_files=[(__file__,)],
        label_vocab_size=128,
        steps=21,
        shuffle=False,
        lookahead=1,
    )

    def reader():
        return closing(
            config.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=None,
                vision_processor=None,
                max_context_length=5,
                num_tokens_per_microbatch=5,
            )
        )

    with reader() as loader:
        model, optimizer, scheduler = _training_state()
        prefix = [_train(model, optimizer, scheduler, loader) for _ in range(16)]
        state = deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), loader.state_dict()))
        rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
        # The detector rejects the tentative eighteenth update. Roll back
        # the successful seventeenth too, including its data and scheduler.
        _train(model, optimizer, scheduler, loader)
        update, batch = _read(loader)
        model(batch)
        assert update.step == 17 and update.global_loss_tokens == 5
        signal = _signal(update.global_loss_tokens)

    def recover(interrupt=False):
        with reader() as live, reader() as future:
            model, optimizer, scheduler = _training_state()
            weights, slots, schedule, cursor = deepcopy(state)
            model.load_state_dict(weights)
            optimizer.load_state_dict(slots)
            scheduler.load_state_dict(schedule)
            live.load_state_dict(cursor)
            future.load_state_dict(cursor)
            # Only the independent reader can advance during prefilling.
            first, _ = _read(future)
            future.commit(first.step)
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            torch.random.set_rng_state(rng[2])
            window = RouteWindow(
                model,
                signal,
                stage="pretrain",
                ready_sha256=digest("in-memory-origin"),
                version=16,
                cursor_step=live.index,
                scheduler_step=scheduler.last_epoch,
            )
            ledger = prefix.copy()
            while not window.done:
                if window.needs_lookahead:
                    future_update, future_batch = _read(future)
                    before = live.state_dict(), _rng(), deepcopy(optimizer.state_dict()), scheduler.state_dict()
                    window.lookahead(scheduler.last_epoch, future_update, future_batch)
                    assert before[:2] == (live.state_dict(), _rng())
                    torch.testing.assert_close(optimizer.state_dict(), before[2])
                    assert before[3] == scheduler.state_dict()
                    future.commit(future_update.step)
                ledger.append(_train(model, optimizer, scheduler, live, window))
                if interrupt and len(ledger) == 18:
                    return ledger, None
            assert live.index == scheduler.last_epoch == 20
            assert not window.needs_lookahead and not window._predictions
            assert model.calls == 4
            with pytest.raises(ValueError, match="closed"):
                window.lookahead(20, *_pair(21))
            ledger.append(_train(model, optimizer, scheduler, live))
            assert model.calls == 5 and scheduler.last_epoch == 21
            return ledger, (
                model.state_dict(),
                optimizer.state_dict(),
                scheduler.state_dict(),
                live.state_dict(),
                _rng(),
            )

    expected, baseline = recover()
    interrupted, _ = recover(interrupt=True)
    actual, restarted = recover()
    assert interrupted == expected[:18]
    assert actual == expected == list(range(65, 86))
    assert baseline[3:] == restarted[3:]
    torch.testing.assert_close(baseline[:3], restarted[:3], rtol=0, atol=0)


def test_pretraining_import_does_not_load_rl_and_legacy_export_preserves_identity():
    import subprocess
    import sys

    script = """
import sys
from titaninfra.models.expert_replay.anticipatory import PretrainingRouter
import titaninfra.models.expert_replay as adapters
assert "ExpertReplayRouter" in dir(adapters)
assert "titaninfra.models.expert_replay.router" not in sys.modules
assert not any(k == "titaninfra.rl" or k.startswith("titaninfra.rl.") for k in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    from titaninfra.models.expert_replay import ExpertReplayRouter
    from titaninfra.models.expert_replay.router import ExpertReplayRouter as R3

    assert ExpertReplayRouter is R3
