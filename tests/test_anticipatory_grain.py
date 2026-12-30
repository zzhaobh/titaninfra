"""Exercise optional detector history and a rejected update on real local Grain FULL commits."""

import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.moe")

from tests.grain_train_support import recipe  # noqa: E402
from tests.test_anticipatory_recovery import _SmallMoE  # noqa: E402
from tests.test_grain_loader import config  # noqa: E402
from tests.test_grain_plan import stream  # noqa: E402
from tests.test_grain_resume import setup  # noqa: E402
from tests.test_grain_unified_layout_checkpoint import _Engine  # noqa: E402
from titaninfra.checkpointing import grain  # noqa: E402
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager  # noqa: E402
from titaninfra.config.train import resolve_lr_schedule  # noqa: E402
from titaninfra.engine._pretrain_helpers import _build_optimizer_config  # noqa: E402
from titaninfra.engine.grain import update  # noqa: E402
from titaninfra.models.expert_replay.anticipatory import RouteWindow  # noqa: E402
from titaninfra.monitoring.loss_spike import PendingSpike, PretrainingLoss  # noqa: E402
from titaninfra.optimizers.resume import LRSchedulersContainer  # noqa: E402
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat  # noqa: E402

_WIDTH = 32
_END = 21


@pytest.fixture
def inputs(tmp_path):
    install_preserve_state_dtype_on_load_compat()
    source = stream(tmp_path, [chr(65 + i) + "a" * _WIDTH for i in range(_END)], pack_strategy="hard_truncate")
    return config(source.config, global_batch_size=1, steps=_END, mode="infinite")


def _loader(cfg):
    return cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=_WIDTH,
        num_tokens_per_microbatch=_WIDTH,
    )


@contextmanager
def _run(root, cfg, attempt, *, monitor=True):
    # This CPU fixture uses the ordinary one-rank text reader. The separate
    # Gloo recovery test covers production MoE input geometry on two ranks.
    with ExitStack() as stack:
        train = recipe(
            seq_len=_WIDTH,
            global_batch_size=1,
            steps=_END,
            shuffle=False,
            optimizer={"implementation": "for-loop"},
            grain_end_policy="infinite",
        )
        choice = grain.select(train, setup(root))
        loader = _loader(cfg)
        stack.callback(loader.close)
        model = _SmallMoE()
        opt = _build_optimizer_config(train, []).build(model_parts=[model])
        schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=_END))
        lr = schedule.build(optimizers=opt, training_steps=_END)
        engine = _Engine(model_parts=[model], optim=NS(optimizers=opt, lr_schedulers=lr), num_completed_steps=0)
        manager = TitanInfraCheckpointManager.Config(
            folder=str(root / "checkpoints"),
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            last_save_in_hf=False,
        ).build(
            model_parts=[model],
            optimizers=opt,
            lr_schedulers=lr,
            ema=None,
            sd_adapter=None,
            extra_states={"train_state": engine, "dataloader": loader},
        )
        stack.callback(manager.close)
        engine.checkpointer = manager
        trainer = NS(
            engine=engine,
            dataloader=loader,
            grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
            config=NS(training=NS(steps=_END), optim=NS(lr_scheduler=schedule)),
            output=NS(identity=NS(run_id="probe", attempt=attempt)),
            events=stack.enter_context((root / f"events-{attempt}").open("w")),
        )
        binding = PretrainingLoss() if monitor else None
        trainer.transaction = tx = grain.Transaction(trainer, choice, train, pretraining_loss=binding)
        tx.validate(tx.load(manager.load))
        yield tx


class _Rejected(Exception):
    pass


def _step(tx, *, inject=False):
    candidate = None

    def advance(t, iterator, u, metrics):
        nonlocal candidate
        assert u.gas == 1
        batch = next(iterator)
        opt = t.engine.optim
        opt.optimizers.zero_grad()
        logits = t.engine.model_parts[0](batch)
        if inject:
            logits = logits - 40.0 * F.one_hot(batch.labels, 128)
        loss = F.cross_entropy(logits, batch.labels, reduction="sum") / u.global_loss_tokens
        if tx.pretraining_loss is not None:
            candidate, signal = tx.pretraining_loss.observe(
                step=u.step + 1,
                global_ce=float(loss.detach()),
                loss_tokens=u.global_loss_tokens,
            )
            if signal:
                raise _Rejected(signal)
        loss.backward()
        opt.optimizers.step()
        opt.lr_schedulers.step()
        t.engine.num_completed_steps += 1

    update(tx.trainer, advance, iter(tx.trainer.dataloader))
    if candidate is not None:
        tx.commit_pretraining_loss(candidate)


def test_legacy_resume_warms_from_the_real_boundary_and_does_not_change_unbound_snapshots(tmp_path, inputs):
    with _run(tmp_path, inputs, 1, monitor=False) as old:
        _step(old)
        assert old.save(1)
        source = old.root / "step-1"
        seal = grain.verify(source, full=True)
        assert "pretraining_loss" not in grain.header(source)[1]
    with _run(tmp_path, inputs, 2, monitor=False) as unchanged:
        assert unchanged.pretraining_loss is None
        assert unchanged.selection.receipt == seal
        with pytest.raises(ValueError):
            unchanged.read_pending_spike("0" * 64)
    with _run(tmp_path, inputs, 3) as current:
        assert current.pretraining_loss == PretrainingLoss(step=1, started_at=1)
        _step(current)
        assert current.save(2)
        warm = current.pretraining_loss
        assert len(warm.recent) == 1
    with _run(tmp_path, inputs, 4) as resumed:
        assert resumed.pretraining_loss == warm
        assert grain.verify(source, full=True) == seal


def test_confirmed_spike_is_pinned_outside_the_unchanged_full_snapshot(tmp_path, inputs):
    with _run(tmp_path, inputs, 1) as first:
        for _ in range(16):
            _step(first)
        origin_history = first.pretraining_loss
        assert first.save(16)
        origin = first.root / "step-16"
        files = {p.name: grain.checksum(p) for p in origin.iterdir() if p.is_file()}
        receipt = grain.verify(origin, full=True)
        assert grain.header(origin)[1]["pretraining_loss"] == origin_history.state_dict()
        _step(first)
        with pytest.raises(_Rejected) as exc:
            _step(first, inject=True)
        signal = exc.value.args[0]
        assert signal.step == 18 and first.pretraining_loss.step == 17
        with pytest.raises(ValueError):
            first.publish_pending_spike(replace(signal, step=19))
        with pytest.raises(ValueError):
            first.publish_pending_spike(replace(signal, threshold=signal.threshold + 0.1))
        pin = first.publish_pending_spike(signal)
        with pytest.raises(FileExistsError):
            first.publish_pending_spike(signal)
        assert grain.latest(first.root) == origin
        assert {p.name: grain.checksum(p) for p in origin.iterdir() if p.is_file()} == files
        event = PendingSpike(
            first.run,
            receipt,
            grain.update_digest(first.trainer.dataloader.info),
            first.pretraining_loss.recent[-1],
            signal,
        )

    with _run(tmp_path, inputs, 2) as resumed:
        assert resumed.pretraining_loss == origin_history
        restored = resumed.read_pending_spike(pin)
        assert restored == event
        with pytest.raises(ValueError):
            resumed.read_pending_spike("0" * 64)
        marker = resumed.root / f".grain-spike-{receipt}.json"
        original = marker.read_bytes()
        for invalid in (
            replace(event, run="other"),
            replace(event, origin="f" * 64),
            replace(event, signal=replace(signal, step=19)),
            replace(event, previous_ce=signal.loss),
        ):
            raw = grain._spike_bytes(invalid)
            marker.write_bytes(raw)
            with pytest.raises(ValueError, match="pending spike"):
                resumed.read_pending_spike(sha256(raw).hexdigest())
        marker.write_bytes(original)

        # The event also binds the next-next update, not merely the denominator.
        with ExitStack() as stack:
            future = _loader(inputs)
            stack.callback(future.close)
            future.load_state_dict(resumed.trainer.dataloader.state_dict())
            warm = future.prepare_step()
            next(iter(future))
            future.commit(warm.step)
            predicted = future.prepare_step()
            batch = next(iter(future))
            model = resumed.trainer.engine.model_parts[0]
            window = RouteWindow(
                model,
                restored,
                stage="pretrain",
                ready_sha256=receipt,
                version=16,
                cursor_step=16,
                scheduler_step=16,
            )
            with pytest.raises(ValueError, match="future batch differs"):
                window.lookahead(16, replace(predicted, plan_digest="0" * 64), batch)
            window.lookahead(16, predicted, batch)
            assert not window.needs_lookahead and model.calls == 0

        shard = next(origin.glob("*.distcp"))
        hidden = tmp_path / "missing"
        shard.rename(hidden)
        try:
            with pytest.raises(ValueError, match="removed"):
                resumed.read_pending_spike(pin)
        finally:
            hidden.rename(shard)
