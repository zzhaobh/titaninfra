"""Joint Mini updates through the Grain cursor, native target optimizer and detached decoder."""

import json
from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_draft_only_step import _grain_run
from tests.test_inkling2_supervised_mtp import _Decoder, _target_optimizer
from tests.test_inkling2_supervised_mtp import mini_backbone as mini_backbone
from tests.test_mtp_training_stages import _LR, _mini_engine, _state
from titaninfra.config import DSparkConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.engine import grain
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.speculative.dspark import Inkling2DSparkDecoder


@contextmanager
def _joint_run(tmp_path, mini_backbone, mtp_mesh, monkeypatch, *, attempt=1):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(32)
        engine = _mini_engine(mini_backbone, "pretrain", mtp_mesh)
        target_optim = engine.optim
        monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _Decoder()))
        config = DSparkConfig(raw_model_path=str(tmp_path), lr=0.01, anchors_per_microbatch=16)
        private = resolve_mtp_optimizer(config, _target_optimizer(False, lr=_LR))
        engine.mini_draft = SupervisedDraft(config, optimizer=private, grain=True)
        engine.mini_draft.initialize(engine.device)
        engine.monitor_mini_draft = True
        # Reuse the three-step digits stream and real journal. The joint run
        # keeps the native target AdamW and scheduler throughout training.
        with _grain_run(tmp_path, engine, attempt=attempt) as (trainer, calls, reports):
            engine.optim = target_optim
            assert not engine.draft_only and engine.grain_group is trainer.dataloader.group
            with engine.mini_draft.draft.optimizer.register_step_pre_hook(lambda *_: calls.append("private")):
                yield trainer, calls, reports


@pytest.fixture
def joint(tmp_path, mini_backbone, mtp_mesh, monkeypatch):
    with _joint_run(tmp_path, mini_backbone, mtp_mesh, monkeypatch) as run:
        yield run


def _paired_state(trainer):
    engine = trainer.engine
    draft = engine.mini_draft.draft
    # Read the live leaves directly. A failed attempt must refuse an export.
    return {
        "target": engine.model_parts[0].state_dict(),
        "target_optim": [opt.state_dict() for opt in engine.optim.optimizers],
        "scheduler": engine.optim.lr_schedulers.state_dict(),
        "draft": draft.decoder.state_dict(),
        "draft_optim": draft.optimizer.state_dict(),
        "versions": (engine.num_completed_steps, draft.policy_version, draft.version),
        "cursor": trainer.dataloader.state_dict(),
        "journal": trainer.events.tell(),
    }


@pytest.mark.parametrize("failure", [None, "loss", "norm", "staging"])
def test_grain_joint_draft_waits_for_target_and_staging(joint, failure, monkeypatch):
    trainer, calls, reports = joint
    engine, loader = trainer.engine, trainer.dataloader
    model, supervised = engine.model_parts[0], engine.mini_draft
    draft = supervised.draft

    def update():
        grain.update(trainer, grain.dense_step, iter(loader))

    initial_target = model.lm_head.weight.detach().clone()
    initial_draft = draft.decoder.score.detach().clone()
    update()
    assert grain.check(trainer) == 1 and supervised.receipt(1)["draft_version"] == 1
    assert not torch.equal(model.lm_head.weight, initial_target)
    assert not torch.equal(draft.decoder.score, initial_draft)
    assert calls.index("wait") < calls.index("private")
    assert engine.mini_draft_metrics["mtp/depth-1/count"] > 0
    first = deepcopy(supervised.state_dict())

    # Eight independent one-label documents train the target but provide no
    # eligible future labels. Only the policy version and the cursor advance.
    update()
    assert grain.check(trainer) == 2 and trainer.gradient_accumulation_steps == 8
    assert engine.mini_draft_metrics["mtp/updated"] == 0
    first["versions"] = torch.tensor([2, 1])
    _assert_equal_state(supervised.state_dict(), first)
    assert calls.count("private") == 1
    if failure is None:
        update()
        assert grain.check(trainer, finish=True) == 3
        assert supervised.receipt(3)["draft_version"] == 2 and calls.count("private") == 2
        assert len(reports) == 3 and not trainer.grain_failed
        return

    before = deepcopy(_paired_state(trainer))
    assert before["draft_optim"]["state"] and all(opt["state"] for opt in before["target_optim"])
    expected = "Nonfinite loss or gradient norm"
    if failure == "loss":
        native_loss = engine.loss_fn

        def nonfinite_loss(*args, **kwargs):
            loss, metrics = native_loss(*args, **kwargs)
            return loss + float("nan"), metrics

        monkeypatch.setattr(engine, "loss_fn", nonfinite_loss)
    elif failure == "norm":
        model.lm_head.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    else:
        expected = "staging failed"

        def fail_wait():
            raise RuntimeError(expected)

        monkeypatch.setattr(engine.checkpointer, "maybe_wait_for_staging", fail_wait)

    with pytest.raises(RuntimeError, match=expected):
        update()
    assert trainer.grain_failed and loader.index == 2 and len(reports) == 2
    assert draft.failed and draft.pending is None and calls.count("private") == 1
    assert supervised._taps is None and not supervised._inputs and supervised._model is None
    _assert_equal_state(_paired_state(trainer), before)
    with pytest.raises(RuntimeError, match="commit"):
        supervised.commit(3)
    with pytest.raises(RuntimeError, match="committed"):
        supervised.state_dict()
    with pytest.raises(RuntimeError, match="cannot reuse"):
        update()


def test_second_target_step_without_pending_draft_is_rejected_before_mutation(joint):
    trainer, calls, _ = joint
    grain.update(trainer, grain.dense_step, iter(trainer.dataloader))
    before = deepcopy(_paired_state(trainer))
    with pytest.raises(RuntimeError, match="draft commit"):
        trainer.engine.optim_step()
    _assert_equal_state(_paired_state(trainer), before)
    assert trainer.engine.mini_draft.draft.failed and calls.count("private") == 1


def test_joint_grain_dynamic_groups_resume_before_long_update(tmp_path, mini_backbone, mtp_mesh, monkeypatch):
    """Isolate engine GAS changes with fixed, independently shifted rows and both native AdamW optimizers."""
    # Four plus four, three plus three plus two, then seven plus one shifted labels.
    # The no_pack control fixes the groups independently of the cumulative planner.
    texts = ("01011", "00101", "1000", "1110", "010", "01011010", "10")
    (tmp_path / "digits.jsonl").write_text(
        "".join(json.dumps({"id": str(i), "text": text}) + "\n" for i, text in enumerate(texts))
    )
    checkpoint = tmp_path / "short"

    def state(trainer):
        return {**_state(trainer.engine, trainer.engine.mini_draft), "dataloader": trainer.dataloader}

    def step(trainer, reports, index):
        engine = trainer.engine
        gas = (2, 3, 2)[index]
        grain.update(trainer, grain.dense_step, iter(trainer.dataloader))
        assert grain.check(trainer) == index + 1
        assert trainer.gradient_accumulation_steps == engine.num_accumulation_steps == gas
        assert engine.mini_draft.receipt(index + 1)["draft_version"] == index + 1
        assert reports[-1][3]["grain/window_labels"] == 8
        assert reports[-1][3]["grain/window_slots"] == gas * 8
        metrics = engine.mini_draft_metrics
        assert [metrics[f"mtp/depth-{d}/count"] for d in (1, 2, 3)] == ([6, 4, 2], [5, 2, 0], [6, 5, 4])[index]
        return deepcopy(({name: obj.state_dict() for name, obj in state(trainer).items()}, reports[-1], metrics))

    with _joint_run(tmp_path, mini_backbone, mtp_mesh, monkeypatch) as (trainer, calls, reports):
        step(trainer, reports, 0)
        dcp.save(state(trainer), checkpoint_id=checkpoint, no_dist=True)
        reference = [step(trainer, reports, index) for index in (1, 2)]
        assert calls.count("private") == 3

    @contextmanager
    def resume(attempt):
        with _joint_run(tmp_path, mini_backbone, mtp_mesh, monkeypatch, attempt=attempt) as run:
            trainer, _, _ = run
            dcp.load(state(trainer), checkpoint_id=checkpoint, no_dist=True)
            assert grain.check(trainer) == 1
            trainer.metrics_processor.step_last_log = 1
            yield run

    with resume(2) as (trainer, calls, reports):
        before = deepcopy(_paired_state(trainer))
        loss_fn = trainer.engine.loss_fn
        seen = []

        def fail_last(pred, labels, **kwargs):
            loss, metrics = loss_fn(pred, labels, **kwargs)
            seen.append(int(labels.ne(-100).sum()))
            return (loss + float("nan") if len(seen) == 3 else loss), metrics

        monkeypatch.setattr(trainer.engine, "loss_fn", fail_last)
        with pytest.raises(RuntimeError, match="Nonfinite loss or gradient norm"):
            grain.update(trainer, grain.dense_step, iter(trainer.dataloader))
        assert seen == [3, 3, 2] and "private" not in calls and not reports
        assert trainer.grain_failed and trainer.engine.mini_draft.draft.failed
        _assert_equal_state(_paired_state(trainer), before)

    with resume(3) as (trainer, calls, reports):
        for index, expected in enumerate(reference, 1):
            _assert_equal_state(step(trainer, reports, index), expected)
        assert grain.check(trainer, finish=True) == 3 and calls.count("private") == 2
