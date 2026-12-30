"""CPU Grain FULL recovery with a frozen Mini target and a private DSpark optimizer."""

import json
import pickle
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.grain_train_support import recipe
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _row
from tests.test_draft_only_handoff import _read_target, _supervised, _target
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from tests.test_grain_resume import setup
from tests.test_grain_unified_layout_checkpoint import _Engine
from tests.test_mtp_matrix import _config
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.engine.grain import update
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.speculative.checkpoint import hash_target_snapshot

_WIDTH = 8
_STEPS = 4


@pytest.fixture
def inputs(tmp_path):
    hf = tmp_path / "hf"
    pin = _target(hf)
    source = stream(tmp_path, ["ABCDEFGH" + ch for ch in "JKLM"], pack_strategy="hard_truncate")
    cfg = config(source.config, global_batch_size=1, steps=_STEPS, mode="infinite")
    return NS(root=tmp_path, hf=hf, pin=pin, cfg=cfg)


@contextmanager
def _run(inputs, attempt=1, *, matrix=False, pin=None, concurrent=False):
    # The target is read from the tiny HF fixture. This exercises the DCP
    # transaction below the launch gate, without constructing a policy optimizer.
    root = inputs.root
    with ExitStack() as stack:
        model = _read_target(inputs.hf)
        owner = _supervised(matrix=matrix, frozen=not concurrent)
        train = recipe(
            seq_len=_WIDTH,
            global_batch_size=1,
            steps=_STEPS,
            shuffle=False,
            optimizer=_config() if matrix else {"implementation": "for-loop"},
            grain_end_policy="infinite",
            speculative=owner.draft.config,
        )
        choice = grain.select(train, setup(root))
        loader = inputs.cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=_WIDTH,
            num_tokens_per_microbatch=_WIDTH,
        )
        stack.callback(loader.close)
        engine = _Engine(
            model_parts=[model],
            num_completed_steps=0,
            optim=owner,
            mini_draft=owner,
            draft_only=not concurrent,
            draft_target_sha256=hash_target_snapshot(inputs.hf) if pin is None else pin,
        )
        manager = TitanInfraCheckpointManager.Config(
            folder=str(root / "checkpoints"),
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
        ).build(
            model_parts=[model],
            optimizers=None,
            lr_schedulers=None,
            ema=None,
            sd_adapter=None,
            extra_states={"train_state": engine, "dataloader": loader, "inkling2_mtp": owner},
        )
        stack.callback(manager.close)
        assert manager.states.pop("optimizer") is manager.states.pop("lr_scheduler") is None
        engine.checkpointer = manager
        schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=_STEPS))
        trainer = NS(
            engine=engine,
            dataloader=loader,
            grain_failed=False,
            grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
            config=NS(
                training=NS(steps=_STEPS),
                optim=NS(lr_scheduler=schedule),
                parallelism=NS(data_parallel_shard_degree=1, data_parallel_replicate_degree=1, expert_parallel_degree=1),
            ),
            output=NS(identity=NS(run_id="offline", attempt=attempt)),
            events=stack.enter_context((root / f"events-{attempt}").open("w")),
        )
        trainer.transaction = tx = grain.Transaction(trainer, choice, train)
        if choice.info:
            with torch.no_grad():
                model.tok_embeddings.weight.zero_()
        tx.validate(tx.load(manager.load))
        yield tx


def _step(tx, *, empty=False):
    def advance(trainer, iterator, u, rates):
        assert rates == {} and u.gas == 1
        batch = next(iterator)
        engine = trainer.engine
        owner = engine.mini_draft
        # Keep the complete committed input row. Only draft-anchor eligibility
        # changes on an empty update. The tiny fixture supplies deterministic taps.
        row = _row(batch.labels.flatten().tolist(), seed=413 + u.step)
        if empty:
            row.action_mask.zero_()
        metrics = owner.draft.update_rows(engine.model_parts[0], lambda: [row], expected_version=0)
        assert metrics["mtp/updated"] == int(not empty)
        owner.commit(0)
        engine.num_completed_steps += 1

    update(tx.trainer, advance, iter(tx.trainer.dataloader))


@pytest.mark.parametrize("matrix", [False, True], ids=["adamw", "dist_muon"])
def test_private_optimizer_resumes_across_empty_steps_with_no_policy_state(inputs, matrix):
    with _run(inputs, matrix=matrix) as tx:
        engine = tx.trainer.engine
        frozen = deepcopy(engine.model_parts[0].state_dict())
        for step, version in ((1, 0), (2, 1), (3, 1)):
            _step(tx, empty=step != 2)
            assert tx.manager.save(step)
            path = tx.root / f"step-{step}"
            keys = grain.extents(path)
            assert not any(k.startswith(("optimizer.", "lr_scheduler.", "ema.")) for k in keys)
            assert set(frozen) <= keys.keys()
            assert any(k.startswith("inkling2_mtp.decoder.") for k in keys)
            _, info = grain.header(path)
            assert info["step"] == step and info["policy_version"] == 0 and info["draft_version"] == version
            assert info["schedule"]["draft_target_sha256"] == inputs.pin
            assert info["schedule"]["inkling2_mtp"] == engine.mini_draft.draft.identity
            assert info["params"] == set() and "idle_encoders" not in info
            assert info["frozen"] == set(dict(engine.model_parts[0].named_parameters()))
            assert info["lr"] == {} and info["phase"] == {"lr": {}, "next_lr": {}, "metrics": {}}
            assert info["contract"][1] == {}
        private = deepcopy(engine.mini_draft.state_dict())
        rng = torch.get_rng_state()
        _step(tx)
        following = deepcopy(engine.mini_draft.state_dict())
        assert following["versions"].tolist() == [0, 2]
    with _run(inputs, 2, matrix=matrix) as restored:
        engine = restored.trainer.engine
        assert engine.num_completed_steps == restored.trainer.dataloader.index == 3
        assert torch.equal(torch.get_rng_state(), rng)
        assert grain.peek(restored.trainer) == info["next"]
        _assert_equal_state(engine.model_parts[0].state_dict(), frozen)
        _assert_equal_state(engine.mini_draft.state_dict(), private)
        _step(restored)
        _assert_equal_state(engine.mini_draft.state_dict(), following)
        _assert_equal_state(engine.model_parts[0].state_dict(), frozen)
        assert restored.manager.save(4, last_step=True)
        assert grain.header(restored.root / "step-4")[1]["draft_version"] == 2


def test_offline_checks_target_and_mode_before_overwriting_any_live_weight(inputs, monkeypatch):
    with _run(inputs) as tx:
        _step(tx, empty=True)
        assert tx.manager.save(1)
    monkeypatch.setattr(
        TitanInfraCheckpointManager, "_load_checkpoint", lambda *a, **kw: pytest.fail("unexpected restore")
    )
    for options in ({"pin": "a" * 64}, {"pin": "bad"}, {"concurrent": True}):
        with pytest.raises(ValueError, match="draft_only"), _run(inputs, 2, **options):
            pytest.fail("must not reach a changed target or concurrent run")


def test_aliased_target_cannot_gain_a_gradient_or_optimizer_slot(inputs):
    model = _read_target(inputs.hf)
    model.lm_head.weight = model.tok_embeddings.weight
    schedule = {"draft_target_sha256": inputs.pin, "inkling2_mtp": _supervised().draft.identity}
    layout, groups = grain.contract(model, (), 1, schedule)
    assert groups == {} and layout["lm_head.weight"] == layout["tok_embeddings.weight"]
    with pytest.raises(ValueError):
        grain.contract(model, (), 1, {"inkling2_mtp": schedule["inkling2_mtp"]})
    with pytest.raises(ValueError):
        grain.contract(model, [object()], 1, schedule)
    model.lm_head.weight.grad = torch.ones_like(model.lm_head.weight)
    with pytest.raises(ValueError):
        grain.contract(model, (), 1, schedule)
    model.lm_head.weight.grad = None
    model.lm_head.weight.requires_grad_(True)
    with pytest.raises(ValueError):
        grain.contract(model, (), 1, schedule)


def test_dcp_header_rejects_orphan_state_and_invalid_clock_even_after_rewrite(inputs):
    with _run(inputs) as tx:
        _step(tx)
        assert tx.manager.save(1)
        source = tx.root / "step-1"
        raw = tx.manager._flattened_model_states_sd()
        for fault in ("optimizer", "lr_scheduler", "both", "mode", "policy", "ahead", "clock", "idle", "lr"):
            path = inputs.root / fault
            info = pickle.loads(tx.snapshot)
            private = tx.manager.states["inkling2_mtp"].state_dict()
            states = {**raw, "inkling2_mtp": private}
            if fault in {"optimizer", "both"}:
                states["optimizer"] = {"stray": 1}
            if fault in {"lr_scheduler", "both"}:
                states["lr_scheduler"] = {"last_epoch": 1}
            if fault == "mode":
                del info["schedule"]["draft_target_sha256"]
            if fault == "policy":
                info["policy_version"] = 1
                private["versions"][0] = 1
            if fault == "ahead":
                info["draft_version"] = 2
                private["versions"][1] = 2
            if fault == "clock":
                info["draft_version"] = 0
            if fault == "idle":
                info["idle_encoders"] = {"lm_head.weight"}
            if fault == "lr":
                info["phase"]["lr"] = 0.01
            states["grain"] = {"snapshot": pickle.dumps(info)}
            dcp.save(states, checkpoint_id=path, no_dist=True)
            (path / "steps.jsonl").write_bytes((source / "steps.jsonl").read_bytes())
            with pytest.raises(ValueError):
                grain.header(path)
