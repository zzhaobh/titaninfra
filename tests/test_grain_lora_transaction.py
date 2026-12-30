"""Native TorchTitan LoRA views with a sealed Grain step and a fresh training process."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from tests.test_grain_resume import setup
from tests.test_lora_checkpoint import LORA, Fixture, base_state
from titaninfra.checkpointing import grain as ck
from titaninfra.checkpointing.lora import LoRACheckpointManager
from titaninfra.engine._pretrain_helpers import _build_lora_checkpoint_type_map, _build_optimizer_config
from titaninfra.engine.grain import update
from titaninfra.optimizers.resume import LRSchedulersContainer as LR


class _Progress:
    def __init__(self, engine):
        self.engine = engine

    def state_dict(self):
        return {"step": self.engine.num_completed_steps, "ntokens_seen": 0}

    def load_state_dict(self, state):
        self.engine.num_completed_steps = state["step"]


def _start(stack, root, cfg, base, *, external=None, attempt=1):
    train = recipe(
        steps=2, initial_load_path=str(base), initial_load_model_only=True, optimizer={"implementation": "for-loop"}
    )
    initial = setup(root, base)
    if external is None:
        choice = ck.select(train, initial)
    else:
        # Protected writers are read in place. No migration into this run's output folder.
        choice = ck.candidate(external, train)
    selected = choice.setup(setup(root), lora_base=initial)
    loader = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=train.seq_len,
        num_tokens_per_microbatch=train.seq_len,
    )
    stack.callback(loader.close)
    model = Fixture()
    optim = _build_optimizer_config(train, []).build(model_parts=[model])
    schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    lr = LR(schedule, optimizers=optim.optimizers, training_steps=2)
    engine = NS(model_parts=[model], optim=NS(lr_schedulers=lr), num_completed_steps=0)
    manager = LoRACheckpointManager(
        config=LoRACheckpointManager.Config(
            folder=str(root / "checkpoints"),
            initial_load_path=selected.initial_load_path,
            initial_load_model_only=True,
            initial_load_in_hf=selected.initial_load_in_hf,
            lora=LORA,
            model_param_checkpoint_type_map=_build_lora_checkpoint_type_map(NS(lora=LORA)),
            keep_latest_k=0,
            interval=1,
            last_save_model_only=False,
            last_save_in_hf=False,
        ),
        model_parts=[model],
        optimizers=optim,
        lr_schedulers=lr,
        ema=None,
        sd_adapter=None,
        extra_states={"dataloader": loader, "train_state": _Progress(engine)},
    )
    stack.callback(manager.close)
    engine.checkpointer = manager
    root.mkdir(exist_ok=True)
    trainer = NS(
        engine=engine,
        config=NS(training=NS(steps=2), optim=NS(lr_scheduler=schedule)),
        output=NS(identity=NS(run_id="run", attempt=attempt)),
        dataloader=loader,
        grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
        events=stack.enter_context((root / f"events-{attempt}").open("w")),
    )
    trainer.transaction = ck.Transaction(trainer, choice, train)
    return trainer.transaction


def _restore(tx):
    reads = []
    original = tx.reader

    def record(states, checkpoint_id, **kwargs):
        reads.append((Path(checkpoint_id), set(states)))
        original(states, checkpoint_id, **kwargs)

    tx.reader = record
    tx.validate(tx.load(tx.manager.load))
    return reads


def _advance(tx):
    results = []

    def step(trainer, iterator, unit, metrics):
        engine = trainer.engine
        model = engine.model_parts[0]
        optim = tx.manager.states["optimizer"]
        optim.zero_grad()
        for _ in range(unit.gas):
            batch = next(iterator)
            labels = batch.labels.flatten()
            target = torch.where(labels.eq(-100), labels, labels % 16)
            logits = model(batch.input.flatten() % 16)
            loss = torch.nn.functional.cross_entropy(logits, target.long())
            loss.backward()
            results.append((batch.input.tolist(), target.tolist(), loss.item()))
        optim.step()
        engine.optim.lr_schedulers.step()
        engine.num_completed_steps += 1
        model.offset.add_(0.125)

    update(tx.trainer, step, iter(tx.trainer.dataloader))
    return results


@pytest.mark.parametrize("external", [False, True])
def test_native_base_then_step_restores_next_grain_update(tmp_path, external):
    source = stream(tmp_path, [c * 897 for c in "abcd"], pack_strategy="no_pack")
    cfg = config(source.config, global_batch_size=2, steps=2)
    base = tmp_path / "base"
    original = base_state(Fixture())
    dcp.save(original, checkpoint_id=base, no_dist=True)
    with ExitStack() as stack:
        fresh = _start(stack, tmp_path, cfg, base)
        assert _restore(fresh) == [(base, {"model"})]
        _advance(fresh)
        assert fresh.save(1)
        cursor = fresh.trainer.dataloader.state_dict()
        step = tmp_path / "checkpoints/step-1"
        data, info = ck.header(step)
        assert data["planner"]["key"] == fresh.trainer.grain_key
        assert info["frozen"] == {"projection.weight", "embedding.weight"}
        assert info["model"] == {
            "projection.lora_a.weight",
            "projection.lora_b.weight",
            "head.weight",
            "head.bias",
            "offset",
        }
        assert f"titaninfra_lora.{fresh.lora_binding.sha256}" in ck.extents(step)
        expected = _advance(fresh)
        final = fresh.trainer.engine.model_parts[0].state_dict()
        destination = tmp_path / "next" if external else tmp_path
        resumed = _start(stack, destination, cfg, base, external=step if external else None, attempt=2)
        assert _restore(resumed) == [(base, {"model"}), (step, set(resumed.manager.states))]
        assert Path(resumed.manager.folder) == destination / "checkpoints"
        assert resumed.trainer.dataloader.state_dict() == cursor
        assert resumed.trainer.engine.num_completed_steps == 1
        assert _advance(resumed) == expected
        for key, tensor in resumed.trainer.engine.model_parts[0].state_dict().items():
            assert torch.equal(tensor, final[key]), key
        assert resumed.save(2, last_step=True)
        assert ck.header(destination / "checkpoints/step-2")[1]["step"] == 2


def test_grain_setup_never_infers_a_lora_base_from_a_training_step(tmp_path):
    base = tmp_path / "hf"
    base.mkdir()
    output = setup(tmp_path)
    initial = setup(tmp_path, base, hf=True)
    legacy = ck.Selection(path=tmp_path / "step-1", info={"step": 1, "schedule": None}, folder=True)
    assert legacy.setup(output) == output
    with pytest.raises(ValueError, match="Cannot switch"):
        legacy.setup(output, lora_base=initial)
    lora = replace(legacy, info={"step": 1, "schedule": {"lora": {}}})
    with pytest.raises(ValueError, match="Cannot switch"):
        lora.setup(output)
    assert lora.setup(output, lora_base=initial) == initial
    seed = ck.Selection(tmp_path / "step-0", model_only=True, folder=True)
    with pytest.raises(ValueError, match="step-0"):
        seed.setup(output, lora_base=initial)


def test_ordinary_restore_never_authorizes_two_reads(tmp_path):
    tx = object.__new__(ck.Transaction)
    tx.preload = lambda: None
    tx.selection = ck.Selection(path=tmp_path, model_only=True)
    tx.group = NS(agree=lambda fn: fn())
    tx.manager = NS()
    tx.reader = lambda *args, **kwargs: pytest.fail("unexpected read")

    def duplicate():
        for _ in range(2):
            tx.manager._load_checkpoint({"model": object()}, tmp_path, from_hf=False, from_quantized=False)
        return True

    with pytest.raises(ValueError, match="inconsistent Grain"):
        tx.load(duplicate)


def test_both_native_requests_are_checked_before_any_tensor_read(tmp_path):
    source = stream(tmp_path, [c * 897 for c in "abcd"], pack_strategy="no_pack")
    cfg = config(source.config, global_batch_size=2, steps=2)
    base = tmp_path / "base"
    dcp.save(base_state(Fixture()), checkpoint_id=base, no_dist=True)
    with ExitStack() as stack:
        fresh = _start(stack, tmp_path, cfg, base)
        _restore(fresh)
        _advance(fresh)
        assert fresh.save(1)
        step = tmp_path / "checkpoints/step-1"
        destination = tmp_path / "next"
        with pytest.raises(ValueError, match="model-only"):
            ck.select(recipe(initial_load_model_only=True), setup(destination, step))
        other = tmp_path / "other"
        dcp.save(base_state(Fixture()), checkpoint_id=other, no_dist=True)
        with pytest.raises(ValueError, match="LoRA"):
            _start(stack, destination, cfg, other, external=step, attempt=2)

        tx = _start(stack, destination, cfg, base, external=step, attempt=3)
        tx.reader = lambda *args, **kwargs: pytest.fail("cannot copy the base before validating both reads")
        m = tx.manager
        first = ({"model": m._resume_base_model_view}, base)
        second = (m._states_to_load(False), step)

        def resolve(requests):
            assert Path(m.folder) == step.parent
            for states, checkpoint_id in requests:
                m._load_checkpoint(states, checkpoint_id, from_hf=False, from_quantized=False)
            return True

        wrong_view = ({"model": m._fresh_start_model_view}, base)
        cursor_swap = ({**second[0], "dataloader": object()}, step)
        faults = [
            [first],
            [second],
            [first, first],
            [second, first],
            [first, second, second],
            [wrong_view, second],
            [first, (second[0], base)],
            [first, cursor_swap],
        ]
        for key in ("optimizer", "lr_scheduler", "train_state", "dataloader", "grain", "titaninfra_lora"):
            faults.append([first, ({k: v for k, v in second[0].items() if k != key}, step)])
        for requests in faults:
            with pytest.raises(ValueError):
                tx.load(resolve, requests)
            assert Path(m.folder) == destination / "checkpoints"
            assert not tx.loaded and not tx._base_loaded

        # DCP contents changing after selection must invalidate the prior binding.
        shard = next(base.glob("*.distcp"))
        with shard.open("ab") as stream_file:
            stream_file.write(b"x")
        with pytest.raises(ValueError, match="base files changed"):
            tx.load(m.load)


def test_unverified_legacy_binding_cannot_enable_lora_restore():
    forged = NS(sha256="a" * 64, base_sha256="b" * 64, verify=lambda: None)
    with pytest.raises(ValueError, match="verified"):
        ck._lora_schedule(NS(lora_binding=forged), ck.Selection())
    with pytest.raises(ValueError, match="verified"):
        ck._lora_schedule(NS(), ck.Selection(info={"schedule": {"lora": {"sha256": forged.sha256}}}))
