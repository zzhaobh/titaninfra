"""Two real CPU AdamW updates with virtual DP input ranks and a v2 DCP fork."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.training_engine import TrainingEngine

from tests.conftest import make_test_train_config
from tests.test_preload_resize import _next_update
from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.config import StreamConfig
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.data import token_dataloader
from titaninfra.data.token_dataloader import TokenTextDataLoader
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat


def _build(train, dp):
    cfg = TokenTextDataLoader.Config(
        streams=[StreamConfig(local="packed", stream_id="text", repeat=1)],
        shuffle=False,
        gas=train.global_batch_size // dp,
        legacy_quotas=True,  # Replay the historical packed-pool v2 cursor.
        training_steps=train.steps,
    )
    loaders = [
        TokenTextDataLoader(
            cfg,
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=None,
            max_context_length=train.seq_len,
            num_tokens_per_microbatch=train.seq_len,
        )
        for rank in range(dp)
    ]
    model = torch.nn.Linear(1, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    overrides = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    optimizer = _build_optimizer_config(train, overrides).build(model_parts=[model])
    scheduler = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=train.steps)).build(
        optimizers=optimizer, training_steps=train.steps
    )
    engine = object.__new__(TrainingEngine)
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.sdc_replayer = None
    engine.parallelism_context = SimpleNamespace(cp=1)
    manager = object.__new__(TitanInfraCheckpointManager)
    manager.exclude_from_loading = []
    manager.states = dict(
        model=ModelWrapper(model),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        train_state=engine,
        dataloader=loaders[0],
    )
    return SimpleNamespace(
        model=model, optimizer=optimizer, scheduler=scheduler, engine=engine, manager=manager, loaders=loaders
    )


def _snapshot(run):
    step = run.engine.num_completed_steps
    assert run.scheduler.state_dict()["last_epoch"] == step
    state = {"tokens": run.engine.ntokens_seen * len(run.loaders)}
    for name, param in run.model.named_parameters():
        (slot,) = [leaf.state[param] for leaf in run.optimizer.optimizers if param in leaf.state]
        assert int(slot["step"]) == step
        state[name] = param.detach().clone()
        for key in ("exp_avg", "exp_avg_sq"):
            value = slot[key]
            assert torch.isfinite(value).all() and value.norm() > 0
            state[f"{name}.{key}"] = value.clone()
    return state


def _step(run):
    step = run.engine.num_completed_steps
    batch = _next_update(run.loaders)
    labels = batch["labels"]
    count = int((labels != -100).sum())
    assert count == (3, 2)[step]
    assert batch["input"].tolist() == list(range(4 * step + 1, 4 * step + 5))
    run.optimizer.zero_grad()
    logits = run.model(batch["input"].float().reshape(-1, 1))
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum") / count
    loss.backward()
    entered = {}
    names = {p: name for name, p in run.model.named_parameters()}

    def record(leaf, args, kwargs):
        for group in leaf.param_groups:
            for param in group["params"]:
                assert names[param] not in entered
                entered[names[param]] = float(group["lr"])

    with ExitStack() as hooks:
        for leaf in run.optimizer.optimizers:
            hooks.enter_context(leaf.register_step_pre_hook(record))
        run.optimizer.step()
    # The virtual linear endpoint belongs to the scheduler after the second update.
    rate = 1e-4 * (1.0, 0.625)[step]
    assert entered == {"bias": rate * 0.5, "weight": rate}
    run.scheduler.step()
    run.engine.num_completed_steps += 1
    run.engine.ntokens_seen += batch["input"].numel() // len(run.loaders)
    return {**batch, "loss": loss.detach(), "count": count, "used": entered, "state": _snapshot(run)}


@pytest.mark.parametrize("old,new", [(2, 2), (2, 4), (4, 2)])
def test_preload_optimizer_resume_matches_next_update(tmp_path, monkeypatch, old, new):
    install_preserve_state_dtype_on_load_compat()
    train = make_test_train_config(
        data_loading="full_preload",
        seq_len=1,
        steps=2,
        global_batch_size=4,
        optimizer={"lr": 1e-4, "implementation": "for-loop", "layer_lr_overrides": {"^bias$": 0.5}},
        scheduler={"name": "linear", "warmup_steps": 0, "min_lr_ratio": 0.25},
    )
    pool = [({"input": torch.tensor([i])}, torch.tensor([-100 if i in (2, 5, 7) else 1])) for i in range(1, 9)]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: pool)
    monkeypatch.setattr(token_dataloader, "pack_stream_pool", lambda rows, *args, **kwargs: rows)
    source = _build(train, old)
    first = _step(source)
    path = tmp_path / "step-1"
    dcp.save(source.manager._flattened_model_states_sd(), checkpoint_id=path, no_dist=True)
    expected = _step(source)
    for name in ("weight", "bias"):
        assert not torch.equal(expected["state"][name], first["state"][name])

    resumed = _build(train, new)
    manager = resumed.manager
    manager._load_checkpoint(manager._states_to_load(False), str(path), from_hf=False, from_quantized=False)
    for loader in resumed.loaders[1:]:
        dcp.load({"dataloader": loader}, checkpoint_id=path, no_dist=True)
    torch.testing.assert_close(_snapshot(resumed), first["state"], rtol=0, atol=0)
    torch.testing.assert_close(_step(resumed), expected, rtol=0, atol=0)
    for loader in resumed.loaders:
        assert loader.state_dict()["yielded"] == (8 // new, 1, 4 // new, 1)
        with pytest.raises(StopIteration):
            next(loader)
