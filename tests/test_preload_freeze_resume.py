"""Native CPU DCP round trips for historical and physical full-preload freezing."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.optim import AdamW

from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.checkpointing.preload import bind_preload_freeze, select_preload_freeze
from titaninfra.optimizers.resume import LRSchedulersContainer, OptimizersContainer
from titaninfra.planning.ownership import resolve_parameter_ownership
from titaninfra.utils.resume import CheckpointSetup

_MODEL = SimpleNamespace(family="qwen3")


def _train(*patterns, overrides=None, exclude=(), model_only=False):
    return SimpleNamespace(
        freeze_params=list(patterns),
        optimizer=SimpleNamespace(name="AdamW", layer_lr_overrides=overrides),
        initial_load_model_only=model_only,
        exclude_from_loading=list(exclude),
    )


def _setup(root):
    return CheckpointSetup("checkpoints", str(root), None, False)


@dataclass
class _Progress:
    step: int = 0

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        self.step = state["step"]


@contextmanager
def _job(root, train, *, historical=False, rate=0.01):
    setup = _setup(root)
    decision = None if historical else select_preload_freeze(setup, train, _MODEL)
    legacy = historical or decision.legacy_zero_lr
    model = torch.nn.Linear(2, 1)
    owners = resolve_parameter_ownership([model], freeze_params=train.freeze_params, legacy_zero_lr=legacy)
    active = owners.apply([model])
    groups = [AdamW.Config(pattern="bias", lr=0.0, fused=False)] if legacy else []
    groups.append(AdamW.Config(pattern=".*", lr=rate, fused=False))
    optim = OptimizersContainer.Config(optimizers=groups).build(model_parts=[model])
    schedule = LRSchedulersContainer.Config(warmup_steps=2).build(optimizers=optim, training_steps=6)
    owners.verify([model], optim, clipping=active)
    progress = _Progress()
    manager = TitanInfraCheckpointManager.Config(
        folder=str(root / setup.ckpt_subdir), interval=1, keep_latest_k=0, last_save_model_only=False
    ).build(
        model_parts=[model],
        optimizers=optim,
        lr_schedulers=schedule,
        ema=None,
        extra_states={"train_state": progress, "dataloader": {"token_loader_version": 3}},
        sd_adapter=None,
    )
    try:
        if decision is not None:
            bind_preload_freeze(SimpleNamespace(checkpointer=manager), decision, ownership=owners)
        yield SimpleNamespace(
            manager=manager,
            model=model,
            active=active,
            optim=optim,
            schedule=schedule,
            progress=progress,
        )
    finally:
        manager.close()


def _step(job):
    job.optim.zero_grad(set_to_none=True)
    job.model(torch.ones(1, 2)).sum().backward()
    norm = torch.nn.utils.clip_grad_norm_(job.active, 1)
    job.optim.step()
    job.schedule.step()
    job.progress.step += 1
    return norm.item()


def _same_update(actual, expected):
    assert actual.progress.step == expected.progress.step
    torch.testing.assert_close(actual.model.state_dict(), expected.model.state_dict(), rtol=0, atol=0)
    assert actual.schedule.get_host_lrs_per_scheduler() == expected.schedule.get_host_lrs_per_scheduler()
    for key, value in expected.optim.state_dict().items():
        if key.startswith("state."):
            torch.testing.assert_close(actual.optim.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("historical", [True, False])
def test_freeze_preserves_clipping_slots_and_next_update_across_two_restores(tmp_path, historical):
    train = _train("bias")
    with _job(tmp_path, train, historical=historical) as reference:
        original = reference.model.bias.detach().clone()
        assert _step(reference) == pytest.approx((3 if historical else 2) ** 0.5)
        assert reference.manager.save(1)
        step = tmp_path / "checkpoints/step-1"
        keys = dcp.FileSystemReader(step).read_metadata().state_dict_metadata
        assert "bias" in keys
        assert ("optimizer.state.bias.exp_avg" in keys) is historical
        assert ("optimizer.param_groups.bias.lr" in keys) is historical
        assert any("titaninfra_preload_freeze" in k for k in keys) is not historical
        for saved_step in (1, 2):
            decision = select_preload_freeze(_setup(tmp_path), train, _MODEL)
            assert decision.legacy_zero_lr is historical
            if saved_step == 2:
                assert decision.saved_key and ("zero_lr" in decision.saved_key) is historical
            with _job(tmp_path, train) as restored:
                assert restored.manager.load()
                _same_update(restored, reference)
                assert restored.model.bias.requires_grad is historical
                assert _step(restored) == _step(reference)
                _same_update(restored, reference)
                torch.testing.assert_close(restored.model.bias, original, rtol=0, atol=0)
                if saved_step == 1:
                    assert restored.manager.save(2)
    # Removing every rule is an explicit mismatch once either variant has a stamp.
    with _job(tmp_path, _train()) as changed:
        before = changed.model.weight.detach().clone()
        with pytest.raises(dcp.CheckpointException, match="freeze identity"):
            changed.manager.load()
        assert changed.progress.step == 0
        torch.testing.assert_close(changed.model.weight, before, rtol=0, atol=0)


def test_unmarked_dcp_needs_proof_and_never_infers_freeze_from_a_zero_rate_alone(tmp_path):
    train = _train("bias")
    with _job(tmp_path, train, historical=True) as old:
        _step(old)
        assert old.manager.save(1)
    setup = _setup(tmp_path)
    # Explicit zero multipliers were indistinguishable from freeze in this format.
    # No requested rule keeps the old optimizer's normal live-rate override.
    with _job(tmp_path, _train(), rate=0.02) as normal:
        assert normal.manager.load()
        assert normal.model.bias.requires_grad
        assert normal.optim.state_dict()["param_groups.bias.initial_lr"] == 0.02
    with pytest.raises(ValueError, match="Historical zero-LR freeze differs"):
        select_preload_freeze(setup, _train("weight"), _MODEL)
    with pytest.raises(ValueError, match="dedicated legacy"):
        select_preload_freeze(setup, _train("bias", overrides={"bias": 0.0}), _MODEL)
    with pytest.raises(ValueError, match="full training resume"):
        select_preload_freeze(setup, _train("bias", exclude=("lr_scheduler",)), _MODEL)
    assert not select_preload_freeze(
        setup, _train("bias", exclude=("optimizer", "lr_scheduler")), _MODEL
    ).legacy_zero_lr
    seed = str(tmp_path / "checkpoints/step-1")
    initial = replace(_setup(tmp_path / "fresh"), initial_load_path=seed)
    assert select_preload_freeze(initial, train, _MODEL).legacy_zero_lr
    assert not select_preload_freeze(initial, _train("bias", model_only=True), _MODEL).legacy_zero_lr
    assert not select_preload_freeze(replace(initial, initial_load_in_hf=True), train, _MODEL).legacy_zero_lr
    assert select_preload_freeze(replace(setup, initial_load_in_hf=True), train, _MODEL).legacy_zero_lr


def test_unfrozen_preload_keeps_the_native_terminal_hf_save():
    from tests.conftest import make_test_model_config, make_test_train_config
    from tests.training_controls import build_ordinary_config

    model = make_test_model_config(name="qwen3/debugmodel")
    train = make_test_train_config(data_loading="full_preload", last_save_model_only=True, last_save_in_hf=True)
    manager = build_ordinary_config(model, train).checkpointer
    assert manager.last_save_model_only and manager.last_save_in_hf


@pytest.mark.parametrize(
    ("source", "export_hf", "reject"),
    [("fresh", True, True), ("frozen", True, True), ("legacy", True, False), ("fresh", False, False)],
)
def test_preload_hf_guard_uses_the_selected_freeze_before_input(tmp_path, monkeypatch, source, export_hf, reject):
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.checkpointing import preload
    from titaninfra.engine import pretrain

    if source != "fresh":
        with _job(tmp_path, _train("bias"), historical=source == "legacy") as writer:
            _step(writer)
            assert writer.manager.save(1)

    model = make_test_model_config(name="qwen3/debugmodel")
    train = make_test_train_config(
        data_loading="full_preload",
        dump_folder=str(tmp_path),
        freeze_params=["bias"],
        last_save_model_only=export_hf,
        last_save_in_hf=export_hf,
    )

    class ReachedInput(Exception):
        pass

    # Stop immediately after the real checkpoint selector and export guard.
    def stop_at_cursor(setup, recipe):
        assert setup == _setup(tmp_path) and recipe is train
        raise ReachedInput

    monkeypatch.setattr(preload, "check_mix_cursor", stop_at_cursor)
    expected = (
        pytest.raises(ValueError, match="full_preload cannot export frozen") if reject else pytest.raises(ReachedInput)
    )
    with expected:
        pretrain._run_torchtitan_token_backend(
            model,
            train,
            streams=[],
            hf_ckpt_path=None,
            task_name=None,
            _batch_validator=None,
            _run_output=None,
            model_spec=None,
            hf_assets_path="/unused",
            stage="pretrain",
        )


def test_rule_identity_and_global_ownership_checked_before_load(tmp_path):
    with _job(tmp_path, _train("bias")) as writer:
        _step(writer)
        assert writer.manager.save(1)
    with pytest.raises(ValueError, match="optimizer ownership"), _job(tmp_path, _train("weight")):
        pytest.fail("a different trainable parameter must not replace the saved owner")
    with pytest.raises(ValueError, match="freeze identity"), _job(tmp_path, _train("^bias$")):
        pytest.fail("a different rule must not silently adopt this checkpoint")
    decision = select_preload_freeze(_setup(tmp_path), _train("bias"), _MODEL)
    legacy = resolve_parameter_ownership([torch.nn.Linear(2, 1)], freeze_params=["bias"], legacy_zero_lr=True)
    with pytest.raises(ValueError, match="matching global"):
        bind_preload_freeze(SimpleNamespace(checkpointer=SimpleNamespace()), decision, ownership=legacy)
    larger = resolve_parameter_ownership([torch.nn.Linear(3, 1)], freeze_params=["bias"])
    with pytest.raises(ValueError, match="freeze identity"):
        bind_preload_freeze(SimpleNamespace(checkpointer=SimpleNamespace()), decision, ownership=larger)


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("current_zero_only", "Historical zero-LR freeze differs"),
        ("changed_group_rate", "Historical zero-LR freeze differs"),
        ("missing_initial", "Incomplete historical"),
        ("extra_slot", "Orphan full_preload"),
        ("extra_identity", "conflicting full_preload freeze identities"),
    ],
)
def test_bad_historical_rate_or_conflicting_metadata_cannot_reach_optimizer(tmp_path, corruption, message):
    train = _train("bias")
    with _job(tmp_path, train, historical=True) as old:
        _step(old)
        state = old.manager._flattened_model_states_sd()
        flat = state["optimizer"] = old.optim.state_dict()
        if corruption == "current_zero_only":
            flat["param_groups.bias.initial_lr"] = 0.01
        elif corruption == "changed_group_rate":
            flat["param_groups.bias.lr"] = 0.01
        elif corruption == "missing_initial":
            del flat["param_groups.bias.initial_lr"]
        elif corruption == "extra_slot":
            flat["state.missing.exp_avg"] = torch.ones(1)
        else:
            state["train_state"] = {
                **old.progress.state_dict(),
                "titaninfra_preload_freeze_v1_frozen_" + "a" * 64: True,
                "titaninfra_preload_freeze_v1_zero_lr_" + "b" * 64: True,
            }
        dcp.save(state, checkpoint_id=tmp_path / "checkpoints/step-1", no_dist=True)
    with pytest.raises(ValueError, match=message):
        select_preload_freeze(_setup(tmp_path), train, _MODEL)


def test_execution_and_freeze_tags_coexist_when_both_are_active(tmp_path):
    train = _train("bias")
    with _job(tmp_path, train) as writer:
        writer.manager._execution_tag = "e" * 64
        _step(writer)
        assert writer.manager.save(1, last_step=True)
    keys = dcp.FileSystemReader(tmp_path / "checkpoints/step-1").read_metadata().state_dict_metadata
    assert "train_state.titaninfra_execution_" + "e" * 64 in keys
    assert any(key.startswith("train_state.titaninfra_preload_freeze_v1_frozen_") for key in keys)
    with _job(tmp_path, train) as reader:
        reader.manager._execution_tag = ""
        with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
            reader.manager.load()
        reader.manager._execution_tag = "e" * 64
        assert reader.manager.load()
