"""Check exact optimizer selection before creating learners or online publishers."""

import json
from types import SimpleNamespace

import pytest

from recipes.inkling2_mini import sft
from tests.conftest import make_test_train_config
from titaninfra.config import MTPConfig
from titaninfra.speculative.checkpoint import draft_recipe_sha256


def test_private_binding_is_independent_and_legacy_resume_stays_on_adamw():
    from titaninfra.speculative.binding import bind_draft_optimizer

    mtp = MTPConfig(raw_model_path="/draft", lr=3e-5)
    policy = sft.train.optimizer
    new = bind_draft_optimizer(mtp, policy)
    assert new.optimizer.name == "DistMuon"
    assert new.optimizer.lr == new.optimizer.muon_lr == mtp.lr
    assert new.recipe_sha256 != draft_recipe_sha256(mtp)
    assert bind_draft_optimizer(mtp, policy, saved=new.recipe_sha256) == new
    old = bind_draft_optimizer(mtp, policy, saved=draft_recipe_sha256(mtp))
    assert old.optimizer.name == "AdamW"
    adamw = make_test_train_config().optimizer
    assert old == bind_draft_optimizer(mtp, adamw)
    for main, changed in [(adamw, mtp), (policy, mtp.model_copy(update={"lr": 2e-5}))]:
        with pytest.raises(ValueError, match="draft recipe"):
            bind_draft_optimizer(changed, main, saved=new.recipe_sha256)


def test_selected_draft_identity_precedes_rl_preflight_and_publication(tmp_path):
    from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError
    from titaninfra.rl.runtime.monarch import _checkpoint_draft

    mtp = MTPConfig(raw_model_path="/draft")
    train = SimpleNamespace(optimizer=sft.train.optimizer, resume_from=None, dump_folder=str(tmp_path), ckpt_subdir="ck")
    config = SimpleNamespace(mtp=mtp, train=train)
    current = _checkpoint_draft(config)
    assert current.optimizer.name == "DistMuon"
    for step, identity in [(1, draft_recipe_sha256(mtp)), (2, current.recipe_sha256)]:
        root = tmp_path / "ck" / f"step-{step}"
        root.mkdir(parents=True)
        (root / "rl_state.json").write_text(json.dumps({"inkling2_mtp": {"recipe_sha256": identity}}))
    assert _checkpoint_draft(config) == current
    assert _checkpoint_draft(config, planned=current.optimizer) == current
    train.resume_from = str(tmp_path / "ck" / "step-1")
    assert _checkpoint_draft(config).optimizer.name == "AdamW"
    assert _checkpoint_draft(config, planned=current.optimizer) == _checkpoint_draft(config)
    for malformed in (None, {}, {"recipe_sha256": None}, {"recipe_sha256": "0" * 64}):
        (tmp_path / "ck" / "step-1" / "rl_state.json").write_text(json.dumps({"inkling2_mtp": malformed}))
        with pytest.raises(CheckpointIntegrityError, match="draft"):
            _checkpoint_draft(config)
