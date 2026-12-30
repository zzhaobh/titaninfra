"""Only the eager Grain engine can own an offline DSpark optimizer."""

import pytest

from recipes.inkling2_mini import pretrain, sft
from titaninfra.config import DSparkConfig, preflight
from titaninfra.config.mtp import validate_mtp


@pytest.mark.parametrize("recipe", [pretrain, sft], ids=["text", "image-sft"])
def test_offline_draft_resolves_private_ownership_without_changing_grain(recipe, tmp_path):
    original = recipe.train.model_dump_json()
    path = str(tmp_path / "unopened-mini")
    concurrent = DSparkConfig(raw_model_path=path)
    joint = recipe.train.model_copy(update={"speculative": concurrent})
    assert not joint.speculative.draft_only
    validate_mtp(recipe.model, joint, joint.speculative, streams=recipe.streams)
    candidate = preflight(model=recipe.model, train=joint, cluster=recipe.cluster, analyze_shapes=True).require_valid()
    assert candidate.draft_optimizer is not None

    offline = joint.model_copy(update={"speculative": DSparkConfig(raw_model_path=path, draft_only=True)})
    assert offline.speculative.draft_only
    assert offline.optimizer == joint.optimizer
    validate_mtp(recipe.model, offline, offline.speculative, streams=recipe.streams)
    plan = preflight(model=recipe.model, train=offline, cluster=recipe.cluster, analyze_shapes=True)
    selected = plan.require_valid()
    assert selected.ownership.draft_only and not selected.ownership.trainable
    assert not candidate.ownership.draft_only and candidate.ownership.trainable
    assert selected.draft_optimizer == candidate.draft_optimizer
    assert selected.inputs == candidate.inputs
    assert selected.mesh == candidate.mesh
    assert selected.execution == candidate.execution
    assert not joint.speculative.draft_only
    assert recipe.train.model_dump_json() == original


def test_offline_adamw_rejects_offloaded_target_before_gather(tmp_path):
    from tests.conftest import make_test_train_config

    request = DSparkConfig(raw_model_path=str(tmp_path / "draft"), draft_only=True)
    train = make_test_train_config(data_loading="streaming", speculative=request, local_batch_size=1)
    assert train.optimizer.name == "AdamW"
    target = pretrain.model.model_copy(update={"cpu_offload": True})
    with pytest.raises(ValueError, match="GPU-resident target projections"):
        validate_mtp(target, train, request, streams=pretrain.streams)


def test_direct_launch_rejects_mutable_target_before_assets_or_target_initialization(tmp_path, monkeypatch):
    from titaninfra.engine.pretrain import run_train

    def unexpected(*args, **kwargs):
        pytest.fail("draft_only reached asset loading or worker admission")

    monkeypatch.setattr("titaninfra.config.mtp.validate_mtp_assets", unexpected)
    monkeypatch.setattr("titaninfra.planning.admission.bind_report", unexpected)
    draft = DSparkConfig(raw_model_path=str(tmp_path / "draft"), draft_only=True)
    offline = sft.train.model_copy(update={"speculative": draft})
    with pytest.raises(ValueError, match="draft_only"):
        mutable = sft.model.model_copy(update={"freeze_expert_bias": False})
        run_train(mutable, offline, sft.streams, hf_ckpt_path=str(tmp_path / "target"))


def test_private_training_needs_a_real_hf_source_before_opening_raw_assets(tmp_path):
    from titaninfra.config.mtp import validate_mtp_assets

    request = DSparkConfig(raw_model_path=str(tmp_path / "unopened"), draft_only=True)
    train = sft.train.model_copy(update={"initial_load_path": None, "initial_load_in_hf": False, "speculative": request})
    with pytest.raises(ValueError, match="draft_only.*HF"):
        validate_mtp_assets(request, train=train)


def test_offline_draft_is_not_an_rl_training_algorithm(tmp_path):
    from recipes.inkling2_mini import grpo

    config = grpo.config
    path = str(tmp_path / "mini")
    concurrent = DSparkConfig(raw_model_path=path)
    validate_mtp(config.model, config.train, concurrent, rl=True)
    draft = DSparkConfig(raw_model_path=path, draft_only=True)
    with pytest.raises(ValueError, match="draft_only"):
        validate_mtp(config.model, config.train, draft, rl=True)
    with pytest.raises(ValueError, match="draft_only"):
        config.model_copy(update={"speculative": draft})
