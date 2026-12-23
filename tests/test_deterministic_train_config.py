"""Strict determinism is explicit and keeps legacy recipe serialization stable."""

from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config


def test_training_determinism_requires_seed_and_uses_strict_boolean():
    train = make_test_train_config(seed=0)
    assert not train.deterministic_training
    assert "deterministic_training" not in train.model_dump()
    assert "deterministic_training" not in train.model_copy(update={"deterministic_training": False}).model_dump()
    for value in (0, 1, "true"):
        with pytest.raises(ValidationError, match="deterministic_training"):
            train.model_copy(update={"deterministic_training": value})
    strict = train.model_copy(update={"deterministic_training": True})
    assert strict.model_dump()["deterministic_training"] is True
    with pytest.raises(ValidationError, match="requires a training seed"):
        strict.model_copy(update={"seed": None})
    with pytest.raises(ValidationError, match="requires a training seed"):
        make_test_train_config(seed=None, deterministic_training=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_common_training_builder_forwards_strict_torchtitan_debug(enabled):
    from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
    from titaninfra.utils.resume import CheckpointSetup

    train = make_test_train_config(seed=0, deterministic_training=enabled)
    config = build_torchtitan_trainer_config(
        model_spec=MagicMock(),
        model_config=make_test_model_config(name="qwen3/0.6B"),
        train_config=train,
        hf_assets_path="/fake/tokenizer",
        dump_folder="./outputs",
        dataloader_cfg=MagicMock(),
        validator_cfg=MagicMock(),
        ckpt_setup=CheckpointSetup("checkpoints", "./outputs", None, False),
        ckpt_dir="checkpoints",
        build_quantization_config_fn=lambda mc: {},
    )
    assert config.debug.seed == 0
    assert config.debug.deterministic is enabled
    assert config.debug.deterministic_warn_only is False
