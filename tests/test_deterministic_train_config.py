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
    )
    assert config.debug.seed == 0
    assert config.debug.deterministic is enabled
    assert config.debug.deterministic_warn_only is False


@pytest.mark.parametrize("strict,worker_seed", [(False, 42), (True, 0), (True, 42), (True, 2**32 + 9)])
def test_grain_host_streams_follow_effective_seed_and_restore(monkeypatch, strict, worker_seed):
    import random
    from types import SimpleNamespace

    import numpy as np
    import torch

    from titaninfra.checkpointing import grain as checkpoint
    from titaninfra.engine import grain, train_step

    class EngineCreated(Exception):
        pass

    def initialize_engine(engine):
        # Simulate TorchTitan applying a rank-specific seed before the loader exists.
        torch.random.default_generator.manual_seed(worker_seed)
        engine.parallelism_context = SimpleNamespace(cp_enabled=False)

    def initialize_trainer(trainer, config):
        assert isinstance(trainer, train_step.OfflineTrainer)
        assert issubclass(trainer.engine_cls, train_step.TrainingEngine)
        trainer.engine_cls()
        raise EngineCreated

    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_step.TrainingEngine, "__init__", initialize_engine)
    monkeypatch.setattr(train_step.TorchTitanTrainer, "__init__", initialize_trainer)
    config = SimpleNamespace(parallelism=SimpleNamespace())
    train = make_test_train_config(data_loading="streaming", seed=42, deterministic_training=strict)
    original = checkpoint.capture()
    try:
        for previous in (71, 72):
            random.seed(previous)
            np.random.seed(previous)
            with pytest.raises(EngineCreated):
                grain.build(config, train, None)
            expected = worker_seed if strict else previous
            assert draw() == (
                random.Random(expected).random(),
                np.random.RandomState(expected % 2**32).random_sample(),
                torch.rand((), generator=torch.Generator().manual_seed(worker_seed)).item(),
            )
            committed = checkpoint.capture()
            next_draw = draw()
            draw()
            checkpoint.restore({0: committed}, 0)
            assert draw() == next_draw
    finally:
        checkpoint.restore({0: original}, 0)
