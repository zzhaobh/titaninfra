"""TrainConfig must not carry an encoder_mode field."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from titaninfra.config import TrainConfig


def test_field_absent():
    assert "encoder_mode" not in TrainConfig.model_fields


def test_encoder_mode_only_accepted_by_manifest_reader():
    with pytest.raises(ValidationError, match="encoder_mode"):
        make_test_train_config(encoder_mode="jinja", optimizer={"lr": 1e-5}, steps=10)
    cfg = make_test_train_config(optimizer={"lr": 1e-5}, steps=10)
    restored = TrainConfig.from_manifest({**cfg.model_dump(), "encoder_mode": "jinja"})
    assert restored == cfg and not hasattr(restored, "encoder_mode")
