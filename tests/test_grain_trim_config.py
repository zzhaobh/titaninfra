"""The physical execution width is optional and independent of the Grain budget."""

import pytest
from pydantic import ValidationError

from examples.inkling2_loop import build_config
from titaninfra.config import TrainConfig


def _recipe(**kwargs):
    return build_config("sft", hf_path="mini", data="data", output="out", **kwargs)[1]


@pytest.mark.parametrize("alignment", [True, False, 0, -128, 64, 129, 384, 65536, 128.0, "128"])
def test_trim_alignment_is_strict_and_divides_the_planned_width(alignment):
    with pytest.raises(ValidationError, match="grain_trim_alignment"):
        _recipe(grain_trim_alignment=alignment)


def test_trim_keeps_the_budget_and_round_trips_only_when_enabled():
    full = _recipe(grain_budget_policy="cumulative")
    assert "grain_trim_alignment" not in full.model_dump()
    trimmed = full.model_copy(update={"grain_trim_alignment": 128})
    values = trimmed.model_dump()
    assert values.pop("grain_trim_alignment") == 128
    assert values == full.model_dump()
    assert TrainConfig.model_validate_json(trimmed.model_dump_json()).grain_trim_alignment == 128
    assert trimmed.model_copy(update={"grain_trim_alignment": None}).model_dump() == values


@pytest.mark.parametrize(
    "changed",
    [
        {"seq_len": 256 + 8},
        {"local_batch_size": 2},
        {"data_loading": "full_preload", "num_workers": 0},
        {"chunked_loss": False},
        {"loss_num_chunks": 256},
    ],
)
def test_trim_revalidates_copied_training_options(changed):
    train = _recipe(grain_trim_alignment=128)
    with pytest.raises(ValueError, match="grain_trim_alignment"):
        train.model_copy(update=changed)


@pytest.mark.parametrize("mode", ["pretrain", "scratch"])
def test_trim_cannot_silently_apply_to_pretraining(mode):
    with pytest.raises(ValueError, match="grain_trim_alignment"):
        build_config(mode, hf_path="mini", data="data", output="out", grain_trim_alignment=128)
