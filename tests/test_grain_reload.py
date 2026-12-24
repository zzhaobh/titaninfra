import pytest

from tests.grain_train_support import recipe
from titaninfra.config import StreamConfig, TrainConfig
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.config.train import resolve_warmup_steps


@pytest.fixture(params=["dict", "json"])
def reload_config(request):
    def reload(model):
        if request.param == "dict":
            return type(model).model_validate(model.model_dump())
        return type(model).model_validate_json(model.model_dump_json())

    return reload


@pytest.mark.parametrize("kind", ["text", "messages"])
def test_stream(reload_config, kind):
    stream = StreamConfig(local="train", tokenizer_name="qwen3", data_type=kind, repeat=1)
    restored = reload_config(stream)
    validate_scheduling_combination([restored], recipe())
    assert restored == stream
    assert "add_bos_eos" not in restored.model_fields_set
    assert restored.add_bos_eos is True


@pytest.mark.parametrize("mix", [{"choose": 3}, {"repeat": 2}, {"proportion": 1}])
def test_training(reload_config, mix):
    val = StreamConfig(local="val", tokenizer_name="qwen3", data_type="messages")
    options = recipe(val_streams=[val], eval_steps=1).model_dump(exclude_unset=True)
    del options["scheduler"]["warmup_steps"]
    options["scheduler"]["warmup_ratio"] = 0.25
    if "proportion" in mix:
        options["steps"] = 100
    cfg = TrainConfig(**options)
    restored = reload_config(cfg)
    assert restored == cfg
    assert ("steps" in restored.model_fields_set) == ("proportion" in mix)
    assert "warmup_steps" not in restored.scheduler.model_fields_set
    assert resolve_warmup_steps(restored, 12) == 3
    assert "add_bos_eos" not in restored.val_streams[0].model_fields_set
    stream = reload_config(StreamConfig(local="train", tokenizer_name="qwen3", **mix))
    validate_scheduling_combination([stream], restored)
    if "proportion" not in mix:
        with pytest.raises(ValueError, match="steps"):
            validate_scheduling_combination(
                [stream.model_copy(update={"choose": None, "repeat": None, "proportion": 1})], restored
            )


def test_explicit(reload_config):
    for key, value in (("predownload", None), ("shuffle_algo", "py1br"), ("shuffle_block_size", 256), ("epoch_size_margin", 0.05)):
        with pytest.raises(ValueError, match=key):
            recipe(**{key: value})
    with pytest.raises(ValueError, match="epoch_size_margin"):
        StreamConfig(local="train", tokenizer_name="qwen3", epoch_size_margin=0.05)
    with pytest.raises(ValueError, match="add_bos_eos"):
        StreamConfig(local="val", tokenizer_name="qwen3", data_type="messages", add_bos_eos=True)
    stream = StreamConfig(local="train", tokenizer_name="qwen3", add_bos_eos=False, repeat=1)
    restored = reload_config(stream)
    assert restored.add_bos_eos is False
    validate_scheduling_combination([restored], recipe())
    with pytest.raises(ValueError, match="data_loading"):
        recipe(data_loading="mds", global_batch_size=-1, steps=100, val_streams=[stream], eval_steps=1)
