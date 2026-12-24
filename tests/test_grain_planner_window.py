"""The Grain probe width is independent of batch geometry and committed progress."""

import json
from contextlib import closing
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import StreamConfig, TrainConfig


@pytest.mark.parametrize("value", [None, True, False, 0, -1, 1025, 128.0, "128"])
def test_strict_planner_window(value):
    with pytest.raises(ValidationError, match="grain_planner_window"):
        recipe(grain_planner_window=value)


@pytest.mark.parametrize("width", [1, 16, 128, 1024])
def test_default_is_implicit_and_explicit_width_round_trips(width):
    base = recipe()
    assert base.grain_planner_window == 16
    assert "grain_planner_window" not in base.model_dump()
    assert TrainConfig.from_manifest(base.model_dump()).grain_planner_window == 16

    configured = base.model_copy(update={"grain_planner_window": width})
    values = configured.model_dump()
    assert values.pop("grain_planner_window") == width
    assert values == base.model_dump()
    restored = TrainConfig.model_validate_json(configured.model_dump_json())
    assert restored.grain_planner_window == width
    assert "grain_planner_window" in restored.model_fields_set


def test_edits_are_validated_before_changing_the_recipe():
    train = recipe()
    fields = train.model_fields_set.copy()
    with pytest.raises(ValidationError, match="grain_planner_window"):
        train.grain_planner_window = 0
    assert train.grain_planner_window == 16 and train.model_fields_set == fields
    train.grain_planner_window = 128
    with pytest.raises(ValidationError, match="grain_planner_window"):
        train.model_copy(update={"grain_planner_window": 1025})
    with pytest.raises(ValidationError, match="grain_planner_window"):
        train.data_loading = "full_preload"
    assert train.data_loading == "streaming" and train.grain_planner_window == 128


@pytest.mark.parametrize("width", [16, 128])
def test_no_silent_window_on_in_memory(width):
    with pytest.raises(ValidationError, match="grain_planner_window"):
        recipe(data_loading="full_preload", grain_planner_window=width)


def test_grain_train_and_validation_probe_width_and_bidirectional_resume(tmp_path):
    from titaninfra.data.grain_loader import _batch_id
    from titaninfra.engine.grain import loaders, resume_options

    path = tmp_path / "rows.jsonl"
    path.write_text("".join(f'{{"text":"example {i} with several tokens of text"}}\n' for i in range(160)))
    stream = StreamConfig(local=str(path), tokenizer_name="qwen3", add_bos_eos=False)
    # Commit one calibration step and restore across the transition to the main step.
    base = recipe(
        steps=1,
        moe_bias_schedule={"calibration_steps": 1},
        seq_len=32,
        global_batch_size=1,
        val_streams=[stream],
        eval_steps=1,
        prefetch_depth=3,
    )
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    spec = SimpleNamespace(layers=[], vocab_size=152064)
    tokenizer = "tests/fixtures/tokenizers/qwen3"

    def build(config):
        return closing(
            config.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=None,
                vision_processor=None,
                max_context_length=base.seq_len,
                num_tokens_per_microbatch=base.seq_len,
            )
        )

    def advance(loader):
        before = loader.state_dict()
        update = loader.prepare_step()
        assert update.gas == 1 and update.global_input_tokens == base.seq_len
        batch = _batch_id(next(iter(loader)))
        assert loader.state_dict() == before
        loader.commit(update.step)
        return update, batch, loader.state_dict()

    configs = (base, base.model_copy(update={"grain_planner_window": 128}))
    runs = []
    for train in configs:
        cfg, validator = loaders([stream], train, model, spec, tokenizer)
        assert cfg.window == validator.dataloader.window == train.grain_planner_window
        assert cfg.prefetch == 3 and cfg.lookahead == 1024
        with build(cfg) as dl:
            first = advance(dl)
            assert dl.group.probes == cfg.window
            second = advance(dl)
            assert dl.planner.calibrated == first[0].per_stream
            assert dl.prepare_step() is None
        with build(validator.dataloader) as val:
            (batch,) = list(val)
            assert val.group.probes == cfg.window
        runs.append((first, second, _batch_id(batch)))
    assert runs[0] == runs[1]
    for train, (first, second, _) in zip(configs, reversed(runs), strict=True):
        options = resume_options(json.loads(first[2]["data_plan"]), train)
        cfg, _ = loaders([stream], train, model, spec, tokenizer, **options)
        assert cfg.window == train.grain_planner_window
        with build(cfg) as dl:
            dl.load_state_dict(first[2])
            assert dl.state_dict() == first[2]
            assert dl.group.probes == cfg.window
            assert advance(dl) == second
