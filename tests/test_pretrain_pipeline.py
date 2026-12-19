"""Unit tests for pretrain pipeline."""

import pytest

from tests.conftest import make_test_train_config

try:
    import torchtitan  # noqa: F401

    HAS_TORCHTITAN = True
except ImportError:
    HAS_TORCHTITAN = False

requires_torchtitan = pytest.mark.skipif(
    not HAS_TORCHTITAN, reason="torchtitan 未安装"
)


# =========================================================================
# =========================================================================


@requires_torchtitan
@pytest.mark.parametrize(
    "model_name, options, expected",
    [
        ("qwen3/0.6B", {}, []),
        ("kimi_k2_7/debugmodel", {"use_torchtitan_npu": True}, []),
    ],
)
def test_torchtitan_overrides_are_recipe_driven(model_name, options, expected):
    from unittest.mock import MagicMock

    from tests.conftest import make_test_model_config
    from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
    from titaninfra.utils.resume import CheckpointSetup

    train = make_test_train_config(**options)
    cfg = build_torchtitan_trainer_config(
        model_spec=MagicMock(),
        model_config=make_test_model_config(name=model_name),
        train_config=train,
        hf_assets_path="/fake/tokenizer",
        dump_folder="./outputs",
        dataloader_cfg=MagicMock(),
        validator_cfg=MagicMock(),
        ckpt_setup=CheckpointSetup("checkpoints", "./outputs", None, False),
        ckpt_dir="checkpoints",
        build_quantization_config_fn=lambda mc: {},
    )
    assert train.use_torchtitan_npu is options.get("use_torchtitan_npu", False)
    assert cfg.override.imports == expected
    assert cfg.override.imports is not train.torchtitan_overrides


@requires_torchtitan
def test_grain_rejects_arbitrary_torchtitan_overrides():
    from tests.conftest import make_test_train_config

    with pytest.raises(ValueError, match="RoPE override"):
        make_test_train_config(torchtitan_overrides=["pkg.first", "pkg.second"])


class TestTrainConfigValidation:
    """Tests for test train config validation."""

    def test_val_streams_requires_eval_steps(self):
        """Verify val streams requires eval steps."""
        from pydantic import ValidationError


        with pytest.raises(ValidationError, match="eval_steps"):
            make_test_train_config(
                val_streams=[{"local": "/data/eval", "tokenizer_name": "qwen3"}],
                eval_steps=-1,
            )

    def test_val_streams_with_positive_eval_steps(self):
        """Verify val streams with positive eval steps."""

        config = make_test_train_config(
            val_streams=[{"local": "/data/eval", "tokenizer_name": "qwen3"}],
            eval_steps=10,
            eval_freq=5,
        )
        assert config.eval_steps == 10

    def test_retired_epoch_size_margin_rejected(self):
        """Retired margin is absent from the schema and rejected when passed."""
        from pydantic import ValidationError

        from titaninfra.config.data import StreamConfig

        assert "epoch_size_margin" not in StreamConfig.model_fields
        with pytest.raises(ValidationError, match="epoch_size_margin"):
            StreamConfig(tokenizer_name="qwen3", local="/data/train", epoch_size_margin=3.0)


# =========================================================================
# =========================================================================


class TestStreamConfigValidation:
    """Tests for test stream config validation."""

    def test_requires_local(self):
        """Verify requires local."""
        from pydantic import ValidationError

        from titaninfra.config.data import StreamConfig

        with pytest.raises(ValidationError):
            StreamConfig(tokenizer_name="qwen3", proportion=0.1)

    def test_mixing_modes_mutually_exclusive(self):
        """Verify mixing modes mutually exclusive."""
        from pydantic import ValidationError

        from titaninfra.config.data import StreamConfig

        with pytest.raises(ValidationError, match="互斥"):
            StreamConfig(
                tokenizer_name="qwen3",
                local="./data/train",
                proportion=0.1,
                repeat=2.0,
            )

    def test_proportion_valid(self):
        """Verify proportion valid."""
        from titaninfra.config.data import StreamConfig

        config = StreamConfig(
            tokenizer_name="qwen3",
            local="./data/train",
            proportion=0.1,
        )
        assert config.proportion == 0.1

    def test_repeat_valid(self):
        """Verify repeat valid."""
        from titaninfra.config.data import StreamConfig

        config = StreamConfig(
            tokenizer_name="qwen3",
            local="./data/train",
            repeat=2.0,
        )
        assert config.repeat == 2.0

    def test_choose_valid(self):
        """Verify choose valid."""
        from titaninfra.config.data import StreamConfig

        config = StreamConfig(
            tokenizer_name="qwen3",
            local="./data/train",
            choose=1000,
        )
        assert config.choose == 1000

    def test_no_mixing_mode(self):
        """Verify no mixing mode."""
        from titaninfra.config.data import StreamConfig

        config = StreamConfig(tokenizer_name="qwen3", local="./data/train")
        assert config.proportion is None
        assert config.repeat is None
        assert config.choose is None


# =========================================================================
# =========================================================================


def test_simple_epoch_residue():
    from titaninfra.data.packer import PackedSample, PackMode, StreamingPacker

    packer = StreamingPacker(seq_len=64, mode=PackMode.SIMPLE)
    ready = []
    for start in range(0, 150, 50):
        packer.add_document([(i, i) for i in range(start, start + 50)])
        ready.extend(packer.flush_ready())
    assert [len(row.input_ids) for row in ready] == [65, 65]
    (tail,) = packer.flush_all()
    assert len(tail.input_ids) == 20
    assert all(isinstance(row, PackedSample) for row in [*ready, tail])
    assert [i for row in [*ready, tail] for i in row.input_ids] == list(range(150))
    assert all(row.labels == row.input_ids for row in [*ready, tail])


def test_sft_epoch_residue():
    from titaninfra.data.packer import PackMode, StreamingPacker

    packer = StreamingPacker(seq_len=4096, mode=PackMode.SFT)
    for _ in range(5):
        packer.add_document([(i, i) for i in range(200)])
    (row,) = packer.flush_all()
    assert len(row.input_ids) == 1000
    assert row.positions == list(range(200)) * 5
