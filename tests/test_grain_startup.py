"""Public Grain startup through TorchTitan config assembly in a clean interpreter."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def test_public_grain_startup(tmp_path):
    subprocess.run(
        [sys.executable, "-B", "-m", "tests.test_grain_startup", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
        timeout=90,
    )


def _probe(root):
    blocked = {"streaming"} | {
        "titaninfra.data." + name
        for name in (
            "streaming_dataset", "token_estimator", "converter", "recompute_stats", "inspect_mds",
            "multimodal.lance_to_mds",
        )
    }
    accesses = []

    class Guard:
        def find_spec(self, fullname, path, target=None):
            if fullname in blocked:
                accesses.append(fullname)
                raise AssertionError(fullname)

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            if os.path.basename(os.fsdecode(args[0])) in {"index.json", "stream_stats.json"}:
                accesses.append(args[0])
                raise AssertionError(args[0])

    assert blocked.isdisjoint(sys.modules)
    sys.meta_path.insert(0, Guard())
    sys.addaudithook(audit)

    from torchtitan.trainer import Trainer as TorchTitanTrainer

    from tests.conftest import make_test_model_config
    from tests.grain_train_support import recipe
    from titaninfra import OfflineTrainer
    from titaninfra.config import StreamConfig

    train = root / "train.jsonl"
    train.write_text('{"text":"' + 'hello world ' * 100 + '"}\n')
    val = root / "val.jsonl"
    val.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n')
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    assets = str(Path("tests/fixtures/tokenizers/qwen3").resolve())

    def start(name, **kwargs):
        cfg = recipe(
            dump_folder=str(root / name), tokenizer_path=assets, steps=2, seq_len=64,
            eval_freq=2, eval_steps=1, val_streams=[StreamConfig(local=str(val), data_type="messages")],
            **kwargs,
        )
        OfflineTrainer(model, cfg, [StreamConfig(local=str(train), add_bos_eos=False)]).run()

    class AtBuild(Exception):
        pass

    with patch.object(TorchTitanTrainer, "__init__", side_effect=AtBuild) as build:
        with pytest.raises(AtBuild):
            start("fresh")
        empty = root / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="no completed DCP checkpoint"):
            start("resume", resume_from=str(empty))
        build.assert_called_once()
        (config,) = build.call_args.args

    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import DenseValidator

    assert isinstance(config, TorchTitanTrainer.Config)
    assert config.hf_assets_path == assets and config.model.max_context_length == 64
    assert config.training.num_tokens_per_train_step == -1 and config.training.disable_accelerator_graphs
    assert config.training.steps == config.dataloader.steps == 2
    assert config.dataloader.global_batch_size == 2 and config.optim.lr_scheduler.warmup_steps == 0
    assert isinstance(config.validator, DenseValidator.Config)
    assert (config.validator.freq, config.validator.steps) == (2, 1)
    for loader, weighted in ((config.dataloader, False), (config.validator.dataloader, True)):
        assert isinstance(loader, GrainLoader.Config) and loader.weighted is weighted
        dl = loader.build(
            dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64,
            num_tokens_per_microbatch=64, vision_processor=None,
        )
        try:
            assert next(iter(dl)).labels.ne(-100).any()
        finally:
            dl.close()
    from titaninfra.data.grain_records import convert

    train_bundle, val_bundle = root / "corpus.jsonl", root / "heldout.jsonl"
    for src, split in ((train, "train"), (val, "dev")):
        (root / split).mkdir()
        (root / split / src.name).write_bytes(src.read_bytes())
    convert(root, train_bundle, split="train")
    convert(root, val_bundle, stream_id="dialogue", split="dev")
    text = StreamConfig(local=str(train_bundle), add_bos_eos=False)
    messages = StreamConfig(local=str(val_bundle), data_type="messages")
    cfg = recipe(
        dump_folder=str(root / "bundles"), tokenizer_path=assets, steps=2, seq_len=64,
        eval_freq=2, eval_steps=1, val_streams=[messages],
    )
    with patch.object(TorchTitanTrainer, "__init__", side_effect=AtBuild) as build:
        with pytest.raises(AtBuild):
            OfflineTrainer(model, cfg, [text]).run()
        (bound,) = build.call_args.args
        for stream in (text, messages, cfg.val_streams[0]):
            assert stream.stream_id is stream.split is None
        for loader, sid, split in (
            (bound.dataloader, "default", "train"), (bound.validator.dataloader, "dialogue", "dev"),
        ):
            (stream,) = loader.streams
            assert (stream.stream_id, stream.split) == (sid, split)
        from titaninfra.engine.grain import data_loaders

        restored, validation = data_loaders(
            [text], cfg, model, assets, bound.model, saved_streams=bound.dataloader.pinned,
        )
        assert restored.pinned == bound.dataloader.pinned
        assert validation.dataloader.pinned == bound.validator.dataloader.pinned
        for conflict in ({"stream_id": "wrong"}, {"split": "wrong"}):
            with pytest.raises(ValueError, match="conflicts with bundle"):
                OfflineTrainer(model, cfg, [text.model_copy(update=conflict)]).run()
        other = root / "other.jsonl"
        convert(train, other)
        with pytest.raises(ValueError, match="duplicate Grain stream identity"):
            OfflineTrainer(model, cfg, [text, StreamConfig(local=str(other))]).run()
    assert not accesses, accesses
    assert blocked.isdisjoint(sys.modules)


if __name__ == "__main__":
    _probe(Path(sys.argv[1]))
