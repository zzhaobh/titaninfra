"""Exercise Grain engine setup in a fresh interpreter without legacy data modules."""

import subprocess
import sys
from pathlib import Path


def test_grain_engine_isolation(tmp_path):
    subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=90,
    )


_PROBE = r"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

blocked = {"streaming"} | {"titaninfra.data." + name for name in (
    "streaming_dataset", "token_estimator", "converter", "recompute_stats", "inspect_mds",
    "multimodal.lance_to_mds",
)}
accesses = []

class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname in blocked:
            accesses.append(fullname)
            raise AssertionError(fullname)

sys.meta_path.insert(0, Guard())
def audit(event, args):
    if event == "open" and str(args[0]).endswith("stream_stats.json"):
        accesses.append(args[0])
        raise AssertionError(args[0])

sys.addaudithook(audit)
from titaninfra.config import StreamConfig
from titaninfra.engine import grain, pretrain
from tests.conftest import make_test_model_config, make_test_train_config

root = Path(sys.argv[1])
train = root / "train.jsonl"
train.write_text('{"text":"one two three four five six seven eight nine ten"}\n' * 2)
val = root / "val.jsonl"
val.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n')
config = make_test_train_config(data_loading="streaming", steps=2, local_batch_size=1, global_batch_size=1,
    seq_len=64, scheduler={"warmup_steps": 1}, eval_steps=1,
    val_streams=[StreamConfig(local=str(val), data_type="messages")])
model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
dl, validator = grain.loaders([StreamConfig(local=str(train), add_bos_eos=False)], config, model,
    NS(layers=[], vocab_size=152064), "tests/fixtures/tokenizers/qwen3")
assert dl.steps == 2 and validator.dataloader.weighted
schedule = NS(training=NS(), optim=NS(lr_scheduler=NS()))
grain.bind_schedule(schedule, config, NS(main_steps=2, cfg=dl))
assert schedule.training.steps == 2 and schedule.optim.lr_scheduler.warmup_steps == 1
assert not accesses, accesses
assert blocked.isdisjoint(sys.modules)
"""


def test_record_worker_checks_visibility_and_actual_backend_before_io(tmp_path):
    import pytest

    from tests.conftest import make_test_model_config
    from tests.grain_train_support import recipe
    from titaninfra.config import StreamConfig
    from titaninfra.engine.grain import data_loaders
    from titaninfra.models import load_model_spec

    model = make_test_model_config(name="qwen3/debugmodel", attn_mask_type="block_causal", attn_backend="flex")
    train = recipe(local_batch_size=2, global_batch_size=4, grain_budget_policy="cumulative", shuffle=False)
    row = StreamConfig(local="unopened", pack_strategy="no_pack", data_type="messages", repeat=4)
    spec = load_model_spec(model.family, model.flavor, attn_backend="varlen")
    with pytest.raises(ValueError, match="attn_backend='flex' conflicts with layers.0"):
        data_loaders([row], train, model, tmp_path, spec)

    causal = model.model_copy(update={"attn_mask_type": "causal"})
    packed = StreamConfig(local="unopened", pack_strategy="hard_truncate")
    validation = train.model_copy(update={"val_streams": [packed], "eval_steps": 1})
    for streams, config in (([packed], train), ([row], validation)):
        with pytest.raises(ValueError, match="causal requires explicit no_pack"):
            data_loaders(streams, config, causal, tmp_path, spec)
    assert not list(tmp_path.iterdir())


def test_qwen_full_sample_budget(tmp_path):
    """A 20-token conversation fits exactly into 19 next-token training positions."""
    import json
    from contextlib import closing
    from pathlib import Path

    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.data.sft.dispatch import tokenize_sample
    from titaninfra.engine.grain import Processor

    root = Path("tests/fixtures/tokenizers/qwen3").resolve()
    factory = Processor(str(root), True)
    tok = factory()
    rows = [
        dict(messages=[dict(role="user", content="Q"), dict(role="assistant", content="The solution is " + str(i))])
        for i in range(4)
    ]
    path = tmp_path / "source.jsonl"

    stream = StreamConfig(
        local=str(path),
        stream_id="chat",
        tokenizer_name="qwen3",
        data_type="messages",
        pack_strategy="full_sample",
        sft_mask_mode="manual",
    )
    raw = [RawRow("snapshot", i, x) for i, x in enumerate(rows)]
    gold = [tokenize_sample(x, tok, family="qwen3", sft_mask_mode="manual") for x in rows]
    assert [len(x.input_ids) for x in gold] == [20] * 4
    for size in (18, 19, 20, 21):
        result = process_window(raw, stream, tok, seq_len=size, epoch=0, start_ordinal=0)
        assert [len(x.document or []) for x in result] == [0 if size == 18 else 20] * 4
        assert all(x.reason == ("overlength" if size == 18 else None) for x in result)
    for row in rows:
        row["messages"][1]["weight"] = 0.5
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    gold = [tokenize_sample(x, tok, family="qwen3", sft_mask_mode="manual") for x in rows]
    size = 39
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[factory],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=151936,
        pad_id=tok.pad_token_id,
        steps=2,
        global_batch_size=1,
        shuffle=False,
        num_workers=0,
        weighted=True,
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    ) as dl:
        for i in range(2):
            a, b = gold[2 * i : 2 * i + 2]
            info = dl.prepare_step()
            batch = next(iter(dl))
            assert info.global_loss_tokens == int(batch.labels.ne(-100).sum())
            assert batch.input.tolist() == list((a.input_ids + b.input_ids)[:-1])
            assert batch.labels.tolist() == list((a.labels + b.labels)[1:])
            assert batch.positions.tolist() == list(range(20)) + list(range(19))
            assert batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == list(
                (a.loss_weights + b.loss_weights)[1:]
            )
            assert info.global_input_tokens == 39 and info.global_trajectories == 2 and info.gas == 1
            dl.commit(i)
        assert dl.index == 2 and dl.planner.audit == {"chat": {}}


