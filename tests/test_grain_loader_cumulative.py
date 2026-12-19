import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine.grain import Processor


@pytest.fixture
def config(tmp_path):
    root = Path("tests/fixtures/tokenizers/qwen3")
    path = tmp_path / "chat.jsonl"
    row = dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content=" yes" * 25)])
    path.write_text(json.dumps(row) + "\n")
    stream = StreamConfig(
        local=str(path), stream_id="chat", family="qwen3", data_type="messages", pack_strategy="full_sample"
    )
    return GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=152064,
        steps=3,
        mode="infinite",
        global_batch_size=1,
        shuffle=False,
    )


def build(cfg, m=1):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=64,
            num_tokens_per_microbatch=m * 64,
        )
    )


def consume(dl):
    u = dl.prepare_step()
    it = iter(dl)
    batches = [next(it) for _ in range(u.gas)]
    assert u.global_input_tokens == sum(int((~b.padding_mask).sum()) for b in batches) == sum(u.rank_inputs)
    assert u.global_loss_tokens == sum(int(b.labels.ne(-100).sum()) for b in batches) == sum(u.rank_losses) > 0
    return u


def test_resume(config):
    with build(config) as dl:
        exact = dl.state_dict()
        assert "budget_policy" not in json.loads(exact["data_plan"])
        with pytest.raises(ValueError, match="crossing"):
            dl.prepare_step()
    cfg = replace(config, budget_policy="cumulative")
    with build(cfg) as baseline:
        saved = baseline.state_dict()
        assert json.loads(saved["data_plan"])["budget_policy"] == "cumulative"
        for step, m in enumerate((1, 2, 3)):
            with build(cfg, m) as dl:
                dl.load_state_dict(saved)
                u = consume(dl)
                assert dl.state_dict() == saved
                ref = consume(baseline)
                assert u.plan_digest == ref.plan_digest and u.row_hashes == ref.row_hashes
                dl.commit(step)
                baseline.commit(step)
                saved = dl.state_dict()
                assert saved == baseline.state_dict()
                assert abs(dl.planner.trained["chat"].input_tokens - 64 * (step + 1)) <= 32
        assert baseline.planner.kernel.cursor.epoch >= 2 and baseline.prepare_step() is None
    for c, state in [(config, saved), (cfg, exact)]:
        with build(c) as dl, pytest.raises(ValueError, match="policy"):
            dl.load_state_dict(state)
    with build(cfg.for_validation(-1)) as val:
        assert len(list(val)) == 1


def test_commit_drift(config):
    with build(replace(config, budget_policy="cumulative")) as dl:
        saved = dl.state_dict()
        u = consume(dl)
        dl.info = replace(u, global_input_tokens=64, rank_inputs=(64,))
        with pytest.raises(ValueError):
            dl.commit(0)
        object.__setattr__(dl.pending, "global_input_tokens", 64)
        with pytest.raises(ValueError):
            dl.commit(0)
        assert dl.state_dict() == saved


def test_finite_checkpoint(config, tmp_path):
    from tests.test_grain_resume import _schedule_disk
    from titaninfra.data.grain_packing import digest

    stream = config.streams[0].model_copy(update={"repeat": 3})
    cfg = replace(config, streams=[stream], steps=None, mode="strict", budget_policy="cumulative")
    with build(cfg) as dl:
        assert dl.main_steps == 2
        data = json.loads(dl.state_dict()["data_plan"])
        total, longest = data["finite_budget"]
        assert total == 3 * longest and total % dl.target
        for bad in (None, [total + 1, longest], [total, longest - 1]):
            altered = data.copy()
            if bad is None:
                del altered["finite_budget"]
            else:
                altered["finite_budget"] = bad
            altered.pop("checksum")
            altered["checksum"] = digest(altered)
            with pytest.raises(ValueError, match="drift"):
                dl.load_state_dict(dict(data_plan=json.dumps(altered, sort_keys=True, separators=(",", ":")).encode()))
    _schedule_disk(tmp_path, None, None, finite=cfg)
