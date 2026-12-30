"""Whole sentence prefixes use the same cumulative token scheduler and DCP replay."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_train_config
from tests.test_grain_cumulative_cpt import _record, _verify
from tests.test_grain_plan import Text, stream
from tests.test_grain_unified_mix import build
from titaninfra.checkpointing.grain import logical
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.data.grain_loader import GrainLoader


def _config(root, count):
    sources = [
        stream(
            root,
            ["ab.cd.ef.gh.ij.kl.mn.op.qr.st."] * 3,
            name=f"s{i}",
            pack_strategy="sentence_boundary",
            sentence_end_tokens=["."],
            proportion=1 / count if count > 1 else None,
        ).config
        for i in range(count)
    ]
    return GrainLoader.Config(
        streams=sources,
        processors=[Text] * count,
        asset_files=[(__file__,)] * count,
        label_vocab_size=256,
        stream_loss_ids=tuple(s.stream_id for s in sources),
        mode="infinite",
        steps=9,
        budget_policy="cumulative",
        global_batch_size=2,
        seed=42,
        shuffle=count > 1,
    )


def _step(loader):
    update = loader.prepare_step()
    refs = loader.planner.refs
    batches = iter(loader)
    labels = []
    for _ in range(update.gas):
        batch = next(batches)
        active = batch.labels.ne(-100)
        labels.append(tuple(batch.labels[active].tolist()))
    assert sum(map(len, labels)) == update.global_loss_tokens == update.global_input_tokens
    assert not update.global_trajectories
    loader.commit(update.step)
    return update, refs, sorted(labels)


@pytest.mark.parametrize("count", [1, 3])
def test_sentence_cuts_keep_real_counts_and_restore_the_same_next_update(tmp_path, count):
    cfg = _config(tmp_path, count)
    train = make_test_train_config(
        steps=9,
        seq_len=8,
        global_batch_size=2,
        scheduler={"warmup_steps": 0},
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
    )
    validate_scheduling_combination(cfg.streams, train)
    log = tmp_path / "steps.jsonl"
    total = 0
    with build(cfg, 8) as reader:
        for step in range(1, 10):
            if step in (2, 7):
                dcp.save({"dataloader": reader}, checkpoint_id=tmp_path / str(step), no_dist=True)
            update, refs, labels = _step(reader)
            if step in (2, 7):
                with build(replace(cfg, window=1), 8) as resumed:
                    dcp.load({"dataloader": resumed}, checkpoint_id=tmp_path / str(step), no_dist=True)
                    assert _step(resumed) == (update, refs, labels)
                    assert resumed.state_dict() == reader.state_dict()
            if step == 1:
                assert all(row[-1] == ord(".") for row in labels)
            total += update.global_input_tokens
            assert -8 <= 2 * (total - 16 * step) < 8
            _record(log, reader, update, refs)
        data = json.loads(reader.state_dict()["data_plan"])
    events = [json.loads(line) for line in log.read_text().splitlines()]
    _verify(data, events)
    bad = deepcopy(events)
    sid = next(key for key, spans in bad[0]["spans"].items() if spans)
    bad[0]["spans"][sid][0][1] -= 1
    bad[0]["logical"] = logical(bad[0])
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _verify(data, bad)


def test_sentence_cuts_require_explicit_infinite_text_and_single_token_markers(tmp_path):
    cfg = _config(tmp_path, 1)
    with pytest.raises(ValueError, match="cumulative"), build(replace(cfg, mode="strict"), 8):
        pytest.fail("finite strict schedule admitted as repeating text")
    invalid = cfg.streams[0].model_copy(update={"sentence_end_tokens": [".."]})
    with pytest.raises(ValueError, match="single token"), build(replace(cfg, streams=[invalid]), 8):
        pytest.fail("multi-token separator was silently ignored")
