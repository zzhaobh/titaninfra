"""CPU full-preload restart across virtual DP ranks using real text tokenizers."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.tokenizer import HuggingFaceTokenizer

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, StreamConfig, preflight
from titaninfra.data import token_dataloader
from titaninfra.data.token_dataloader import TokenTextDataLoader
from titaninfra.planning.admission import admit


def _next_update(loaders):
    # Preserve optimizer-step order: microbatch, DP rank, local row, token.
    batches = [next(loader) for _ in range(loaders[0].config.gas) for loader in loaders]
    result = {k: torch.cat([getattr(b, k) for b in batches]) for k in ("input", "labels", "positions")}
    count = sum(b.loss_token_counts.item() for b in batches)
    assert count == (result["labels"] != -100).sum().item() > 0
    return result


@pytest.mark.parametrize("family", ["qwen3", "llama3"])
@pytest.mark.parametrize("old,new", [(1, 2), (2, 1)])
def test_preload_resize_replays_the_same_weighted_rows_from_v1_dcp(tmp_path, family, old, new):
    model = make_test_model_config(name=f"{family}/debugmodel")
    train = make_test_train_config(
        data_loading="full_preload",
        steps=3,
        scheduler={"warmup_steps": 0},
        seq_len=64,
        local_batch_size=2,
        global_batch_size=8,
    )
    plan = preflight(model=model, train=train, cluster=ClusterConfig(nodes=2, gpus_per_node=1), node_counts=(1, 2))
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    admit(path, nodes="1:2", gpus_per_node=1)
    if family == "llama3":
        streaming = make_test_train_config()
        with pytest.raises(ValueError, match="full_preload"):
            preflight(model=model, train=streaming, cluster=ClusterConfig(gpus_per_node=1)).require_valid()

    assets = Path(__file__).parent / "fixtures" / "tokenizers" / family
    tok = HuggingFaceTokenizer.Config().build(tokenizer_path=str(assets))
    streams = []
    for name, weight in (("alpha", 1), ("bravo", 3)):
        data = tmp_path / f"{name}.jsonl"
        data.write_text("".join(json.dumps({"text": f"{name} record {i} " * 7}) + "\n" for i in range(48)))
        streams.append(StreamConfig(local=str(data), tokenizer_name=family, stream_id=name, choose=weight))

    def rank_loader(dp, rank):
        inputs = plan.require_valid(dp).inputs
        assert inputs.kind == "in_memory" and inputs.rows_per_step == 8
        config = TokenTextDataLoader.Config(
            streams=streams,
            shuffle=True,
            shuffle_seed=train.shuffle_seed,
            training_steps=train.steps,
            label_vocab_size=tok.get_vocab_size(),
            gas=inputs.microbatches_per_step,
            num_workers=train.num_workers,
        )
        return TokenTextDataLoader(
            config,
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=tok,
            max_context_length=train.seq_len,
            num_tokens_per_microbatch=inputs.tokens_per_microbatch_per_dp_rank,
        )

    before = [rank_loader(old, rank) for rank in range(old)]
    first = _next_update(before)
    saved = {"token_loader_version": 1, "world_size": old, "yielded": 4 // old}
    assert all(loader.state_dict()["yielded"] == (4 // old, 2, 4 // old, 64) for loader in before)
    checkpoint = tmp_path / "old"
    metadata = dcp.save({"dataloader": saved}, checkpoint_id=checkpoint, no_dist=True)
    assert set(metadata.state_dict_metadata) == {f"dataloader.{key}" for key in saved}
    after = [rank_loader(new, rank) for rank in range(new)]
    for loader in after:
        dcp.load({"dataloader": loader}, checkpoint_id=checkpoint, no_dist=True)
        assert loader.state_dict()["yielded"] == (4 // new, 2, 4 // new, 64)
    for _ in range(2):
        expected = _next_update(before)
        actual = _next_update(after)
        assert not torch.equal(first["input"], expected["input"])
        assert all(torch.equal(expected[k], actual[k]) for k in expected)

    # The new cursor still occupies exactly the three original DCP paths.
    checkpoint = tmp_path / "new"
    metadata = dcp.save({"dataloader": after[0]}, checkpoint_id=checkpoint, no_dist=True)
    assert set(metadata.state_dict_metadata) == {f"dataloader.{key}" for key in saved}
    old_reader = {"dataloader": dict.fromkeys(saved, 0)}
    dcp.load(old_reader, checkpoint_id=checkpoint, no_dist=True)
    assert old_reader["dataloader"] == after[0].state_dict()
    with pytest.raises(TypeError):
        int(old_reader["dataloader"]["yielded"])
    restored = rank_loader(old, 0)
    dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
    assert restored.state_dict() == before[0].state_dict()


def _finite(monkeypatch, dp, rank=0, local=1):
    stream = StreamConfig(local="packed", stream_id="text", repeat=1)
    pool = [({"input": torch.tensor([i])}, torch.tensor([i + 1])) for i in range(9)]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: pool)
    monkeypatch.setattr(token_dataloader, "pack_stream_pool", lambda rows, *args, **kwargs: rows)
    config = TokenTextDataLoader.Config(streams=[stream], gas=4 // (local * dp), shuffle=False)
    return TokenTextDataLoader(
        config,
        dp_world_size=dp,
        dp_rank=rank,
        tokenizer=None,
        max_context_length=1,
        num_tokens_per_microbatch=local,
    )


@pytest.mark.parametrize("old,new", [(2, 4), (4, 2)])
def test_preload_resized_repeat_tail_and_exact_exhaustion(monkeypatch, old, new):
    saved = {"token_loader_version": 1, "world_size": old, "yielded": 8 // old}
    loaders = [_finite(monkeypatch, new, rank) for rank in range(new)]
    for loader in loaders:
        loader.load_state_dict(saved)
    assert _next_update(loaders)["input"].tolist() == [8, 0, 1, 2]
    assert all(loader.state_dict()["yielded"][0] == 12 // new for loader in loaders)
    for loader in loaders:
        loader.load_state_dict(dict(saved, yielded=12 // old))
        with pytest.raises(StopIteration):
            next(loader)
        assert loader.state_dict()["yielded"][0] == 12 // new


@pytest.mark.parametrize("dp,local", [(1, 2), (2, 2), (4, 1)])
def test_preload_v2_uses_both_batch_dimensions(monkeypatch, dp, local):
    source = _finite(monkeypatch, 2)
    next(source)
    next(source)
    loaders = [_finite(monkeypatch, dp, rank, local) for rank in range(dp)]
    for loader in loaders:
        loader.load_state_dict(source.state_dict())
    assert _next_update(loaders)["input"].tolist() == [4, 5, 6, 7]


def test_restore_replays_sampling_without_collating_consumed_rows(monkeypatch):
    from unittest.mock import Mock

    loader = _finite(monkeypatch, 2)
    loader._collate = Mock(wraps=loader._collate)
    loader.load_state_dict({"token_loader_version": 1, "world_size": 4, "yielded": 2})
    loader._collate.assert_not_called()
    assert loader.state_dict()["yielded"] == (4, 1, 2, 1)
    assert next(loader).input.item() == 8
    loader._collate.assert_called_once()


@pytest.mark.parametrize("cursor", [(2, 2, 2, 1), (2, 1, 2, 8), (2, True, 2, 1), (-1, 1, 2, 1), (2, 1, 2)])
def test_preload_v2_rejects_inconsistent_geometry(monkeypatch, cursor):
    loader = _finite(monkeypatch, 2)
    with pytest.raises(ValueError, match="full_preload"):
        loader.load_state_dict(loader.state_dict() | {"yielded": cursor})
    assert next(loader).input.item() == 0


@pytest.mark.parametrize(
    "change",
    [
        {"token_loader_version": 3},
        {"token_loader_version": True},
        {"world_size": False},
        {"world_size": 0},
        {"yielded": -1},
        {"yielded": 1.5},
        {"yielded": True},
        {"world_size": 1, "yielded": 1},  # A fraction of the destination microbatch.
        {"world_size": 1, "yielded": 2},  # A fraction of the destination update.
        {"world_size": 3, "yielded": 4},  # Source could not divide this batch.
        {"world_size": 4, "yielded": 4},  # Beyond repeat EOF after resizing.
        {"yielded": 7},  # Beyond repeat EOF without resizing.
    ],
)
def test_preload_rejects_invalid_cursor_before_touching_live_iterator(monkeypatch, change):
    loader = _finite(monkeypatch, 2)
    assert next(loader).input.item() == 0
    saved = loader.state_dict()
    with pytest.raises(ValueError, match="full_preload"):
        loader.load_state_dict({"token_loader_version": 1, "world_size": 2, "yielded": 1} | change)
    assert loader.state_dict() == saved
    assert next(loader).input.item() == 2
