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
        streaming = make_test_train_config(steps=3, seq_len=64, scheduler={"warmup_steps": 0})
        cluster = ClusterConfig(gpus_per_node=1)
        # Fresh packed runs require isolated documents. The historical v1
        # checkpoint below must still use its original in-memory row sampler.
        with pytest.raises(ValueError, match="block_causal"):
            preflight(model=model, train=streaming, cluster=cluster).require_valid()
        packed = model.model_copy(update={"attn_mask_type": "block_causal"})
        assert preflight(model=packed, train=streaming, cluster=cluster).require_valid().inputs.kind == "grain"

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
            legacy_quotas=True,  # The v1 checkpoint used choose as a row weight.
            label_vocab_size=tok.get_vocab_size(),
            gas=inputs.microbatches_per_step,
            num_workers=0,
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
    config = TokenTextDataLoader.Config(
        streams=[stream], gas=4 // (local * dp), shuffle=False, legacy_quotas=True,
    )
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


@pytest.mark.parametrize("family", ["kimi_vl", "kimi_vl_thinking_2506"])
def test_full_preload_rejects_incompatible_kimi_grids_before_replay(monkeypatch, tmp_path, family):
    from titaninfra.config import ResolutionPolicy

    def make(policy):
        loader = _finite(monkeypatch, 2)
        # Only the cursor is under test. Keep _finite's deterministic packed rows.
        loader.streams_eff = [
            StreamConfig(
                local="packed", stream_id="photos", data_type="messages", family=family,
                tokenizer_name="kimi_vl", resolution_policy=policy,
            )
        ]
        return loader

    legacy = make(ResolutionPolicy(min_pixels=1))
    default = make(ResolutionPolicy())
    assert next(default).input.item() == next(legacy).input.item() == 0
    saved, previous = default.state_dict(), legacy.state_dict()
    assert saved["token_loader_version"] == 3 and previous["token_loader_version"] == 2
    for loader, incompatible in (
        (default, previous),
        (default, {"token_loader_version": 1, "yielded": 1, "world_size": 2}),
        (default, {**saved, "yielded": (*saved["yielded"][:4], ((0, "wrong"),))}),
        (legacy, saved),
    ):
        before = loader.state_dict()
        with pytest.raises(ValueError, match="full_preload image preprocessing changed"):
            loader.load_state_dict(incompatible)
        assert loader.state_dict() == before

    dcp.save({"dataloader": saved}, checkpoint_id=tmp_path / "saved", no_dist=True)
    restored = make(ResolutionPolicy())
    destination = {"dataloader": restored.state_dict()}
    dcp.load(destination, checkpoint_id=tmp_path / "saved", no_dist=True)
    restored.load_state_dict(destination["dataloader"])
    assert next(restored).input.item() == next(default).input.item() == 2


def _record_loaders(source, dp, local=1, *, legacy=False, seed=42):
    config = TokenTextDataLoader.Config(
        streams=[source.config],
        gas=4 // (dp * local),
        shuffle=True,
        shuffle_seed=seed,
        legacy_quotas=legacy,
    )
    return [
        TokenTextDataLoader(
            config,
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=source.tokenizer,
            max_context_length=5,
            num_tokens_per_microbatch=5 * local,
        )
        for rank in range(dp)
    ]


@pytest.mark.parametrize("old,new,local", [(1, 4, 1), (4, 2, 2)])
@pytest.mark.parametrize("quota", [{"choose": 9}, {"repeat": 1.5}])
def test_record_quota_dcp_resize_masks_tail_and_stops(tmp_path, old, new, local, quota):
    from tests.test_grain_plan import stream

    names = "ABCDEFGHIJ" if "choose" in quota else "ABCDEF"
    source = stream(tmp_path, [name * 6 for name in names], pack_strategy="no_pack", **quota)
    original = _record_loaders(source, old)
    plan = original[0].quota_plan
    assert plan.steps == 3 and plan.padding_rows == 3
    expected = [ord(names[occ.index]) for occ in plan.streams[0].selected]
    assert len(expected) == 9
    for start in (0, 4):
        full = _next_update(original)
        assert full["input"].view(4, 5)[:, 0].tolist() == expected[start : start + 4]
        assert torch.equal(full["input"], full["labels"])

    path = tmp_path / "step-2"
    cursor = original[0].state_dict()
    assert cursor["token_loader_version"] == 5
    assert cursor["yielded"][-2:] == (plan.digest, plan.steps)
    dcp.save({"dataloader": original[0]}, checkpoint_id=path, no_dist=True)
    resumed = _record_loaders(source, new, local)
    for loader in resumed:
        dcp.load({"dataloader": loader}, checkpoint_id=path, no_dist=True)
        assert loader.quota_plan.digest == plan.digest

    # One global record remains. All other physical slots are entirely
    # ignored, including ranks that receive no data after the resize.
    for group in (original, resumed):
        batches = [next(loader) for _ in range(group[0].config.gas) for loader in group]
        assert torch.cat([b.padding_mask for b in batches]).tolist() == [False] * 5 + [True] * 15
        assert torch.cat([b.labels for b in batches]).tolist() == [expected[-1]] * 5 + [-100] * 15
        assert sum(b.loss_token_counts.item() for b in batches) == 5
        assert sum(b.routing_token_counts.item() for b in batches) == 5
        for loader in group:
            with pytest.raises(StopIteration):
                next(loader)

    # EOF itself is a resumable optimizer boundary.
    again = _record_loaders(source, old)[0]
    again.load_state_dict(resumed[0].state_dict())
    with pytest.raises(StopIteration):
        next(again)


def test_record_quota_cursor_rejects_legacy_and_changed_selection(tmp_path):
    from tests.test_grain_plan import stream

    source = stream(tmp_path, [c * 6 for c in "ABCDEFG"], choose=5, pack_strategy="no_pack")
    fresh = _record_loaders(source, 2)[0]
    legacy = _record_loaders(source, 2, legacy=True)[0]
    changed = _record_loaders(source, 2, seed=123)[0]
    for target, incompatible in ((fresh, legacy), (legacy, fresh), (fresh, changed)):
        before = target.state_dict()
        with pytest.raises(ValueError, match="quota"):
            target.load_state_dict(incompatible.state_dict())
        assert target.state_dict() == before
