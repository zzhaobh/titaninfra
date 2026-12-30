"""CPU unit tests for the MDS-free general TokenTextDataLoader."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from titaninfra.config import StreamConfig
from titaninfra.data import token_dataloader
from titaninfra.data.packer import PackedSample
from titaninfra.data.token_collators import packed_sample_to_item
from titaninfra.data.token_dataloader import TokenTextDataLoader, compute_repeat_plan, load_stream_rows

TOK_DIR = Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "qwen3"


@pytest.fixture(scope="module")
def base_tokenizer():
    pytest.importorskip("torchtitan")
    if not (TOK_DIR / "tokenizer.json").is_file():
        pytest.skip("qwen3 tokenizer fixture not downloaded")
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    return HuggingFaceTokenizer.Config().build(tokenizer_path=str(TOK_DIR))


def _write_text_jsonl(path: Path, count: int, prefix: str) -> Path:
    rows = [{"text": f"{prefix} document {i}: " + "hello world " * (20 + i % 7)} for i in range(count)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _cfg(streams, **kwargs):
    kwargs.setdefault("label_vocab_size", 151936)
    kwargs.setdefault("num_workers", 0)
    return TokenTextDataLoader.Config(streams=streams, **kwargs)


@pytest.mark.parametrize("workers", [1, -1, True, False])
def test_in_memory_loader_rejects_worker_pools(workers):
    stream = StreamConfig(local="/unused", tokenizer_name="qwen3", proportion=1.0)
    with pytest.raises(ValueError, match="num_workers=0"):
        _cfg([stream], num_workers=workers)


def test_text_proportion_and_state_roundtrip(tmp_path, base_tokenizer):
    p0 = _write_text_jsonl(tmp_path / "a.jsonl", 30, "alpha")
    p1 = _write_text_jsonl(tmp_path / "b.jsonl", 30, "beta")
    streams = [
        StreamConfig(local=str(p0), tokenizer_name="qwen3", proportion=0.5),
        StreamConfig(local=str(p1), tokenizer_name="qwen3", proportion=0.5),
    ]
    cfg = _cfg(streams, shuffle=True, shuffle_seed=123)
    r0 = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    r1 = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=1, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    first0 = [next(r0) for _ in range(5)]
    first1 = [next(r1) for _ in range(5)]
    assert all(b.input.shape == (64,) and b.labels.shape == (64,) for b in first0)
    assert all(not torch.equal(a.input, b.input) for a, b in zip(first0, first1, strict=True))

    state = r0.state_dict()
    expected_next = [next(r0) for _ in range(4)]
    restored = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    restored.load_state_dict(state)
    got_next = [next(restored) for _ in range(4)]
    for exp_b, got_b in zip(expected_next, got_next, strict=True):
        assert torch.equal(exp_b.input, got_b.input)
        assert torch.equal(exp_b.labels, got_b.labels)
        assert torch.equal(exp_b.positions, got_b.positions)


def test_messages_native_family_and_loss_mask(tmp_path):
    from titaninfra.data.sft_utils import load_hf_tokenizer

    if not (TOK_DIR / "tokenizer.json").is_file():
        pytest.skip("qwen3 tokenizer fixture not downloaded")
    hf_tok = load_hf_tokenizer(str(TOK_DIR))
    rows = [
        {
            "messages": [
                {"role": "user", "blocks": [{"type": "text", "text": f"What is {i}+{i}?"}]},
                {"role": "assistant", "blocks": [{"type": "text", "text": f"It is {2 * i}."}]},
            ]
        }
        for i in range(1, 25)
    ]
    src = tmp_path / "sft.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = StreamConfig(
        local=str(src),
        data_type="messages",
        tokenizer_name="qwen3",
        pack_strategy="full_sample",
    )
    cfg = _cfg([s], hf_tokenizer_path=str(TOK_DIR), repeat=True)
    loader = TokenTextDataLoader(
        cfg, dp_world_size=1, dp_rank=0, tokenizer=hf_tok, max_context_length=96, num_tokens_per_microbatch=96
    )
    batches = [next(loader) for _ in range(3)]
    all_labels = torch.cat([b.labels for b in batches])
    assert (all_labels == -100).any(), "prompt labels must be masked"
    assert (all_labels != -100).any(), "assistant labels must be unmasked"
    valid = all_labels[all_labels != -100]
    assert bool(((valid >= 0) & (valid < 151936)).all())


@pytest.mark.parametrize("strategy", ["no_pack", "full_sample"])
def test_preload_keeps_only_complete_sft_targets(strategy, caplog):
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.data.sft.dispatch import tokenize_sample

    tok = token_dataloader.load_hf_tokenizer(str(TOK_DIR))
    cfg = StreamConfig(local="chat", data_type="messages", family="qwen3", pack_strategy=strategy)
    pair = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    good = {"messages": pair}
    gold = tokenize_sample(good, tok, family="qwen3")
    masked = {"messages": [pair[0], {**pair[1], "weight": 0}]}
    rows = [RawRow("source", i, data) for i, data in enumerate(({"messages": pair * 2}, masked, good))]
    ((inputs, labels),) = token_dataloader.pack_stream_pool(
        rows, cfg, tok, len(gold.input_ids) - 1, 0, shuffle=False, shuffle_seed=0, stream_index=0
    )
    assert inputs["input"].tolist() == list(gold.input_ids[:-1])
    assert labels.tolist() == list(gold.labels[1:])
    assert "'overlength': 1" in caplog.text and "'no_supervision': 1" in caplog.text


def test_full_sample_positions_reach_the_model_after_shift_and_collation(monkeypatch):
    stream = StreamConfig(local="chat", data_type="messages", family="qwen3", pack_strategy="full_sample")
    docs = [[(11, -100), (12, 12), (13, 13)], [(21, -100), (22, 22), (23, 23)]]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: docs)
    monkeypatch.setattr(token_dataloader, "load_hf_tokenizer", lambda path: None)
    monkeypatch.setattr(
        token_dataloader, "process_window",
        lambda rows, *args, **kwargs: [SimpleNamespace(document=row, reason=None) for row in rows],
    )
    loader = TokenTextDataLoader(
        _cfg([stream], shuffle=False), dp_world_size=1, dp_rank=0, tokenizer=None,
        max_context_length=5, num_tokens_per_microbatch=5,
    )
    batch = next(loader)
    assert batch.input.tolist() == [11, 12, 13, 21, 22]
    assert batch.positions.tolist() == [0, 1, 2, 0, 1]
    assert batch.labels.tolist() == [12, 13, -100, 22, 23]
    assert batch.loss_token_counts.item() == 4


def test_binary_replay_and_plain_text_share_graph_input_structure(monkeypatch):
    from torchtitan.distributed.accelerator_graph import AcceleratorGraphInputSpec

    text = StreamConfig(local="plain", proportion=0.5)
    replay = StreamConfig(
        local="replay", data_type="messages", family="qwen3", message_mask={}, pack_strategy="full_sample", proportion=0.5,
    )
    # Stand in for process_window's ordinary token pairs and verified Qwen3 tool triples.
    docs = {
        "plain": [(1, 1), (2, 2), (3, 3)],
        "replay": [(1, -100, 0.0), (2, -100, 0.0), (3, 3, 1.0), (4, -100, 0.0), (5, 5, 1.0)],
    }
    monkeypatch.setattr(token_dataloader, "load_hf_tokenizer", lambda path: None)
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: [docs[stream.local]])
    monkeypatch.setattr(
        token_dataloader, "process_window",
        lambda rows, *args, **kwargs: [SimpleNamespace(reason=None, document=rows[0])],
    )
    loader = TokenTextDataLoader(
        _cfg([text, replay], shuffle=False, shuffle_seed=1, mix_unit="row"), dp_world_size=1, dp_rank=0, tokenizer=None,
        max_context_length=8, num_tokens_per_microbatch=8,
    )
    first, second = next(loader), next(loader)
    assert first.labels.tolist() == [2, 3] + [-100] * 6
    assert second.labels.tolist() == [-100, 3, -100, 5] + [-100] * 4
    assert first.loss_token_counts.item() == second.loss_token_counts.item() == 2
    assert first.model_kwargs == second.model_kwargs == {}
    AcceleratorGraphInputSpec(first.as_input_dict()).flatten(second.as_input_dict())


@pytest.mark.parametrize("weights", [[0.0, 0.5], [0.0, 0.0], [1.0, 1.0]])
def test_text_requires_weights_equivalent_to_shifted_labels(weights):
    sample = PackedSample(input_ids=[1, 2, 3], labels=[-100, -100, 3], loss_weights=[0.0, *weights])
    with pytest.raises(ValueError, match="binary loss masks|zero loss weight"):
        token_dataloader._ordinary_ce_item(sample)


def test_general_packed_conversion_preserves_explicit_weights():
    sample = PackedSample(input_ids=[1, 2, 3], labels=[-100, -100, 3], loss_weights=[0.0, 0.0, 0.5])
    item, _ = packed_sample_to_item(sample)
    assert item["loss_weights"].tolist() == [0.0, 0.5]


def test_image_items_keep_binary_weights():
    sample = PackedSample(
        input_ids=[1, 2, 3], labels=[-100, -100, 3], loss_weights=[0.0, 0.0, 1.0], pixel_values=torch.ones(1),
    )
    item, _ = token_dataloader._ordinary_ce_item(sample)
    assert item["loss_weights"].tolist() == [0.0, 1.0]


def test_repeat_plan_and_finite_loader_budget(tmp_path, base_tokenizer):
    """Replay legacy packed-pool step inference and validation iteration."""
    p = _write_text_jsonl(tmp_path / "repeat.jsonl", 40, "repeat")
    s = StreamConfig(local=str(p), tokenizer_name="qwen3", repeat=2)
    rows = [load_stream_rows(s)]
    derived_steps, weights = compute_repeat_plan(
        rows,
        [s],
        base_tokenizer,
        None,
        seq_len=64,
        local_batch_size=1,
        gas=1,
        dp_world_size=1,
        shuffle=False,
        shuffle_seed=42,
    )
    assert derived_steps >= 1 and sum(weights) == pytest.approx(1.0)

    cfg = _cfg([s], repeat=True, shuffle=False, shuffle_seed=42, training_steps=derived_steps, legacy_quotas=True)
    loader = TokenTextDataLoader(
        cfg, dp_world_size=1, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    batches = list(loader)
    assert len(batches) == derived_steps

    # Validator replaces repeat field on Config via dataclasses.replace.
    val_cfg = dataclasses.replace(cfg, repeat=False)
    vloader = TokenTextDataLoader(
        val_cfg, dp_world_size=1, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    vb = list(vloader)
    assert len(vb) > 0 and isinstance(vb[0].input, torch.Tensor)


@pytest.mark.parametrize(
    "slots,dp,gas,steps",
    [
        pytest.param(3, 1, 2, 2, id="pipeline-tail"),
        pytest.param(1, 1, 4, 1, id="shorter-than-one-step"),
        pytest.param(9, 2, 4, 2, id="dp-and-accumulation-tail"),
        pytest.param(16, 2, 4, 2, id="exact"),
        pytest.param(3, 1, 1, 3, id="single"),
    ],
)
def test_repeat_delivers_complete_steps_and_replays_tail(monkeypatch, slots, dp, gas, steps):
    """Legacy v2 cursors roll the packed pool to complete their final update."""
    stream = StreamConfig(local="packed", stream_id="text", repeat=1)
    pool = [({"input": torch.tensor([i])}, torch.tensor([i + 1])) for i in range(slots)]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: pool)
    monkeypatch.setattr(token_dataloader, "pack_stream_pool", lambda rows, *args, **kwargs: rows)
    planned, weights = compute_repeat_plan(
        [pool], [stream], None, None, seq_len=1, local_batch_size=1, gas=gas,
        dp_world_size=dp, shuffle=False, shuffle_seed=42,
    )
    assert (planned, weights) == (steps, [1.0])
    cfg = _cfg([stream], shuffle=False, shuffle_seed=42, training_steps=planned, gas=gas, legacy_quotas=True)

    for rank in range(dp):
        options = dict(
            dp_world_size=dp, dp_rank=rank, tokenizer=None, max_context_length=1, num_tokens_per_microbatch=1,
        )
        loader = TokenTextDataLoader(cfg, **options)
        expected = [(i * dp + rank) % slots for i in range(steps * gas)]
        # Save before the last step, just before its final draw, and exactly at exhaustion.
        consumed = 0
        for cursor in (len(expected) - gas, len(expected) - 1, len(expected)):
            while consumed < cursor:
                assert next(loader).input.item() == expected[consumed]
                consumed += 1
            state = loader.state_dict()
            assert state == {"token_loader_version": 2, "yielded": (cursor, 1, gas, 1), "world_size": dp}
            restored = TokenTextDataLoader(cfg, **options)
            restored.load_state_dict(state)
            assert [batch.input.item() for batch in restored] == expected[cursor:]
        with pytest.raises(StopIteration):
            next(loader)

        finite = TokenTextDataLoader(dataclasses.replace(cfg, repeat=False), **options)
        assert [batch.input.item() for batch in finite] == expected[: max(1, slots // dp)]


@pytest.mark.parametrize("quota,count", [({"choose": 3}, 3), ({"repeat": 1.5}, 8)])
def test_record_quota_matches_grain_before_packing_and_at_eof(tmp_path, quota, count):
    from tests.test_grain_plan import plan, stream

    # One excluded record and five distinct six-token documents. Each
    # shifted document exactly fills a row, so row IDs cannot hide reuse.
    texts = ["A0123a", "", "B0123b", "C0123c", "D0123d", "E0123e"]
    source = stream(tmp_path, texts, pack_strategy="no_pack", **quota)
    # Positional names used by the legacy pool must not change selection.
    source = dataclasses.replace(source, config=source.config.model_copy(update={"stream_id": None}))
    grain = plan([source], 5, 5, seed=37, shuffle=True)
    loader = TokenTextDataLoader(
        _cfg([source.config], shuffle_seed=37, shuffle=True),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=source.tokenizer,
        max_context_length=5,
        num_tokens_per_microbatch=5,
    )
    finite = loader.quota_plan
    (pool,) = finite.streams
    assert pool.source_records == len(texts)
    assert set(pool.admitted) == {0, 2, 3, 4, 5}
    assert pool.exclusions == {"empty": 1}
    assert [(x.occurrence.index, x.reason) for x in grain.exclusions[source.sid]] == [(1, "empty")]
    assert pool.selected == tuple(doc.occurrence for doc in grain.selection[source.sid])
    assert finite.steps == grain.main_steps == len(pool.selected) == count
    indices = [occ.index for occ in pool.selected]
    assert len(set(indices[:5])) == min(count, 5)
    assert len(set(indices[5:])) == max(0, count - 5)
    assert [occ.epoch for occ in pool.selected] == [i // 5 for i in range(count)]
    for occurrence in pool.selected:
        step = grain.plan()
        (ref,) = grain.refs
        (span,) = ref.spans
        assert (span.occurrence, span.start, span.stop) == (occurrence, 0, 6)
        batch = next(loader)
        tokens = list(map(ord, texts[occurrence.index]))
        assert batch.input.tolist() == tokens[:-1]
        assert batch.labels.tolist() == tokens[1:]
        assert not batch.padding_mask.any() and batch.loss_token_counts.item() == 5
        grain.ack(step)
    assert grain.plan() is None
    assert grain.occurrences[source.sid]["trained"] == sum(row.completed for row in finite.rows) == count
    assert grain.occurrences[source.sid]["dropped"] == finite.padding_rows == 0
    with pytest.raises(StopIteration):
        next(loader)


def test_choose_counts_documents_before_packing_and_validates_cached_horizon(tmp_path):
    from tests.test_grain_plan import plan, stream
    from titaninfra.data.preload_quota import build_quota_plan

    a = stream(tmp_path, ["Abc", "Def", "Ghi"], "a", choose=2, pack_strategy="full_sample")
    b = stream(tmp_path, ["012345", "678901"], "b", choose=1, pack_strategy="full_sample")
    streams = [a.config, b.config]
    grain = plan([a, b], 5, 5, seed=19)
    quota = build_quota_plan(
        streams,
        a.tokenizer,
        None,
        seq_len=5,
        global_batch_size=1,
        shuffle=False,
        shuffle_seed=19,
    )
    assert quota.steps == grain.main_steps == 2  # Three documents, two rows.
    for sid, pool in zip(("a", "b"), quota.streams, strict=True):
        assert pool.selected == tuple(doc.occurrence for doc in grain.selection[sid])

    def build(steps):
        cfg = _cfg(streams, shuffle=False, shuffle_seed=19, training_steps=steps, quota_plan=quota)
        return TokenTextDataLoader(
            cfg,
            dp_world_size=1,
            dp_rank=0,
            tokenizer=a.tokenizer,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )

    with pytest.raises(ValueError, match="steps"):
        build(3)
    loader = build(2)
    assert loader.quota_plan is quota
    rows = sorted(list(loader), key=lambda batch: batch.input[0].item())
    assert len(rows) == 2
    number, letters = rows
    assert number.input.tolist() == list(map(ord, "01234"))
    assert number.labels.tolist() == list(map(ord, "12345"))
    assert letters.input.tolist() == list(map(ord, "AbcDe"))
    assert letters.labels.tolist() == list(map(ord, "bcDef"))
    assert letters.positions.tolist() == [0, 1, 2, 0, 1]
