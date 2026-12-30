"""CPU contracts for Grain's private flat-message producer, independent of recipe admission."""

import json
import math
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torchtitan.models.common.attention import get_causal_mask_mod, get_efficient_causal_mask_mod_for_packed_document

from titaninfra.config import BlockMetricsConfig, StreamConfig
from titaninfra.data.grain_documents import _document
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_prefetch import GrainStepPipeline
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine.grain import Processor


def _source(tmp_path, family):
    root = Path(__file__).parent / "fixtures" / "tokenizers" / family
    processor = Processor(str(root), True, family)
    path = tmp_path / "chat.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "blocks": [{"type": "text", "text": "Repeat the letter " + letter}]},
                {"role": "assistant", "weight": weight, "blocks": [{"type": "text", "text": letter}]},
            ]
        }
        for letter, weight in (("A", 0.25), ("B", 0.75), ("A", 0.75), ("B", 0.25))
    ]
    # Swap weights between GAS waves and reverse the documents on the speculative update.
    path.write_text("".join(json.dumps(rows[i]) + "\n" for i in (0, 1, 2, 3, 1, 0, 3, 2, 0, 1)))
    stream = StreamConfig(
        local=str(path),
        stream_id="chat",
        family=family,
        data_type="messages",
        pack_strategy="full_sample",
        sft_mask_mode="manual",
    )
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[processor],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=262144,
        global_batch_size=2,
        mode="infinite",
        budget_policy="cumulative",
        steps=2,
        shuffle=False,
        spatial_merge_size=1,
    )
    tokenizer = processor()
    docs = [_document(row, stream, tokenizer, 1024, i) for i, row in enumerate(rows)]
    return cfg, (docs[:2], docs[2:])


def _loader(cfg, waves):
    width = sum(map(len, waves[0])) - 1 + 2  # One next-token shift and two padding slots.
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=width,
            num_tokens_per_microbatch=width,
        )
    )


@pytest.fixture(scope="module")
def idle_loader(tmp_path_factory):
    with _loader(*_source(tmp_path_factory.mktemp("idle"), "qwen3")) as loader:
        yield loader


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("closed", True),
        ("info", object()),
        ("mm", True),
        ("cp_group", object()),
        ("weighted", False),
        ("m", 2),
        ("causal_rows", True),
        ("cfg.validation", True),
        ("cfg.calibration", 1),
        ("cfg.pp", 2),
        ("cfg.spatial_merge_size", 2),
        ("cfg.streams", [StreamConfig(local="unused.jsonl", data_type="text")]),
        ("cfg.block_metrics", BlockMetricsConfig(enabled=True)),
    ],
)
def test_reject_before_starting_producer(idle_loader, field, value, monkeypatch):
    # Isolate one admission fact without starting a CP group or a media decoder.
    cursor = idle_loader.state_dict()
    target = idle_loader.cfg if field.startswith("cfg.") else idle_loader
    monkeypatch.setattr(target, field.removeprefix("cfg."), value)
    with patch("titaninfra.data.grain_prefetch.ThreadPoolExecutor") as pool:
        with pytest.raises(ValueError, match="idle flat weighted message loader"):
            GrainStepPipeline(idle_loader, prefetch=True, max_batch_bytes=1 << 20, alignment=1)
        pool.assert_not_called()
    assert idle_loader.state_dict() == cursor and idle_loader.pending is None


def _storage_bytes(batches):
    # Count physical backing once even when the trimmed view exposes fewer tokens.
    allocations = {}
    for batch in batches:
        for tensor in (
            batch.input,
            batch.labels,
            batch.positions,
            batch.padding_mask,
            batch.model_kwargs["loss_kwargs"]["loss_weights"],
            batch.loss_token_counts,
            batch.routing_token_counts,
        ):
            storage = tensor.untyped_storage()
            allocations[storage.data_ptr()] = storage.nbytes()
    return sum(allocations.values())


def _check_wave(update, full, trimmed, first, second):
    tokens = first + second
    inputs = [t[0] for t in tokens[:-1]]
    labels = [t[1] for t in tokens[1:]]
    weights = [t[2] for t in tokens[1:]]
    positions = list(range(len(first))) + list(range(len(second) - 1))
    valid = sum(y != -100 for y in labels)
    assert labels[len(first) - 1] == -100 and weights[len(first) - 1] == 0
    assert {0.25, 0.75}.issubset(weights)
    assert update.global_input_tokens == 2 * len(inputs)
    assert update.global_loss_tokens == 2 * valid
    # The reference uses source lengths rather than the emitted position resets.
    expected = torch.block_diag(
        torch.ones(len(first), len(first), dtype=torch.bool).tril(),
        torch.ones(len(second) - 1, len(second) - 1, dtype=torch.bool).tril(),
    )
    for batch, pad in ((full, 2), (trimmed, 0)):
        assert batch.input.tolist() == inputs + [0] * pad
        assert batch.positions.tolist() == positions + [-1] * pad
        assert batch.padding_mask.tolist() == [False] * len(inputs) + [True] * pad
        assert batch.labels.tolist() == labels + [-100] * pad
        assert batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == weights + [0.0] * pad
        q = torch.arange(len(inputs))[:, None]
        kv = torch.arange(batch.input.numel())[None, :]
        # Compose the same packed-document and causal predicates as TorchTitan Flex.
        document = get_efficient_causal_mask_mod_for_packed_document(batch.positions)
        visible = get_causal_mask_mod()(0, 0, q, kv) & document(0, 0, q, kv)
        assert torch.equal(visible, torch.nn.functional.pad(expected, (0, pad)))
    # Uniform binary logits give an analytic CE and gradient at every retained slot.
    logits = torch.zeros(len(inputs), 2, requires_grad=True)
    binary = trimmed.labels.masked_fill(trimmed.labels != -100, 0)
    loss, _ = WeightedCELoss(None)(
        logits, binary, torch.tensor(update.global_loss_tokens), **trimmed.model_kwargs["loss_kwargs"]
    )
    assert loss.item() == pytest.approx(math.log(2) * sum(weights) / (2 * valid))
    loss.backward()
    torch.testing.assert_close(logits.grad[:, 1], torch.tensor(weights) / (4 * valid))


def test_weighted_workers_enable_lookahead_only_when_peers_are_ready(tmp_path, monkeypatch):
    from titaninfra.engine.grain import _step_lookahead

    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 128 << 30)
    cfg, waves = _source(tmp_path, "qwen3")
    with _loader(replace(cfg, num_workers=1), waves) as loader:
        assert _step_lookahead(loader, detached=False, alignment=None)
        with patch.object(loader.group, "collect", side_effect=lambda check: [check(), "no text workers"]):
            assert not _step_lookahead(loader, detached=False, alignment=None)
        with GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=None) as pipeline:
            first = pipeline.acquire()
            pipeline.commit(first)
            saved = pipeline.state_dict()
            pending = pipeline.acquire()
            assert pipeline.state_dict() == saved
            assert pending.update.global_trajectories == 4
    with _loader(cfg, waves) as restored:
        assert not _step_lookahead(restored, detached=False, alignment=None)
        restored.load_state_dict(saved)
        assert restored.prepare_step() == pending.update
        for a, b in zip(restored.batches, pending.full, strict=True):
            assert torch.equal(a.labels, b.labels)
            assert torch.equal(
                a.model_kwargs["loss_kwargs"]["loss_weights"], b.model_kwargs["loss_kwargs"]["loss_weights"],
            )


@pytest.mark.parametrize("family", ["qwen3", "inkling2_loop"])
def test_weighted_message_delivery(tmp_path, family):
    cfg, waves = _source(tmp_path, family)

    def consume(prefetch):
        with (
            _loader(cfg, waves) as loader,
            closing(GrainStepPipeline(loader, prefetch=prefetch, max_batch_bytes=1 << 20, alignment=1)) as pipeline,
        ):
            trace = []
            for direction in (1, -1):
                step = pipeline.acquire()
                assert step.update.global_trajectories == 4 and step.update.gas == 2
                assert _storage_bytes(step.full) == _storage_bytes(step.full + step.trimmed) == step.tensor_bytes
                for pair, full, trimmed in zip(waves, step.full, step.trimmed, strict=True):
                    _check_wave(step.update, full, trimmed, *pair[::direction])
                pipeline.commit(step)
                trace.append((step.update, pipeline.state_dict()))
            assert pipeline.acquire() is None and pipeline.peak_entries == int(prefetch)
            return trace

    assert consume(False) == consume(True)


@pytest.mark.parametrize("failure", ["over_budget", "after_materialization"])
def test_speculative_reservation_survives_failure(tmp_path, failure):
    cfg, waves = _source(tmp_path, "qwen3")
    # Two equal-sized documents per row. Round cumulative targets of about
    # 2.4 and 4.8 rows to 2 and 5, so the two updates have GAS 2 and 3.
    width = (sum(map(len, waves[0])) - 1) * 6 // 5
    wave_bytes = width * (3 * 8 + 1 + 4) + 2 * 8
    limit = 3 * wave_bytes
    over_budget = failure == "over_budget"

    def build():
        return closing(
            cfg.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=None,
                max_context_length=width,
                num_tokens_per_microbatch=width,
            )
        )

    with (
        build() as loader,
        closing(
            GrainStepPipeline(loader, prefetch=True, max_batch_bytes=limit - int(over_budget), alignment=1)
        ) as pipe,
    ):
        completed = []
        materialize = loader._local

        def inject(plan, refs, grid):
            report = materialize(plan, refs, grid)
            completed.append(plan.step)
            if plan.step == 1:
                raise ArithmeticError("after materialization")
            return report

        with patch.object(loader, "_local", inject):
            first = pipe.acquire()
            assert first.update.gas == 2 and first.tensor_bytes == 2 * wave_bytes
            pipe.commit(first)
            saved = pipe.state_dict()
            error, match = (
                (ValueError, "prefetch tensor budget") if over_budget else (ArithmeticError, "after materialization")
            )
            with pytest.raises(error, match=match):
                pipe.acquire()
        assert loader.closed and pipe.state_dict() == saved and pipe.peak_entries == 1
        assert completed == ([0] if over_budget else [0, 1])
        assert pipe.peak_bytes == (0 if over_budget else limit)

    # A fresh consumer can use the exact cap and only replays the failed update.
    with (
        build() as loader,
        closing(GrainStepPipeline(loader, prefetch=True, max_batch_bytes=limit, alignment=1)) as pipe,
    ):
        pipe.load_state_dict(saved)
        last = pipe.acquire()
        assert last.update.step == 1 and last.update.gas == 3 and last.tensor_bytes == limit
        pipe.commit(last)
        assert pipe.acquire() is None and pipe.peak_bytes == 0
