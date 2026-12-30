"""From real Qwen3 messages and CPT text to shifted main CE and stream metrics."""

import json
import math
from contextlib import closing
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import CrossEntropyLoss

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.config import MessageMaskConfig, StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine.grain import Processor
from titaninfra.monitoring.stream_loss import StreamLossWindow

_ROOT = Path(__file__).parent / "fixtures/tokenizers/qwen3"
_VOCAB = 151936


def _example(tmp_path, tokenizer, *, name, answer, scale, text_length=None):
    """Build a wire oracle without using training encoders, packers or the loss mask resolver."""
    path = tmp_path / f"{name}.jsonl"
    common = dict(local=str(path), stream_id=name, tokenizer_name="qwen3", proportion=0.5, pack_strategy="no_pack")
    if text_length:
        text = " x" * text_length
        data = {"text": text}
        stream = StreamConfig(**common, add_bos_eos=False)
        parts = [(text, 1.0)]
    else:
        data = {
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "thinking", "text": "why"},
                        {"type": "text", "text": answer},
                    ],
                },
            ]
        }
        stream = StreamConfig(
            **common,
            data_type="messages",
            family="qwen3",
            message_mask=MessageMaskConfig(type_overrides={"thinking": scale}),
        )
        parts = [
            ("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n", 0.0),
            ("<think>", 1.0),
            ("\nwhy\n", scale),
            (f"</think>\n\n{answer}<|im_end|>\n", 1.0),
        ]
    path.write_text(json.dumps(data) + "\n")
    ids, weights = [], []
    for text, weight in parts:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        weights.extend([weight] * len(tokens))
    labels = [value if w else -100 for value, w in zip(ids, weights, strict=True)]
    return stream, (ids[:-1], labels[1:], weights[1:])


def _loader(examples, *, grain, validation):
    streams = [s for s, _ in examples]
    size = len(examples[0][1][0])
    assert all(len(ref[0]) == size for _, ref in examples)
    options = dict(
        streams=streams, stream_loss_ids=tuple(s.stream_id for s in streams), label_vocab_size=_VOCAB, shuffle=False
    )
    args = dict(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=Processor(str(_ROOT), False, add_bos_eos=False)(),
        max_context_length=size,
        num_tokens_per_microbatch=2 * size,
    )
    if grain:
        cfg = GrainLoader.Config(
            **options,
            steps=1,
            processors=[Processor(str(_ROOT), s.data_type == "messages", add_bos_eos=False) for s in streams],
            asset_files=[(str(_ROOT / "tokenizer.json"),)] * len(streams),
        )
        if validation:
            cfg = cfg.for_validation(-1)
        return closing(cfg.build(**args, vision_processor=None))
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    # Validation still uses seeded row draws. Seed 1 visits both streams.
    cfg = TokenTextDataLoader.Config(**options, hf_tokenizer_path=str(_ROOT), repeat=not validation, shuffle_seed=1)
    return closing(TokenTextDataLoader(cfg, **args))


@pytest.mark.parametrize(
    "grain,scale",
    [(True, 0.25), (True, 1.0), (False, 1.0)],
    ids=["grain_fractional", "grain_binary", "full_preload"],
)
@pytest.mark.parametrize("cpt", [False, True], ids=["two_messages", "messages_and_text"])
def test_qwen3_stream_ce_from_shifted_blocks(tmp_path, mtp_mesh, grain, cpt, scale):
    tok = Processor(str(_ROOT), True)()
    first = _example(tmp_path, tok, name="reason", answer="done", scale=scale)
    second = _example(
        tmp_path, tok, name="other", answer="old", scale=0.0, text_length=len(first[1][0]) + 1 if cpt else None
    )
    for validation, examples in [(False, [first, second]), (True, [second, first])]:
        names = tuple(s.stream_id for s, _ in examples)
        with _loader(examples, grain=grain, validation=validation) as loader:
            assert loader.mix_unit == ("row" if validation else "input_tokens")
            update = loader.prepare_step() if grain else None
            batch = next(iter(loader))
            kwargs = batch.as_input_dict()["loss_kwargs"]
            owners = kwargs["stream_ids"].view(2, -1)
            order = owners[:, 0].tolist()
            assert sorted(order) == [0, 1]
            assert torch.equal(owners, owners[:, :1].expand_as(owners))
            inputs, targets, weights = (sum((examples[i][1][field] for i in order), []) for field in range(3))
            assert batch.input.tolist() == inputs and batch.labels.tolist() == targets
            if grain:
                assert kwargs["loss_weights"].tolist() == weights
            else:
                assert "loss_weights" not in kwargs and set(weights) == {0.0, 1.0}
            denominator = sum(w > 0 for w in weights)
            assert int(batch.loss_token_counts) == denominator
            if grain:
                assert update.gas == 1 and update.global_loss_tokens == denominator
            _check_ce(batch, kwargs, names, owners.flatten().tolist(), targets, weights, denominator, validation)
            if grain and not validation:
                loader.commit(update.step)


def _check_ce(batch, kwargs, names, owners, targets, weights, denominator, validation):
    # Exactly one nonzero class per target. Derive CE analytically in binary64,
    # retaining the original vocabulary, target IDs and uneven token weights.
    logits = torch.zeros((len(targets), _VOCAB))
    analytic = torch.zeros_like(batch.labels, dtype=torch.float64)
    for j, (target, owner) in enumerate(zip(targets, owners, strict=True)):
        if target == -100:
            continue
        score = 2.0 * owner + (j % 7) * 0.5
        logits[j, target] = score
        analytic[j] = math.log1p((_VOCAB - 1) * math.exp(-score))
    # Check the mathematical oracle separately. Summing 151936 classes
    # in FP32 already introduces rounding before any stream reduction.
    ce64 = F.cross_entropy(logits.double(), batch.labels, reduction="none", ignore_index=-100)
    torch.testing.assert_close(ce64, analytic, rtol=0, atol=1e-10)
    ce32 = F.cross_entropy(logits.float(), batch.labels, reduction="none", ignore_index=-100)
    weighted = ce32 * torch.tensor(weights, dtype=torch.float32)
    window = StreamLossWindow(names, device="cpu")
    criterion = WeightedCELoss(CrossEntropyLoss.Config().build())
    with window.capture():
        loss, _ = criterion(logits, batch.labels, torch.tensor(denominator), **kwargs)
    window.commit(denominator)
    got = window.flush(validation=validation)
    assert loss.item() == (weighted.sum() / denominator).item()
    # Regroup actual valid targets independently of the monitoring scatter.
    # These small sums of binary32 terms are exact in binary64.
    for index, name in enumerate(names):
        assigned = kwargs["stream_ids"].eq(index)
        valid = assigned & batch.labels.ne(-100)
        count = int(valid.sum())
        prefix = "eval_loss_stream" if validation else "loss_stream"
        assert got[f"{prefix}/{name}"] == math.fsum(ce32[valid].tolist()) / count
        if not validation:
            assert got[f"tokens_stream/{name}"] == count
            assert got[f"ratio_stream/{name}"] == count / denominator
            assert got[f"input_ratio_stream/{name}"] == int(assigned.sum()) / batch.input.numel()
            assert got[f"loss_contribution_stream/{name}"] == math.fsum(weighted[valid].tolist()) / denominator


def test_preload_rejects_fractional_thinking_instead_of_reporting_unit_loss(tmp_path):
    tok = Processor(str(_ROOT), True)()
    examples = [
        _example(tmp_path, tok, name=name, answer="done", scale=weight)
        for name, weight in [("scaled", 0.25), ("normal", 1.0)]
    ]
    with pytest.raises(ValueError, match="binary loss masks only"):
        _loader(examples, grain=False, validation=False)
