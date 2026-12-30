"""Feed two physical Mini Grain rows to supervised draft training without repacking.

This single-rank contract exercises the tokenizer, original image processor,
planner, workers, collator, Mini preprocessing and the private update. The CPU
fixture supplies detached taps and a small projection in place of model assets.
"""

import io
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from torch import nn
from torchtitan.config.parallelism import ParallelismConfig

from tests import test_grain_record_loader as grain
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_inkling2_supervised_mtp import mini_backbone as mini_backbone
from tests.test_mtp_matrix import _config as matrix_config
from titaninfra.config import MTPConfig, StreamConfig
from titaninfra.config._grain_inputs import grain_inputs
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.inkling2_tokenizer import MiniText
from titaninfra.engine.grain import Processor
from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
from titaninfra.speculative.draft import supervised_draft_rows, train_draft_step
from titaninfra.optimizers._matrix_update import build_draft_optimizer

_ROOT = grain._ASSETS / "inkling2_loop"
_VOCAB = 200058
_PAD = 199999


def _image(color, thinking):
    buf = io.BytesIO()
    Image.new("RGB", (80, 40), color).save(buf, format="PNG")
    image = {"type": "image", "source": {"type": "bytes", "data": buf.getvalue()}}
    return {
        "messages": [
            {"role": "user", "blocks": [image, {"type": "text", "text": "Count the sides."}]},
            {
                "role": "assistant",
                "blocks": [{"type": "thinking", "text": thinking}, {"type": "text", "text": "3"}],
            },
        ]
    }


def _source(tmp_path, layout, *, partial_batch=False):
    from recipes.inkling2_mini.sft import model

    text = layout == "hard_truncate"
    size = 3840 if layout == "no_pack" else 2048
    path = tmp_path / "train.parquet"
    if text:
        # Mini adds only EOS. Row one ends with the next document's first
        # token as its last shifted label. Row two ends in a valid EOS.
        samples = [{"text": " a" * (size - 1)}, {"text": " b" * (size + 1)}]
        factory = partial(MiniText, str(_ROOT))
    else:
        colors = ("red", "blue", "green", "orange", "purple")
        if layout == "full_sample":
            # Two complete samples per row, then one real row and one dummy.
            samples = [_image(color, " side" * 720) for color in colors]
        else:
            samples = [_image(color, " side" * (i + 1)) for i, color in enumerate(colors[: 3 if partial_batch else 4])]
        factory = Processor(str(_ROOT), True)
    pq.write_table(pa.Table.from_pylist(samples), path)
    inputs = grain_inputs(model)
    options = (
        {}
        if text
        else dict(resolution_policy=inputs.native_resolution(), sft_mask_mode="manual", thinking_scale=0.25, repeat=1)
    )
    stream = inputs.bind(
        StreamConfig(
            local=str(path),
            stream_id="mini",
            data_type="text" if text else "messages",
            pack_strategy=layout,
            add_bos_eos=text,
            **options,
        )
    )
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[factory],
        asset_files=[(str(_ROOT / "tokenizer.json"),)],
        label_vocab_size=_VOCAB,
        pad_id=_PAD,
        spatial_merge_size=1,
        shuffle=False,
        steps=1 if text else None,
        global_batch_size=2,
        budget_policy="exact" if text else "cumulative",
        weighted=not text,
        lookahead=1,
    )
    outcomes = grain._documents(cfg, samples, size)
    assert all(item.reason is None for item in outcomes)
    docs = [item.document for item in outcomes]
    if text:
        a, b = docs
        assert (len(a), len(b)) == (size, size + 2)
        packs = [(a, b[:1]), (b[1:],)]
    elif layout == "full_sample":
        length = len(docs[0].tokens)
        assert 2 * length <= size + 1 < 3 * length
        packs = [docs[:2], docs[2:4], docs[4:], []]
    else:
        packs = [[doc] for doc in docs]
    return cfg, size, packs


def _read(cfg, size, *, saved=None):
    result = []
    with grain._reader(cfg, local=2, size=size) as loader:
        if saved is not None:
            loader.load_state_dict(saved)
        while (update := loader.prepare_step()) is not None:
            before = loader.state_dict()
            it = iter(loader)
            batches = [next(it) for _ in range(update.gas)]
            assert loader.state_dict() == before
            loader.commit(update.step)
            result.append((update, batches, loader.state_dict()))
    return result


def _preprocess(model, mesh, batch):
    return model.preprocess_inputs(
        batch.to_input_dict("cpu"),
        parallelism_context=SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh),
        parallelism=ParallelismConfig(),
        global_routing_token_counts=batch.routing_token_counts,
    )


def _expected_rows(batch, packs, size):
    """Rebuild the supervision oracle from unshifted source documents, including row tails."""
    mask, documents, images = [], [], []
    for slot, pack in enumerate(packs):
        tokens, positions = [], []
        for document in pack:
            raw = getattr(document, "tokens", document)
            tokens.extend(raw)
            positions.extend(range(len(raw)))
            if hasattr(document, "images"):
                images.append(document.images[0])
        length = max(0, len(tokens) - 1)
        pad = size - length
        part = slice(slot * size, (slot + 1) * size)
        assert batch.input[part].tolist() == [t[0] for t in tokens[:-1]] + [_PAD] * pad
        assert batch.labels[part].tolist() == [t[1] for t in tokens[1:]] + [-100] * pad
        assert batch.positions[part].tolist() == positions[:-1] + [-1] * pad
        assert batch.padding_mask[part].tolist() == [False] * length + [True] * pad
        if "loss_weights" in batch.model_kwargs["loss_kwargs"]:
            weights = batch.model_kwargs["loss_kwargs"]["loss_weights"]
            assert weights[part].tolist() == [t[2] for t in tokens[1:]] + [0.0] * pad
        mask.extend([b == a + 1 for a, b in zip(positions[:-1], positions[1:], strict=True)] + [False] * pad)
        for position in positions[:-1]:
            documents.append(len(documents) + 1 if position == 0 else documents[-1])
        documents.extend([-1] * pad)
    if images:
        assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 2]] * len(images)
        torch.testing.assert_close(batch.model_kwargs["pixel_values"], torch.cat(images), rtol=0, atol=0)
    return torch.tensor(mask), torch.tensor(documents)


def _draft_rows(batch, prepared, packs, size):
    inputs, labels, kwargs, loss = prepared
    mask, docs = _expected_rows(batch, packs, size)
    assert torch.equal(inputs, batch.input) and torch.equal(labels, batch.labels)
    assert torch.equal(loss["mtp_target_mask"], mask)
    padding, positions = kwargs["padding_mask"], kwargs["positions"]
    # Distinct document sentinels let the projection detect borrowed prefixes.
    features = docs.clamp_min(0).to(torch.bfloat16)[:, None, None].expand(-1, 4, 2304)
    rows = supervised_draft_rows(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        taps=DraftTaps(features, positions, padding),
        mtp_target_mask=loss["mtp_target_mask"],
        loss_weights=loss.get("loss_weights"),
    )
    active = mask & labels.ne(-100)
    if "loss_weights" in loss:
        active &= loss["loss_weights"].gt(0)
        assert not active[inputs == 200054].any()
        torch.testing.assert_close(rows.loss_weights, loss["loss_weights"].masked_fill(~active, 0))
    assert torch.equal(rows.action_mask, active)
    assert torch.equal(rows.document_ids, positions.eq(0).long().cumsum(0).masked_fill(padding, -1))
    # Count uninterrupted successor chains independently of the draft selector.
    counts = []
    for depth in (1, 2, 3):
        valid = active.unfold(0, depth + 1, 1).all(dim=-1)
        counts.append(int((valid & docs[:-depth].eq(docs[depth:])).sum()))
    return rows, counts


class _Probe(nn.Module):
    """Keep the original vocabulary and labels with one complete trainable matrix."""

    hidden = 2304
    block_size = 4

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, _VOCAB)

    def forward(self, batch, **shared):
        assert all(not value.requires_grad for value in shared.values())
        marks = batch.context_taps[:, :, 0, 0]
        assert torch.equal(marks, marks[:, -1:].expand_as(marks).masked_fill(batch.context_positions < 0, 0))
        logits = self.proj(torch.ones_like(marks[:, -1:], dtype=torch.float32))
        return logits[:, None, :].expand(-1, self.block_size - 1, -1)


def _private_update(rows, expected_counts):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(243)
        decoder = _Probe()
    shared = dict(embed_weight=torch.ones(2), embed_norm_weight=torch.ones(1), lm_head_weight=torch.ones(2))
    recipe = matrix_config()
    opt = build_draft_optimizer(decoder, recipe, shared_weights=shared.values())
    config = MTPConfig(
        raw_model_path="/fixture",
        lr=recipe.lr,
        beta1=recipe.beta1,
        beta2=recipe.beta2,
        eps=recipe.eps,
        weight_decay=recipe.weight_decay,
        anchors_per_microbatch=4,
        anchor_chunk_size=2,
    )
    before = decoder.proj.weight.detach().clone()
    metrics = train_draft_step(decoder, opt, rows, config=config, **shared)
    assert metrics["mtp/updated"] == 1 and metrics["mtp/grad_norm"] > 0
    assert not torch.equal(before, decoder.proj.weight)
    assert int(opt.optimizers[1].state[decoder.proj.bias]["step"]) == 1
    for depth, count in enumerate(expected_counts, 1):
        assert metrics[f"mtp/depth-{depth}/eligible_count"] == count


@pytest.mark.parametrize("layout", ["hard_truncate", "full_sample", "no_pack"])
def test_two_rows_keep_the_original_shifted_batch_and_cursor(tmp_path, layout, mini_backbone, mtp_mesh):
    cfg, size, packs = _source(tmp_path, layout)
    off = _read(cfg, size)
    active = replace(cfg, num_mtp_layers=1)
    on = _read(active, size)
    assert len(off) == len(on) == (2 if layout == "no_pack" else 1)
    # Keep Mini's own loss-kwarg and vision preprocessing without building
    # a 7680-token attention mask or materializing the full target model.
    mini_backbone._get_attention_metadata = lambda *args, **kwargs: {}
    offset = 0
    for (control, plain, cursor), (info, batches, after) in zip(off, on, strict=True):
        # The realized seals bind the extra mask. Plan, ordering and counts must agree.
        assert replace(info, realized_digest=control.realized_digest, row_hashes=control.row_hashes) == control
        assert after == cursor and info.physical_slots == info.gas * 2 * size
        assert info.dummy_slots == (size if layout == "full_sample" else 0)
        rows, counts = [], []
        for baseline, batch in zip(plain, batches, strict=True):
            assert batch.input.numel() == 2 * size
            prepared = _preprocess(mini_backbone, mtp_mesh, batch)
            original = _preprocess(mini_backbone, mtp_mesh, baseline)
            clean = {k: v for k, v in prepared[3].items() if k != "mtp_target_mask"}
            _assert_equal_state((*prepared[:3], clean), original)
            row, eligible = _draft_rows(batch, prepared, packs[offset : offset + 2], size)
            rows.append(row)
            counts.append(eligible)
            offset += 2
        _private_update(rows, [sum(values) for values in zip(*counts, strict=True)])
    assert offset == len(packs)
    if layout == "no_pack":
        (resumed,) = _read(active, size, saved=on[0][2])
        assert resumed[0] == on[1][0] and resumed[2] == on[1][2]
        _assert_equal_state(resumed[1][0].as_input_dict(), on[1][1][0].as_input_dict())


@pytest.mark.parametrize("depth", [0, 1])
def test_finite_image_batch_never_wraps_to_fill_an_incomplete_tail(tmp_path, depth):
    cfg, size, _ = _source(tmp_path, "no_pack", partial_batch=True)
    with (
        pytest.raises(ValueError, match="complete record batches"),
        grain._reader(replace(cfg, num_mtp_layers=depth), local=2, size=size),
    ):
        pytest.fail("an incomplete record batch was admitted")
