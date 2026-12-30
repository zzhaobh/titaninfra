"""Mini Base fixed actions through packing and one local DSpark update.

The policy's image recipe remains unchanged. The HTTP replies and detached
hidden features are CPU fixtures. This is not a claim of live VLM admission.
"""

import base64
import io
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from tests.rl.test_inkling2_base_image_batcher import NATIVE, PAD, _assets
from tests.rl.test_inkling_base_renderer import EOS, Tokenizer, question
from tests.rl.test_mini_image_fixed_actions import _B, _draw, _pin
from tests.rl.test_mini_image_layout import _check_visits, _column, _mini_routers
from tests.rl.test_mini_image_request_ids import _ACTION, _IDS, _expected
from titaninfra.config import MTPConfig
from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
from titaninfra.speculative.anchors import _select_anchors
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.speculative.dspark import Inkling2DSparkDecoder, packed_draft_batch
from titaninfra.speculative.targets import build_draft_targets
from titaninfra.rl.runtime import monarch
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.services.inkling2_mtp import OnlineDraft, _draft_rows
from titaninfra.rl.services.trainer import _build_training_sample_group, _mini_base_image_batcher
from titaninfra.rl.types import RolloutStatus, Sample
from titaninfra.rl.vision import image_payload

_HIDDEN = 64
_DEPTHS = 7


async def _classify_draw(tmp_path, monkeypatch, *, colors=None):
    cfg, renderer, wire, data = await _draw(tmp_path)
    if colors is not None:
        # Distinguish the four questions even though their text and grids
        # agree. Re-render the HTTP requests before sealing the fixture.
        for group, color in enumerate(colors):
            prompt = renderer.render(question(color))
            assert prompt.token_ids == wire.prompt.token_ids
            (image,) = prompt.multimodal
            for row in data["rows"][group * 4 : group * 4 + 4]:
                row["image_sha256"] = image.digest
                row["request"].update(image_payload(prompt.token_ids, prompt.multimodal))
    # Keep the answer syntactically valid but give sibling 1 a distinct score.
    for row in data["rows"][1::4]:
        choice = row["response"]["choices"][0]
        i = choice["token_ids"].index(ord("4"))
        choice["token_ids"][i] = choice["logprobs"]["content"][i]["token_id"] = ord("5")

    # Slot zero still pays for an entire length-limited reply. Its prefix
    # must not become training data just because the remaining slots score.
    cut = data["rows"][0]["response"]["choices"][0]
    cap = cfg.rollout.max_response_tokens
    tokens = _ACTION[:-1] + [65] * (cap - len(_ACTION) + 1)
    shape = (len(wire.prompt.token_ids) + cap - 1, 48, 8)
    stream = io.BytesIO()
    np.save(stream, np.broadcast_to(np.arange(8, dtype=np.uint8), shape), allow_pickle=False)
    cut.update(
        finish_reason="length",
        stop_reason=None,
        token_ids=tokens,
        routed_experts=base64.b64encode(stream.getvalue()).decode(),
        logprobs={"content": [{"token_id": token, "logprob": -0.25} for token in tokens]},
        weight_versions=[{"start": 0, "end": cap, "version": "default"}],
    )
    fixed = _pin(tmp_path / "fixed.json", data)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    factory = monarch.RolloutServiceFactory(cfg, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    groups = []
    for i in range(4):
        source = fixed.build(cfg, renderer, receipt_sha256=_B, worker_index=i)
        sample = Sample(_IDS[i], tuple(question(colors[i]) if colors is not None else question()), {"answer": "4"})
        groups.append(await factory.build(generator=source).run_group(sample, f"g1-{i}", 4, 0))
        source.verify_complete()

    truncated = groups[0].rollouts[0]
    assert truncated.status is RolloutStatus.TRUNCATED_MAX_LENGTH and truncated.reward is None
    assert len(truncated.turns[0].completion.token_ids) == cap
    controller = SyncController(None, None, None, cfg.algorithm)
    selection = controller._classify(groups)
    assert selection.accepted == 15 and selection.excluded == selection.excluded_by_reason["length"] == 1
    first = selection.admitted[0]
    assert first.candidate_indices == (1, 2, 3) and first.advantages[0] is None
    assert first.advantages[1] < 0 < first.advantages[2]
    # Independently exercise the generic admission rule, without permitting
    # multiple turns in the single-turn Mini image recipe. A later scored
    # turn cannot rescue a trajectory whose earlier generation hit length.
    siblings = groups[0].rollouts
    later = replace(siblings[2], turns=truncated.turns + siblings[2].turns)
    mixed = replace(groups[0], rollouts=(later, *siblings[1:]))
    (filtered,) = controller._classify((mixed,)).admitted
    assert filtered.candidate_indices == (1, 2, 3) and filtered.advantages == first.advantages
    expected = {r["request_id"]: r["response"]["choices"][0]["token_ids"] for r in data["rows"][1:]}
    return cfg, selection.admitted, wire, expected


def _pack(tmp_path, cfg, groups):
    # Use the actual recipe's 4x4 slots, DP8, trim policy and document cap.
    factory = _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path))
    batcher = factory(
        hf_assets_path=str(tmp_path),
        pad_id=None,
        temperature=cfg.rollout.temperature,
        rdma_min_tensor_bytes=None,
        num_tokens_per_microbatch_per_dp_rank=cfg.train.seq_len,
        max_context_length=cfg.train.seq_len,
        num_prompts_per_train_step=cfg.algorithm.num_prompts_per_step,
        dp_degree=cfg.model.dp_shard,
        max_num_documents=cfg.max_num_documents,
        expert_replay=cfg.algorithm.expert_replay,
    )
    for index, group in enumerate(groups):
        samples = _build_training_sample_group(group, cfg.algorithm, index, record_response_origins=True)
        batch, _ = batcher.add_training_samples(training_sample_group=samples)
    assert int(batch.global_loss_token_counts) == 15 * len(_ACTION)
    return [_column(cfg, batch, rank) for rank in range(cfg.model.dp_shard)]


def _taps(leaf):
    # Stand in only for expensive Mini hidden values. Preserve row alignment,
    # all four target visits and the native padding convention.
    features = torch.randn(len(leaf.input), 4, _HIDDEN, dtype=torch.bfloat16)
    features.masked_fill_(leaf.padding_mask[:, None, None], 0)
    return DraftTaps(features, leaf.positions.long(), leaf.padding_mask)


def _check_rows(leaf, wire, expected):
    prompt = list(wire.prompt.token_ids)
    values = leaf.preprocess_images().to_input_dict(device="cpu")
    routes = values["routed_experts"].tensor
    padding = leaf.padding_mask
    assert len(leaf.input) == 8192 and routes.shape == (8192, 48, 8)
    assert routes[padding].eq(-1).all() and leaf.labels[padding].eq(PAD).all()
    rows = _draft_rows(leaf, _taps(leaf))
    assert torch.equal(rows.action_mask, leaf.loss_mask)
    assert rows.document_ids[padding].eq(-1).all()
    assert torch.equal(rows.document_ids, rows.turn_ids)
    future = build_draft_targets(rows.labels, rows.action_mask, rows.document_ids, rows.turn_ids, block_size=8)
    if padding.all():
        assert "grid_thw" not in values and "pixel_values" not in values
        assert not rows.action_mask.any() and not future.valid_mask.any()
        return

    (span,) = leaf.response_spans
    action = expected.pop(span.request_id)
    first = len(prompt) - 1
    end = first + len(action)
    assert int((~padding).sum()) == end
    assert leaf.input[:end].tolist() == prompt + action[:-1]
    assert rows.labels[:end].tolist() == prompt[1:] + action
    assert rows.labels[end - 1] == EOS
    assert rows.action_mask.nonzero().flatten().tolist() == list(range(first, end))
    assert leaf.generator_logprobs[first:end].eq(-0.25).all()
    assert values["special_tokens"]["image_id"] == 200054
    assert values["grid_thw"].tolist() == [[1, 3, 2]]
    assert values["pixel_values"].shape == (6, 40, 40, 3)
    assert leaf.input.eq(200054).nonzero().flatten().tolist() == list(range(7, 13))
    torch.testing.assert_close(routes[:end], torch.tensor(wire.ordered(span.request_id), dtype=torch.int16))
    # Independent future-token oracle over the original unshifted HTTP answer.
    for depth in range(1, _DEPTHS + 1):
        valid = future.valid_mask[:, depth - 1]
        assert valid.nonzero().flatten().tolist() == list(range(first, end - depth))
        assert future.token_ids[valid, depth - 1].tolist() == action[depth:]


def _local_update(tmp_path, cfg, column, prompt_size):
    # Shrink the projection widths only. Keep the real vocabulary, including
    # Base EOS and the 200000+ control tokens. No ID remapping or re-packing.
    vocab = len(Tokenizer())
    decoder = Inkling2DSparkDecoder(
        dict(
            hidden_size=_HIDDEN,
            num_hidden_layers=3,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            intermediate_size=80,
            rms_norm_eps=1e-6,
            rope_theta=1e6,
            local_layer_ids=[0, 2],
            sliding_window_size=4,
            block_size=8,
            max_position_embeddings=8192,
            markov_rank=8,
        ),
        dict(vocab_size=vocab, unpadded_vocab_size=vocab, rms_norm_eps=1e-6, final_logit_softcapping=30.0),
    )
    policy = nn.ModuleDict(
        {
            "tok_embeddings": nn.Embedding(vocab, _HIDDEN),
            "embed_norm": nn.RMSNorm(_HIDDEN),
            "lm_head": nn.Linear(_HIDDEN, vocab, bias=False),
        }
    )
    config = cfg.mtp
    assert config.raw_model_path == str(tmp_path)
    binding = bind_draft_optimizer(config, cfg.train.optimizer)
    draft = OnlineDraft(config, optimizer=binding.optimizer)
    assert draft.receipt(0)["recipe_sha256"] == binding.recipe_sha256
    with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=decoder):
        draft.initialize(torch.device("cpu"))
    (active,) = (leaf for (leaf,) in column if leaf.loss_mask.any())
    tap = _taps(active)
    with pytest.raises(ValueError, match="DSpark taps must align"):
        _draft_rows(active, replace(tap, positions=tap.positions.roll(1)))
    action = active.labels[active.loss_mask].tolist()
    observed = []

    def decoder_inputs(_module, args):
        (batch,) = args
        for index, pos in enumerate(batch.anchor_positions.tolist()):
            offset = pos - prompt_size
            assert 0 <= offset < len(action) - 1
            assert batch.anchor_ids[index] == action[offset]
            valid = batch.targets.valid_mask[index]
            assert batch.targets.token_ids[index, valid].tolist() == action[offset + 1 : offset + 8]
            assert batch.context_positions[index, -1] == pos - 1
            observed.append(offset)

    taps = [_taps(leaf) for (leaf,) in column]
    with decoder.register_forward_pre_hook(decoder_inputs):
        result = draft.update(policy, column, taps, expected_version=0)
    count = config.anchors_per_microbatch
    assert observed == [i * (len(action) - 2) // (count - 1) for i in range(count)]
    assert not taps and result["mtp/updated"] == 1
    for depth in range(1, _DEPTHS + 1):
        assert result[f"mtp/depth-{depth}/eligible_count"] == len(action) - depth
        assert result[f"mtp/depth-{depth}/count"] == sum(i + depth < len(action) for i in observed)
    assert result["mtp/optimizer/muon/base_lr"] == result["mtp/optimizer/adamw/lr"] == config.lr
    assert all(p.grad is None for p in policy.parameters())


@pytest.mark.asyncio
async def test_fixed_image_draw_preserves_routes_and_only_admitted_draft_targets(tmp_path, monkeypatch):
    cfg, groups, wire, expected = await _classify_draw(tmp_path, monkeypatch)
    assert cfg.mtp is None and cfg.max_num_documents == 1 and cfg.packed_trim_alignment is None
    cfg = cfg.model_copy(update={"mtp": MTPConfig(raw_model_path=str(tmp_path))})
    columns = _pack(tmp_path, cfg, groups)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(237)
        for column in columns:
            for (leaf,) in column:
                _check_rows(leaf, wire, expected)
        assert not expected
        # Exercise all 48 effective visits on a real leaf. A single DP
        # column also covers empty-rank padding without simulating reduction.
        local = next(col for col in columns if sum(int(leaf.loss_mask.any()) for (leaf,) in col) == 1)
        _check_visits(next(leaf for (leaf,) in local if leaf.loss_mask.any()), _mini_routers(cfg))
        _local_update(tmp_path, cfg, local, len(wire.prompt.token_ids))


def _check_packed_targets(leaf, wire, expected, pixels_by_request):
    """Read document order from native positions, not the order of the incoming siblings."""
    values = leaf.preprocess_images().to_input_dict(device="cpu")
    routes = values["routed_experts"].tensor
    padding = leaf.padding_mask
    assert len(leaf.input) == 8192 and routes.shape == (8192, 48, 8)
    assert routes[padding].eq(-1).all() and leaf.input[padding].eq(PAD).all() and leaf.labels[padding].eq(PAD).all()
    rows = _draft_rows(leaf, _taps(leaf))
    assert torch.equal(rows.document_ids, rows.turn_ids) and rows.document_ids[padding].eq(-1).all()
    starts = ((~padding) & leaf.positions.eq(0)).nonzero().flatten().tolist()
    spans = getattr(leaf, "response_spans", ())
    prompt = list(wire.prompt.token_ids)
    action_mask = torch.zeros_like(rows.action_mask)
    ids = rows.labels.new_zeros((len(leaf.input), _DEPTHS))
    valid = action_mask.new_zeros(ids.shape)
    contexts = {}
    pixels = []

    for doc, (start, span) in enumerate(zip(starts, spans, strict=True), 1):
        action = expected.pop(span.request_id)
        first = start + len(prompt) - 1
        stop = first + len(action)
        assert (span.start, span.stop) == (first, stop)
        assert leaf.input[start:stop].tolist() == prompt + action[:-1]
        assert rows.labels[start:stop].tolist() == prompt[1:] + action and rows.labels[stop - 1] == EOS
        assert rows.positions[start:stop].tolist() == list(range(stop - start))
        assert rows.document_ids[start:stop].eq(doc).all()
        assert leaf.generator_logprobs[first:stop].eq(-0.25).all()
        torch.testing.assert_close(routes[start:stop], torch.tensor(wire.ordered(span.request_id), dtype=torch.int16))
        pixels.extend([pixels_by_request[span.request_id]] * 6)
        action_mask[first:stop] = True
        # The last row predicts EOS. It has no successors even when a
        # second prompt immediately follows the response in the same row.
        for offset in range(len(action) - 1):
            successors = action[offset + 1 : offset + 1 + _DEPTHS]
            index = first + offset
            ids[index, : len(successors)] = torch.tensor(successors)
            valid[index, : len(successors)] = True
            contexts[index] = start
    assert torch.equal(rows.action_mask, action_mask) and torch.equal(leaf.loss_mask, action_mask)
    assert int(leaf.loss_token_counts) == int(action_mask.sum())
    assert int(leaf.routing_token_counts) == int((~padding).sum()) == len(starts) * (len(prompt) + len(_ACTION) - 1)
    anchors, targets = _select_anchors(rows, device=leaf.input.device, hidden=_HIDDEN, block_size=8, limit=4)
    assert torch.equal(targets.valid_mask, valid) and torch.equal(targets.token_ids, ids)
    assert torch.equal(targets.counts, valid.sum(0))
    if not starts:
        assert "grid_thw" not in values and "pixel_values" not in values
        assert anchors.numel() == 0
        return 0

    assert values["grid_thw"].tolist() == [[1, 3, 2]] * len(starts)
    assert values["pixel_values"][:, 0, 0].tolist() == pixels
    assert leaf.input.eq(200054).nonzero().flatten().tolist() == [s + i for s in starts for i in range(7, 13)]
    chosen = packed_draft_batch(
        rows.labels,
        rows.action_mask,
        rows.document_ids,
        rows.turn_ids,
        rows.positions,
        rows.taps,
        anchors,
        block_size=8,
        prepared_targets=targets,
    )
    assert torch.equal(chosen.targets.token_ids, ids[anchors]) and torch.equal(
        chosen.targets.valid_mask, valid[anchors]
    )
    assert len(set(rows.document_ids[anchors].tolist())) >= min(2, len(starts))
    for i, anchor in enumerate(anchors.tolist()):
        start = contexts[anchor]
        keep = chosen.context_positions[i] >= 0
        assert chosen.context_positions[i, keep].tolist() == list(range(anchor - start + 1))
        assert torch.equal(chosen.context_taps[i, keep], rows.taps[start : anchor + 1])
        assert chosen.context_taps[i, ~keep].eq(0).all()
    return len(starts)


@pytest.mark.asyncio
async def test_fixed_image_draw_native_multi_document_boundaries_and_empty_columns(tmp_path, monkeypatch):
    # Document resets isolate the auxiliary objective without a packing cap.
    colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
    pixels = {_expected(0, i, j)[0]: [1 if v else -1 for v in rgb] for i, rgb in enumerate(colors) for j in range(4)}
    base, groups, wire, expected = await _classify_draw(tmp_path, monkeypatch, colors=colors)
    cfg = base.model_copy(update={"max_num_documents": None, "mtp": MTPConfig(raw_model_path=str(tmp_path))})
    assert cfg.mtp.detached and cfg.max_num_documents is None and cfg.packed_trim_alignment is None
    columns = _pack(tmp_path, cfg, groups)
    assert len(columns) == 8
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(238)
        occupancy = [
            sum(_check_packed_targets(leaf, wire, expected, pixels) for (leaf,) in column) for column in columns
        ]
    assert not expected and sum(occupancy) == 15 and 0 in occupancy and max(occupancy) > 1
    packed = next(leaf for col in columns for (leaf,) in col if len(getattr(leaf, "response_spans", ())) > 1)
    _check_visits(packed, _mini_routers(cfg))
