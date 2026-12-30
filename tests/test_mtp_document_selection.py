"""Check detached draft sampling through preflight, native row placement, updates and resume."""

import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from recipes.inkling2_mini import sft
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_draft_distributed import _run_gloo
from tests.rl.test_inkling2_draft_step import _Decoder
from titaninfra.config import MTPConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
from titaninfra.rl.services.inkling2_mtp import _draft_rows
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.speculative.checkpoint import MINI_CONFIG_SHA256, MINI_DRAFT_SHA256
from titaninfra.speculative.draft import supervised_draft_rows, train_draft_step

# Occurrences 1 and 4 have identical labels. Packed document numbers are local
# to a physical row, so neither those numbers nor token values identify them.
_LENGTH = {1: 32, 2: 17, 3: 11, 4: 32}
_DOCUMENT = MTPConfig(raw_model_path="/draft", anchors_per_document=2, anchors_per_microbatch=4)
_TAP_BYTES = 4 * 2304 * 2


def _row(stage, occurrences):
    positions = torch.cat([torch.arange(_LENGTH[i]) for i in occurrences] + [torch.tensor([-1, -1])])
    identities = torch.tensor([i for i in occurrences for _ in range(_LENGTH[i])] + [0, 0])
    padding = positions < 0
    marks = identities.to(torch.bfloat16)[:, None, None].expand(-1, 4, 2304)
    tap = DraftTaps(marks, positions, padding)
    labels = (positions % 2).masked_fill(padding, -100)
    prompt = positions == 0
    gap = (identities == 2) & (positions == 9)
    if stage == "grpo":
        return _draft_rows(SimpleNamespace(
            labels=labels, positions=positions, padding_mask=padding,
            loss_mask=~(padding | prompt), generator_logprobs=torch.zeros_like(positions).float().masked_fill(gap, torch.nan),
        ), tap)
    weights = None
    if stage == "sft":
        weights = torch.ones_like(labels).float().masked_fill(padding | prompt | gap, 0.0)
    return supervised_draft_rows(
        labels=labels, positions=positions, padding_mask=padding, taps=tap,
        loss_weights=weights, mtp_target_mask=~padding,
    )


class _Witness(_Decoder):
    """Record the prefixes that reach the decoder, including temporary left padding."""

    hidden = 2304
    block_size = 8

    def __init__(self):
        super().__init__()
        self.chosen = {}
        self.prefix_bytes = 0

    def forward(self, batch, **weights):
        self.prefix_bytes += batch.context_taps.numel() * batch.context_taps.element_size()
        for i, position in enumerate(batch.anchor_positions.tolist()):
            real = batch.context_positions[i] >= 0
            marks = batch.context_taps[i, real, 0, 0]
            assert marks.numel() == position and marks.eq(marks[-1]).all()
            key = int(marks[-1]), position - 1
            assert key not in self.chosen
            self.chosen[key] = batch.targets.token_ids[i, batch.targets.valid_mask[i]].tolist()
        return super().forward(batch, **weights)


def _step(stage, grouping, config):
    decoder = _Witness()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.1)
    metrics = train_draft_step(
        decoder, optimizer, [_row(stage, group) for group in grouping], config=config,
        embed_weight=torch.ones(2), embed_norm_weight=torch.ones(1), lm_head_weight=torch.ones(2),
    )
    assert metrics["mtp/updated"] == 1 and decoder.score.item() != 0.25
    return decoder, metrics


@pytest.mark.parametrize("stage", ["pretrain", "sft", "grpo"])
def test_logical_occurrences_survive_pack_order_accumulation_and_chunk_changes(stage):
    # The prompt is supervised only during pretraining. A zero SFT weight
    # and a non-finite rollout score independently introduce the same gap.
    start = 0 if stage == "pretrain" else 1
    expected = {}
    for identity, length in _LENGTH.items():
        expected[identity, start] = [i % 2 for i in range(start + 1, start + 8)]
        expected[identity, length - 2] = [(length - 1) % 2]
    base, metrics = _step(stage, [(1, 2), (3, 4)], _DOCUMENT)
    assert base.chosen == expected
    for depth in range(1, 8):
        eligible = sum(length - start - depth for length in _LENGTH.values())
        if stage != "pretrain":
            eligible -= depth + 1  # Every span containing shifted offset 9 of occurrence 2 is excluded.
        count = 8 if depth == 1 else 4
        assert metrics[f"mtp/depth-{depth}/count"] == count
        assert metrics[f"mtp/depth-{depth}/eligible_count"] == eligible
        assert metrics[f"mtp/depth-{depth}/anchor_coverage"] == pytest.approx(count / eligible)
    for order, chunk in (([(4, 2), (1, 3)], 4), ([(3,), (2,), (4,), (1,)], 2)):
        changed, observed = _step(stage, order, _DOCUMENT.model_copy(update={"anchor_chunk_size": chunk}))
        assert changed.chosen == expected
        assert observed == pytest.approx(metrics, rel=1e-5, abs=1e-7)
        torch.testing.assert_close(changed.score.grad, base.score.grad)
        torch.testing.assert_close(changed.score, base.score)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    references = {stage: _step(stage, [(1, 2), (3, 4)], _DOCUMENT) for stage in ("pretrain", "sft", "grpo")}
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        # Move the two identical long occurrences onto one rank. The other
        # rank accumulates two shorter documents with different depth-1 labels.
        local = [(4, 1)] if rank == 0 else [(3,), (2,)]
        for stage, (base, metrics) in references.items():
            decoder, observed = _step(stage, local, _DOCUMENT.model_copy(update={"anchor_chunk_size": 2}))
            identities = {occurrence for group in local for occurrence in group}
            assert decoder.chosen == {key: value for key, value in base.chosen.items() if key[0] in identities}
            assert observed == pytest.approx(metrics, rel=1e-5, abs=1e-7)
            torch.testing.assert_close(decoder.score.grad, base.score.grad)
            torch.testing.assert_close(decoder.score, base.score)
    finally:
        dist.destroy_process_group()


def test_document_selection_and_update_survive_dp_redistribution(tmp_path):
    _run_gloo(tmp_path, _worker)


def test_legacy_anchor_quota_changes_supervision_when_long_records_are_split():
    # The records and optimizer step stay fixed. A global target count alone
    # would miss the change at depth 6 caused by the old per-microbatch limit.
    original, balanced = [(1, 4), (2, 3)], [(1, 3), (2, 4)]
    legacy = _DOCUMENT.model_copy(update={"anchors_per_document": None})
    base, first = _step("sft", original, legacy)
    moved, second = _step("sft", balanced, legacy)
    assert base.chosen != moved.chosen
    for depth in range(1, 8):
        key = f"mtp/depth-{depth}"
        assert first[f"{key}/eligible_count"] == second[f"{key}/eligible_count"]
    assert [first[f"mtp/depth-{d}/count"] for d in range(1, 8)] == [8, 6, 6, 6, 6, 6, 5]
    assert [second[f"mtp/depth-{d}/count"] for d in range(1, 8)] == [8, 6, 6, 6, 6, 5, 5]
    assert not torch.isclose(base.score.grad, moved.score.grad)

    # When every eligible anchor fits, neither layout truncates the legacy list.
    exhaustive = legacy.model_copy(update={"anchors_per_microbatch": 64})
    base, first = _step("sft", original, exhaustive)
    moved, second = _step("sft", balanced, exhaustive)
    assert base.chosen == moved.chosen and first == pytest.approx(second, rel=1e-5, abs=1e-7)
    torch.testing.assert_close(base.score.grad, moved.score.grad)


def test_original_wave_counts_do_not_prove_a_safe_document_cap():
    from titaninfra.speculative.anchors import _select_anchors

    def select(pair):
        row = _row("sft", pair)
        # A long prompt with a single supervised label yields no draft anchors.
        active = row.action_mask & (row.taps[:, 0, 0].ne(4) | row.positions.eq(1))
        row = replace(row, action_mask=active, loss_weights=active.float())
        anchors, _ = _select_anchors(
            row, device=torch.device("cpu"), hidden=2304, block_size=8, limit=22, per_document=16,
        )
        return len(anchors)

    # Both original waves fit. Long–short regrouping exceeds the cap even
    # though the same 38 anchors fit in the step as a whole.
    assert (select((1, 4)), select((2, 3))) == (16, 22)
    with pytest.raises(ValueError, match="needs 25 anchors, exceeding anchors_per_microbatch=22"):
        select((1, 3))


def _pair_recipe(per_document, cap):
    from titaninfra.config import DSparkConfig, TrainConfig

    draft = DSparkConfig(
        raw_model_path="/unopened/draft", anchors_per_document=per_document, anchors_per_microbatch=cap,
    )
    # The finite planner derives steps from the original independent records.
    return TrainConfig.model_validate(sft.train.model_dump(exclude={"steps"}) | {
        "grain_end_policy": "strict", "global_batch_size": 32, "speculative": draft,
    })


_PAIR_CASES = pytest.mark.parametrize("per_document,cap,blocked_by", [
    (16, 22, "anchors_per_microbatch=22"),
    (16, 32, None),
    (None, 22, "legacy draft anchors"),
    (None, 32, "legacy draft anchors"),
])


@_PAIR_CASES
def test_document_pair_capacity_before_loading_draft(per_document, cap, blocked_by):
    from titaninfra.config import preflight
    from titaninfra.config.mtp import validate_mtp
    from titaninfra.models import load_model_spec
    from titaninfra.planning.inputs import resolve_grain_isolation

    model = sft.model
    train = _pair_recipe(per_document, cap)
    streams = [sft.streams[0].model_copy(update={"pack_strategy": "no_pack", "choose": 320})]
    plan = preflight(model=model, train=train, cluster=sft.cluster, streams=streams)
    if per_document and blocked_by:
        with pytest.raises(ValueError, match=blocked_by):
            validate_mtp(model, train, train.mtp, streams=streams)
        with pytest.raises(ValueError, match=blocked_by):
            plan.require_valid()
    else:
        validate_mtp(model, train, train.mtp, streams=streams)
        plan.require_valid()

    spec = load_model_spec(model.family, model.flavor, attn_backend=model.attn_backend)
    backend, reason = resolve_grain_isolation(model, train, spec=spec)
    if blocked_by:
        assert backend is None
        assert blocked_by in reason
    else:
        assert backend == "flex"


@_PAIR_CASES
def test_saved_document_pair_capacity_before_first_draw(tmp_path, per_document, cap, blocked_by):
    from tests.test_grain_record_isolation import _image_records
    from tests.test_grain_record_loader import _reader
    from titaninfra.engine.grain import _bind_saved_record_pairs
    from titaninfra.models import load_model_spec
    from titaninfra.planning.inputs import saved_record_pairs

    model = sft.model
    train = _pair_recipe(per_document, cap)
    spec = load_model_spec(model.family, model.flavor, attn_backend=model.attn_backend)
    info = {"record_layout": "pairs-v1"}
    with _reader(_image_records(tmp_path), local=2, size=64) as loader:
        initial = loader.state_dict()
        assert not saved_record_pairs({}, model, train)
        if blocked_by:
            with pytest.raises(ValueError, match=blocked_by):
                saved_record_pairs(info, model, train)
            with pytest.raises(ValueError, match=blocked_by):
                _bind_saved_record_pairs(loader, info, model, train, spec)
            assert not loader.balanced_records
        else:
            assert saved_record_pairs(info, model, train)
            _bind_saved_record_pairs(loader, info, model, train, spec)
            assert loader.balanced_records
        assert loader.pending is None and loader.state_dict() == initial
        if not blocked_by or per_document is None:
            assert loader.prepare_step().gas == 2
            expected = ((0, 1), (2, 3)) if blocked_by else ((0, 3), (1, 2))
            assert loader.record_placement == (expected,)


def test_document_anchor_selection_cannot_repair_a_split_prefix():
    from titaninfra.speculative.anchors import _select_anchors

    row = _row("sft", (1,))

    def read(start, positions):
        padding = positions.lt(0)
        return supervised_draft_rows(
            labels=row.labels[start:], positions=positions, padding_mask=padding,
            taps=DraftTaps(row.taps[start:], positions, padding), loss_weights=row.loss_weights[start:],
            mtp_target_mask=~padding,
        )

    # Keeping the old offsets exposes the missing prefix. Inventing a reset
    # instead looks valid to the adapter but pays a second document quota.
    with pytest.raises(ValueError, match="broken Grain document position boundary"):
        read(16, row.positions[16:])
    reset = row.positions.clone()
    reset[16:32] -= 16
    opts = dict(device=torch.device("cpu"), hidden=2304, block_size=8, limit=4, per_document=2)
    original, whole = _select_anchors(row, **opts)
    fragmented, pieces = _select_anchors(read(0, reset), **opts)
    assert original.tolist() == [1, 30]
    assert fragmented.tolist() == [1, 14, 16, 30]
    assert (whole.counts - pieces.counts).tolist() == list(range(1, 8))


def test_draft_position_limit_uses_the_local_anchor_and_full_prediction_block():
    from tests.test_mtp_matrix import _decoder
    from titaninfra.speculative.dspark import packed_draft_batch

    decoder = _decoder()
    last = decoder.max_position - decoder.block_size
    positions = torch.cat((torch.arange(17), torch.arange(last + 2)))
    labels = positions % 2
    docs = positions.eq(0).long().cumsum(0)
    taps = torch.ones(len(labels), 4, decoder.hidden)

    def predict(local):
        batch = packed_draft_batch(
            labels, labels.ge(0), docs, docs, positions, taps, torch.tensor([17 + local - 1]),
            block_size=decoder.block_size,
        )
        assert batch.anchor_positions.item() == local
        return decoder(
            batch, embed_weight=torch.ones(96, 64), embed_norm_weight=torch.ones(64), lm_head_weight=torch.ones(96, 64),
        )

    # The flat offset exceeds the decoder limit, but the local context fits exactly.
    assert predict(last).isfinite().all()
    # A short supervised suffix still evaluates the complete decoder block.
    with pytest.raises(ValueError, match="draft context must contain"):
        predict(last + 1)


def test_regrouped_anchor_prefixes_and_real_decoder_do_not_depend_on_sampling_rng(mtp_mesh):
    from tests.test_mtp_matrix import _config, _decoder
    from titaninfra.optimizers._matrix_update import build_draft_optimizer

    config = _DOCUMENT.model_copy(update={"anchor_chunk_size": 4})
    generator = torch.Generator().manual_seed(215)
    shared = dict(
        embed_weight=torch.randn(96, 64, generator=generator),
        embed_norm_weight=torch.ones(64),
        lm_head_weight=torch.randn(96, 64, generator=generator) * 0.02,
    )

    def observe(grouping, seed):
        decoder = _decoder()
        optimizer = build_draft_optimizer(decoder, resolve_mtp_optimizer(config, _config()))
        rows = [_row("sft", group) for group in grouping]
        rows = [replace(row, taps=row.taps[:, :, :decoder.hidden]) for row in rows]
        logits = {}

        def capture(_decoder, args, output):
            (batch,) = args
            for i, position in enumerate(batch.anchor_positions.tolist()):
                key = int(batch.context_taps[i, -1, 0, 0]), position
                assert key not in logits
                logits[key] = output[i].detach()

        with torch.random.fork_rng(devices=[]), decoder.register_forward_hook(capture):
            torch.random.default_generator.manual_seed(seed)
            initial = torch.get_rng_state()
            metrics = train_draft_step(decoder, optimizer, rows, config=config, **shared)
            assert torch.equal(initial, torch.get_rng_state())
        assert len(logits) == 8 and metrics["mtp/updated"] == 1
        return logits, metrics, {name: p.grad for name, p in decoder.named_parameters()}

    original, metrics, grads = observe([(1, 4), (2, 3)], 31)
    moved, observed, moved_grads = observe([(1, 3), (2, 4)], 191)
    torch.testing.assert_close(moved, original)
    assert observed == pytest.approx(metrics, rel=1e-5, abs=1e-7)
    torch.testing.assert_close(moved_grads, grads)


def _record_draft(groups, config, placement=((0, 1), (2, 3))):
    """Consume the actual shifted Mini rows with deterministic detached features."""
    from tests.test_mtp_grain_native_rows import _Probe
    from tests.test_mtp_matrix import _config
    from titaninfra.optimizers._matrix_update import build_draft_optimizer
    from titaninfra.speculative.anchors import _select_anchors
    from titaninfra.speculative.targets import depth_targets

    rows, observations = [], {}
    for (batch,), occurrences in zip(groups, placement, strict=True):
        real = ~batch.padding_mask
        loss = batch.model_kwargs["loss_kwargs"]
        mask = loss["mtp_target_mask"]
        weights = loss.get("loss_weights")
        docs = batch.positions.eq(0).cumsum(0)
        ids = torch.tensor([0, *(i + 1 for i in occurrences)], dtype=torch.bfloat16)
        marks = ids[docs][:, None, None].expand(-1, 4, 2304)
        row = supervised_draft_rows(
            labels=batch.labels, positions=batch.positions, padding_mask=batch.padding_mask,
            taps=DraftTaps(marks, batch.positions, batch.padding_mask), mtp_target_mask=mask, loss_weights=weights,
        )
        rows.append(row)
        anchors, targets = _select_anchors(
            row, device=batch.input.device, hidden=2304, block_size=8,
            limit=config.anchors_per_microbatch, per_document=config.anchors_per_document,
        )
        native = depth_targets(
            batch.labels, batch.positions, batch.padding_mask, depths=7, eligible=mask, weights=weights,
        )
        assert torch.equal(native.weights > 0, targets.valid_mask)
        assert torch.equal(native.counts()[0], targets.counts)
        eos = batch.labels.eq(199999).nonzero().flatten()
        assert len(eos) == docs.max() == 2 and real[eos].all()
        for depth in range(1, 8):
            shifted = batch.labels.roll(-depth).masked_fill(native.weights[:, depth - 1].eq(0), 0)
            assert torch.equal(targets.token_ids[:, depth - 1], shifted)
            # Both shifted EOS labels survive at the last legal anchor of each depth.
            predicted = targets.token_ids[:, depth - 1].eq(199999)
            assert torch.equal(predicted.nonzero().flatten(), eos - depth)
            assert not native.routing[eos[:, None] - torch.arange(depth), depth - 1].any()
        # Use the sealed logical occurrence, never a local document number, as the comparison key.
        grids = batch.model_kwargs["grid_thw"]
        images = batch.model_kwargs["pixel_values"].split(grids.prod(-1).tolist())
        for local, (identity, grid, image) in enumerate(zip(occurrences, grids, images, strict=True), 1):
            assert identity not in observations
            slots = real & docs.eq(local)
            chosen = anchors[docs[anchors] == local]
            assert row.document_ids[chosen].eq(local).all()
            observations[identity] = (
                batch.input[slots], batch.positions[slots], batch.labels[slots], mask[slots], row.action_mask[slots],
                grid, image, native.weights[slots], native.routing[slots],
                targets.token_ids[slots], targets.valid_mask[slots], row.positions[chosen], row.labels[chosen],
            )

    # Same native private Muon matrix, auxiliary AdamW bias and full vocabulary as the Grain fixture.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(243)
        decoder = _Probe()
    decoder.block_size = 8
    optimizer = build_draft_optimizer(decoder, resolve_mtp_optimizer(config, _config()))
    before = [p.detach().clone() for p in decoder.parameters()]
    metrics = train_draft_step(
        decoder, optimizer, rows, config=config,
        embed_weight=torch.ones(2), embed_norm_weight=torch.ones(1), lm_head_weight=torch.ones(2),
    )
    assert metrics["mtp/updated"] == 1 and metrics["mtp/grad_norm"] > 0
    assert all(not torch.equal(p, initial) for p, initial in zip(decoder.parameters(), before, strict=True))
    return observations, metrics, [p.grad for p in decoder.parameters()], decoder.state_dict(), optimizer.state_dict()


@pytest.mark.parametrize("per_document", [None, 2])
def test_compact_record_waves_keep_native_targets_anchors_and_private_update(tmp_path, mtp_mesh, per_document):
    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
    from tests.test_grain_record_loader import _reader
    from tests.test_grain_record_workers import _config, _png
    from titaninfra.data.grain_layout import compact_record_groups

    cfg = _config(tmp_path / "base.parquet", "choose", _png)
    cfg = replace(cfg, num_workers=0, global_batch_size=4, moe=True, num_mtp_layers=1)
    draft = _DOCUMENT.model_copy(update={"anchors_per_document": per_document})
    with _reader(cfg, local=2, size=512) as loader:
        update = loader.prepare_step()
        assert update.gas == 2 and update.global_trajectories == 4
        it = iter(loader)
        groups = [[next(it)] for _ in range(update.gas)]
        compact = compact_record_groups(groups, loader=loader, update=update, isolation="flex")
        assert [b.input.numel() for b, in groups] == [1024, 1024]
        assert [b.input.numel() for b, in compact] == [512, 512]
        _assert_equal_state(_record_draft(compact, draft), _record_draft(groups, draft))
        if per_document:
            short = draft.model_copy(update={"anchors_per_microbatch": 3})
            with pytest.raises(ValueError, match="needs 4 anchors"):
                _record_draft(compact, short)
        loader.commit(update.step)
        assert loader.prepare_step() is None


def _builtin_gradients(groups, update):
    """Probe the native joint objective on the same labels, without adding a head to Mini."""
    from tests.test_mtp_objective import _ce
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.mtp_objective import BuiltinMTPObjective
    from titaninfra.speculative.builtin import roll_mtp_sequence

    objective = BuiltinMTPObjective(WeightedCELoss(_ce()), depths=7, mtp_scale=0.3)
    counts, routed = objective.global_counts(
        groups, main_loss_count=update.global_loss_tokens, main_routing_count=torch.tensor(update.global_input_tokens),
        context=SimpleNamespace(dp_enabled=False), device=torch.device("cpu"),
    )
    assert counts.tolist() == [76 - 4 * d for d in range(8)]
    assert routed.tolist() == [116 - 4 * d for d in range(8)]
    # A bijection over observed labels keeps the seven auxiliary CE probes small on CPU.
    vocab = torch.cat([b.labels[b.labels != -100] for b, in groups]).unique(sorted=True)
    scores = torch.linspace(-1, 1, 8 * len(vocab)).view(8, -1).requires_grad_()
    terms = []
    for (batch,) in groups:
        y = batch.labels
        data = batch.as_input_dict()
        targets = objective.targets(y, data, data["loss_kwargs"])
        ids = torch.searchsorted(vocab, y).masked_fill(y == -100, -100)
        shifted = tuple(
            roll_mtp_sequence(ids, shift=d, positions=batch.positions, padding_mask=batch.padding_mask, fill_value=-100)
            for d in range(1, 8)
        )
        logits = tuple(score.expand(y.numel(), -1) for score in scores)
        loss, _ = objective(
            logits, (ids, *shifted), counts, mtp_weights=targets.weights, loss_weights=data["loss_kwargs"]["loss_weights"],
        )
        terms.append(loss)
    total = sum(terms)
    (gradient,) = torch.autograd.grad(total, scores)
    assert gradient.norm(dim=1).gt(0).all()
    return total.detach(), gradient


def test_balanced_images_preserve_occurrence_targets_and_private_update(tmp_path, mtp_mesh):
    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
    from tests.test_grain_record_isolation import _image_records
    from tests.test_grain_record_loader import _reader
    from titaninfra.config import DSparkConfig
    from titaninfra.data.grain_layout import compact_record_groups

    cfg = _image_records(tmp_path)
    draft = DSparkConfig(raw_model_path=str(tmp_path), anchors_per_document=3, anchors_per_microbatch=6)

    def observe(isolation):
        with _reader(cfg, local=2, size=64) as loader:
            update = loader.prepare_step(record_isolation=isolation)
            assert (update.gas, update.global_input_tokens, update.global_loss_tokens) == (2, 116, 76)
            (waves,) = loader.record_placement
            it = iter(loader)
            groups = [[next(it)] for _ in range(update.gas)]
            if isolation:
                assert waves == ((0, 3), (1, 2))
                groups = compact_record_groups(
                    groups, loader=loader, update=update, isolation=isolation, variable_length=True,
                )
                assert [b.input.numel() for b, in groups] == [58, 58]
            else:
                assert waves == ((0, 1), (2, 3))
                assert [b.input.numel() for b, in groups] == [128, 128]
            result = _record_draft(groups, draft, waves), _builtin_gradients(groups, update)
            loader.commit(update.step)
            assert loader.prepare_step() is None
            return result

    (before, metrics, grads, weights, optimizer), joint = observe(None)
    (after, moved, moved_grads, moved_weights, moved_optimizer), moved_joint = observe("flex")
    _assert_equal_state(after, before)
    torch.testing.assert_close(moved_joint, joint)
    assert sorted(before) == [0, 1, 2, 3]
    for depth in range(1, 8):
        # All four answers end with a supervised EOS. Three anchors per document
        # include the last possible anchor, whose only valid successor is EOS.
        assert metrics[f"mtp/depth-{depth}/eligible_count"] == 76 - 4 * depth
        assert metrics[f"mtp/depth-{depth}/count"] == (12 if depth == 1 else 8)
    assert moved == pytest.approx(metrics, rel=1e-5, abs=1e-7)
    torch.testing.assert_close(moved_grads, grads)
    torch.testing.assert_close(moved_weights, weights)
    assert moved_optimizer.keys() == optimizer.keys()
    for key, value in optimizer.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(moved_optimizer[key], value)
        else:
            assert moved_optimizer[key] == value


def test_repeated_images_keep_both_occurrences_when_they_share_a_wave(tmp_path, mtp_mesh):
    import pyarrow.parquet as pq

    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
    from tests.test_grain_record_isolation import _image_records
    from tests.test_grain_record_loader import _reader
    from titaninfra.data.grain_layout import compact_record_groups

    cfg = _image_records(tmp_path)
    stream = cfg.streams[0].model_copy(update={"choose": None, "repeat": 2.0})
    pq.write_table(pq.read_table(stream.local).slice(0, 3), stream.local)
    cfg = replace(cfg, streams=[stream], global_batch_size=6)

    def observe(isolation):
        with _reader(cfg, local=2, size=64) as loader:
            step = loader.prepare_step(record_isolation=isolation)
            assert (step.gas, step.global_trajectories, step.global_loss_tokens) == (3, 6, 126)
            (placement,) = loader.record_placement
            it = iter(loader)
            groups = [[next(it)] for _ in range(step.gas)]
            if isolation:
                assert placement == ((1, 4), (0, 2), (3, 5))
                groups = compact_record_groups(
                    groups, loader=loader, update=step, isolation=isolation, variable_length=True,
                )
                batch = groups[0][0]
                assert batch.input.numel() == 66
                a, b = batch.model_kwargs["pixel_values"].chunk(2)
                assert torch.equal(a, b)
            else:
                assert placement == ((0, 1), (2, 3), (4, 5))
            return _record_draft(groups, _DOCUMENT, placement)

    original, metrics, grads, *_ = observe(None)
    moved, observed, moved_grads, *_ = observe("flex")
    assert sorted(moved) == list(range(6))
    for i in range(3):
        _assert_equal_state(moved[i], moved[i + 3])
    _assert_equal_state(moved, original)
    assert [observed[f"mtp/depth-{d}/count"] for d in range(1, 8)] == [12] + [6] * 6
    assert observed == pytest.approx(metrics, rel=1e-5, abs=1e-7)
    torch.testing.assert_close(moved_grads, grads)


@pytest.mark.parametrize("schema", [1, 2])
def test_historical_microbatch_identity_and_next_selection_survive_relocation(schema):
    # Start from the persisted pre-document fields, independently of current runtime defaults.
    old = dict(mtp_scale=0.3, lr=1e-5, max_grad_norm=1.0, anchors_per_microbatch=4, anchor_chunk_size=1)
    restored = MTPConfig(raw_model_path="/relocated", **old)
    policy = sft.train.optimizer
    payload = {"schema": schema, "train": old, "assets": [MINI_DRAFT_SHA256, MINI_CONFIG_SHA256]}
    if schema == 2:
        payload["optimizer"] = resolve_mtp_optimizer(restored, policy).model_dump(mode="json")
    saved = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    binding = bind_draft_optimizer(restored, policy, saved=saved)
    assert binding.recipe_sha256 == saved and binding.optimizer.name == ("AdamW" if schema == 1 else "DistMuon")
    with pytest.raises(ValueError, match="draft recipe"):
        bind_draft_optimizer(_DOCUMENT, policy, saved=saved)

    # The same four selected anchors can have different costs and depth coverage.
    historical, old_stats = _step("sft", [(1, 4)], restored)
    by_document, new_stats = _step("sft", [(1, 4)], _DOCUMENT)
    batched, _ = _step("sft", [(1, 4)], _DOCUMENT.model_copy(update={"anchor_chunk_size": 4}))
    assert list(historical.chosen) == [(1, 1), (1, 20), (4, 10), (4, 30)]
    assert list(by_document.chosen) == [(1, 1), (1, 30), (4, 1), (4, 30)]
    assert batched.chosen == by_document.chosen
    assert [old_stats[f"mtp/depth-{d}/count"] for d in range(1, 8)] == [4, 3, 3, 3, 3, 3, 3]
    assert [new_stats[f"mtp/depth-{d}/count"] for d in range(1, 8)] == [4, 2, 2, 2, 2, 2, 2]
    assert [len(d.seen) for d in (historical, by_document, batched)] == [4, 4, 1]
    assert historical.prefix_bytes == 65 * _TAP_BYTES
    assert by_document.prefix_bytes == 66 * _TAP_BYTES
    assert batched.prefix_bytes == 124 * _TAP_BYTES
