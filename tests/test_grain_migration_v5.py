"""Offline finite-record migration from the real v5 FULL loader state."""

import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from tests import test_grain_migration as fixture
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.grain_migration import (
    MigrationError,
    PreloadControl,
    append_batch,
    checkpoint_sha256,
    prepare_replay,
    verify_migration,
)
from titaninfra.data.grain_packing import digest


def _config(root, *, shuffle, repeat, rows=2, records=None):
    count = records if records is not None else rows * (2 if repeat == 1.5 else 3)
    source = stream(
        root, [chr(97 + i) * 897 for i in range(count)], name="train", pack_strategy="no_pack",
        **({"repeat": repeat} if repeat is not None else {"choose": rows * 3}),
    )
    return config(
        source.config, global_batch_size=rows, steps=None, seed=37, shuffle=shuffle, stream_loss_ids=(source.sid,)
    )


def _packed_config(root, *, repeat=None):
    # Four rows of unequal attention cost. The last two contain one and
    # three documents respectively. Choose retains an undrawn source suffix.
    lengths = (448, 449, 120, 777, 897, 252, 313, 332)
    if repeat is None:
        lengths += (*lengths[:4], 19)
    source = stream(
        root, [chr(97 + i) * n for i, n in enumerate(lengths)], name="train", pack_strategy="full_sample",
        **({"repeat": repeat} if repeat is not None else {"choose": 12}),
    )
    return config(
        source.config, global_batch_size=2, steps=None, seed=37, shuffle=False, stream_loss_ids=(source.sid,)
    )


def _record(stack, root, cfg, local, *, dp=1, rank=0, observed=None, padding_rows=0):
    original = root / "original"
    old = fixture._trainer(stack, original, cfg, old=True, finite=True, local=local, dp=dp, rank=rank)
    plan = old.dataloader.quota_plan
    assert plan.steps == 3 and plan.padding_rows == padding_rows
    if observed is not None:
        # Observe the original quota rows and actual batches independently
        # of Grain. Keep the old one-epoch receipt for the negative control.
        assert dp == local == 1

        def capture(previous, *, rows, batch, masked=False):
            (draw,) = old.dataloader.last_draw
            observed.append((plan.rows[draw.position].spans, batch))
            return append_batch(previous, rows=rows, batch=batch, masked=masked)

        stack.enter_context(patch.object(fixture, "append_batch", capture))
    first = fixture._advance(old)
    cursor = old.dataloader.state_dict()
    gas = cfg.global_batch_size // (local * dp)
    assert cursor == dict(
        token_loader_version=5, yielded=(gas, local, gas, 896, (), plan.digest, 3), world_size=dp
    )
    assert old.engine.ntokens_seen == 896 * local * gas
    assert old.engine.checkpointer.save(1)
    if dp > 1:
        dist.barrier()
    if rank == 0:
        fixture._archive(original, old, cfg, "full_preload")
    second = fixture._advance(old)
    prefix = old.trace
    if padding_rows:
        assert old.dataloader.state_dict()["yielded"] == (2 * gas, local, gas, 896, (), plan.digest, 3)
    third = fixture._advance(old)
    if padding_rows:
        assert old.dataloader.state_dict()["yielded"] == (3 * gas, local, gas, 896, (), plan.digest, 3)
        assert old.engine.ntokens_seen == 3 * gas * local * 896
        with pytest.raises(StopIteration):
            next(old.dataloader)
    if rank:
        return None
    checkpoint = original / "checkpoints/step-1"
    control = PreloadControl(
        backend="full_preload",
        sampler_version=5,
        world_size=dp,
        run_sha256=fixture._sha(original / "run.json"),
        checkpoint_sha256=checkpoint_sha256(checkpoint),
        source_sha256=fixture._sha(cfg.streams[0].local),
        assets_sha256=digest([fixture._sha(path) for path in cfg.asset_files[0]]),
        admitted_records=len(plan.streams[0].admitted),
        excluded_records=sum(plan.streams[0].exclusions.values()),
        trace_sha256=old.trace,
    )
    return asdict(control), (first, second, third), prefix, getattr(old, "swapped", None)


def _origin(root, pin):
    original = root / "original"
    return dict(
        control=PreloadControl(**pin), source_attempt=original, source_checkpoint=original / "checkpoints/step-1"
    )


def _control(stack, root, *, local=1, shuffle=False, repeat=None, records=None):
    cfg = _config(root, shuffle=shuffle, repeat=repeat, records=records)
    pin, updates, prefix, _ = _record(stack, root, cfg, local)
    return _origin(root, pin), cfg, updates, prefix


@pytest.mark.parametrize("local,shuffle,repeat", [(1, False, None), (1, True, 1.5), (2, False, 1.5), (2, True, 0.9)])
def test_v5_full_trace_and_two_native_restarts(tmp_path, local, shuffle, repeat):
    with ExitStack() as stack:
        origin, cfg, updates, _ = _control(stack, tmp_path, local=local, shuffle=shuffle, repeat=repeat)
        _verify_restarts(tmp_path, origin, cfg, updates, local)


def _tail_config(root, rows, repeat, *, remaining=1):
    # Two full updates followed by a partial update. Repetition
    # crosses a pass boundary, while choose leaves one undrawn record.
    selected = 2 * rows + remaining
    count = 3 * rows // 2 if repeat else selected + 1
    quota = {"repeat": 1.5} if repeat else {"choose": selected}
    source = stream(
        root, [chr(97 + i) * 897 for i in range(count)], name="train", pack_strategy="no_pack", **quota,
    )
    return config(
        source.config, global_batch_size=rows, steps=None, seed=37, shuffle=True, stream_loss_ids=(source.sid,),
        mode="strict", budget_policy="cumulative",
    )


@pytest.mark.parametrize("local", [2, 4])
@pytest.mark.parametrize("repeat", [False, True], ids=["choose", "repeat"])
def test_v5_single_real_tail_and_two_native_restarts(tmp_path, local, repeat):
    cfg = _tail_config(tmp_path, local, repeat)
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local, padding_rows=local - 1)
    first, second, last = updates
    assert [u["denominator"] for u in updates] == [896 * local, 896 * local, 896]
    assert len(first["spans_0"]) == len(second["spans_0"]) == local
    ((epoch, ((index, start, stop),)),) = last["spans_0"]
    assert (epoch, start, stop) == (int(repeat), 0, 897)
    assert last["input_0"][:896].eq(97 + index).all() and last["input_0"][896:].eq(cfg.pad_id).all()
    assert last["target_0"][:896].eq(97 + index).all() and last["target_0"][896:].eq(-100).all()
    assert last["stream_0"][:896].eq(0).all() and last["stream_0"][896:].eq(-1).all()
    assert torch.equal(last["positions_0"], torch.arange(896).repeat(local))

    # Independently differentiate the real row alone. Mapping a dummy's
    # -100 to a vocabulary ID would otherwise break both sides identically.
    weight = second["weight"].clone().requires_grad_()
    token = torch.full((896,), (97 + index) % 16)
    loss = torch.nn.functional.cross_entropy(torch.nn.functional.embedding(token, weight), token)
    torch.testing.assert_close(last["loss_0"], loss.detach())
    torch.testing.assert_close(last["grad"], torch.autograd.grad(loss, weight)[0])
    _verify_restarts(tmp_path, _origin(tmp_path, pin), cfg, updates, local, swapped=prefix)


def test_v5_single_real_tail_rejects_changed_budget_padding_and_trace(tmp_path):
    cfg = _tail_config(tmp_path, 4, False)
    with ExitStack() as stack, patch.object(fixture, "append_batch", wraps=append_batch) as trace:
        pin, _, prefix, _ = _record(stack, tmp_path, cfg, local=4, padding_rows=3)
    origin = _origin(tmp_path, pin)
    assert trace.call_count == 3
    kwargs = trace.call_args.kwargs.copy()
    assert kwargs.pop("tail_pad_id") == cfg.pad_id
    with pytest.raises(MigrationError):
        append_batch(prefix, **kwargs)
    batch = kwargs["batch"]
    for field in ("input", "positions", "labels", "padding_mask"):
        tensor = getattr(batch, field).clone()
        tensor[-1] = False if field == "padding_mask" else tensor[-1] + 1
        with pytest.raises(MigrationError):
            append_batch(prefix, rows=kwargs["rows"], batch=replace(batch, **{field: tensor}), tail_pad_id=cfg.pad_id)
    ids = batch.model_kwargs["loss_kwargs"]["stream_ids"].clone()
    ids[-1] = 0
    wrong_owner = replace(batch, model_kwargs={"loss_kwargs": {"stream_ids": ids}})
    with pytest.raises(MigrationError):
        append_batch(prefix, rows=kwargs["rows"], batch=wrong_owner, tail_pad_id=cfg.pad_id)
    with pytest.raises(MigrationError, match="padded tail"):
        prepare_replay(**origin, cfg=replace(cfg, budget_policy="exact"))
    with pytest.raises(MigrationError):
        prepare_replay(**origin, cfg=replace(cfg, pad_id=1))
    changed = _changed_manifest(origin, tmp_path / "wrong-padding", padding_rows=2)
    with pytest.raises(MigrationError, match="padded tail"):
        prepare_replay(**changed, cfg=cfg)


@pytest.mark.parametrize("local,shuffle,repeat,records", [(1, True, None, 11), (2, False, 0.5, 11), (1, True, 0.83, 7)])
def test_v5_partial_first_pass_and_two_native_restarts(tmp_path, local, shuffle, repeat, records):
    with ExitStack() as stack:
        origin, cfg, updates, prefix = _control(
            stack, tmp_path, local=local, shuffle=shuffle, repeat=repeat, records=records,
        )
        control = origin["control"]
        assert control.admitted_records == records > 6
        cfg = replace(cfg, window=2)
        with pytest.raises(MigrationError, match="through update 3"):
            prepare_replay(**(origin | {"control": replace(control, trace_sha256=prefix)}), cfg=cfg)
        _verify_restarts(tmp_path, origin, cfg, updates, local)


def _masked_config(root, *, packed_lengths=None, gas=1):
    from tests.test_stream_loss_weighted import _ROOT, _VOCAB
    from titaninfra.config import MessageMaskConfig, StreamConfig
    from titaninfra.config._grain_inputs import GrainInputs
    from titaninfra.data.grain_processors import processor_for, tokenizer_assets

    path = root / "chat.jsonl"
    lengths = packed_lengths if packed_lengths is not None else (897,) * (3 * gas + 1)
    source = StreamConfig(
        stream_id="train", local=str(path), data_type="messages", tokenizer_name="qwen3", family="qwen3",
        pack_strategy="full_sample" if packed_lengths is not None else "no_pack",
        choose=len(lengths) - 1, message_mask=MessageMaskConfig(type_overrides={"thinking": 1.0}),
    )
    inputs = GrainInputs(source.family)
    assets, tokenizer = tokenizer_assets(inputs, _ROOT)

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    # Derive the original documents independently of both encoders. Apply
    # the one-token shift after concatenating each oracle row.
    gold = []
    with path.open("w") as handle:
        for i, length in enumerate(lengths):
            answer = "done" + " yes" * i
            reply = encode("<think>") + encode("\nwhy\n") + encode(f"</think>\n\n{answer}<|im_end|>\n")
            template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
            question = "hello" + " x" * (length - len(reply) - len(encode(template.format("hello"))))
            prompt = encode(template.format(question))
            assert len(prompt) + len(reply) == length
            gold.append((prompt + reply, [-100] * len(prompt) + reply))
            row = dict(id=f"row-{i}", messages=[
                dict(role="user", content=question),
                dict(role="assistant", blocks=[dict(type="thinking", text="why"), dict(type="text", text=answer)]),
            ])
            handle.write(json.dumps(row) + "\n")
    cfg = config(
        source, global_batch_size=gas, steps=None, seed=37, weighted=True, stream_loss_ids=(source.stream_id,),
        asset_files=[assets], processors=[processor_for(source, inputs, _ROOT)], label_vocab_size=_VOCAB,
    )
    return cfg, gold


def test_v5_masked_sft_binary_ce_and_two_native_restarts(tmp_path, mtp_mesh):
    cfg, gold = _masked_config(tmp_path)
    observed = []
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local=1, observed=observed)
    assert pin["admitted_records"] == 4
    origin = _origin(tmp_path, pin)
    for actual, (inputs, labels) in zip(updates, gold[:3], strict=True):
        assert actual["input_0"].tolist() == inputs[:-1]
        assert actual["target_0"].tolist() == labels[1:]
        assert actual["denominator"] == sum(t != -100 for t in labels[1:])
    assert len({u["denominator"] for u in updates}) == 3
    assert any(p.endswith("chat_template.jinja") for p in cfg.asset_files[0])
    with pytest.raises(MigrationError, match="template assets"):
        prepare_replay(**origin, cfg=replace(cfg, asset_files=[cfg.asset_files[0][:1]]))
    with pytest.raises(MigrationError, match="original tokenizer"):
        prepare_replay(**origin, cfg=replace(cfg, weighted=False))

    # Only the last step differs. A shifted mask keeps the same valid-token
    # count but must not authorize an identical next batch or state.
    (span,), batch = observed[-1]
    occ = span.occurrence
    rows = ((occ.stream_id, occ.epoch, ((occ.index, span.start, span.stop),)),)
    with pytest.raises(MigrationError, match="masked"):
        append_batch(prefix, rows=rows, batch=batch)
    weights = batch.labels.ne(-100).float()
    for bad in (weights * 0.5, weights.roll(1)):
        kwargs = dict(batch.model_kwargs["loss_kwargs"], loss_weights=bad)
        with pytest.raises(MigrationError, match="binary CE"):
            append_batch(prefix, rows=rows, batch=replace(batch, model_kwargs={"loss_kwargs": kwargs}), masked=True)
    moved = replace(batch, labels=batch.labels.roll(1))
    wrong = append_batch(prefix, rows=rows, batch=moved, masked=True)
    with pytest.raises(MigrationError, match="through update 3"):
        prepare_replay(**_origin(tmp_path, pin | {"trace_sha256": wrong}), cfg=cfg)
    _verify_restarts(tmp_path, origin, cfg, updates, local=1, swapped=wrong)


def _swap_last_masked_pair(prefix, observed):
    # Exchanging two physical batches preserves the update denominator.
    for spans, batch in reversed(observed[-2:]):
        occ = spans[0].occurrence
        rows = ((occ.stream_id, occ.epoch, tuple((s.occurrence.index, s.start, s.stop) for s in spans)),)
        prefix = append_batch(prefix, rows=rows, batch=batch, masked=True)
    return prefix


def test_v5_masked_no_pack_accumulation_and_two_native_restarts(tmp_path, mtp_mesh):
    from titaninfra.data.grain_loader import GrainLoader

    cfg, gold = _masked_config(tmp_path, gas=2)
    observed = []
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local=1, observed=observed)
    assert pin["admitted_records"] == 7 and len(observed) == 6
    origin = _origin(tmp_path, pin)
    for step, actual in enumerate(updates):
        counts = []
        for slot in range(2):
            index = 2 * step + slot
            inputs, labels = gold[index]
            assert actual[f"occurrence_{slot}"] == (0, index, index)
            assert actual[f"input_{slot}"].tolist() == inputs[:-1]
            assert actual[f"target_{slot}"].tolist() == labels[1:]
            counts.append(sum(t != -100 for t in labels[1:]))
        assert counts[0] != counts[1] and actual["denominator"] == sum(counts)

    wrong = _swap_last_masked_pair(prefix, observed)
    with pytest.raises(MigrationError, match="through update 3"):
        prepare_replay(**_origin(tmp_path, pin | {"trace_sha256": wrong}), cfg=cfg)

    # A bad global denominator leaves both microbatch tensors intact.
    prepare = GrainLoader.prepare_step

    def bad_total(loader, **kwargs):
        unit = prepare(loader, **kwargs)
        if unit is not None and unit.step == 2:
            return replace(unit, global_loss_tokens=unit.global_loss_tokens + 1)
        return unit

    with patch.object(GrainLoader, "prepare_step", bad_total), pytest.raises(MigrationError, match="SFT update totals"):
        prepare_replay(**origin, cfg=cfg)
    _verify_restarts(tmp_path, origin, cfg, updates, local=1, swapped=wrong)


def test_v5_masked_full_sample_sft_boundaries_and_two_native_restarts(tmp_path, mtp_mesh):
    from titaninfra.config import ResolutionPolicy

    # Two, one and three conversations respectively. A seventh short
    # document is admitted but outside the original choose=6 quota.
    lengths = (448, 449, 897, 252, 313, 332, 129)
    cfg, gold = _masked_config(tmp_path, packed_lengths=lengths)
    observed = []
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local=1, observed=observed)
    assert pin["admitted_records"] == 7 and not pin["excluded_records"]
    origin = _origin(tmp_path, pin)
    for actual, indices in zip(updates, (range(2), range(2, 3), range(3, 6)), strict=True):
        spans = tuple((i, 0, lengths[i]) for i in indices)
        ids = [token for i in indices for token in gold[i][0]]
        targets = [label for i in indices for label in gold[i][1]][1:]
        positions = [pos for i in indices for pos in range(lengths[i])][:-1]
        assert actual["spans_0"] == ((0, spans),)
        assert actual["input_0"].tolist() == ids[:-1]
        assert actual["target_0"].tolist() == targets
        assert actual["positions_0"].tolist() == positions
        assert actual["denominator"] == sum(t != -100 for t in targets)
    assert len({u["denominator"] for u in updates}) == 3

    _, batch = observed[-1]
    coordinates = updates[-1]["spans_0"][0][1]
    rows = (("train", 0, coordinates),)
    with pytest.raises(MigrationError, match="boundary"):
        append_batch(prefix, rows=rows, batch=replace(batch, positions=torch.arange(896)), masked=True)
    # Move one real label to the first prompt token of document two.
    # Both the denominator and the packed length remain unchanged.
    labels = batch.labels.clone()
    boundary = lengths[3] - 1
    assert labels[boundary] == -100 and labels[boundary - 1] != -100
    labels[boundary] = labels[boundary - 1]
    labels[boundary - 1] = -100
    with pytest.raises(MigrationError, match="boundary"):
        append_batch(prefix, rows=rows, batch=replace(batch, labels=labels), masked=True)
    # Keep both the tensors and all span lengths intact while changing
    # the physical source indices on the last update only.
    reversed_ids = tuple(
        (i, start, stop) for (i, _, _), (_, start, stop) in zip(reversed(coordinates), coordinates, strict=True)
    )
    wrong = append_batch(prefix, rows=(("train", 0, reversed_ids),), batch=batch, masked=True)
    with pytest.raises(MigrationError, match="through update 3"):
        prepare_replay(**_origin(tmp_path, pin | {"trace_sha256": wrong}), cfg=cfg)
    with pytest.raises(MigrationError, match="original tokenizer"):
        prepare_replay(**origin, cfg=replace(cfg, causal_rows=True))
    with pytest.raises(MigrationError, match="document-isolated"):
        prepare_replay(**_changed_manifest(origin, tmp_path / "causal", attn_mask_type="causal"), cfg=cfg)
    with pytest.raises(MigrationError, match="matching geometry"):
        prepare_replay(**_changed_manifest(origin, tmp_path / "horizon", steps=2), cfg=cfg)
    # Image admission must not widen the existing packed text contract.
    # Re-signing the recipe cannot turn its tokenizer or cursor into a vision one.
    with pytest.raises(MigrationError, match="unsupported single-rank"):
        prepare_replay(**origin, cfg=replace(cfg, budget_policy="cumulative"))
    image = cfg.streams[0].model_copy(update={"resolution_policy": ResolutionPolicy()})
    fake = _changed_manifest(origin, tmp_path / "fake-image", stream_config=image)
    with pytest.raises(MigrationError, match="image tokenizer"):
        prepare_replay(**fake, cfg=replace(cfg, streams=[image], budget_policy="cumulative"))
    _verify_restarts(tmp_path, origin, cfg, updates, local=1, swapped=wrong)


@pytest.mark.parametrize("reordered", [False, True], ids=["two-restarts", "reordered-last-update"])
def test_v5_masked_full_sample_accumulation_requires_physical_order(tmp_path, mtp_mesh, reordered):
    # Every update has two full rows, one with a single conversation and
    # one with two shorter conversations. Only the last pair can change.
    lengths = (897, 448, 449) * 2 + ((448, 449, 897) if reordered else (897, 448, 449)) + (129,)
    cfg, gold = _masked_config(tmp_path, packed_lengths=lengths, gas=2)
    observed = []
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local=1, observed=observed)
    origin = _origin(tmp_path, pin)
    assert pin["admitted_records"] == 10 and not pin["excluded_records"] and len(observed) == 6
    assert [s.occurrence.index for spans, _ in observed for s in spans] == list(range(9))
    with ExitStack() as stack:
        loader = fixture._fresh(stack, cfg)
        for step, expected in enumerate(updates):
            unit = loader.prepare_step()
            assert unit.gas == 2 and unit.global_trajectories == 3
            targets = [y for _, labels in gold[3 * step : 3 * step + 3] for y in labels]
            assert unit.global_loss_tokens == expected["denominator"] == sum(y != -100 for y in targets)
            original = observed[2 * step : 2 * step + 2]
            assert [ref.spans for ref in loader.planner.refs] == [spans for spans, _ in original]
            iterator = iter(loader)
            for slot in range(2):
                source = 1 - slot if reordered and step == 2 else slot
                spans, batch = original[source]
                indices = [s.occurrence.index for s in spans]
                assert batch.input.tolist() == [x for i in indices for x in gold[i][0]][:-1]
                assert batch.labels.tolist() == [y for i in indices for y in gold[i][1]][1:]
                current = next(iterator)
                for key in ("input", "labels", "positions", "padding_mask", "loss_token_counts"):
                    assert torch.equal(getattr(current, key), getattr(batch, key))
            loader.commit(step)
    wrong = _swap_last_masked_pair(prefix, observed)
    assert wrong != pin["trace_sha256"]
    if reordered:
        with pytest.raises(MigrationError, match="packed SFT microbatch order"):
            prepare_replay(**origin, cfg=cfg)
    else:
        with pytest.raises(MigrationError, match="through update 3"):
            prepare_replay(**_origin(tmp_path, pin | {"trace_sha256": wrong}), cfg=cfg)
        _verify_restarts(tmp_path, origin, cfg, updates, local=1, swapped=wrong)


def test_v5_masked_packed_replay_checks_committed_accumulation(tmp_path, mtp_mesh):
    cfg, _ = _masked_config(tmp_path, packed_lengths=(897, 448, 449) * 3 + (129,), gas=2)
    with ExitStack() as stack:
        pin, *_ = _record(stack, tmp_path, cfg, local=1)
    origin = _origin(tmp_path, pin)
    destination = tmp_path / "different_layout"
    with ExitStack() as stack:
        prepared = prepare_replay(**origin, cfg=cfg)
        native = fixture._trainer(stack, destination, prepared, finite=True)
        fixture._advance(native)
        # Same logical rows and denominator, but a single local batch
        # instead of two microbatches. Seal this history before verifying.
        events = destination / "events-1"
        event = json.loads(events.read_text())
        assert event["gas"] == 2 and "record_losses" not in event
        event["gas"] = 1
        assert grain.logical(event) == event["logical"]
        events.write_text(json.dumps(event) + "\n")
        assert native.transaction.save(1)
        fixture._archive(destination, native, prepared, "streaming")
        probe = fixture._fresh(stack, prepared)
        initial = probe.state_dict()
        with pytest.raises(MigrationError, match="single-rank batch layout"):
            verify_migration(
                **origin, loader=probe, grain_attempt=destination,
                grain_checkpoint=destination / "checkpoints/step-1",
            )
        assert probe.state_dict() == initial


@pytest.mark.parametrize("repeat", [None, 1.5])
def test_v5_full_sample_preserves_rows_and_quota_across_two_native_restarts(tmp_path, repeat):
    cfg = _packed_config(tmp_path, repeat=repeat)
    with ExitStack() as stack:
        pin, updates, prefix, _ = _record(stack, tmp_path, cfg, local=1)
        origin = _origin(tmp_path, pin)
        control = origin["control"]
        assert control.admitted_records == (13 if repeat is None else 8)
        assert updates[0]["spans_0"] == ((0, ((0, 0, 448), (1, 0, 449))),)
        assert updates[1]["spans_1"] == ((0, ((5, 0, 252), (6, 0, 313), (7, 0, 332))),)
        first = 8 if repeat is None else 0
        assert updates[2]["spans_0"] == ((int(repeat is not None), ((first, 0, 448), (first + 1, 0, 449))),)
        with pytest.raises(MigrationError, match="through update 3"):
            prepare_replay(**(origin | {"control": replace(control, trace_sha256=prefix)}), cfg=cfg)
        # Same twelve selected documents and all six row boundaries.
        # Replacing the archived quota still invalidates the DCP identity.
        changed = cfg.streams[0].model_copy(update={"choose": None, "repeat": 0.9 if repeat is None else 1.49})
        other = _changed_manifest(origin, tmp_path / "changed", stream_config=changed)
        with pytest.raises(MigrationError, match="v5 finite plan"):
            prepare_replay(**other, cfg=replace(cfg, streams=[changed]))
        _verify_restarts(tmp_path, origin, cfg, updates, local=1)


def test_v5_full_sample_cross_pass_requires_each_span_epoch_and_two_native_restarts(tmp_path):
    # Six rows of three indistinguishable documents. Epoch boundaries
    # fall after the first and second spans in rows 2 and 4 respectively.
    source = stream(tmp_path, ["a" * 299] * 7, name="train", pack_strategy="full_sample", repeat=2.5)
    cfg = config(
        source.config, global_batch_size=2, steps=None, seed=37, shuffle=False, stream_loss_ids=(source.sid,)
    )
    observed = []
    with ExitStack() as stack:
        pin, updates, _, _ = _record(stack, tmp_path, cfg, local=1, observed=observed)
    epochs = []
    for spans, _ in observed:
        passes = tuple(s.occurrence.epoch for s in spans)
        epochs.append(passes[0] if len(set(passes)) == 1 else passes)
    assert epochs == [0, 0, (0, 1, 1), 1, (1, 1, 2), 2]

    def trace(values):
        receipt = ""
        for (spans, batch), epoch in zip(observed, values, strict=True):
            coordinates = tuple((s.occurrence.index, s.start, s.stop) for s in spans)
            receipt = append_batch(receipt, rows=(("train", epoch, coordinates),), batch=batch)
        return receipt

    assert trace([0, 0, 0, 1, 1, 2]) == pin["trace_sha256"]
    for invalid in ((0, 1), (0, 0, 0), (0, 1, 0), (0, 2, 2), (0, 1, True), (-1, 0, 0)):
        with pytest.raises(MigrationError, match="cross-pass span epochs"):
            trace([0, 0, invalid, *epochs[3:]])
    # Both altered spans have unchanged physical records and model inputs.
    # The first epoch in each row still matches the old trace.
    for wrong in (pin["trace_sha256"], trace([0, 0, (0, 0, 1), *epochs[3:]]), trace([*epochs[:4], 1, 2])):
        with pytest.raises(MigrationError, match="v5 row crosses passes"):
            prepare_replay(**_origin(tmp_path, pin | {"trace_sha256": wrong}), cfg=cfg)
    origin = _origin(tmp_path, pin | {"trace_sha256": trace(epochs)})
    _verify_restarts(tmp_path, origin, cfg, updates, local=1, swapped=pin["trace_sha256"])


def _check_tail_progress(native, step, local, unit, remaining):
    target = local * 896
    total = (2 * local + remaining) * 896
    rows = remaining if step == 3 else local
    tokens = rows * 896
    assert unit.gas == 1 and unit.physical_slots == target and not unit.in_row_padding
    assert unit.dummy_slots == target - tokens and len(unit.row_hashes) == rows
    assert unit.global_input_tokens == unit.global_loss_tokens == tokens
    assert unit.rank_inputs == unit.rank_losses == (tokens,)
    assert unit.per_stream == {"train": (tokens, tokens, 0)}

    data = json.loads(native.dataloader.state_dict()["data_plan"])
    planner = data["planner"]
    assert data["steps"] == 3 and data["mode"] == "strict" and data["budget_policy"] == "cumulative"
    assert data["finite_budget"] == [total, 896] and "record_batch_size" not in data
    assert planner["full_row_tail"] is True and planner["target"] == target
    committed = min(step * target, total)
    offset = committed // 896
    assert planner["cursor"] == dict(step=step, epoch=0, offset=offset, last_row_id=offset - 1)
    assert planner["trained"] == {"train": [committed, committed, 0]}
    assert data["occurrences"]["train"]["trained"] == offset
    if step == 3:
        counts = data["terminal"]["totals"]
        assert counts["selected"] == counts["trained"] == [total, total, 0]
        assert counts["dropped"] == [0, 0, 0] and not data["terminal"]["rows"]
    else:
        assert data["terminal"] is None


def _one_wave(expected, weight):
    """Compare both original reductions and the new one at their exact physical widths."""
    def loss(slot):
        inputs = merged[f"input_{slot}"]
        labels = merged[f"target_{slot}"]
        logits = torch.nn.functional.embedding(inputs % 16, weight)
        targets = torch.where(labels.eq(-100), labels, labels % 16)
        return torch.nn.functional.cross_entropy(logits, targets, reduction="sum") / merged["denominator"]

    merged = expected.copy()
    for slot in (0, 1):
        assert torch.equal(merged.pop(f"loss_{slot}"), loss(slot))
    merged["spans_0"] += merged.pop("spans_1")
    for key in ("input", "target", "positions", "stream"):
        merged[f"{key}_0"] = torch.cat((merged[f"{key}_0"], merged.pop(f"{key}_1")))
    merged["loss_0"] = loss(0)
    return merged


def _verify_restarts(tmp_path, origin, cfg, updates, local, *, swapped=None, remaining=1):
    with ExitStack() as stack:
        control = origin["control"]
        original = origin["source_attempt"]
        assert "steps" not in json.loads((original / "resolved_config.json").read_text())["train"]
        prepared = prepare_replay(**origin, cfg=cfg)
        assert prepared.streams == cfg.streams and prepared.steps is None
        placement = cfg.streams[0].pack_strategy.value == "full_sample" and not cfg.weighted
        trace = control.trace_sha256 if placement else None
        assert not prepared.preload_v2 and prepared.packed_trace == trace and prepared.saved_mix_unit is None

        restored = fixture._trainer(stack, original, cfg, old=True, finite=True, local=local, attempt=2)
        assert restored.engine.checkpointer.load(step=1)
        assert restored.engine.ntokens_seen == 896 * cfg.global_batch_size
        destination = tmp_path / "native"
        native = fixture._trainer(stack, destination, prepared, local=local, finite=True)
        assert native.dataloader.planner.auto and native.dataloader.main_steps == 3
        padded = restored.dataloader.quota_plan.padding_rows
        if padded:
            assert restored.train.grain_budget_policy == "exact"
            assert native.train.grain_budget_policy == prepared.budget_policy == "cumulative"
            assert "steps" not in native.train.model_fields_set
        selected = native.dataloader.planner.selection["train"]
        assert tuple(doc.occurrence for doc in selected) == restored.dataloader.quota_plan.streams[0].selected
        assert selected[-1].occurrence.epoch == (len(selected) - 1) // control.admitted_records
        for step, expected in enumerate(updates, 1):
            if padded and "spans_1" in expected:
                expected = _one_wave(expected, native.engine.model_parts[0].weight.detach())
            if step > 1:
                torch.testing.assert_close(fixture._advance(restored), expected, rtol=0, atol=0)
            unit = native.dataloader.prepare_step() if padded else None
            actual = fixture._advance(native)
            if padded:
                assert unit is not None
                _check_tail_progress(native, step, local, unit, remaining)
            if native.masked:
                # Old fused sum and explicit weighted reductions can round
                # differently. Every saved leaf, gradient and update stays exact.
                expected = expected.copy()
                for slot in range(cfg.global_batch_size):
                    key = f"loss_{slot}"
                    torch.testing.assert_close(actual.pop(key), expected.pop(key))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert native.engine.ntokens_seen == step * 896 * cfg.global_batch_size
            assert actual["grad"].abs().sum() > 0 and actual["delta"].abs().sum() > 0
            if step == 3:
                break
            saved = native.dataloader.state_dict()
            assert native.transaction.save(step)
            next_digest = grain.peek(native)
            if step == 1:
                fixture._archive(destination, native, prepared, "streaming")
                probe = fixture._fresh(stack, prepared, local)
                initial = probe.state_dict()
                target = dict(grain_attempt=destination, grain_checkpoint=destination / "checkpoints/step-1", loader=probe)
                if swapped is not None:
                    wrong = replace(control, trace_sha256=swapped)
                    reason = "packed replay does not match" if trace else "through update 3"
                    with pytest.raises(MigrationError, match=reason):
                        verify_migration(**(origin | {"control": wrong}), **target)
                    assert probe.state_dict() == initial
                proof = verify_migration(**origin, **target)
                assert proof.next_digest == next_digest and probe.state_dict() == initial
            native = fixture._trainer(stack, destination, cfg, local=local, finite=True, attempt=step + 1)
            assert native.dataloader.packed_trace == trace
            assert native.dataloader.state_dict() == saved and grain.peek(native) == next_digest
        assert native.dataloader.prepare_step() is None
        assert fixture._sha(original / "run.json") == control.run_sha256
        assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256


def _dp2_controls(rank, root, cases, padding_rows=0):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90),
    )
    try:
        for name, (cfg, local) in cases.items():
            directory = root / name
            with ExitStack() as stack:
                result = _record(stack, directory, cfg, local, dp=2, rank=rank, padding_rows=padding_rows)
                if rank == 0:
                    torch.save(result, directory / "expected.pt")
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_two_batch_tail(origin, updates, remaining):
    # Same physical order for one DP2 wave and two DP1 waves. Empty
    # batches count as physical work, never as source occurrences.
    dp = origin["control"].world_size
    gas = 2 // dp
    state = dict(
        dataloader=dict(token_loader_version=0, world_size=0, yielded=0),
        train_state=dict(step=0, ntokens_seen=0), lr_scheduler=dict(last_epoch=0),
    )
    dcp.load(state, checkpoint_id=origin["source_checkpoint"], no_dist=True)
    quota = json.loads((origin["source_attempt"] / "run.json").read_text())["preload_quota"]
    assert quota["padding_rows"] == 4 - remaining
    assert state["dataloader"] == dict(
        token_loader_version=5, world_size=dp, yielded=(gas, 2, gas, 896, (), quota["digest"], 3)
    )
    assert state["train_state"] == dict(step=1, ntokens_seen=896 * 2 * gas)
    assert state["lr_scheduler"]["last_epoch"] == 1
    indices = []
    for update, count in zip(updates, (4, 4, remaining), strict=True):
        assert update["denominator"] == 896 * count
        for slot, real in enumerate((min(count, 2), max(0, count - 2))):
            spans = update[f"spans_{slot}"]
            assert len(spans) == real
            for epoch, ((index, start, stop),) in spans:
                assert (epoch, start, stop) == (0, 0, 897)
                indices.append(index)
            assert torch.equal(update[f"positions_{slot}"], torch.arange(896).repeat(2))
            assert update[f"target_{slot}"][real * 896:].eq(-100).all()
            assert update[f"stream_{slot}"][real * 896:].eq(-1).all()
            if not real:
                assert update[f"loss_{slot}"] == 0
    assert len(indices) == len(set(indices)) == 8 + remaining


@pytest.mark.parametrize("selected", [11, 9])
def test_v5_dp2_tail_to_one_wave_and_two_native_restarts(tmp_path, selected):
    remaining = selected - 8
    root = tmp_path / "tail"
    root.mkdir()
    cfg = _tail_config(root, 4, False, remaining=remaining)
    torch.multiprocessing.spawn(_dp2_controls, args=(tmp_path, {"tail": (cfg, 2)}, 4 - remaining), nprocs=2)
    pin, updates, prefix, swapped = torch.load(root / "expected.pt", weights_only=True)
    origin = _origin(root, pin)
    control = origin["control"]
    assert control.world_size == 2 and swapped and swapped != control.trace_sha256
    _check_two_batch_tail(origin, updates, remaining)
    for trace in (prefix, swapped):
        with pytest.raises(MigrationError, match="through update 3"):
            prepare_replay(**(origin | {"control": replace(control, trace_sha256=trace)}), cfg=cfg)
    # The same physical trace could be produced at DP1 with two waves.
    # The FULL cursor must still identify the actual historical mesh.
    with pytest.raises(MigrationError, match="committed training progress"):
        prepare_replay(**(origin | {"control": replace(control, world_size=1)}), cfg=cfg)
    _verify_restarts(root, origin, cfg, updates, 4, swapped=swapped, remaining=remaining)


def test_v5_two_waves_bind_empty_batch_and_two_native_restarts(tmp_path):
    cfg = _tail_config(tmp_path, 4, False)
    with ExitStack() as stack, patch.object(fixture, "append_batch", wraps=append_batch) as trace:
        pin, updates, _, _ = _record(stack, tmp_path, cfg, local=2, padding_rows=3)
    origin = _origin(tmp_path, pin)
    _check_two_batch_tail(origin, updates, 1)
    assert trace.call_count == 6
    before_empty, = trace.call_args.args
    kwargs = trace.call_args.kwargs.copy()
    empty = kwargs.pop("batch")
    assert kwargs["rows"] == () and kwargs["tail_pad_id"] == cfg.pad_id and kwargs["tail_row_width"] == 896
    assert empty.input.eq(cfg.pad_id).all() and empty.padding_mask.all()
    assert not int(empty.loss_token_counts) and not int(empty.routing_token_counts.sum())
    # A repinned single-wave recipe must not reinterpret the v5 GAS=2 cursor.
    changed = _changed_manifest(origin, tmp_path / "wrong-geometry", local_batch_size=4)
    with pytest.raises(MigrationError, match="committed training progress"):
        prepare_replay(**changed, cfg=cfg)
    # Stop after every real record but before the empty batch. This trace
    # has the right quota and all labels, yet omits a physical delivery.
    partial = replace(origin["control"], trace_sha256=before_empty)
    with pytest.raises(MigrationError, match="through update 3"):
        prepare_replay(**(origin | {"control": partial}), cfg=cfg)
    with pytest.raises(MigrationError):
        append_batch(before_empty, rows=(), batch=empty, tail_pad_id=cfg.pad_id)
    for field in ("input", "positions", "labels", "padding_mask", "loss_token_counts", "routing_token_counts"):
        value = getattr(empty, field).clone()
        value.view(-1)[0] = False if field == "padding_mask" else value.view(-1)[0] + 1
        with pytest.raises(MigrationError):
            append_batch(before_empty, batch=replace(empty, **{field: value}), **kwargs)
    ids = empty.model_kwargs["loss_kwargs"]["stream_ids"].clone()
    ids[0] = 0
    with pytest.raises(MigrationError):
        append_batch(before_empty, batch=replace(empty, model_kwargs={"loss_kwargs": {"stream_ids": ids}}), **kwargs)
    _verify_restarts(tmp_path, origin, cfg, updates, 4, swapped=before_empty)


def test_v5_dp2_rank_order_global_quota_and_two_native_restarts(tmp_path):
    # Same four rows per update, first with two accumulation slots per rank,
    # then with two rows collated together per rank and a partial second pass.
    cases = {}
    for name, local, repeat, records in (
        ("choose", 1, None, 12), ("repeat", 2, 1.5, 8), ("partial", 2, 0.75, 16)
    ):
        root = tmp_path / name
        root.mkdir()
        cases[name] = (_config(root, shuffle=True, repeat=repeat, rows=4, records=records), local)
    packed = tmp_path / "packed"
    packed.mkdir()
    cases["packed"] = (_packed_config(packed, repeat=1.5), 1)
    torch.multiprocessing.spawn(_dp2_controls, args=(tmp_path, cases), nprocs=2)
    for name, (cfg, local) in cases.items():
        root = tmp_path / name
        pin, updates, prefix, swapped = torch.load(root / "expected.pt", weights_only=True)
        origin = _origin(root, pin)
        control = origin["control"]
        assert control.world_size == 2 and swapped and swapped != control.trace_sha256
        # Each span and tensor is genuine in the reversed final rank pair.
        # A correct prefix or quota digest alone cannot validate that order.
        for trace in (prefix, swapped):
            wrong = replace(control, trace_sha256=trace)
            with pytest.raises(MigrationError, match="through update 3"):
                prepare_replay(**(origin | {"control": wrong}), cfg=cfg)
        with pytest.raises(MigrationError, match="committed training progress"):
            prepare_replay(**(origin | {"control": replace(control, world_size=1)}), cfg=cfg)
        with pytest.raises(MigrationError, match="source geometry"):
            prepare_replay(**(origin | {"control": replace(control, world_size=4)}), cfg=cfg)
        _verify_restarts(root, origin, cfg, updates, local, swapped=swapped)


def _changed_manifest(origin, path, *, stream_config=None, attn_mask_type=None, local_batch_size=None, **changes):
    original = origin["source_attempt"]
    payload = json.loads((original / "resolved_config.json").read_text())
    run = json.loads((original / "run.json").read_text())
    if stream_config is not None:
        payload["streams"] = [stream_config.model_dump(mode="json")]
    if attn_mask_type is not None:
        payload["model"]["attn_mask_type"] = attn_mask_type
    if local_batch_size is not None:
        payload["train"]["local_batch_size"] = local_batch_size
    if stream_config is not None or attn_mask_type is not None or local_batch_size is not None:
        del payload["sha256"]
        checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        payload["sha256"] = run["resolved_config_sha256"] = checksum
    run["preload_quota"].update(changes)
    path.mkdir()
    (path / "resolved_config.json").write_text(json.dumps(payload))
    (path / "run.json").write_text(json.dumps(run))
    pin = replace(origin["control"], run_sha256=fixture._sha(path / "run.json"))
    return origin | dict(control=pin, source_attempt=path)


def test_v5_partial_reuses_selected_probes_and_only_reads_bounded_missing_windows(tmp_path, monkeypatch):
    from titaninfra.data.grain_workers import RemoteStream

    with ExitStack() as stack:
        origin, cfg, _, _ = _control(stack, tmp_path, records=11, shuffle=True)
        cfg = replace(cfg, window=2, shared_metadata_dir=str(tmp_path / "admission"))
        # On a warm start Grain reads only the six selected descriptors from the shared transcript.
        warm = fixture._fresh(stack, cfg)
        selected = warm.planner.selection["train"]
        assert len(selected) == 6
        requests = []
        probe = RemoteStream.probe

        def observe(self, req, size, **kwargs):
            requests.append(req)
            return probe(self, req, size, **kwargs)

        monkeypatch.setattr(RemoteStream, "probe", observe)
        prepare_replay(**origin, cfg=cfg)
        assert [tuple(o.ordinal for o in req) for req in requests] == [(6, 7), (8, 9), (10,)]
        indices = [doc.occurrence.index for doc in selected] + [o.index for req in requests for o in req]
        assert sorted(indices) == list(range(11))


def test_v5_partial_binds_undrawn_content_and_quota_even_when_every_batch_matches(tmp_path, monkeypatch):
    with ExitStack() as stack:
        origin, cfg, _, _ = _control(stack, tmp_path, records=11)
        # Both choose=6 and ceil(11 * 0.5) keep the same first six records.
        other = cfg.streams[0].model_copy(update={"choose": None, "repeat": 0.5})
        repinned = _changed_manifest(origin, tmp_path / "repeat", stream_config=other)
        with pytest.raises(MigrationError, match="v5 finite plan"):
            prepare_replay(**repinned, cfg=replace(cfg, streams=[other]))
        with pytest.raises(MigrationError, match="processor asset pin"):
            wrong = replace(origin["control"], assets_sha256="f" * 64)
            prepare_replay(**(origin | {"control": wrong}), cfg=cfg)

        # Simulate processor drift only on physical record 10. None of its
        # tokens enter the trace, but the v5 DCP binds its admission digest.
        original = fixture.Text.encode
        for replacement, reason in (([120] * 897, "v5 finite plan"), ([120] * 3, "full-width"), ([], "unfiltered")):
            def encode(self, text, *, add_bos, add_eos, tail=replacement):
                return tail if text.startswith("k") else original(self, text, add_bos=add_bos, add_eos=add_eos)

            with monkeypatch.context() as patch:
                patch.setattr(fixture.Text, "encode", encode)
                with pytest.raises(MigrationError, match=reason):
                    prepare_replay(**origin, cfg=cfg)
        assert checkpoint_sha256(origin["source_checkpoint"]) == origin["control"].checkpoint_sha256


def test_v5_replay_keeps_metadata_and_index_writes_outside_both_archives(tmp_path, monkeypatch):
    with ExitStack() as stack:
        origin, cfg, _, _ = _control(stack, tmp_path)
        # DCP shards can be archived separately from the run/config pair.
        origin = _changed_manifest(origin, tmp_path / "manifest")
        attempt, checkpoint = origin["source_attempt"], origin["source_checkpoint"]
        alias = tmp_path / "linked"
        alias.symlink_to(checkpoint, target_is_directory=True)

        def inventory():
            # The DCP digest alone would miss new directories, lock files and transcripts.
            return {
                p: fixture._sha(p) if p.is_file() else None
                for root in (attempt, checkpoint) for p in root.rglob("*")
            }

        before = inventory()
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        for field, path in (
            ("metadata_dir", attempt),
            ("shared_metadata_dir", checkpoint / "admission"),
            ("metadata_dir", alias / "pending"),
            ("index_directory", alias / "index"),
        ):
            with pytest.raises(MigrationError, match="cache overlaps the original archive"):
                prepare_replay(**origin, cfg=replace(cfg, **{field: str(path)}))
        with pytest.raises(MigrationError, match="calibration prefix"):
            prepare_replay(**origin, cfg=replace(cfg, prefix=replace(cfg, metadata_dir=str(attempt))))
        with monkeypatch.context() as env:
            env.setenv("XDG_CACHE_HOME", str(alias / "cold"))
            with pytest.raises(MigrationError, match="cache overlaps the original archive"):
                prepare_replay(**origin, cfg=cfg)

        local, shared = tmp_path / "run-cache", tmp_path / "shared"
        prepare_replay(**origin, cfg=replace(cfg, metadata_dir=str(local), shared_metadata_dir=str(shared)))
        assert list(local.glob("shared-*.jsonl")) and list(shared.glob("*.jsonl"))
        assert inventory() == before


def test_v5_rejects_changed_admission_horizon_and_finite_receipts(tmp_path):
    with ExitStack() as stack:
        origin, cfg, _, prefix = _control(stack, tmp_path)
        for field, value, reason in (
            ("mode", "legacy_weighted", "finite_records"),
            ("cursor_version_loaded", 2, "finite_records"),
            ("padding_rows", 1, "padded tail"),
            ("digest", "0" * 64, "v5 cursor quota"),
            ("steps", 4, "durable step|geometry"),
        ):
            changed = _changed_manifest(origin, tmp_path / field, **{field: value})
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(**changed, cfg=cfg)
        with pytest.raises(MigrationError, match="through update 3"):
            partial = replace(origin["control"], trace_sha256=prefix)
            prepare_replay(**(origin | {"control": partial}), cfg=cfg)
        # Repeat once and choose all have identical draws, masks, LR and weights.
        # Even a repinned manifest cannot switch the quota bound in the FULL cursor.
        changed = cfg.streams[0].model_copy(update={"choose": None, "repeat": 1.0})
        other = _changed_manifest(origin, tmp_path / "repeat", stream_config=changed)
        with pytest.raises(MigrationError, match="v5 finite plan"):
            prepare_replay(**other, cfg=replace(cfg, streams=[changed]))
        for changes in (dict(choose=4), dict(choose=None, repeat=0.5), dict(choose=None, repeat=0.83)):
            partial = cfg.streams[0].model_copy(update=changes)
            other = _changed_manifest(
                origin, tmp_path / f"partial-{partial.choose}-{partial.repeat}", stream_config=partial,
            )
            with pytest.raises(MigrationError, match="global batch geometry"):
                prepare_replay(**other, cfg=replace(cfg, streams=[partial]))
        for changes in (dict(seed=38), dict(shuffle=True), dict(steps=2), dict(mix_unit="input_tokens")):
            with pytest.raises(MigrationError):
                prepare_replay(**origin, cfg=replace(cfg, **changes))


def test_v5_rechecks_cursor_geometry_and_plan_at_handoff(tmp_path, monkeypatch):
    with ExitStack() as stack:
        origin, cfg, _, _ = _control(stack, tmp_path)
        native = tmp_path / "native"
        target = fixture._trainer(stack, native, prepare_replay(**origin, cfg=cfg), finite=True)
        fixture._advance(target)
        assert target.transaction.save(1)
        fixture._archive(native, target, cfg, "streaming")
        probe = fixture._fresh(stack, cfg)
        # A previously safe path can be redirected before load_state_dict resets the planner.
        redirected = tmp_path / "metadata"
        redirected.symlink_to(origin["source_attempt"], target_is_directory=True)
        with monkeypatch.context() as patch:
            patch.setattr(probe.cfg, "metadata_dir", str(redirected / "reset"))
            with pytest.raises(MigrationError, match="cache overlaps the original archive"):
                verify_migration(
                    **origin, grain_attempt=native, grain_checkpoint=native / "checkpoints/step-1", loader=probe,
                )
        assert not (redirected / "reset").exists()
        assert probe.index == probe.drawn == 0
        state = dict(
            dataloader=dict(token_loader_version=0, world_size=0, yielded=0),
            train_state=dict(step=0, ntokens_seen=0), lr_scheduler=dict(last_epoch=0),
        )
        dcp.load(state, checkpoint_id=origin["source_checkpoint"], no_dist=True)
        cursor = state["dataloader"]["yielded"]
        # Re-pin full copies so each malformed counter reaches the same
        # cursor check during preparation and final verification.
        full = {
            key: torch.empty(meta.size, dtype=meta.properties.dtype)
            if isinstance(meta, dcp.TensorStorageMetadata) else None
            for key, meta in dcp.FileSystemReader(origin["source_checkpoint"]).read_metadata().state_dict_metadata.items()
        }
        dcp.load(full, checkpoint_id=origin["source_checkpoint"], no_dist=True)
        for key, cast in (
            ("train_state.step", bool), ("train_state.ntokens_seen", float), ("lr_scheduler.last_epoch", float),
        ):
            value = cast(full[key])
            assert value == full[key] and type(value) is not type(full[key])
            path = tmp_path / key / "step-1"
            path.parent.mkdir()
            dcp.save({**full, key: value}, checkpoint_id=path, no_dist=True)
            altered = dict(
                source_attempt=origin["source_attempt"], source_checkpoint=path,
                control=replace(origin["control"], checkpoint_sha256=checkpoint_sha256(path)),
            )
            with pytest.raises(MigrationError, match="committed training progress"):
                prepare_replay(**altered, cfg=cfg)
            with pytest.raises(MigrationError, match="committed training progress"):
                verify_migration(
                    **altered, grain_attempt=native, grain_checkpoint=native / "checkpoints/step-1", loader=probe,
                )
            assert probe.index == probe.drawn == 0
        assert checkpoint_sha256(origin["source_checkpoint"]) == origin["control"].checkpoint_sha256
        for index, value in enumerate((3, 2, 1, 895, ((0, "wrong"),), "f" * 64, 4)):
            path = tmp_path / f"changed-{index}" / "step-1"
            path.parent.mkdir()
            state["dataloader"]["yielded"] = (*cursor[:index], value, *cursor[index + 1 :])
            dcp.save(state, checkpoint_id=path, no_dist=True)
            pin = replace(origin["control"], checkpoint_sha256=checkpoint_sha256(path))
            with pytest.raises(MigrationError, match="committed training progress|v5 cursor quota"):
                verify_migration(
                    control=pin, source_attempt=origin["source_attempt"], source_checkpoint=path,
                    grain_attempt=native, grain_checkpoint=native / "checkpoints/step-1", loader=probe,
                )
            assert probe.index == probe.drawn == 0
