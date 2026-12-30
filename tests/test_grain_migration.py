"""Local CPU controls. Legacy spellings are schema fixtures, not claims about historical runs."""

import hashlib
import json
import random
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from tests.grain_train_support import recipe
from tests.test_grain_loader import Text, config
from tests.test_grain_plan import stream
from tests.test_grain_resume import setup
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.grain_migration import (
    MigrationError,
    PreloadControl,
    _manifest,
    append_batch,
    append_draw,
    checkpoint_sha256,
    engine_sha256,
    prepare_replay,
    verify_migration,
)
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.data.grain_packing import digest
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.grain import resume_options, update
from titaninfra.optimizers.resume import LRSchedulersContainer as LR

# Fixture for the last v1 source archive. These are the recorded commit
# and digest of its 492 titaninfra/ files, not those of this test process.
_ORIGIN_REVISION = "72f49cf114b66d9125226f3e57e935df770cb6da"
_ORIGIN_ENGINE = "de47ecb65be127d8f62f7ac350978ca51934d93503ddb74956717393ab7c0f2e"


class _V1Cursor:
    """Write the original scalar format on first save, using the actual loader counter."""

    def __init__(self, loader):
        self.loader = loader

    def state_dict(self):
        return dict(token_loader_version=1, world_size=self.loader.dp_world_size, yielded=self.loader._yielded)

    def load_state_dict(self, state):
        self.loader.load_state_dict(state)


class _Progress:
    def __init__(self, engine):
        self.engine = engine
        self.parallelism_context = NS(cp=1)

    @property
    def num_completed_steps(self):
        return self.engine.num_completed_steps

    @property
    def ntokens_seen(self):
        return self.engine.ntokens_seen

    @ntokens_seen.setter
    def ntokens_seen(self, value):
        self.engine.ntokens_seen = value

    def state_dict(self):
        return dict(step=self.engine.num_completed_steps, ntokens_seen=self.engine.ntokens_seen)

    def load_state_dict(self, state):
        self.engine.num_completed_steps = state["step"]
        self.engine.ntokens_seen = state["ntokens_seen"]


def _fresh(stack, cfg, local=1):
    loader = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=896,
        num_tokens_per_microbatch=896 * local,
    )
    stack.callback(loader.close)
    return loader


def _trainer(
    stack, root, cfg, *, old=False, attempt=1, v1=False, local=1, dp=1, rank=0, model_only=False, finite=False
):
    assert not v1 or old and attempt == 1
    assert dp == 1 or old and dist.get_world_size() == dp
    root.mkdir(exist_ok=True)
    masked = cfg.streams[0].data_type == "messages"
    if masked:
        assert finite and dp == local == 1
        assert cfg.global_batch_size == 1 or (
            cfg.streams[0].pack_strategy.value in ("no_pack", "full_sample")
            and cfg.streams[0].resolution_policy is None
        )
    train = recipe(
        data_loading="full_preload" if old else "streaming",
        # A fresh finite full_sample SFT defaults to cumulative. Replay the archived budget.
        **({"grain_budget_policy": cfg.budget_policy} if not old and finite else {}),
        **({"tokenizer_path": cfg.processors[0].path} if masked else {}),
        **({} if cfg.steps is None or old and cfg.streams[0].repeat is not None else {"steps": cfg.steps}),
        shuffle=cfg.shuffle,
        shuffle_seed=cfg.seed,
        local_batch_size=local,
        global_batch_size=cfg.global_batch_size,
        mix_unit=cfg.mix_unit,
        dump_folder=str(root),
        last_save_model_only=model_only,
        export_dtype="bfloat16" if model_only else "float32",
        optimizer={"implementation": "for-loop"},
    )
    if finite and not old:
        from titaninfra.planning.inputs import resolve_grain_budget

        assert resolve_grain_budget(train, cfg.streams) == cfg.budget_policy
    if old:
        from titaninfra.data.token_dataloader import TokenTextDataLoader

        loader = TokenTextDataLoader(
            TokenTextDataLoader.Config(
                streams=cfg.streams,
                hf_tokenizer_path=train.tokenizer_path or "",
                stream_loss_ids=tuple(s.stream_id for s in cfg.streams),
                training_steps=cfg.steps,
                legacy_quotas=not finite and (cfg.streams[0].choose is not None or cfg.streams[0].repeat is not None),
                gas=cfg.global_batch_size // (local * dp),
                shuffle=cfg.shuffle,
                shuffle_seed=cfg.seed,
                mix_unit=cfg.mix_unit,
            ),
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=Text(),
            max_context_length=896,
            num_tokens_per_microbatch=896 * local,
        )
        stack.callback(loader.close)
    else:
        choice = grain.select(train, setup(root))
        # Follow the same saved cursor selection as the normal worker. An
        # offline replay config is never passed to either resumed attempt.
        if choice.data:
            options = resume_options(choice.data, train)
            cfg = replace(
                cfg,
                saved_target=options["saved_target"],
                saved_mix_unit=options["saved_mix_unit"],
                saved_full_row_tail=options.get("saved_full_row_tail"),
                preload_v2=options.get("preload_v2", False),
                packed_trace=options.get("packed_trace"),
            )
        loader = _fresh(stack, cfg, local)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        model = torch.nn.Embedding(16, 16)
    optim = _build_optimizer_config(train, []).build(model_parts=[model])
    schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    steps = cfg.steps
    if finite:
        steps = loader.quota_plan.steps if old else loader.main_steps
    lr = LR(schedule, optimizers=optim.optimizers, training_steps=steps)
    engine = NS(model_parts=[model], optim=NS(lr_schedulers=lr), num_completed_steps=0, ntokens_seen=0)
    manager = TitanInfraCheckpointManager.Config(
        folder=str(root / "checkpoints"),
        keep_latest_k=0,
        interval=1,
        last_save_model_only=train.last_save_model_only,
        export_dtype=train.export_dtype,
        last_save_in_hf=False,
    ).build(
        model_parts=[model],
        optimizers=optim,
        lr_schedulers=lr,
        ema=None,
        sd_adapter=None,
        extra_states={"dataloader": _V1Cursor(loader) if v1 else loader, "train_state": _Progress(engine)},
    )
    stack.callback(manager.close)
    engine.checkpointer = manager
    trainer = NS(
        train=train,
        engine=engine,
        config=NS(training=NS(steps=steps), optim=NS(lr_scheduler=schedule)),
        output=NS(identity=NS(run_id=root.name, attempt=attempt)),
        # The fixture compares collated stream IDs directly and has no metrics sink.
        metrics_processor=NS(scalars_enabled=False),
        dataloader=loader,
        forward=model if dp == 1 else torch.nn.parallel.DistributedDataParallel(model),
        dp=dp,
        trace="",
        mixed=len(cfg.streams) > 1,
        finite=finite,
        masked=masked,
        packed=cfg.streams[0].pack_strategy.value != "no_pack",
        old=old,
    )
    if not old:
        trainer.grain_key = json.loads(loader.state_dict()["data_plan"])["planner"]["key"]
        trainer.grain_target = loader.target
        trainer.events = stack.enter_context((root / f"events-{attempt}").open("w"))
        trainer.transaction = tx = grain.Transaction(trainer, choice, train)
        tx.validate(tx.load(manager.load))
    return trainer


def _advance(trainer):
    result = {}

    def observe(t, batch, slot, rank, seen):
        local = t.train.local_batch_size
        rows = []
        named = t.mixed or t.finite
        tail = (
            t.finite and t.engine.num_completed_steps + 1 == t.config.training.steps
            and (t.dataloader.quota_plan.padding_rows if t.old else t.dataloader.planner.full_row_tail)
        )
        expected = local
        padding = {}
        if tail:
            assert not t.masked and not t.packed
            if t.old:
                total = t.train.global_batch_size - t.dataloader.quota_plan.padding_rows
                assert 0 < total < t.train.global_batch_size and t.dp in (1, 2)
                expected = min(local, max(0, total - slot * local))
                if expected < local:
                    padding["tail_pad_id"] = t.dataloader._pad_id
                    if not expected:
                        padding["tail_row_width"] = t.dataloader.size
            else:
                assert t.dp == 1 and local == t.train.global_batch_size > 1 and slot == 0
                expected = len(t.dataloader.planner.refs)
                assert 0 < expected < local
        if t.old:
            for draw in t.dataloader.last_draw[rank * local : (rank + 1) * local]:
                if t.finite:
                    # The quota draw is a pool offset. Its actual pass and
                    # source coordinates live on the materialized row.
                    assert len(t.dataloader.quota_plan.streams) == 1 and draw.stream == 0
                    source = t.dataloader.quota_plan.rows[draw.position].spans
                    epoch = source[0].occurrence.epoch
                    spans = tuple((span.occurrence.index, span.start, span.stop) for span in source)
                else:
                    epoch = draw.epoch
                    spans = t.dataloader._spans[draw.stream, draw.epoch][draw.position]
                key = (draw.stream, spans)
                assert draw.reused == (key in seen)
                seen.add(key)
                sid = t.dataloader.config.streams[draw.stream].stream_id if named else None
                rows.append((sid, epoch, spans))
            t.trace = append_batch(t.trace, rows=tuple(rows), batch=batch, masked=t.masked, **padding)
        else:
            for ref in t.dataloader.planner.refs[slot * local : (slot + 1) * local]:
                spans = tuple((s.occurrence.index, s.start, s.stop) for s in ref.spans)
                rows.append((ref.row.stream_id if named else None, ref.spans[0].occurrence.epoch, spans))
        assert len(rows) == expected
        if local == 1 and not t.packed and rows:
            _, epoch, ((index, _, _),) = rows[0]
            if t.old:
                ordinal = t.dataloader.last_draw[rank].position
                if t.finite:
                    ordinal = t.dataloader.quota_plan.rows[ordinal].spans[0].occurrence.ordinal
            else:
                ordinal = t.dataloader.planner.refs[slot].spans[0].occurrence.ordinal
            result[f"occurrence_{slot}"] = (epoch, ordinal, index)
        result[f"spans_{slot}"] = tuple((epoch, spans) for _, epoch, spans in rows)
        if named:
            result[f"stream_{slot}"] = batch.model_kwargs["loss_kwargs"]["stream_ids"].clone()
        real = 896 * len(rows)
        assert int(batch.routing_token_counts.sum()) == real
        assert int(batch.loss_token_counts) == (int(batch.labels.ne(-100).sum()) if t.masked else real)
        if t.finite:
            assert torch.equal(batch.padding_mask, torch.arange(896 * local) >= real)
            assert torch.equal(batch.model_kwargs["loss_kwargs"]["stream_ids"].eq(-1), batch.padding_mask)
            if not t.masked:
                assert torch.equal(batch.labels.eq(-100), batch.padding_mask)
        result[f"input_{slot}"] = batch.input.clone()
        result[f"target_{slot}"] = batch.labels.clone()
        result[f"positions_{slot}"] = batch.positions.clone()
        return tuple(rows), padding

    def apply(t, it, unit, metrics):
        engine = t.engine
        model = engine.model_parts[0]
        optim = engine.checkpointer.states["optimizer"]
        scheduler = engine.optim.lr_schedulers
        adam = optim.optimizers[0]
        result["lr"] = float(adam.param_groups[0]["lr"])
        before = model.weight.detach().clone()
        optim.zero_grad()
        seen = set()
        if t.finite:
            result["denominator"] = unit.global_loss_tokens
        supervised = 0
        for slot in range(unit.gas):
            batch = next(it)
            # TorchTitan tracks physical slots. Only real targets enter the CE denominator.
            engine.ntokens_seen += batch.input.numel()
            logits = t.forward(batch.input % 16)
            labels = torch.where(batch.labels.eq(-100), batch.labels, batch.labels % 16)
            if t.masked:
                from torchtitan.components.loss import CrossEntropyLoss

                from titaninfra.data.loss import WeightedCELoss

                # Compress the fixture vocabulary only. The old CE consumes
                # raw shifted labels and Grain passes an explicit binary mask.
                assert 0 < int(batch.loss_token_counts) < 896
                supervised += int(batch.loss_token_counts)
                kwargs = batch.model_kwargs["loss_kwargs"]
                assert ("loss_weights" in kwargs) is (not t.old)
                if not t.old:
                    assert torch.equal(kwargs["loss_weights"], labels.ne(-100).float())
                criterion = WeightedCELoss(CrossEntropyLoss.Config().build())
                loss, _ = criterion(logits, labels, torch.tensor(unit.global_loss_tokens), **kwargs)
                torch.testing.assert_close(
                    loss, torch.nn.functional.cross_entropy(logits, labels, reduction="sum") / unit.global_loss_tokens,
                )
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum") / unit.global_loss_tokens
            records = [(batch, loss.detach())]
            if t.dp > 1:
                records = [None] * t.dp
                dist.all_gather_object(records, (batch, loss.detach()))
            ordered = []
            prefix = t.trace
            for rank, (actual, contribution) in enumerate(records):
                position = slot * t.dp + rank
                rows, padding = observe(t, actual, position, rank, seen)
                ordered.append((rows, actual, padding))
                result[f"loss_{position}"] = contribution
            if t.dp > 1:
                # Negative control with only the final pair of physical
                # batches exchanged. Every individual source span is real.
                t.swapped = prefix
                for rows, actual, padding in reversed(ordered):
                    t.swapped = append_batch(t.swapped, rows=rows, batch=actual, **padding)
            # DDP averages gradients. Use the same global token denominator
            # as the single-rank Grain replay.
            (loss * t.dp).backward()
        if t.masked:
            assert supervised == unit.global_loss_tokens
        result["grad"] = model.weight.grad.clone()
        optim.step()
        scheduler.step()
        engine.num_completed_steps += 1
        result["next_lr"] = float(adam.param_groups[0]["lr"])
        result["delta"] = model.weight.detach() - before
        result["weight"] = model.weight.detach().clone()
        for key, value in adam.state[model.weight].items():
            result[f"optimizer_{key}"] = value.clone() if torch.is_tensor(value) else value

    if trainer.old:
        unit = NS(gas=trainer.dataloader.config.gas, global_loss_tokens=896 * trainer.train.global_batch_size)
        if trainer.finite:
            plan = trainer.dataloader.quota_plan
            start = trainer.engine.num_completed_steps * plan.global_batch_size
            unit.global_loss_tokens = sum(row.loss_tokens for row in plan.rows[start : start + plan.global_batch_size])
        apply(trainer, iter(trainer.dataloader), unit, None)
    else:
        update(trainer, apply, iter(trainer.dataloader))
    return result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _archive(root, trainer, cfg, backend, *, omit_row=False, v1=False, explicit_loss=False):
    # Same digest algorithm as RunOutput. Use the actual resolved training
    # fields and stream. The tiny embedding fixture has no production model.
    payload = dict(
        model=dict(fixture="embedding"),
        train=trainer.train.model_dump(mode="json"),
        streams=[s.model_dump(mode="json") for s in cfg.streams],
        hf_ckpt_path=None,
        task_name=None,
    )
    if backend in ("in_memory", "torchtitan"):
        del payload["train"]["data_loading"]
        payload["train"]["data_backend"] = backend
    if v1:
        for source in payload["streams"]:
            source["truncate_at_last_segment"] = False
    if omit_row or v1:
        # Only v2 records the effective unit separately in run.json.
        assert payload["train"].pop("mix_unit") == trainer.dataloader.mix_unit == "row"
    if explicit_loss:
        # Older manifests could request this. Never pass it to a current recipe.
        assert trainer.old and trainer.dataloader.mix_unit == "loss_tokens"
        payload["train"]["mix_unit"] = "loss_tokens"
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    (root / "resolved_config.json").write_text(json.dumps(dict(payload, sha256=checksum)))
    run = dict(
        task="sft" if trainer.masked else "pretrain",
        rank=0,
        role="trainer",
        run_id=root.name,
        save_weights=True,
        code=dict(commit=_ORIGIN_REVISION if v1 else "d" * 40),
        last_durable_checkpoint=1,
        latest_effective_update=1,
        resolved_config_sha256=checksum,
    )
    if not v1 and len(cfg.streams) > 1:
        run["mix_unit"] = trainer.dataloader.mix_unit
    if not v1 and trainer.old and trainer.dataloader.config.legacy_quotas:
        from titaninfra.checkpointing.preload import quota_resume

        saved = quota_resume(setup(root), trainer.train)
        assert saved.legacy
        run["preload_quota"] = dict(
            mode="legacy_weighted", cursor_version_loaded=saved.version, steps=trainer.config.training.steps
        )
    if trainer.old and trainer.finite:
        run["preload_quota"] = dict(
            mode="finite_records", cursor_version_loaded=None, **trainer.dataloader.quota_plan.to_dict()
        )
    (root / "run.json").write_text(json.dumps(run))


def _source_config(
    tmp_path, *, mixed=False, unit=None, seed=9176, weighted=None, pools=("abcdefg", "hijklmno"),
    local=1, packing=None, shuffle=False, dp=1,
):
    rows = max(2, dp * local)
    if mixed:
        streams = []
        for sid, weight, text in zip("za", (0.75, 0.25), pools, strict=True):
            # Different attention costs would sort a ahead of z at the
            # first update without the original packed placement.
            lengths = (448, 449) if sid == "z" else (120, 777)
            if sid == "a" and weighted and weighted[0] == "repeat":
                # A record-based repeat calculation now gets both weights
                # and the optimizer horizon wrong.
                lengths = (60, 60, 777)
            texts = [c * n for c in text for n in (lengths if packing else (897,))]
            streams.append(stream(
                tmp_path, texts, name=sid, pack_strategy=packing or "no_pack", proportion=weight,
            ).config)
    elif packing:
        lengths = (1100, 694, 1301, 493, 775, 1019) if packing == "hard_truncate" else (448, 449) * 6
        texts = [chr(97 + i) * n for i, n in enumerate(lengths)]
        streams = [stream(tmp_path, texts, pack_strategy=packing).config]
    else:
        streams = [stream(tmp_path, [c * 897 for c in "abcdefg"], pack_strategy="no_pack").config]
    steps = 3
    if weighted:
        field, weights = weighted
        streams = [
            s.model_copy(update={"proportion": None, field: value}) for s, value in zip(streams, weights, strict=True)
        ]
        if field == "repeat":
            from titaninfra.data.token_dataloader import compute_repeat_plan, load_stream_rows

            steps, _ = compute_repeat_plan(
                [load_stream_rows(s) for s in streams], streams, Text(), None,
                seq_len=896, local_batch_size=local, gas=rows // (dp * local), dp_world_size=dp,
                shuffle=shuffle, shuffle_seed=seed,
            )
    return config(
        streams[0],
        streams=streams,
        global_batch_size=rows,
        steps=steps,
        processors=[Text] * len(streams),
        asset_files=[(__file__,)] * len(streams),
        stream_loss_ids=("z", "a") if mixed else (),
        seed=seed,
        shuffle=shuffle,
        mix_unit=unit,
    )


def _restore_v4_loss(old):
    """Exercise the original reader before any draws or optimizer updates."""
    from tests.test_preload_mix import _legacy_loss_state

    assert old.train.mix_unit is None
    old.dataloader.load_state_dict(_legacy_loss_state(old.dataloader))
    assert old.dataloader.mix_unit == "loss_tokens"


def _source_fixture(
    stack, tmp_path, *, backend="full_preload", fault=None, unit=None, v2=False, v1=False, local=1,
    loss_manifest=None, **options,
):
    src = tmp_path / "original"
    cfg = _source_config(tmp_path, unit=unit, local=local, **options)
    streams, mixed = cfg.streams, len(cfg.streams) > 1
    old = _trainer(stack, src, replace(cfg, mix_unit="row") if v1 or v2 else cfg, old=True, v1=v1, local=local)
    if loss_manifest:
        assert loss_manifest in ("explicit", "inherited")
        _restore_v4_loss(old)
    first = _advance(old)
    if fault == "speculative":
        next(old.dataloader)
    elif fault == "weights":
        with torch.no_grad():
            old.engine.model_parts[0].weight[0].add_(1)
    assert old.engine.checkpointer.save(1)
    _archive(src, old, cfg, backend, omit_row=v2 and unit is None, v1=v1, explicit_loss=loss_manifest == "explicit")
    checkpoint = src / "checkpoints/step-1"
    if fault == "speculative":
        reference = None
    else:
        reference = _advance(old)
    if old.packed or cfg.shuffle or loss_manifest:
        assert cfg.steps == 3
        old.short_trace = old.trace
        old.last_update = _advance(old)
    # The admitted count is measured before packing, even for a stream
    # that contributes two complete documents to each old packed row.
    sources = [(s.stream_id, _sha(s.local), len(old.dataloader._rows[i])) for i, s in enumerate(streams)]
    assets = [(s.stream_id, digest([_sha(p) for p in cfg.asset_files[i]])) for i, s in enumerate(streams)]
    root = None
    engine = _ORIGIN_ENGINE if v1 else None
    if mixed and old.packed and not v1:
        from titaninfra.data import stream_mix, token_dataloader

        # Independent source package for this CPU fixture. Its recorded
        # digest must not be recomputed from the migrating checkout.
        root = tmp_path / "archive"
        data = root / "titaninfra/data"
        data.mkdir(parents=True)
        for module in (stream_mix, token_dataloader):
            path = Path(module.__file__)
            (data / path.name).write_bytes(path.read_bytes())
        engine = engine_sha256(root)
    control = PreloadControl(
        backend=backend,
        sampler_version=old.engine.checkpointer.states["dataloader"].state_dict()["token_loader_version"],
        world_size=1,
        run_sha256=_sha(src / "run.json"),
        checkpoint_sha256=checkpoint_sha256(checkpoint),
        source_sha256=digest(sources) if mixed else sources[0][1],
        assets_sha256=digest(assets) if mixed else assets[0][1],
        admitted_records=sum(map(len, old.dataloader._rows)),
        excluded_records=sum(sum(reasons.values()) for reasons in old.dataloader.exclusions),
        trace_sha256=old.trace,
        engine_sha256=engine,
        engine_root=root,
    )
    origin = dict(control=control, source_attempt=src, source_checkpoint=checkpoint)
    return origin, old, first, reference, cfg


def _pair(stack, tmp_path, *, fault=None, v2=False, v1=False, weighted=None, local=1, **kwargs):
    assert not (v1 and v2)
    origin, old, first, reference, cfg = _source_fixture(
        stack, tmp_path, fault=fault, v2=v2, v1=v1, weighted=weighted, local=local, **kwargs
    )
    dst = tmp_path / "replay"
    needs_replay = v1 or v2 or old.packed or old.dataloader.mix_unit == "loss_tokens"
    replay_cfg = prepare_replay(**origin, cfg=cfg) if needs_replay else cfg
    if weighted:
        assert (v1 or v2) and replay_cfg.steps == cfg.steps
        assert replay_cfg.mix_unit == ("row" if old.mixed else cfg.mix_unit)
        assert all(s.proportion is None for s in cfg.streams)
        # Only the projected recipe and the saved Grain cursor travel to the
        # next worker. Neither the old quotas nor the offline flag is supplied.
        cfg = replace(cfg, streams=replay_cfg.streams, mix_unit=replay_cfg.mix_unit)
    replay = _trainer(stack, dst, replay_cfg, local=local)
    target = _advance(replay)
    if fault == "first_draw":
        assert not torch.equal(target["stream_0"], first["stream_0"])
    else:
        torch.testing.assert_close(target, first, atol=0, rtol=0)
    assert replay.transaction.save(1)
    _archive(dst, replay, cfg, "streaming")
    options = dict(
        **origin,
        grain_attempt=dst,
        grain_checkpoint=dst / "checkpoints/step-1",
        loader=_fresh(stack, replay_cfg, local),
    )
    return options, old, reference, cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="one-stream"),
        pytest.param(dict(v2=True, weighted=("repeat", (0.75,))), id="one-stream-packed-pool-budget"),
        pytest.param(dict(mixed=True, v1=True, weighted=("choose", (3, 1))), id="v1-weighted"),
        pytest.param(dict(mixed=True, v2=True, pools=("a", "hi")), id="v2-wrapped"),
        pytest.param(dict(mixed=True, v2=True, pools=("abc", "hijk"), shuffle=True), id="v2-shuffled"),
        pytest.param(dict(mixed=True, v2=True, weighted=("repeat", (0.5, 0.125))), id="v2-repeat"),
        pytest.param(dict(mixed=True, unit="input_tokens"), id="v4-token-mix"),
    ],
)
def test_two_rows_per_microbatch_keep_actual_collation_and_resume(tmp_path, kwargs):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(stack, tmp_path, local=2, seed=37, **kwargs)
        result = verify_migration(**options)
        assert old.dataloader.local_bs == 2 and old.dataloader.config.gas == 1
        assert expected["input_0"].numel() == 1792 and "input_1" not in expected
        assert expected["positions_0"].view(2, 896)[:, 0].eq(0).all()
        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, local=2, attempt=2)
        assert resumed.engine.ntokens_seen == 1792 and grain.peek(resumed) == result.next_digest
        torch.testing.assert_close(_advance(resumed), expected, atol=0, rtol=0)
        assert resumed.transaction.save(2)
        final = _trainer(stack, root, cfg, local=2, attempt=3)
        assert final.engine.ntokens_seen == 3584 and final.dataloader.state_dict() == resumed.dataloader.state_dict()
        torch.testing.assert_close(_advance(final), old.last_update if cfg.shuffle else _advance(old), atol=0, rtol=0)
        assert final.dataloader.prepare_step() is None
        wrong = _fresh(stack, options["loader"].cfg, local=1)
        with pytest.raises(MigrationError, match="geometry"):
            verify_migration(**(options | {"loader": wrong}))
        assert checkpoint_sha256(options["source_checkpoint"]) == result.control.checkpoint_sha256


@pytest.mark.parametrize("packing", ["hard_truncate", "full_sample"])
@pytest.mark.parametrize(
    "version,weighted",
    [(None, None), (2, ("choose", (1,))), (2, ("repeat", (0.75,))), (1, ("repeat", (0.75,)))],
)
def test_packed_control_checks_all_source_fragments_and_the_final_update(tmp_path, packing, version, weighted):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(
            stack, tmp_path, packing=packing, weighted=weighted, v1=version == 1, v2=version == 2
        )
        control = options["control"]
        original = replace(cfg, streams=old.dataloader.config.streams)
        if weighted:
            assert control.sampler_version == version
            assert old.dataloader._pool_rows == [6] and cfg.steps == 3
            assert cfg.streams[0].choose is cfg.streams[0].repeat is cfg.streams[0].proportion is None
            assert cfg.streams[0].pack_strategy.value == packing
            # Neither choose=1 nor 75% of twelve full_sample records
            # describes the six rows consumed by the archived sampler.
            assert getattr(original.streams[0], weighted[0]) == weighted[1][0]
            if weighted[0] == "repeat":
                assert old.dataloader._max_microbatches == 6
        # The first two updates agree. Omitting the packed suffix is insufficient.
        short = replace(control, trace_sha256=old.short_trace)
        initial = options["loader"].state_dict()
        with pytest.raises(MigrationError, match="original source spans"):
            prepare_replay(
                control=short, cfg=original, source_attempt=options["source_attempt"],
                source_checkpoint=options["source_checkpoint"],
            )
        with pytest.raises(MigrationError, match="original source spans"):
            verify_migration(**(options | {"control": short}))
        assert options["loader"].state_dict() == initial
        result = verify_migration(**options)
        assert result.step == 1 and options["loader"].state_dict() == initial
        assert cfg.packed_trace is None
        assert json.loads(initial["data_plan"])["packed_trace"] == control.trace_sha256
        ordinary = _fresh(stack, cfg)
        with pytest.raises(ValueError, match="packed_trace"):
            ordinary.load_state_dict(initial)
        prefix = expected["spans_0"][0][1]
        suffix = expected["spans_1"][0][1]
        if packing == "hard_truncate":
            assert prefix == ((2, 0, 897),)
            assert suffix == ((2, 897, 1301), (3, 0, 493))
        else:
            assert control.admitted_records == 12
            assert prefix == ((4, 0, 448), (5, 0, 449))
            assert suffix == ((6, 0, 448), (7, 0, 449))
        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert grain.peek(resumed) == result.next_digest
        torch.testing.assert_close(_advance(resumed), expected, rtol=0, atol=0)
        assert resumed.transaction.save(2)
        final = _trainer(stack, root, cfg, attempt=3)
        assert final.dataloader.state_dict() == resumed.dataloader.state_dict()
        assert grain.peek(final) == grain.peek(resumed)
        torch.testing.assert_close(_advance(final), old.last_update, rtol=0, atol=0)
        assert final.dataloader.packed_trace == control.trace_sha256
        assert final.dataloader.prepare_step() is None
        assert checkpoint_sha256(options["source_checkpoint"]) == control.checkpoint_sha256


@pytest.mark.parametrize(
    "suffix,reason",
    [
        (["z" * 898, "z" * 897], "filtered packed-pool"),
        (["z" * 898], "incomplete packed-pool"),
        (["z" * 896], "full-width supervised rows"),
    ],
)
def test_packed_repeat_checks_the_pool_beyond_a_valid_prefix(tmp_path, suffix, reason):
    from titaninfra.checkpointing.grain_migration import _packed_pool_size

    # A fractional repeat may never draw the invalid suffix. Its presence
    # still prevents us from certifying the original pool cardinality.
    pool = stream(tmp_path, ["a" * 448, "b" * 449, *suffix], pack_strategy="full_sample", repeat=0.5)
    with pytest.raises(MigrationError, match=reason):
        _packed_pool_size(pool, 896, 1)


def test_packed_repeat_counts_metadata_windows_and_refuses_record_budgets_or_rollover(tmp_path, monkeypatch):
    from titaninfra.data.grain_packing import Stream

    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(
            stack, tmp_path, packing="full_sample", v2=True, weighted=("repeat", (0.75,))
        )
        source, control = origin["source_attempt"], origin["control"]
        run = json.loads((source / "run.json").read_bytes())
        recipe = json.loads((source / "resolved_config.json").read_bytes())
        assert control.admitted_records == 12 and run["preload_quota"]["steps"] == 3
        calls = []
        probe = Stream.probe

        def observe(stream, req, seq_len, **kwargs):
            if stream.config.repeat is not None:
                calls.append(tuple(row.index for row in req))
            return probe(stream, req, seq_len, **kwargs)

        request = replace(cfg, steps=None, window=2)
        with monkeypatch.context() as patch:
            patch.setattr(Stream, "probe", observe)
            result = prepare_replay(**origin, cfg=request)
        assert calls == [(i, i + 1) for i in range(0, 12, 2)]
        assert request.steps is None and request.streams[0].repeat == 0.75
        assert result.steps == 3 and result.packed_trace == control.trace_sha256
        # Pin independent invalid receipts. Counting records would give
        # five updates, while four updates would require a second pool.
        for repeat, steps, reason in ((0.75, 5, "training horizon differs"), (1.25, 4, "pool rollover")):
            case = tmp_path / f"repeat-{repeat}"
            case.mkdir()
            stream = cfg.streams[0].model_copy(update={"repeat": repeat})
            payload = dict(recipe, streams=[stream.model_dump(mode="json")])
            del payload["sha256"]
            checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            (case / "resolved_config.json").write_text(json.dumps(dict(payload, sha256=checksum)))
            quota = dict(run["preload_quota"], steps=steps)
            (case / "run.json").write_text(json.dumps(dict(run, resolved_config_sha256=checksum, preload_quota=quota)))
            pinned = replace(control, run_sha256=_sha(case / "run.json"))
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(
                    **(origin | {"control": pinned, "source_attempt": case}),
                    cfg=replace(request, streams=[stream]),
                )
        assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256
        assert _sha(source / "run.json") == control.run_sha256


def _dp2_controls(rank, root, configs):
    """Run the original loader and actual CPU DDP reduction on both source ranks."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90),
    )
    try:
        for name, cfg in configs.items():
            directory = root / name
            source = directory / "original"
            local = cfg.global_batch_size // 2
            with ExitStack() as stack:
                old = _trainer(stack, source, cfg, old=True, dp=2, rank=rank, local=local)
                if name == "v4-loss":
                    _restore_v4_loss(old)
                first = _advance(old)
                assert old.engine.ntokens_seen == 896 * local and old.dataloader.config.gas == 1
                assert old.engine.checkpointer.save(1)
                dist.barrier()
                if rank == 0:
                    _archive(source, old, cfg, "full_preload")
                second = _advance(old)
                prefix = old.trace
                last = _advance(old)
                if rank == 0:
                    counts = [len(rows) for rows in old.dataloader._rows]
                    assert not any(old.dataloader.exclusions)
                    torch.save(
                        (first, second, last, counts, prefix, old.trace, old.swapped), directory / "expected.pt"
                    )
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_pure_dp2_to_one_rebases_only_the_local_token_counter_and_preserves_every_update(tmp_path):
    # One Gloo group for all controls. Keep each rank's local collations
    # intact and move the second rank's slice to the next accumulation slot.
    shuffled = dict(mixed=True, unit="row", shuffle=True, pools=("abc", "hijk"))
    cases = {
        "row": dict(mixed=True, unit="row"),
        "input_tokens": dict(mixed=True, unit="input_tokens"),
        "v4-two-rows": dict(mixed=True, unit="input_tokens", local=2, pools=("abcdefg" * 2, "hijklmno" * 2)),
        "v4-loss": dict(mixed=True),
        "sequential": {},
        "split": dict(packing="hard_truncate"),
        "packed": dict(packing="full_sample"),
        "shuffled": shuffled,
        "shuffled-choose": dict(shuffled, local=2, weighted=("choose", (3, 1))),
        "shuffled-repeat": dict(shuffled, weighted=("repeat", (1.25, 0.3125))),
    }
    configs = {}
    for name, options in cases.items():
        directory = tmp_path / name
        directory.mkdir()
        configs[name] = _source_config(directory, dp=2, seed=37, **options)
        assert configs[name].steps == 3
    torch.multiprocessing.spawn(_dp2_controls, args=(tmp_path, configs), nprocs=2)
    for name, cfg in configs.items():
        with ExitStack() as stack:
            directory = tmp_path / name
            source, target = directory / "original", directory / "replay"
            first, second, last, counts, prefix, complete, swapped = torch.load(
                directory / "expected.pt", weights_only=True
            )
            local = cfg.global_batch_size // 2
            slots = cfg.global_batch_size * 896
            effective = "loss_tokens" if name == "v4-loss" else cfg.mix_unit or "row"
            mixed = len(cfg.streams) > 1
            packed = cfg.streams[0].pack_strategy.value != "no_pack"
            checkpoint = source / "checkpoints/step-1"
            data = dict(token_loader_version=0, world_size=0, yielded=0)
            state = dict(dataloader=data, train_state=dict(step=0, ntokens_seen=0))
            dcp.load(state, checkpoint_id=checkpoint, no_dist=True)
            assert state["train_state"] == dict(step=1, ntokens_seen=slots // 2)
            assert data["world_size"] == 2 and data["yielded"][:4] == (1, local, 1, 896)
            assert data["token_loader_version"] == (2 if effective == "row" else 4)
            if data["token_loader_version"] == 4:
                assert data["yielded"][5][0] == effective
            sources = [(s.stream_id, _sha(s.local), n) for s, n in zip(cfg.streams, counts, strict=True)]
            assets = [(s.stream_id, digest([_sha(__file__)])) for s in cfg.streams]
            control = PreloadControl(
                backend="full_preload", sampler_version=data["token_loader_version"], world_size=2,
                run_sha256=_sha(source / "run.json"), checkpoint_sha256=checkpoint_sha256(checkpoint),
                source_sha256=digest(sources) if mixed else sources[0][1],
                assets_sha256=digest(assets) if mixed else assets[0][1],
                admitted_records=sum(counts), excluded_records=0,
                trace_sha256=complete if packed or cfg.shuffle or effective == "loss_tokens" else prefix,
            )
            origin = dict(control=control, source_attempt=source, source_checkpoint=checkpoint)
            # Independent resize through the historical DCP reader.
            legacy = _trainer(stack, source, cfg, old=True, attempt=2, local=local)
            assert legacy.engine.checkpointer.load(step=1)
            assert legacy.engine.ntokens_seen == slots and legacy.dataloader.mix_unit == effective
            torch.testing.assert_close(_advance(legacy), second, atol=0, rtol=0)
            torch.testing.assert_close(_advance(legacy), last, atol=0, rtol=0)

            if cfg.shuffle:
                assert complete != swapped
                for invalid in (prefix, swapped):
                    wrong = replace(control, trace_sha256=invalid)
                    with pytest.raises(MigrationError, match="model inputs through update 3"):
                        prepare_replay(**(origin | {"control": wrong}), cfg=cfg)
                with pytest.raises(MigrationError, match="pinned v1/v2"):
                    prepare_replay(**origin, cfg=replace(cfg, seed=cfg.seed + 1))
            replay_cfg = prepare_replay(**origin, cfg=cfg)
            assert replay_cfg.preload_v2 is (mixed and effective == "row")
            if packed:
                assert replay_cfg.packed_trace == complete
            # Both resumes must recover the sampler and placement from
            # the sealed Grain DCP, with only the projected recipe in hand.
            cfg = replace(cfg, streams=replay_cfg.streams)
            replay = _trainer(stack, target, replay_cfg, local=local)
            torch.testing.assert_close(_advance(replay), first, atol=0, rtol=0)
            assert replay.engine.ntokens_seen == slots and replay.transaction.save(1)
            _archive(target, replay, cfg, "streaming")
            options = dict(
                **origin, grain_attempt=target, grain_checkpoint=target / "checkpoints/step-1",
                loader=_fresh(stack, replay_cfg, local),
            )
            if cfg.shuffle:
                initial = options["loader"].state_dict()
                with pytest.raises(MigrationError, match="model inputs through update 3"):
                    verify_migration(**(options | {"control": replace(control, trace_sha256=swapped)}))
                assert options["loader"].state_dict() == initial
            with pytest.raises(MigrationError, match="committed training progress"):
                verify_migration(**(options | {"control": replace(control, world_size=1)}))
            result = verify_migration(**options)
            resumed = _trainer(stack, target, cfg, attempt=2, local=local)
            assert resumed.dataloader.mix_unit == effective and grain.peek(resumed) == result.next_digest
            torch.testing.assert_close(_advance(resumed), second, atol=0, rtol=0)
            assert resumed.transaction.save(2)
            final = _trainer(stack, target, cfg, attempt=3, local=local)
            assert final.engine.ntokens_seen == 2 * slots and final.dataloader.mix_unit == effective
            assert final.dataloader.state_dict() == resumed.dataloader.state_dict()
            assert grain.peek(final) == grain.peek(resumed)
            torch.testing.assert_close(_advance(final), last, atol=0, rtol=0)
            assert final.dataloader.prepare_step() is None
            assert checkpoint_sha256(checkpoint) == control.checkpoint_sha256


def _manifest_copy(original, destination, payload):
    """Write a historical schema fixture without passing retired options to a new recipe."""
    destination.mkdir()
    fields = dict(payload)
    del fields["sha256"]
    checksum = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    run = json.loads((original / "run.json").read_bytes())
    (destination / "resolved_config.json").write_text(json.dumps(dict(fields, sha256=checksum)))
    (destination / "run.json").write_text(json.dumps(dict(run, resolved_config_sha256=checksum)))
    return destination


def test_archived_cycle_rejected_before_replay_even_with_infinite_override(tmp_path):
    with ExitStack() as stack:
        options, _, _, cfg = _pair(stack, tmp_path)
        loader = options["loader"]
        initial = loader.state_dict()
        for field in ("source_attempt", "grain_attempt"):
            root = options[field]
            payload = json.loads((root / "resolved_config.json").read_bytes())
            payload["train"]["grain_end_policy"] = "cycle"
            retired = _manifest_copy(root, tmp_path / field, payload)
            if field == "source_attempt":
                pin = replace(options["control"], run_sha256=_sha(retired / "run.json"))
                with pytest.raises(MigrationError, match="cycle"):
                    prepare_replay(
                        control=pin, source_attempt=retired, source_checkpoint=options["source_checkpoint"],
                        cfg=replace(cfg, mode="infinite"),
                    )
            else:
                with pytest.raises(MigrationError, match="cycle"):
                    verify_migration(**(options | {"grain_attempt": retired}))
            assert loader.state_dict() == initial and loader.index == loader.drawn == 0


def test_replay_rejects_changed_validation_sampling_and_partial_or_async_restore(tmp_path):
    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(stack, tmp_path)
        source = origin["source_attempt"]
        payload = json.loads((source / "resolved_config.json").read_bytes())

        def pinned(name, **changes):
            train = payload["train"] | changes
            path = _manifest_copy(source, tmp_path / name, payload | {"train": train})
            assert _manifest(path)[1]["train"] == train
            control = replace(origin["control"], run_sha256=_sha(path / "run.json"))
            return origin | {"source_attempt": path, "control": control}

        # Positive eval_steps makes TorchTitan repeat a short pool. Both
        # validators read A / B / A, with 2 + 4 + 2 supervised positions.
        pools = [
            stream(tmp_path, texts, name=sid, pack_strategy="no_pack").config.model_dump(mode="json")
            for sid, texts in (("val-z", ["A12", "B1234"]), ("val-a", ["C1", "D123"]))
        ]
        single = pinned("one-validation-pool", val_streams=pools[:1], eval_steps=3)
        assert prepare_replay(**single, cfg=cfg).steps == cfg.steps

        # Seed 9176 draws C/D/C/D/C from the two original pools (9 labels).
        # Grain visits A/B/C/D/A in declaration order (12 labels).
        multiple = pinned("two-validation-pools", val_streams=pools, eval_steps=5)
        with pytest.raises(MigrationError, match="multiple validation streams"):
            prepare_replay(**multiple, cfg=cfg)
        for mode in ("async", "async_with_pinned_mem"):
            with pytest.raises(MigrationError, match="synchronous full checkpoints"):
                prepare_replay(**pinned(mode, async_checkpoint=mode), cfg=cfg)
        with pytest.raises(MigrationError, match="full checkpoint state"):
            prepare_replay(**pinned("exclude", exclude_from_loading=["optimizer"]), cfg=cfg)


@pytest.mark.parametrize(
    "source,policies",
    [
        (dict(v2=True, weighted=("choose", (3, 1))), ("auto", "window")),
        (dict(unit="input_tokens"), ("resident", "stream")),
    ],
)
def test_archived_worker_options_preserve_replay_and_two_restores(tmp_path, source, policies):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(stack, tmp_path, mixed=True, **source)
        baseline = verify_migration(**options)
        root = options["grain_attempt"]
        payload = json.loads((root / "resolved_config.json").read_bytes())
        assert "prefetch_factor" not in payload["train"]
        for stream, policy in zip(payload["streams"], policies, strict=True):
            assert "cache_policy" not in stream
            stream["cache_policy"] = policy
        payload["train"].update(
            prefetch_factor=None, num_workers=4, worker_cpu_cores=6, multimodal_worker_cpu_ratio=0.5,
        )
        archived = _manifest_copy(root, tmp_path / "old-grain", payload)
        pin = _sha(archived / "resolved_config.json")
        assert verify_migration(**(options | {"grain_attempt": archived})) == baseline
        assert _sha(archived / "resolved_config.json") == pin

        # The old preload export included null worker_cpu_cores and
        # prefetch_factor, and could record an explicit inactive pool.
        src = options["source_attempt"]
        original = json.loads((src / "resolved_config.json").read_bytes())
        original["train"].update(prefetch_factor=None, num_workers=0, worker_cpu_cores=None)
        options["source_attempt"] = _manifest_copy(src, tmp_path / "old-preload", original)
        with pytest.raises(MigrationError, match="original manifest pin"):
            verify_migration(**options)
        options["control"] = replace(options["control"], run_sha256=_sha(options["source_attempt"] / "run.json"))
        control = options["control"]
        result = verify_migration(**options)
        assert result == replace(baseline, control=control)
        assert verify_migration(**(options | {"grain_attempt": archived})) == result
        assert checkpoint_sha256(options["source_checkpoint"]) == control.checkpoint_sha256
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert grain.peek(resumed) == result.next_digest
        torch.testing.assert_close(_advance(resumed), expected, atol=0, rtol=0)
        assert resumed.transaction.save(2)
        final = _trainer(stack, root, cfg, attempt=3)
        assert final.dataloader.state_dict() == resumed.dataloader.state_dict()
        torch.testing.assert_close(_advance(final), _advance(old), atol=0, rtol=0)


def test_archived_worker_options_require_integrity_and_known_values(tmp_path):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path)
        root = options["grain_attempt"]
        payload = json.loads((root / "resolved_config.json").read_bytes())
        stream = payload["streams"][0]
        payload["train"]["val_streams"] = [dict(stream, cache_policy="resident")]
        valid = _manifest_copy(root, tmp_path / "valid", payload)
        assert _manifest(valid)[1]["train"]["val_streams"] == [stream]
        # Changing even a recognized delivery hint invalidates the configuration digest.
        tampered = json.loads((valid / "resolved_config.json").read_bytes())
        tampered["train"]["val_streams"][0]["cache_policy"] = "auto"
        (valid / "resolved_config.json").write_text(json.dumps(tampered))
        with pytest.raises(MigrationError, match="unverified"):
            _manifest(valid)
        for i, value in enumerate((None, "other", False, ["auto"])):
            payload["train"]["val_streams"][0]["cache_policy"] = value
            case = _manifest_copy(root, tmp_path / f"invalid-{i}", payload)
            with pytest.raises(MigrationError, match="cache_policy"):
                _manifest(case)
        payload["train"]["val_streams"] = None
        stream["cache_policy"] = "unknown"
        case = _manifest_copy(root, tmp_path / "invalid-train", payload)
        with pytest.raises(MigrationError, match="cache_policy"):
            verify_migration(**(options | {"grain_attempt": case}))
        stream["cache_policy"] = "window"
        payload["train"]["prefetch_factor"] = 2
        case = _manifest_copy(root, tmp_path / "prefetch", payload)
        with pytest.raises(MigrationError, match="prefetch_factor"):
            verify_migration(**(options | {"grain_attempt": case}))
        del payload["train"]["prefetch_factor"]
        stream["stream_id"] = "another-source"
        case = _manifest_copy(root, tmp_path / "changed-stream", payload)
        with pytest.raises(MigrationError, match="recipe changed"):
            verify_migration(**(options | {"grain_attempt": case}))


def test_archived_worker_limits_are_verified_before_normalization(tmp_path):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path)
        src, dst = options["source_attempt"], options["grain_attempt"]
        source = json.loads((src / "resolved_config.json").read_bytes())
        target = json.loads((dst / "resolved_config.json").read_bytes())
        limits = dict(num_workers=1, worker_cpu_cores=3, multimodal_worker_cpu_ratio=1.0)
        target["train"].update(limits)
        signed = _manifest_copy(dst, tmp_path / "old-grain", target)
        assert _manifest(signed)[1] == _manifest(dst)[1]
        tampered = json.loads((signed / "resolved_config.json").read_bytes())
        tampered["train"]["num_workers"] = 0
        (signed / "resolved_config.json").write_text(json.dumps(tampered))
        with pytest.raises(MigrationError, match="unverified"):
            _manifest(signed)

        for backend in ("in_memory", "torchtitan"):
            legacy = dict(source["train"], data_backend=backend)
            del legacy["data_loading"]
            copied = _manifest_copy(src, tmp_path / backend, source | {"train": legacy | limits})
            assert _manifest(copied)[1]["train"] == legacy
        for key, value in limits.items():
            # The later full_preload spelling was never allowed an active pool.
            copied = _manifest_copy(src, tmp_path / key, source | {"train": source["train"] | {key: value}})
            with pytest.raises(MigrationError, match=key):
                _manifest(copied)

        for key, value in (
            ("num_workers", False), ("worker_cpu_cores", 0), ("multimodal_worker_cpu_ratio", -1),
            ("grain_worker_limit", 1), ("data_backend", "in_memory"), ("prefetch_depth", 4),
        ):
            changed = target | {"train": target["train"] | {key: value}}
            copied = _manifest_copy(dst, tmp_path / f"invalid-{key}", changed)
            error = {"data_backend": "ambiguous loader", "prefetch_depth": "recipe changed"}.get(key, key)
            with pytest.raises(MigrationError, match=error):
                verify_migration(**(options | {"grain_attempt": copied}))


@pytest.mark.parametrize("backend", ["full_preload", "in_memory", "torchtitan"])
def test_native_replay_handoff_and_second_resume(tmp_path, backend):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(stack, tmp_path, backend=backend)
        loader = options["loader"]
        initial = loader.state_dict()
        result = verify_migration(**options)
        assert loader.state_dict() == initial and loader.drawn == loader.index == 0
        assert result.step == 1 and result.control.backend == backend
        assert checkpoint_sha256(options["source_checkpoint"]) == result.control.checkpoint_sha256
        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert resumed.transaction.selection.path == result.checkpoint
        assert resumed.transaction.selection.receipt == result.receipt
        assert grain.peek(resumed) == result.next_digest
        actual = _advance(resumed)
        assert actual["grad"].abs().sum() > 0 and actual["delta"].abs().sum() > 0
        assert actual["next_lr"] < actual["lr"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert resumed.transaction.save(2)
        cursor = resumed.dataloader.state_dict()
        final = _trainer(stack, root, cfg, attempt=3)
        assert final.engine.num_completed_steps == 2 and final.engine.ntokens_seen == 3584
        assert final.dataloader.state_dict() == cursor
        torch.testing.assert_close(_advance(final), _advance(old), rtol=0, atol=0)
        assert checkpoint_sha256(options["source_checkpoint"]) == result.control.checkpoint_sha256


@pytest.mark.parametrize(
    "unit,loss_manifest",
    [(None, None), ("input_tokens", None), (None, "explicit"), (None, "inherited")],
)
@pytest.mark.parametrize("packing", [None, "full_sample"])
def test_v4_two_stream_deficit_survives_handoff_and_second_restore(tmp_path, unit, loss_manifest, packing):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(
            stack, tmp_path, mixed=True, unit=unit, loss_manifest=loss_manifest, packing=packing,
        )
        effective = "loss_tokens" if loss_manifest else "input_tokens"
        control = options["control"]
        assert control.sampler_version == 4
        assert old.dataloader.mix_unit == effective
        if packing:
            assert old.dataloader._pool_rows == [7, 8] and control.admitted_records == 30
            assert options["loader"].cfg.saved_mix_unit == effective
            assert options["loader"].packed_trace == control.trace_sha256
            assert expected["spans_0"] == ((0, ((2, 0, 448), (3, 0, 449))),)
            # Without the verified trace, ordinary Grain still sorts by
            # attention cost even though it chose the same two streams.
            ordinary = _fresh(stack, cfg)
            ordinary.prepare_step()
            assert tuple(ref.row.stream_id for ref in ordinary.planner.refs) == ("z", "a")
            assert next(iter(ordinary)).model_kwargs["loss_kwargs"]["stream_ids"].eq(1).all()
        if loss_manifest:
            for root in ("source_attempt", "grain_attempt"):
                path = options[root]
                assert json.loads((path / "run.json").read_bytes())["mix_unit"] == effective
                train = json.loads((path / "resolved_config.json").read_bytes())["train"]
                if root == "source_attempt" and loss_manifest == "explicit":
                    assert train["mix_unit"] == effective
                else:
                    assert "mix_unit" not in train
            assert options["loader"].cfg.saved_mix_unit == effective
            assert cfg.mix_unit is cfg.saved_mix_unit is None
            fresh = _fresh(stack, cfg)
            assert fresh.mix_unit == "input_tokens" and fresh.planner.key != options["loader"].planner.key
        # At 3:1 the first six draws are za, zz, za. A reset picks za at step 2.
        assert expected["stream_0"].eq(0).all() and expected["stream_1"].eq(0).all()
        restored = _trainer(stack, options["source_attempt"], replace(cfg, mix_unit=None), old=True, attempt=2)
        assert restored.engine.checkpointer.load(step=1)
        assert restored.dataloader.mix_unit == effective
        torch.testing.assert_close(_advance(restored), expected, atol=0, rtol=0)

        loader = options["loader"]
        initial = loader.state_dict()
        result = verify_migration(**options)
        assert loader.state_dict() == initial and loader.index == loader.drawn == 0
        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert resumed.transaction.selection.receipt == result.receipt
        assert resumed.dataloader.mix_unit == effective
        assert grain.peek(resumed) == result.next_digest
        torch.testing.assert_close(_advance(resumed), expected, atol=0, rtol=0)
        assert resumed.transaction.save(2)
        cursor = resumed.dataloader.state_dict()
        data = json.loads(cursor["data_plan"])
        assert data["mix_unit"] == data["planner"]["mix_unit"] == effective
        for number in (1, 2):
            saved, info = grain.header(root / f"checkpoints/step-{number}")
            assert saved["mix_unit"] == saved["planner"]["mix_unit"] == info["schedule"]["mix_unit"] == effective
            if packing:
                assert saved["packed_trace"] == resume_options(saved, resumed.train)["packed_trace"] == control.trace_sha256
                assert saved["planner"]["started"] == {"a": 2, "z": 4 * number - 2}
                assert "preload_v2" not in saved
            if loss_manifest:
                for override in ("row", "input_tokens"):
                    with pytest.raises(ValueError, match="conflicts with saved mix_unit='loss_tokens'"):
                        resume_options(saved, resumed.train.model_copy(update={"mix_unit": override}))
        final = _trainer(stack, root, cfg, attempt=3)
        assert final.dataloader.state_dict() == cursor and final.dataloader.mix_unit == effective
        assert grain.peek(final) == grain.peek(resumed)
        last = old.last_update if loss_manifest or packing else _advance(old)
        assert last["stream_0"].eq(0).all() and last["stream_1"].eq(1).all()
        if packing:
            assert last["spans_1"] == ((0, ((2, 0, 120), (3, 0, 777))),)
            assert final.dataloader.packed_trace == control.trace_sha256
        torch.testing.assert_close(_advance(restored), last, atol=0, rtol=0)
        torch.testing.assert_close(_advance(final), last, atol=0, rtol=0)
        assert final.dataloader.prepare_step() is None
        assert checkpoint_sha256(options["source_checkpoint"]) == result.control.checkpoint_sha256


def test_packed_v4_requires_original_engine_document_counts_cursor_and_full_order(tmp_path):
    with ExitStack() as stack:
        options, old, _, cfg = _pair(stack, tmp_path, mixed=True, packing="full_sample")
        control = options["control"]
        source, checkpoint = options["source_attempt"], options["source_checkpoint"]
        alternate = tmp_path / "changed"
        data = alternate / "titaninfra/data"
        data.mkdir(parents=True)
        (data / "token_dataloader.py").write_text("# different source package\n")
        initial = options["loader"].state_dict()
        for change in ({"engine_root": None}, {"engine_sha256": None}, {"engine_root": alternate}):
            wrong = replace(control, **change)
            with pytest.raises(MigrationError, match="v4 engine source"):
                prepare_replay(control=wrong, source_attempt=source, source_checkpoint=checkpoint, cfg=cfg)
            with pytest.raises(MigrationError, match="v4 engine source"):
                verify_migration(**(options | {"control": wrong}))
        assert options["loader"].state_dict() == initial

        packed_counts = digest([
            (s.stream_id, _sha(s.local), n) for s, n in zip(cfg.streams, old.dataloader._pool_rows, strict=True)
        ])
        for change, reason in (
            (dict(sampler_version=2), "v4 single-rank"),
            (dict(world_size=2), "v4 single-rank"),
            (dict(excluded_records=1), "without exclusions"),
            (dict(source_sha256=packed_counts), "admitted pool"),
            (dict(trace_sha256=old.short_trace), "through update 3"),
        ):
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(
                    control=replace(control, **change), source_attempt=source, source_checkpoint=checkpoint, cfg=cfg,
                )
        for change, reason in (
            (dict(mix_unit="row"), "packed token selector"),
            (dict(shuffle=True), "changed shuffle"),
            (dict(streams=cfg.streams[::-1]), "explicit identities"),
        ):
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(
                    control=control, source_attempt=source, source_checkpoint=checkpoint, cfg=replace(cfg, **change),
                )

        # No shuffling, so a different seed has the same actual inputs.
        # Even an independently pinned checkpoint cannot replace the
        # original sampler's stored source binding.
        other = tmp_path / "other"
        wrong_seed = _trainer(stack, other, replace(cfg, seed=cfg.seed + 1), old=True)
        _advance(wrong_seed)
        assert wrong_seed.engine.checkpointer.save(1)
        changed = other / "checkpoints/step-1"
        wrong = replace(control, checkpoint_sha256=checkpoint_sha256(changed))
        with pytest.raises(MigrationError, match="v4 token mixing plan"):
            prepare_replay(control=wrong, source_attempt=source, source_checkpoint=changed, cfg=cfg)
        with pytest.raises(ValueError, match="packed_trace"):
            _fresh(stack, cfg).load_state_dict(initial)
        assert engine_sha256(control.engine_root) == control.engine_sha256
        assert checkpoint_sha256(checkpoint) == control.checkpoint_sha256
        assert verify_migration(**options).step == 1


def test_packed_v4_rejects_a_pool_rollover_even_on_the_last_update(tmp_path):
    with ExitStack() as stack:
        origin, old, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, packing="full_sample", pools=("abc", "hijklmno"),
        )
        assert old.dataloader._pool_rows == [3, 8]
        # Old draws are za, zz, za with a new z epoch on the last draw
        # from z. Strict Grain would instead remove z and use a twice.
        assert old.last_update["spans_0"] == ((1, ((0, 0, 448), (1, 0, 449))),)
        with pytest.raises(MigrationError, match="packed stream exhausted"):
            prepare_replay(**origin, cfg=cfg)
        assert checkpoint_sha256(origin["source_checkpoint"]) == origin["control"].checkpoint_sha256


def test_v4_loss_requires_matching_frozen_unit_full_cursor_and_complete_supervision(tmp_path):
    with ExitStack() as stack:
        origin, old, first, _, cfg = _source_fixture(stack, tmp_path, mixed=True, loss_manifest="explicit")
        control = origin["control"]
        for unit in ("input_tokens", "row", "loss_tokens"):
            with pytest.raises(MigrationError, match="Omit train.mix_unit"):
                prepare_replay(**origin, cfg=replace(cfg, mix_unit=unit))
        with pytest.raises(MigrationError, match="fresh unbound"):
            prepare_replay(**origin, cfg=replace(cfg, saved_mix_unit="loss_tokens"))
        short = replace(control, trace_sha256=old.short_trace)
        with pytest.raises(MigrationError, match="model inputs through update 3"):
            prepare_replay(**(origin | {"control": short}), cfg=cfg)

        source = origin["source_attempt"]
        run = json.loads((source / "run.json").read_bytes())
        for effective in (None, "input_tokens"):
            case = tmp_path / f"effective-{effective}"
            case.mkdir()
            (case / "resolved_config.json").write_bytes((source / "resolved_config.json").read_bytes())
            changed = dict(run)
            if effective is None:
                del changed["mix_unit"]
            else:
                changed["mix_unit"] = effective
            (case / "run.json").write_text(json.dumps(changed))
            wrong = replace(control, run_sha256=_sha(case / "run.json"))
            with pytest.raises(MigrationError, match="token mix or effective mix_unit"):
                prepare_replay(**(origin | {"source_attempt": case, "control": wrong}), cfg=cfg)

        # Identical complete rows and AdamW state do not authorize a v4
        # input-token cursor under a historical supervision-based manifest.
        other = tmp_path / "ordinary"
        ordinary = _trainer(stack, other, cfg, old=True)
        assert ordinary.dataloader.mix_unit == "input_tokens"
        torch.testing.assert_close(_advance(ordinary), first, atol=0, rtol=0)
        assert ordinary.engine.checkpointer.save(1)
        checkpoint = other / "checkpoints/step-1"
        wrong = replace(control, checkpoint_sha256=checkpoint_sha256(checkpoint))
        with pytest.raises(MigrationError, match="v4 token mixing plan"):
            prepare_replay(**(origin | {"source_checkpoint": checkpoint, "control": wrong}), cfg=cfg)
        batch = next(ordinary.dataloader)
        batch.labels[0] = -100
        batch.loss_token_counts.sub_(1)
        with pytest.raises(MigrationError, match="masked, padded or partial row"):
            append_draw("", index=1, start=0, stop=897, stream_id="z", batch=batch)
        assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256
        assert _sha(source / "run.json") == control.run_sha256


def test_two_stream_row_samplers_are_not_interchangeable(tmp_path):
    with ExitStack() as stack:
        options, old, _, _ = _pair(stack, tmp_path, mixed=True, unit="row", fault="first_draw")
        assert old.dataloader.mix_unit == "row" and options["control"].sampler_version == 2
        with pytest.raises(ValueError, match="row sampler"):
            verify_migration(**options)


@pytest.mark.parametrize(
    "seed,unit,weighted",
    [
        (37, "row", None),
        (37, None, None),
        (9176, "row", None),
        (9176, None, None),
        pytest.param(37, "row", ("choose", (30, 10)), id="choose-as-weights"),
        pytest.param(9176, None, ("repeat", (0.5, 0.125)), id="fractional-packed-pool-repeat"),
    ],
)
def test_verified_v2_replays_the_old_draws_and_updates_across_two_grain_restores(tmp_path, seed, unit, weighted):
    _verify_row_replay(tmp_path, seed, unit, weighted, v1=False)


@pytest.mark.parametrize("weighted", [None, ("choose", (30, 10)), ("repeat", (0.5, 0.125))])
def test_pinned_v1_scalar_cursor_preserves_original_identity_and_two_grain_restores(tmp_path, weighted):
    seed = 9176 if weighted and weighted[0] == "repeat" else 37
    _verify_row_replay(tmp_path, seed, None, weighted, v1=True)


@pytest.mark.parametrize("v1", [True, False])
@pytest.mark.parametrize("weighted", [None, ("choose", (30, 10)), ("repeat", (0.5, 0.125))])
def test_packed_row_sampler_and_two_restores(tmp_path, v1, weighted):
    seed = 9176 if weighted and weighted[0] == "repeat" else 37
    _verify_row_replay(tmp_path, seed, None, weighted, v1=v1, packing="full_sample")


@pytest.mark.parametrize("v1", [True, False])
def test_packed_row_sampler_rejects_unknown_sources_and_a_final_draw_rollover(tmp_path, v1):
    with ExitStack() as stack:
        origin, old, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, packing="full_sample", seed=37, pools=("abc", "hijk"),
            weighted=("choose", (3, 1)), v1=v1, v2=not v1,
        )
        control = origin["control"]
        # Seed 37 gives zzzaaz. Only the last draw revisits a packed row.
        assert old.last_update["spans_1"] == ((1, ((0, 0, 448), (1, 0, 449))),)
        for drift in (dict(engine_sha256=None), dict(engine_sha256="a" * 64)):
            with pytest.raises(MigrationError, match="engine source"):
                prepare_replay(**(origin | {"control": replace(control, **drift)}), cfg=cfg)
        if not v1:
            with pytest.raises(MigrationError, match="v2 engine source"):
                prepare_replay(**(origin | {"control": replace(control, engine_root=None)}), cfg=cfg)
        with pytest.raises(MigrationError, match="changed shuffle"):
            prepare_replay(**origin, cfg=replace(cfg, shuffle=True))
        with pytest.raises(MigrationError, match="original DCP") as failure:
            prepare_replay(**origin, cfg=cfg)
        assert "packed stream exhausted" in str(failure.value.__cause__)
        assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256


def test_packed_row_trace_binds_the_advancing_sampler_and_distinct_document_cursor(tmp_path):
    from tests.test_grain_plan import plan
    from titaninfra.data.grain_plan import ProbeLimit

    streams = [stream(tmp_path, ["ab", "cd"] * 6, name=sid, proportion=w, pack_strategy="full_sample")
               for sid, w in zip("za", (0.75, 0.25), strict=True)]
    opts = dict(steps=3, seed=37, saved_mix_unit="row", preload_v2=True, packed_trace="a" * 64, lookahead=1)
    for change in (
        dict(packed_trace=None), dict(packed_trace="bad"), dict(shuffle=True),
        dict(preload_v2=False), dict(saved_mix_unit=None, mix_unit="row"),
    ):
        with pytest.raises(ValueError, match="preload_v2|packed_trace"):
            plan(streams, 3, 6, **(opts | change))
    replay = plan(streams, 3, 6, **opts)
    for _ in range(2):
        before = replay.snapshot()
        with pytest.raises(ProbeLimit):
            replay.plan()
        assert replay.snapshot() == before
        replay.ack(replay.advance())
    saved = json.loads(json.dumps(replay.snapshot()))
    assert saved["state"]["positions"] == {"z": [6, 0], "a": [2, 0]}
    assert replay.row_history[-1] == (2, {"z": 3, "a": 1})
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams, 3, 6, snapshot=saved, **(opts | {"packed_trace": "b" * 64}))

    # Even a resealed transition cannot claim two rows consumed one
    # complete document. The first step actually used four documents.
    anchor = saved["anchor"]
    previous = anchor["previous"]
    previous["state"]["positions"]["z"] = [1, 0]
    previous["started"]["z"] = 1
    anchor["binding"] = digest((previous, anchor["step_digest"]))
    del saved["checksum"]
    with pytest.raises(ValueError, match="stream position drift"):
        plan(streams, 3, 6, snapshot=dict(saved, checksum=digest(saved)), **opts)


@pytest.mark.parametrize("bad", [["ab"], ["ab", ""], ["abcdx"], ["a", "bcd"]])
def test_packed_row_disallows_incomplete_or_filtered_draws(tmp_path, bad):
    from tests.test_grain_plan import plan

    streams = [
        stream(tmp_path, bad, name="z", proportion=0.75, pack_strategy="full_sample"),
        stream(tmp_path, ["abcd"] * 3, name="a", proportion=0.25, pack_strategy="full_sample"),
    ]
    replay = plan(
        streams, 3, 6, steps=3, seed=37, saved_mix_unit="row", preload_v2=True, packed_trace="a" * 64,
    )
    initial = replay.snapshot()
    with pytest.raises(ValueError, match="preload_v2"):
        replay.advance()
    assert replay.snapshot() == initial


@pytest.mark.parametrize("v1", [True, False])
@pytest.mark.parametrize(
    "seed,weighted",
    [(37, None), (9176, ("choose", (3, 1))), (37, ("repeat", (1.25, 0.3125)))],
)
def test_shuffled_source_and_two_grain_restores_keep_physical_rows_and_updates(tmp_path, v1, seed, weighted):
    _verify_row_replay(tmp_path, seed, None, weighted, v1=v1, shuffle=True)


def _verify_row_replay(tmp_path, seed, unit, weighted, *, v1, shuffle=False, packing=None):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(
            stack, tmp_path, mixed=True, unit=unit, seed=seed, v1=v1, v2=not v1, weighted=weighted, packing=packing,
            **(dict(shuffle=True, pools=("abc", "hijk")) if shuffle else {}),
        )
        control, loader = options["control"], options["loader"]
        assert control.sampler_version == (1 if v1 else 2) and old.dataloader.mix_unit == "row"
        files = [options["source_attempt"] / name for name in ("run.json", "resolved_config.json")]
        original = [path.read_bytes() for path in files]
        if v1:
            run, recipe = map(json.loads, original)
            assert "mix_unit" not in run and "preload_quota" not in run and "mix_unit" not in recipe["train"]
            assert all(s["truncate_at_last_segment"] is False for s in recipe["streams"])
            state = {"dataloader": dict(token_loader_version=0, world_size=0, yielded=0)}
            dcp.load(state, checkpoint_id=options["source_checkpoint"], no_dist=True)
            assert state["dataloader"] == dict(token_loader_version=1, world_size=1, yielded=2)
        assert cfg.preload_v2 is False and cfg.saved_mix_unit is None
        assert loader.preload_v2 and loader.mix_unit == "row"
        initial = loader.state_dict()
        result = verify_migration(**options)
        assert result.control == control
        assert loader.state_dict() == initial and loader.index == loader.drawn == 0
        assert result.step == 1
        evidence, _ = grain.header(result.checkpoint)
        assert evidence["preload_v2"] is evidence["planner"]["preload_v2"] is True
        assert evidence["planner"]["key"] == loader.planner.key
        if packing:
            assert cfg.packed_trace is None
            assert evidence["packed_trace"] == loader.packed_trace == control.trace_sha256
            assert evidence["planner"]["text_admission"] == "full_sample-v1"
            assert old.dataloader._pool_rows == [7, 8]
            assert control.admitted_records == (38 if weighted and weighted[0] == "repeat" else 30)
        # The old sampler and both native restores must infer row when the
        # recipe omits the unit. A fresh multi-stream Grain run would not.
        source_cfg = replace(cfg, streams=old.dataloader.config.streams, mix_unit=None)
        if weighted:
            assert all(s.choose is None and s.repeat is None for s in cfg.streams)
            rates = [s.proportion for s in cfg.streams]
            assert [r / sum(rates) for r in rates] == old.dataloader._row_weights
            assert old.dataloader.quota_plan is None
            if weighted[0] == "repeat":
                # Both 4.5 and 5 slots round up to three complete updates.
                assert cfg.steps == 3 and old.dataloader._max_microbatches == 6
                assert old.train.steps != cfg.steps
        source = _trainer(stack, options["source_attempt"], source_cfg, old=True, attempt=2)
        assert source.engine.checkpointer.load(step=1)
        assert source.dataloader.mix_unit == "row"
        torch.testing.assert_close(_advance(source), expected, atol=0, rtol=0)

        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert resumed.transaction.selection.receipt == result.receipt
        assert resumed.dataloader.preload_v2 and resumed.dataloader.mix_unit == "row"
        assert grain.peek(resumed) == result.next_digest
        actual = _advance(resumed)
        assert actual["grad"].abs().sum() > 0 and actual["delta"].abs().sum() > 0
        assert actual["next_lr"] < actual["lr"]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert resumed.transaction.save(2)
        cursor = resumed.dataloader.state_dict()
        data = json.loads(cursor["data_plan"])
        assert data["preload_v2"] is data["planner"]["preload_v2"] is True
        assert data["planner"]["key"] == evidence["planner"]["key"]
        final = _trainer(stack, root, cfg, attempt=3)
        assert final.engine.num_completed_steps == 2 and final.engine.ntokens_seen == 3584
        assert final.dataloader.preload_v2 and final.dataloader.state_dict() == cursor
        if packing:
            assert data["packed_trace"] == final.dataloader.packed_trace == control.trace_sha256
            oracle = random.Random(seed)
            chosen = oracle.choices("za", weights=old.dataloader._row_weights, k=4)
            draws = {sid: chosen.count(sid) for sid in "za"}
            per_a = 3 if weighted and weighted[0] == "repeat" else 2
            docs = {"z": draws["z"] * 2, "a": draws["a"] * per_a}
            planner = data["planner"]
            assert planner["started"] == docs and planner["state"]["draw"] == 4
            assert planner["state"]["positions"] == {sid: [n, 0] for sid, n in docs.items()}
            assert planner["trained"] == {sid: [n * 896, n * 896, 0] for sid, n in draws.items()}
            assert planner["state"]["rng"] == json.loads(json.dumps(oracle.getstate()))
            assert final.dataloader.planner.row_history[-1] == (2, draws)
            assert grain.peek(final) == grain.peek(resumed)
        last = old.last_update if shuffle or packing else _advance(old)
        if seed == 37:
            # This sixth row distinguishes the advancing RNG from ordinary Grain.
            assert last["stream_0"].eq(1).all() and last["stream_1"].eq(0).all()
            if shuffle:
                assert last["occurrence_1"][:2] == (1, 0)
        torch.testing.assert_close(_advance(source), last, atol=0, rtol=0)
        torch.testing.assert_close(_advance(final), last, atol=0, rtol=0)
        if packing:
            assert final.dataloader.prepare_step() is None
        assert checkpoint_sha256(options["source_checkpoint"]) == control.checkpoint_sha256
        assert [path.read_bytes() for path in files] == original


def test_origin_engine_pin_detects_changed_added_and_linked_files(tmp_path):
    package = tmp_path / "titaninfra"
    (package / "data").mkdir(parents=True)
    (package / "__init__.py").touch()
    source = package / "data/token_dataloader.py"
    source.write_text("version = 1\n")
    expected = digest({
        "titaninfra/__init__.py": _sha(package / "__init__.py"),
        "titaninfra/data/token_dataloader.py": _sha(source),
    })
    assert engine_sha256(tmp_path) == expected
    source.write_text("version = 2\n")
    assert engine_sha256(tmp_path) != expected
    source.write_text("version = 1\n")
    extra = package / "extra.py"
    extra.touch()
    assert engine_sha256(tmp_path) != expected
    extra.unlink()
    extra.symlink_to(source)
    with pytest.raises(MigrationError, match="linked engine"):
        engine_sha256(tmp_path)


def test_v1_integer_and_commit_alone_are_not_proof_of_row_semantics(tmp_path):
    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, v1=True, seed=37, weighted=("choose", (3, 1))
        )
        control = origin["control"]
        for change, reason in (
            (dict(engine_sha256=None), "engine source unknown"),
            (dict(engine_sha256="0" * 64), "engine source unknown"),
            (dict(source_sha256="0" * 64), "source, admitted pool"),
            (dict(assets_sha256="0" * 64), "processor asset"),
            (dict(trace_sha256="0" * 64), "original source spans"),
            (dict(sampler_version=2), "legacy_weighted"),
            (dict(world_size=2), "single-rank"),
        ):
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(**(origin | {"control": replace(control, **change)}), cfg=cfg)

        # A resize test only needs a loader header. Such a fixture cannot
        # establish optimizer, scheduler or committed training progress.
        path = tmp_path / "header-only" / "step-1"
        path.parent.mkdir()
        dcp.save({"dataloader": dict(token_loader_version=1, world_size=1, yielded=2)}, checkpoint_id=path, no_dist=True)
        pinned = replace(control, checkpoint_sha256=checkpoint_sha256(path))
        with pytest.raises(MigrationError, match="FULL training state"):
            prepare_replay(**(origin | {"source_checkpoint": path, "control": pinned}), cfg=cfg)

        source = origin["source_attempt"]
        for i, (section, fields, reason) in enumerate((
            ("run", {"code": {"commit": "d" * 40}}, "engine source unknown"),
            ("run", {"code": {"commit": _ORIGIN_REVISION, "dirty": True}}, "engine source unknown"),
            ("run", {"git_dirty": True}, "engine source unknown"),
            ("run", {"mix_unit": "row"}, "sampling evidence"),
            ("run", {"preload_quota": {"mode": "legacy_weighted"}}, "sampling evidence"),
            ("train", {"mix_unit": "row"}, "sampling evidence"),
            ("train", {"local_batch_size": 2}, "committed training progress"),
            ("train", {"shuffle": True}, "single-rank"),
            ("stream", {"truncate_at_last_segment": True}, "sampling evidence"),
        )):
            case = tmp_path / f"v1-negative-{i}"
            case.mkdir()
            payload = json.loads((source / "resolved_config.json").read_text())
            run = json.loads((source / "run.json").read_text())
            del payload["sha256"]
            {"run": run, "train": payload["train"], "stream": payload["streams"][0]}[section].update(fields)
            checksum = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            (case / "resolved_config.json").write_text(json.dumps(dict(payload, sha256=checksum)))
            (case / "run.json").write_text(json.dumps(dict(run, resolved_config_sha256=checksum)))
            pinned = replace(control, run_sha256=_sha(case / "run.json"))
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(**(origin | {"source_attempt": case, "control": pinned}), cfg=cfg)
        assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256


def test_v2_requires_pinned_source_and_matching_destination_even_when_first_five_rows_agree(tmp_path):
    with ExitStack() as stack:
        options, _, _, cfg = _pair(stack, tmp_path, mixed=True, unit="row", seed=37)
        control = options["control"]
        source = dict(source_attempt=options["source_attempt"], source_checkpoint=options["source_checkpoint"])
        for drift in (
            dict(backend="in_memory"),
            dict(sampler_version=1),
            dict(world_size=2),
            dict(excluded_records=1),
            dict(admitted_records=control.admitted_records - 1),
            dict(run_sha256="a" * 64),
            dict(checkpoint_sha256="b" * 64),
            dict(source_sha256="c" * 64),
            dict(assets_sha256="d" * 64),
            dict(trace_sha256="e" * 64),
        ):
            with pytest.raises(MigrationError, match="original DCP"):
                prepare_replay(**source, control=replace(control, **drift), cfg=cfg)
        for drift in (
            dict(preload_v2=True),
            dict(mix_unit="input_tokens"),
            dict(saved_mix_unit="row"),
            dict(seed=cfg.seed + 1),
            dict(steps=cfg.steps + 1),
            dict(shuffle=True),
            dict(global_batch_size=1),
            dict(streams=cfg.streams[::-1]),
            dict(mode="infinite"),
            dict(validation=True),
            dict(calibration=1),
        ):
            with pytest.raises(MigrationError, match="original DCP"):
                prepare_replay(**source, control=control, cfg=replace(cfg, **drift))

        # A pinned historical manifest without an effective unit is ambiguous.
        incomplete = tmp_path / "missing-unit"
        incomplete.mkdir()
        for name in ("run.json", "resolved_config.json"):
            original = (source["source_attempt"] / name).read_bytes()
            if name == "run.json":
                run = json.loads(original)
                del run["mix_unit"]
                original = json.dumps(run).encode()
            (incomplete / name).write_bytes(original)
        with pytest.raises(MigrationError, match="mix_unit"):
            prepare_replay(
                source_attempt=incomplete,
                source_checkpoint=source["source_checkpoint"],
                control=replace(control, run_sha256=_sha(incomplete / "run.json")),
                cfg=cfg,
            )
        verified = prepare_replay(**source, control=control, cfg=cfg)
        probe = _fresh(stack, verified)
        assert probe.planner.key != options["loader"].planner.key
        with pytest.raises(MigrationError, match="sampler"):
            verify_migration(**(options | {"loader": probe}))
        assert checkpoint_sha256(source["source_checkpoint"]) == control.checkpoint_sha256


def test_v2_cannot_promote_an_uncommitted_source_draw(tmp_path):
    with ExitStack() as stack:
        options, _, _, cfg = _pair(stack, tmp_path, mixed=True, unit="row", seed=37, fault="speculative")
        with pytest.raises(MigrationError, match="committed training progress"):
            prepare_replay(
                source_attempt=options["source_attempt"],
                source_checkpoint=options["source_checkpoint"],
                control=options["control"],
                cfg=cfg,
            )


@pytest.mark.parametrize(
    "pools,weighted,steps",
    [
        pytest.param(("a", "hi"), None, 3, id="proportion-wrap-at-first-update"),
        pytest.param(("a", "hi"), ("choose", (3, 1)), 3, id="choose-wrap-at-first-update"),
        pytest.param(("a", "hi"), ("repeat", (3.75, 0.625)), 3, id="repeat-wrap-at-first-update"),
        pytest.param(("abcdefg", "hijklmno"), ("repeat", (1.0, 1.0)), 8, id="later-repeat-and-rounded-tail"),
    ],
)
def test_v2_stream_rollover_preserves_updates_and_two_native_restores(tmp_path, pools, weighted, steps):
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(
            stack, tmp_path, mixed=True, unit="row", seed=37, v2=True, pools=pools, weighted=weighted
        )
        assert old.dataloader._pool_rows == list(map(len, pools)) and cfg.steps == steps
        migration = verify_migration(**options)
        root = options["grain_attempt"]
        resumed = _trainer(stack, root, cfg, attempt=2)
        assert grain.peek(resumed) == migration.next_digest
        if steps == 3:
            # Seed 37 at 3:1 selects zz | za | az. Stream a still starts
            # from zero when z is already on its third pass.
            assert expected["occurrence_0"] == (2, 0, 0)
            assert expected["occurrence_1"] == (0, 0, 0)
            assert resumed.dataloader.committed_stream_epochs() == {"z": 2, "a": 0}

        wrapped = False
        for number in range(2, steps + 1):
            if number > 2:
                expected = _advance(old)
            actual = _advance(resumed)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            wrapped |= any(actual[f"occurrence_{slot}"][0] > 0 for slot in range(2))
            epochs = resumed.dataloader.committed_stream_epochs()
            assert epochs == pytest.approx({sid: old.dataloader.data_epochs.get(sid, 0) for sid in "za"})
            if number == steps - 1:
                assert resumed.transaction.save(number)
                saved = resumed.dataloader.state_dict()
                resumed = _trainer(stack, root, cfg, attempt=3)
                assert resumed.engine.num_completed_steps == number
                assert resumed.dataloader.state_dict() == saved
                assert resumed.dataloader.committed_stream_epochs() == epochs
        assert wrapped and resumed.engine.ntokens_seen == steps * 1792
        assert resumed.dataloader.prepare_step() is None
        if weighted and weighted[0] == "repeat":
            with pytest.raises(StopIteration):
                next(old.dataloader)
        assert checkpoint_sha256(options["source_checkpoint"]) == options["control"].checkpoint_sha256


def test_v2_wrapped_trace_requires_the_original_epoch_despite_identical_tokens(tmp_path):
    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, unit="row", seed=37, v2=True, pools=("a", "hi")
        )
        other = _trainer(stack, tmp_path / "other", cfg, old=True).dataloader
        trace = ""
        for _ in range(4):
            batch = next(other)
            (draw,) = other.last_draw
            ((index, start, stop),) = other._spans[draw.stream, draw.epoch][draw.position]
            trace = append_draw(
                trace, index=index, start=start, stop=stop, batch=batch, stream_id=cfg.streams[draw.stream].stream_id
            )
        assert trace != origin["control"].trace_sha256
        for invalid in (True, -1, 1.0, None):
            with pytest.raises(MigrationError, match="invalid stream epoch"):
                append_draw("", index=0, start=0, stop=897, batch=batch, stream_id="z", epoch=invalid)
        with pytest.raises(MigrationError, match="invalid stream epoch"):
            append_draw("", index=0, start=0, stop=897, batch=batch, epoch=1)
        control = replace(origin["control"], trace_sha256=trace)
        with pytest.raises(MigrationError, match="original source spans"):
            prepare_replay(**(origin | {"control": control}), cfg=cfg)


def test_shuffle_requires_the_entire_original_physical_trace_even_for_equal_text(tmp_path):
    with ExitStack() as stack:
        options, old, _, cfg = _pair(
            stack, tmp_path, mixed=True, unit="row", seed=37, v2=True, shuffle=True, pools=("aaa", "aaaa")
        )
        source = {k: options[k] for k in ("source_attempt", "source_checkpoint")}
        other = _trainer(stack, tmp_path / "other", cfg, old=True).dataloader
        trace = ""
        for slot in range(6):
            batch = next(other)
            (draw,) = other.last_draw
            ((index, start, stop),) = other._spans[draw.stream, draw.epoch][draw.position]
            if slot == 5:
                assert draw.epoch == 1
                index = (index + 1) % draw.pool_size
            trace = append_draw(
                trace, index=index, start=start, stop=stop, batch=batch,
                stream_id=cfg.streams[draw.stream].stream_id, epoch=draw.epoch,
            )
        control = options["control"]
        before = options["loader"].state_dict()
        for invalid in (old.short_trace, trace):
            wrong = replace(control, trace_sha256=invalid)
            with pytest.raises(MigrationError, match="original source spans"):
                prepare_replay(**source, control=wrong, cfg=cfg)
            with pytest.raises(MigrationError, match="original source spans"):
                verify_migration(**(options | {"control": wrong}))
            assert options["loader"].state_dict() == before
        for drift in (dict(shuffle=False), dict(seed=38), dict(streams=cfg.streams[::-1])):
            with pytest.raises(MigrationError, match="original DCP"):
                prepare_replay(**source, control=control, cfg=replace(cfg, **drift))
        assert verify_migration(**options).control == control
        with pytest.raises(ValueError, match="preload_v2"):
            _fresh(stack, cfg).load_state_dict(before)


def test_shuffle_rejects_truncation_in_the_undrawn_part_of_a_pinned_pool(tmp_path):
    # Seed 37 draws only two rows from stream a. A longer third document
    # would be silently shortened by the original no_pack encoder.
    order = list(range(4))
    random.Random(37 + 131).shuffle(order)
    records = list("hijk")
    records[order[-1]] *= 2
    with ExitStack() as stack:
        original, old, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, unit="row", seed=37, v2=True, shuffle=True, pools=("abc", records)
        )
        assert old.dataloader._pool_rows == [3, 4] and original["control"].excluded_records == 0
        with pytest.raises(MigrationError, match="shuffled source admission.*unfiltered full-width"):
            prepare_replay(**original, cfg=cfg)


def test_weighted_replay_protects_archived_engine_before_resolving_source_pools(tmp_path, monkeypatch):
    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, packing="full_sample", seed=37, v2=True, weighted=("choose", (30, 10)),
        )
        control = origin["control"]
        # Legacy weighted replay opens the indexed streams before building a Grain loader.
        cold = control.engine_root / "titaninfra" / "data" / "cache"
        monkeypatch.setenv("XDG_CACHE_HOME", str(cold))
        with pytest.raises(MigrationError, match="cache overlaps the original archive"):
            prepare_replay(**origin, cfg=cfg)
        assert not cold.exists()
        assert engine_sha256(control.engine_root) == control.engine_sha256


def test_weighted_source_requires_the_legacy_receipt_and_validated_pool_lengths(tmp_path):
    with ExitStack() as stack:
        origin, _, _, _, cfg = _source_fixture(
            stack, tmp_path, mixed=True, unit="row", seed=37, v2=True, weighted=("repeat", (0.5, 0.125))
        )
        source = origin["source_attempt"]
        run = json.loads((source / "run.json").read_text())
        quota = run["preload_quota"]
        assert quota == dict(mode="legacy_weighted", steps=3, cursor_version_loaded=2)
        for index, (evidence, reason) in enumerate((
            (None, "legacy_weighted"),
            (dict(quota, mode="finite_records"), "legacy_weighted"),
            (dict(quota, cursor_version_loaded=5), "legacy_weighted"),
            (dict(quota, steps=4), "training horizon"),
        )):
            case = tmp_path / f"quota-{index}"
            case.mkdir()
            (case / "resolved_config.json").write_bytes((source / "resolved_config.json").read_bytes())
            (case / "run.json").write_text(json.dumps(dict(run, preload_quota=evidence)))
            pinned = replace(origin["control"], run_sha256=_sha(case / "run.json"))
            with pytest.raises(MigrationError, match=reason):
                prepare_replay(
                    cfg=cfg, source_attempt=case, source_checkpoint=origin["source_checkpoint"], control=pinned
                )
        with pytest.raises(MigrationError, match="legacy_weighted"):
            prepare_replay(**origin, cfg=replace(cfg, mix_unit="input_tokens"))
        with pytest.raises(MigrationError, match="training horizon"):
            prepare_replay(**origin, cfg=replace(cfg, steps=4))
        with pytest.raises(MigrationError, match="source, admitted pool"):
            control = replace(origin["control"], source_sha256="0" * 64)
            prepare_replay(**(origin | {"control": control}), cfg=cfg)
        bound = prepare_replay(**origin, cfg=replace(cfg, steps=None))
        assert bound.steps == 3 and bound.preload_v2 is True
        assert tuple(s.proportion for s in bound.streams) == (3.5 / 4.5, 1.0 / 4.5)
        assert tuple(s.repeat for s in cfg.streams) == (0.5, 0.125)


def test_v2_row_sampler_rejected_even_when_prefix_and_next_update_match(tmp_path):
    # 3:1, seed 37. The advancing v2 RNG draws zz | za | az, while Grain's
    # per-draw seeds give zz | za | aa. The first five inputs agree.
    with ExitStack() as stack:
        options, old, expected, cfg = _pair(stack, tmp_path, mixed=True, unit="row", seed=37)
        assert options["control"].sampler_version == 2
        initial = options["loader"].state_dict()
        with pytest.raises(ValueError, match="row sampler"):
            verify_migration(**options)
        assert options["loader"].state_dict() == initial
        assert options["loader"].drawn == options["loader"].index == 0

        # Compare independent native restores. Neither loader consumes the other's checkpoint.
        source = _trainer(stack, options["source_attempt"], replace(cfg, mix_unit=None), old=True, attempt=2)
        assert source.engine.checkpointer.load(step=1)
        assert source.dataloader.mix_unit == "row"
        resumed = _trainer(stack, options["grain_attempt"], cfg, attempt=2)
        assert resumed.dataloader.mix_unit == "row"
        assert expected["stream_0"].eq(0).all() and expected["stream_1"].eq(1).all()
        torch.testing.assert_close(_advance(source), expected, atol=0, rtol=0)
        torch.testing.assert_close(_advance(resumed), expected, atol=0, rtol=0)
        assert resumed.transaction.save(2)
        final = _trainer(stack, options["grain_attempt"], cfg, attempt=3)
        assert final.engine.num_completed_steps == 2
        assert final.dataloader.state_dict() == resumed.dataloader.state_dict()

        legacy = _advance(old)
        torch.testing.assert_close(_advance(source), legacy, atol=0, rtol=0)
        native = _advance(final)
        assert legacy["stream_0"].eq(1).all() and native["stream_0"].eq(1).all()
        assert torch.equal(legacy["input_0"], native["input_0"])
        assert legacy["stream_1"].eq(0).all() and native["stream_1"].eq(1).all()
        for field in ("input_1", "target_1", "grad", "delta"):
            assert not torch.equal(legacy[field], native[field])
        assert checkpoint_sha256(options["source_checkpoint"]) == options["control"].checkpoint_sha256


def test_v4_cannot_reinterpret_a_different_committed_cursor(tmp_path):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path, mixed=True)
        original = options.pop("source_checkpoint")
        control = options.pop("control")
        state = {
            "dataloader": {"token_loader_version": 0, "world_size": 0, "yielded": 0},
            "train_state": {"step": 0, "ntokens_seen": 0},
            "lr_scheduler": {"last_epoch": 0},
        }
        dcp.load(state, checkpoint_id=original, no_dist=True)
        cursor = state["dataloader"]["yielded"]
        unit, shuffle, seed, snapshot = cursor[5]
        for variant, version, yielded, reason in (
            ("implicit-row", 2, cursor[:4], "sampler version"),
            ("loss", 4, (*cursor[:5], ("loss_tokens", shuffle, seed, snapshot)), "v4 token mixing plan"),
            ("seed", 4, (*cursor[:5], (unit, shuffle, seed + 1, snapshot)), "v4 token mixing plan"),
            ("snapshot", 4, (*cursor[:5], (unit, shuffle, seed, "0" * 64)), "v4 token mixing plan"),
            ("lookahead", 4, (cursor[0] + 1, *cursor[1:]), "committed training progress"),
        ):
            # Fresh negative fixtures. A valid file hash must not authorize an
            # incompatible sampling plan, even on equal-length unmasked inputs.
            path = tmp_path / variant / "step-1"
            path.parent.mkdir()
            state["dataloader"].update(token_loader_version=version, yielded=yielded)
            dcp.save(state, checkpoint_id=path, no_dist=True)
            pinned = replace(control, checkpoint_sha256=checkpoint_sha256(path))
            with pytest.raises(ValueError, match=reason):
                verify_migration(**options, control=pinned, source_checkpoint=path)
        assert checkpoint_sha256(original) == control.checkpoint_sha256


def test_v4_requires_ordered_stream_evidence_and_restores_the_probe(tmp_path):
    with ExitStack() as stack:
        options, _, _, cfg = _pair(stack, tmp_path, mixed=True)
        control = options.pop("control")
        loader = options["loader"]
        initial = loader.state_dict()
        source = _trainer(stack, tmp_path / "control", cfg, old=True).dataloader
        trace = ""
        for _ in range(4):
            batch = next(source)
            (draw,) = source.last_draw
            ((index, start, stop),) = source._spans[draw.stream, draw.epoch][draw.position]
            trace = append_draw(
                trace,
                index=index,
                start=start,
                stop=stop,
                batch=batch,
                stream_id=cfg.streams[1 - draw.stream].stream_id,
            )
        with pytest.raises(ValueError, match="original source spans"):
            verify_migration(**options, control=replace(control, trace_sha256=trace))
        assert loader.state_dict() == initial and loader.index == loader.drawn == 0
        sources = [(s.stream_id, _sha(s.local), source._pool_rows[i]) for i, s in enumerate(cfg.streams)]
        with pytest.raises(ValueError, match="source, admitted pool"):
            verify_migration(**options, control=replace(control, source_sha256=digest(sources[::-1])))
        # A valid probe can still be made after rejection without a fresh cursor.
        assert verify_migration(**options, control=control).step == 1


@pytest.mark.parametrize(
    ("fault", "match"), [("speculative", "committed training progress"), ("weights", "training state differs")]
)
def test_real_dcp_mismatch(tmp_path, fault, match):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path, fault=fault)
        with pytest.raises(ValueError, match=match):
            verify_migration(**options)


def test_unproven_continuity_keeps_the_original(tmp_path):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path)
        control = options.pop("control")
        for drift in (
            dict(backend="torchtitan"),
            dict(sampler_version=1),
            dict(world_size=2),
            dict(excluded_records=1),
            dict(run_sha256="a" * 64),
            dict(checkpoint_sha256="b" * 64),
            dict(source_sha256="c" * 64),
            dict(assets_sha256="d" * 64),
            dict(trace_sha256="e" * 64),
        ):
            with pytest.raises(ValueError, match="original DCP"):
                verify_migration(**options, control=replace(control, **drift))
        path = options["source_attempt"] / "resolved_config.json"
        data = json.loads(path.read_text())
        data["train"]["steps"] += 1
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="resolved configuration"):
            verify_migration(**options, control=control)
        assert checkpoint_sha256(options["source_checkpoint"]) == control.checkpoint_sha256


def test_valid_hashes_do_not_authorize_reinterpreting_historical_inputs(tmp_path):
    with ExitStack() as stack:
        options, *_ = _pair(stack, tmp_path)
        src = options.pop("source_attempt")
        control = options.pop("control")
        for i, (section, fields, error) in enumerate(
            (
                ("streams", {"choose": 3}, "weighted choose"),
                ("streams", {"repeat": 0.5}, "packed-pool repeat"),
                ("streams", {"cache_policy": "auto"}, "cache_policy"),
                ("train", {"prefetch_factor": 2}, "prefetch_factor"),
                ("train", {"mix_unit": "loss_tokens"}, "token mix"),
                ("train", {"data_backend": "torchtitan"}, "ambiguous"),
                ("model", {"pp": 2}, "topology"),
                ("train", {"steps": 4}, "recipe changed"),
            )
        ):
            payload = json.loads((src / "resolved_config.json").read_text())
            owner = payload["streams"][0] if section == "streams" else payload[section]
            owner.update(fields)
            case = _manifest_copy(src, tmp_path / f"schema-{i}", payload)
            pinned = replace(control, run_sha256=_sha(case / "run.json"))
            with pytest.raises(ValueError, match=error):
                verify_migration(**options, control=pinned, source_attempt=case)
