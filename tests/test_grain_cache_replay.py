"""Encoded SFT residency must be invisible to Grain planning, CE, AdamW and DCP."""

import json
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.distributed.spmd_types import set_current_spmd_mesh

from tests import test_grain_mixed_stream_resume as mixed
from tests import test_grain_unified_mix_monitoring as monitoring
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_inline_reuse import _observe
from tests.test_grain_unified_mix import IDS, messages
from titaninfra.data import grain_workers

_ROOM = 1 << 40


def test_text_cache_eligibility_preserves_historical_processor_identity():
    """processor_key hashes the exact class source, including comments."""
    import inspect
    from hashlib import sha256

    from tokenizers import Tokenizer, models

    from titaninfra.engine.grain import Text, _Qwen3EosOnly

    tokenizer = Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
    hf = SimpleNamespace(backend_tokenizer=tokenizer, bos_token_id=1, eos_token_id=2)
    config = SimpleNamespace(data_type="text")
    for cls, digest in (
        (Text, "dae74e5417c381b43373d6fa197d79ac0e670cba6124a0ea79ff9cdee1e548ae"),
        (_Qwen3EosOnly, "9571e1ec698b0b94e37068623415f5b8c808b58ff7d2333900ddb7cd0c67a2d9"),
    ):
        assert sha256(inspect.getsource(cls).encode()).hexdigest() == digest
        stream = SimpleNamespace(config=config, tokenizer=cls(hf))
        assert grain_workers._record_encoder(stream) is tokenizer

    class Augmented(Text):
        pass

    assert grain_workers._record_encoder(SimpleNamespace(config=config, tokenizer=Augmented(hf))) is None


def _check_coverage(stats, ids):
    assert set(stats["cache"]) == set(ids)
    for row in stats["cache"].values():
        count = row["records"]
        assert 0 <= count <= row["source_records"]
        assert bool(row["resident_bytes"]) == bool(count)
        expected = "none" if not count else "full" if count == row["source_records"] else "partial"
        assert row["coverage"] == expected and row["reason"]
    for key in ("records", "resident_bytes", "hits", "misses", "evictions"):
        assert stats["budget"]["cache_" + key] == sum(row[key] for row in stats["cache"].values())


def _run(root, cfg, *, available=_ROOM, capacity=None):
    root.mkdir()
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setenv("LOCAL_WORLD_SIZE", "1")
        patch.setenv("LOCAL_RANK", "0")
        patch.setattr(grain_workers, "_available_host_bytes", lambda: available)
        if capacity is not None:
            patch.setattr(grain_workers, "_record_capacity", lambda *args, **kwargs: capacity)
        _, encoded = _observe(patch)
        torch.manual_seed(73)
        trainer = monitoring._start(stack, root, cfg, 1)
        loader = trainer.dataloader
        assert loader.mix_unit == ("row" if loader.auto else "input_tokens")
        trace = []
        for index in range(loader.main_steps):
            cursor = loader.state_dict()
            unit = loader.prepare_step()
            assert loader.state_dict() == cursor and unit.step == index
            supervision = []
            for batch in loader.batches:
                loss = batch.as_input_dict()["loss_kwargs"]
                supervision.append(
                    (batch.positions.tolist(), loss["stream_ids"].tolist(), loss["loss_weights"].tolist())
                )
            # The fixture executes weighted CE and checks each stream against
            # observed labels before returning inputs, labels and padding.
            data, grad, params = monitoring._advance(trainer)
            assert loader.state_dict() != cursor
            trace.append((cursor, unit, supervision, data, grad.tolist(), params.tolist(), loader.state_dict()))
        if loader.auto:
            for sid, expected in zip(IDS, (10, 8), strict=True):
                assert sum(step[1].per_stream[sid].trajectories for step in trace) == expected
        assert any(step[1].global_loss_tokens < step[1].global_input_tokens for step in trace)
        stats = loader.worker_stats
        _check_coverage(stats, IDS)
        return trace, encoded, stats


@pytest.mark.parametrize("schedule", ["repeat", "proportion"])
def test_shuffled_sft_cache_preserves_plan_supervision_and_commits(tmp_path, mtp_mesh, schedule):
    # Two different prompt lengths and thinking masks. Each stream has
    # only four source records, so the scheduled updates must reuse rows.
    cfg = messages(tmp_path, n=4)
    if schedule == "repeat":
        streams = [
            stream.model_copy(update={"proportion": None, "repeat": repeat})
            for stream, repeat in zip(cfg.streams, (2.5, 2.0), strict=True)
        ]
        cfg = replace(cfg, streams=streams, steps=None, shuffle=True)
    else:
        cfg = replace(cfg, mode="infinite", shuffle=True)

    control, uncached, cold = _run(tmp_path / "cold", cfg, available=0)
    assert cold["budget"]["cache_hits"] == cold["budget"]["cache_resident_bytes"] == 0
    assert all(row["coverage"] == "none" and row["reason"] == "no_headroom" for row in cold["cache"].values())
    full, encoded, stats = _run(tmp_path / "warm", cfg)
    warm = stats["budget"]
    assert full == control
    assert set(encoded) == set(uncached) and len(encoded) < len(uncached)
    assert (8 << 20) < warm["cache_capacity_bytes"] <= _ROOM // 4
    assert warm["cache_hits"] > 0 and warm["cache_evictions"] == 0
    for sid in IDS:
        assert stats["cache"][sid]["coverage"] == "full"
        assert stats["cache"][sid]["hits"] > 0
        assert sum(x.startswith(sid + "-") for x in encoded) < sum(x.startswith(sid + "-") for x in uncached)
    # Derive the limit from actual entries so that one fewer byte forces
    # eviction without assuming a tokenizer-specific payload size.
    capacity = warm["cache_resident_bytes"] - 1
    limited, _, stats = _run(tmp_path / "limited", cfg, capacity=capacity)
    pressure = stats["budget"]
    assert limited == control
    assert pressure["cache_evictions"] > 0
    assert 0 < pressure["cache_resident_bytes"] <= pressure["cache_capacity_bytes"] <= capacity
    assert any(row["coverage"] == "partial" and row["reason"] == "evicted" for row in stats["cache"].values())


def test_worker_report_reads_live_grain_properties_only_on_rank_zero(tmp_path, mtp_mesh, monkeypatch):
    from titaninfra.checkpointing.grain import GrainPhases
    from titaninfra.engine import pretrain

    reports = []
    monkeypatch.setattr(pretrain.logger, "info", lambda fmt, *args: reports.append(fmt % args))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM)
    cfg = replace(messages(tmp_path, n=4), mode="infinite", shuffle=True)
    with ExitStack() as stack:
        trainer = monitoring._start(stack, tmp_path, cfg, 1)
        monitoring._advance(trainer)
        loader = trainer.dataloader
        before = loader.state_dict()
        reports.clear()
        monkeypatch.setenv("RANK", "1")
        pretrain._log_worker_stats(trainer)
        assert not reports
        monkeypatch.setenv("RANK", "0")
        pretrain._log_worker_stats(trainer)
        prefix = "DATA_PIPELINE_STATS="
        assert len(reports) == 1 and reports[0].startswith(prefix)
        snapshot = json.loads(reports[0][len(prefix) :])
        assert snapshot["cache"] == loader.worker_stats["cache"]
        _check_coverage(snapshot, IDS)
        assert snapshot["budget"]["cache_records"] > 0
        main = SimpleNamespace(auto=True, cfg=loader.cfg, worker_stats={"cache": {}})
        phases = GrainPhases(loader, main)
        pretrain._log_worker_stats(SimpleNamespace(dataloader=phases))
        assert len(reports) == 2 and reports[1].startswith(prefix)
        assert json.loads(reports[1][len(prefix) :]) == {"calibration": snapshot, "main": main.worker_stats}
        assert loader.state_dict() == before


def test_mixed_streams_share_one_budget_without_moving_the_cursor(tmp_path, mtp_mesh):
    cfg = replace(messages(tmp_path, n=4), mode="infinite", shuffle=True)
    full, encoded, stats = _run(tmp_path / "full", cfg)
    # Equal byte shares fit all four shorter prompts but only some longer ones.
    small, large = sorted(IDS, key=lambda sid: stats["cache"][sid]["resident_bytes"])
    capacity = len(IDS) * stats["cache"][small]["resident_bytes"]
    mixed_trace, actual, limited = _run(tmp_path / "mixed", cfg, capacity=capacity)
    assert mixed_trace == full and set(actual) == set(encoded)
    short, long = limited["cache"][small], limited["cache"][large]
    assert short["coverage"] == "full" and short["hits"] > 0 and short["evictions"] == 0
    assert long["coverage"] == "partial" and long["evictions"] > 0
    assert short["capacity_bytes"] == long["capacity_bytes"] == capacity // len(IDS)
    assert limited["budget"]["cache_resident_bytes"] <= capacity


def test_reopened_sft_shares_host_budget_and_rebuilds_its_own_cache(tmp_path, mtp_mesh, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM)
    cfg = replace(messages(tmp_path, n=8), shuffle=True)
    with ExitStack() as stack:
        live = monitoring._start(stack, tmp_path, cfg, 1)
        monitoring._advance(live)
        assert live.transaction.save(1)
        original = live.dataloader.worker_stats["budget"]
        assert original["cache_hits"] > 0
        with ExitStack() as restart:
            resumed = monitoring._start(restart, tmp_path, cfg, 2)
            a, b = (t.dataloader.worker_stats["budget"] for t in (live, resumed))
            assert a["cache_capacity_bytes"] > 0 and b["cache_capacity_bytes"] > 0
            assert a["cache_capacity_bytes"] + b["cache_capacity_bytes"] <= original["cache_capacity_bytes"]
            # DCP has probed the next batch on the new reader. Its payloads
            # were re-encoded locally, never borrowed from the saved cursor.
            assert b["cache_misses"] > 0 and b["cache_resident_bytes"] > 0
            assert resumed.dataloader.state_dict() == live.dataloader.state_dict()
            batch, grad, weight = monitoring._advance(live)
            replay, replay_grad, replay_weight = monitoring._advance(resumed)
            assert batch == replay and torch.equal(grad, replay_grad) and torch.equal(weight, replay_weight)
            assert resumed.dataloader.state_dict() == live.dataloader.state_dict()
        assert live.dataloader.worker_stats["budget"]["cache_capacity_bytes"] == original["cache_capacity_bytes"]


def _worker(rank, root, cfg, steps):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        axes = init_device_mesh("cpu", (2, 1, 1), mesh_dim_names=("dp", "cp", "tp"))
        with set_current_spmd_mesh(axes), pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
            patch.setenv("LOCAL_WORLD_SIZE", "2")
            patch.setenv("LOCAL_RANK", str(rank))
            # DP0 has no headroom. DP1 can reuse its local SFT probes.
            patch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM if rank else 0)
            torch.manual_seed(73)
            width = len(steps[0][1][0])
            active = replace(cfg, num_workers=1)
            live = mixed._start(stack, root, active, axes["dp"], width, 1)
            ref = torch.nn.Parameter(live.engine.model_parts[0].table.weight.detach().clone())
            opt = torch.optim.AdamW([ref], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

            def expected(rows):
                opt.zero_grad()
                n, loss, stats = mixed._expected(ref, rows)
                loss.backward()
                opt.step()
                return n, float(loss.detach()), stats, ref.grad, ref.detach()

            mixed._advance(live, steps[0], expected(steps[0]))
            committed = live.dataloader.state_dict()
            assert live.transaction.save(1)
            stats = live.dataloader.worker_stats
            _check_coverage(stats, ("sft", "cpt"))
            sft = stats["cache"]["sft"]
            assert sft["coverage"] == ("partial" if rank else "none")
            assert stats["cache"]["cpt"]["coverage"] == "none"
            hits = [None, None]
            dist.all_gather_object(hits, sft["hits"])
            assert hits[0] == 0 < hits[1]
            # Force a cold DCP restore even when its next-update check
            # eagerly materializes the next batch.
            patch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
            resumed = mixed._start(stack, root, cfg, axes["dp"], width, 2)
            assert resumed.dataloader.state_dict() == committed == live.dataloader.state_dict()
            before = ref.detach().clone()
            oracle = expected(steps[1])
            assert not torch.equal(before, ref)
            assert mixed._advance(live, steps[1], oracle) == mixed._advance(resumed, steps[1], oracle)
            assert resumed.dataloader.state_dict() == live.dataloader.state_dict() != committed
            restored = resumed.dataloader.worker_stats
            budget = restored["budget"]
            assert budget["cache_capacity_bytes"] == budget["cache_resident_bytes"] == budget["cache_hits"] == 0
            _check_coverage(restored, ("sft", "cpt"))
            for row in restored["cache"].values():
                assert row["coverage"] == "none" and row["reason"] == "no_headroom"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_asymmetric_sft_cache_hits_and_cold_dcp_next_update(tmp_path):
    cfg, steps = mixed._sources(tmp_path)
    torch.multiprocessing.spawn(_worker, args=(tmp_path, cfg, steps), nprocs=2)
