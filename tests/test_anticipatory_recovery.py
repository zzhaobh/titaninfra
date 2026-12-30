"""Fault injection for a small, replicated DP2 probe. No production feature is enabled."""

from __future__ import annotations

import json
import pickle
import random
from contextlib import closing
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.moe")

from tests.test_anticipatory_routing import _read, _rng, _router, _Text  # noqa: E402
from titaninfra.checkpointing import grain as checkpoint  # noqa: E402
from titaninfra.config import StreamConfig  # noqa: E402
from titaninfra.data.grain_loader import GrainLoader  # noqa: E402
from titaninfra.data.grain_packing import digest, tensor_id  # noqa: E402
from titaninfra.engine.grain import loss_stats  # noqa: E402
from titaninfra.models.expert_replay.anticipatory import RouteWindow  # noqa: E402
from titaninfra.monitoring.loss_spike import LossSpike, PretrainingLoss  # noqa: E402

# Each six-character record produces exactly five causal labels. The first
# token uniquely identifies the record and never equals 'a' or 'b'.
_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*"


def _reader(root: Path):
    stream = StreamConfig(
        local=str(root / "train.jsonl"),
        stream_id="train",
        tokenizer_name="probe",
        add_bos_eos=False,
        pack_strategy="hard_truncate",
    )
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[_Text],
        asset_files=[(__file__,)],
        label_vocab_size=128,
        global_batch_size=2,
        steps=21,
        shuffle=False,
        lookahead=1,
        mode="infinite",
        moe=True,
        moe_world_size=2,
    )
    return closing(
        cfg.build(
            dp_world_size=2,
            dp_rank=dist.get_rank(),
            tokenizer=None,
            vision_processor=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )
    )


class _SmallMoE(nn.Module):
    """Three linear experts with a real TT top-2 gate and a predictable rank crossing."""

    def __init__(self):
        super().__init__()
        self.router = _router()
        self.experts = nn.Parameter(torch.zeros(3, 3, 128))
        with torch.no_grad():
            # Feature zero is dormant for the first 16 updates. On the first
            # 'b' batch, CE pushes expert zero below expert two for that feature.
            self.router.gate.weight[:, 0] = torch.tensor([0.0001, 1.0, 0.0])
            self.experts[0, 0, ord("b")] = -1.0
            self.experts[2, 0, ord("b")] = 1.0
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        x = F.one_hot(batch.input.ne(ord("b")).long(), 3).float()
        weights, ids, _ = self.router(x, padding_mask_T=batch.padding_mask)
        self.ids = ids.detach().clone()
        outputs = torch.einsum("th,tkhv->tkv", x, self.experts[ids])
        logits = (outputs * weights.unsqueeze(-1)).sum(dim=1)
        # A deterministic replay must also restore all three rank-local RNGs.
        noise = random.random() + np.random.random() + torch.rand_like(logits)
        return logits + noise * 1e-4


def _seal(path: Path) -> str:
    return digest({p.name: checkpoint.checksum(p) for p in path.iterdir() if p.is_file()})


def _cpu_rng():
    # The probe does not acquire CUDA even when a CUDA build is installed.
    with patch.object(torch.cuda, "is_available", return_value=False):
        return checkpoint.capture()


class _Trial:
    def __init__(self, live):
        self.live = live
        self.group = live.group
        self.model = _SmallMoE()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.02, momentum=0.2)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.99)
        self.monitor = PretrainingLoss()
        self.records = []

    @property
    def step(self) -> int:
        return self.scheduler.last_epoch

    def _momentum(self):
        return {name: self.optimizer.state[p]["momentum_buffer"] for name, p in self.model.named_parameters()}

    def identity(self):
        return {
            "step": self.step,
            "scheduler": self.scheduler.state_dict(),
            "lr": self.optimizer.param_groups[0]["lr"],
            "weights": {k: tensor_id(v) for k, v in self.model.state_dict().items()},
            "momentum": {k: tensor_id(v) for k, v in self._momentum().items()},
            "usage": tensor_id(self.model.router.tokens_per_expert_E),
            "cursor": sha256(self.live.state_dict()["data_plan"]).hexdigest(),
            "history": self.monitor.state_dict(),
            "rng": sha256(repr(_rng()).encode()).hexdigest(),
            "records": self.records.copy(),
        }

    def commit_origin(self, path: Path):
        assert self.step == self.live.index == self.monitor.step == 16
        # Named tensors and optimizer moments go through real DCP. The
        # auxiliary bytes are a local test envelope, not a Grain FULL receipt.
        extra = dict(
            cursor=self.live.state_dict(),
            records=self.records,
            monitor=self.monitor.state_dict(),
            scheduler=self.scheduler.state_dict(),
            group=self.optimizer.state_dict()["param_groups"],
            rng=self.group.collect(_cpu_rng),
            counts=self.group.collect(lambda: self.model.router.tokens_per_expert_E.tolist()),
        )
        dcp.save(
            {"weights": self.model.state_dict(), "momentum": self._momentum(), "extra": pickle.dumps(extra)},
            checkpoint_id=path,
        )
        dist.barrier()
        return self.group.agree(lambda: _seal(path))

    def restore(self, path: Path, expected: str, future):
        assert self.group.agree(lambda: _seal(path)) == expected
        restored = {
            "weights": self.model.state_dict(),
            "momentum": {name: torch.empty_like(p) for name, p in self.model.named_parameters()},
            "extra": b"",
        }
        dcp.load(restored, checkpoint_id=path)
        self.model.load_state_dict(restored["weights"])
        extra = pickle.loads(restored["extra"])
        slots = {
            i: {"momentum_buffer": restored["momentum"][name]}
            for i, (name, _) in enumerate(self.model.named_parameters())
        }
        self.optimizer.load_state_dict({"state": slots, "param_groups": extra["group"]})
        self.scheduler.load_state_dict(extra["scheduler"])
        self.model.router.tokens_per_expert_E.copy_(torch.tensor(extra["counts"][self.group.rank]))
        self.live.load_state_dict(extra["cursor"])
        future.load_state_dict(extra["cursor"])
        self.monitor = PretrainingLoss.restore(extra["monitor"], committed_step=self.live.index)
        self.records = extra["records"]
        checkpoint.restore(extra["rng"], self.group.rank)
        # Advance the independent reader to the first prediction target.
        first, _ = _read(future)
        future.commit(first.step)
        assert self.step == self.live.index == 16 and future.index == 17

    def advance(self, window: RouteWindow | None = None, *, inject: bool = False):
        update, batch = _read(self.live)
        assert self.step == update.step and update.rank_losses == (5, 5)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(batch) if window is None else window.forward(self.step, update, batch)
        if inject and self.group.rank == 1:
            logits = logits - 40.0 * F.one_hot(batch.labels, 128)
        loss = F.cross_entropy(logits, batch.labels, reduction="sum") / update.global_loss_tokens
        parts = self.group.collect(lambda: (float(loss.detach()), int(batch.loss_token_counts)))
        global_ce, _ = loss_stats(parts, update.global_loss_tokens)
        pending, spike = self.group.agree(
            lambda: self.monitor.observe(
                step=self.step + 1,
                global_ce=global_ce,
                loss_tokens=update.global_loss_tokens,
            )
        )
        if spike:
            assert inject and self.step == self.monitor.step == self.live.index == 17
            assert parts[1][0] > parts[0][0] + 15.0
            return spike
        assert not inject
        loss.backward()
        # The local loss already uses the global token denominator.
        for p in self.model.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        self.optimizer.step()
        self.scheduler.step()
        self.live.commit(update.step)
        if window is not None:
            window.commit(cursor_step=self.live.index, scheduler_step=self.step)
        self.records += sorted(self.group.collect(lambda: int(batch.input[0])))
        self.monitor = pending
        return None


def _inject(root):
    with _reader(root) as live:
        trial = _Trial(live)
        for _ in range(16):
            assert trial.advance() is None
        assert trial.model.calls == 16
        committed = trial.identity()
        origin = trial.commit_origin(root / "origin")
        assert trial.advance() is None
        old = trial.model.ids[1:].tolist()
        unchanged = trial.identity()
        signal = trial.advance(inject=True)
        assert signal is not None and signal.step == 18 and signal.loss_tokens == 10
        assert trial.model.calls == 18
        for key, value in trial.identity().items():
            if key not in ("usage", "rng"):
                assert value == unchanged[key]
        native = trial.model.ids[1:].tolist()
        assert old != native
        # This side record drives recovery. No predicted IDs are persisted.
        # The native observations are retained separately as a test oracle.
        trial.group.leader(
            lambda: (root / "response.json").write_text(json.dumps({"origin": origin, "signal": asdict(signal)}))
        )
        (root / f"observed-{trial.group.rank}.json").write_text(
            json.dumps({"old": old, "native": native, "committed": committed})
        )


def _recover(root, *, fail=False):
    rank = dist.get_rank()
    trigger = json.loads((root / "response.json").read_text())
    observed = json.loads((root / f"observed-{rank}.json").read_text())
    with _reader(root) as live, _reader(root) as future:
        trial = _Trial(live)
        trial.restore(root / "origin", trigger["origin"], future)
        start = trial.identity()
        assert json.loads(json.dumps(start)) == observed["committed"]
        window = RouteWindow(
            trial.model,
            LossSpike(**trigger["signal"]),
            stage="pretrain",
            ready_sha256=trigger["origin"],
            version=trial.step,
            cursor_step=live.index,
            scheduler_step=trial.step,
        )
        predictions = 0
        while not window.done:
            if window.needs_lookahead:
                before = trial.identity()
                future_update, future_batch = _read(future)
                window.lookahead(trial.step, future_update, future_batch)
                future.commit(future_update.step)
                predictions += 1
                assert trial.identity() == before
            if fail and trial.step == 18:
                # Rank one sees a changed token order. Both ranks must reject
                # before another forward, backward, slot mutation or commit.
                before = trial.identity()
                update, batch = _read(live)
                stale = replace(batch, positions=batch.positions.roll(1)) if rank == 1 else batch
                with pytest.raises(ValueError, match="rank 1: ValueError: missing or stale route"):
                    window.forward(trial.step, update, stale)
                assert trial.model.calls == 2 and trial.identity() == before

                # Restore the genuine batch, but swap two valid expert IDs
                # in the rank-local cache. No peer may enter its live model.
                if rank == 1:
                    ids = window._predictions[trial.step].visits[0].ids
                    ids[0] = ids[0].flip(0)
                with pytest.raises(ValueError, match="rank 1: ValueError: missing or stale route"):
                    window.forward(trial.step, update, batch)
                assert trial.model.calls == 2 and trial.identity() == before
                return start, before

            assert trial.advance(window) is None
            if trial.step == 18:
                assert trial.model.ids[1:].tolist() == observed["old"] != observed["native"]
                after_spike = trial.identity()

        assert not window.needs_lookahead and not window._predictions
        assert predictions == 3 and trial.step == 20 and trial.model.calls == 4
        assert trial.advance() is None
        assert trial.model.calls == 5 and trial.step == 21
        expected = [ord(c) for c in _IDS[:42]]
        assert trial.records == [v for i in range(0, 42, 2) for v in sorted(expected[i : i + 2])]
        assert len(set(trial.records)) == 42
        end = trial.identity()
        trial.group.agree(lambda: (end["weights"], end["momentum"], end["cursor"], end["history"]))
        assert len(set(trial.group.collect(lambda: end["rng"]))) == 2
        return start, after_spike, end


def _worker(rank, root, attempt):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(root / f"store-{attempt}").as_uri(),
        timeout=timedelta(seconds=90),
    )
    try:
        torch.random.default_generator.manual_seed(800 * attempt + rank)
        np.random.seed(900 * attempt + rank)
        random.seed(1000 * attempt + rank)
        baseline = root / f"baseline-{rank}.json"
        if attempt == 1:
            _inject(root)
            expected = _recover(root)
            assert _recover(root, fail=True) == expected[:2]
            baseline.write_text(json.dumps(expected, sort_keys=True))
        else:
            # The old process group, caches, optimizer and all readers are gone.
            restarted = _recover(root)
            assert json.dumps(restarted, sort_keys=True) == baseline.read_text()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_dp2_spike_restores_dcp_and_grain_then_rebuilds_after_one_rank_rejects_stale_routes(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        "".join(json.dumps({"text": name + ("a" if i < 32 else "b") * 5}) + "\n" for i, name in enumerate(_IDS))
    )
    for attempt in (1, 2):
        torch.multiprocessing.spawn(_worker, args=(tmp_path, attempt), nprocs=2, join=True)
