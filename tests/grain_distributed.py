"""torchrun sequentially with 4, 3, 2 ranks; pass train directory and shared scratch directory."""

import json
import os
import sys
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from tokenizers import Tokenizer

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_loader import GrainLoader

ASSET = "tests/fixtures/tokenizers/qwen3/tokenizer.json"


class Text:
    def __init__(self):
        self.encoder = Tokenizer.from_file(ASSET)

    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return self.encoder.encode(text, add_special_tokens=False).ids


def windows(root, d, rank):
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = root / "rows.parquet"
    if rank == 0 and not path.exists():
        pq.write_table(pa.table({"text": [f"{i:03}" for i in range(48)]}), path)
    dist.barrier()
    c = StreamConfig(
        local=str(path), stream_id="rows", tokenizer_name="qwen3", pack_strategy="no_pack", add_bos_eos=False, repeat=2
    )
    cfg = GrainLoader.Config(
        streams=[c],
        processors=[Text],
        asset_files=[(ASSET,)],
        label_vocab_size=152064,
        global_batch_size=8,
        shuffle=False,
    )

    def make(config):
        return config.build(
            dp_world_size=d, dp_rank=rank, tokenizer=None, max_context_length=2, num_tokens_per_microbatch=2
        )

    dl = make(cfg)
    assert dl.group.probes > 0
    it = iter(dl)
    trace = []
    for step in range(dl.main_steps):
        u = dl.prepare_step()
        trace.append((u.plan_digest, u.realized_digest, u.global_input_tokens))
        for _ in range(u.gas):
            next(it)
        dl.commit(step)
        if step == 4:
            saved = dl.state_dict()
    assert dl.index == 12
    final = dl.state_dict()
    dl.close()
    if d < 4:
        last = make(cfg)
        dcp.load({"dataloader": last}, checkpoint_id=root / ("final" + str(d + 1)))
        assert last.state_dict() == final and last.prepare_step() is None
        last.close()
    if d > 2:
        dcp.save({"dataloader": final}, checkpoint_id=root / ("final" + str(d)))
    dl = make(replace(cfg, window=7))
    dl.load_state_dict(saved)
    it = iter(dl)
    for ref in trace[5:]:
        u = dl.prepare_step()
        assert ref == (u.plan_digest, u.realized_digest, u.global_input_tokens)
        for _ in range(u.gas):
            next(it)
        dl.commit(u.step)
    assert dl.state_dict() == final
    dl.close()
    val = make(cfg.for_validation(-1))
    assert len(list(val)) == 48 // d and val.group.probes > 0
    if not rank:
        log = root / "windows.json"
        value = json.dumps([trace, sha256(final["data_plan"]).hexdigest()])
        if log.exists():
            assert log.read_text() == value
        else:
            log.write_text(value)
        print("windows PASS", d, len(trace), val.group.probes, flush=True)
    dist.barrier()


def run():
    train, out = sys.argv[1:]
    root = Path(out)
    rank = dist.get_rank()
    d = dist.get_world_size()
    windows(root, d, rank)
    c = StreamConfig(
        local=train, stream_id="aime", tokenizer_name="qwen3", pack_strategy="hard_truncate", add_bos_eos=False
    )
    cfg = GrainLoader.Config(
        streams=[c],
        processors=[Text],
        asset_files=[(ASSET,)],
        label_vocab_size=152064,
        global_batch_size=3,
        steps=4,
        shuffle=False,
        weighted=True,
        num_workers=int(d == 3),
        prefetch=d,
    )
    dl = cfg.build(
        dp_world_size=d,
        dp_rank=rank,
        dp_ranks=list(range(d)),
        tokenizer=None,
        max_context_length=256,
        num_tokens_per_microbatch=256,
    )
    try:
        if d < 4:
            dcp.load({"dataloader": dl}, checkpoint_id=root / str(d + 1))
        assert dl.index == 4 - d
        it = iter(dl)
        for step in range(4 - d, 4):
            u = dl.prepare_step()
            assert u.global_input_tokens == u.global_loss_tokens == 768 and u.gas == (3 + d - 1) // d
            inputs = loss = 0
            for _ in range(u.gas):
                b = next(it)
                inputs += int((~b.padding_mask).sum())
                loss += int(b.loss_token_counts)
                assert torch.equal(b.model_kwargs["loss_kwargs"]["loss_weights"], b.labels.ne(-100).float())
            assert inputs == u.rank_inputs[rank] == loss == u.rank_losses[rank]
            if d == 4:
                assert 0 in u.rank_inputs
            dl.commit(step)
            value = json.dumps(
                [u.plan_digest, u.row_hashes, u.realized_digest, sha256(dl.state_dict()["data_plan"]).hexdigest()]
            )
            if rank == 0:
                path = root / f"{step}.json"
                if d == 4:
                    path.write_text(value)
                else:
                    assert path.read_text() == value
                print("PASS", d, step, u.rank_inputs, u.dummy_slots, u.realized_digest, flush=True)
            if step == 4 - d and d > 2:
                dcp.save({"dataloader": dl}, checkpoint_id=root / str(d))
        assert dl.prepare_step() is None
    finally:
        dl.close()
    cfg.num_workers = 0
    if d == 2:
        from dataclasses import replace

        def make(config):
            return config.build(
                dp_world_size=d, dp_rank=rank, tokenizer=None, max_context_length=256, num_tokens_per_microbatch=256
            )

        def reject(fn):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError("fault accepted")
            dist.barrier()

        reject(lambda: make(replace(cfg, pp=True if rank else 1)))
        test = make(cfg)
        test.prepare_step()
        old = test.state_dict()
        stale = iter(test)
        next(stale)
        expected = test.info
        test.drawn = rank
        reject(lambda: next(iter(test)))
        test.load_state_dict(old)
        reject(lambda: next(stale))
        assert test.prepare_step() == expected and test.state_dict() == old
        replay = iter(test)
        for _ in range(expected.gas):
            next(replay)
        test.commit(expected.step)
        dist.barrier()
        test.close()
        test = make(cfg)
        original = test.collate

        def corrupt(rows):
            rows[0][1][0] += 1
            return original(rows)

        if rank:
            test.collate = corrupt
        reject(test.prepare_step)
        test.close()
        if not rank:
            print("dimension, draw and substitution faults agreed")
    dl = cfg.build(dp_world_size=d, dp_rank=rank, tokenizer=None, max_context_length=256, num_tokens_per_microbatch=256)

    def fail(*args):
        raise RuntimeError("injected")

    if rank == 1:
        dl.collate = fail
    try:
        dl.prepare_step()
    except ValueError as e:
        assert "injected" in str(e)
    else:
        raise AssertionError("missed failure")
    finally:
        dl.close()
    dist.barrier()
    if rank == 0:
        print("failure agreed", d)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    try:
        run()
    finally:
        dist.destroy_process_group()
