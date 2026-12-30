import json
import pickle
import random
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.grain_train_support import recipe
from titaninfra.checkpointing import grain as ck
from titaninfra.utils.resume import CheckpointSetup


@pytest.mark.parametrize(
    "options",
    [
        dict(optimizer={"name": "DistMuon", "muon_gather_mode": False}),
        dict(optimizer={"name": "Adam"}),
        dict(async_checkpoint="async"),
        dict(exclude_from_loading=["optimizer"]),
    ],
)
def test_unsupported(options):
    with pytest.raises(ValueError):
        recipe(**options)


@pytest.mark.parametrize("surface", ["eval.pretrain_checks", "tools.training_checks"])
def test_missing_plan(tmp_path, surface):
    from importlib import import_module

    check = import_module("titaninfra." + surface).check_checkpoint_dir
    dcp.save(
        {"train_state": {"step": 1}, "layers.weight": torch.ones(2)}, checkpoint_id=tmp_path / "step-1", no_dist=True
    )
    check(tmp_path, expect_dataloader_state=False)
    with pytest.raises(AssertionError):
        check(tmp_path)


def test_streams():
    from titaninfra.checkpointing.grain import capture, restore

    def draw():
        return (
            random.random(),
            np.random.rand(),
            torch.rand(1).item(),
            torch.rand(1, device="cuda").item() if torch.cuda.is_available() else None,
        )

    state = capture()
    expected = draw()
    restore([state], 0)
    assert draw() == expected
    restore([state], 2)
    new = draw()
    restore([state], 2)
    assert draw() == new != expected


@pytest.mark.parametrize("metadata", [True, False])
def test_failed_publish(tmp_path, metadata):
    from titaninfra.checkpointing.grain import publish

    old = tmp_path / "step-1"
    old.mkdir()

    def fail(path):
        if metadata:
            (path / ".metadata").touch()
        raise RuntimeError("writer")

    with pytest.raises(RuntimeError, match="writer"):
        publish(tmp_path / "step-2", fail)
    assert old.exists() and not (tmp_path / "step-2").exists()


def setup(root, initial=None, hf=False):
    return CheckpointSetup("checkpoints", str(root), str(initial) if initial else None, hf)


def test_discovery(tmp_path):
    for name in ["step-3", "step-10", "step-011", "step_12", ".grain-13", "step-14-old", "exports/step-15", "step-16"]:
        p = tmp_path / name
        p.mkdir(parents=True)
        if name != "step-16":
            (p / ".metadata").touch()
    from torchtitan.components.checkpointer import CheckpointManager

    manager = object.__new__(CheckpointManager)
    manager.folder = str(tmp_path)
    manager._storage = NS(isdir=ck.os.path.isdir, listdir=ck.os.listdir, isfile=ck.os.path.isfile)
    assert manager._find_load_step() == 10
    assert ck.latest(tmp_path) == tmp_path / "step-10"
    with pytest.raises((ValueError, FileNotFoundError)):
        ck.select(recipe(), setup(tmp_path.parent / tmp_path.name, tmp_path / "step-10"))


@pytest.mark.parametrize("boundary", ["root", "file", "stage", "rename", "after", "parent", "commit"])
def test_publication_fault(tmp_path, monkeypatch, boundary):
    root = tmp_path / "checkpoints"
    old = root / "step-1"
    target = root / "step-2"
    if boundary != "root":
        old.mkdir(parents=True)
        (old / ".metadata").touch()
    sync, rename = ck.sync, Path.rename

    def fault(path):
        if (
            (boundary == "root" and path == tmp_path)
            or (boundary == "file" and path.is_file())
            or (boundary == "stage" and path.name.startswith(".grain-") and path.is_dir())
            or (boundary == "parent" and path == root and target.exists())
            or (boundary == "commit" and path == target)
        ):
            raise OSError("fault")
        sync(path)

    def move(path, dst):
        if dst == target and boundary == "rename":
            raise OSError("fault")
        out = rename(path, dst)
        if dst == target and boundary == "after":
            raise OSError("fault")
        return out

    monkeypatch.setattr(ck, "sync", fault)
    monkeypatch.setattr(Path, "rename", move)
    with pytest.raises(OSError, match="fault"):
        ck.publish(target, lambda p: (p / ".metadata").touch())
    assert ck.latest(root) == (old if old.exists() else None)


def seed(path, value=1):
    dcp.save({"layers.weight": torch.tensor([value])}, checkpoint_id=path, no_dist=True)
    return path


def test_initial(tmp_path):
    src = seed(tmp_path / "base/step-0")
    assert ck.select(recipe(), setup(tmp_path, src)).model_only
    assert ck.select(recipe(initial_load_model_only=True), setup(tmp_path, src.parent)).model_only
    assert ck.select(recipe(), setup(tmp_path, src.parent, True)).hf
    folder = seed(tmp_path / "checkpoints/step-0")
    choice = ck.select(recipe(), setup(tmp_path, tmp_path / "missing", True))
    assert choice.path == folder and choice.model_only and not choice.hf
    with pytest.raises(ValueError, match="lineage"):
        ck.select(recipe(resume_from=str(seed(tmp_path / "other/step-0", 2))), setup(tmp_path))


def _seed_transaction(root, group):
    tx = object.__new__(ck.Transaction)
    tx.group = group
    tx.root = root / "checkpoints"
    tx.manager = NS(_find_load_step=lambda: -1, _is_resumable_checkpoint=lambda path: True)
    tx.selection = ck.discover(lambda: ck.select(
        recipe(initial_load_model_only=True, grain_checkpoint_hash_workers=2),
        setup(root, root / "src/step-1"),
    ))
    return tx


@pytest.mark.parametrize("fault", ["overwrite", "removed", "added", "resealed", "unsealed", "metadata"])
def test_sealed_model_seed_drift_fails_before_load(tmp_path, fault):
    from titaninfra.data.grain_workers import Group

    path = full(tmp_path / "src")
    tx = _seed_transaction(tmp_path, Group())
    assert tx.selection.model_only and not tx.selection.info
    assert tx.selection.receipt == ck.seed_receipt(path)
    assert tx.selection.seed_seal == ck.verify(path)
    tx.selection.verify(path)
    shard = next(path.glob("*.distcp"))
    if fault == "removed":
        shard.unlink()
    elif fault == "added":
        (path / "extra.distcp").write_bytes(b"extra")
    elif fault == "unsealed":
        (path / "READY").unlink()
    elif fault == "metadata":
        (path / ".metadata").write_bytes(b"invalid")
    elif fault == "resealed":
        with (path / "steps.jsonl").open("ab") as stream:
            stream.write(b"\n")
        (path / "READY").unlink()
        ck._write_ready(path, hash_workers=1)
        assert ck.seed_receipt(path) == tx.selection.receipt
    else:
        with shard.open("r+b") as stream:
            first = stream.read(1)[0]
            stream.seek(0)
            stream.write(bytes([first ^ 1]))
    with pytest.raises((ValueError, FileNotFoundError)):
        tx.load(lambda: pytest.fail("a changed model seed reached the loader"))


def test_unsealed_model_seed_still_rehashes_before_load(tmp_path):
    from titaninfra.data.grain_workers import Group

    path = seed(tmp_path / "src/step-1")
    tx = _seed_transaction(tmp_path, Group())
    assert tx.selection.receipt == ck.seed_receipt(path) and tx.selection.seed_seal is None
    tx.preload()
    with next(path.glob("*.distcp")).open("ab") as stream:
        stream.write(b"extra")
    with pytest.raises(ValueError):
        tx.load(lambda: pytest.fail("an altered legacy seed reached the loader"))


def full(root, step=1, parents=(), run="run", fault=None, loader=None, *, budget=None, topology=None):
    path = root / f"step-{step}"
    model = {k: torch.ones(1) for k in ["layers.weight", "lm_head.weight", "tok_embeddings.weight", "norm.weight"]}
    opt = {}
    for k, v in model.items():
        for name in ["exp_avg", "exp_avg_sq"]:
            opt[f"state.{k}.{name}"] = v
        opt[f"state.{k}.step"] = torch.tensor(float(step))
        opt[f"param_groups.{k}.lr"] = 0.1
    planner = dict(
        cursor=dict(step=step, last_row_id=2 * step - 1),
        target=1792,
        trained={"a": [1792 * step, step, step]},
        key="plan",
    )

    def occurrences(n):
        return {"a": dict(admitted=n, trained=n, pending=0, dropped=0, excluded=0, calibration=0, partial_tokens=0)}

    planner["state"] = {"audit": {"a": {}}}
    planner["calibrated"] = {"a": [0, 0, 0]}
    planner["started"] = {"a": step}
    planner["prefix"] = {"a": 0}
    terminal = None
    if fault in ("totals", "stream", "tail", "reverse", "duplicate", "digest", "count", "sid", "budget"):
        planner["chains"] = {"a": ck.digest("rows")}
        counts = dict(trained=[1792, 1, 1], selected=[1800, 2, 2], dropped=[8, 1, 1], calibration=[0, 0, 0])
        rows = [
            dict(
                row_id=i,
                content_digest=ck.digest(i),
                stream_id="a",
                input_tokens=4,
                loss_tokens=int(i == 2),
                trajectories=int(i == 2),
            )
            for i in (2, 3)
        ]
        anchor = ck.digest([(r["row_id"], r["content_digest"]) for r in rows])
        if fault == "reverse":
            rows.reverse()
        if fault == "duplicate":
            rows[1]["row_id"] = 2
        if fault == "digest":
            rows[0]["content_digest"] = ck.digest(99)
        if fault == "count":
            rows[0]["input_tokens"] += 1
        if fault == "sid":
            rows[0]["stream_id"] = "other"
        if fault == "budget":
            for row in rows:
                row["input_tokens"] = 896
            counts.update(dropped=[1792, 1, 1], selected=[3584, 2, 2])
        stream = dict(
            **counts,
            trained_rows=planner["chains"]["a"],
            selected_ids=ck.digest(1),
            excluded_ids=ck.digest([]),
            dropped_rows=anchor,
            exclusions={},
        )
        terminal = dict(totals=counts, streams={"a": stream}, tail=anchor, rows=rows)
        if fault == "totals":
            del counts["selected"]
        if fault == "stream":
            del stream["excluded_ids"]
    if fault == "empty":
        terminal = {}
    if fault in ("mixed", "short", "gap"):
        planner["trained"] = {"a": [896 * step, step, step], "text": [896 * step, 0, 0]}
        planner["started"]["text"] = 1
        planner["prefix"]["text"] = 0
        planner["calibrated"]["text"] = [0, 0, 0]
        planner["state"]["audit"]["text"] = {}
    if fault == "zero_supervision":
        planner["trained"]["a"][1] = 0
    planner["checksum"] = ck.digest(planner)
    data = dict(
        terminal=terminal,
        occurrences=occurrences(step),
        exclusions={"a": {}},
        planner=planner,
        version=3,
        size=896,
        steps=1 if terminal is not None else 4,
    )
    if terminal:
        data["mode"] = "drop_last"
        data["occurrences"]["a"].update(admitted=2, dropped=1)

    def partial(n):
        return dict(admitted=1, trained=0, pending=1, dropped=0, excluded=0, calibration=0, partial_tokens=897 * n)

    if "text" in planner["trained"]:
        data["occurrences"]["text"] = partial(step)
        data["exclusions"]["text"] = {}
    data["checksum"] = ck.digest(data)
    raw = json.dumps(data).encode()
    if loader is not None:
        raw = loader.state_dict()["data_plan"]
        data = json.loads(raw)
        terminal = data["terminal"]
    events = [
        dict(
            run_id=run,
            step_id=i,
            global_input_tokens=1792,
            global_loss_tokens=1,
            global_trajectories=1,
            input_tokens_total=1792 * (i + 1),
            loss_tokens_total=i + 1,
            trajectories_total=i + 1,
            plan_digest=ck.digest(i),
            step=i,
            parent=None,
            key="plan",
            audit={"a": {}},
            attempt=1,
            start=0,
            rank_inputs=[896, 896],
            rank_losses=[1, 0],
            gas=1,
            physical_slots=1792,
            in_row_padding=0,
            dummy_slots=0,
            pending={"a": 0},
            row_counts={"a": 2},
            occurrences=occurrences(i + 1),
            exclusions={"a": {}},
            terminal=None,
            per_stream={"a": [1792, 1, 1]},
            lr={},
            row_hashes=[ck.digest(i), ck.digest(i + 1)],
            realized_digest=ck.digest([ck.digest(i), ck.digest(i + 1)]),
        )
        for i in range(step)
    ]
    path.mkdir(parents=True)
    if terminal is not None:
        events[-1].update(terminal=terminal, occurrences=data["occurrences"])
    if "text" in planner["trained"]:
        for i, event in enumerate(events):
            event["occurrences"]["text"] = partial(i + 1)
            event["pending"]["text"] = 1
            event["audit"]["text"] = {}
            event["exclusions"]["text"] = {}
            event.update(
                row_counts={"a": 1, "text": 1},
                per_stream={"a": [896, 1, 1], "text": [896, 0, 0]},
                spans={"text": [[897 * i, 897 * (i + 1)]]},
            )
        if fault == "short":
            events[0]["spans"]["text"][0][1] -= 1
        if fault == "gap":
            events[1]["spans"]["text"][0][0] += 1
    if fault == "zero_supervision":
        events[0]["per_stream"]["a"][1] = 0
        events[0].update(global_loss_tokens=0, loss_tokens_total=0, rank_losses=[0, 0])
    if fault == "balanced":
        events[0]["occurrences"]["a"].update(trained=0, pending=1)
        events[0]["pending"]["a"] = 1
    if fault == "pending":
        events[0]["pending"]["a"] = 1
    if fault == "terminal":
        events[0]["terminal"] = {}
    if fault == "trained":
        events[-1]["occurrences"]["a"]["trained"] = 0
    if fault == "parent":
        events[-1]["parent"] = "a" * 64
    if loader is not None:
        events[0].update(
            key=data["planner"]["key"],
            exclusions=data["exclusions"],
            spans={"a": [[0, 897], [0, 897]]},
            per_stream={"a": [1792, 1792, 0]},
            global_loss_tokens=1792,
            global_trajectories=0,
            loss_tokens_total=1792,
            trajectories_total=0,
            rank_losses=[896, 896],
        )
    if budget is not None:
        budget(data, events)
        for obj in (planner, data):
            obj.pop("checksum")
            obj["checksum"] = ck.digest(obj)
        raw = json.dumps(data).encode()
    for event in events:
        event["logical"] = ck.logical(event)
    (path / "steps.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    info = dict(
        plan=ck.hashlib.sha256(raw).hexdigest(),
        run=run,
        step=step,
        lr=0.1,
        model=set(model),
        params=set(model),
        streams={i: ck.capture() for i in range(1 if fault == "dp" else 2)},
        dp=1 if fault == "dp" else 2,
        boundaries=dict(zip(parents, range(1, len(parents) + 1), strict=True)),
        auto=terminal is not None if loader is None else loader.auto,
        cuda=torch.cuda.is_available(),
        history=ck.checksum(path / "steps.jsonl"),
        next=ck.digest(["end", step, None]) if step == 4 else ck.digest(-1 if fault == "next" else step),
        contract=({k: (k, (1,), torch.float32) for k in model}, {k: ("AdamW", {}) for k in model}),
        calibration=0,
        end=data["steps"],
        ancestors=parents,
        parent=parents[-1] if parents else None,
    )
    if topology is not None:
        dp, world, count = topology
        info.update(dp=dp, world_size=world, streams={i: ck.capture() for i in range(count)})
    if terminal is not None:
        info["next"] = ck.digest(["end", step, terminal])
    dcp.save(
        dict(
            **model,
            optimizer=opt,
            train_state=dict(step=step, ntokens_seen=1),
            grain=dict(snapshot=pickle.dumps(info)),
            lr_scheduler=dict(last_epoch=step),
            dataloader=dict(data_plan=raw),
        ),
        checkpoint_id=path,
        no_dist=True,
    )
    (path / "READY").write_text(json.dumps({f.name: ck.checksum(f) for f in path.iterdir()}))
    return path


def test_migrate(tmp_path):
    src = full(tmp_path / "source")
    (src.parent / "step-9").mkdir()
    train = recipe(resume_from=str(src))
    out = setup(tmp_path)
    dest = tmp_path / "checkpoints"
    assert ck.select(recipe(), setup(tmp_path, src)).path == src
    choice = ck.select(train, out)
    assert not dest.exists()
    choice.migrate()
    assert ck.select(train, out).path == dest / "step-1"
    child = full(dest, 2, (ck.verify(src),))
    assert ck.select(train, out).path == child
    full(dest, 3, ("a" * 64,))
    with pytest.raises(ValueError, match="lineage"):
        ck.select(train, out)


@pytest.mark.parametrize("when", ["source", "copy"])
def test_bad_copy(tmp_path, monkeypatch, when):
    src = full(tmp_path / "source")
    train = recipe(resume_from=str(src))

    def damage(path):
        f = next(path.glob("*.distcp"))
        f.write_bytes(f.read_bytes() + b"bad")

    copy = ck.shutil.copytree

    def broken(source, target, **kw):
        copy(source, target, **kw)
        damage(target)

    if when == "source":
        damage(src)
    else:
        monkeypatch.setattr(ck.shutil, "copytree", broken)
    with pytest.raises(ValueError):
        ck.select(train, setup(tmp_path)).migrate()
    assert ck.latest(tmp_path / "checkpoints") is None


def peer(rank, root):
    from datetime import timedelta

    import torch.distributed as dist

    from titaninfra.data.grain_workers import Group

    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        group = Group()
        from contextlib import nullcontext
        from unittest.mock import patch

        # Reuse this two-rank Gloo group. Discovery reads only the small
        # committed files. Each payload shard must be read exactly once.
        reads = []
        original = ck.read_checkpoint_hash

        def observe(path):
            if path.suffix == ".distcp":
                reads.append(path.name)
            return original(path)

        with patch.object(ck, "read_checkpoint_hash", observe):
            seed_tx = _seed_transaction(root, group)
            assert not reads
            seed_tx.preload()
        shards = sorted(p.name for p in seed_tx.selection.path.glob("*.distcp"))
        assert sorted(name for names in group.collect(lambda: reads) for name in names) == shards
        assert bool(reads) == (rank == 0)
        assert seed_tx.selection.hash_workers == 2
        with patch.object(ck, "_verified_files", side_effect=OSError("manifest fault")) if rank else nullcontext():
            with pytest.raises(ValueError, match="rank 1: OSError: manifest fault"):
                seed_tx.load(lambda: pytest.fail("failed manifest verification reached tensor load"))
        with patch.object(ck, "read_checkpoint_hash", side_effect=OSError("shard fault")) if rank == 0 else nullcontext():
            with pytest.raises(ValueError, match="rank 0: OSError: shard fault"):
                seed_tx.load(lambda: pytest.fail("failed seed verification reached tensor load"))

        train = recipe(resume_from=str(root / "src"))
        choice = ck.discover(lambda: ck.select(train, setup(root)))
        # Discovery also binds the optimizer digest from the extended
        # header. The public header() projection is used at preload.
        for name in ["verify", "_read_header"]:
            with patch.object(ck, name, side_effect=OSError(name)) if rank else nullcontext():
                with pytest.raises(ValueError, match="rank 1: OSError: " + name):
                    ck.discover(lambda: ck.select(train, setup(root)))
            dist.barrier()
        tx = object.__new__(ck.Transaction)
        tx.group = group
        tx.selection = ck.select(recipe(), setup(root, root / "src/step-1"))
        tx.root = root / "checkpoints"
        tx.manager = NS(_find_load_step=lambda: -1, _is_resumable_checkpoint=lambda path: True)
        tx.preload()
        with patch.object(ck, "header", side_effect=OSError("header")) if rank else nullcontext():
            with pytest.raises(ValueError, match="rank 1: OSError: header"):
                tx.preload()

        def fault(*args, **kwargs):
            assert kwargs["no_dist"] is True
            raise dcp.CheckpointException("fault on local header read", {})

        with patch.object(dcp, "load", side_effect=fault) if rank else nullcontext():
            with pytest.raises(ValueError, match="rank 1: .*fault on local header read"):
                tx.load(lambda: pytest.fail("tensor load entered"))
        dist.barrier()
        tx.manager._is_resumable_checkpoint = lambda path: rank == 0
        with pytest.raises(ValueError, match="rank 1: .*disappeared"):
            tx.preload()
        dist.barrier()
        dist.barrier()
        if not rank:
            (root / "src/step-1/READY").unlink()
        with pytest.raises((ValueError, FileNotFoundError)):
            group.leader(choice.migrate)
        tx = object.__new__(ck.Transaction)
        tx.group = group
        tx.run = "test"
        tx.final_hf_export = False
        tx.schedule = {"end": 4, "calibration": 0}
        tx.ancestors = ()
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        model(torch.ones(2)).sum().backward()
        opt.step()
        scheduler.step()
        scheduler.host_lrs = scheduler.get_last_lr()
        engine = NS(
            model_parts=[model],
            num_completed_steps=1,
            optim=NS(lr_schedulers=NS(schedulers=[scheduler], get_metrics=lambda: {})),
        )
        tx.manager = NS(_should_save=lambda *args: True, states={"model": model})
        tx.trainer = NS(
            grain_failed=False, dataloader=NS(index=1, state_dict=lambda: {"data_plan": b"plan"}), engine=engine
        )
        tx.contract = group.agree(lambda: ck.live(tx.trainer, 1))
        prepared = group.agree(lambda: tx.prepare(1))
        assert prepared["step"] == 1 and prepared["params"] == {"weight", "bias"}
        tx.trainer.dataloader.dp_size = 2
        parallelism = NS(
            data_parallel_shard_degree=2 if rank == 0 else 1,
            data_parallel_replicate_degree=1 if rank == 0 else 2,
            expert_parallel_degree=1,
        )
        tx.trainer.config = NS(parallelism=parallelism)
        with pytest.raises(ValueError, match="DP disagreement"):
            tx.save(1)
        parallelism.data_parallel_replicate_degree = 1
        with pytest.raises(ValueError, match="rank 1: ValueError: inconsistent Grain FULL checkpoint or lineage"):
            tx.save(1)
        parallelism.data_parallel_shard_degree = 2
        tx.trainer.grain_failed = bool(rank)
        with pytest.raises(ValueError, match="rank 1: ValueError: inconsistent Grain FULL checkpoint or lineage"):
            tx.save(1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rank_failures(tmp_path):
    full(tmp_path / "src")
    torch.multiprocessing.spawn(peer, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("surface", ["eval.pretrain_checks", "tools.training_checks"])
def test_grain_required(tmp_path, surface):
    from importlib import import_module

    check = import_module("titaninfra." + surface).check_checkpoint_dir
    dcp.save(
        dict(
            dataloader={"dp_rank_0": b"x"}, train_state={"step": 1}, lr_scheduler={"last_epoch": 1}, optimizer={"x": 1}
        ),
        checkpoint_id=tmp_path / "step-1",
        no_dist=True,
    )
    check(tmp_path)
    with pytest.raises(AssertionError):
        check(tmp_path, checkpoint_format="grain")


@pytest.mark.parametrize("world", [2, 4])
def test_cp_header_save(tmp_path, monkeypatch, world):
    path = full(tmp_path)
    _, info = ck.header(path)
    tx = object.__new__(ck.Transaction)
    tx.selection = ck.Selection()
    tx.group = NS(size=world, agree=lambda f: f(), leader=lambda f: f(), collect=lambda f: [f() for _ in range(world)])
    tx.trainer = NS(dataloader=NS(dp_size=2, auto=False, balanced_records=False), events=NS(name=path / "steps.jsonl"))
    tx.schedule = tx.prefix = None
    tx.boundaries, tx.contract = {}, info["contract"]
    tx.prepare = lambda step: dict(phase={"lr": info["lr"]})
    tx._idle_encoders = set
    monkeypatch.setattr(ck, "live", lambda *args: tx.contract)
    monkeypatch.setattr(ck, "peek", lambda t: info["next"])

    def flatten():
        raise StopIteration

    tx.manager = NS(_should_save=lambda *args: True, _flattened_model_states_sd=flatten)
    with pytest.raises(StopIteration):
        tx.save(1)
    saved = pickle.loads(tx.snapshot)
    assert saved["dp"] == 2
    assert "record_layout" not in saved
    assert "writer" not in saved
    assert ("world_size" in saved) == (world != 2)
    assert saved.get("world_size", 2) == world
    ck.validate_rng(saved["streams"], world, saved["cuda"])


def test_cp_header(tmp_path):
    _, info = ck.header(full(tmp_path, topology=(2, 4, 4)))
    assert info["dp"] == 2 and set(info["streams"]) == set(range(4))


@pytest.mark.parametrize(
    "topology",
    [(2, 4, 2), (2, 4, 3), (2, 3, 3), (2, 0, 2), (2, True, 2), (2, 4.0, 4), (1, 4, 4), (2.0, 4, 4), (0, 4, 4)],
)
def test_bad_cp_header(tmp_path, topology):
    path = full(tmp_path, topology=topology)
    ck.verify(path, full=True)
    with pytest.raises(ValueError):
        ck.header(path)


def test_dp_drift(tmp_path):
    def drift(data, events):
        events[0].update(rank_inputs=[1792], rank_losses=[1])

    path = full(tmp_path, 2, budget=drift)
    with pytest.raises(ValueError):
        ck.header(path)


def test_rng_membership():
    raw = ck.capture()
    for states in [{False: raw, 1: raw}, {0: raw}, {0: raw, 2: raw}, {0: raw, 1: b"bad"}]:
        with pytest.raises(ValueError):
            ck.validate_rng(states, 2, False)
    with pytest.raises(ValueError):
        ck.validate_rng({0: pickle.dumps((*pickle.loads(raw)[:3], None))}, 1, True)


def test_contract():
    model = torch.nn.Module()
    model.a = torch.nn.Linear(2, 2, bias=False)
    model.b = model.a
    opt = torch.optim.AdamW(model.parameters())
    model.a(torch.ones(2)).sum().backward()
    opt.step()
    before = ck.contract(model, [opt], 1)
    model.b = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(ValueError):
        ck.contract(model, [opt], 1)
    model.b = model.a
    opt.param_groups[0]["eps"] = 0.1
    assert ck.contract(model, [opt], 1) != before
    state = opt.state[model.a.weight]
    for bad in [torch.zeros(3), torch.zeros(2, 2).double(), None]:
        state["exp_avg"] = bad
        with pytest.raises(ValueError):
            ck.contract(model, [opt], 1)


def test_rollback():
    seen = {}
    for i in range(4):
        ck.remember(seen, i, str(i))
    ck.remember(seen, 1, "1")
    with pytest.raises(ValueError):
        ck.remember(seen, 1, "different")
    assert len(seen) == 4


@pytest.mark.parametrize("field", ["plan_digest", "row_hashes", "per_stream", "parent", "terminal"])
def test_history_drift(tmp_path, field):
    path = full(tmp_path)
    file = path / "steps.jsonl"
    e = json.loads(file.read_text())
    e[field] = "changed"
    file.write_text(json.dumps(e) + "\n")
    with pytest.raises(ValueError):
        ck.header(path)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_retry_parent_sync(tmp_path, monkeypatch, depth):
    root = tmp_path / "nested/checkpoints"
    target = root / "step-1"
    if depth == 2:
        root.mkdir(parents=True)
    failed = [tmp_path, root.parent, None][depth]
    calls = []

    def sync(path):
        nonlocal failed
        if path == failed:
            failed = None
            raise OSError("parent")
        calls.append((path, (target / ".metadata").exists()))

    monkeypatch.setattr(ck, "sync", sync)

    def write(path):
        (path / ".metadata").touch()

    if failed:
        with pytest.raises(OSError, match="parent"):
            ck.publish(target, write)
    calls.clear()
    ck.publish(target, write)
    assert (tmp_path, False) in calls and (root.parent, False) in calls
    assert ck.latest(root) == target


@pytest.mark.parametrize("fault", ["pending", "terminal", "trained", "parent", "dp", "balanced"])
def test_resealed(tmp_path, fault):
    path = full(tmp_path, 2, fault=fault)
    ck.verify(path, full=True)
    with pytest.raises(ValueError):
        ck.header(path)


@pytest.mark.parametrize("surface", ["eval.pretrain_checks", "tools.training_checks"])
def test_reference(tmp_path, surface):
    from importlib import import_module

    check = import_module("titaninfra." + surface).check_checkpoint_dir
    full(tmp_path)
    with pytest.raises(AssertionError):
        check(tmp_path, checkpoint_format="grain")
    check(tmp_path, checkpoint_format="grain", expected_next=ck.digest(1))
    full(tmp_path, 2, fault="next")
    with pytest.raises(AssertionError):
        check(tmp_path, checkpoint_format="grain", expected_next=ck.digest(2))
    full(tmp_path, 4)
    check(tmp_path, checkpoint_format="grain")


def test_attempt_files(tmp_path):
    src = full(tmp_path / "src", 2)
    choice = ck.select(recipe(resume_from=str(src)), setup(tmp_path))
    tx = NS(
        run="run",
        trainer=NS(grain_key="plan"),
        root=tmp_path / "checkpoints",
        selection=choice,
        prefix=src / "steps.jsonl",
        boundaries={choice.receipt: 2},
    )
    log = tmp_path / "logs/sft/run/attempt-0001/grain.jsonl"
    log.parent.mkdir(parents=True)
    log.write_bytes(tx.prefix.read_bytes() + b'{"torn')
    assert len(ck.reconcile(tx)) == 2
    events = list(map(json.loads, tx.prefix.read_text().splitlines()))
    events[0]["parent"] = choice.receipt
    log.write_text(json.dumps(events[0]) + "\n")
    with pytest.raises(ValueError):
        ck.reconcile(tx)
    events[0].update(parent=None, plan_digest="f" * 64)
    events[0]["logical"] = ck.logical(events[0])
    log.write_text(json.dumps(events[0]) + "\n")
    with pytest.raises(ValueError):
        ck.reconcile(tx)


def test_local_failure(tmp_path, monkeypatch):
    path = full(tmp_path / "source")
    choice = ck.select(recipe(resume_from=str(path)), setup(tmp_path))

    def fail(*args, **kw):
        raise dcp.CheckpointException("local failure", {})

    monkeypatch.setattr(dcp, "load", fail)
    with pytest.raises(AssertionError):
        ck.check_directory(path, grain=True)
    with pytest.raises(ValueError, match="local failure"):
        choice.migrate()
    with pytest.raises(ValueError, match="local failure") as err:
        ck.publish(tmp_path / "save/step-1", lambda _: ck.header(path))
    assert isinstance(err.value.__cause__, dcp.CheckpointException)
    assert not (tmp_path / "save/step-1").exists()


def test_retained_child(tmp_path):
    root = tmp_path / "checkpoints"
    first = full(root)
    choice = ck.select(recipe(), setup(tmp_path))
    child = full(root, 2, (choice.receipt,))
    grand = full(root, 3, (choice.receipt, ck.verify(child)))
    tx = NS(
        root=root,
        selection=choice,
        prefix=first / "steps.jsonl",
        run="run",
        trainer=NS(grain_key="plan"),
        boundaries={choice.receipt: 1},
    )
    log = tmp_path / "logs/sft/run/attempt-0003/grain.jsonl"
    log.parent.mkdir(parents=True)
    event = json.loads((grand / "steps.jsonl").read_text().splitlines()[2])
    event.update(start=2, attempt=3, parent=ck.verify(child))
    log.write_text(json.dumps(event) + "\n")
    seen = ck.reconcile(tx)
    ck.remember(seen, 2, event["logical"])
    event["plan_digest"] = "f" * 64
    event["logical"] = ck.logical(event)
    log.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError):
        ck.reconcile(tx)


@pytest.mark.parametrize("fault", ["totals", "stream", "reverse", "duplicate", "digest", "count", "sid", "budget"])
def test_tail_schema(tmp_path, fault):
    ck.header(full(tmp_path / "valid", fault="tail"))
    with pytest.raises(ValueError):
        ck.header(full(tmp_path / "invalid", fault=fault))


def test_migrated_history(tmp_path):
    src = full(tmp_path / "source/checkpoints")
    log = tmp_path / "source/logs/sft/run/attempt-0001/grain.jsonl"
    log.parent.mkdir(parents=True)
    event = json.loads((src / "steps.jsonl").read_text())
    event["plan_digest"] = "e" * 64
    event["logical"] = ck.logical(event)
    log.write_text(json.dumps(event) + "\n")
    train = recipe(resume_from=str(src))
    out = tmp_path / "dest"
    for _ in range(2):
        choice = ck.select(train, setup(out))
        tx = NS(
            root=out / "checkpoints",
            selection=choice,
            prefix=(choice.source or choice.path) / "steps.jsonl",
            run="run",
            trainer=NS(grain_key="plan"),
            boundaries={choice.receipt: 1},
        )
        with pytest.raises(ValueError, match="conflicting"):
            ck.reconcile(tx)
        choice.migrate()


@pytest.mark.parametrize(
    "case", ["strict", "infinite", "below", "tie", "legacy", "unknown", "labels", "slots", "rank", "total", "mode"]
)
def test_header_budget(tmp_path, case):
    def budget(data, events):
        data["mode"] = "drop_last" if case == "mode" else "infinite" if case == "infinite" else "strict"
        if case != "legacy":
            data["budget_policy"] = "unknown" if case == "unknown" else "cumulative"
        first = {"below": 447, "tie": 1344, "unknown": 896, "mode": 896}.get(case, 448)
        planner = data["planner"]
        planner.update(target=896, trained={"a": [1792, 2, 4]}, started={"a": 4})
        for i, (event, n) in enumerate(zip(events, (first, 1792 - first), strict=True), 1):
            left = min(n - 1, 896)
            event.update(
                global_input_tokens=n,
                rank_inputs=[left, n - left],
                in_row_padding=1792 - n,
                input_tokens_total=first if i == 1 else 1792,
                per_stream={"a": [n, 1, 2]},
                global_trajectories=2,
                trajectories_total=2 * i,
            )
            event["occurrences"]["a"].update(trained=2 * i, admitted=2 * i)
        data["occurrences"] = events[-1]["occurrences"]
        if case == "labels":
            events[0]["rank_losses"][0] += 1
        if case == "slots":
            events[0]["physical_slots"] += 1
        if case == "rank":
            events[0]["rank_inputs"][0] -= 1
        if case == "total":
            events[0]["input_tokens_total"] += 1

    path = full(tmp_path, 2, budget=budget)
    ck.verify(path, full=True)
    if case in ("strict", "infinite"):
        ck.header(path)
    else:
        with pytest.raises(ValueError):
            ck.header(path)


def test_header_rejects_zero_supervision(tmp_path):
    path = full(tmp_path, fault="zero_supervision")
    ck.verify(path, full=True)
    with pytest.raises(ValueError):
        ck.header(path)


def test_empty_terminal(tmp_path):
    path = full(tmp_path, fault="empty")
    ck.verify(path, full=True)
    with pytest.raises(ValueError):
        ck.header(path)


@pytest.mark.parametrize("fault", ["short", "gap"])
def test_mixed_shift(tmp_path, fault):
    ck.header(full(tmp_path / "valid", 2, fault="mixed"))
    with pytest.raises(ValueError):
        ck.header(full(tmp_path / "bad", 2, fault=fault))


@pytest.mark.parametrize("surface", ["eval.pretrain_checks", "tools.training_checks"])
def test_latest_published(tmp_path, surface):
    from importlib import import_module

    check = import_module("titaninfra." + surface).check_checkpoint_dir
    full(tmp_path, 4)
    newer = tmp_path / "step-5"
    newer.mkdir()
    (newer / "READY").write_text("{}")
    check(tmp_path, checkpoint_format="grain")
    (newer / ".metadata").touch()
    with pytest.raises(AssertionError, match="step-5"):
        check(tmp_path, checkpoint_format="grain")
    newer.rename(tmp_path / "step-bad")
    check(tmp_path, checkpoint_format="grain")


def test_plateau_resume(tmp_path, monkeypatch):
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as LR

    monkeypatch.setattr(ck, "live", lambda *_: ())
    monkeypatch.setattr(ck, "reconcile", lambda _: {})
    group = NS(agree=lambda fn: fn(), leader=lambda fn: fn())
    loader = NS(group=group, cfg=NS(calibration=0), main_steps=100)

    def start(ratio, selection=None):
        selection = selection or ck.Selection()
        cfg = LR.Config(decay_type="cosine", warmup_steps=1, decay_ratio=ratio, min_lr_factor=0.1)
        manager = NS(folder=tmp_path, states={}, _load_checkpoint=None)
        trainer = NS(
            engine=NS(checkpointer=manager),
            dataloader=loader,
            grain_key="plan",
            output=NS(identity=NS(run_id="run")),
            config=NS(training=NS(steps=100), optim=NS(lr_scheduler=cfg)),
        )
        return ck.Transaction(trainer, selection, recipe(steps=100, scheduler={"decay_ratio": ratio})), cfg

    def rates(cfg):
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=torch.tensor(1e-4, dtype=torch.float64))
        sched = LR(cfg, optimizers=[opt], training_steps=100)
        result = []
        for _ in range(100):
            opt.step()
            sched.step()
            result.append(float(opt.param_groups[0]["lr"]))
        return result

    tx, cfg = start(0.1)
    before, after = rates(cfg), rates(start(0.5)[1])
    assert before[:2] == after[:2] and before[70] != after[70]
    saved = ck.Selection(
        tmp_path / "step-1",
        "receipt",
        info=dict(run="run", step=1, schedule=tx.schedule, contract=(), cuda=torch.cuda.is_available(), boundaries={}),
        data=dict(planner=dict(key="plan"), steps=100),
    )
    monkeypatch.setattr(ck.Selection, "verify", lambda *_: None)
    assert rates(start(0.1, saved)[1]) == before
    with pytest.raises(ValueError, match="inconsistent"):
        start(0.5, saved)


@pytest.mark.parametrize("quota", [dict(choose=3), dict(repeat=1.0)])
def test_finite_publication(tmp_path, quota):
    from dataclasses import replace

    from tests.test_grain_loader import config
    from tests.test_grain_plan import stream
    from titaninfra.eval.pretrain_checks import check_checkpoint_dir as evaluate
    from titaninfra.tools.training_checks import check_checkpoint_dir as training

    source = stream(tmp_path, ["x" * 897, "", "y" * 897, "zzz"], pack_strategy="no_pack", **quota)
    cfg = config(source.config, mode="drop_last", global_batch_size=2, steps=None)

    def build(steps):
        return replace(cfg, steps=steps).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=896,
            num_tokens_per_microbatch=896,
        )

    with pytest.raises(ValueError, match="override"):
        build(2)
    states = []
    for steps in (None, 1):
        loader = build(steps)
        try:
            info = loader.prepare_step()
            it = iter(loader)
            for _ in range(info.gas):
                next(it)
            loader.commit(info.step)
            root = tmp_path / str(steps)
            path = full(root, loader=loader)
            evaluate(root, checkpoint_format="grain")
            training(root, checkpoint_format="grain")
            state = {"dataloader": {"data_plan": b""}}
            dcp.load(state, checkpoint_id=path, no_dist=True)
            states.append(state["dataloader"])
            restored = build(None if steps else 1)
            try:
                restored.load_state_dict(states[-1])
                assert restored.terminal_audit["totals"]["dropped"] == [2, 2, 0]
                assert restored.terminal_audit["streams"]["a"]["exclusions"] == {"empty": 1}
            finally:
                restored.close()
        finally:
            loader.close()
    assert states[0] == states[1]


def test_committed_coordinates(tmp_path):
    from tests.test_grain_loader import build, config
    from tests.test_grain_plan import stream
    from titaninfra.engine.grain import update

    source = stream(tmp_path, ["abcdefghijkl"] * 2, pack_strategy="hard_truncate")
    dl = build(config(source.config, steps=5, mode="infinite", lookahead=16))

    def step(trainer, it, u, lr):
        next(it)
        trainer.engine.num_completed_steps += 1

    path = tmp_path / "steps.jsonl"
    try:
        with path.open("w") as events:
            trainer = NS(
                dataloader=dl,
                engine=NS(num_completed_steps=0, optim=NS(lr_schedulers=NS(get_metrics=dict))),
                output=NS(identity=NS(attempt=1)),
                transaction=NS(run="r", selection=NS(info=None), seen={}),
                grain_key="key",
                events=events,
            )
            it = iter(dl)
            dl.prepare_step()
            assert not path.read_bytes()
            for i in range(5):
                update(trainer, step, it)
                lines = path.read_text().splitlines()
                assert len(lines) == i + 1
                event = json.loads(lines[-1])
                coords = event["coordinates"]
                start = 6 * (i % 2)
                index = i // 2 % 2
                assert coords["first_row"] == i
                assert coords["sources"] == {"a": source.source.digest}
                assert coords["rows"] == [["a", [[i // 4, index, index, start, start + 6]]]]
                assert event["spans"] == {"a": [[start, start + 6]]}
                assert "abcdefghijkl" not in lines[-1]
                assert ck.logical(event) == event["logical"]
                del event["coordinates"]
                assert ck.logical(event) == event["logical"]
    finally:
        dl.close()


@pytest.mark.parametrize("fault", ["index", "order", "row", "snapshot", "message", "length"])
def test_coordinate_history(tmp_path, fault):
    path = full(tmp_path / "history", 2, fault="mixed")
    log = path / "steps.jsonl"
    events = list(map(json.loads, log.read_text().splitlines()))
    sources = {k: ck.digest(k) for k in ("text", "a")}
    last, known = {}, {}
    for i, event in enumerate(events):
        event["coordinates"] = dict(
            first_row=2 * i,
            sources=dict(sources),
            rows=[["a", [[0, i, i, 0, 897]]], ["text", [[0, 0, 0, i * 897, (i + 1) * 897]]]],
        )
        ck._check_coordinates(event, 2 * i, 896, known, last, events[0]["occurrences"] if i else {})
        assert ck.logical(event) == event["logical"]
    coords = events[1]["coordinates"]
    chat, text = [r[1][0] for r in coords["rows"]]
    if fault == "index":
        text[2] += 1
    if fault == "order":
        chat[1] = 0
    if fault == "row":
        coords["first_row"] = 1
    if fault == "snapshot":
        coords["sources"]["a"] = ck.digest(42)
    if fault == "message":
        chat[3] = 1
    if fault == "length":
        chat[4] -= 1
    prior = {sid: parts[-1] for sid, parts in events[0]["coordinates"]["rows"]}
    with pytest.raises(ValueError):
        ck._check_coordinates(events[1], 2, 896, known, prior, events[0]["occurrences"])


@pytest.mark.parametrize("fault", [None, "gamma", "freeze", "hard", "shape", "dtype", "key"])
def test_bias_schedule_disk(tmp_path, fault):
    _schedule_disk(tmp_path, None, None, bias=True, fault=fault)


@pytest.mark.parametrize("saved,requested", [(8, 8), (8, 2), (8, None), (None, None), (None, 8)])
def test_chunk_schedule_disk(tmp_path, saved, requested):
    _schedule_disk(tmp_path, saved, requested)


def test_logs_only_resume_replays_unsaved_grain_step(tmp_path):
    _schedule_disk(tmp_path, None, None, logs_only_resume=True)


@pytest.mark.parametrize("case", ["restore", "recipe", "exp_avg", "exp_avg_sq"])
def test_bf16_moments_disk(tmp_path, case):
    _schedule_disk(tmp_path, 8, 8, bias=True, moments=case)


def test_tied_layout_disk(tmp_path):
    _schedule_disk(tmp_path, None, None, tied=True)


@pytest.mark.parametrize("case", ["lazy", "zero", "missing_active", "stateful"])
def test_text_vision_disk(tmp_path, case):
    _schedule_disk(tmp_path, 8, 8, inkling=True, text_only=case)


def test_inkling_layout_disk(tmp_path):
    _schedule_disk(tmp_path, 8, 8, inkling=True)


@pytest.mark.parametrize("corruption", ["extra", "missing", "shape", "dtype", "moment"])
def test_layout_disk_reject(tmp_path, corruption):
    _schedule_disk(tmp_path, None, None, corruption=corruption)


@pytest.mark.parametrize("causal,unit", [(False, None), (True, None), (False, "row")])
def test_infinite_stream_rollover_disk(tmp_path, causal, unit):
    from dataclasses import replace

    from tests.test_grain_loader import Text, config
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_records import convert

    streams, converted = [], []
    for sid, text, suffix in (("a", "abcdefg" * 6, "parquet"), ("b", "xyz" * 17, "lance")):
        src = tmp_path / f"{sid}.jsonl"
        src.write_text(json.dumps(dict(text=text)) + "\n")
        dst = src.with_suffix(f".{suffix}")
        convert(src, dst, stream_id=sid)
        stream = StreamConfig(
            local=str(src),
            stream_id=sid,
            tokenizer_name="test",
            add_bos_eos=False,
            proportion=0.5,
            pack_strategy="hard_truncate",
        )
        streams.append(stream)
        converted.append(stream.model_copy(update={"local": str(dst)}))
    cfg = config(
        streams[0],
        streams=streams,
        processors=[Text, Text],
        asset_files=[(__file__,)] * 2,
        steps=2,
        global_batch_size=2,
        mode="infinite",
    )
    cfg = replace(cfg, causal_rows=causal, mix_unit=unit)
    _schedule_disk(tmp_path, None, None, finite=cfg, resume_cfg=replace(cfg, streams=converted, mix_unit=None))


@pytest.mark.parametrize("handoff", ["generation", "manual", "external", "external_elastic"])
def test_grain_writer_handoff_disk(tmp_path, handoff):
    from dataclasses import asdict, replace

    from titaninfra.checkpointing._generation import WriterGeneration
    from titaninfra.engine.grain import update

    first = WriterGeneration("a" * 64, "b" * 64, 0, "c" * 64, 2)
    manual = WriterGeneration("d" * 64, "e" * 64, 0, "f" * 64, 2)
    folder = tmp_path / "checkpoints"
    parent = folder / "step-1"
    target = folder / "step-2"

    def advance(trainer):
        batches = []

        def step(t, it, u, metrics):
            states = t.engine.checkpointer.states
            model, opt = states["model"], states["optimizer"]
            opt.zero_grad()
            count = 0
            for _ in range(u.gas):
                batch = next(it)
                valid = batch.labels >= 0
                x = batch.input[valid].float().reshape(-1, 1) / 256
                y = batch.labels[valid].float().reshape(-1, 1) / 256
                prediction = sum(layer(x) for layer in model.values())
                loss = (prediction - y).square().sum() / u.global_loss_tokens
                assert torch.isfinite(loss)
                loss.backward()
                count += y.numel()
                batches.append((u, batch.input.tolist(), batch.labels.tolist(), loss.item()))
            assert count == u.global_loss_tokens > 0
            opt.step()
            states["lr_scheduler"].step()
            t.engine.num_completed_steps += 1

        update(trainer, step, iter(trainer.dataloader))
        return batches

    def exercise(stack, start, restore, files):
        original, choice, train = start(stack, None, 1)
        reference = original.engine.checkpointer.states
        with torch.no_grad():
            for param in reference["model"].parameters():
                param.zero_()
        original.transaction = ck.Transaction(original, replace(choice, writer=first), train)
        advance(original)
        assert original.transaction.save(1)
        receipt = ck.verify(parent, full=True)
        info = ck.header(parent)[1]
        assert info["writer"] == asdict(first)
        weights = [p.detach().clone() for p in reference["model"].parameters()]
        expected = advance(original)
        assert all(not torch.equal(a, b) for a, b in zip(weights, reference["model"].parameters(), strict=True))

        external = handoff.startswith("external")
        destination = tmp_path / "new" if external else None
        output = destination / "checkpoints" if external else folder

        def resume(attempt, writer, approval=None, *, read_only=False):
            owner, selected, config = start(stack, None, attempt, read_only=read_only, destination=destination)
            assert selected.path == parent and selected.receipt == receipt
            if external:
                assert not selected.folder and selected.source is None and not selected.model_only
                assert selected.setup(setup(destination)) == setup(destination, parent)
            restore(owner, replace(selected, writer=writer, approved_receipt=approval), config)
            assert owner.dataloader.index == owner.engine.num_completed_steps == 1
            assert ck.peek(owner) == info["next"]
            return owner

        before = files()
        if external:
            writer = manual if handoff == "external_elastic" else None
            interrupted = resume(2, writer)
            assert ck.latest(output) is None and files() == before
            if writer is not None:
                with pytest.raises(ValueError, match="unadmitted Grain writer"):
                    resume(3, None)
                writer = replace(writer, generation=1, epoch="1" * 64)
            successor = resume(4, writer)
            if writer is not None:
                assert advance(interrupted) == expected
                with pytest.raises(ValueError, match="Grain writer"):
                    interrupted.transaction.save(2, last_step=True)
            assert ck.latest(output) is None and files() == before
        elif handoff == "manual":
            for attempt, approval in enumerate((None, "0" * 64), 2):
                with pytest.raises(ValueError, match="exact parent receipt"):
                    resume(attempt, manual, approval)
                assert files() == before
            # A previously selected parent with a still-matching READY can fail its shard check.
            failed, selected, config = start(stack, None, 4)
            assert selected.path == parent and selected.receipt == receipt
            shard = next(parent.glob("*.distcp"))
            raw = shard.read_bytes()
            try:
                shard.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                assert ck.verify(parent) == receipt
                with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                    ck.Transaction(failed, replace(selected, writer=manual, approved_receipt=receipt), config)
            finally:
                shard.write_bytes(raw)
            assert files() == before
            writer = manual
            successor = resume(5, writer, receipt)
        else:
            # Even explicit approval must not displace the live writer on a read-only restore.
            reader = resume(2, manual, receipt, read_only=True)
            assert advance(reader) == expected
            assert reader.transaction.save(2, last_step=True) is False
            assert files() == before
            writer = replace(first, generation=1, epoch="1" * 64)
            successor = resume(3, writer)
            # The approved parent names the first writer, never its uncommitted successor.
            claimed = files()
            with pytest.raises(ValueError, match="exact approved parent"):
                resume(4, manual, receipt)
            assert files() == claimed

        # A destination writer can only fence another writer in the same directory.
        assert ck.latest(folder) == parent and ck.verify(parent, full=True) == receipt
        if not external:
            with pytest.raises(ValueError, match="Grain writer"):
                original.transaction.save(2, last_step=True)
        assert not target.exists() and ck.latest(folder) == parent
        assert ck.verify(parent, full=True) == receipt
        assert advance(successor) == expected
        actual = successor.engine.checkpointer.states
        assert successor.dataloader.state_dict() == original.dataloader.state_dict()
        assert actual["lr_scheduler"].state_dict() == reference["lr_scheduler"].state_dict()
        for key in ("model", "optimizer"):
            torch.testing.assert_close(actual[key].state_dict(), reference[key].state_dict(), atol=0, rtol=0)
        assert successor.transaction.save(2, last_step=True)
        committed = output / "step-2"
        assert ck.latest(committed.parent) == committed and ck.verify(committed, full=True) != receipt
        if external:
            assert files() == before
            selected = ck.select(train.model_copy(update={"resume_from": str(folder)}), setup(destination))
            assert selected.folder and selected.path == committed
        final = ck.header(committed)[1]
        assert final.get("writer") == (asdict(writer) if writer else None)
        assert final["parent"] == receipt and final["ancestors"] == (receipt,)
        assert final["boundaries"] == {receipt: 1}

    _schedule_disk(tmp_path, None, None, exercise=exercise)


def _schedule_disk(
    tmp_path,
    saved,
    requested,
    *,
    bias=False,
    fault=None,
    moments=None,
    inkling=False,
    text_only=None,
    tied=False,
    corruption=None,
    finite=None,
    resume_cfg=None,
    logs_only_resume=False,
    exercise=None,
):
    from contextlib import ExitStack

    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as LR

    from tests.test_grain_loader import config
    from tests.test_grain_plan import stream
    from titaninfra.engine.grain import update

    folder = tmp_path / "checkpoints"
    folder.mkdir()
    if finite is None:
        source = stream(tmp_path, [ch * 897 for ch in "abcd"], pack_strategy="no_pack")
        cfg = config(source.config, global_batch_size=2, steps=2)
    else:
        cfg = finite
    size = 64 if finite is not None else 896
    options = StateDictOptions(flatten_optimizer_state_dict=True)

    def start(stack, chunks, attempt, cfg=cfg, *, read_only=False, destination=None):
        train = recipe(
            steps=2,
            seq_len=size,
            global_batch_size=cfg.global_batch_size,
            grain_end_policy=cfg.mode,
            chunked_loss=chunks is not None,
            loss_num_chunks=chunks or 1,
        )
        if moments and not (attempt == 2 and moments == "recipe"):
            train = train.model_copy(update={"optimizer": {"state_dtype": "bf16"}})
        checkpoint_setup = setup(tmp_path)
        if destination is not None:
            train = train.model_copy(update={"resume_from": str(folder), "dump_folder": str(destination)})
            checkpoint_setup = setup(destination)
        if read_only or (logs_only_resume and attempt > 1):
            from titaninfra.utils.resume import read_only_checkpoint_root

            train = train.model_copy(update={"logging": {"save_weights": False}, "resume_from": str(folder)})
            source_root = read_only_checkpoint_root(train.resume_from)
            checkpoint_setup = CheckpointSetup(source_root, str(tmp_path / f"restart-{attempt}"), None, False)
        selection = ck.select(train, checkpoint_setup)
        dl = cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
        stack.callback(dl.close)
        model = torch.nn.ModuleDict(
            {key: torch.nn.Linear(1, 1, bias=False) for key in ("layers", "lm_head", "tok_embeddings", "norm")}
        )
        if tied:
            model["lm_head"].weight = model["tok_embeddings"].weight
        if inkling:
            from titaninfra.models.inkling2_loop.flavors import model_registry

            model = model_registry("debugmodel").build()
            with torch.no_grad():
                for i, param in enumerate(model.parameters(), 1):
                    param.fill_(i / 512 if attempt == 1 else -1)
                for i, (name, buf) in enumerate(model.named_buffers(), 1):
                    if name.endswith("expert_bias_E"):
                        buf.fill_(i if attempt == 1 else -1)
        if bias:
            layer = model["layers"]
            layer.load_balance_coeff = 0.002 if attempt == 2 and fault == "gamma" else 0.001
            layer.freeze_expert_bias = attempt == 2 and fault == "hard"
            if attempt == 2 and fault == "freeze":
                from titaninfra.config import MoEBiasSchedule

                train = train.model_copy(update={"moe_bias_schedule": MoEBiasSchedule(freeze_after=1)})
            layer.register_buffer(
                "other_bias" if attempt == 2 and fault == "key" else "expert_bias_E",
                torch.arange(
                    5 if attempt == 2 and fault == "shape" else 4,
                    dtype=torch.float64 if attempt == 2 and fault == "dtype" else torch.float32,
                ),
            )
        if text_only == "stateful":
            from titaninfra.engine._pretrain_helpers import _build_optimizer_config
            from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

            install_preserve_state_dtype_on_load_compat()
            container = _build_optimizer_config(train, []).build(model_parts=[model])
            (opt,) = container.optimizers
        else:
            container = None
            opt = torch.optim.AdamW(model.parameters(), lr=train.optimizer.lr)
        schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
        lr = LR(schedule, optimizers=[opt], training_steps=2)

        def states():
            data = dict(
                **model.state_dict(),
                optimizer=container if container is not None else get_optimizer_state_dict(model, opt, options=options),
                lr_scheduler=lr.state_dict(),
                train_state=dict(step=engine.num_completed_steps, ntokens_seen=0),
                grain=manager.states["grain"].state_dict(),
                dataloader=dl.state_dict(),
            )

            if corruption == "extra":
                data["unexpected.weight"] = torch.ones(1)
            if corruption == "missing":
                del data["layers.weight"]
            if corruption == "shape":
                data["layers.weight"] = data["layers.weight"].flatten()
            if corruption == "dtype":
                data["layers.weight"] = data["layers.weight"].double()
            if corruption == "moment":
                data["optimizer"]["state.layers.weight.exp_avg"] = data["layers.weight"].double()
            return data

        def load(target, checkpoint_id, **kwargs):
            data = states()
            if moments:
                for key, value in data["optimizer"].items():
                    if key.endswith((".exp_avg", ".exp_avg_sq")):
                        data["optimizer"][key] = value.bfloat16()
            dcp.load(data, checkpoint_id=checkpoint_id, no_dist=True)
            model.load_state_dict({k: data[k] for k in model.state_dict()})
            if container is not None:
                assert data["optimizer"] is container
            elif moments:
                from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

                install_preserve_state_dtype_on_load_compat()
                with torch.optim.preserve_state_dtype_on_load():
                    set_optimizer_state_dict(model, opt, data["optimizer"], options=options)
            else:
                set_optimizer_state_dict(model, opt, data["optimizer"], options=options)
            lr.load_state_dict(data["lr_scheduler"])
            engine.num_completed_steps = data["train_state"]["step"]
            dl.load_state_dict(data["dataloader"])
            target["grain"].load_state_dict(data["grain"])

        manager = NS(
            folder=Path(checkpoint_setup.dump_folder) / checkpoint_setup.ckpt_subdir,
            load_only=not train.logging.save_weights,
            states=dict(
                model=model,
                optimizer=container if container is not None else opt,
                lr_scheduler=lr,
                train_state={},
                dataloader=dl,
            ),
            _load_checkpoint=load,
            _should_save=lambda *_: True,
            _flattened_model_states_sd=states,
        )
        if destination is not None:
            # Exercise TorchTitan's real folder-vs-initial selection and state
            # filtering. The small CPU fixture supplies the DCP reader above.
            from torchtitan.components.checkpointer import CheckpointManager
            from torchtitan.components.checkpointer.base import FilesystemCheckpointStorage

            initial = selection.setup(checkpoint_setup)
            checkpoint = object.__new__(CheckpointManager)
            vars(checkpoint).update(vars(manager))
            checkpoint.folder = str(manager.folder)
            checkpoint._storage = FilesystemCheckpointStorage()
            checkpoint.initial_load_path = initial.initial_load_path
            checkpoint.initial_load_in_hf = initial.initial_load_in_hf
            checkpoint.initial_load_model_only = selection.model_only
            checkpoint.initial_load_in_hf_quantized = False
            checkpoint._fresh_start_model_view = None
            checkpoint.exclude_from_loading = []
            manager = checkpoint
        engine = NS(model_parts=[model], optim=NS(lr_schedulers=lr), num_completed_steps=0, checkpointer=manager)
        trainer = NS(
            engine=engine,
            dataloader=dl,
            grain_key=json.loads(dl.state_dict()["data_plan"])["planner"]["key"],
            config=NS(training=NS(steps=2), optim=NS(lr_scheduler=schedule)),
            output=NS(identity=NS(run_id="run", attempt=attempt)),
            events=stack.enter_context((tmp_path / f"events-{attempt}").open("w")),
        )
        return trainer, selection, train

    def advance(trainer):
        batches = []

        def step(t, it, u, metrics):
            for _ in range(u.gas):
                batch = next(it)
                if resume_cfg is not None or logs_only_resume:
                    batches.append((u, batch.input.tolist(), batch.labels.tolist()))
            manager = t.engine.checkpointer
            opt = manager.states["optimizer"]
            opt.zero_grad()
            model = manager.states["model"]
            if text_only:
                vision = set(model.vision_encoder.parameters())
                assert len(vision) == 44
                sum(x.sum() for x in model.parameters() if x not in vision).backward()
                assert all(x.grad is None for x in vision)
            else:
                sum(x.sum() for x in model.parameters()).backward()
            opt.step()
            manager.states["lr_scheduler"].step()
            t.engine.num_completed_steps += 1

        update(trainer, step, iter(trainer.dataloader))
        return batches

    def files():
        return {f.relative_to(folder): ck.checksum(f) for f in folder.rglob("*") if f.is_file()}

    def restore(owner, selection, config):
        owner.transaction = transaction = ck.Transaction(owner, selection, config)
        manager = owner.engine.checkpointer
        if hasattr(manager, "load"):
            transaction.validate(transaction.load(manager.load))
        else:
            transaction.read(manager.states, selection.path, from_hf=False)
            transaction.validate(True)
        return transaction

    with ExitStack() as stack:
        if exercise is not None:
            return exercise(stack, start, restore, files)
        trainer, choice, train = start(stack, saved, 1)
        trainer.transaction = ck.Transaction(trainer, choice, train)
        if text_only:
            model = trainer.engine.model_parts[0]
            initial_vision = [p.detach().clone() for p in model.vision_encoder.parameters()]
        advance(trainer)
        if text_only:
            opt = trainer.engine.optim.lr_schedulers.schedulers[0].optimizer
            assert len(opt.state) == 237
            if text_only == "missing_active":
                del opt.state[next(iter(opt.state))]
                with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                    trainer.transaction.save(1)
                return
            if text_only == "zero":
                for param in model.vision_encoder.parameters():
                    opt.state[param] = dict(
                        step=torch.tensor(0.0), exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param)
                    )
        if bias:
            trainer.engine.model_parts[0]["layers"].expert_bias_E.add_(7)
        if moments:
            # Build a mixed-state fixture after a real FP32 CPU step.
            original = trainer.engine.checkpointer.states["optimizer"]
            for state in original.state.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    if key != moments:
                        state[key] = state[key].bfloat16()
            if moments in ("exp_avg", "exp_avg_sq"):
                with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                    trainer.transaction.save(1)
                assert not list(folder.iterdir())
                return
        if corruption:
            with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                trainer.transaction.save(1)
            assert ck.latest(folder) is None
            assert not (folder / "step-1").exists() and not list(folder.rglob("READY"))
            return
        if inkling:
            expected = {k: v.clone() for k, v in trainer.engine.model_parts[0].state_dict().items()}
            assert len(expected) == 289 and sum(k.endswith("expert_bias_E") for k in expected) == 8

        def check_native(owner, step):
            optimizer = owner.engine.optim.lr_schedulers.schedulers[0].optimizer
            current = owner.engine.model_parts[0]
            vision = set(current.vision_encoder.parameters())
            assert len(vision) == 44 and len(optimizer.state) == 281
            for param, initial in zip(current.vision_encoder.parameters(), initial_vision, strict=True):
                assert param.grad is None and torch.equal(param, initial)
            for param, state in optimizer.state.items():
                assert state["step"].item() == (0 if param in vision else step)
                for key in ("exp_avg", "exp_avg_sq"):
                    assert bool(state[key].any()) == (param not in vision)

        assert trainer.transaction.save(1)
        if text_only == "stateful":
            check_native(trainer, 1)
        path = folder / "step-1"
        before = files()
        published = {path, folder / ".grain-commit.lock"}
        assert (path / "READY").is_file()
        if finite is not None and resume_cfg is None:
            middle, _ = ck.header(path)
            assert middle["occurrences"]["chat"]["pending"] == 2
        if not moments:
            expected_batch = advance(trainer)
        if resume_cfg is not None:
            from dataclasses import replace

            from titaninfra.engine.grain import resume_options

            data, _ = ck.header(path)
            assert data["mode"] == "infinite" and data["planner"]["rollover"] == "stream-v1"
            inherited = resume_options(data, train)
            assert inherited["saved_rollover"] == "stream-v1"
            saved_unit = inherited["saved_mix_unit"]
            assert saved_unit == ("row" if cfg.mix_unit == "row" else "input_tokens")
            assert resume_cfg.mix_unit is None
            resume_cfg = replace(
                resume_cfg, saved_mix_unit=saved_unit, saved_rollover=inherited["saved_rollover"]
            )
            assert {k: v["partial_tokens"] for k, v in data["occurrences"].items()} == {"a": 23, "b": 14}
            other, selected, train = start(
                stack, requested, 5, replace(resume_cfg, causal_rows=not resume_cfg.causal_rows)
            )
            with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                ck.Transaction(other, selected, train)
            assert other.dataloader.index == 0
            wrong, selected, train = start(stack, requested, 4, replace(resume_cfg, saved_rollover="legacy"))
            with pytest.raises(ValueError, match="inconsistent Grain"):
                ck.Transaction(wrong, selected, train)
        restored, choice, train = start(stack, requested, 2, resume_cfg or cfg)
        assert choice.path == path
        if resume_cfg is not None:
            assert restored.dataloader.mix_unit == choice.info["schedule"].get("mix_unit", "row") == saved_unit
        actual = choice.info["schedule"]["recipe"]
        assert len(actual) == (10 if saved else 9)
        if saved:
            assert actual[-1] == {"loss_num_chunks": saved}
        dl = restored.dataloader
        initial = dl.state_dict()
        if saved != requested or fault or moments == "recipe":
            with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                ck.Transaction(restored, choice, train)
            assert dl.index == restored.engine.num_completed_steps == 0 and dl.state_dict() == initial
        else:
            tx = restore(restored, choice, train)
            if text_only == "stateful":
                check_native(restored, 1)
            if inkling:
                assert len(choice.info["params"]) == 281
                torch.testing.assert_close(restored.engine.model_parts[0].state_dict(), expected, atol=0, rtol=0)
            if bias:
                torch.testing.assert_close(
                    restored.engine.model_parts[0]["layers"].expert_bias_E, torch.arange(4.0) + 7
                )
            assert dl.index == 1 and ck.peek(restored) == choice.info["next"]
            if moments:
                loaded = restored.engine.checkpointer.states["optimizer"]
                for left, right in zip(original.state.values(), loaded.state.values(), strict=True):
                    for key in ("exp_avg", "exp_avg_sq"):
                        assert right[key].dtype == torch.bfloat16
                        assert torch.equal(left[key], right[key])
            else:
                assert advance(restored) == expected_batch
                if text_only:
                    opt = restored.engine.optim.lr_schedulers.schedulers[0].optimizer
                    for param, initial_param in zip(
                        restored.engine.model_parts[0].vision_encoder.parameters(), initial_vision, strict=True
                    ):
                        assert torch.equal(param, initial_param) and param.grad is None
                        state = opt.state[param]
                        assert (
                            state["step"].item() == 0 and not state["exp_avg"].any() and not state["exp_avg_sq"].any()
                        )
                    assert sum(float(v["step"]) == 2 for v in opt.state.values()) == 237
                if inkling:
                    torch.testing.assert_close(
                        restored.engine.model_parts[0].state_dict(),
                        trainer.engine.model_parts[0].state_dict(),
                        atol=0,
                        rtol=0,
                    )
                assert dl.index == 2 and dl.state_dict() == trainer.dataloader.state_dict()
        assert files() == before and set(folder.iterdir()) == published
        if logs_only_resume:
            assert restored.engine.num_completed_steps == dl.index == 2
            assert tx.save(2, last_step=True) is False
            assert files() == before and set(folder.iterdir()) == published
            # A fresh process can only recover step 1. Repeat the same unsaved
            # update and compare both attempts with uninterrupted training.
            restarted, choice, train = start(stack, requested, 3)
            assert choice.path == path and choice.source is None
            restore(restarted, choice, train)
            assert restarted.engine.num_completed_steps == restarted.dataloader.index == 1
            assert advance(restarted) == expected_batch
            reference = trainer.engine.checkpointer.states
            for owner in (restored, restarted):
                states = owner.engine.checkpointer.states
                assert owner.dataloader.state_dict() == trainer.dataloader.state_dict()
                assert states["lr_scheduler"].state_dict() == reference["lr_scheduler"].state_dict()
                assert states["lr_scheduler"].get_metrics() == reference["lr_scheduler"].get_metrics()
                for key in ("model", "optimizer"):
                    torch.testing.assert_close(states[key].state_dict(), reference[key].state_dict(), atol=0, rtol=0)
            assert files() == before and set(folder.iterdir()) == published
        if finite is not None:
            assert tx.save(2)
            end = folder / "step-2"
            assert (end / "READY").is_file()
            final, _ = ck.header(end)
            if resume_cfg is not None:
                assert final["planner"]["trained"] == {"a": [128, 128, 0], "b": [128, 128, 0]}
                assert final["terminal"] is None
                for line in (end / "steps.jsonl").read_text().splitlines():
                    rows = json.loads(line)["coordinates"]["rows"]
                    assert all(parts[0][0] < parts[-1][0] for _, parts in rows)
            else:
                print("finite", final["finite_budget"], final["terminal"]["totals"])
                assert final["terminal"]["totals"]["selected"] == final["terminal"]["totals"]["trained"]
            last, choice, train = start(stack, requested, 3)
            assert choice.path == end
            restore(last, choice, train)
            assert last.dataloader.state_dict() == dl.state_dict() and last.dataloader.prepare_step() is None
        if text_only == "stateful":
            check_native(restored, 2)
            assert tx.save(2)
            check_native(restored, 2)
            assert ck.select(train, setup(tmp_path)).info["step"] == 2


def test_effective_bias_schedule():
    from titaninfra.config import MoEBiasSchedule
    from titaninfra.models import inkling2_loop
    from titaninfra.models.moe_balance import resolve_balance

    assert inkling2_loop is not None
    layer = torch.nn.Module()
    layer.register_buffer("expert_bias_E", torch.zeros(4))
    model = torch.nn.ModuleDict({"layers": layer})

    def resolve(coeff=None, frozen=False, calibration=2, multiplier=3, freeze=None):
        layer.freeze_expert_bias = frozen
        layer.load_balance_coeff = resolve_balance("inkling2_loop", NS(moe_load_balance_coeff=coeff)).bias_gamma
        # Historical checkpoint metadata can carry a multiplier even when
        # calibration was disabled. New recipes reject that ineffective value.
        schedule = MoEBiasSchedule if calibration else NS
        opts = schedule(calibration_steps=calibration, calibration_multiplier=multiplier, freeze_after=freeze)
        return ck._bias_schedule(model, NS(moe_bias_schedule=opts), 10)

    assert resolve() == resolve(0.001)
    assert resolve() != resolve(multiplier=4)
    assert resolve(calibration=0) == resolve(calibration=0, multiplier=4)
    assert resolve(frozen=True) == resolve(0.002, True, multiplier=4)
    assert resolve(freeze=11) == resolve()
    assert resolve(freeze=5) != resolve()


@pytest.mark.parametrize("fault", ["grad", "exp_avg", "exp_avg_sq"])
def test_idle_encoder_requires_pristine_state(fault):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model.bias.grad = torch.ones_like(model.bias)
    optimizer.step()
    if fault == "grad":
        model.weight.grad = torch.ones_like(model.weight)
    else:
        state = optimizer.state[model.weight]
        state.update(
            step=torch.tensor(0.0), exp_avg=torch.zeros_like(model.weight), exp_avg_sq=torch.zeros_like(model.weight)
        )
        state[fault].fill_(1)
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        ck.contract(model, [optimizer], 1, inactive={"weight"})


def _consume_token_step(loader):
    from tests.test_stream_loss_data import _check

    update = loader.prepare_step()
    iterator = iter(loader)
    for _ in range(update.gas):
        batch = next(iterator)
        if "stream_ids" in batch.model_kwargs.get("loss_kwargs", {}):
            _check(batch)
        assert batch.labels[batch.padding_mask].eq(-100).all()
    loader.commit(update.step)


def _restored_token_peers(rank, root, cfg, expected):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.test_stream_loss_data import _build

    dist.init_process_group(
        "gloo", init_method=(root / "mix-store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for unit, (next_digest, refs, final_state) in expected.items():
            with _build(cfg, rows=1, rank=rank, dp=2) as loader:
                assert loader.mix_unit == "input_tokens"
                state = {"dataloader": loader.state_dict()}
                dcp.load(state, checkpoint_id=root / unit, no_dist=True)
                loader.load_state_dict(state["dataloader"])
                assert loader.mix_unit == unit and loader.state_dict() == state["dataloader"]
                assert ck.peek(NS(dataloader=loader, config=NS(training=NS(steps=2)))) == next_digest
                if rank == 0:
                    assert loader.planner.refs == refs
                update = loader.prepare_step()
                assert update.global_input_tokens == 15 and update.dummy_slots == (0 if unit == "row" else 5)
                _consume_token_step(loader)
                assert loader.state_dict() == final_state
                resaved = loader.state_dict()
            with _build(cfg, rows=1, rank=rank, dp=2) as again:
                again.load_state_dict(resaved)
                assert again.mix_unit == unit and again.state_dict() == final_state
    finally:
        dist.destroy_process_group()


def test_token_dcp_replays_global_draw_after_dp_resize(tmp_path):
    from dataclasses import replace

    from tests.test_grain_plan import _mix_options, stream
    from tests.test_stream_loss_data import _build, _grain

    # The two streams cost one and four inputs. Both policies hit 15 tokens exactly
    # at each step but draw different spans. Restarting the deficit at zero also fails.
    streams = [
        stream(tmp_path, [text] * 24, sid, proportion=0.5, pack_strategy="no_pack").config
        for sid, text in (("z", "AB"), ("a", "xyzab"))
    ]
    cfg = replace(_grain(streams), shuffle=False, seed=2)
    expected = {}
    for unit in ("row", "input_tokens", "loss_tokens"):
        first, second = ("zzzaaa", "zaazza") if unit == "row" else ("zazzzzazz", "zzazzzzaz")
        with _build(replace(cfg, stream_loss_ids=(), **_mix_options(unit)), rows=3) as loader:
            loader.prepare_step()
            assert "".join(r.row.stream_id for r in loader.planner.refs) == first
            _consume_token_step(loader)
            saved = loader.state_dict()
            header = json.loads(saved["data_plan"])
            assert header["version"] == 3
            for meta in (header, header["planner"]):
                if unit == "row":
                    assert "mix_unit" not in meta
                else:
                    assert meta["mix_unit"] == unit
            dcp.save({"dataloader": saved}, checkpoint_id=tmp_path / unit, no_dist=True)
            next_digest = ck.peek(NS(dataloader=loader, config=NS(training=NS(steps=2))))
            refs = loader.planner.refs
            assert "".join(r.row.stream_id for r in refs) == second
            _consume_token_step(loader)
            expected[unit] = (next_digest, refs, loader.state_dict())
        for changed in {"row", "input_tokens"} - {unit}:
            with _build(replace(cfg, mix_unit=changed), rows=3) as wrong:
                before = wrong.state_dict()
                with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
                    wrong.load_state_dict(saved)
                assert wrong.state_dict() == before and wrong.drawn == 0

    torch.multiprocessing.spawn(_restored_token_peers, args=(tmp_path, cfg, expected), nprocs=2)


def _check_resized_group_draw(loader, expected):
    import torch.distributed as dist

    reference, refs, committed = expected
    before = loader.state_dict()
    trainer = NS(dataloader=loader, config=NS(training=NS(steps=loader.main_steps)))
    assert ck.peek(trainer) == ck.update_digest(reference)
    update = loader.prepare_step()
    assert update.row_hashes == reference.row_hashes and update.per_stream == reference.per_stream
    assert update.global_input_tokens == reference.global_input_tokens
    assert update.global_loss_tokens == reference.global_loss_tokens
    if loader.dp_rank == 0:
        assert loader.planner.refs == refs
    # Recount real inputs and supervised labels on the live ranks, excluding
    # the empty slot when a saved three-row prefix spans two DP waves.
    totals = torch.zeros((2, 2), dtype=torch.long)
    for batch in loader.batches:
        ids = batch.model_kwargs["loss_kwargs"]["stream_ids"]
        for column, valid in enumerate((~batch.padding_mask, batch.labels.ne(-100))):
            totals[:, column] += torch.bincount(ids[valid].long(), minlength=2)
    assert totals.sum(0).tolist() == [update.rank_inputs[loader.dp_rank], update.rank_losses[loader.dp_rank]]
    if loader.dp_size > 1:
        dist.all_reduce(totals)
    assert totals.tolist() == [list(reference.per_stream[s][:2]) for s in loader.cfg.stream_loss_ids]
    assert loader.state_dict() == before
    _consume_token_step(loader)
    assert loader.state_dict() == committed
    return update


def _resized_group_peers(rank, root, cfg, expected):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.test_stream_loss_data import _build

    dist.init_process_group(
        "gloo", init_method=(root / "group-store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        with _build(cfg, rows=1, rank=rank, dp=2) as loader:
            assert loader.target == 10
            dcp.load({"dataloader": loader}, checkpoint_id=root / "dp1")
            assert loader.target == 15 and loader.state_dict() == expected[0][2]
            for step, dummy in ((1, 0), (2, 5)):
                update = _check_resized_group_draw(loader, expected[step])
                assert update.gas == (3 if step == 1 else 2) and update.dummy_slots == dummy
            dcp.save({"dataloader": loader}, checkpoint_id=root / "dp2")
    finally:
        dist.destroy_process_group()


def test_infinite_packed_group_loader_dcp_replays_dp1_dp2_dp1(tmp_path):
    """Only the Grain loader and its next draw are checkpointed here."""
    from dataclasses import replace

    from tests.test_grain_plan import stream
    from tests.test_stream_loss_data import _build, _grain

    # Three and four shifted tokens per sentence. At equal proportions
    # the first stream wins exact ties even though its name sorts last.
    streams = [
        stream(
            tmp_path, [letter * length + end for letter in letters], name,
            proportion=0.5, pack_strategy="sentence_boundary", sentence_end_tokens=[end],
        ).config
        for name, letters, length, end in (("z", "ABCD", 3, "Z"), ("a", "abc", 4, "z"))
    ]
    cfg = replace(_grain(streams), steps=5, mode="infinite", budget_policy="cumulative", shuffle=False)
    expected, order = [], []
    with _build(cfg, rows=3) as loader:
        assert loader.target == 15 and loader.mix_unit == "input_tokens"
        for step, rows in enumerate((3, 6, 3, 6, 3)):
            update = loader.prepare_step()
            refs = loader.planner.refs
            assert len(refs) == rows and update.dummy_slots == 0
            for ref in refs:
                (span,) = ref.spans
                assert ref.row.input_tokens == ref.row.loss_tokens == (3 if ref.row.stream_id == "z" else 4)
                order.append((span.occurrence.epoch, ref.row.stream_id, span.occurrence.index))
            _consume_token_step(loader)
            committed = loader.state_dict()
            assert json.loads(committed["data_plan"])["planner"]["group_layout"] == [1, 3, 1]
            expected.append((update, refs, committed))
            if step == 0:
                dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "dp1", no_dist=True)
    assert order == [(epoch, sid, i // 2) for epoch in range(3) for i, sid in enumerate("zazazaz")]
    torch.multiprocessing.spawn(_resized_group_peers, args=(tmp_path, cfg, expected[:3]), nprocs=2)
    with _build(cfg, rows=1) as loader:
        assert loader.target == 5
        dcp.load({"dataloader": loader}, checkpoint_id=tmp_path / "dp2", no_dist=True)
        assert loader.target == 15 and loader.state_dict() == expected[2][2]
        for reference in expected[3:]:
            update = _check_resized_group_draw(loader, reference)
            assert update.gas == len(update.row_hashes) and update.dummy_slots == 0
        assert loader.prepare_step() is None


def _finite_image_draw(loader, docs, step):
    from tests.test_mtp_grain_native_rows import _expected_rows

    first, stop = (0, 2, 6, 9)[step : step + 2]
    before = loader.state_dict()
    trainer = NS(dataloader=loader, config=NS(training=NS(steps=3)))
    next_digest = ck.peek(trainer)
    update = loader.prepare_step()
    assert update.step == step and len(update.row_hashes) == stop - first
    if loader.dp_rank == 0:
        indices = [span.occurrence.index for ref in loader.planner.refs for span in ref.spans]
        assert indices == list(range(first, stop))
    inputs = losses = 0
    it = iter(loader)
    for wave in range(update.gas):
        batch = next(it)
        # Equal-cost rows occupy consecutive slots in rank order. Only the
        # final wave may have a dummy, including an entirely empty rank.
        base = first + (loader.dp_size * wave + loader.dp_rank) * loader.m
        packs = [[docs[i]] if i < stop else [] for i in range(base, base + loader.m)]
        mask, _ = _expected_rows(batch, packs, loader.size)
        loss = batch.model_kwargs["loss_kwargs"]
        assert torch.equal(loss["mtp_target_mask"], mask)
        assert torch.equal(loss["stream_ids"], -batch.padding_mask.int())
        inputs += int((~batch.padding_mask).sum())
        losses += int(batch.labels.ne(-100).sum())
    width = len(docs[0].tokens) - 1
    supervised = sum(t[1] != -100 for t in docs[0].tokens[1:])
    assert inputs == update.rank_inputs[loader.dp_rank]
    assert losses == update.rank_losses[loader.dp_rank]
    assert update.per_stream["mini"] == ((stop - first) * width, (stop - first) * supervised, stop - first)
    assert update.dummy_slots == ((first - stop) % (loader.dp_size * loader.m)) * loader.size
    assert loader.state_dict() == before
    loader.commit(step)
    return next_digest, update.row_hashes, loader.state_dict()


def _finite_image_peers(rank, root, cfg, docs, size, expected):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.test_grain_record_loader import _reader

    dist.init_process_group(
        "gloo", init_method=(root / "finite-store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for step in (1, 2):
            with _reader(cfg, rank=rank, dp=2, local=1, size=size) as loader:
                dcp.load({"dataloader": loader}, checkpoint_id=root / f"finite-{step}")
                assert loader.state_dict() == expected[step - 1][2]
                assert _finite_image_draw(loader, docs, step) == expected[step]
                dcp.save({"dataloader": loader}, checkpoint_id=root / f"finite-{step + 1}")
    finally:
        dist.destroy_process_group()


def test_finite_packed_image_groups_dcp_replay_dp1_dp2_dp1(tmp_path):
    """Replay the penultimate and last draws without carrying a model or optimizer."""
    from dataclasses import replace

    from tests.test_grain_prefetch_media import _mini
    from tests.test_grain_record_loader import _reader

    cfg, _, docs = _mini(tmp_path)
    stream = cfg.streams[0].model_copy(update={"repeat": None, "choose": 9})
    cfg = replace(cfg, streams=[stream], global_batch_size=3)
    # One full image message per row. The 1:2:1 saved layout groups two
    # logical rows even after returning to a one-slot physical wave.
    size = len(docs[0].tokens)
    expected = []
    with _reader(cfg, local=2, size=size) as loader:
        assert loader.main_steps == 3
        for step in range(3):
            expected.append(_finite_image_draw(loader, docs, step))
            planner = json.loads(loader.state_dict()["data_plan"])["planner"]
            assert planner["group_layout"] == [1, 2, 1] and planner["finite_rows"] == 9
            if step == 0:
                dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "finite-1", no_dist=True)
        assert loader.prepare_step() is None
    torch.multiprocessing.spawn(_finite_image_peers, args=(tmp_path, cfg, docs, size, expected), nprocs=2)
    for saved_step in (2, 3):
        with _reader(cfg, local=1, size=size) as cold:
            dcp.load({"dataloader": cold}, checkpoint_id=tmp_path / f"finite-{saved_step}", no_dist=True)
            assert cold.state_dict() == expected[saved_step - 1][2]
            if saved_step == 2:
                assert _finite_image_draw(cold, docs, 2) == expected[2]
            assert cold.prepare_step() is None and cold.state_dict() == expected[-1][2]
            totals = cold.terminal_audit["totals"]
            assert totals["selected"] == totals["trained"] and totals["trained"][2] == 9
            assert totals["dropped"] == [0, 0, 0]


def _restore_with_shared_metadata(rank, root, cfg, initial, expected, refs, final):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.test_stream_loss_data import _build

    dist.init_process_group(
        "gloo", init_method=(root / "metadata-store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        with _build(cfg, rows=1, rank=rank, dp=2) as loader:
            assert loader.state_dict() == initial
            state = {"dataloader": loader.state_dict()}
            dcp.load(state, checkpoint_id=root / "saved", no_dist=True)
            loader.load_state_dict(state["dataloader"])
            assert loader.group.probes == 0 and loader.state_dict() == state["dataloader"]
            # peek includes actual materialized row hashes, not just the selection.
            assert ck.peek(NS(dataloader=loader, config=NS(training=NS(steps=2)))) == expected
            if rank == 0:
                assert loader.planner.refs == refs
            _consume_token_step(loader)
            assert loader.state_dict() == final
    finally:
        dist.destroy_process_group()


def test_shared_metadata_restores_uncached_dcp_with_new_workers_and_dp(tmp_path):
    from dataclasses import replace

    from tests.test_grain_plan import stream
    from tests.test_stream_loss_data import _build, _grain

    streams = [
        stream(tmp_path, texts, sid, choose=2, pack_strategy="no_pack").config
        for sid, texts in (("z", ["ABCDEF", "", "GHIJKL", "MNOPQR", ""]), ("a", ["uvwxyz", "abcdef", "", "ghijkl"]))
    ]
    # Four selected five-input rows, two global updates. Record the DCP
    # before any cache exists so the cold run cannot supply its own oracle.
    cfg = replace(_grain(streams), steps=None, global_batch_size=2, seed=17, window=2)
    with _build(cfg) as loader:
        initial = loader.state_dict()
        _consume_token_step(loader)
        saved = loader.state_dict()
        dcp.save({"dataloader": saved}, checkpoint_id=tmp_path / "saved", no_dist=True)
        expected = ck.peek(NS(dataloader=loader, config=NS(training=NS(steps=2))))
        refs = loader.planner.refs
        _consume_token_step(loader)
        final = loader.state_dict()
        assert json.loads(final["data_plan"])["exclusions"] == {"z": {"empty": 2}, "a": {"empty": 1}}

    cold = replace(cfg, metadata_dir=str(tmp_path / "cold"), shared_metadata_dir=str(tmp_path / "shared"))
    with _build(cold) as loader:
        assert loader.group.probes > 0 and loader.state_dict() == initial
        _consume_token_step(loader)
        assert loader.state_dict() == saved

    warm = replace(cold, metadata_dir=str(tmp_path / "warm"), num_workers=1, window=1)
    torch.multiprocessing.spawn(
        _restore_with_shared_metadata, args=(tmp_path, warm, initial, expected, refs, final), nprocs=2
    )
