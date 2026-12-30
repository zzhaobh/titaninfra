"""Exercise OfflineTrainer admission through the CPU torchrun agent store."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_CASES = ("same", "shard", "sizes", "missing", "changed_after_read", "legacy")


def worker(root):
    import torch
    import torch.distributed as dist

    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra import OfflineTrainer
    from titaninfra.config import ClusterConfig, StreamConfig, preflight
    from titaninfra.engine import pretrain
    from titaninfra.monitoring import output
    from titaninfra.planning.admission import bind_launch

    class Claimed(Exception):
        pass

    rank = int(os.environ["RANK"])
    assert int(os.environ["LOCAL_WORLD_SIZE"]) == int(os.environ["WORLD_SIZE"]) == 2
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    original = output.resolve_lifecycle
    rows = {}
    for case in _CASES:
        model = make_test_model_config(name="qwen3/0.6B", dp_replicate=2 if case == "shard" and rank == 1 else 1)
        train = make_test_train_config(
            dump_folder=str(root / case),
            data_loading="full_preload",
            seq_len=128,
            global_batch_size=4,
            steps=2,
            scheduler={"warmup_steps": 1},
            accelerator_graph="off",
        )
        stream = StreamConfig(local=str(root / "unused.jsonl"), tokenizer_name="qwen3", pack_strategy="no_pack")
        path = root / f"{case}.{rank}.json"
        os.environ.pop("TITANINFRA_PLAN", None)
        plan_sha = None
        if case != "legacy" and not (case == "missing" and rank == 1):
            plan = preflight(
                model=model,
                train=train,
                cluster=ClusterConfig(gpus_per_node=2),
                node_counts=(1, 2) if case == "sizes" and rank == 1 else (1,),
            )
            payload = json.loads(plan.to_json())
            # Different paths and whitespace may still identify the same admission.
            path.write_text(json.dumps(payload, indent=rank + 1))
            plan_sha = payload["sha256"]
            os.environ["TITANINFRA_PLAN"] = str(path)
            assert bind_launch(model=model, train=train, world_size=2) == plan.require_valid(1)

        def after_local_binding(*args, selected=case, report=path, **kwargs):
            if selected == "changed_after_read" and rank == 1:
                report.write_text("{}")  # Only this private test fixture. Never read it twice.
            raise Claimed(original(*args, timeout_seconds=15, **kwargs))

        # Stop immediately after the real handshake, before any engine, model or dataset work.
        with (
            patch.object(output, "resolve_lifecycle", after_local_binding),
            patch.object(pretrain, "_run_train", side_effect=AssertionError("unexpected engine startup")),
        ):
            try:
                OfflineTrainer(model, train, [stream]).run()
            except Claimed as stop:
                (identity,) = stop.args
                rows[case] = dict(
                    status="claimed",
                    plan=plan_sha,
                    bound=getattr(identity, "plan_sha256", None),
                    attempt=identity.attempt,
                    run=identity.run_id,
                )
            except RuntimeError as exc:
                if "bootstrap configuration mismatch" not in str(exc):
                    raise
                rows[case] = dict(status="rejected", plan=plan_sha)
            else:
                raise AssertionError("ordinary run bypassed the identity handshake")
        assert not torch.cuda.is_initialized() and not dist.is_initialized()
    (root / f"worker-{rank}.json").write_text(json.dumps(rows))


def test_real_worker_plan_agreement(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(Path.cwd()), os.environ.get("PYTHONPATH")))),
        "OMP_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    for key in ("TITANINFRA_PLAN", "TITANINFRA_RUN_IDENTITY", "TORCHELASTIC_RESTART_COUNT"):
        env.pop(key, None)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--max-restarts=0",
            str(Path(__file__).resolve()),
            str(tmp_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    a, b = (json.loads((tmp_path / f"worker-{rank}.json").read_text()) for rank in (0, 1))
    for case in ("shard", "sizes", "missing"):
        assert a[case]["plan"] != b[case]["plan"]
        assert a[case]["status"] == b[case]["status"] == "rejected", (case, a, b)
        assert not (tmp_path / case).exists(), "a mismatched group must not claim an output path"
    for case in ("same", "changed_after_read", "legacy"):
        assert a[case] == b[case] and a[case]["status"] == "claimed"
        assert a[case]["plan"] == a[case]["bound"]


def test_explicit_identity_binds_only_its_attempt_plan(tmp_path, monkeypatch):
    from tests.conftest import make_test_train_config
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    for name in ("TITANINFRA_RUN_IDENTITY", "WORLD_SIZE", "RANK", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(name, raising=False)
    train = make_test_train_config(dump_folder=str(tmp_path))
    with pytest.raises(ValueError, match="plan_sha256"):
        resolve_lifecycle(train, inferred_task="pretrain", plan_sha256="z" * 64)
    assert not list(tmp_path.iterdir())
    first = resolve_lifecycle(train, inferred_task="pretrain", plan_sha256="a" * 64)
    second = resolve_lifecycle(train, inferred_task="pretrain", plan_sha256="b" * 64)
    assert first.config_digest == second.config_digest
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", first.to_json())
    assert resolve_lifecycle(train, inferred_task="pretrain", plan_sha256="a" * 64) == first
    for other in (None, "b" * 64):
        with pytest.raises(ValueError, match="identity conflicts"):
            resolve_lifecycle(train, inferred_task="pretrain", plan_sha256=other)
    bad = dict(json.loads(first.to_json()), plan_sha256=42)
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", json.dumps(bad))
    with pytest.raises(ValueError, match="plan_sha256"):
        resolve_lifecycle(train, inferred_task="pretrain")


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
