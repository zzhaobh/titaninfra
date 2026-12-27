"""Contract for opt-in compiler tracing before a worker imports torch."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/tools/launch_compiler_trace.sh"


def _run(trace_dir: Path, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(LAUNCHER), str(trace_dir), "--", *command],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_environment_precedes_import_and_arguments_are_unchanged(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace one"
    probe = (
        "import json, os, sys; "
        "assert 'torch' not in sys.modules; "
        "print(json.dumps([os.environ['TORCH_TRACE'], sys.argv[1:]]))"
    )
    args = ("with space", "", "--literal=$HOME", "*", "a\nb")
    result = _run(trace_dir, sys.executable, "-c", probe, *args)
    assert result.returncode == 0, result.stderr
    trace, actual_args = json.loads(result.stdout)
    assert trace == str(trace_dir.resolve())
    assert actual_args == list(args)
    assert trace_dir.is_dir()
    manifest = json.loads((trace_dir / "launch.json").read_text())
    assert manifest["argv"] == [sys.executable, "-c", probe, *args]
    assert manifest["trace_dir"] == str(trace_dir.resolve())


def test_child_process_inherits_trace_directory(tmp_path: Path) -> None:
    trace_dir = tmp_path / "attempt"
    probe = (
        "import os, subprocess, sys; "
        "child = subprocess.check_output([sys.executable, '-c', "
        "'import os; print(os.environ[\"TORCH_TRACE\"])'], text=True); "
        "assert child.strip() == os.environ['TORCH_TRACE']"
    )
    result = _run(trace_dir, sys.executable, "-c", probe)
    assert result.returncode == 0, result.stderr


def test_existing_attempt_is_never_overwritten(tmp_path: Path) -> None:
    trace_dir = tmp_path / "attempt"
    trace_dir.mkdir()
    existing = trace_dir / "rank0.log"
    existing.write_text("previous trace")
    result = _run(trace_dir, sys.executable, "-c", "raise RuntimeError('executed')")
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert existing.read_text() == "previous trace"


def test_root_allocates_a_unique_attempt(tmp_path: Path) -> None:
    root = tmp_path / "trace-root"
    probe = "import os; print(os.environ['TORCH_TRACE'])"
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--root", str(root), "--", sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    attempts = list(root.glob("attempt-*"))
    assert len(attempts) == 1
    assert result.stdout.strip() == str(attempts[0].resolve())


@pytest.mark.skipif(shutil.which("torchrun") is None, reason="torchrun is not installed")
def test_torchrun_workers_inherit_trace_directory(tmp_path: Path) -> None:
    trace_dir = tmp_path / "distributed"
    probe = tmp_path / "worker.py"
    probe.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "trace = Path(os.environ['TORCH_TRACE'])\n"
        "assert trace.is_dir()\n"
        "(trace / ('worker-' + os.environ['LOCAL_RANK'])).write_text(str(trace))\n"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [
            "bash", str(LAUNCHER), str(trace_dir), "--", "torchrun",
            "--standalone", "--nproc-per-node=2", str(probe),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert {path.name for path in trace_dir.iterdir()} >= {"worker-0", "worker-1"}
    assert (trace_dir / "worker-0").read_text() == str(trace_dir.resolve())
    assert (trace_dir / "worker-1").read_text() == str(trace_dir.resolve())
