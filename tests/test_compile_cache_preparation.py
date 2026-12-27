"""Check whether a shell-launched RL controller finds a CPU-prepared Kimi workspace."""

import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.rl.public_config_fixtures import _make_config
from titaninfra.compile_cache import artifacts, flashinfer, launch

_LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/tools/launch_multinode.sh"


@pytest.mark.parametrize(
    "change,expected",
    [
        ({}, "local"),
        ({"TORCHINDUCTOR_FX_GRAPH_CACHE": "1"}, "fresh"),
        ({"PYTHONHASHSEED": "8"}, "fresh"),
        ({"TRITON_CACHE_DIR": "external"}, None),
    ],
)
def test_preparation_to_shell_controller(tmp_path, monkeypatch, change, expected):
    root = tmp_path.resolve()
    rl = _make_config()
    # Keep host network and accelerator discovery tools off the launcher's PATH.
    tools = root / "bin"
    tools.mkdir()
    for name in ("dirname", "mkdir"):
        (tools / name).symlink_to(shutil.which(name))
    (tools / "python3").symlink_to(sys.executable)
    (tools / "nvidia-smi").symlink_to(shutil.which("false"))
    env = {
        "HOME": str(root),
        "PATH": str(tools),
        "LOCAL_CACHE_ROOT": str(root / "cache"),
        "PYTHONHASHSEED": "7",
        "CUDA_VISIBLE_DEVICES": "0,1,2",
    }

    def probe(*, build):
        return {
            "build": build,
            "torch": "2.16.0",
            "triton": "3.9.0",
            "vllm": "0.35.0",
            "cuda": "13.2",
            "driver": "580",
            "gpu": flashinfer.QUALIFIED_GPU,
            "arch": "9.0",
            "flashinfer": "0.7.8",
        }

    def build(command, *, check, env, stdout, umask):
        assert umask == 0o077
        assert check and command[-2] == "titaninfra.compile_cache.flashinfer"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        (Path(env["FLASHINFER_CACHE_DIR"]) / "prepared").write_bytes(b"cpu stub")

    monkeypatch.setattr(launch, "workload_compatibility", partial(artifacts.workload_compatibility, probe=probe))
    monkeypatch.setattr(flashinfer, "version", lambda package: "0.7.8")
    # Match the shell's default FX policy explicitly on the preparation host.
    with (
        patch.dict(os.environ, env | {"TORCHINDUCTOR_FX_GRAPH_CACHE": "0"}, clear=True),
        patch.object(subprocess, "run", build),
    ):
        prepared = launch.prepare_rl_cache(rl)
        assert prepared is not None and prepared.source == "fresh" and prepared.runtime.is_relative_to(root)

    controller = root / "controller.py"
    controller.write_text("import json, os\nprint(json.dumps(dict(os.environ)))\n")
    result = subprocess.run(
        ["/bin/bash", _LAUNCHER, "--controller", controller],
        cwd=root,
        env=env | change,
        check=True,
        text=True,
        capture_output=True,
        timeout=10,
    )
    inherited = json.loads(result.stdout.splitlines()[-1])
    with patch.dict(os.environ, inherited, clear=True):
        with launch.training_cache(rl.model, rl.train, rl=rl) as current:
            if expected is None:
                assert current is None and os.environ["TRITON_CACHE_DIR"] == "external"
            else:
                assert current is not None and current.source == expected
                assert (current.runtime == prepared.runtime) == (expected == "local")
                assert (Path(os.environ["FLASHINFER_CACHE_DIR"]) / "prepared").exists() == (expected == "local")
