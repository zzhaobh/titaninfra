"""Check whether a shell-launched RL controller finds a CPU-prepared Kimi workspace."""

import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.rl.public_config_fixtures import _dense, _make_config
from titaninfra.compile_cache import artifacts, flashinfer, launch
from titaninfra.config import CompileCacheConfig, KernelConfig, MoonViTSDPA, _decoder

_LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/tools/launch_multinode.sh"


@pytest.mark.parametrize("case", ["renamed", "no_export"])
def test_preparation_follows_worker_jit_across_names_and_exports(tmp_path, monkeypatch, case):
    rl = _make_config()
    worker = _decoder.rl_worker(rl.model)
    assert worker.vllm_moe_jit == "flashinfer_trtllm"
    if case == "renamed":
        original = _decoder.decoder_shape(rl.model)
        rl.model.name = "kimi_vl/A3B"
        assert _decoder.decoder_shape(rl.model) == original
    else:
        assert worker.weight_export is not None
        worker = replace(worker, weight_export=None)
    monkeypatch.setattr(_decoder, "rl_worker", lambda model: worker)
    session = launch.CacheSession(tmp_path.resolve(), "local")
    monkeypatch.setattr(launch, "cache_session", lambda policy, profile: nullcontext(session))
    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda path: {"CUDA_VISIBLE_DEVICES": ""})
    monkeypatch.setattr(flashinfer, "utilities_ready", lambda path, *, include_sampling: True)
    policy = CompileCacheConfig(directory=str(tmp_path.resolve() / "local"))
    assert launch.prepare_rl_cache(rl, policy=policy) is session


@pytest.mark.parametrize("case", ["dense", "same_shape", "no_worker_jit", "trainer_only"])
def test_preparation_requires_qualified_worker_and_kernels(tmp_path, monkeypatch, case):
    rl = _make_config(model=_dense()) if case == "dense" else _make_config()
    if case == "same_shape":
        original = _decoder.decoder_shape(rl.model)
        rl.model.name = "kimi_vl/A3B"
        assert _decoder.decoder_shape(rl.model) == original
    elif case == "no_worker_jit":
        worker = replace(_decoder.rl_worker(rl.model), vllm_moe_jit=None)
        assert worker.weight_export is not None
        monkeypatch.setattr(_decoder, "rl_worker", lambda model: worker)
    elif case == "trainer_only":
        rl.model.kernels = KernelConfig(overrides=(MoonViTSDPA(),))

    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported RL preparation must skip the workspace and FlashInfer builder")

    monkeypatch.setattr(launch, "cache_session", unexpected)
    monkeypatch.setattr(flashinfer, "prewarm_environment", unexpected)
    policy = CompileCacheConfig(directory=str(tmp_path.resolve() / "local"))
    assert launch.prepare_rl_cache(rl, policy=policy, include_sampling=True) is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["TRITON_CACHE_DIR", "FLASHINFER_CACHE_DIR"])
def test_preparation_respects_external_cache_owner(tmp_path, monkeypatch, key):
    def unexpected(*args, **kwargs):
        pytest.fail("An externally owned cache must not be opened by automatic preparation")

    monkeypatch.setattr(launch, "cache_session", unexpected)
    rl = _make_config()
    external = {key: str(tmp_path / "external")}
    with patch.dict(os.environ, external, clear=True):
        assert launch.prepare_rl_cache(rl) is None
        assert dict(os.environ) == external
    assert not list(tmp_path.iterdir())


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
