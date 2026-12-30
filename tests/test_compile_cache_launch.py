"""Exercise launch policy without importing torch or querying a real accelerator."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.compile_cache import launch, storage
from titaninfra.compile_cache.artifacts import seal_runtime_cache
from titaninfra.config import CompileCacheConfig

PROFILE = dict(revision="code", operators="matmul", shapes="16", parallelism="tp1", compiler="native")


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    hardware = dict.fromkeys(("torch", "triton", "flashinfer", "vllm", "cuda", "driver", "gpu"), "test")
    hardware["flashinfer"] = "0.7.6.post1"
    monkeypatch.setattr(
        launch, "workload_compatibility", lambda profile: dict(hardware, arch="9.0", build=profile["revision"])
    )
    monkeypatch.setenv("TRITON_CACHE_DIR", "external")
    return root


def policy(root, mode="auto", **kwargs):
    return CompileCacheConfig(mode=mode, directory=str(root / "node"), **kwargs)


def test_reopen_only_after_success(local):
    with launch.cache_session(policy(local), PROFILE) as first:
        assert first.source == "fresh"
        assert os.environ["TITANINFRA_COMPILE_CACHE_MODE"] == "auto"
        assert os.environ["TRITON_CACHE_DIR"] == str(first.runtime / "triton")
        (first.runtime / "triton" / "build").write_bytes(b"original")
    assert os.environ["TRITON_CACHE_DIR"] == "external"
    with launch.cache_session(policy(local), PROFILE) as second:
        assert second.runtime == first.runtime and second.source == "local"
    with pytest.raises(RuntimeError, match="objective failed"):
        with launch.cache_session(policy(local), PROFILE) as failed:
            assert failed.runtime == first.runtime
            raise RuntimeError("objective failed")
    with launch.cache_session(policy(local), PROFILE) as following:
        assert following.runtime != first.runtime
    assert os.environ["TRITON_CACHE_DIR"] == "external"


def test_isolation(local):
    with launch.cache_session(policy(local), PROFILE) as first:
        with launch.cache_session(policy(local), PROFILE) as busy:
            assert busy.runtime != first.runtime
    for mode in ("cold", "off"):
        with launch.cache_session(policy(local, mode), PROFILE) as other:
            assert other.runtime != first.runtime
            if mode == "off":
                assert os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] == "1"
                assert os.environ["VLLM_DISABLE_COMPILE_CACHE"] == "1"
                assert os.environ["USE_PYTORCH_KERNEL_CACHE"] == "0"
    with launch.cache_session(policy(local), PROFILE) as repeat:
        assert repeat.runtime == first.runtime
    with launch.cache_session(policy(local), PROFILE | {"revision": "changed"}) as changed:
        assert changed.runtime != first.runtime


def test_each_managed_launch_has_an_independent_worker_identity(local, monkeypatch):
    key = "TITANINFRA_COMPILE_CACHE_LAUNCH_ID"
    monkeypatch.setenv(key, "parent")
    ids = set()
    for _ in range(2):
        with launch.cache_session(policy(local), PROFILE) as current:
            value = os.environ[key]
            record = current.runtime.parent / f"launch-{value}.json"
            assert len(value) == 32 and json.loads(record.read_bytes())["environment"][key] == value
            ids.add(value)
        assert os.environ[key] == "parent"
    assert len(ids) == 2 and current.source == "local"


def test_other_thread_cannot_inherit_or_replace_a_managed_launch(local, monkeypatch):
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE", raising=False)

    def competing():
        with launch.cache_session(policy(local, "cold"), PROFILE):
            pytest.fail("overlapping cache environment")

    def competing_trainer():
        with launch.training_cache(None, None):
            pytest.fail("overlapping launch mistaken for an external cache")

    with launch.cache_session(policy(local), PROFILE) as owner, ThreadPoolExecutor(max_workers=1) as pool:
        for call in (competing, competing_trainer):
            with pytest.raises(RuntimeError, match="separate processes"):
                pool.submit(call).result(timeout=2)
            assert os.environ["TRITON_CACHE_DIR"] == str(owner.runtime / "triton")
    assert os.environ["TRITON_CACHE_DIR"] == "external"


@pytest.mark.parametrize("damage", ["object", "receipt", "directory"])
def test_damaged_local_build_gets_a_new_path(local, damage):
    with launch.cache_session(policy(local), PROFILE) as original:
        path = original.runtime / "inductor" / "kernel"
        path.write_bytes(b"123")
    if damage == "receipt":
        (original.runtime / "cache_receipt.json").write_bytes(b"not-json")
    elif damage == "directory":
        (original.runtime / "triton").rmdir()
    else:
        path.write_bytes(b"456")
    with launch.cache_session(policy(local), PROFILE) as session:
        assert session.runtime != original.runtime
        assert session.reason
        assert not (session.runtime / "inductor" / "kernel").exists()
    assert original.runtime.is_dir()


def _verified_seed(local):
    sealed = local / "sealed"
    sealed.mkdir()
    relative = Path("inductor/ab") / ("a" * 64 + ".best_config")
    with launch.cache_session(policy(local, "cold"), PROFILE) as source:
        (source.runtime / relative).parent.mkdir()
        (source.runtime / relative).write_text('{"configs_hash":"ok"}')
    data = json.loads((source.runtime / "cache_receipt.json").read_bytes())
    sha = seal_runtime_cache(source.runtime, sealed / "manifest.json", compatibility=data["compatibility"])
    seed = dict(shared_directory=str(sealed), seed_sha256=sha)
    return source, relative, seed


@pytest.mark.parametrize("expected", ["fresh", "seed"])
def test_evicted_build_restarts_in_a_private_workspace(local, expected):
    with launch.cache_session(policy(local), PROFILE) as first:
        assert first.reason is None
    build = first.runtime.parent
    marker = build.parent / "ready"
    build.rename(local / "evicted")
    assert marker.read_text() == build.name

    seed = {}
    if expected == "seed":
        source, relative, seed = _verified_seed(local)
    configured = policy(local, **seed)
    with launch.cache_session(configured, PROFILE) as replacement:
        assert replacement.source == expected
        (receipt,) = replacement.runtime.parent.glob("launch-*.json")
        assert json.loads(receipt.read_bytes())["reason"] == "local build directory missing"
        assert replacement.runtime.parent != build and not marker.exists()
        assert os.environ["TRITON_CACHE_DIR"] == str(replacement.runtime / "triton")
        if expected == "seed":
            assert (replacement.runtime / relative).read_bytes() == (source.runtime / relative).read_bytes()
    with launch.cache_session(configured, PROFILE) as restart:
        assert restart.source == "local" and restart.runtime == replacement.runtime
    assert os.environ["TRITON_CACHE_DIR"] == "external"


def test_eviction_and_unmounted_source_record_both_misses(local):
    source, relative, seed = _verified_seed(local)
    configured = policy(local, **seed)
    with launch.cache_session(configured, PROFILE) as initial:
        assert initial.source == "seed"
    initial.runtime.parent.rename(local / "evicted")
    source.runtime.rename(local / "sealed" / "moved")

    with pytest.raises(FileNotFoundError):
        with launch.cache_session(policy(local, "warm", **seed), PROFILE):
            pytest.fail("warm must use the sealed source path")
    with launch.cache_session(configured, PROFILE) as fresh:
        assert fresh.source == "fresh" and not (fresh.runtime / relative).exists()
        receipt = fresh.runtime.parent / f"launch-{os.environ['TITANINFRA_COMPILE_CACHE_LAUNCH_ID']}.json"
        reason = json.loads(receipt.read_bytes())["reason"]
        assert "local build directory missing" in reason
        assert "seed rejected" in reason
    with launch.cache_session(configured, PROFILE) as restart:
        assert restart.source == "local" and restart.runtime == fresh.runtime


def test_verified_seed_fallback_and_local_priority(local):
    source, relative, seed = _verified_seed(local)
    with launch.cache_session(policy(local, "warm", **seed), PROFILE) as a:
        assert a.source == "seed"
        (a.runtime / relative).write_bytes(b"updated")
    with launch.cache_session(policy(local, "warm", **seed), PROFILE) as b:
        assert b.runtime != a.runtime and json.loads((b.runtime / relative).read_bytes()) == {"configs_hash": "ok"}
    with launch.cache_session(policy(local, **seed), PROFILE) as staged:
        assert staged.source == "seed"
    (source.runtime / relative).write_bytes(b"bad")
    with launch.cache_session(policy(local, **seed), PROFILE) as repeat:
        assert repeat.source == "local"
    with pytest.raises(ValueError, match="digest"):
        with launch.cache_session(policy(local, "warm", **seed), PROFILE):
            pytest.fail("corrupt seed launched")
    with launch.cache_session(policy(local, **seed), PROFILE, slot="rank-2") as clean:
        assert clean.reason and clean.source == "fresh"
        assert not (clean.runtime / relative).exists()
    assert os.environ["TRITON_CACHE_DIR"] == "external"


def test_launch_context_preserves_external_paths_and_skips_cpu(local, monkeypatch):
    monkeypatch.delenv("TITANINFRA_COMPILE_CACHE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with launch.training_cache(None, None) as session:
        assert session is None
        assert os.environ["TRITON_CACHE_DIR"] == "external"
    monkeypatch.delenv("TRITON_CACHE_DIR")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with launch.training_cache(None, None) as session:
        assert session is None


@pytest.mark.parametrize("rl", [False, True])
def test_public_launch_owns_cache_until_return(local, monkeypatch, rl):
    from tests.conftest import make_test_model_config, make_test_train_config
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.config import StreamConfig
    from titaninfra.rl import RLTrainer

    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE", policy(local, "off").model_dump_json())
    captured = []

    def inspect(*args, **kwargs):
        captured.append(Path(os.environ["TRITON_CACHE_DIR"]))
        assert captured[-1].is_relative_to(local / "node") and captured[-1].is_dir()
        assert os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] == "1"
        return "finished"

    if rl:
        config = _make_config()
        monkeypatch.setattr(RLTrainer, "_bind_allocation", lambda *args: None)
        monkeypatch.setattr(RLTrainer, "_run_with_output", inspect)
        result = RLTrainer(config).run()
    else:
        from titaninfra import OfflineTrainer
        from titaninfra.engine import pretrain

        monkeypatch.setattr(pretrain, "run_train", inspect)
        result = OfflineTrainer(
            make_test_model_config(name="qwen3/8B"),
            make_test_train_config(steps=100),
            [StreamConfig(tokenizer_name="qwen3", local="/train")],
        ).run()
    assert result == "finished" and len(captured) == 1
    assert os.environ["TRITON_CACHE_DIR"] == "external"


def test_unconfirmed_teardown_never_reopens_existing_build(local):
    with launch.cache_session(policy(local), PROFILE) as session:
        pass
    with launch.cache_session(policy(local), PROFILE) as next_owner:
        assert next_owner.runtime == session.runtime
        next_owner.reusable = False
    with launch.cache_session(policy(local), PROFILE) as other:
        assert other.runtime != session.runtime


def test_training_without_optional_serving_packages(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from titaninfra.compile_cache import artifacts

    def installed(package):
        if package in ("vllm", "flashinfer-python"):
            raise PackageNotFoundError(package)
        return "2.16.0"

    monkeypatch.setattr(artifacts, "version", installed)
    monkeypatch.setattr(artifacts.subprocess, "check_output", lambda *args, **kwargs: "NVIDIA test, 9.0, 555\n")
    identity = artifacts.workload_compatibility(PROFILE)
    assert identity["flashinfer"] == identity["vllm"] == "unavailable"


def test_prepare_known_rl_utilities_in_final_path_with_hidden_gpus(local, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer

    rl = _make_config()
    calls = []

    def native(command, *, check, env, stdout, umask):
        assert umask == 0o077
        assert command[-2] == "titaninfra.compile_cache.flashinfer"
        assert env["CUDA_VISIBLE_DEVICES"] == "" and check
        target = Path(command[-1])
        assert env["TRITON_CACHE_DIR"] == str(target / "triton")
        calls.append(target)
        stdout.write(b'{"elapsed_seconds":1}')

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda root: {"CUDA_VISIBLE_DEVICES": ""})
    monkeypatch.setattr(launch.subprocess, "run", native)
    for mode in ("cold", "off"):
        assert launch.prepare_rl_cache(rl, policy=policy(local, mode)) is None
    prepared = launch.prepare_rl_cache(rl, policy=policy(local))
    assert calls == [prepared.runtime]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    # A local receipt alone does not prove that the requested modules exist.
    assert launch.prepare_rl_cache(rl, policy=policy(local)).source == "local"
    assert calls == [prepared.runtime, prepared.runtime]
    monkeypatch.setattr(launch.shutil, "which", lambda key: key)
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE", policy(local).model_dump_json())
    with launch.training_cache(rl.model, rl.train, rl=rl) as session:
        assert session.source == "local" and session.runtime == calls[0]


@pytest.mark.parametrize("pin", ["0.7.6.post1", "0.7.8"])
def test_offline_preparation_checks_requested_modules_even_after_training(local, monkeypatch, pin):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer, profile

    rl = _make_config()
    configured = policy(local)
    compatibility = launch.workload_compatibility
    monkeypatch.setattr(launch, "workload_compatibility", lambda p: dict(compatibility(p), flashinfer=pin))
    monkeypatch.setattr(profile, "recipe_profile", lambda *args, **kwargs: PROFILE)
    with launch.cache_session(configured, PROFILE) as prior:
        # An earlier job used only Inductor.
        (prior.runtime / "inductor" / "entry").write_bytes(b"existing")
    root = prior.runtime / "flashinfer" / ".cache" / "flashinfer"
    monkeypatch.setattr(
        flashinfer, "prewarm_environment", lambda path: {"CUDA_VISIBLE_DEVICES": "", "FLASHINFER_CACHE_DIR": str(root)}
    )
    builds = []
    stale = set()

    def build(command, *, env, stdout, check, umask):
        assert umask == 0o077
        assert env["CUDA_VISIBLE_DEVICES"] == "" and check
        sampling = "--include-sampling" in command
        builds.append(sampling)
        for name in ["trtllm_utils", "moe_utils"] + (["sampling"] if sampling else []):
            directory = root / pin / "90a" / "cached_ops" / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{name}.so").touch()
            stale.discard(name)

    def check_ninja(directory):
        if directory.name in stale:
            raise RuntimeError("Ninja scheduled a rebuild")

    monkeypatch.setattr(launch.subprocess, "run", build)
    monkeypatch.setattr(flashinfer, "_require_no_build", check_ninja)
    for sampling in (False, False, True, False, True):
        result = launch.prepare_rl_cache(rl, policy=configured, include_sampling=sampling)
        assert result.runtime == prior.runtime and result.source == "local"
    assert builds == [False, True]
    stale.add("moe_utils")
    assert launch.prepare_rl_cache(rl, policy=configured).runtime == prior.runtime
    assert builds == [False, True, False]
    assert (prior.runtime / "inductor" / "entry").read_bytes() == b"existing"


def test_failed_prebuild_leaves_no_reusable_workspace(local, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer

    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda root: {"CUDA_VISIBLE_DEVICES": ""})

    def fail(*args, **kwargs):
        raise launch.subprocess.CalledProcessError(1, "native build")

    monkeypatch.setattr(launch.subprocess, "run", fail)
    assert launch.prepare_rl_cache(_make_config(), policy=policy(local)) is None
    assert not list((local / "node").rglob("ready"))


@pytest.mark.parametrize("changed", [False, True])
def test_native_failure_can_keep_only_an_unchanged_seal(local, monkeypatch, changed):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer, profile

    configured = policy(local)
    monkeypatch.setattr(profile, "recipe_profile", lambda *args, **kwargs: PROFILE)
    with launch.cache_session(configured, PROFILE) as prior:
        path = prior.runtime / "triton" / "kernel"
        path.write_bytes(b"trained")

    def failed(*args, **kwargs):
        if changed:
            path.write_bytes(b"partial")
        raise launch.subprocess.CalledProcessError(1, "builder")

    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda path: {})
    monkeypatch.setattr(launch.subprocess, "run", failed)
    assert launch.prepare_rl_cache(_make_config(), policy=configured) is None
    with launch.cache_session(configured, PROFILE) as following:
        assert following.source == ("fresh" if changed else "local")
        assert (following.runtime == prior.runtime) is (not changed)


def test_ineligible_offline_preparation_keeps_valid_training_cache(local, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer, profile

    configured = policy(local)
    monkeypatch.setattr(profile, "recipe_profile", lambda *args, **kwargs: PROFILE)
    with launch.cache_session(configured, PROFILE) as prior:
        (prior.runtime / "triton" / "kernel").write_bytes(b"trained")

    def unsupported(path):
        raise ValueError("unsupported device")

    monkeypatch.setattr(flashinfer, "prewarm_environment", unsupported)
    assert launch.prepare_rl_cache(_make_config(), policy=configured) is None
    with launch.cache_session(configured, PROFILE) as following:
        assert following.source == "local" and following.runtime == prior.runtime
        assert (following.runtime / "triton" / "kernel").read_bytes() == b"trained"


@pytest.mark.parametrize(
    "key",
    [
        "FLASHINFER_AUTOTUNE_CACHE_DIR",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TORCH_EXTENSIONS_DIR",
        "NUMBA_CACHE_DIR",
        "PYTORCH_KERNEL_CACHE_PATH",
    ],
)
def test_auto_preserves_external_backend_directories(monkeypatch, key):
    monkeypatch.setattr(os, "environ", {key: "/private/deployment", "LOCAL_CACHE_ROOT": "/scratch"})
    assert launch._external_cache()


@pytest.mark.parametrize("xdg", [None, "/user/data-cache"])
def test_managed_launch_does_not_redirect_data_clients(local, monkeypatch, xdg):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    if xdg is not None:
        monkeypatch.setenv("XDG_CACHE_HOME", xdg)
    with launch.cache_session(policy(local), PROFILE) as session:
        assert os.environ.get("XDG_CACHE_HOME") == xdg and "HF_HOME" not in os.environ
        (record,) = session.runtime.parent.glob("launch-*.json")
        assert "XDG_CACHE_HOME" not in json.loads(record.read_bytes())["environment"]
        assert Path(os.environ["VLLM_CACHE_ROOT"]).is_relative_to(session.runtime)
        kernel_cache = Path(os.environ["PYTORCH_KERNEL_CACHE_PATH"])
        assert kernel_cache.is_dir() and kernel_cache.is_relative_to(session.runtime)


def test_busy_preparation_skips_even_if_configured_seed_is_unavailable(local, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer, profile

    monkeypatch.setattr(profile, "recipe_profile", lambda *args, **kwargs: PROFILE)
    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda root: pytest.fail("busy prewarm"))
    configured = policy(local, shared_directory=str(local / "missing"), seed_sha256="0" * 64)
    with launch.cache_session(configured, PROFILE) as owner:
        assert launch.prepare_rl_cache(_make_config(), policy=configured) is None
    with launch.cache_session(configured, PROFILE) as reuse:
        assert reuse.runtime == owner.runtime


def test_offline_preparation_cannot_advertise_failed_seal(local, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.compile_cache import flashinfer

    def fail_seal(*args, **kwargs):
        raise OSError("no space")

    monkeypatch.setattr(launch, "snapshot_local_cache", fail_seal)
    monkeypatch.setattr(flashinfer, "prewarm_environment", lambda root: {})
    monkeypatch.setattr(launch.subprocess, "run", lambda *args, **kwargs: None)
    assert launch.prepare_rl_cache(_make_config(), policy=policy(local)) is None
    assert not list((local / "node").rglob("ready"))


def test_cache_marker_failure_cannot_reclassify_successful_training(local, monkeypatch, caplog):
    from titaninfra.compile_cache import workspace

    def no_space(*args, **kwargs):
        raise OSError("disk full on ready marker")

    with monkeypatch.context() as patch:
        patch.setattr(workspace, "NamedTemporaryFile", no_space)
        with launch.cache_session(policy(local), PROFILE) as first:
            (first.runtime / "triton" / "result").write_text("done")
    assert not first.reusable and "disk full on ready marker" in caplog.text
    with launch.cache_session(policy(local), PROFILE) as second:
        assert second.runtime != first.runtime and second.source == "fresh"


def test_general_user_cache_is_not_a_node_local_root(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCAL_CACHE_ROOT", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "application-cache"))
    monkeypatch.setattr(storage, "_can_load_builds", lambda path: True)
    assert launch._root(CompileCacheConfig()).parent == Path("/dev/shm")
    assert storage.launcher_root() == Path("/dev/shm/refmoe_pretrain_cache")
    monkeypatch.setenv("LOCAL_CACHE_ROOT", "/local/nvme")
    assert launch._root(CompileCacheConfig()).parent == Path("/local/nvme")


@pytest.mark.parametrize("flags,blocks", [(8, 1), (0, 0)])
def test_default_storage_skips_noexec_or_full_shared_memory(monkeypatch, tmp_path, flags, blocks):
    fallback = tmp_path.resolve()
    shm = fallback / "shm"
    shm.mkdir()
    monkeypatch.setattr(storage, "_SHM", shm)
    monkeypatch.delenv("LOCAL_CACHE_ROOT", raising=False)
    monkeypatch.setattr(os, "ST_NOEXEC", 8, raising=False)
    monkeypatch.setattr(storage.tempfile, "gettempdir", lambda: str(fallback))

    def mount(path):
        if path == shm:
            return SimpleNamespace(f_flag=flags, f_bavail=blocks)
        return SimpleNamespace(f_flag=0, f_bavail=1)

    monkeypatch.setattr(os, "statvfs", mount)
    assert launch._root(CompileCacheConfig()).parent == fallback
    root = storage.launcher_root()
    assert root.parent == fallback and root.stat().st_mode & 0o777 == 0o700
    assert storage.launcher_root() == root
    root.chmod(0o755)
    with pytest.raises(OSError, match="private launcher directory"):
        storage.launcher_root()
    monkeypatch.setenv("LOCAL_CACHE_ROOT", "/deployment")
    assert launch._root(CompileCacheConfig()).parent == Path("/deployment")
    assert launch._root(CompileCacheConfig(directory="/nvme/explicit")) == Path("/nvme/explicit")


def test_no_usable_default_storage(monkeypatch):
    monkeypatch.setattr(storage, "_can_load_builds", lambda path: False)
    with pytest.raises(OSError, match="LOCAL_CACHE_ROOT"):
        storage.launcher_root()


def test_local_completion_record_does_not_follow_links(local):
    with launch.cache_session(policy(local), PROFILE) as first:
        record = first.runtime.parent / "completed.json"
    moved = record.rename(local / "copy")
    record.symlink_to(moved)
    with launch.cache_session(policy(local), PROFILE) as other:
        assert other.source == "fresh" and other.runtime != first.runtime
    assert moved.is_file()


@pytest.mark.parametrize("mode", ["auto", "cold", "off"])
def test_launch_records_effective_options_without_exporting_defaults(local, monkeypatch, mode):
    monkeypatch.delenv("TORCHINDUCTOR_AUTOGRAD_CACHE", raising=False)
    monkeypatch.setenv("PYTHONHASHSEED", "")
    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    monkeypatch.setenv("CUDA_CACHE_DISABLE", "0")
    with launch.cache_session(policy(local, mode), PROFILE) as session:
        (path,) = session.runtime.parent.glob("launch-*.json")
        receipt = json.loads(path.read_bytes())
        options = receipt["effective_options"]
        assert options == {key: os.getenv(key) for key in launch.COMPILER_CACHE_OPTIONS}
        assert options["PYTHONHASHSEED"] == ""
        assert options["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"
        assert options["TORCHINDUCTOR_AUTOGRAD_CACHE"] is None
        assert options["CUDA_CACHE_DISABLE"] == ("1" if mode == "off" else "0")
        assert "PYTHONHASHSEED" not in receipt["environment"]
    assert os.environ["CUDA_CACHE_DISABLE"] == "0"


@pytest.mark.parametrize("seed", [None, "", "random", "0"])
def test_hash_seed_restored_on_failed_session(local, monkeypatch, seed):
    if seed is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", seed)
    with pytest.raises(RuntimeError, match="training failed"):
        with launch.cache_session(policy(local), PROFILE) as session:
            monkeypatch.setenv("PYTHONHASHSEED", "42")
            (record,) = session.runtime.parent.glob("launch-*.json")
            receipt = json.loads(record.read_bytes())
            assert receipt["effective_options"]["PYTHONHASHSEED"] == seed
            assert "PYTHONHASHSEED" not in receipt["environment"]
            raise RuntimeError("training failed")
    assert os.getenv("PYTHONHASHSEED") == seed


def test_training_seed_stays_visible_to_children_but_not_next_session(local, monkeypatch):
    import subprocess
    import sys

    from titaninfra.compile_cache.artifacts import workload_compatibility

    # Keep real environment-based compatibility. Only the hardware probe is synthetic.
    hardware = launch.workload_compatibility(PROFILE)

    def compatibility(profile):
        return workload_compatibility(profile, probe=lambda **build: hardware | build)

    monkeypatch.setattr(launch, "workload_compatibility", compatibility)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with launch.cache_session(policy(local), PROFILE) as first:
        (first.runtime / "triton" / "build").write_bytes(b"compiled")
        os.environ["PYTHONHASHSEED"] = "42"  # TorchTitan sets this during engine construction.
        child = [sys.executable, "-B", "-c", "import os; print(os.environ['PYTHONHASHSEED'])"]
        assert subprocess.check_output(child, text=True).strip() == "42"
    with launch.cache_session(policy(local), PROFILE) as second:
        assert second.source == "local" and second.runtime == first.runtime
        assert (second.runtime / "triton" / "build").read_bytes() == b"compiled"
        assert os.environ["PYTHONHASHSEED"] == "0"
        os.environ["PYTHONHASHSEED"] = "43"
    assert os.environ["PYTHONHASHSEED"] == "0"


@pytest.mark.parametrize("expected", ["fresh", "seed"])
def test_truncated_ready_uses_private_fallback_and_records_reason(local, expected):
    with launch.cache_session(policy(local), PROFILE) as first:
        pass
    marker = first.runtime.parent.parent / "ready"
    marker.write_bytes(b"build-0")
    seed = {}
    if expected == "seed":
        source, relative, seed = _verified_seed(local)
    with launch.cache_session(policy(local, **seed), PROFILE) as replacement:
        assert replacement.source == expected and replacement.runtime.parent != first.runtime.parent
        assert marker.read_bytes() == b"build-0"
        (receipt,) = replacement.runtime.parent.glob("launch-*.json")
        assert json.loads(receipt.read_bytes())["reason"] == "local ready marker truncated"
        if expected == "seed":
            assert (replacement.runtime / relative).read_bytes() == (source.runtime / relative).read_bytes()
    with launch.cache_session(policy(local), PROFILE) as next_run:
        assert next_run.source == "local" and next_run.runtime == replacement.runtime
    assert first.runtime.is_dir()
