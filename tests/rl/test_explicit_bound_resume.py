"""Regression coverage for explicitly selecting a committed bound checkpoint."""

import errno
import json
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest

from titaninfra.rl import checkpoint_integrity as integrity
from titaninfra.rl.checkpoint_integrity import CheckpointIntegrityError, build_checkpoint_integrity
from titaninfra.rl.runtime.monarch import _bound_checkpoint_step

_DIGEST = "a" * 64


def _commit(root, step):
    path = root / f"step-{step}"
    path.mkdir(parents=True)
    (path / ".metadata").write_bytes(b"metadata")
    (path / "__0_0.distcp").write_bytes(f"weights-{step}".encode())
    (path / "rl_state.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                state="committed",
                policy_version=step,
                task_pair_digest=_DIGEST,
                checkpoint_integrity=build_checkpoint_integrity(path),
                logging_lineage=dict(run_id=f"step-{step}", attempt=1, wandb_run_id=None),
            )
        ),
        encoding="utf-8",
    )
    return path


def _config(destination, source, *, exclude=()):
    return SimpleNamespace(
        resources=SimpleNamespace(checkpoint_hash_workers=4),
        train=SimpleNamespace(
            dump_folder=str(destination.parent),
            ckpt_subdir=destination.name,
            resume_from=str(source),
            exclude_from_loading=list(exclude),
            logging=SimpleNamespace(run_id=None),
            wandb_run_id=None,
        ),
    )


@pytest.mark.parametrize("later_commit", [True, False])
def test_explicit_step_is_selected_and_copied_to_fresh_root(tmp_path, monkeypatch, later_commit):
    source = tmp_path / "source"
    requested = _commit(source, 2)
    if later_commit:
        _commit(source, 10)
    else:
        (source / "step-10").mkdir()
    target = tmp_path / "destination"
    final = target / requested.name
    original_files = _checkpoint_bytes(requested)
    receipt = json.loads(original_files[integrity.SIDECAR_NAME])[integrity.CHECKPOINT_INTEGRITY_KEY]["files"]
    read_hash = integrity.read_checkpoint_hash
    observations = []

    def observe(path, **options):
        assert not final.exists()
        if path.name == integrity.SIDECAR_NAME:
            return read_hash(path, **options)
        source_read = path.parent == requested
        assert (options.get("sink") is not None) == source_read
        assert options["expected_size"] == receipt[path.name]["size_bytes"]
        assert options["expected_sha256"] == receipt[path.name]["sha256"]
        observations.append((source_read, path.name))
        result = read_hash(path, **options)
        assert not final.exists()
        return result

    monkeypatch.setattr(integrity, "read_checkpoint_hash", observe)

    assert _bound_checkpoint_step(_config(target, requested), _DIGEST) == 2
    assert Counter(observations) == Counter((source_read, name) for source_read in (True, False) for name in receipt)
    assert [path.name for path in target.iterdir()] == [requested.name]
    assert _checkpoint_bytes(final) == original_files == _checkpoint_bytes(requested)


def _checkpoint_bytes(path):
    return {member.name: member.read_bytes() for member in path.iterdir()}


@pytest.mark.parametrize(
    "fault",
    ["sidecar", "shard-replaced", "pruned", "copy-write", "target-readback", "same-step-race", "other-history-race"],
)
def test_explicit_step_copy_rejects_fault_without_publishing(tmp_path, monkeypatch, fault):
    requested = _commit(tmp_path / "source", 2)
    other = _commit(tmp_path / "other", 1) if fault == "other-history-race" else None
    target = tmp_path / "destination"
    final = target / requested.name
    original = _checkpoint_bytes(requested)
    expected_source = original.copy()
    expected_target = {}
    read_hash = integrity.read_checkpoint_hash
    injected = False
    shard_name = "__0_0.distcp"

    def observe(path, **options):
        nonlocal injected
        if path.name != shard_name or injected:
            return read_hash(path, **options)
        if path.parent == requested:
            if fault == "copy-write":
                sink = options["sink"]

                def fail_write(data):
                    nonlocal injected
                    sink.write(data[:1])
                    injected = True
                    raise OSError(errno.ENOSPC, "injected destination write failure")

                return read_hash(path, **(options | {"sink": SimpleNamespace(write=fail_write)}))
            result = read_hash(path, **options)
            if fault == "sidecar":
                sidecar = integrity.SIDECAR_NAME
                state = json.loads(original[sidecar])
                expected_source[sidecar] = json.dumps(dict(state, data_cursor=4)).encode()
                replace_file(requested / sidecar, expected_source[sidecar])
            elif fault == "shard-replaced":
                replace_file(path, original[shard_name])
            elif fault == "pruned":
                marker = "PRUNED_NOT_RESUMABLE.json"
                expected_source[marker] = b"{}"
                (requested / marker).write_bytes(expected_source[marker])
            else:
                return result
        else:
            assert not final.exists()
            if fault == "target-readback":
                # Retain the size so the independent checksum must catch the change.
                path.write_bytes(b"!" * len(original[shard_name]))
                injected = True
                return read_hash(path, **options)
            result = read_hash(path, **options)
            if fault == "same-step-race":
                final.mkdir(parents=True)
                expected_target[final.name] = {}
            elif fault == "other-history-race":
                target.mkdir(parents=True, exist_ok=True)
                shutil.copytree(other, target / other.name)
                expected_target[other.name] = _checkpoint_bytes(other)
            else:
                return result
        injected = True
        return result

    def replace_file(path, payload):
        replacement = tmp_path / "replacement"
        replacement.write_bytes(payload)
        replacement.replace(path)

    monkeypatch.setattr(integrity, "read_checkpoint_hash", observe)
    with pytest.raises(CheckpointIntegrityError):
        _bound_checkpoint_step(_config(target, requested), _DIGEST)

    assert injected
    assert _checkpoint_bytes(requested) == expected_source
    actual_target = {path.name: _checkpoint_bytes(path) for path in target.iterdir()} if target.exists() else {}
    assert actual_target == expected_target


@pytest.mark.parametrize("existing", [False, True])
def test_restore_preserves_private_modes_and_unrelated_files(tmp_path, existing):
    requested = _commit(tmp_path / "source", 2)
    for path in requested.iterdir():
        path.chmod(0o600)
    target = tmp_path / "destination"
    if existing:
        target.mkdir()
        (target / "note").write_bytes(b"keep")
    assert _bound_checkpoint_step(_config(target, requested), _DIGEST) == 2
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in (target / "step-2").iterdir())
    if existing:
        assert (target / "note").read_bytes() == b"keep"


def test_fresh_history_rejects_concurrent_install_of_different_step(tmp_path, monkeypatch):
    requested = _commit(tmp_path / "source", 2)
    target = tmp_path / "destination"
    install = integrity.install

    def concurrent_install(stage, destination):
        _commit(target, 3)
        install(stage, destination)

    monkeypatch.setattr(integrity, "install", concurrent_install)
    with pytest.raises(CheckpointIntegrityError):
        _bound_checkpoint_step(_config(target, requested), _DIGEST)
    assert [p.name for p in target.iterdir()] == ["step-3"]
    assert (target / "step-3" / "__0_0.distcp").read_bytes() == b"weights-3"


@pytest.mark.parametrize("failure", [None, "occupied", "interrupted", "populated"])
def test_checkpoint_publish_on_mount_without_exclusive_rename(tmp_path, monkeypatch, failure):
    from titaninfra.utils import atomic_directory

    requested = _commit(tmp_path / "source", 2)
    target = tmp_path / "destination"
    original = atomic_directory._install_reserved
    rename = type(target).rename

    def reserve(stage, dst):
        if failure == "occupied":
            dst.mkdir()
        original(stage, dst)

    def interrupted(stage, dst):
        if failure == "populated":
            (dst / "other").write_bytes(b"keep")
        if failure in ("interrupted", "populated"):
            raise OSError(errno.EIO, "injected rename failure")
        return rename(stage, dst)

    monkeypatch.setattr(integrity, "install", reserve)
    monkeypatch.setattr(type(target), "rename", interrupted)
    if failure is None:
        assert _bound_checkpoint_step(_config(target, requested), _DIGEST) == 2
        assert _checkpoint_bytes(target / requested.name) == _checkpoint_bytes(requested)
        return
    with pytest.raises(CheckpointIntegrityError):
        _bound_checkpoint_step(_config(target, requested), _DIGEST)
    assert not (target / requested.name).exists()
    if failure == "interrupted":
        assert not target.exists()
    elif failure == "occupied":
        assert list(target.iterdir()) == []
    else:
        assert (target / "other").read_bytes() == b"keep"


def test_explicit_missing_step_cannot_fall_back_to_latest(tmp_path):
    source = tmp_path / "source"
    _commit(source, 10)

    with pytest.raises(CheckpointIntegrityError, match="step-2"):
        _bound_checkpoint_step(_config(tmp_path / "destination", source / "step-2"), _DIGEST)


def test_explicit_damaged_step_cannot_fall_back_to_latest(tmp_path):
    source = tmp_path / "source"
    requested = _commit(source, 2)
    _commit(source, 10)
    (requested / "__0_0.distcp").write_bytes(b"damaged-2")

    with pytest.raises(CheckpointIntegrityError, match="step-2.*checksum"):
        _bound_checkpoint_step(_config(tmp_path / "destination", requested), _DIGEST)


def test_explicit_step_cannot_overwrite_another_checkpoint_root(tmp_path):
    requested = _commit(tmp_path / "source", 2)
    target = tmp_path / "destination"
    existing = _commit(target, 10)

    with pytest.raises(CheckpointIntegrityError, match="destination"):
        _bound_checkpoint_step(_config(target, requested), _DIGEST)

    assert [path.name for path in target.iterdir()] == [existing.name]
    assert (existing / "__0_0.distcp").read_bytes() == b"weights-10"


def test_explicit_step_cannot_rewind_in_place(tmp_path):
    requested = _commit(tmp_path, 2)
    _commit(tmp_path, 10)

    with pytest.raises(CheckpointIntegrityError, match="fresh"):
        _bound_checkpoint_step(_config(tmp_path, requested), _DIGEST)


def test_explicit_newest_checkpoint_can_resume_in_place(tmp_path):
    _commit(tmp_path, 2)
    newest = _commit(tmp_path, 10)

    assert _bound_checkpoint_step(_config(tmp_path, newest), _DIGEST) == 10


def test_root_resume_cannot_skip_incomplete_highest_step(tmp_path):
    source = tmp_path / "source"
    _commit(source, 2)
    (source / "step-10").mkdir()

    with pytest.raises(CheckpointIntegrityError, match="step-10"):
        _bound_checkpoint_step(_config(tmp_path / "destination", source), _DIGEST)


def test_bound_resume_rejects_excluded_checkpoint_state(tmp_path):
    requested = _commit(tmp_path, 2)

    with pytest.raises(CheckpointIntegrityError, match="exclude_from_loading"):
        _bound_checkpoint_step(_config(tmp_path, requested, exclude=("optimizer",)), _DIGEST)


def test_explicit_step_restores_its_own_logging_lineage(tmp_path):
    from titaninfra.rl.lineage import restore_logging_lineage

    requested = _commit(tmp_path, 2)
    _commit(tmp_path, 10)
    train = _config(tmp_path / "destination", requested).train

    restore_logging_lineage(train, bound=True)
    assert train.logging.run_id == "step-2"


@pytest.mark.parametrize("mode", ["explicit", "logs-only", "automatic"])
@pytest.mark.parametrize("binding", ["mtp", "mini-dist-muon"])
def test_driver_uses_the_bound_checkpoint_for_run_identity(tmp_path, monkeypatch, binding, mode):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import MTPConfig
    from titaninfra.monitoring import output
    from titaninfra.rl.trainer import RLTrainer

    source = tmp_path / "source"
    for step in (2, 10):
        path = _commit(source, step) / integrity.SIDECAR_NAME
        state = json.loads(path.read_text())
        state.pop("task_pair_digest")
        state["logging_lineage"]["wandb_run_id"] = f"wandb-{step}"
        path.write_text(json.dumps(state))

    options = (
        {"mtp": MTPConfig(raw_model_path=str(tmp_path))}
        if binding == "mtp"
        else {"optimizer_name": "DistMuon", "dist_muon_compile_ns": False, "muon_lr": 5e-6}
    )
    recipe = build_config(tmp_path, saturated=True, **options)
    automatic = mode == "automatic"
    recipe = recipe.model_copy(update={
        "train": {
            "ckpt_subdir": str(source if automatic else tmp_path / "destination"),
            "resume_from": None if automatic else str(source / "step-2"),
            "logging": {"save_weights": mode != "logs-only"},
        },
        "resources": {"checkpoint_hash_workers": 6},
    })
    assert recipe.task_pair is None and recipe.resources.checkpoint_hash_workers == 6

    class BeforeOutput(Exception):
        pass

    def inspect_identity(train, *args, **kwargs):
        expected = 10 if automatic else 2
        assert train.logging.run_id == f"step-{expected}"
        assert train.wandb_run_id == f"wandb-{expected}"
        raise BeforeOutput

    monkeypatch.setattr(output, "RunOutput", inspect_identity)
    with pytest.raises(BeforeOutput):
        RLTrainer(recipe, runtime_factory=lambda *_: pytest.fail("unexpected startup")).run()


def test_plain_mini_has_no_bound_checkpoint_hash_budget(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config

    recipe = build_config(tmp_path, saturated=True)
    with pytest.raises(ValueError, match="checkpoint_hash_workers"):
        recipe.model_copy(update={"resources": {"checkpoint_hash_workers": 6}})


def test_explicit_step_rejects_selected_cursor_before_copy(tmp_path):
    source = _commit(tmp_path / "source", 2)
    path = source / integrity.SIDECAR_NAME
    state = json.loads(path.read_text())
    state["prompt_filter"] = {"selected_ids": ["first", "fourth"]}
    path.write_text(json.dumps(state))
    destination = tmp_path / "destination"
    with pytest.raises(CheckpointIntegrityError, match="prompt_filter"):
        _bound_checkpoint_step(_config(destination, source), _DIGEST)
    assert not (destination / "step-2").exists()


@pytest.mark.parametrize("with_lineage", [True, False])
def test_legacy_selection_rejected_before_restoring_logging_identity(tmp_path, with_lineage):
    from titaninfra.rl.lineage import restore_logging_lineage

    requested = _commit(tmp_path, 2)
    path = requested / integrity.SIDECAR_NAME
    state = json.loads(path.read_text())
    if not with_lineage:
        del state["logging_lineage"]
    state["prompt_filter"] = {"selected_ids": ["first", "fourth"]}
    path.write_text(json.dumps(state))
    train = _config(tmp_path / "destination", requested).train
    with pytest.raises(ValueError, match="prompt_filter"):
        restore_logging_lineage(train, bound=True)
    assert train.logging.run_id is None and train.wandb_run_id is None


def test_logs_only_verifies_source_without_copy(tmp_path):
    source = tmp_path / "source"
    requested = _commit(source, 2)
    _commit(source, 10)
    target = tmp_path / "destination"
    cfg = _config(target, requested)
    cfg.train.logging.save_weights = False
    before = _checkpoint_bytes(requested)
    assert _bound_checkpoint_step(cfg, _DIGEST) == 2
    assert not target.exists()
    assert _checkpoint_bytes(requested) == before
    (requested / "__0_0.distcp").write_bytes(b"corrupted")
    with pytest.raises(CheckpointIntegrityError):
        _bound_checkpoint_step(cfg, _DIGEST)
    assert not target.exists()
