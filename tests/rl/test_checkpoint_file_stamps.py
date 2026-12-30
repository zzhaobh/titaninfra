"""Stat-only drift must reject the checkpoint even if every descriptor was stable."""

import json

import pytest

from titaninfra.rl import checkpoint_integrity as integrity


@pytest.mark.parametrize("operation", ["build", "verify"])
def test_diagnostic_reuses_real_scan_boundaries(tmp_path, monkeypatch, operation):
    files = [".metadata", "__0_0.distcp", "__1_0.distcp"]
    for name in files:
        (tmp_path / name).write_bytes(b"private fixture")
    receipt = integrity.build_checkpoint_integrity(tmp_path)
    original = integrity._file_stamps
    read = integrity._file_receipt
    samples, reads, stats = [], [], {}

    def observe(path, names):
        stamps = original(path, names)
        if samples:
            # Stable files during their individual reads. Simulate the final
            # pathname inspection observing drift after those reads.
            for name, changes in [(".metadata", [4]), ("__0_0.distcp", [0, 1, 2, 3])]:
                values = list(stamps[name])
                for index in changes:
                    values[index] += 1
                stamps[name] = tuple(values)
        samples.append(stamps)
        return stamps

    def count(path, *args, **kwargs):
        reads.append(path.name)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(integrity, "_file_stamps", observe)
    monkeypatch.setattr(integrity, "_file_receipt", count)
    with pytest.raises(integrity.CheckpointIntegrityError, match="files changed during the integrity scan") as error:
        if operation == "build":
            integrity.build_checkpoint_integrity(tmp_path, hash_workers=1, scan_stats=stats)
        else:
            integrity.verify_checkpoint_integrity(tmp_path, receipt, hash_workers=1, scan_stats=stats)
    assert not stats and len(samples) == 2 and reads == files
    assert not (tmp_path / integrity.SIDECAR_NAME).exists()
    assert "private fixture" not in str(error.value)
    change = json.loads(str(error.value).split("changed_stamps=", 1)[1])
    assert list(change) == files[:2]
    for name, fields in [
        (".metadata", ["st_ctime_ns"]),
        ("__0_0.distcp", ["st_dev", "st_ino", "st_size", "st_mtime_ns"]),
    ]:
        info = (tmp_path / name).lstat()
        assert change[name] == {key: {"before": getattr(info, key), "after": getattr(info, key) + 1} for key in fields}
