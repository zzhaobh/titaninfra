"""Hot reads must check both the live pathname and the opened descriptor."""

import errno
import os
from pathlib import Path

import pytest

from titaninfra.data import grain_jsonl
from titaninfra.data.grain_sources import IndexedSource, _bound, _stamp, _verify


def test_type_and_identity_use_one_stat(tmp_path, monkeypatch):
    path = tmp_path / "x.jsonl"
    path.write_text('{"text":"first"}')
    expected = _stamp(path.stat())
    stat = Path.stat
    calls = []

    def observed(self, **kwargs):
        if self == path:
            calls.append(self)
        return stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", observed)
    _verify(path, expected)
    assert calls == [path]
    path.unlink()
    with pytest.raises(ValueError, match="source drift"):
        _verify(path, expected)
    path.mkdir()
    with pytest.raises(ValueError, match="source drift"):
        _verify(path, _stamp(path.stat()))


def test_snapshot_replaced_during_read_with_same_size_and_mtime(tmp_path, monkeypatch):
    path = tmp_path / "x.jsonl"
    path.write_text('{"text":"first"}')
    source = IndexedSource(path)
    stamp = path.stat()
    replacement = tmp_path / "next"
    replacement.write_text('{"text":"other"}')
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    decode = grain_jsonl.decode

    def swap(*args, **kwargs):
        replacement.replace(path)
        return decode(*args, **kwargs)

    monkeypatch.setattr(grain_jsonl, "decode", swap)
    with pytest.raises(ValueError, match="source drift"):
        source.take([0])


def test_descriptor_drift_even_if_path_is_unchanged(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"a")
    other = tmp_path / "other"
    other.write_bytes(b"a")
    with other.open("rb") as replacement, pytest.raises(ValueError, match="handle drift"), _bound(path, {}) as reader:
        os.dup2(replacement.fileno(), reader.fileno())


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO])
def test_stat_io_errors_propagate(tmp_path, monkeypatch, code):
    path = tmp_path / "x.jsonl"
    stat = Path.stat

    def failed(self, **kwargs):
        if self == path:
            raise OSError(code, "unavailable")
        return stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", failed)
    with pytest.raises(OSError) as error:
        _verify(path, ())
    assert error.value.errno == code
