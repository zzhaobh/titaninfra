"""Immutable finite probe transcript, replayed through the native selection loop."""

import inspect
import logging
import os
import re
from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import msgspec

from titaninfra.data.grain_packing import Probe, digest
from titaninfra.data.grain_sources import _location
from titaninfra.data.grain_workers import processor_key

_MAX_LINE = 16 << 20
_decode = msgspec.json.Decoder(Probe).decode
_log = logging.getLogger(__name__)


def check_directory(directory, configs):
    root = Path(directory).resolve()
    for c in configs:
        for location in (c.local, c.remote):
            if location and urlsplit(location).scheme in ("", "file"):
                origin = Path(_location(location, None))
                for source in (origin, (origin / (c.split or "")).resolve()):
                    if root.is_relative_to(source) or source.is_relative_to(root):
                        raise ValueError("Grain metadata overlaps source or raw cache")
    return root


def _implementation():
    base = Path(__file__).parent
    files = []
    for path in sorted(base.rglob("*.py")):
        with path.open("rb") as f:
            files.append((str(path.relative_to(base)), file_digest(f, "sha256").hexdigest()))
    return digest((files, version("msgspec"), version("jinja2"), version("pyarrow")))


def _validate(d, expected):
    if (
        d.occurrence != expected
        or not re.fullmatch("[0-9a-f]{64}", d.digest)
        or not 0 <= d.first <= min(1, d.labels) <= d.labels <= d.length
        or d.patches < 0
        or (d.reason is None) != (d.length > 0)
        or d.reason == ""
        or any(not lo < hi <= d.length for lo, hi in zip((0, *d.cuts), d.cuts, strict=False))
    ):
        raise ValueError(f"invalid metadata descriptor at {expected}")


@contextmanager
def transcript(directory, streams, seq_len, seed, shuffle):
    root = check_directory(directory, [a.config for a in streams])
    identities = []
    for a in streams:
        if a.source._media is not None:
            raise ValueError("external media metadata requires a separately verified media snapshot")
        a.source._verify_snapshot()
        identities.append(
            (
                a.identity,
                getattr(a.source, "logical", None),
                processor_key(a.tokenizer),
                inspect.getsource(type(a.tokenizer).encode),
            )
        )
    key = digest(("grain-v2/selection-v1", _implementation(), identities, seq_len, seed, shuffle))
    path = root / f"{key}.jsonl"
    if path.is_symlink():
        raise ValueError("unsafe metadata symlink")
    header = msgspec.json.encode({"version": 1, "key": key}) + b"\n"
    checksum = sha256(header)

    def footer():
        for a in streams:
            a.check_config()
            a.source._verify_snapshot()
        return msgspec.json.encode({"sha256": checksum.hexdigest()}) + b"\n"

    try:
        handle = path.open("rb")
    except FileNotFoundError:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=root, delete=False)
        try:
            with tmp:
                tmp.write(header)

                def capture(a, req, size, *, repeats=None):
                    if repeats is None:
                        docs = a.probe(req, size)
                    else:
                        docs = a.probe(req, size, repeats=repeats)
                        req = (x for group in repeats for x in group)
                    for expected, d in zip(req, docs, strict=True):
                        line = msgspec.json.encode(d) + b"\n"
                        if len(line) > _MAX_LINE:
                            raise ValueError("metadata descriptor exceeds 16 MiB")
                        _validate(_decode(line), expected)
                        checksum.update(line)
                        tmp.write(line)
                    return docs

                yield capture
                tmp.write(footer())
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        _log.info("Grain metadata published %s", path)
        return

    with handle:
        if handle.readline(_MAX_LINE) != header:
            raise ValueError(f"metadata key mismatch: {path}")

        def replay(a, req, size, *, repeats=None):
            if repeats is not None:
                req = (x for group in repeats for x in group)
            for expected in req:
                line = handle.readline(_MAX_LINE)
                if not line.endswith(b"\n"):
                    raise ValueError(f"incomplete metadata: {path}")
                try:
                    d = _decode(line)
                except msgspec.DecodeError as exc:
                    raise ValueError(f"invalid metadata: {path}") from exc
                _validate(d, expected)
                checksum.update(line)
                yield d

        yield replay
        if handle.readline(_MAX_LINE) != footer() or handle.read(1):
            raise ValueError(f"metadata checksum mismatch: {path}")
    _log.info("Grain metadata hit %s", path)
