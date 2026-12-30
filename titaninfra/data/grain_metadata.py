"""Immutable finite probe transcript, replayed through the native selection loop."""

import fcntl
import inspect
import logging
import os
import re
from contextlib import ExitStack, contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import msgspec

from titaninfra.data.grain_packing import Probe, digest
from titaninfra.data.grain_sources import _location
from titaninfra.data.grain_workers import processor_key
from titaninfra.data.record_quota import quota_count

_MAX_LINE = 16 << 20
_decode = msgspec.json.Decoder(Probe).decode
_log = logging.getLogger(__name__)
_UNAVAILABLE = (OSError, TypeError, ValueError, AttributeError, PackageNotFoundError)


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
    sources = []
    for a in streams:
        if a.source._media is not None:
            raise ValueError("external media metadata requires a separately verified media snapshot")
        a.source._verify_snapshot()
        sources.append((a.identity, getattr(a.source, "logical", None)))
    try:
        identities = [
            (*source, processor_key(a.tokenizer), inspect.getsource(type(a.tokenizer).encode))
            for source, a in zip(sources, streams, strict=True)
        ]
        key = digest(("grain-v2/selection-v1", _implementation(), identities, seq_len, seed, shuffle))
    except _UNAVAILABLE as exc:
        _log.warning("Cannot fingerprint local Grain metadata (%s)", exc)
        yield None
        for a in streams:
            _verify(a)
        return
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


def _admission_code(config):
    """Bind encoding and admission, independently of scheduler, checkpoint and model code."""
    base = Path(__file__).parent
    files = {
        base / name
        for name in (
            "grain_documents.py",
            "grain_packing.py",
            "native_documents.py",
            "record_quota.py",
            "schema.py",
        )
    }
    packages = ["msgspec", "pyarrow"]
    if config.data_type == "messages":
        packages.append("jinja2")
        files.update((base / "sft").glob("*.py"))
        files.update((base / "message_family.py", base.parent / "config/message_mask.py"))
        encoders = base / "sft/encoders"
        family = config.family or config.tokenizer_name
        if family == "kimi_vl_thinking_2506":
            family = "kimi_vl"
        # Encoder families reuse the ChatML, block and special-token helpers.
        files.update(encoders / f"{name}.py" for name in ("__init__", "base", "_blocks", "qwen3"))
        files.update(p for p in encoders.glob("*.py") if p.stem == family)
    if config.resolution_policy is not None:
        packages.extend(("pillow", "numpy", "torch"))
        files.add(base / "budget.py")
        files.update((base / "multimodal").glob("*.py"))
    versions = [(name, version(name)) for name in packages]
    return digest(
        ([(str(p.relative_to(base.parent)), sha256(p.read_bytes()).hexdigest()) for p in sorted(files)], versions)
    )


def _admission_key(planner, stream):
    options = stream.config.replay_options(
        mode="json", exclude={"local", "remote", "cache_limit", "choose", "repeat", "proportion"}
    )
    if stream.full_sample_text and planner.text_admission:
        options["text_admission"] = planner.text_admission
    return digest(
        (
            "grain-admission-v1",
            _admission_code(stream.config),
            stream.sid,
            stream.source.digest,
            getattr(stream.source, "logical", None),
            len(stream.source),
            options,
            stream.assets,
            processor_key(stream.tokenizer),
            inspect.getsource(type(stream.tokenizer).encode),
            planner.seq_len,
            planner.shuffle,
            # Without shuffle the seed affects interleaving only (bound by Planner.key).
            planner.seed if planner.shuffle else None,
        )
    )


@contextmanager
def _publish(path):
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _verify(stream):
    stream.check_config()
    stream.source._verify_snapshot()


def _load(path, key, stream, total, limit):
    """Decode all exclusions and the requested prefix. Authenticate even the unparsed suffix."""
    with path.open("rb") as handle:
        seal = handle.readline(80)
        header = handle.readline(_MAX_LINE)
        bound, rejected, admitted = msgspec.json.decode(header, type=tuple[str, int, int])
        if bound != key or min(rejected, admitted) < 0 or rejected + admitted != total:
            raise ValueError("metadata coverage mismatch")
        checksum = sha256(header)
        excluded, docs = [], []
        for dest, n in ((excluded, rejected), (docs, admitted if limit is None else min(limit, admitted))):
            for _ in range(n):
                line = handle.readline(_MAX_LINE)
                d = _decode(line)
                _validate(d, d.occurrence)
                if (
                    not line.endswith(b"\n")
                    or (d.reason is None) != (dest is docs)
                    or d.occurrence.stream_id != stream.sid
                    or d.occurrence.snapshot != stream.source.digest
                    or not 0 <= d.occurrence.index < len(stream.source)
                ):
                    raise ValueError("metadata identity mismatch")
                checksum.update(line)
                dest.append(d)
        while chunk := handle.read(1 << 20):
            checksum.update(chunk)
        if seal != msgspec.json.encode(checksum.hexdigest()) + b"\n":
            raise ValueError("metadata checksum mismatch")
        return excluded, docs, admitted, checksum.hexdigest()


def _write(path, key, excluded, docs):
    header = msgspec.json.encode((key, len(excluded), len(docs))) + b"\n"
    checksum = sha256(header)
    with _publish(path) as tmp:
        tmp.write(msgspec.json.encode("0" * 64) + b"\n")
        tmp.write(header)
        for d in chain(excluded, docs):
            line = msgspec.json.encode(d) + b"\n"
            if len(line) > _MAX_LINE:
                raise ValueError("metadata descriptor exceeds 16 MiB")
            _validate(_decode(line), d.occurrence)
            checksum.update(line)
            tmp.write(line)
        tmp.seek(0)
        tmp.write(msgspec.json.encode(checksum.hexdigest()) + b"\n")
    return checksum.hexdigest()


def _entry(root, key, stream, total, build, *, limit=None):
    """Serialize cold builds per key. Only failures of cache operations may fall back."""
    path = root / f"{key}.jsonl"
    with ExitStack() as stack:
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if path.is_symlink():
                raise OSError("unsafe metadata symlink")
            lock = os.open(root / f"{key}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, lock)
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as exc:
            _log.warning("Grain metadata unavailable %s (%s)", path, exc)
            _verify(stream)
            excluded, docs = build()
            return excluded, docs, len(docs), None
        _verify(stream)
        try:
            result = _load(path, key, stream, total, limit)
        except FileNotFoundError:
            pass
        except (ValueError, msgspec.DecodeError, OSError) as exc:
            _log.warning("Rebuilding invalid Grain metadata %s (%s)", path, exc)
        else:
            _log.info("Grain metadata hit %s", path)
            return result

        excluded, docs = build()
        if len(excluded) + len(docs) != total:
            raise ValueError("incomplete admission transcript")
        _verify(stream)
        try:
            seal = _write(path, key, excluded, docs)
        except OSError as exc:
            _log.warning("Grain metadata publication failed %s (%s)", path, exc)
            seal = None
        else:
            _log.info("Grain metadata published %s", path)
        return excluded, docs, len(docs), seal


def shared_selection(planner, directory, local):
    """Only a complete first pass can prove ID uniqueness, exclusions and repeat capacity."""
    configs = [a.config for a in planner.streams.values()]
    root = check_directory(directory, configs)
    run = check_directory(local, configs) if local is not None else None
    selection, entries = {}, []
    for sid, stream in planner.streams.items():
        if stream.source._media is not None:
            raise ValueError("external media metadata requires a separately verified media snapshot")
        try:
            key = _admission_key(planner, stream)
        except _UNAVAILABLE as exc:
            _log.warning("Cannot fingerprint Grain processor for %s (%s)", sid, exc)
            _verify(stream)
            selection[sid] = planner._select(stream)
            continue
        excluded, docs, admitted, seal = _entry(
            root, key, stream, len(stream.source), lambda a=stream: planner._admit(a), limit=stream.config.choose
        )
        if seal is not None:
            entries.append((key, seal))
        planner.exclusions[sid] = excluded
        for d in excluded:
            stream.warn_overlength(d, planner.seq_len)
        count = quota_count(stream.config, sid, admitted)
        if count <= admitted or seal is None:
            selection[sid] = planner._expand(stream, docs, count)
        else:
            extra = digest(("grain-repeats-v1", key, seal, count))

            def extend(a=stream, first=docs, n=count):
                return [], planner._expand(a, first, n)[len(first) :]

            _, tail, _, seal = _entry(root, extra, stream, count - admitted, extend)
            if seal is not None:
                entries.append((extra, seal))
            selection[sid] = (*docs, *tail)
    for stream in planner.streams.values():
        _verify(stream)
    if run is not None and entries:
        try:
            run.mkdir(mode=0o700, parents=True, exist_ok=True)
            with _publish(run / f"shared-{digest(entries)}.jsonl") as tmp:
                tmp.write(msgspec.json.encode({"admission_v1": entries}) + b"\n")
        except OSError as exc:
            _log.warning("Cannot record shared Grain metadata at %s (%s)", run, exc)
    return selection
