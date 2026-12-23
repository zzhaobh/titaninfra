"""Read offline W&B history for test and acceptance tools."""

import glob
import json
import os
import struct
import zlib
from pathlib import Path

_BLOCK = 32768
_HEADER = struct.Struct("<IHB")
_FULL, _FIRST, _MIDDLE, _LAST = 1, 2, 3, 4


def _scan_wandb_records(path: str) -> list[bytes]:
    """Decode ordered records from a local leveldb-framed W&B log."""
    records = []
    parts = []
    with open(path, "rb") as handle:
        if handle.read(_HEADER.size) != b":W&B\xe1\xbe\x00":
            raise ValueError(f"{path}: invalid W&B transaction log header")
        while True:
            block_remaining = _BLOCK - (handle.tell() % _BLOCK)
            if block_remaining < _HEADER.size:
                pad = handle.read(block_remaining)
                if not pad:
                    break
                if pad != bytes(block_remaining):
                    raise ValueError(f"{path}: invalid W&B transaction log block padding")
                block_remaining = _BLOCK
            record_header = handle.read(_HEADER.size)
            if not record_header:
                break
            if len(record_header) != _HEADER.size:
                raise ValueError(f"{path}: truncated W&B transaction log frame header")
            checksum, length, kind = _HEADER.unpack(record_header)
            if not _FULL <= kind <= _LAST or length > block_remaining - _HEADER.size:
                raise ValueError(f"{path}: invalid W&B transaction log frame type or length")
            data = handle.read(length)
            if len(data) != length:
                raise ValueError(f"{path}: truncated W&B transaction log frame payload")
            if zlib.crc32(data, zlib.crc32(bytes([kind]))) & 0xFFFFFFFF != checksum:
                raise ValueError(f"{path}: W&B transaction log frame CRC mismatch")
            if parts:
                if kind not in (_MIDDLE, _LAST):
                    raise ValueError(f"{path}: invalid W&B continuation fragment")
                parts.append(data)
                if kind == _LAST:
                    records.append(b"".join(parts))
                    parts.clear()
            elif kind == _FULL:
                records.append(data)
            elif kind == _FIRST:
                parts.append(data)
            else:
                raise ValueError(f"{path}: unexpected W&B fragment without a FIRST frame")
    if parts:
        raise ValueError(f"{path}: truncated W&B transaction log fragmented record")
    return records


def _read_wandb_history(attempt_dir: Path) -> list[dict]:
    """Read history from the latest offline run under this attempt."""
    from wandb.proto import wandb_internal_pb2

    candidates = glob.glob(str(Path(attempt_dir) / "wandb" / "offline-run-*" / "run-*.wandb"))
    if not candidates:
        raise ValueError(f"no offline .wandb transaction log under {attempt_dir}")
    path = max(candidates, key=os.path.getmtime)
    rows = []
    for data in _scan_wandb_records(path):
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") == "history":
            rows.append({"/".join(item.nested_key): json.loads(item.value_json) for item in record.history.item})
    return rows
