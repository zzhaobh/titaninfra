"""Transaction-log framing regressions for the shared offline test oracle."""

import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from tests.wandb_history import _scan_wandb_records

_MAGIC = b":W&B\xe1\xbe\x00"


def _frame(kind, payload):
    return struct.pack("<IHB", zlib.crc32(bytes([kind]) + payload), len(payload), kind) + payload


def test_wandb_scan_reassembles_cross_block_frames_and_preserves_duplicates(tmp_path):
    path = tmp_path / "run.wandb"
    first = b"a" * (32768 - len(_MAGIC) - 7)
    middle = b"b" * (32768 - 7)
    last = b"c"
    duplicate = _frame(1, b"repeat")
    path.write_bytes(_MAGIC + _frame(2, first) + _frame(3, middle) + _frame(4, last) + duplicate + duplicate)
    assert _scan_wandb_records(str(path)) == [first + middle + last, b"repeat", b"repeat"]


def test_wandb_scan_consumes_block_padding_before_next_frame(tmp_path):
    path = tmp_path / "run.wandb"
    first = b"a" * (32768 - len(_MAGIC) - 7 - 2)
    path.write_bytes(_MAGIC + _frame(1, first) + b"\0\0" + _frame(1, b"next"))
    assert _scan_wandb_records(str(path)) == [first, b"next"]


@pytest.mark.parametrize(("data", "error"), [
    (_MAGIC[:-1], "log header"),
    (_MAGIC + _frame(1, b"test")[:4], "frame header"),
    (_MAGIC + _frame(1, b"test")[:-1], "frame payload"),
    (_MAGIC + _frame(0, b""), "frame type or length"),
    (_MAGIC + _frame(1, b"test")[:-1] + b"x", "CRC mismatch"),
    (_MAGIC + _frame(4, b"orphan"), "without a FIRST frame"),
    (_MAGIC + _frame(2, b"unfinished"), "fragmented record"),
    (_MAGIC + _frame(2, b"first") + _frame(2, b"duplicate first"), "continuation fragment"),
])
def test_wandb_scan_rejects_invalid_frames(tmp_path, data, error):
    path = tmp_path / "run.wandb"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=error):
        _scan_wandb_records(str(path))


def test_wandb_scan_validates_crc_under_python_optimization(tmp_path):
    payload = _frame(1, b"good")
    path = tmp_path / "run.wandb"
    path.write_bytes(_MAGIC + payload[:-1] + b"X")
    result = subprocess.run(
        [
            sys.executable, "-O", "-c",
            """
import sys
from tests.wandb_history import _scan_wandb_records

try:
    _scan_wandb_records(sys.argv[1])
except ValueError as error:
    if "CRC mismatch" not in str(error):
        raise
else:
    raise RuntimeError("a corrupt W&B frame was accepted")
""",
            str(path),
        ],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
