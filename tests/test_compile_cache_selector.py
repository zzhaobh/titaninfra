"""CPU-only fixtures for the Torch 2.16 CUDA FlexAttention selector cache."""

import hashlib
import json

import pytest

from titaninfra.compile_cache.artifacts import prepare_runtime_cache, seal_runtime_cache
from titaninfra.compile_cache.selector import is_selector, validate_selector_payload

_COMPATIBILITY = dict(gpu="Test GPU-3e", cuda="13.2.86", triton="3.9.0")
_LAYOUT = "[('cuda', 'torch.bfloat16', 1, 2, 256, 64, 32768, 16384, 64, 1, 0), ('cuda', 'torch.int32', 128, 1, 0)]"
_PRECISION = "cuda:none,mkldnn:none"
_OP = "flex_attention"
_CHOICE = "triton_flex_attention-c" + "a" * 51
_INPUT = _LAYOUT + ":benchmark_policy=eager"


def _encode(table):
    return json.dumps(table, indent=4).encode()


def _seal(system):
    digest = hashlib.sha256(json.dumps(system, sort_keys=True).encode()).hexdigest()
    return "inductor/cache/" + digest, dict(system, hash=digest)


@pytest.fixture
def selector():
    path, system = _seal(
        {
            "device": {"name": _COMPATIBILITY["gpu"]},
            "version": {"cuda": "13.2", "triton": "3.9.0" + "1" * 64 + "-" + "2" * 64},
        }
    )
    return path, {"system": system, "cache": {_OP: {_INPUT: {_PRECISION: {_CHOICE: 0.125}}}}}


_IDENTITY = dict(
    **_COMPATIBILITY,
    torch="2.16.0+cu132",
    arch="9.0",
    driver="600",
    build="same-recipe",
    flashinfer="unavailable",
    vllm="unavailable",
    TORCH_COMPILE_ON_ONE_RANK="1",
)


def test_seal_selector_only_and_prepare_two_independent_consumers(selector, tmp_path):
    relative, table = selector
    original = tmp_path / "producer" / relative
    original.parent.mkdir(parents=True)
    original.write_bytes(_encode(table))
    manifest = tmp_path / "manifest.json"
    digest = seal_runtime_cache(tmp_path / "producer", manifest, compatibility=_IDENTITY)
    for arm in ("left", "right"):
        target = tmp_path / arm
        prepare_runtime_cache(target, mode="warm", compatibility=_IDENTITY, seed=manifest, seed_sha256=digest)
        staged = target / relative
        assert staged.read_bytes() == original.read_bytes() and not staged.samefile(original)
        assert json.loads((target / "cache_receipt.json").read_bytes())["by_cache"] == {"inductor_selector": 1}
        staged.write_bytes(b"private changes")
    assert original.read_bytes() == _encode(table)
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="seed file digest"):
        prepare_runtime_cache(tmp_path / "bad", mode="warm", compatibility=_IDENTITY, seed=manifest, seed_sha256=digest)
    assert not (tmp_path / "bad/cache_receipt.json").exists()


@pytest.mark.parametrize("change", ["torch", "flag", "device", "mixed", "empty"])
def test_seal_skips_unqualified_tables_but_import_must_reject_them(selector, tmp_path, change):
    relative, table = selector
    identity = dict(_IDENTITY)
    if change == "torch":
        identity["torch"] = "2.15.0"
    elif change == "flag":
        identity["TORCH_COMPILE_ON_ONE_RANK"] = "0"
    elif change == "device":
        identity["gpu"] = "other"
    elif change == "mixed":
        table["cache"]["mm"] = {}
    else:
        table["cache"].clear()
    original = tmp_path / "producer" / relative
    original.parent.mkdir(parents=True)
    original.write_bytes(_encode(table))
    tuning = tmp_path / "producer/inductor/aa" / ("a" * 64 + ".best_config")
    tuning.parent.mkdir()
    tuning.write_bytes(b'{"configs_hash":"ok"}')
    manifest = tmp_path / "manifest.json"
    seal_runtime_cache(tmp_path / "producer", manifest, compatibility=identity)
    record = json.loads(manifest.read_bytes())
    assert relative not in record["files"] and record["skipped"] == {"unsupported_selector": 1}
    record["files"][relative] = hashlib.sha256(original.read_bytes()).hexdigest()
    manifest.write_bytes(_encode(record))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="selector"):
        prepare_runtime_cache(tmp_path / "bad", mode="warm", compatibility=identity, seed=manifest, seed_sha256=digest)
    assert not (tmp_path / "bad/cache_receipt.json").exists()


@pytest.mark.parametrize(
    "suffix", ["eager", "eager_2", "cudagraph_auto:cudagraph_unroll=1", "cudagraph_required:cudagraph_unroll=8"]
)
def test_native_bytes_unchanged(selector, suffix):
    path, table = selector
    table["cache"]["flex_attention_backward"] = {
        _LAYOUT + ":benchmark_policy=" + suffix: {
            "cuda:ieee,mkldnn:none": {"triton_flex_attention_backward-c" + "b" * 51: 0.4}
        }
    }
    data = _encode(table)
    assert is_selector(path)
    assert validate_selector_payload(path, data, _COMPATIBILITY) is data


@pytest.mark.parametrize("bad", ["./{}", "../{}", "{}/..", "{}x", "{}.json", "{}\n", "INDUCTOR/{}"])
def test_require_exact_path(selector, bad):
    path, table = selector
    invalid = bad.format(path)
    assert not is_selector(invalid)
    with pytest.raises(ValueError, match="path"):
        validate_selector_payload(invalid, _encode(table), _COMPATIBILITY)


@pytest.mark.parametrize("change", [{"gpu": "H100"}, {"cuda": "13.1.0"}, {"triton": "3.9.00"}])
def test_mismatched_runtime(selector, change):
    path, table = selector
    with pytest.raises(ValueError, match="runtime"):
        validate_selector_payload(path, _encode(table), _COMPATIBILITY | change)


@pytest.mark.parametrize("corrupt", ["file", "hash", "triton_source", "unknown_field"])
def test_system_hash_covers_native_metadata(selector, corrupt):
    path, table = selector
    if corrupt == "file":
        path = "inductor/cache/" + "b" * 64
    elif corrupt == "hash":
        table["system"]["hash"] = "c" * 64
    elif corrupt == "triton_source":
        table["system"]["version"]["triton"] = "3.9.0" + "a" * 64
    else:
        table["system"]["other"] = 1
    with pytest.raises(ValueError, match="system"):
        validate_selector_payload(path, _encode(table), _COMPATIBILITY)


@pytest.mark.parametrize("payload", [b"", b"{}", b"[]", b"not json", b"\xff", b'{"cache":{},"cache":{}}'])
def test_invalid_json(selector, payload):
    with pytest.raises(ValueError):
        validate_selector_payload(selector[0], payload, _COMPATIBILITY)


@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_empty_table_never_counts_as_tuning(selector, depth):
    path, table = selector
    node = table["cache"]
    for key in (_OP, _INPUT, _PRECISION)[:depth]:
        node = node[key]
    node.clear()
    with pytest.raises(ValueError, match="missing"):
        validate_selector_payload(path, _encode(table), _COMPATIBILITY)


@pytest.mark.parametrize("value", [None, True, 0, -1, 1e1000, float("-inf"), float("nan"), "0.3"])
def test_invalid_timing_rejects_entire_table(selector, value):
    path, table = selector
    table["cache"][_OP][_INPUT][_PRECISION]["triton_flex_attention-c" + "b" * 51] = value
    with pytest.raises(ValueError, match="timing"):
        validate_selector_payload(path, _encode(table), _COMPATIBILITY)


@pytest.mark.parametrize(
    "replacement",
    [
        "other",
        "[]:benchmark_policy=eager",
        "[('cuda', 'torch.int32', 1, 0)]:benchmark_policy=eager",
        _LAYOUT + ":benchmark_policy=other",
        _INPUT.replace("'cuda'", "'cpu'"),
        _INPUT.replace("torch.int32", "torch.unknown"),
    ],
)
def test_invalid_layout(selector, replacement):
    path, table = selector
    table["cache"][_OP][replacement] = table["cache"][_OP][_INPUT]
    with pytest.raises(ValueError):
        validate_selector_payload(path, _encode(table), _COMPATIBILITY)


@pytest.mark.parametrize("key", ["operation", "candidate", "precision", "duplicate"])
def test_no_partial_import_or_ambiguous_keys(selector, key):
    path, table = selector
    table_data = _encode(table)
    if key == "operation":
        table["cache"]["mm"] = table["cache"][_OP]
    if key == "candidate":
        table["cache"][_OP][_INPUT][_PRECISION]["triton_flex_attention_backward-c" + "b" * 51] = 0.1
    if key == "precision":
        table["cache"][_OP][_INPUT]["invalid"] = {_CHOICE: 0.1}
    if key == "duplicate":
        table_data = table_data.replace(b'"cache":', b'"cache": {}, "cache":')
    else:
        table_data = _encode(table)
    with pytest.raises(ValueError):
        validate_selector_payload(path, table_data, _COMPATIBILITY)
