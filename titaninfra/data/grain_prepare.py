"""Publish deterministic Grain inputs offline. Runtime only looks up existing artifacts."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from titaninfra.data.budget import resolve_pipe_budgets
from titaninfra.data.grain_cache import cache_directory
from titaninfra.data.grain_packing import Stream, digest


def _key(stream: Stream, seq_len: int) -> str:
    from titaninfra.data.grain_metadata import _admission_code
    from titaninfra.data.grain_workers import processor_key

    stream.check_config()
    stream.source._verify_snapshot()
    # Schedules and draw order do not participate in document encoding.
    options = stream.config.replay_options(
        mode="json", exclude={"local", "remote", "cache_limit", "choose", "repeat", "proportion"}
    )
    return digest((
        "grain-documents-v1", _admission_code(stream.config), stream.sid, stream.source.digest,
        getattr(stream.source, "logical", None), len(stream.source), options, stream.assets,
        processor_key(stream.tokenizer), seq_len,
    ))


def _layout(stream: Stream, seq_len: int, pad_id: int) -> str:
    # Each hit must still match the ordered spans selected by the live planner.
    return digest(("grain-rows-v1", seq_len, pad_id, stream.rule, stream.boundaries()))


def discover_prepared(stream: Stream, seq_len: int, pad_id: int):
    """Check the manifest once at binding. A missing cache never triggers preparation."""
    root = cache_directory("prepared-v1", [stream.config], create=False)
    if root is None:
        return None
    from titaninfra.data.grain_prepared_store import discover

    layout = _layout(stream, seq_len, pad_id)
    store = discover(root, _key(stream, seq_len), len(stream.source), layout=layout)
    if store is not None and store.layout is not None and store.layout != layout:
        return replace(store, allow_rows=False)
    return store


def prepare(stream: Stream, seq_len: int, pad_id: int, *, prepack=False, max_bytes=0, max_pixels=0):
    """Build one finite physical pass without choosing samples or advancing a cursor."""
    from titaninfra.data.grain_preparation import encode_records
    from titaninfra.data.grain_prepared_store import publish
    from titaninfra.data.grain_workers import _record_encoder

    c = stream.config
    if type(seq_len) is not int or seq_len <= 0 or type(pad_id) is not int or pad_id < 0:
        raise ValueError("expected a positive context length and nonnegative pad ID")
    if c.remote is not None:
        raise ValueError("prepare expects a local source or RecordV1 bundle")
    if prepack:
        from titaninfra.config.data import supports_prepack
        from titaninfra.data.grain_materialization import prepack as pack_rows

        if not supports_prepack(c):
            raise ValueError("prepack expects fixed text SFT with no_pack or full_sample")
    if _record_encoder(stream) is None and c.resolution_policy is None:
        raise ValueError("offline preparation requires a deterministic native tokenizer")
    key = _key(stream, seq_len)
    root = cache_directory("prepared-v1", [c])
    if root is None:
        raise ValueError("prepare requires a private writable Grain cache outside the source")
    max_bytes, max_pixels = resolve_pipe_budgets(max_bytes, max_pixels, multimodal=c.resolution_policy is not None)
    records = encode_records(stream, seq_len, max_bytes=max_bytes, max_pixels=max_pixels)
    layout = None
    if prepack:
        layout = _layout(stream, seq_len, pad_id)
        records = pack_rows(stream, seq_len, pad_id, records)

    def checked():
        yield from records
        if _key(stream, seq_len) != key:
            raise ValueError("source or tokenizer changed during preparation")

    return publish(root, key, len(stream.source), checked(), layout=layout)


def prepare_stream(stream_config, train, *, model=None, prepack=False):
    """Use the same input adapter, bundle identity and processor fingerprint as training."""
    from titaninfra.config._grain_inputs import GrainInputs, grain_inputs
    from titaninfra.data.grain_processors import bind_bundle, processor_for, tokenizer_assets
    from titaninfra.data.grain_workers import streams

    if prepack and train.shuffle:
        raise ValueError("prepack requires shuffle=False for fixed row boundaries")
    if model is None:
        family = stream_config.tokenizer_name or stream_config.family
        if not family:
            raise ValueError("specify the tokenizer identity in the stream or provide model")
        vision = {"inkling2_loop": "loop", "kimi_vl": "kimi_vl"}.get(family)
        inputs = GrainInputs(family, vision)
    else:
        inputs = grain_inputs(model)
    c = bind_bundle(inputs.bind(stream_config))
    path = Path(train.tokenizer_path).resolve(strict=True)
    files, tokenizer = tokenizer_assets(inputs, path)
    cfg = SimpleNamespace(
        streams=[c], processors=[processor_for(c, inputs, path)], asset_files=[files], pinned=(), pinned_logical=(),
    )
    stream = streams(cfg)[c.resolve_stream_id()]
    return prepare(
        stream, train.seq_len, tokenizer.pad_token_id or 0, prepack=prepack,
        max_bytes=train.grain_max_bytes or 0, max_pixels=train.grain_max_pixels or 0,
    )
