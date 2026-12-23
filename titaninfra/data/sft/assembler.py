"""Layer-3 Assembler: Segment list -> EncodedSample.

The assembler is the only place in the new pipeline that talks to the
tokenizer. It walks a flat ``list[Segment]`` produced by a
``FamilyEncoder.encode_segments`` call and emits one ``EncodedSample``,
threading per-token (label, loss_weight, position) emission.

Three modes are supported:

    "sft"
        Full sequence. labels filled per loss_scale; loss_weights only
        emitted when any segment has a non-binary scale.
    "rl_prompt"
        Stops at the first ``is_generation=True`` segment. Returns the
        prompt-side EncodedSample with labels = all IGNORE_INDEX.
    "rl_full"
        Full sequence with completion mask: labels masked on prompt,
        token_id on the response side, regardless of declared scale.

Truncation contract: ``max_length`` is segment-aligned. If a segment
straddles the boundary, ``assemble`` raises ``ValueError`` -- the caller
must rebudget or pre-trim. Silently emitting a half-segment whose
role-marker / content split is broken is worse than failing loud.

Phase 4 (encoder-layer-refactor §4): a merge pass collapses runs of
adjacent text segments sharing the same (kind, role, loss_scale,
token_class, is_generation) tuple before tokenization. This eliminates
the "encoder remembers to plant a linker \\n" contract — the qwen3
fixture 09 bug class (3-vs-2 \\n drift between body and tool_call)
becomes structurally impossible: encoders emit complete logical units;
if their merge keys differ they stay separate by construction;
concatenating their text fields and tokenizing once per merged run
prevents BPE-boundary realignment.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Literal

from titaninfra.data.error_wire import pack_error, unpack_error
from titaninfra.data.schema import InvalidSampleError
from titaninfra.data.sft.segment import SegKind, Segment
from titaninfra.data.sft.types import IGNORE_INDEX, EncodedSample, TokenSpan

AssemblyMode = Literal["sft", "rl_prompt", "rl_full"]

_VALID_MODES: frozenset[str] = frozenset({"sft", "rl_prompt", "rl_full"})


class TruncatedToEmptyError(ValueError):
    """truncate_at_last_segment=True kept 0 segments — sample is empty.

    Raised when the very first segment exceeds max_length. Parent
    callers (native_documents._make_messages_doc_iter) treat this like
    EmptyAssistantError: reject the sample without aborting the stream.
    """


def _segment_tokens(seg: Segment, tokenizer) -> list[int]:
    """Return token ids for one segment. token_ids path skips tokenize."""
    if seg.token_ids is not None:
        return list(seg.token_ids)
    return list(tokenizer.encode(seg.text, add_special_tokens=False))


def _expand_image_segment(pixel_values, grid_thw, tokenizer, spatial_merge_size, image_parts=None):
    """Expand predecoded image tensors into vision marker and pad IDs.

    Decode is already complete upstream. N = grid.prod() // merge^2 uses the
    same invariant as offline token estimation, and all image tokens are masked.
    """
    from titaninfra.data.multimodal.vision_tokens import (
        _grid_to_n_tokens,
        _resolve_vision_token_ids,
    )

    merge = spatial_merge_size if spatial_merge_size is not None else 2
    grid_tuple = tuple(int(x) for x in grid_thw.tolist())
    if image_parts is not None:
        prefix, image_token, suffix = image_parts
        n = _grid_to_n_tokens(grid_tuple, 1)
        if grid_tuple[0] != 1 or min(grid_tuple) < 1 or pixel_values.shape != (n, 40, 40, 3):
            raise ValueError(f"image grid {grid_tuple} disagrees with patches {pixel_values.shape}")
        pad = tokenizer.encode(image_token, add_special_tokens=False)
        if pad != [200054]:
            raise ValueError(f"unexpected image token IDs: {pad}")
        start = tokenizer.encode(prefix, add_special_tokens=False)
        end = tokenizer.encode(suffix, add_special_tokens=False)
        if pad[0] in start or pad[0] in end:
            raise InvalidSampleError(f"reserved image ID {pad[0]} in image wrapper")
        return start + pad * n + end, pixel_values, grid_tuple
    vision_start_id, image_pad_id, vision_end_id = _resolve_vision_token_ids(tokenizer)
    n = _grid_to_n_tokens(grid_tuple, merge)
    token_ids = [vision_start_id] + [image_pad_id] * n + [vision_end_id]
    return token_ids, pixel_values, grid_tuple


def _merge_adjacent_segments(segments: list[Segment]) -> list[Segment]:
    """Collapse runs of same-(kind, role, loss_scale, token_class, is_generation) text segments.

    Inspired by ms-swift's ``_simplify_context_list`` — see spec §4 + memory
    ``reference_industry_sft_pipeline_survey``. Two adjacent segments merge
    iff both:

    * carry ``text`` (not pre-tokenized ``token_ids`` — those skip BPE so
      merging them would defeat the point);
    * share ``(kind, role, loss_scale, token_class, is_generation)``;
    * have the same ``msg_index`` (so per-message diagnostics stay clean
      — different turns never collapse into one boundary).

    Merging concatenates their text. Tokenization then runs once over
    the merged run, so any BPE merge across the seam is naturally
    captured. Encoder authors no longer need to manually plant a linker
    ``\\n`` between adjacent same-kind segments — the segment list itself
    is the source of truth.
    """
    if not segments:
        return segments
    merged: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        can_merge = (
            seg.text is not None
            and prev.text is not None
            and seg.has_target == prev.has_target
            and seg.kind == prev.kind
            and seg.role == prev.role
            and seg.loss_scale == prev.loss_scale
            and seg.token_class == prev.token_class
            and seg.is_generation == prev.is_generation
            and seg.msg_index == prev.msg_index
        )
        if can_merge:
            merged[-1] = replace(prev, text=(prev.text or "") + (seg.text or ""))
        else:
            merged.append(seg)
    return merged


@dataclass(frozen=True)
class PreparedAssembly:
    """Tokenized text segments plus the state needed to finish an EncodedSample.

    ``ASSEMBLER`` splits segment tokenization from image expansion so the text
    work can run on text CPU cores while images decode on their own cores.
    Image segments stay as ``None`` entries in ``segment_tokens``; a text
    segment error is deferred together with its segment index so replay keeps
    the original interleaved error order.
    """

    segments: tuple[Segment, ...]
    segment_tokens: tuple[list[int] | None, ...]
    error_index: int | None
    error: tuple | None
    non_binary: bool
    mode: AssemblyMode
    max_length: int | None
    truncate_at_last_segment: bool
    spatial_merge_size: int | None
    include_token_spans: bool
    reserved_image_id: int | None
    add_generation_prompt: bool


def _effective_segments(
    segments: list[Segment],
    *,
    mode: AssemblyMode,
    add_generation_prompt: bool,
) -> list[Segment]:
    if mode not in _VALID_MODES:
        raise ValueError(
            f"assemble: mode must be one of {sorted(_VALID_MODES)}, got {mode!r}"
        )
    if not segments:
        raise ValueError("assemble: segments list must be non-empty")
    if add_generation_prompt and mode != "rl_prompt":
        raise ValueError(
            f"assemble: add_generation_prompt=True requires mode='rl_prompt', "
            f"got mode={mode!r}. The other modes already emit the full "
            "sequence including the assistant turn, so the flag would "
            "double-emit the role marker."
        )

    effective = segments
    if mode == "rl_prompt":
        cut = None
        for i, seg in enumerate(segments):
            if seg.is_generation:
                cut = i
                break
        if cut is None:
            raise ValueError(
                "assemble(mode='rl_prompt'): no segment with is_generation=True; "
                "encoder must mark at least one generation segment."
            )
        if cut == 0:
            raise ValueError(
                "assemble(mode='rl_prompt'): first segment is generation -- "
                "nothing to encode on the prompt side."
            )
        if add_generation_prompt and (segments[cut].text or segments[cut].token_ids):
            marker = segments[cut]
            if marker.loss_scale != 0.0:
                marker = Segment(
                    text=marker.text,
                    token_ids=marker.token_ids,
                    kind=marker.kind,
                    role=marker.role,
                    scale_factor=0.0,
                    is_generation=marker.is_generation,
                    token_class=marker.token_class,
                    msg_index=marker.msg_index,
                )
            effective = list(segments[:cut]) + [marker]
        else:
            effective = list(segments[:cut])

    return _merge_adjacent_segments(list(effective))


def prepare_assembly(
    segments: list[Segment],
    tokenizer,
    *,
    mode: AssemblyMode = "sft",
    max_length: int | None = None,
    add_generation_prompt: bool = False,
    truncate_at_last_segment: bool = False,
    spatial_merge_size: int | None = None,
    include_token_spans: bool = False,
    reserved_image_id: int | None = None,
    decoded_images_is_none: bool = False,
) -> PreparedAssembly:
    """Tokenize text segments without needing decoded image tensors.

    The returned ``PreparedAssembly`` holds every text segment token list and
    a deferred first text-segment error. Calling ``finish_assembly`` later
    with the decoded images replays segment order, so image expansion errors
    and text tokenization errors surface in the same order as ``assemble``.
    """
    effective = _effective_segments(
        segments, mode=mode, add_generation_prompt=add_generation_prompt
    )
    image_segments = sum(1 for seg in effective if seg.kind is SegKind.IMAGE)
    if decoded_images_is_none and image_segments > 0:
        raise ValueError(
            f"assemble: {image_segments} IMAGE segment(s) present but decoded_images "
            "is None. Image messages streams must pre-decode via ImageDecodePool "
            "(spec 2026-07-29); assembler no longer decodes inline."
        )

    segment_tokens: list[list[int] | None] = []
    error_index: int | None = None
    error: tuple | None = None
    for index, seg in enumerate(effective):
        if seg.kind is SegKind.IMAGE:
            segment_tokens.append(None)
            continue
        try:
            ids = _segment_tokens(seg, tokenizer)
            if seg.kind is SegKind.ACTION and (
                index + 1 == len(effective) or effective[index + 1].kind is not SegKind.ACTION
            ):
                # Same-weight pieces have already merged. A differing weight must
                # fall exactly between tokens of the unsplit action string.
                start = index
                while start and effective[start - 1].kind is SegKind.ACTION:
                    start -= 1
                if start < index:
                    wire = "".join(s.text for s in effective[start:index + 1])
                    split = [token for part in segment_tokens[start:] for token in part] + ids
                    if list(tokenizer.encode(wire, add_special_tokens=False)) != split:
                        raise InvalidSampleError("action weight change is not at a token boundary")
            if reserved_image_id is not None and reserved_image_id in ids:
                raise InvalidSampleError(
                    f"reserved image ID {reserved_image_id} outside an image segment"
                )
            if not ids:
                raise ValueError(
                    f"assemble: segment produced 0 tokens (kind={seg.kind}, "
                    f"role={seg.role}, text={seg.text!r}, token_ids={seg.token_ids!r})"
                )
        except Exception as exc:
            error_index = index
            error = pack_error(exc)
            segment_tokens.extend([None] * (len(effective) - len(segment_tokens)))
            break
        segment_tokens.append(ids)

    # Image sources are consumed by the decode stage; keep only placeholders
    # so cross-process text plans do not carry base64 payloads again.
    prepared_segments = tuple(
        replace(seg, image_source={}) if seg.kind is SegKind.IMAGE else seg for seg in effective
    )
    return PreparedAssembly(
        segments=prepared_segments,
        segment_tokens=tuple(segment_tokens),
        error_index=error_index,
        error=error,
        non_binary=any(seg.loss_scale not in (0.0, 1.0) for seg in effective),
        mode=mode,
        max_length=max_length,
        truncate_at_last_segment=truncate_at_last_segment,
        spatial_merge_size=spatial_merge_size,
        include_token_spans=include_token_spans,
        reserved_image_id=reserved_image_id,
        add_generation_prompt=add_generation_prompt,
    )


def finish_assembly(
    prepared: PreparedAssembly,
    tokenizer,
    *,
    decoded_images: list | None = None,
) -> EncodedSample:
    """Expand decoded images and emit the final EncodedSample."""
    effective = list(prepared.segments)
    mode = prepared.mode
    max_length = prepared.max_length

    seg_tokens: list[list[int]] = []
    _pixel_parts: list = []
    _grid_all: list[tuple[int, int, int]] = []
    _img_cursor = 0
    _n_image_segs = sum(1 for s in effective if s.kind is SegKind.IMAGE)
    if _n_image_segs > 0 and decoded_images is None:
        raise ValueError(
            f"assemble: {_n_image_segs} IMAGE segment(s) present but decoded_images "
            "is None. Image messages streams must pre-decode via ImageDecodePool "
            "(spec 2026-07-29); assembler no longer decodes inline."
        )
    for index, seg in enumerate(effective):
        if prepared.error_index == index:
            raise unpack_error(prepared.error)
        if seg.kind is SegKind.IMAGE:
            if _img_cursor >= len(decoded_images):
                raise ValueError(
                    f"assemble: more IMAGE segments than decoded_images "
                    f"({_img_cursor + 1} > {len(decoded_images)}) — segment/decode "
                    "order desync; image-text interleaving would be wrong."
                )
            pv, gthw = decoded_images[_img_cursor]
            _img_cursor += 1
            ids, pv, gthw_tuple = _expand_image_segment(
                pv, gthw, tokenizer, prepared.spatial_merge_size, seg.image_parts
            )
            _pixel_parts.append(pv)
            _grid_all.append(gthw_tuple)
        else:
            ids = prepared.segment_tokens[index]
            if ids is None:
                raise ValueError("assemble: missing tokenized text segment")
        if not ids:
            raise ValueError(
                f"assemble: segment produced 0 tokens (kind={seg.kind}, "
                f"role={seg.role}, text={seg.text!r}, token_ids={seg.token_ids!r})"
            )
        seg_tokens.append(ids)
    if decoded_images is not None and _img_cursor != len(decoded_images):
        raise ValueError(
            f"assemble: consumed {_img_cursor} images but decoded_images has "
            f"{len(decoded_images)} — segment/decode count mismatch."
        )

    non_binary = prepared.non_binary

    # max_length: segment-aligned truncation; mid-segment is fail-loud.
    if max_length is not None:
        total = sum(len(t) for t in seg_tokens)
        if total > max_length:
            cum = 0
            kept = 0
            for ids in seg_tokens:
                if cum + len(ids) > max_length:
                    break
                cum += len(ids)
                kept += 1
            if cum != max_length:
                if not prepared.truncate_at_last_segment:
                    raise ValueError(
                        f"assemble: max_length={max_length} falls mid-segment "
                        f"(cumulative {cum} after {kept} segments, next segment "
                        f"adds {len(seg_tokens[kept]) if kept < len(seg_tokens) else 0}). "
                        "Caller must pre-trim, raise max_length, or set "
                        "truncate_at_last_segment=True (opt-in SFT-style truncation)."
                    )
                if mode != "sft":
                    raise ValueError(
                        f"assemble: truncate_at_last_segment=True is only valid "
                        f"for mode='sft', got mode={mode!r}. RL modes need exact "
                        "prompt boundaries; pre-trim or raise max_length instead."
                    )
                if kept == 0:
                    first_seg = effective[0]
                    raise TruncatedToEmptyError(
                        f"assemble: first segment alone is {len(seg_tokens[0])} "
                        f"tokens > max_length={max_length} "
                        f"(kind={first_seg.kind} role={first_seg.role}). "
                        "Sample dropped under truncate_at_last_segment=True."
                    )
                dropped_seg = effective[kept]
                pct = round(100 * cum / max_length)
                warnings.warn(
                    f"assemble: truncated SFT sample at segment boundary "
                    f"(mode={mode!r}, {cum}/{max_length} tokens kept ≈ {pct}%, "
                    f"dropped {len(seg_tokens) - kept}/{len(seg_tokens)} segments, "
                    f"first dropped: kind={dropped_seg.kind} role={dropped_seg.role}). "
                    "Set truncate_at_last_segment=False to fail loud instead.",
                    stacklevel=2,
                )
            if kept and effective[kept - 1].kind is effective[kept].kind is SegKind.ACTION:
                raise InvalidSampleError("truncation would split an action")
            effective = effective[:kept]
            seg_tokens = seg_tokens[:kept]
            kept_images = sum(s.kind is SegKind.IMAGE for s in effective)
            _pixel_parts = _pixel_parts[:kept_images]
            _grid_all = _grid_all[:kept_images]
            non_binary = any(seg.loss_scale not in (0.0, 1.0) for seg in effective)
            if mode == "sft" and not any(s.has_target and s.loss_scale > 0.0 for s in effective):
                raise TruncatedToEmptyError(
                    f"assemble: truncation to max_length={max_length} retained "
                    f"{kept} segment(s) but none carry loss on a valid target "
                    "-> the sample would train on nothing. Dropped."
                )
            if mode == "rl_prompt" and prepared.add_generation_prompt and not any(
                seg.is_generation for seg in effective
            ):
                raise ValueError(
                    "assemble: max_length dropped the generation-prompt trailer; "
                    "an RL prompt without its generation boundary is invalid"
                )

    rl_full_gen_seg_idx: int | None = None
    if mode == "rl_full":
        for i, seg in enumerate(effective):
            if seg.is_generation:
                rl_full_gen_seg_idx = i
                break
        if rl_full_gen_seg_idx is None:
            raise ValueError(
                "assemble(mode='rl_full'): no segment with is_generation=True."
            )

    from titaninfra.data.block_metrics import append_segment

    input_ids: list[int] = []
    labels: list[int] = []
    loss_weights: list[float] = [] if non_binary else []
    spans: list = []

    for seg_idx, (seg, ids) in enumerate(zip(effective, seg_tokens, strict=False)):
        if mode == "rl_prompt":
            effective_scale = 0.0
        elif mode == "rl_full":
            effective_scale = seg.loss_scale if seg_idx >= rl_full_gen_seg_idx else 0.0  # type: ignore[operator]
        else:
            effective_scale = seg.loss_scale

        if prepared.include_token_spans:
            spans.append(TokenSpan(
                start=len(input_ids),
                end=len(input_ids) + len(ids),
                kind=seg.kind,
                role=seg.role,
                msg_index=seg.msg_index,
                is_generation=seg.is_generation,
                token_class=seg.token_class,
                loss_scale=effective_scale,
            ))

        append_segment(seg.kind, len(ids), effective_scale)
        input_ids.extend(ids)

        if effective_scale == 0.0:
            labels.extend([IGNORE_INDEX] * len(ids))
            if non_binary:
                loss_weights.extend([0.0] * len(ids))
        else:
            labels.extend(ids)
            if non_binary:
                loss_weights.extend([effective_scale] * len(ids))

    n = len(input_ids)
    positions = tuple(range(n))
    weights_tuple: tuple[float, ...] | None = (
        tuple(loss_weights) if non_binary else None
    )

    if _pixel_parts:
        import torch
        _pv = torch.cat(_pixel_parts, dim=0)
        _gt = _grid_all
    else:
        _pv = None
        _gt = None
    debug: dict = {}
    if prepared.include_token_spans:
        debug["token_spans"] = tuple(spans)
    return EncodedSample(
        input_ids=tuple(input_ids),
        labels=tuple(labels),
        positions=positions,
        loss_weights=weights_tuple,
        pixel_values=_pv,
        grid_thw=_gt,
        debug=debug,
    )


def assemble(
    segments: list[Segment],
    tokenizer,
    *,
    mode: AssemblyMode = "sft",
    max_length: int | None = None,
    add_generation_prompt: bool = False,
    truncate_at_last_segment: bool = False,
    spatial_merge_size: int | None = None,
    decoded_images: list | None = None,
    include_token_spans: bool = False,
    reserved_image_id: int | None = None,
) -> EncodedSample:
    """Walk segments -> tokenize -> produce one EncodedSample.

    ``truncate_at_last_segment`` (opt-in, default False) — when True AND
    ``max_length`` would fall mid-segment, keep the largest
    segment-aligned prefix (effective[:kept]) and emit a ``warnings.warn``
    instead of raising. This is the only sanctioned way to do "SFT-style
    truncation": template integrity at every kept boundary, BPE merges
    intact (relies on Phase 4 merge pass), loss-mask invariants preserved
    by construction (whole segments only, no half role markers).
    Default False keeps the legacy fail-loud contract — recommended for
    most workflows so over-long samples surface as data bugs.

    ``add_generation_prompt`` mirrors ``tokenizer.apply_chat_template``'s
    flag but bypasses jinja entirely:

    * ``False`` (default) — assemble exactly what the encoder emitted.
    * ``True`` in ``rl_prompt`` mode — include the FIRST segment marked
      ``is_generation=True`` (the assistant role marker) so the returned
      token stream is byte-identical to vLLM/SGLang's prompt construction
      via jinja with ``add_generation_prompt=True``. The included marker
      keeps ``loss_scale=0`` since the prompt side never carries loss.
    * ``True`` in ``sft`` / ``rl_full`` modes — disallowed; those modes
      already emit the full sequence including the assistant turn, so
      ``add_generation_prompt`` would be a no-op at best and double-emit
      at worst. Raise rather than silently no-op.

    ``include_token_spans`` (opt-in, default False) — additionally derive
    one ``TokenSpan`` per effective segment from the actual per-segment
    tokenization and stash the tuple under ``EncodedSample.debug[
    "token_spans"]``. Spans are post-merge and post-truncation, so they
    always tile the emitted ``input_ids`` exactly. This is the ONLY
    sanctioned span channel: spans come from the same Segment /
    tokenization stream as the ids, never from a second string scan.
    Default False keeps the legacy return shape bit-identical.

    The encoder is the single source of truth for what the generation
    prompt looks like. We deliberately do NOT probe the tokenizer (the
    rollout prompt pattern) because that would couple us to jinja's behavior --
    the whole point of the segment pipeline is that jinja never decides
    what enters training or inference.
    """
    prepared = prepare_assembly(
        segments,
        tokenizer,
        mode=mode,
        max_length=max_length,
        add_generation_prompt=add_generation_prompt,
        truncate_at_last_segment=truncate_at_last_segment,
        spatial_merge_size=spatial_merge_size,
        include_token_spans=include_token_spans,
        reserved_image_id=reserved_image_id,
        decoded_images_is_none=decoded_images is None,
    )
    return finish_assembly(prepared, tokenizer, decoded_images=decoded_images)


def split_prompt_response(
    segments: list[Segment],
) -> tuple[list[Segment], list[Segment]]:
    """Partition segments at the first ``is_generation=True`` boundary."""
    for i, seg in enumerate(segments):
        if seg.is_generation:
            return list(segments[:i]), list(segments[i:])
    raise ValueError(
        "split_prompt_response: no segment with is_generation=True; "
        "encoder must mark at least one generation segment for RL modes."
    )


__all__ = ["AssemblyMode", "assemble", "split_prompt_response"]
