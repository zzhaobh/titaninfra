"""Recover actions and their exact positions in the original behavior token stream."""

from titaninfra.data.schema import ActionBlock, InvalidSampleError, Message, TextBlock, ThinkingBlock
from titaninfra.data.sft.segment import SegKind
from titaninfra.data.sft.types import ParsedCompletion, completion_span

from .protocol import PROTOCOLS


def parse_inkling_action(tokenizer, token_ids, finish_reason):
    # All offsets address the actual behavior stream. Decoding a payload
    # is for the environment only and never determines its token mask.
    ids = tuple(token_ids)
    stop = 200006 if ids and ids[-1] == 200006 and finish_reason == "stop" else None
    limit = len(ids) - int(stop is not None)
    if (finish_reason == "stop" and not stop) or 200006 in ids[:limit]:
        raise InvalidSampleError("invalid sampled stop boundary")
    action_id = tokenizer.get_added_vocab()[PROTOCOLS["inkling2_loop"].opening]
    blocks, spans = [], []
    pos = 0
    while pos < limit:
        start = pos
        while pos < limit and ids[pos] != 200010:
            pos += 1
        end = pos
        pos += int(pos < limit)
        if end == start:
            spans.append(completion_span(start, pos, SegKind.MARKER))
            continue
        body = start + int(ids[start] == 200001)
        tag = ids[body] if body < end else None
        if action_id in ids[start:end]:
            if not stop and finish_reason == "length":
                spans.append(completion_span(start, pos, SegKind.MARKER))
                continue
            if body != start + 1 or tag != action_id or end == pos or not stop:
                raise InvalidSampleError("malformed Inkling action envelope")
            if any(i in (action_id, 200001, 200004, 200006, 200008, 200054) for i in ids[body + 1 : end]):
                raise InvalidSampleError("invalid control token inside action")
            blocks.append(ActionBlock(tokenizer.decode(list(ids[body + 1 : end]))))
            spans.extend(
                (
                    completion_span(start, body, SegKind.MARKER),
                    completion_span(body, end, SegKind.ACTION),
                    completion_span(end, pos, SegKind.MARKER),
                )
            )
        else:
            thinking = tag == 200008
            offset = body + int(tag in (200004, 200008))
            payload = tokenizer.decode(list(ids[offset:end]))
            blocks.append(ThinkingBlock(payload) if thinking else TextBlock(payload))
            spans.append(completion_span(start, pos, SegKind.THINKING if thinking else SegKind.CONTENT))
    if stop:
        spans.append(completion_span(limit, len(ids), SegKind.STOP_MARKER))
    content = "".join(b.text for b in blocks if isinstance(b, (TextBlock, ActionBlock)))
    return ParsedCompletion(Message("assistant", blocks), content, stop, finish_reason, token_spans=tuple(spans))


def parse_qwen_action(cur, body, action, stops):
    if body:
        cur.text(body)
    else:
        cur.mark(SegKind.MARKER)
    if cur.partial:
        return cur.finish(SegKind.MARKER)
    cur.take(action.opening)
    start = cur.pos
    while cur.pos < cur.end and not cur.at(action.closing):
        if cur.at(action.opening) or cur.at("<|im_start|>") or cur.ids[cur.pos] in stops:
            raise InvalidSampleError("invalid control token inside action")
        cur.pos += 1
    payload = cur.decode(cur.ids[start : cur.pos])
    cur.take(action.closing)
    cur.blocks.append(ActionBlock(payload))
    cur.content += payload
    cur.mark(SegKind.ACTION)
    return cur.finish()
