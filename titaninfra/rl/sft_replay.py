"""Verify a messages row against a trusted in-memory policy rollout."""

import json
import math

import msgspec

from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.data.grain_documents import THINKING_2506, process_window
from titaninfra.data.grain_sources import RawRow
from titaninfra.rl.environments.renderer import FamilyMessageRenderer, KimiVLRenderer
from titaninfra.rl.message_mask import apply_message_mask
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Rollout, RolloutStatus, TokenProvenance


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True)


def _check_turn(rollout, turn, renderer, config, *, allow_routes=False, allow_images=False):
    c = turn.completion
    if c.finish_reason != "stop":
        raise ValueError(f"unsupported finish_reason={c.finish_reason}")
    if rollout.status != RolloutStatus.COMPLETED or c.policy_version != rollout.policy_version:
        raise ValueError("expected completed current-policy rollout")
    if c.provenance is not TokenProvenance.BEHAVIOR or c.message.get("role") != "assistant":
        raise ValueError("expected behavior assistant tokens")
    if (
        (turn.images and not allow_images)
        or turn.compaction_event
        or (c.routed_experts is not None and not allow_routes)
        or (config.resolution_policy is not None and not allow_images)
    ):
        raise ValueError("media, compaction and expert replay are unsupported")
    if (
        not c.token_ids
        or c.token_ids[-1] not in renderer.stop_token_ids
        or (isinstance(c.stop_reason, int) and c.stop_reason != c.token_ids[-1])
        or any(x in renderer.stop_token_ids for x in c.token_ids[:-1])
    ):
        raise ValueError("missing or inconsistent sampled stop token")
    if (turn.message_mask_json is not None) != bool(turn.token_scales):
        raise ValueError("missing sampled span evidence")


def _check_chain(turns, messages, renderer):
    # Each sampled assistant follows one user-role input, possibly an observation.
    start = int(messages[0]["role"] == "system")
    offset = len(messages) - 2 * len(turns)
    if offset < start or (offset - start) % 2:
        raise ValueError("incomplete history or missing turn")
    for j in range(start, offset, 2):
        user, reply = messages[j : j + 2]
        weight = reply.get("weight")
        if user["role"] != "user" or reply["role"] != "assistant" or type(weight) not in (int, float) or weight != 0:
            raise ValueError("history requires user/assistant pairs with explicit zero assistant weight")
    for msg in messages:
        if "user_query" in msg and (msg["role"] != "user" or type(msg["user_query"]) is not bool):
            raise ValueError("invalid user_query evidence")
        if (
            msg.keys() - {"role", "content", "weight", "user_query"}
            or not msg.get("content", "").strip()
            or "<|" in msg["content"]
        ):
            raise ValueError("multi-turn requires plain text without protocol markers")
    for i, turn in enumerate(turns):
        end = offset + 2 * i + 1
        if messages[end - 1]["role"] != "user" or messages[end]["role"] != "assistant":
            raise ValueError(f"expected user query and assistant at turn {i}")
        if tuple(renderer.render_prompt(messages[:end])) != turn.prompt_token_ids:
            raise ValueError(f"prompt token mismatch at turn {i}")
        if i == 0 and (turn.prompt_prefix_len is not None or turn.bridge_action is not None):
            raise ValueError("unexpected initial prefix")
        if i and type(turn.prompt_prefix_len) is not int:
            raise ValueError("missing EXTEND prefix")
        if turn.message_mask_json != turns[0].message_mask_json:
            raise ValueError("inconsistent message mask across turns")


def _verify_tool_exchange(renderer, completion, action, tool):
    from titaninfra.data.schema import ToolUseBlock

    blocks = renderer.parse_completion(completion.token_ids, completion.finish_reason).message.blocks
    if len(blocks) != 1 or not isinstance(blocks[0], ToolUseBlock):
        raise ValueError("expected exactly one sampled tool call")
    call = blocks[0]
    expected = [dict(type="tool_use", id=call.id, name=call.name, input=call.input)]
    if action.get("role") != "assistant" or _canonical(action.get("blocks")) != _canonical(expected):
        raise ValueError("tool call mismatch")
    receipts = tool.get("blocks")
    if (
        tool.get("role") != "tool"
        or tool.get("tool_call_id") != call.id
        or not isinstance(receipts, list)
        or len(receipts) != 1
        or not isinstance(receipts[0], dict)
        or receipts[0].get("type") != "tool_result"
        or receipts[0].get("tool_use_id") != call.id
        or not isinstance(receipts[0].get("text"), str)
    ):
        raise ValueError("tool receipt mismatch")


def _check_qwen_tool_boundary(rollout, row, config, tokenizer):
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer

    if rollout.status != RolloutStatus.COMPLETED or len(rollout.turns) != 2:
        raise ValueError("expected completed current-policy two-turn rollout")
    renderer = FamilyMessageRenderer(tokenizer, "qwen3")
    first, last = rollout.turns
    for turn in rollout.turns:
        _check_turn(rollout, turn, renderer, config)
    messages = row.get(config.messages_key)
    from titaninfra.data.sft.qwen_tool_replay import exchange

    if first.query_start != 0 or last.query_start != 0:
        raise ValueError("expected single query boundary")
    exchange(messages, project="rl_replay" not in row)
    _verify_tool_exchange(renderer, first.completion, messages[1], messages[2])
    if renderer.render_prompt(messages[:1]) != first.prompt_token_ids:
        raise ValueError("initial prompt mismatch")
    bridge = renderer.bridge(first.prompt_token_ids, first.completion.token_ids, messages[:-1])
    if bridge.prompt is None or bridge.prompt.token_ids != last.prompt_token_ids:
        raise ValueError("tool prompt mismatch")
    if (
        first.bridge_action is not None
        or first.prompt_prefix_len is not None
        or last.bridge_action != bridge.action
        or last.prompt_prefix_len != bridge.prefix_len
        or first.query_start != 0
        or last.query_start != 0
        or first.message_mask_json != last.message_mask_json
        or not first.message_mask_json
        or first.completion.request_id == last.completion.request_id
    ):
        raise ValueError("invalid Qwen3 turn evidence")
    return renderer


def _check_inkling_text_turn(rollout, data, config, tokenizer):
    messages = data[config.messages_key]
    prompt = messages[:-1]
    if len(rollout.turns) != 1 or [msg.get("role") if isinstance(msg, dict) else None for msg in prompt] not in (
        ["user"],
        ["system", "user"],
    ):
        raise ValueError("Inkling replay requires a single user turn")
    for msg in prompt:
        if msg.keys() != {"role", "content"} or not isinstance(msg["content"], str) or not msg["content"].strip():
            raise ValueError("Inkling replay requires plain text prompt messages")
    (turn,) = rollout.turns
    if (
        config.sft_mask_mode != "manual"
        or config.message_mask is not None
        or config.thinking_scale is not None
        or config.truncate_at_last_segment
        or "loss_config" in data
        or turn.message_mask_json is not None
        or turn.token_scales
        or turn.prompt_prefix_len is not None
        or turn.bridge_action is not None
    ):
        raise ValueError("Inkling replay requires an unweighted manual SFT stream and an initial prompt")
    intent = data.get("thinking_intent", {})
    if not isinstance(intent, dict) or intent.keys() - {"effort"}:
        raise ValueError("unsupported Inkling prompt thinking_intent")
    renderer = FamilyMessageRenderer(tokenizer, config.family, reasoning_effort=intent.get("effort"))
    # Routing may be present on the trusted RL trajectory. The SFT record carries token supervision only.
    _check_turn(rollout, turn, renderer, config, allow_routes=True)
    if renderer.render_prompt(prompt) != turn.prompt_token_ids:
        raise ValueError("Inkling prompt token mismatch")

    completion = turn.completion
    parsed = renderer.parse_completion(completion.token_ids, completion.finish_reason)
    if isinstance(completion.stop_reason, str) or parsed.stop_token_id != completion.token_ids[-1]:
        raise ValueError("Inkling completion stop mismatch")
    if not parsed.content.strip() or dict(completion.message) != {"role": "assistant", "content": parsed.content}:
        raise ValueError("Inkling sampled assistant message mismatch")
    # Use the family's native typed projection. Grain must round-trip every sampled ID below.
    assistant = {"role": "assistant", "blocks": msgspec.to_builtins(parsed.message.blocks)}
    expected = assistant if "rl_replay" in data else dict(completion.message)
    if messages[-1] != expected:
        raise ValueError("Inkling row assistant message mismatch")
    messages[-1] = assistant


def verified_sft_record(rollout: Rollout, row: dict, config, tokenizer, *, seq_len: int) -> dict:
    """Return a JSONL payload only after checking unshifted Grain and RL supervision."""
    if getattr(config, "image_budget", None) is not None:
        raise ValueError("image_budget is unsupported for verified SFT replay; replay requires original image evidence")
    qwen = config.family == "qwen3"
    inkling = config.family == "inkling2_loop"
    if config.data_type != "messages" or config.family not in ("kimi_vl", THINKING_2506, "qwen3", "inkling2_loop"):
        raise ValueError("expected a supported messages replay stream")
    turns = rollout.turns
    if not turns or (len(turns) > 1 and config.family == THINKING_2506):
        raise ValueError("expected sampled turns; Thinking-2506 requires one turn")
    if row.get("sample_id") != rollout.sample_id or row.get("id", rollout.sample_id) != rollout.sample_id:
        raise ValueError("sample_id mismatch")
    allowed = {"sample_id", "id", config.messages_key, "loss_config", "rl_replay"}
    if inkling:
        allowed.add("thinking_intent")
    if row.keys() - allowed:
        raise ValueError("unsupported sample fields (tools, media or metadata)")
    data = json.loads(_canonical(row))
    messages = data.get(config.messages_key)
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing full messages")
    if inkling and config.message_mask is not None and "action" in (config.message_mask.supervise_only or ()):
        from titaninfra.recipes.action.replay import check_action_turn

        renderer = check_action_turn(rollout, data, config, tokenizer, check_turn=_check_turn)
    elif inkling:
        _check_inkling_text_turn(rollout, data, config, tokenizer)
    elif qwen:
        renderer = _check_qwen_tool_boundary(rollout, data, config, tokenizer)
    else:
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant"):
                raise ValueError("unsupported tool or environment role")
            if not isinstance(msg.get("content", ""), str) or any(
                not isinstance(b, dict) or b.get("type") not in ("text", "thinking") for b in msg.get("blocks", [])
            ):
                raise ValueError("unsupported media/tool block")
        if messages[-1]["role"] != "assistant":
            raise ValueError("missing final assistant")
        renderer = KimiVLRenderer(tokenizer)
        for turn in turns:
            _check_turn(rollout, turn, renderer, config)
        if len(turns) > 1:
            _check_chain(turns, messages, renderer)
    mask = None
    if turns[0].message_mask_json is not None:
        mask = MessageMaskConfig.model_validate_json(turns[0].message_mask_json)
        resolved = apply_message_mask(rollout, renderer, mask)
        for i, (expected, actual) in enumerate(zip(resolved.turns, turns, strict=True)):
            if expected.token_scales != actual.token_scales:
                raise ValueError(f"sampled span scales mismatch at turn {i}")

    if qwen:
        if config.message_mask != mask or config.sft_mask_mode != "manual":
            raise ValueError("Qwen3 replay requires matching manual mask")
    elif len(turns) > 1:
        offset = len(messages) - 2 * len(turns)
        for i, turn in enumerate(turns):
            user = messages[offset + 2 * i]
            if turn.query_start is None:
                if "user_query" in user:
                    raise ValueError("user_query lacks trusted boundary evidence")
                continue
            is_query = turn.query_start == i
            if "user_query" in user and user["user_query"] is not is_query:
                raise ValueError("user_query conflicts with sampled boundary")
            if not is_query:
                if "rl_replay" in data and "user_query" not in user:
                    raise ValueError("missing saved user_query evidence")
                user["user_query"] = False
        if config.sft_mask_mode != "manual":
            raise ValueError("multi-turn requires manual Grain")
        if config.message_mask is not None:
            if config.message_mask != mask:
                raise ValueError("stream message_mask conflicts with sampled mask")
        elif mask is not None:
            from titaninfra.data.sft.loss_policy import masked_messages

            scoped, _ = masked_messages(messages, mask, data.get("loss_config"))
            if "rl_replay" in data and scoped != messages:
                raise ValueError("saved history weight evidence mismatch")
            data[config.messages_key] = scoped

    sample = rollout_to_training_sample(rollout, advantage=1.0)
    if not sample.loss_mask.any():
        raise ValueError("zero effective supervision")
    weights = getattr(sample, "loss_weight", None)
    weights = (sample.loss_mask if weights is None else weights).astype("float32").tolist()
    evidence = []
    for i, turn in enumerate(turns):
        c = turn.completion
        start = len(turn.prompt_token_ids)
        end = start + len(c.token_ids)
        if sample.token_ids[start:end].tolist() != list(c.token_ids):
            raise ValueError(f"completion token mismatch at turn {i}")
        evidence.append(
            dict(
                sample_id=rollout.sample_id,
                rollout_id=c.rollout_id,
                request_id=c.request_id,
                turn_index=i,
                policy_version=c.policy_version,
                provenance=c.provenance.value,
                tokenizer_version=c.tokenizer_version,
                finish_reason=c.finish_reason,
                stop_reason=c.stop_reason,
                prompt_token_ids=list(turn.prompt_token_ids),
                completion_token_ids=list(c.token_ids),
                message_mask=json.loads(turn.message_mask_json) if turn.message_mask_json else None,
                loss_weights=weights[start:end],
            )
        )
        if turn.query_start is not None:
            evidence[-1]["query_start"] = turn.query_start
        if len(turns) > 1:
            evidence[-1].update(
                prompt_prefix_len=turn.prompt_prefix_len, bridge_action=turn.bridge_action.value if i else None
            )
    if "rl_replay" in data and _canonical(data["rl_replay"]) != _canonical(evidence):
        raise ValueError("RL replay evidence mismatch")
    data["rl_replay"] = evidence
    (outcome,) = process_window([RawRow("rl", 0, data)], config, tokenizer, seq_len=seq_len, epoch=0, start_ordinal=0)
    if outcome.reason:
        raise ValueError(f"Grain rejected: {outcome.reason}")
    from titaninfra.data.packer import MMDoc

    document = outcome.document.tokens if isinstance(outcome.document, MMDoc) else outcome.document
    if len(document) != len(sample.token_ids):
        raise ValueError("token length mismatch")
    for i, token in enumerate(document):
        if token[0] != sample.token_ids[i]:
            raise ValueError(f"token mismatch at {i}")
        if token[1] != (token[0] if sample.loss_mask[i] else -100):
            raise ValueError(f"label mismatch at {i}")
        scale = token[2] if len(token) == 3 else float(token[1] != -100)
        if not math.isfinite(weights[i]) or scale != weights[i]:
            raise ValueError(f"weight mismatch at {i}")
    return data
