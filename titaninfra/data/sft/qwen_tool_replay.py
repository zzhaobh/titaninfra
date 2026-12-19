"""Check a single Qwen3 exchange against independently encoded native SFT tokens."""

import json
import struct

from titaninfra.data.schema import ToolUseBlock
from titaninfra.data.sft.renderer import parse_completion, render_prompt


def _same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def exchange(messages, *, project=False):
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("expected one ordered Qwen3 tool exchange")
    roles = [m.get("role") for m in messages]
    if roles == ["user", "assistant", "tool", "user", "assistant"]:
        obs = messages[3]
        if project and "user_query" not in obs:
            obs["user_query"] = False
        if (
            obs != {"role": "user", "content": "Observation:", "user_query": False}
            or obs.get("user_query") is not False
        ):
            raise ValueError("invalid tool observation or missing user_query boundary")
    elif roles != ["user", "assistant", "tool", "assistant"]:
        raise ValueError("expected one ordered Qwen3 tool exchange")
    calls, results = messages[1].get("blocks"), messages[2].get("blocks")
    if not all(isinstance(v, list) and len(v) == 1 and isinstance(v[0], dict) for v in (calls, results)):
        raise ValueError("expected one tool call and receipt")
    call, receipt = calls[0], results[0]
    ref = call.get("id")
    if (
        not isinstance(ref, str)
        or not ref.strip()
        or call.get("type") != "tool_use"
        or messages[2].get("tool_call_id") != ref
        or receipt.get("tool_use_id") != ref
        or receipt.get("type") != "tool_result"
        or not isinstance(receipt.get("text"), str)
        or not receipt["text"].strip()
    ):
        raise ValueError("invalid tool receipt")
    return messages[0], messages[1], messages[2], messages[-1]


def replay_document(sample, config, tokenizer, document):
    mask = config.message_mask
    if (
        mask is None
        or config.sft_mask_mode != "manual"
        or config.history_policy
        or config.resolution_policy
        or config.thinking_scale is not None
        or config.thinking_mode is not None
        or config.max_turns
        or set(sample) - {"id", "sample_id", config.messages_key, "rl_replay"}
        or set(mask.type_overrides) - {"tool_use"}
    ):
        raise ValueError("unsupported Qwen3 tool replay configuration")
    messages = sample[config.messages_key]
    evidence = sample["rl_replay"]
    if not isinstance(evidence, list) or len(evidence) != 2 or not all(isinstance(e, dict) for e in evidence):
        raise ValueError("expected two Qwen3 turns")
    user, action, tool, answer = exchange(messages)
    if (
        set(user) != {"role", "content"}
        or set(action) != {"role", "blocks"}
        or set(tool) != {"role", "tool_call_id", "blocks"}
        or set(answer) not in ({"role", "content"}, {"role", "blocks"})
        or len(tool["blocks"]) != 1
    ):
        raise ValueError("unsupported tool messages")
    receipt = tool["blocks"][0]
    if set(receipt) - {"type", "tool_use_id", "text", "is_error"} or receipt.get("is_error", False) is not False:
        raise ValueError("unsupported tool result")
    if "blocks" in answer and (
        [b["type"] for b in answer["blocks"]] != ["thinking", "text"]
        or any(set(b) != {"type", "text"} for b in answer["blocks"])
    ):
        raise ValueError("unsupported final answer")
    first, last = evidence
    if (
        first.get("request_id") == last.get("request_id")
        or not sample.get("sample_id")
        or sample.get("id", sample["sample_id"]) != sample["sample_id"]
    ):
        raise ValueError("invalid replay identity")
    prompts = [
        list(render_prompt({"messages": messages[:i]}, tokenizer, family="qwen3").token_ids)
        for i in (1, len(messages) - 1)
    ]
    # Keep the separator in the next prompt. The trailing separator has no sampled position.
    tokens = [(x[0], x[1], x[2] if len(x) == 3 else float(x[1] != -100)) for x in document]
    ids = [x[0] for x in tokens]
    newline = tokenizer.encode("\n", add_special_tokens=False)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    split = ids.index(stop, len(prompts[0])) + 1
    end = len(prompts[1])
    if (
        ids[:end] != prompts[1]
        or ids[: len(prompts[0])] != prompts[0]
        or ids[split : split + 1] != newline
        or ids[-1:] != newline
        or split >= end
    ):
        raise ValueError("inconsistent ChatML boundaries")
    tokens[split] = (ids[split], -100, 0.0)
    tokens.pop()
    if "content" in answer:
        envelope = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
        if ids[end : end + len(envelope)] != envelope:
            raise ValueError("missing empty envelope")
        del tokens[end : end + len(envelope)]
    for i, (e, prompt, limit) in enumerate(zip(evidence, prompts, (split, len(tokens)), strict=True)):
        target = tokens[len(prompt) : limit]
        completion = [x[0] for x in target]
        if not completion or completion[-1] != stop:
            raise ValueError("missing sampled stop")
        parsed = parse_completion(completion, finish_reason="stop", tokenizer=tokenizer, family="qwen3")
        if i == 0:
            blocks = parsed.message.blocks
            if len(blocks) != 1 or not isinstance(blocks[0], ToolUseBlock):
                raise ValueError("invalid tool action")
            call = blocks[0]
            if not _same(action["blocks"], [dict(type="tool_use", id=call.id, name=call.name, input=call.input)]):
                raise ValueError("tool action mismatch")
        elif not parsed.content or any(isinstance(b, ToolUseBlock) for b in parsed.message.blocks):
            raise ValueError("invalid final answer")
        expected = dict(
            sample_id=sample["sample_id"],
            turn_index=i,
            policy_version=first.get("policy_version"),
            provenance="behavior",
            finish_reason="stop",
            stop_reason=stop,
            prompt_token_ids=prompt,
            completion_token_ids=completion,
            message_mask=mask.model_dump(mode="json"),
            loss_weights=[struct.unpack("f", struct.pack("f", x[2]))[0] for x in target],
            query_start=0,
            prompt_prefix_len=split if i else None,
            bridge_action="extend" if i else None,
        )
        if (
            type(e.get("policy_version")) is not int
            or e["policy_version"] < 0
            or not e.get("request_id")
            or not _same({k: e.get(k) for k in expected}, expected)
            or not expected.keys() <= e.keys()
        ):
            raise ValueError("inconsistent Qwen3 replay evidence")
    return tokens
