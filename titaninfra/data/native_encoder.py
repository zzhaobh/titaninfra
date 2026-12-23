"""Native Message inference and action alignment checks. No chat-template fallback."""

import base64
from dataclasses import dataclass, replace

import msgspec

from titaninfra.data.schema import Message
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.renderer import parse_completion, render_prompt
from titaninfra.data.sft.types import ParsedCompletion, RenderedPrompt
from titaninfra.recipes.action.assets import read_override
from titaninfra.recipes.action.protocol import PROTOCOLS, action_enabled, check_action_tokens


@dataclass(frozen=True)
class MessageResult:
    prompt: RenderedPrompt
    token_ids: tuple[int, ...]
    parsed: ParsedCompletion


def _messages(messages):
    return [msgspec.to_builtins(m) if isinstance(m, Message) else dict(m) for m in messages]


def image_options(family, budget, prompt_limit):
    """Resolve optional image limits only for families with a verified sizing adapter."""
    if budget is None and prompt_limit is None:
        return None, None
    if family != "inkling2_loop" or budget is None:
        raise ValueError("image budgeting requires an Inkling-2 image budget and a prompt limit")
    if type(prompt_limit) is not int or prompt_limit < 1:
        raise ValueError("image_prompt_tokens must be a positive integer after reserving the response")
    from titaninfra.data.multimodal.image_budget import ImageBudgetConfig
    from titaninfra.data.multimodal.inkling2_image_budget import Inkling2ImageBudgetConfig

    if isinstance(budget, ImageBudgetConfig):
        budget = budget.model_dump()
    return Inkling2ImageBudgetConfig.model_validate(budget), prompt_limit


def _normalized_sample(sample, family):
    messages = sample["messages"]
    if any(isinstance(m.get("content"), list) for m in messages):
        from titaninfra.data.sft.message_converter import to_ir_messages

        messages = to_ir_messages(messages, family=family)
        sample = {**sample, "messages": messages}
    return sample


def _budgeted_sample(sample, tokenizer, family, history, budget, limit):
    from titaninfra.data.multimodal.image_processor import sft_images_of
    from titaninfra.data.multimodal.inkling2_image_budget import budget_image_bytes
    from titaninfra.rl.vision import SPECS

    def measure(decoded):
        return len(render_prompt(
            sample, tokenizer, family, history=history, decoded_images=decoded, reserved_image_id=SPECS[family].token
        ).token_ids)

    visible = sample
    if history is not None or sample.get("history_policy") is not None:
        from titaninfra.data.schema import ImageBlock
        from titaninfra.data.sft.normalize import from_sft_sample

        # Only media preparation uses this projection. Render the original
        # conversation with the same history selection for the actual tokens.
        view = from_sft_sample(sample, history=history)
        visible = {"messages": [
            {"role": message.role, "blocks": [
                {"type": "image", "source": b.source} for b in message.blocks if isinstance(b, ImageBlock)
            ]}
            for message in view.messages
        ]}
    media, plan = budget_image_bytes(
        sft_images_of(visible, strict=True), budget, token_limit=limit, measure_tokens=measure
    )
    if plan is None:
        return visible, None
    messages = []
    ordered = iter(media)
    for message in visible["messages"]:
        if message.get("blocks"):
            blocks = []
            for block in message["blocks"]:
                if isinstance(block, dict) and block.get("type") == "image":
                    source = {"type": "base64", "data": base64.b64encode(next(ordered)).decode("ascii")}
                    block = {**block, "source": source}
                blocks.append(block)
            message = {**message, "blocks": blocks}
        messages.append(message)
    if next(ordered, None) is not None:
        raise ValueError("image budget left unbound views")
    return {**visible, "messages": messages}, plan


def render_native_prompt(sample, tokenizer, family, history=None, *, image_budget=None, image_prompt_tokens=None):
    """The common inference boundary for the RL renderer and standalone exports."""
    sample = _normalized_sample(sample, family)
    policy, limit = image_options(family, image_budget, image_prompt_tokens)
    plan = None
    media_sample = sample
    if policy is not None:
        media_sample, plan = _budgeted_sample(sample, tokenizer, family, history, policy, limit)
    messages = media_sample["messages"]
    if family == "inkling2_loop":
        from titaninfra.rl.vision import SPECS, placeholder_ranges, prepare_images

        decoded = []
        images = prepare_images(messages, family, decoded=decoded)
        prompt = render_prompt(
            sample, tokenizer, family, history=history, decoded_images=decoded, reserved_image_id=SPECS[family].token
        )
        if limit is not None and len(prompt.token_ids) > limit:
            raise ValueError("native prompt exceeds reserved input budget")
        if plan is not None:
            if tuple(image.grid_thw for image in images) != tuple(d.grid_thw for d in plan.decisions):
                raise ValueError("image budget and actual native patch grids disagree")
            audit = {**plan.audit(), "image_sha256": [image.digest for image in images]}
            receipt = replace(prompt.receipt, options={**prompt.receipt.options, "image_budget": audit})
            prompt = replace(prompt, receipt=receipt)
        if images:
            placeholder_ranges(prompt.token_ids, images)
            return replace(prompt, multimodal=images)
        return prompt
    if any(
        (isinstance(block, dict) and block.get("type") == "image")
        for message in messages for block in message.get("blocks") or ()
    ):
        raise ValueError(f"{family} does not support images in the action recipe")
    return render_prompt(sample, tokenizer, family, history=history)


class MessageEncoder:
    """Share the RL renderer and the native SFT encoders for token-level validation."""

    def __init__(self, tokenizer, *, family, reasoning_effort=None, image_budget=None, image_prompt_tokens=None):
        if family not in PROTOCOLS or (reasoning_effort is not None and family != "inkling2_loop"):
            raise ValueError("unsupported action family or reasoning effort")
        self.family = family
        self.tokenizer = tokenizer
        self.reasoning_effort = reasoning_effort
        self.image_budget, self.image_prompt_tokens = image_options(family, image_budget, image_prompt_tokens)

    @classmethod
    def from_pretrained(cls, path, *, family=None, reasoning_effort=None, image_budget=None, image_prompt_tokens=None):
        from transformers import AutoTokenizer

        plan = read_override(path, family)
        if family is None and plan:
            family = plan["family"]
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if action_enabled(tokenizer) and not (plan and plan["action"]):
            raise ValueError("missing action recipe manifest")
        if plan:
            vocab = tokenizer.get_vocab()
            if len(tokenizer) != plan["size"] or any(vocab.get(k) != v for k, v in plan["ids"].items()):
                raise ValueError("tokenizer does not match vocabulary override")
            if plan["action"]:
                check_action_tokens(tokenizer, family)
        return cls(
            tokenizer, family=family, reasoning_effort=reasoning_effort,
            image_budget=image_budget, image_prompt_tokens=image_prompt_tokens,
        )

    def _sample(self, messages):
        sample = {"messages": _messages(messages)}
        if self.reasoning_effort is not None:
            sample["thinking_intent"] = {"effort": self.reasoning_effort}
        return sample

    def render(self, messages) -> RenderedPrompt:
        return render_native_prompt(
            self._sample(messages), self.tokenizer, self.family,
            image_budget=self.image_budget, image_prompt_tokens=self.image_prompt_tokens,
        )

    def _prompt_sample(self, messages):
        sample = _normalized_sample(self._sample(messages), self.family)
        if self.image_budget is not None:
            sample, _ = _budgeted_sample(
                sample, self.tokenizer, self.family, None, self.image_budget, self.image_prompt_tokens
            )
        return sample

    def encode_messages(self, messages, *, add_generation_prompt=True):
        """Return native token IDs for a prompt or a complete assistant example."""
        messages = _messages(messages)
        if add_generation_prompt or (messages and messages[-1]["role"] == "user"):
            prompt = self.render(messages)
            if not add_generation_prompt and prompt.receipt.generation_trailer:
                if not prompt.token_spans or not prompt.token_spans[-1].is_generation:
                    raise ValueError("missing native generation boundary")
                return list(prompt.token_ids[:prompt.token_spans[-1].start])
            return list(prompt.token_ids)
        from titaninfra.rl.vision import prepare_images

        if self.image_budget is not None:
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError("budgeted complete messages require a final assistant response")
            sample = self._prompt_sample(messages[:-1])
            sample = {**sample, "messages": [*sample["messages"], messages[-1]]}
        else:
            sample = self._sample(messages)
        decoded = []
        if self.family == "inkling2_loop":
            prepare_images(sample["messages"], self.family, decoded=decoded)
        result = tokenize_sample(sample, self.tokenizer, self.family, decoded_images=decoded or None)
        return list(result.input_ids)

    def apply_chat_template(self, conversation, *, tokenize=True, add_generation_prompt=False, return_dict=False):
        """Compatibility adapter for a single conversation. No template evaluation."""
        ids = self.encode_messages(conversation, add_generation_prompt=add_generation_prompt)
        if not tokenize:
            if return_dict:
                raise ValueError("return_dict requires tokenize=True")
            return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)} if return_dict else ids

    def decode_completion(self, token_ids, *, finish_reason) -> ParsedCompletion:
        ids = tuple(token_ids)
        result = parse_completion(ids, tokenizer=self.tokenizer, family=self.family, finish_reason=finish_reason)
        if finish_reason == "stop" and (not ids or result.stop_token_id != ids[-1]):
            raise ValueError("missing sampled stop token")
        return result

    decode = decode_completion

    def verify_action(self, messages, token_ids, *, finish_reason) -> MessageResult:
        """Rebuild a completed action once and locate the first ID or label mismatch."""
        from titaninfra.recipes.action.validation import verify_action

        return verify_action(self, _messages(messages), token_ids, finish_reason=finish_reason)
