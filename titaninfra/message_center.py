"""Native post-training token API with a vLLM transport."""

from titaninfra.data.native_encoder import MessageEncoder, MessageResult, _messages


class MessageCenter(MessageEncoder):
    """Expose the same local codec and RL token client for live validation."""

    def __init__(self, tokenizer, *, family, reasoning_effort=None, image_budget=None, image_prompt_tokens=None):
        from titaninfra.rl.environments.renderer import FamilyMessageRenderer

        options = dict(
            reasoning_effort=reasoning_effort, image_budget=image_budget, image_prompt_tokens=image_prompt_tokens
        )
        super().__init__(tokenizer, family=family, **options)
        self.renderer = FamilyMessageRenderer(tokenizer, family, **options)

    async def generate(self, messages, *, config, request_id, verify_action=False, transport=None) -> MessageResult:
        """Send native token IDs and ordered image evidence to the vLLM token endpoint."""
        from titaninfra.rl.backends.vllm.client import VLLMGenerateClient

        messages = _messages(messages)
        encoder = self
        if self.image_budget is not None and config.max_model_len:
            limit = min(self.image_prompt_tokens, config.max_model_len - config.max_tokens)
            if limit != self.image_prompt_tokens:
                encoder = MessageEncoder(
                    self.tokenizer, family=self.family, reasoning_effort=self.reasoning_effort,
                    image_budget=self.image_budget, image_prompt_tokens=limit,
                )
        prompt = encoder.render(messages)
        stops = prompt.stop_policy.stop_token_ids
        if config.stop_token_ids and tuple(config.stop_token_ids) != stops:
            raise ValueError("generation stops conflict with native Message policy")
        if config.max_model_len and len(prompt.token_ids) + config.max_tokens > config.max_model_len:
            raise ValueError("prompt and response exceed the model context")
        client = VLLMGenerateClient(
            config.model_copy(update={"stop_token_ids": stops}),
            transport=transport,
            parse_completion=self.renderer.parse_completion,
        )
        result = await client.generate(request_id, prompt.token_ids, images=prompt.multimodal or ())
        if verify_action:
            verified = encoder.verify_action(messages, result.token_ids, finish_reason=result.finish_reason)
            if verified.prompt.token_ids != prompt.token_ids or verified.prompt.multimodal != prompt.multimodal:
                raise ValueError("message or image evidence changed while the request was in flight")
            return verified
        parsed = self.decode(result.token_ids, finish_reason=result.finish_reason)
        return MessageResult(prompt, tuple(result.token_ids), parsed)
