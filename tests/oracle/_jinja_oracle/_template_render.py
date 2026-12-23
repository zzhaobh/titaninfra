"""Jinja chat-template rendering that preserves explicit ``content=None`` values.

Transformers 5.25 ``PreTrainedTokenizerBase.apply_chat_template`` runs
``_normalize_chat_messages``, which drops every key whose value is ``None``
before calling ``render_jinja_template``. Templates such as DeepSeek-V3's
branch explicitly on ``message['content'] is none`` for tool-call turns and
fail with ``UndefinedError`` once the key is dropped.

``render_jinja_template`` itself does NOT drop ``None`` values (it only runs
``_plain_template_data``, which preserves ``None``). This helper calls
``render_jinja_template`` directly with the same special-token and caller
keyword arguments that ``apply_chat_template(tokenize=False, ...)`` passes,
so ``content=None`` reaches the Jinja template as real ``None`` unchanged.
"""

from __future__ import annotations


def apply_chat_template_preserving_none(
    tokenizer,
    conversation,
    *,
    tokenize: bool = False,
    add_generation_prompt: bool = False,
    tools=None,
    documents=None,
    chat_template: str | None = None,
    **kwargs,
):
    from transformers.utils.chat_template_utils import render_jinja_template

    messages = [dict(m) for m in conversation]
    if not any(value is None for m in messages for value in m.values()):
        return tokenizer.apply_chat_template(
            conversation,
            tools=tools,
            documents=documents,
            chat_template=chat_template,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
    if chat_template is None:
        chat_template = tokenizer.chat_template
    template_kwargs = {**getattr(tokenizer, "special_tokens_map", {}), **kwargs}
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        documents=documents,
        chat_template=chat_template,
        return_assistant_tokens_mask=False,
        continue_final_message=False,
        add_generation_prompt=add_generation_prompt,
        **template_kwargs,
    )
    text = rendered[0]
    if tokenize:
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    return text
