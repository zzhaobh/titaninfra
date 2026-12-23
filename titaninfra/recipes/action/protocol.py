"""Model-specific action delimiters, weight names and tokenizer contract."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionProtocol:
    opening: str
    closing: str
    embedding_key: str
    native_end: str = ""
    head_key: str = "lm_head.weight"

    @property
    def special_tokens(self):
        return tuple(token for token in (self.opening, self.closing) if token)


PROTOCOLS = {
    "inkling2_loop": ActionProtocol(
        "<|content_action|>", "", "model.language_model.embed_tokens.weight", native_end="<|end_message|>"
    ),
    "qwen3": ActionProtocol("<action>", "</action>", "model.embed_tokens.weight"),
}


def action_enabled(tokenizer):
    return getattr(tokenizer, "init_kwargs", {}).get("message_recipe") == "action/v1"


def check_action_tokens(tokenizer, family):
    """Never silently tokenize a missing delimiter as several ordinary pieces."""
    if family not in PROTOCOLS or not action_enabled(tokenizer):
        raise ValueError(f"{family} requires the action special token recipe")
    added = tokenizer.get_added_vocab()
    decoder = tokenizer.added_tokens_decoder
    for token in PROTOCOLS[family].special_tokens:
        idx = added.get(token)
        if idx is None or not decoder[idx].special or list(tokenizer.encode(token, add_special_tokens=False)) != [idx]:
            raise ValueError(f"{family} requires registered action special token {token!r}")
        if family == "inkling2_loop" and idx in (
            199999,
            200000,
            200001,
            200002,
            200003,
            200004,
            200005,
            200006,
            200008,
            200010,
            200054,
        ):
            raise ValueError("action token conflicts with the native Inkling protocol")
