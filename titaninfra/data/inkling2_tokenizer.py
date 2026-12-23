from dataclasses import dataclass

from torchtitan.components.tokenizer import HuggingFaceTokenizer


class Inkling2Tokenizer(HuggingFaceTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        pass

    def set_chat_template(self, template: str) -> None:
        self._chat_template = template

    def apply_chat_template(self, messages, **kwargs) -> str:
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(conversations=[list(messages)], chat_template=self._chat_template, **kwargs)
        return rendered[0]


def validate_mini_tokenizer(tokenizer, *, override=None):
    vocab = tokenizer.get_vocab()
    if tokenizer.bos_token_id is not None or tokenizer.eos_token_id != 200006 or tokenizer.pad_token_id != 199999:
        raise ValueError("unexpected Inkling Mini special tokens")
    size = override["size"] if override else 200058
    if size < 200058 or len(tokenizer) != size or set(vocab.values()) != set(range(size)):
        raise ValueError("invalid Inkling Mini tokenizer IDs")
    if vocab.get("<|unused_200054|>") != 200054:
        raise ValueError("invalid Inkling Mini image placeholder")


class MiniText:
    def __init__(self, path):
        native = Inkling2Tokenizer.Config().build(tokenizer_path=path)
        self.encoder = native.tokenizer
        self.eos = native.eos_id
        if native.bos_id is not None or self.eos != 200006:
            raise ValueError("unexpected Mini special tokens")

    def encode(self, text, *, add_bos, add_eos):
        # Mini has no BOS; match the native tokenizer's optional-marker semantics.
        ids = self.encoder.encode(text, add_special_tokens=False).ids
        return ids + [self.eos] if add_eos else ids
