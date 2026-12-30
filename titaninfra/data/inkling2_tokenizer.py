from dataclasses import dataclass

from torchtitan.components.tokenizer import HuggingFaceTokenizer

from titaninfra.data.inkling2_base import EOS, uses_base_sft_template


class Inkling2Tokenizer(HuggingFaceTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        pass

    def set_chat_template(self, template: str) -> None:
        if self.eos_id == EOS and template:
            raise ValueError("Mini Base does not accept a Chat template")
        self._chat_template = template

    def apply_chat_template(self, messages, **kwargs) -> str:
        if self.eos_id == EOS:
            raise ValueError("Mini Base has no chat template. Use the explicit SFT message recipe.")
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(conversations=[list(messages)], chat_template=self._chat_template, **kwargs)
        return rendered[0]


def validate_mini_tokenizer(tokenizer, *, override=None):
    if uses_base_sft_template(tokenizer):
        if override is not None:
            raise ValueError("Mini Base SFT forbids a vocabulary override")
    elif tokenizer.bos_token_id is not None or tokenizer.eos_token_id != 200006 or tokenizer.pad_token_id != 199999:
        raise ValueError("unexpected Inkling Mini special tokens")
    vocab = tokenizer.get_vocab()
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


class MiniInterleavedText(MiniText):
    """Expose Mini's image markers while keeping the plain text processor identity stable."""

    bos_id = None

    @property
    def eos_id(self) -> int:
        return self.eos

    @property
    def backend_tokenizer(self):
        # Grain looks up the three vision IDs directly on each document.
        return self.encoder

    def get_vocab(self) -> dict[str, int]:
        return self.encoder.get_vocab()
