"""Native Grain processor factories for offline preparation and training."""

from dataclasses import dataclass
from pathlib import Path


class Text:
    def __init__(self, hf):
        self.encoder = hf.backend_tokenizer
        self.bos = hf.bos_token_id
        self.eos = hf.eos_token_id

    def encode(self, text, *, add_bos, add_eos):
        if (add_bos and self.bos is None) or (add_eos and self.eos is None):
            raise ValueError("requested missing BOS/EOS")
        return (
            ([self.bos] if add_bos else [])
            + self.encoder.encode(text, add_special_tokens=False).ids
            + ([self.eos] if add_eos else [])
        )


class _Qwen3EosOnly(Text):
    def encode(self, text, *, add_bos, add_eos):
        return super().encode(text, add_bos=False, add_eos=add_eos)


# processor_key includes the class source in saved cursors. Keep cache
# eligibility outside it and require each concrete subclass to opt in.
Text._grain_deterministic = True
_Qwen3EosOnly._grain_deterministic = True


class _QwenInterleavedText(Text):
    """Expose document markers and vocabulary for the shared interleaved reader."""

    @property
    def bos_id(self):
        return self.bos

    @property
    def eos_id(self):
        return self.eos

    @property
    def backend_tokenizer(self):
        return self.encoder

    def get_vocab(self):
        return self.encoder.get_vocab()

    def encode(self, text, *, add_bos, add_eos):
        return super().encode(text, add_bos=add_bos and self.bos is not None, add_eos=add_eos)


@dataclass(frozen=True)
class Processor:
    path: str
    messages: bool
    family: str = "qwen3"
    add_bos_eos: bool = True

    def __call__(self):
        hf = self._tokenizer()
        if self.messages:
            return hf
        if self.add_bos_eos and hf.bos_token_id is None:
            return _Qwen3EosOnly(hf)
        return Text(hf)

    def interleaved(self):
        return _QwenInterleavedText(self._tokenizer())

    def _tokenizer(self):
        from transformers import PreTrainedTokenizerFast

        hf = PreTrainedTokenizerFast.from_pretrained(self.path, local_files_only=True)
        if not self.messages and self.add_bos_eos:
            for name, token in (("BOS", hf.bos_token_id), ("EOS", hf.eos_token_id)):
                if token is None:
                    if name == "BOS" and self.family in ("qwen3", "qwen2_5", "qwen3_5") and hf.bos_token is None:
                        continue
                    raise ValueError("requested missing BOS/EOS")
                if (
                    type(token) is not int
                    or not 0 <= token < len(hf)
                    or hf.backend_tokenizer.id_to_token(token) is None
                ):
                    raise ValueError(f"invalid tokenizer {name} ID")
        return hf


def bind_bundle(stream):
    if stream.remote is not None:
        return stream
    from titaninfra.data.grain_bundle import read_manifest
    from titaninfra.data.grain_records import bundle_root

    root = bundle_root(stream.local)
    if root is None:
        return stream
    manifest = read_manifest(root)
    identity = {key: manifest[key] for key in ("stream_id", "split")}
    if any(getattr(stream, key) not in (None, value) for key, value in identity.items()):
        raise ValueError("format, split or stream_id conflicts with bundle")
    return stream.model_copy(update={**identity, "local": str(root)})


def tokenizer_assets(inputs, path: Path):
    if inputs.vision == "kimi_vl":
        from titaninfra.data.grain_kimi_tokenizer import KimiProcessor, kimi_tokenizer_files

        files = kimi_tokenizer_files(path)
        tokenizer = KimiProcessor(str(path), True)()
    else:
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if not (path / name).is_file():
                raise ValueError(f"missing tokenizer asset {name}")
        files = tuple(
            str(path / name)
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab_override.json",
            )
            if (path / name).is_file()
        )
        tokenizer = Processor(str(path), True)()
    return files, tokenizer


def processor_for(stream, inputs, path):
    if inputs.vision == "kimi_vl":
        from titaninfra.data.grain_kimi_tokenizer import KimiProcessor

        return KimiProcessor(str(path), stream.data_type == "messages")
    if inputs.vision == "loop" and stream.data_type == "text":
        from functools import partial

        from titaninfra.data.inkling2_tokenizer import MiniInterleavedText, MiniText

        return partial(MiniInterleavedText if stream.resolution_policy is not None else MiniText, str(path))
    factory = Processor(str(path), stream.data_type == "messages", inputs.family, stream.add_bos_eos)
    if inputs.vision == "qwen3_5" and stream.data_type == "text" and stream.resolution_policy is not None:
        return factory.interleaved
    return factory
