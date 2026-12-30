"""Local Moonshot tokenizer factories for Kimi-VL Grain workers."""

import inspect
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

_CODE = "tokenization_moonshot.py"
# The Kimi-VL-A3B-Instruct Python implementation audited with the local fixture.
_CODE_SHA256 = "0ae85e29c37689fefe41b8bfdb7aebd9a0152defedbf37fae0f8413000512029"
_REQUIRED = ("tiktoken.model", _CODE, "tokenizer_config.json")
_OPTIONAL = ("chat_template.jinja", "special_tokens_map.json", "added_tokens.json")


def kimi_tokenizer_files(path: str | Path) -> tuple[str, ...]:
    """Return the ordered assets fingerprinted by Grain before and after loading."""
    root = Path(path).resolve()
    for name in _REQUIRED:
        if not (root / name).is_file():
            raise ValueError(f"missing Kimi tokenizer asset {name}")
    # Native text would otherwise take the fast path, bypassing Moonshot.
    if any((root / name).exists() for name in ("tokenizer.json", "vocab.json", "vocab.txt")):
        raise ValueError("conflicting native tokenizer assets for Kimi-VL")
    config = json.loads((root / "tokenizer_config.json").read_bytes())
    if (
        config.get("tokenizer_class") != "TikTokenTokenizer"
        or config.get("auto_map", {}).get("AutoTokenizer") != ["tokenization_moonshot.TikTokenTokenizer", None]
        or sha256((root / _CODE).read_bytes()).hexdigest() != _CODE_SHA256
    ):
        raise ValueError("expected audited local Kimi-VL tokenizer implementation")
    return tuple(str(root / name) for name in (*_REQUIRED, *_OPTIONAL) if (root / name).is_file())


@dataclass(frozen=True, slots=True)
class KimiProcessor:
    """Serialize only the local path and mode. Reopen and verify in each worker."""

    path: str
    messages: bool

    def __call__(self):
        root = Path(self.path).resolve()
        kimi_tokenizer_files(root)
        if self.messages:
            from titaninfra.data.sft_utils import load_tokenizer

            processor = hf = load_tokenizer(
                str(root), local_files_only=True, trust_remote_code=True, padding_side="right"
            )
        else:
            from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

            processor = AutoFallbackTokenizer(tokenizer_path=str(root))
            hf = processor.tokenizer._tokenizer
            if (processor.bos_id, processor.eos_id) != (163584, 163585):
                raise ValueError("unexpected Kimi-VL text boundaries")
        # Two reserved IDs beyond the model vocabulary must never enlarge the
        # output head. Grain checks the actual inputs and labels against 163840.
        if (
            type(hf).__name__ != "TikTokenTokenizer"
            or sha256(Path(inspect.getfile(type(hf))).read_bytes()).hexdigest() != _CODE_SHA256
            or (hf.bos_token_id, hf.eos_token_id, hf.pad_token_id, hf.unk_token_id) != (163584, 163585, 163838, 163839)
            or hf.encode("<|im_end|>", add_special_tokens=False) != [163586]
            or hf.encode("<|media_pad|>", add_special_tokens=False) != [163605]
        ):
            raise ValueError("unexpected Kimi-VL tokenizer or special IDs")
        return processor
