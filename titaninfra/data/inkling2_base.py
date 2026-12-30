"""Mini Base's explicit single-image SFT format. The pretrained assets have no default conversation template."""

import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from titaninfra.data.schema import ImageBlock, InvalidSampleError, TextBlock, ThinkingBlock
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass
from titaninfra.data.sft.types import NormalizedSample
from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

RECIPE = "inkling2-base/geometry3k-shared-v3"
# Mini Base b733a3f3 uses the same control tokens for SFT and serving. The
# serving tokenizer carries the original v1 marker even for shared-v3 targets.
PROFILE = "inkling2-base/geometry3k-v1"
FLOAT_CONFIG = "8e25f5be305e9b4c8a0c8b980b103e8881e740b688fb02834362cc0e4afb4e99"
RAW_TOKENIZER_CONFIG = "6be7fc24fd1262ca149adc1fa8d7c1e34f91c5d74e62ee91d9ce6b56c985c193"
ASSETS = {
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "03e4597a2fa06315e713282e5eb2358b98d9886bc0fff35954d44a09293b26b7",
    "special_tokens_map.json": "f3e540f4a2dae8fbeb0ea58508da86dea29eca0390071e9ef07e5af27b31029e",
    "generation_config.json": "6068fba873353838de0c45c625c0d97709425088f6e23cb29f960c599039710d",
    "processor_config.json": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
}
TIKTOKEN = "tiktoken/tokenizer.model"
TOKENIZER_MODEL = "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"
_TOKENIZER_CONFIG = "tokenizer_config.json"
PAD = 199998
EOS = 199999
_USER, _MODEL, _TEXT, _IMAGE, _THINKING, _END, _PATCH = 200000, 200001, 200004, 200005, 200008, 200010, 200054
SPECIAL = {
    PAD: "<|unused|>",
    EOS: "<|endoftext|>",
    _USER: "<|message_user|>",
    _MODEL: "<|message_model|>",
    _TEXT: "<|content_text|>",
    _IMAGE: "<|content_image|>",
    200006: "<|content_model_end_sampling|>",
    _THINKING: "<|content_thinking|>",
    _END: "<|end_message|>",
    _PATCH: "<|unused_200054|>",
}


def _check_base_profile_files(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a regular Mini Base asset directory: {root}")
    for name in (
        "chat_template.jinja",
        "chat_templates",
        "added_tokens.json",
        "vocab_override.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
    ):
        if (root / name).exists() or (root / name).is_symlink():
            raise ValueError(f"Unexpected Mini Base tokenizer asset: {name}")
    for name, expected in ASSETS.items():
        if name != _TOKENIZER_CONFIG:
            read_checkpoint_hash(root / name, expected_sha256=expected)


def finalize_base_sft_export(path: Path, *, tokenizer_path: str | Path | None) -> None:
    """Bind an unpublished HF copy of the floating Base to the serving profile.

    Only the explicit SFT recipe opts in. A plain HF conversion may have no
    tokenizer or copy the same tokenizer it loaded, including Chat.
    """
    if not tokenizer_path:
        return
    profile = Path(tokenizer_path)
    active = profile / _TOKENIZER_CONFIG
    target = path / _TOKENIZER_CONFIG
    data = active.read_bytes() if active.is_file() else b""
    training = json.loads(data) if data else {}
    if not isinstance(training, dict) or training.get("message_recipe") != RECIPE:
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == RAW_TOKENIZER_CONFIG:
            if hashlib.sha256(data).hexdigest() != RAW_TOKENIZER_CONFIG:
                raise ValueError(
                    f"Mini Base SFT requires the matching tokenizer profile with message_recipe={RECIPE!r}"
                )
        return

    _check_base_profile_files(path)
    _check_base_profile_files(profile)
    read_checkpoint_hash(path / "config.json", expected_sha256=FLOAT_CONFIG)
    if (path / TIKTOKEN).parent.is_symlink():
        raise ValueError("Unexpected symlink in Mini Base tiktoken assets")
    read_checkpoint_hash(path / TIKTOKEN, expected_sha256=TOKENIZER_MODEL)
    raw = BytesIO()
    read_checkpoint_hash(target, expected_sha256=RAW_TOKENIZER_CONFIG, sink=raw)
    tokenizer = json.loads(raw.getvalue())
    training_config = dict(tokenizer, message_recipe=RECIPE)
    if training != training_config:
        raise ValueError("Mini Base SFT must preserve every tokenizer field except message_recipe")
    read_checkpoint_hash(active, expected_sha256=hashlib.sha256(data).hexdigest())

    # Publish only after verifying the exact byte layout consumed by the loader.
    tokenizer["message_recipe"] = PROFILE
    encoded = (json.dumps(tokenizer, indent=2, ensure_ascii=False) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != ASSETS[_TOKENIZER_CONFIG]:
        raise ValueError("Mini Base serving tokenizer_config.json checksum mismatch")
    pending = NamedTemporaryFile(dir=path, delete=False)
    try:
        with pending:
            pending.write(encoded)
        shutil.copymode(target, pending.name)
        Path(pending.name).replace(target)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def uses_base_sft_template(tokenizer: Any) -> bool:
    """Return True only for the verified template-free Base profile. Never route bare Base into Chat."""
    recipe = (getattr(tokenizer, "init_kwargs", None) or {}).get("message_recipe")
    if recipe != RECIPE:
        # The native text tokenizer exposes eos_id. It must not select Chat
        # when passed directly in place of the profile-aware HF tokenizer.
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos == EOS or getattr(tokenizer, "eos_id", None) == EOS or str(recipe).startswith("inkling2-base/"):
            raise ValueError(f"Mini Base SFT requires explicit message_recipe={RECIPE!r}")
        return False
    if (
        (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (None, EOS, PAD)
        or tokenizer.chat_template
        or len(tokenizer) != 200058
    ):
        raise ValueError("Mini Base EOS, PAD, template or vocabulary mismatch")
    decoder = tokenizer.added_tokens_decoder
    for index, marker in SPECIAL.items():
        entry = decoder.get(index)
        if (
            entry is None
            or not entry.special
            or entry.content != marker
            or tokenizer.encode(marker, add_special_tokens=False) != [index]
        ):
            raise ValueError(f"invalid Mini Base marker {index}")
    if tokenizer.encode(SPECIAL[EOS] + SPECIAL[PAD], add_special_tokens=False) != [EOS, PAD]:
        raise ValueError("Mini Base EOS and PAD must remain distinct")
    return True


def _assistant_tokens(tokenizer: Any, block: ThinkingBlock | TextBlock) -> tuple[int, ...]:
    text = block.text
    if not text.strip() or any(
        tag in text for tag in ("<|", "<image>", "<think>", "</think>", "◁think▷", "◁/think▷", "\ufffd")
    ):
        raise InvalidSampleError("empty or marked-up Mini Base assistant block")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if (
        not ids
        or not all(type(t) is int and 0 <= t < PAD for t in ids)
        or tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text
    ):
        raise InvalidSampleError("Mini Base assistant text does not round-trip")
    return (_MODEL, _THINKING if isinstance(block, ThinkingBlock) else _TEXT, *ids, _END)


def base_sft_segments(
    tokenizer: Any, sample: NormalizedSample, *, type_overrides: dict[str, float] | None
) -> list[Segment]:
    """Encode each user block separately. Supervise both model frames and the single final Base EOS."""
    if (
        sample.system
        or sample.tools
        or sample.thinking_intent
        or type_overrides
        or tuple(m.role for m in sample.messages) != ("user", "assistant")
        or any(m.name or m.task or m.tool_call_id for m in sample.messages)
    ):
        raise InvalidSampleError("Mini Base SFT expects one user and one assistant without tools or overrides")
    user, reply = sample.messages
    if (
        tuple(type(b) for b in user.blocks)
        not in ((ImageBlock, TextBlock), (TextBlock, ImageBlock), (TextBlock, ImageBlock, TextBlock))
        or tuple(type(b) for b in reply.blocks) != (ThinkingBlock, TextBlock)
        or user.weight != 0
        or reply.weight != 1
        or any(b.weight not in (None, 1) for b in reply.blocks)
    ):
        raise InvalidSampleError(
            "Mini Base SFT requires one masked image question and the original thinking and answer"
        )
    result = []
    for block in user.blocks:
        if isinstance(block, ImageBlock):
            result.append(
                Segment(
                    None,
                    None,
                    SegKind.IMAGE,
                    "user",
                    False,
                    TokenClass.PROTOCOL,
                    0,
                    image_source=block.source,
                    image_parts=(SPECIAL[_USER] + SPECIAL[_IMAGE], SPECIAL[_PATCH], SPECIAL[_END]),
                )
            )
        else:
            if "<|" in block.text or "<image>" in block.text:
                raise InvalidSampleError("embedded control marker in Mini Base question")
            text = SPECIAL[_USER] + SPECIAL[_TEXT] + block.text + SPECIAL[_END]
            result.append(Segment(text, None, SegKind.CONTENT, "user", False, TokenClass.PROTOCOL, 0))

    for block, kind in zip(reply.blocks, (SegKind.THINKING, SegKind.CONTENT), strict=True):
        ids = _assistant_tokens(tokenizer, block)
        result.append(Segment(None, ids, kind, "assistant", True, TokenClass.DECODED, 1))
    result.append(
        Segment(None, (EOS,), SegKind.STOP_MARKER, "assistant", True, TokenClass.DECODED, 1, has_target=False)
    )
    return result
