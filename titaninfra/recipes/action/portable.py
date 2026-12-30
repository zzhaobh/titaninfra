"""Ship the same native Python encoder sources without trainer or service imports."""

import hashlib
import re
from pathlib import Path

_FILES = (
    "recipes/action/protocol",
    "recipes/action/assets",
    "recipes/action/parsing",
    "recipes/action/validation",
    "config/_base",
    "config/message_mask",
    "data/schema",
    "data/message_family",
    "data/budget",
    "data/inkling2_effort",
    "data/error_wire",
    "data/block_metrics",
    "recipes/action/segments",
    "data/native_encoder",
    "data/multimodal/vision_tokens",
    "data/multimodal/image_processor",
    "rl/vision",
    "data/sft/assembler",
    "data/sft/capabilities",
    "data/sft/dispatch",
    "data/sft/gen_prompt",
    "data/sft/history",
    "data/sft/loss_policy",
    "data/sft/message_converter",
    "data/sft/normalize",
    "data/sft/renderer",
    "data/sft/rl_prompt",
    "data/sft/router",
    "data/sft/segment",
    "data/sft/types",
    "data/sft/encoders/__init__",
    "data/sft/encoders/base",
    "data/sft/encoders/_blocks",
)
_ENTRY = '''"""Portable native message encoder for this model."""

from pathlib import Path

from .data.native_encoder import MessageEncoder


def load_encoder(**options):
    return MessageEncoder.from_pretrained(Path(__file__).resolve().parents[1], **options)
'''


def _sources(family):
    root = Path(__file__).resolve().parents[2]
    files = [*_FILES, f"data/sft/encoders/{family}"]
    # Preserve the encoder's public config imports without pulling in training or serving.
    config_entry = "from .message_mask import MessageMaskConfig\n"
    if family == "inkling2_loop":
        config_entry += "from .image_budget import ImageBudgetConfig, Inkling2ImageBudgetConfig\n"
        files.extend(
            (
                "config/image_budget",
                "data/inkling2_base",
                "utils/checkpoint_hash",
                "data/templates/definition",
                "data/multimodal/image_budget",
                "data/multimodal/inkling2_image_budget",
            )
        )
    yield "__init__.py", _ENTRY
    yield "config/__init__.py", config_entry
    for module in files:
        name = module + ".py"
        source = (root / name).read_text(encoding="utf-8")
        # Only relocate package-qualified imports. Never install a global
        # module alias, so different exported models may coexist in one process.
        relative = "." * len(Path(name).parts)
        code = re.sub(r"(?m)^([ \t]*)from titaninfra\.", rf"\1from {relative}", source)
        compile(code, name, "exec")
        yield name, code


def encoder_hashes(family):
    return {name: hashlib.sha256(code.encode()).hexdigest() for name, code in _sources(family)}


def export_encoder(root, plan):
    """Publish under the same staging directory as safetensors, before the final rename."""
    if plan is None or not plan["action"]:
        return
    export_native_encoder(root, family=plan["family"], expected=plan["encoder"])


def export_native_encoder(root, *, family, expected):
    """Write a pinned native encoder into a model staging directory, including ordinary tokenizers."""
    from .protocol import PROTOCOLS

    if family not in PROTOCOLS:
        raise ValueError("unsupported native encoder family")
    package = Path(root) / "encoding"
    sources = dict(_sources(family))
    if sources.keys() != expected.keys():
        raise ValueError("the portable encoder file set differs from the trained recipe")
    for name, code in sources.items():
        if hashlib.sha256(code.encode()).hexdigest() != expected.get(name):
            raise ValueError(f"encoder revision differs from the trained recipe: {name}")
    for name, code in sources.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        for parent in path.parents:
            if parent == package:
                break
            (parent / "__init__.py").touch()
        path.write_text(code, encoding="utf-8")
    (package / "README.md").write_text(
        "# Native message encoder\n\n"
        "Install transformers, tokenizers, msgspec, pydantic 2 and torch. Images also need Pillow and torchvision.\n"
        "From the model directory, use the local Python package. Inspect the code before importing it.\n\n"
        f"\x60\x60\x60python\nfrom encoding import load_encoder\nencoder = load_encoder(family={family!r})\n"
        "ids = encoder.encode_messages([{'role': 'user', 'content': 'Move the gripper.'}])\n"
        "# Pass ids to the generation backend. Decode only newly sampled IDs.\n"
        "# result = encoder.decode_completion(new_ids, finish_reason='stop')\n\x60\x60\x60\n"
    )
