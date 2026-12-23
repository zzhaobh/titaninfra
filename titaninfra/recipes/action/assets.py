"""The tokenizer, wire format and model must agree on every action ID."""

import hashlib
import json
import shutil
from pathlib import Path

from .protocol import PROTOCOLS

MANIFEST = "vocab_override.json"
ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "vocab.json",
    "merges.txt",
)


def asset_hashes(path):
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in ASSETS if (path / name).is_file()}


def _validate_layout(root, plan):
    """Check the published IDs and both matrix sizes against the HF files."""
    config = json.loads((root / "config.json").read_bytes())
    text = config.get("text_config", config)
    output_size = text["unpadded_vocab_size"] if plan["family"] == "inkling2_loop" else text["vocab_size"]
    if (
        config.get("model_type") != plan["family"]
        or (text["vocab_size"], output_size) != (plan["input"], plan["output"])
        or plan["size"] > min(plan["input"], plan["output"])
    ):
        raise ValueError("vocabulary override differs from the HF model dimensions")
    tokenizer = json.loads((root / "tokenizer_config.json").read_bytes())
    rows = tokenizer.get("added_tokens_decoder", {})
    ids = plan["ids"]
    if not ids or len(set(ids.values())) != len(ids) or not plan["replaced"].keys() <= ids.keys():
        raise ValueError("invalid vocabulary override IDs")
    for token, idx in ids.items():
        row = rows.get(str(idx), {})
        if (
            type(idx) is not int
            or not 0 <= idx < plan["size"]
            or row.get("content") != token
            or row.get("special") is not True
        ):
            raise ValueError("recipe and tokenizer IDs disagree")
    return tokenizer


def read_override(path, family=None):
    """Validate the same immutable asset set at training, resume and export."""
    if not path or not (Path(path) / MANIFEST).is_file():
        return None
    root = Path(path)
    plan = json.loads((root / MANIFEST).read_bytes())
    if plan["version"] != 1 or plan["family"] not in PROTOCOLS or (family and plan["family"] != family):
        raise ValueError("incompatible vocabulary override family or version")
    if plan["files"] != asset_hashes(root):
        raise ValueError("vocabulary override assets changed")
    if not {"tokenizer.json", "tokenizer_config.json", "config.json"} <= plan["files"].keys():
        raise ValueError("incomplete vocabulary override")
    config = _validate_layout(root, plan)
    if plan["action"]:
        if config.get("message_recipe") != "action/v1" or not plan.get("encoder"):
            raise ValueError("missing action recipe or portable encoder revision")
        if not set(PROTOCOLS[plan["family"]].special_tokens) <= plan["ids"].keys():
            raise ValueError("action recipe is missing special tokens")
        if (root / "encoding").is_dir():
            for name, expected in plan["encoder"].items():
                if Path(name).is_absolute() or ".." in Path(name).parts or not name.endswith(".py"):
                    raise ValueError("invalid portable encoder name")
                component = root / "encoding" / name
                if not component.is_file() or hashlib.sha256(component.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"portable encoder changed: {name}")
    return plan


def copy_override(source, output, plan):
    """Copy the exact tokenizer revision into the checkpoint staging directory."""
    if plan is None:
        return
    for name in (*plan["files"], MANIFEST):
        shutil.copyfile(Path(source) / name, Path(output) / name)
    if read_override(output) != plan:
        raise ValueError("vocabulary override changed during checkpoint save")


def bind_override(spec, family, path):
    """Set sizes before model construction, sharding and loss configuration."""
    plan = read_override(path, family)
    if not plan:
        return
    dimensions = (spec.vocab_size, spec.tok_embeddings.num_embeddings, spec.lm_head.out_features)
    if dimensions != (plan["base_input"], plan["base_input"], plan["base_output"]):
        raise ValueError("vocabulary override does not match the base model")
    if plan["base_input"] > plan["input"] or plan["base_output"] > plan["output"]:
        raise ValueError("vocabulary override cannot shrink the model")
    spec.vocab_size = spec.tok_embeddings.num_embeddings = plan["input"]
    spec.lm_head.out_features = plan["output"]
    return plan
