"""Build a separate floating-point HF checkpoint with an explicit vocabulary override."""

import json
import shutil
import tempfile
from pathlib import Path

from titaninfra.convert import _check_output
from titaninfra.recipes.action.assets import ASSETS, MANIFEST, asset_hashes, read_override
from titaninfra.recipes.action.portable import encoder_hashes, export_encoder
from titaninfra.recipes.action.protocol import PROTOCOLS, check_action_tokens


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _reserved_roles(config):
    for key, value in config.items():
        if isinstance(value, dict):
            yield from _reserved_roles(value)
        elif key.endswith(("_token_id", "_token_index", "_token_ids")):
            yield from (value if isinstance(value, list) else [value])


def _tokenizer(root, family, tokens, reserved, action):
    from tokenizers import Tokenizer

    path = root / "tokenizer.json"
    original = Tokenizer.from_file(str(path))
    vocab = original.get_vocab()
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("expected a dense base tokenizer")
    raw = json.loads(path.read_bytes())
    config = json.loads((root / "tokenizer_config.json").read_bytes())
    if action:
        # An old chat template would silently omit new block types.
        config["message_recipe"] = "action/v1"
        config.pop("chat_template", None)
        (root / "chat_template.jinja").unlink(missing_ok=True)
    added = {row["id"]: row for row in raw["added_tokens"]}
    if len(set(tokens)) != len(tokens) or not tokens or not reserved.keys() <= set(tokens):
        raise ValueError("expected distinct new tokens and explicit per-token reservations")
    if any(type(idx) is not int for idx in reserved.values()) or len(set(reserved.values())) != len(reserved):
        raise ValueError("reserved IDs must be unique integers")
    protected = {200054}
    for filename in ("config.json", "generation_config.json", "processor_config.json", "tokenizer_config.json"):
        if (root / filename).is_file():
            protected.update(_reserved_roles(json.loads((root / filename).read_bytes())))
    mapping, replaced, seeds = {}, {}, {}
    cursor = len(vocab)
    for token in tokens:
        if not isinstance(token, str) or not token.strip() or token in vocab:
            raise ValueError(f"invalid or already assigned token {token!r}")
        if token in reserved:
            idx = reserved[token]
            old = f"<|unused_{idx}|>"
            if family != "inkling2_loop" or idx in protected or added.get(idx, {}).get("content") != old:
                raise ValueError(f"protected or non-reserved token ID {idx}")
            if old in config.get("extra_special_tokens", {}).values() or any(
                value == old for key, value in config.items() if key.endswith("_token")
            ):
                raise ValueError(f"token ID {idx} is already assigned a role")
            replaced[token] = old
        else:
            idx = cursor
            cursor += 1
            seeds[idx] = original.encode(token, add_special_tokens=False).ids
            if not seeds[idx]:
                raise ValueError(f"cannot initialize {token!r} from base tokenizer")
        row = dict(content=token, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
        added[idx] = dict(id=idx, **row)
        config.setdefault("added_tokens_decoder", {})[str(idx)] = row
        mapping[token] = idx
    raw["added_tokens"] = [added[key] for key in sorted(added)]
    _write(path, raw)
    if family == "inkling2_loop" and action:
        config.setdefault("extra_special_tokens", {})["content_action"] = PROTOCOLS[family].opening
    if family == "qwen3":
        config.setdefault("additional_special_tokens", []).extend(tokens)
    for name in ("added_tokens.json", "special_tokens_map.json"):
        file = root / name
        if file.is_file():
            data = json.loads(file.read_bytes())
            if name == "added_tokens.json":
                for old in replaced.values():
                    data.pop(old, None)
                data.update(mapping)
            else:
                extra = data.get("additional_special_tokens", [])
                retained = [
                    t for t in extra if (t.get("content") if isinstance(t, dict) else t) not in replaced.values()
                ]
                data["additional_special_tokens"] = retained + list(tokens)
            _write(file, data)
    _write(root / "tokenizer_config.json", config)
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    expected = {name: idx for name, idx in vocab.items() if name not in replaced.values()} | mapping
    if hf.get_vocab() != expected or Tokenizer.from_file(str(path)).get_vocab() != expected:
        raise ValueError("tokenizer round trip changed unrelated IDs")
    for token, idx in mapping.items():
        if not hf.added_tokens_decoder[idx].special or hf.encode(token, add_special_tokens=False) != [idx]:
            raise ValueError(f"special token does not round trip: {token!r}")
    if action:
        check_action_tokens(hf, family)
    return len(vocab), cursor, mapping, replaced, seeds


def _weights(source, dest, plan, seeds, tied):
    """Read one shard at a time. Initialize only previously unassigned rows."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    profile = PROTOCOLS[plan["family"]]
    index = source / "model.safetensors.index.json"
    info = json.loads(index.read_bytes()) if index.is_file() else None
    files = set(info["weight_map"].values()) if info else {"model.safetensors"}
    shapes = {
        profile.embedding_key: (plan["base_input"], plan["input"]),
        profile.head_key: (plan["base_output"], plan["output"]),
    }
    seen, delta = set(), 0
    for name in sorted(files):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid HF shard path")
        with safe_open(source / name, framework="pt", device="cpu") as reader:
            keys = set(reader.keys())
            if info and keys != {k for k, v in info["weight_map"].items() if v == name}:
                raise ValueError("HF shard and index disagree")
            required = shapes.keys() & keys
            if not required or not seeds:
                shutil.copyfile(source / name, dest / name)
            tensors = {k: reader.get_tensor(k) for k in keys} if required and seeds else {}
            for key in required:
                before, after = shapes[key]
                src = reader.get_tensor(key)
                if src.ndim != 2 or src.shape[0] != before or not src.is_floating_point() or key in seen:
                    raise ValueError(f"invalid vocabulary matrix {key}")
                seen.add(key)
                if seeds:
                    result = src.new_zeros((after, src.shape[1]))
                    result[:before].copy_(src)
                    for idx, ids in seeds.items():
                        result[idx].copy_(src[ids].to(torch.float32).mean(dim=0))
                    tensors[key] = result
                    delta += (after - before) * src.stride(0) * src.element_size()
            if tensors:
                save_file(tensors, dest / name, metadata=reader.metadata() or {"format": "pt"})
    if profile.embedding_key not in seen or (not tied and profile.head_key not in seen):
        raise ValueError("missing embedding or output head")
    if info:
        if "total_size" in info.get("metadata", {}):
            info["metadata"]["total_size"] += delta
        _write(dest / index.name, info)


def prepare_vocab_override(source, output, *, family, reserved_ids=None, extra_tokens=(), action=True):
    """Prepare new HF assets and weights offline. Never mutate the input snapshot."""
    if family not in PROTOCOLS:
        raise ValueError(f"unsupported vocabulary override family: {family}")
    source = Path(source)
    dest = _check_output(Path(output), source)
    if (source / MANIFEST).exists():
        raise ValueError("start from the original floating-point checkpoint")
    model = json.loads((source / "config.json").read_bytes())
    text = model.get("text_config", model)
    if model.get("model_type") != family or any("quantization_config" in cfg for cfg in (model, text)):
        raise ValueError("expected matching floating-point HF model")
    if (source / "hf_quant_config.json").exists() or "mtp_config" in model:
        raise ValueError("convert the original Mini snapshot before applying overrides")
    base_input = text["vocab_size"]
    base_output = text["unpadded_vocab_size"] if family == "inkling2_loop" else base_input
    tokens = (PROTOCOLS[family].special_tokens if action else ()) + tuple(extra_tokens)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        ready = Path(staging) / "model"
        ready.mkdir()
        for name in ASSETS:
            if (source / name).is_file():
                shutil.copyfile(source / name, ready / name)
        original, size, mapping, replaced, seeds = _tokenizer(ready, family, tokens, reserved_ids or {}, action)
        if original > min(base_input, base_output) or (family == "inkling2_loop" and original != base_output):
            raise ValueError("tokenizer and model vocabulary disagree")
        text["vocab_size"] = max(size, base_input)
        if family == "inkling2_loop":
            text["unpadded_vocab_size"] = size
        _write(ready / "config.json", model)
        plan = dict(
            version=1,
            family=family,
            action=action,
            ids=mapping,
            replaced=replaced,
            size=size,
            base_input=base_input,
            base_output=base_output,
            input=text["vocab_size"],
            output=max(size, base_output),
            files=asset_hashes(ready),
            encoder=encoder_hashes(family) if action else {},
        )
        _weights(source, ready, plan, seeds, text.get("tie_word_embeddings", False))
        _write(ready / MANIFEST, plan)
        export_encoder(ready, plan)
        read_override(ready, family)
        ready.rename(dest)
    return dest
