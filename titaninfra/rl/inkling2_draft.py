"""Read-only validation of the standalone Inkling2 DSpark checkpoint."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from safetensors import SafetensorError, safe_open

MINI_DRAFT_SHA256 = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
MINI_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
# _draft_shapes for the pinned Mini config, before vLLM packs projections.
# Export combines layer and Markov fusion weights and excludes shared target parameters.
MINI_DRAFT_TENSOR_COUNT = 3 * 15 + 9


def is_full_mini_draft_count(value: object) -> bool:
    """Check the number of private BF16 source tensors compared by one TP1 worker."""
    return type(value) is int and value == MINI_DRAFT_TENSOR_COUNT


def draft_recipe_sha256(config) -> str:
    """Bind the original weights and optimizer settings independently of filesystem mounts."""
    identity = {
        "schema": 1,
        "train": config.model_dump(mode="json", exclude={"raw_model_path", "warm_start_path"}),
        "assets": [MINI_DRAFT_SHA256, MINI_CONFIG_SHA256],
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Inkling2DraftAssets:
    """Validated draft metadata and optional verified payload digest."""

    weight_path: Path
    weight_bytes: int
    weight_sha256: str | None
    mtp_config: dict
    tensors: dict[str, tuple[str, tuple[int, ...]]]


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate config.json key: {key}")
        result[key] = value
    return result


def _positive_int(config, key):
    value = config.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer for {key}")
    return value


def _draft_shapes(config):
    if not isinstance(config, dict) or config.get("model_type") != "inkling2_loop":
        raise ValueError("Expected Inkling2 Loop config.json")
    mtp, target = config.get("mtp_config"), config.get("text_config")
    if not isinstance(mtp, dict) or not isinstance(target, dict):
        raise ValueError("Expected raw mtp_config and text_config objects in config.json")
    for key, expected in {
        "num_hidden_layers": 3,
        "block_size": 8,
        "target_layer_ids": [5, 23, 41, 48],
        "local_layer_ids": [0, 2],
        "markov_head_type": "rnn_hidden",
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
    }.items():
        value = mtp.get(key)
        integer_list = not isinstance(value, list) or all(type(item) is int for item in value)
        if type(value) is not type(expected) or value != expected or not integer_list:
            raise ValueError(f"Invalid mtp_config {key}: expected {expected!r}, got {value!r}")
    for key in ("max_position_embeddings", "sliding_window_size"):
        _positive_int(mtp, key)
    for key in ("rms_norm_eps", "rope_theta"):
        value = mtp.get(key)
        if type(value) not in (int, float) or not 0 < value < float("inf"):
            raise ValueError(f"Expected positive finite value for {key}")

    loop = target.get("loop_config")
    if loop != {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False}:
        raise ValueError("Expected Inkling2 Mini loop_config for the DSpark feature taps")
    if _positive_int(target, "num_hidden_layers") != 24:
        raise ValueError("Expected 24 target num_hidden_layers for the DSpark feature taps")
    hidden = _positive_int(mtp, "hidden_size")
    if hidden != _positive_int(target, "hidden_size"):
        raise ValueError("Draft hidden_size must match the target hidden_size")
    vocab = _positive_int(target, "vocab_size")
    if vocab < _positive_int(target, "unpadded_vocab_size"):
        raise ValueError("Padded target vocab_size must cover unpadded_vocab_size")

    rank = _positive_int(mtp, "markov_rank")
    intermediate = _positive_int(mtp, "intermediate_size")
    head_dim = _positive_int(mtp, "head_dim")
    q_heads = _positive_int(mtp, "num_attention_heads")
    kv_heads = _positive_int(mtp, "num_key_value_heads")
    if q_heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    q, kv = q_heads * head_dim, kv_heads * head_dim

    per_layer = {
        "dflare_norm.weight": (hidden,),
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.down_proj.weight": (hidden, intermediate),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "self_attn.k_norm.weight": (head_dim,),
        "self_attn.k_norm_ctx.weight": (head_dim,),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.k_proj_ctx.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, q),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.q_proj.weight": (q, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.v_proj_ctx.weight": (kv, hidden),
    }
    layers = mtp["num_hidden_layers"]
    shapes = {
        **{f"layers.{i}.{key}": shape for i in range(layers) for key, shape in per_layer.items()},
        "fuse_weight": (layers + 1, len(mtp["target_layer_ids"])),
        "markov_head.dflare_norm.weight": (hidden,),
        "markov_head.hidden_out.bias": (hidden,),
        "markov_head.hidden_out.weight": (hidden, rank),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.rnn_proj.bias": (3 * rank,),
        "markov_head.rnn_proj.weight": (3 * rank, 2 * rank + 2 * hidden),
        "mask_embed": (hidden,),
        "norm.weight": (hidden,),
    }
    return mtp, shapes


def inspect_inkling2_draft(raw_dir: str | Path, *, expected_sha256: str | None = None) -> Inkling2DraftAssets:
    """Validate the raw draft config and tensor inventory without allocating tensors.

    Supply the publisher's SHA-256 to also verify the payload against that release.
    The caller must keep the raw checkpoint stable throughout inspection.
    """
    raw_dir = Path(raw_dir)
    config = json.loads((raw_dir / "config.json").read_bytes(), object_pairs_hook=_unique_keys)
    mtp, shapes = _draft_shapes(config)
    weights = raw_dir / "mtp.safetensors"
    weight_bytes = weights.stat().st_size
    digest = None
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if len(expected_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha256):
            raise ValueError("Expected a 64-digit hexadecimal SHA-256")
        with weights.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{weights}: SHA-256 mismatch, expected {expected_sha256}, got {digest}")

    tensors = {}
    try:
        with safe_open(weights, framework="pt") as storage:
            if different := shapes.keys() ^ set(storage.keys()):
                raise ValueError(f"Missing or unexpected DSpark tensor: {min(different)}")
            for key, shape in shapes.items():
                entry = storage.get_slice(key)
                actual = entry.get_dtype(), tuple(entry.get_shape())
                expected = "BF16", shape
                if actual != expected:
                    raise ValueError(f"Wrong dtype or shape for {key}: expected {expected}, got {actual}")
                tensors[key] = actual
    except SafetensorError as error:
        raise ValueError(f"Invalid DSpark safetensors file: {weights}") from error
    return Inkling2DraftAssets(weights, weight_bytes, digest, mtp, tensors)
