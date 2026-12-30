"""Kimi-VL matrix roles shared by offline shard analysis and optimizer construction."""

import re

_VISION_PREFIX = "vision_encoder."
_ROUTED = re.compile(r"layers\.[0-9]+\.feed_forward\.routed_experts\.w(?:13|2)\.weight")
_DENSE = re.compile(
    r"layers\.[0-9]+\.(?:attention\.(?:wq|wkv_a|inner_attention\.wkv_b|wo)"
    r"|feed_forward\.(?:shared_experts\.)?w(?:13|2))\.weight"
)
_ADAMW = re.compile(
    r"(?:tok_embeddings|lm_head|norm|layers\.[0-9]+\.(?:attention_norm|ffn_norm"
    r"|attention\.kv_norm|feed_forward\.router\.gate))\.weight"
)


def kimi_vl_parameter_role(fqn: str, shape: tuple[int, ...]) -> str:
    if fqn.startswith(_VISION_PREFIX):
        return "vision"
    if _ROUTED.fullmatch(fqn):
        if shape[0] != 64 or (len(shape) != 3 and (len(shape) != 4 or shape[1] != 2)):
            raise ValueError(f"Unsupported Kimi routed matrix shape for {fqn!r}: {shape}")
        return "expert"
    if _DENSE.fullmatch(fqn):
        if len(shape) != 2 and (len(shape) != 3 or shape[0] != 2):
            raise ValueError(f"Unsupported Kimi dense matrix shape for {fqn!r}: {shape}")
        return "dense"
    if _ADAMW.fullmatch(fqn):
        return "adamw"
    raise ValueError(f"Unrecognized Kimi optimizer parameter {fqn!r}")
