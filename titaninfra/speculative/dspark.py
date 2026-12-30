"""Detached DSpark training on the original packed rows of any training stage.

This FP32 reference uses the original unfused weights and dense block attention.
It does not implement vLLM's BF16 rounding, packed KV storage or serving path.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from titaninfra.speculative.checkpoint import INKLING2_TARGET_TAPS, inspect_inkling2_draft
from titaninfra.speculative.targets import DraftTargets, build_draft_targets, depth_counts


def stack_target_taps(taps: dict[int, torch.Tensor]) -> torch.Tensor:
    """Bind effective visit IDs to ordered detached features for the standalone draft."""
    if taps.keys() != set(INKLING2_TARGET_TAPS):
        raise ValueError("expected target features at effective visit IDs 5, 23, 41 and 48")
    values = [taps[visit].detach() for visit in INKLING2_TARGET_TAPS]
    if values[0].ndim != 2 or any(value.shape != values[0].shape for value in values):
        raise ValueError("target taps must share shape [packed_tokens, hidden]")
    return torch.stack(values, dim=1)


@dataclass(frozen=True)
class Inkling2DraftBatch:
    """One block per selected anchor and its causally available target features."""

    anchor_ids: torch.Tensor
    anchor_positions: torch.Tensor
    context_taps: torch.Tensor
    context_positions: torch.Tensor
    targets: DraftTargets


def packed_draft_batch(
    labels: torch.Tensor,
    action_mask: torch.Tensor,
    document_ids: torch.Tensor,
    turn_ids: torch.Tensor,
    positions: torch.Tensor,
    taps: torch.Tensor,
    anchor_rows: torch.Tensor,
    *,
    block_size: int = 8,
    prepared_targets: DraftTargets | None = None,
) -> Inkling2DraftBatch:
    """Gather a bounded anchor chunk from one packed shifted-label microbatch.

    The caller supplies this stage's final admission mask in action_mask.
    Taps describe the input token at each row. Its shifted label is the anchor,
    so that row is the last available context feature. Candidate labels never
    enter decoder inputs and may not cross a document, turn or masked row.
    Prepared targets must come from these exact rows and block size.
    """
    if (
        labels.ndim != 1
        or positions.shape != labels.shape
        or taps.ndim != 3
        or taps.shape[:2] != (labels.numel(), len(INKLING2_TARGET_TAPS))
        or anchor_rows.ndim != 1
        or anchor_rows.dtype != torch.long
        or positions.dtype != torch.long
    ):
        raise ValueError("expected aligned one-dimensional packed rows and [tokens, 4, hidden] taps")
    if not anchor_rows.numel() or (anchor_rows < 0).any() or (anchor_rows >= labels.numel()).any():
        raise ValueError("expected at least one in-range draft anchor")
    if anchor_rows.unique().numel() != anchor_rows.numel():
        raise ValueError("duplicate draft anchor")
    targets = prepared_targets
    if targets is None:
        targets = build_draft_targets(labels, action_mask, document_ids, turn_ids, block_size=block_size)
    else:
        target_shape = (*labels.shape, block_size - 1)
        if (
            targets.token_ids.shape != target_shape
            or targets.valid_mask.shape != target_shape
            or targets.token_ids.dtype != labels.dtype
            or targets.valid_mask.dtype != torch.bool
            or targets.token_ids.device != labels.device
            or targets.valid_mask.device != labels.device
        ):
            raise ValueError("prepared draft targets must match the packed layout")
    if (action_mask & (labels < 0)).any():
        raise ValueError("eligible draft actions must have original nonnegative labels")
    same_doc = (document_ids[1:] >= 0) & (document_ids[1:] == document_ids[:-1])
    if (same_doc & (positions[1:] != positions[:-1] + 1)).any():
        raise ValueError("draft document positions must be consecutive")
    ids, valid = targets.token_ids[anchor_rows], targets.valid_mask[anchor_rows]
    if not valid.any(dim=-1).all():
        raise ValueError("selected draft anchor has no eligible successor")
    anchor_positions = positions[anchor_rows] + 1
    if (anchor_positions < 1).any():
        raise ValueError("draft anchor must have a valid context position")
    width = int(anchor_positions.max())
    expected = anchor_positions[:, None] - width + torch.arange(width, device=positions.device)
    rows = anchor_rows[:, None] - (positions[anchor_rows, None] - expected)
    context_mask = expected >= 0
    safe_rows = rows.masked_fill(~context_mask, 0)
    if (
        (safe_rows < 0).any()
        or ((positions[safe_rows] != expected) & context_mask).any()
        or ((document_ids[safe_rows] != document_ids[anchor_rows, None]) & context_mask).any()
    ):
        raise ValueError("draft context crosses a document or position gap")
    # Unlike padded positions, padded tap values never enter a projection.
    context = taps.detach()[safe_rows].masked_fill(~context_mask[..., None, None], 0)
    return Inkling2DraftBatch(
        labels[anchor_rows],
        anchor_positions,
        context,
        expected.masked_fill(~context_mask, -1),
        DraftTargets(ids, valid, depth_counts(valid)),
    )


def _rope(x, positions, theta):
    width = x.shape[-1]
    frequency = theta ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
    angles = positions.clamp_min(0).float()[..., None] * frequency
    cosine, sine = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine, second * cosine + first * sine), dim=-1)


class _DraftAttention(nn.Module):
    def __init__(self, config, *, local):
        super().__init__()
        hidden = config["hidden_size"]
        self.width = config["head_dim"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.theta = config["rope_theta"]
        self.window = config["sliding_window_size"] if local else None
        self.q_proj = nn.Linear(hidden, self.heads * self.width, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.width, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.width, bias=False)
        self.k_proj_ctx = nn.Linear(hidden, self.kv_heads * self.width, bias=False)
        self.v_proj_ctx = nn.Linear(hidden, self.kv_heads * self.width, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, hidden, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(self.width, eps=config["rms_norm_eps"])
        self.k_norm_ctx = nn.RMSNorm(self.width, eps=config["rms_norm_eps"])

    def forward(self, block, context, positions, context_positions):
        def heads(value):
            return value.unflatten(-1, (-1, self.width)).transpose(1, 2)

        q = _rope(self.q_norm(heads(self.q_proj(block))), positions, self.theta)
        k = _rope(self.k_norm(heads(self.k_proj(block))), positions, self.theta)
        context_k = _rope(self.k_norm_ctx(heads(self.k_proj_ctx(context))), context_positions, self.theta)
        v = heads(self.v_proj(block))
        context_v = heads(self.v_proj_ctx(context))

        repeat = self.heads // self.kv_heads
        k = torch.cat((context_k, k), dim=2).repeat_interleave(repeat, dim=1)
        v = torch.cat((context_v, v), dim=2).repeat_interleave(repeat, dim=1)
        keep = context_positions >= 0
        if self.window is not None:
            keep &= context_positions >= positions[:, :1] - self.window
        visible = torch.cat((keep, torch.ones_like(positions, dtype=torch.bool)), dim=1)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=visible[:, None, None, :])
        return self.o_proj(output.transpose(1, 2).flatten(2))


class _DraftMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, intermediate = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, value):
        return self.down_proj(F.silu(self.gate_proj(value)) * self.up_proj(value))


class _DraftLayer(nn.Module):
    def __init__(self, config, *, local):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.dflare_norm = nn.RMSNorm(hidden, eps=eps)
        self.self_attn = _DraftAttention(config, local=local)
        self.mlp = _DraftMLP(config)

    def forward(self, block, taps, mixture, positions, context_positions):
        context = self.dflare_norm((taps * mixture[None, None, :, None]).sum(dim=2))
        block = block + self.self_attn(self.input_layernorm(block), context, positions, context_positions)
        return block + self.mlp(self.post_attention_layernorm(block))


def _private_context(taps: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Mask left padding in a single, detached FP32 context allocation."""
    # detach alone still aliases FP32 inputs. Own the copy even for direct
    # decoder callers passing a view of a live policy activation.
    context = taps.detach().to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    return context.masked_fill_((positions < 0)[..., None, None], 0)


class Inkling2MarkovHead(nn.Module):
    """Teacher-forced DSpark recurrence with an unfolded output projection.

    Load the final row of the original `fuse_weight` matrix into this head's
    `fuse_weight`. The other rows belong to the three draft Transformer
    layers, whose normalized outputs are supplied by the caller. The FP32
    reference omits the intermediate BF16 rounding of vLLM 0.35 inference.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        rank: int,
        padded_vocab_size: int,
        vocab_size: int,
        rms_norm_eps: float,
        final_logit_softcapping: float,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or rank < 1 or not 0 < vocab_size <= padded_vocab_size:
            raise ValueError("Invalid Inkling2 Markov head dimensions")
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive and finite")
        if not math.isfinite(final_logit_softcapping) or final_logit_softcapping <= 0:
            raise ValueError("final_logit_softcapping must be positive and finite")

        self.hidden_size = hidden_size
        self.rank = rank
        self.vocab_size = vocab_size
        self.final_logit_softcapping = final_logit_softcapping
        self.fuse_weight = nn.Parameter(torch.zeros(len(INKLING2_TARGET_TAPS), dtype=torch.float32))
        self.markov_w1 = nn.Embedding(padded_vocab_size, rank, dtype=torch.float32)
        self.rnn_proj = nn.Linear(2 * rank + 2 * hidden_size, 3 * rank, dtype=torch.float32)
        self.hidden_out = nn.Linear(rank, hidden_size, dtype=torch.float32)
        self.dflare_norm = nn.RMSNorm(hidden_size, eps=rms_norm_eps, dtype=torch.float32)

    def forward(
        self,
        draft_hidden: torch.Tensor,
        target_features: torch.Tensor,
        anchor_ids: torch.Tensor,
        action_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[batch, depth, vocab_size]` FP32 logits.

        Supply normalized draft hidden states with shape `[batch, depth, hidden]`
        and four ordered target taps at the last committed context token with
        shape `[batch, 4, hidden]`. The anchor is the next committed token.
        Each later predecessor is the previous true action, with in-vocabulary
        filler IDs in masked slots. Target features and LM weights are detached.
        """
        if draft_hidden.ndim != 3 or draft_hidden.shape[-1] != self.hidden_size:
            raise ValueError("draft_hidden must have shape [batch, depth, hidden_size]")
        batch, depth, _ = draft_hidden.shape
        if target_features.shape != (batch, self.fuse_weight.numel(), self.hidden_size):
            raise ValueError("target_features must have shape [batch, 4, hidden_size]")
        if depth == 0 or anchor_ids.shape != (batch,) or action_ids.shape != (batch, depth):
            raise ValueError("Expected one anchor per row and one action ID per nonempty depth")
        if lm_head_weight.shape not in (
            (self.vocab_size, self.hidden_size),
            (self.markov_w1.num_embeddings, self.hidden_size),
        ):
            raise ValueError("lm_head_weight must have the unpadded or padded vocabulary size and hidden_size")

        with torch.autocast(device_type=draft_hidden.device.type, enabled=False):
            hidden = draft_hidden.float()
            taps = target_features.detach().float()
            mixing = self.fuse_weight.softmax(dim=0)
            context = self.dflare_norm((taps * mixing[None, :, None]).sum(dim=1))
            predecessors = self.markov_w1(torch.cat((anchor_ids[:, None], action_ids[:, :-1]), dim=1))
            state = hidden.new_zeros((batch, self.rank))
            latents = []
            for step in range(depth):
                projected = self.rnn_proj(torch.cat((state, predecessors[:, step], hidden[:, step], context), dim=-1))
                gate, candidate, output = projected.chunk(3, dim=-1)
                state = torch.lerp(candidate.tanh(), state, gate.sigmoid())
                latents.append(output.tanh())

            correction = self.hidden_out(torch.stack(latents, dim=1))
            projection = lm_head_weight[: self.vocab_size].detach().float()
            logits = F.linear(hidden + correction, projection)
            cap = self.final_logit_softcapping
            return cap * (logits / cap).tanh()


class Inkling2DSparkDecoder(nn.Module):
    """The three-layer Inkling Mini training draft and its Markov adapter."""

    def __init__(self, mtp_config, text_config):
        super().__init__()
        self.hidden = mtp_config["hidden_size"]
        self.block_size = mtp_config["block_size"]
        self.max_position = mtp_config["max_position_embeddings"]
        self.embed_eps = text_config["rms_norm_eps"]
        self.vocab_size = text_config["unpadded_vocab_size"]
        self.padded_vocab_size = text_config["vocab_size"]
        eps = mtp_config["rms_norm_eps"]
        self.layers = nn.ModuleList(
            _DraftLayer(mtp_config, local=index in mtp_config["local_layer_ids"])
            for index in range(mtp_config["num_hidden_layers"])
        )
        self.fuse_weight = nn.Parameter(torch.zeros(len(self.layers), len(INKLING2_TARGET_TAPS)))
        self.mask_embed = nn.Parameter(torch.zeros(self.hidden))
        self.norm = nn.RMSNorm(self.hidden, eps=eps)
        self.markov_head = Inkling2MarkovHead(
            hidden_size=self.hidden,
            rank=mtp_config["markov_rank"],
            padded_vocab_size=self.padded_vocab_size,
            vocab_size=self.vocab_size,
            rms_norm_eps=eps,
            final_logit_softcapping=text_config["final_logit_softcapping"],
        )

    @classmethod
    def from_raw(
        cls, root: Path, *, expected_sha256: str, device: torch.device, expected_config_sha256: str | None = None
    ) -> Inkling2DSparkDecoder:
        """Verify the exact raw DSpark inventory before creating trainable FP32 parameters."""
        config_path = root / "config.json"
        config_bytes = config_path.read_bytes()
        if expected_config_sha256 is not None and hashlib.sha256(config_bytes).hexdigest() != expected_config_sha256:
            raise ValueError("raw DSpark config SHA-256 differs")
        assets = inspect_inkling2_draft(root, expected_sha256=expected_sha256)
        if config_path.read_bytes() != config_bytes:
            raise ValueError("raw DSpark config changed during inspection")
        text = json.loads(config_bytes)["text_config"]
        with torch.device(device):
            model = cls(assets.mtp_config, text).float()
        with safe_open(assets.weight_path, framework="pt", device="cpu") as source, torch.no_grad():
            fused = source.get_tensor("fuse_weight")
            for name, parameter in model.named_parameters():
                if name == "fuse_weight":
                    value = fused[:-1]
                elif name == "markov_head.fuse_weight":
                    value = fused[-1]
                else:
                    value = source.get_tensor(name)
                if parameter.shape != value.shape:
                    raise ValueError(f"draft parameter shape differs for {name}")
                parameter.copy_(value)
        return model

    def forward(
        self,
        batch: Inkling2DraftBatch,
        *,
        embed_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [anchors, candidate_depth, vocab] logits without target gradients."""
        anchor_ids, positions = batch.anchor_ids, batch.anchor_positions
        context, context_positions = batch.context_taps, batch.context_positions
        targets = batch.targets
        if (
            anchor_ids.ndim != 1
            or not anchor_ids.numel()
            or positions.shape != anchor_ids.shape
            or positions.dtype != torch.long
            or anchor_ids.dtype != torch.long
            or context_positions.ndim != 2
            or context_positions.dtype != torch.long
            or context.shape != (*context_positions.shape, len(INKLING2_TARGET_TAPS), self.hidden)
            or context.size(0) != anchor_ids.numel()
            or context.size(1) == 0
            or targets.token_ids.shape != (anchor_ids.numel(), self.block_size - 1)
            or targets.valid_mask.shape != targets.token_ids.shape
        ):
            raise ValueError("invalid DSpark anchor, context or candidate shape")
        width = context_positions.size(-1)
        expected_context = positions[:, None] - width + torch.arange(width, device=positions.device)
        if (
            (positions < 1).any()
            or (positions + self.block_size > self.max_position).any()
            or (positions > width).any()
            or not torch.equal(context_positions, expected_context.clamp_min(-1))
        ):
            raise ValueError("draft context must contain all and only tokens before the anchor")
        if embed_weight.shape not in (
            (self.vocab_size, self.hidden),
            (self.padded_vocab_size, self.hidden),
        ) or embed_norm_weight.shape != (self.hidden,):
            raise ValueError("unexpected target embedding or normalization shape")
        with torch.autocast(device_type=context.device.type, enabled=False):
            context = _private_context(context, context_positions)
            anchor = F.embedding(anchor_ids, embed_weight.detach()).float()
            anchor = F.rms_norm(anchor, (self.hidden,), embed_norm_weight.detach().float(), self.embed_eps)
            masks = self.mask_embed.expand(anchor.size(0), self.block_size - 1, self.hidden)
            block = torch.cat((anchor[:, None], masks), dim=1)
            block_positions = positions[:, None] + torch.arange(self.block_size, device=positions.device)
            for layer, mixture in zip(self.layers, self.fuse_weight.softmax(dim=-1), strict=True):
                block = layer(block, context, mixture, block_positions, context_positions)
            draft_hidden = self.norm(block)[:, 1:]
            return self.markov_head(
                draft_hidden,
                context[:, -1],
                anchor_ids,
                targets.token_ids.masked_fill(~targets.valid_mask, 0),
                lm_head_weight,
            )
