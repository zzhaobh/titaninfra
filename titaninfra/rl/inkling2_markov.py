"""Differentiable FP32 reference for the Inkling2 DSpark Markov adapter."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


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
        self.fuse_weight = nn.Parameter(torch.zeros(4, dtype=torch.float32))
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
