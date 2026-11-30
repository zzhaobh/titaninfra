"""Kimi-VL RL prompt renderer (P2 rollout path).

Thin wrapper over the pure-Python family pipeline
(``titaninfra.data.sft.renderer.render_prompt`` with ``family="kimi_vl"``):
the returned prompt ids are the segment encoder's vLLM-aligned wire tokens
(including the ``<|im_assistant|>assistant<|im_middle|>`` generation
trailer), byte-identical to what the inference framework appends at
generation time. Downstream rollout code must treat them as opaque — they
are handed to the generator and stored on ``Turn.prompt_token_ids``
verbatim, never re-tokenized from message text.

``stop_token_ids`` projects the family stop policy whose single source of
truth is ``titaninfra.data.sft.encoders.kimi_vl.kimi_stop_policy``
(``<|im_end|>``, validated against the tokenizer at construction). The
server EOS relationship and pinned vLLM 0.33 stop-retention evidence are
recorded on the policy; the vLLM client merges the policy into
``sampling_params.stop_token_ids``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from titaninfra.data.sft.encoders.kimi_vl import kimi_stop_policy
from titaninfra.data.sft.renderer import render_prompt
from titaninfra.data.sft.types import RenderedPrompt, StopPolicy

__all__ = ["KimiVLRenderer", "ParsedCompletion"]


@dataclass(frozen=True)
class ParsedCompletion:
    """Phase-1 parse output for one Kimi completion.

    Token-ID-based: protocol stop / EOS ids are stripped from the TAIL of a
    COPY of the sampled ids (the caller's ``Completion.token_ids`` are never
    mutated), and the remaining ids are detokenized into ``content``.
    Nothing is re-encoded from text and no stop is fabricated — when the
    engine stopped without a protocol marker in the ids, ``stop_token_id``
    stays ``None`` and ``diagnostics`` says so.
    """

    content: str
    stop_token_id: int | None
    finish_reason: str
    diagnostics: tuple[str, ...] = ()


class KimiVLRenderer:
    """Render Kimi-VL RL prompts as token ids and parse sampled completions.

    ``render_prompt`` accepts the rollout message list; the last message
    must be ``role="user"`` (the rollout case enforced loudly by the shared
    segment builder). ``render`` returns the full ``RenderedPrompt`` view
    (ids + stop policy + spans + receipt); ``render_prompt`` is the
    compatibility projection returning just the ids tuple.
    ``detokenize`` delegates to the wrapped tokenizer's ``decode``.

    Phase 1 scope: plain-text assistant completions only. Thinking blocks,
    tool calls and multimodal parses land with their own family protocols
    in later phases.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._stop_policy: StopPolicy = kimi_stop_policy(tokenizer)

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        """Kimi family end-of-turn ids — a projection of the family stop policy."""
        return self._stop_policy.stop_token_ids

    @property
    def stop_policy(self) -> StopPolicy:
        """The full family stop contract (server EOS relation, retention evidence)."""
        return self._stop_policy

    def render(self, messages: Sequence[Mapping[str, Any]]) -> RenderedPrompt:
        """Full prompt view: ids, stop policy, spans and receipt."""
        sample_json = {"messages": [dict(message) for message in messages]}
        return render_prompt(sample_json, self._tokenizer, family="kimi_vl")

    def render_prompt(self, messages: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
        """Return the prompt token ids for ``messages`` as a tuple."""
        return tuple(self.render(messages).token_ids)

    def detokenize(self, token_ids: Sequence[int]) -> str:
        """Map sampled token ids back to text via the wrapped tokenizer."""
        return self._tokenizer.decode(list(token_ids))

    def parse_completion(
        self,
        token_ids: Sequence[int],
        finish_reason: str,
        context: Any = None,
    ) -> ParsedCompletion:
        """Parse one plain-text Kimi completion from its original token ids.

        Protocol handling is purely token-ID based. For ``finish_reason=
        "stop"``: trailing ids equal to the family stop id or the recorded
        server EOS are stripped from a copy, the innermost stripped id is
        reported as ``stop_token_id``, and the survivors are detokenized
        into ``content``. Interior marker ids are content and are never cut
        — decoded-text marker searches (which misjudge literal
        ``<|im_end|>`` text) are structurally impossible here. For
        ``"length"``: nothing is stripped or fabricated — the partial ids
        are the training fact (design §6.2).

        ``finish_reason`` accepts ``"stop"`` and ``"length"``; anything else
        raises (fail loud rather than guessing). ``context`` is reserved
        for the future ``ParseContext`` (trajectory/turn identity) and is
        not interpreted in Phase 1.
        """
        del context  # ParseContext lands with the multi-turn tool phase.
        if finish_reason not in ("stop", "length"):
            raise ValueError(
                f"KimiVLRenderer.parse_completion: unsupported finish_reason "
                f"{finish_reason!r} (Phase 1 supports 'stop' and 'length')."
            )

        ids = list(token_ids)  # copy — caller-owned Completion ids never mutate
        protocol_ids = set(self._stop_policy.stop_token_ids)
        if self._stop_policy.server_eos_token_id is not None:
            protocol_ids.add(self._stop_policy.server_eos_token_id)

        diagnostics: list[str] = []
        stop_token_id: int | None = None
        if finish_reason == "length":
            # Truncation is not a normal stop (design §6.2): retain every
            # sampled id verbatim — including any coincidental protocol id
            # at the tail, which is a genuine partial sample under a real
            # engine — and fabricate nothing.
            diagnostics.append(
                "finish_reason='length': partial completion retained verbatim; "
                "no thinking/tool/EOS closure fabricated."
            )
        else:  # "stop"
            stripped: list[int] = []
            while ids and ids[-1] in protocol_ids:
                stripped.append(ids.pop())
            stop_token_id = stripped[-1] if stripped else None  # innermost = terminator
            if stop_token_id is None:
                diagnostics.append(
                    "finish_reason='stop' but no protocol stop/EOS id at the "
                    "completion tail — engine contract suspicion; stop_token_id "
                    "left None rather than fabricated."
                )

        return ParsedCompletion(
            content=self.detokenize(ids),
            stop_token_id=stop_token_id,
            finish_reason=finish_reason,
            diagnostics=tuple(diagnostics),
        )
