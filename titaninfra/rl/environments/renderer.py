"""Kimi-VL RL prompt renderer (P2 rollout path).

Thin wrapper over the pure-Python family pipeline
(``titaninfra.data.sft.renderer.render_prompt`` with ``family="kimi_vl"``):
the returned prompt ids are the segment encoder's vLLM-aligned wire tokens
(including the ``<|im_assistant|>assistant<|im_middle|>`` generation
trailer), byte-identical to what the inference framework appends at
generation time. Downstream rollout code must treat them as opaque — they
are handed to the generator and stored on ``Turn.prompt_token_ids``
verbatim, never re-tokenized from message text. For images these are
expanded model inputs: the native client contracts each placeholder run
for vLLM and verifies the server's expansion against the original ids.

``stop_token_ids`` projects the family stop policy whose single source of
truth is ``titaninfra.data.sft.encoders.kimi_vl.kimi_stop_policy``
(``<|im_end|>``, validated against the tokenizer at construction). The
server EOS relationship and vLLM 0.33 stop-retention evidence are recorded
on the policy; the vLLM client merges the policy into
``sampling_params.stop_token_ids``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from titaninfra.data.schema import HistoryPolicy
from titaninfra.data.sft.encoders.kimi_vl import kimi_stop_policy
from titaninfra.data.sft.history import HistoryWindow
from titaninfra.data.sft.renderer import parse_completion, render_prompt, stop_policy_for
from titaninfra.data.sft.types import RenderedPrompt, StopPolicy
from titaninfra.rl.types import BridgeAction

if TYPE_CHECKING:
    from titaninfra.config import RendererConfig
    from titaninfra.rl.agent.trajectory import HistoryRewriteProof

__all__ = [
    "BridgeResult",
    "FamilyMessageRenderer",
    "KimiVLRenderer",
    "ParsedCompletion",
    "build_configured_renderer",
    "renderer_for_family",
]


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
    token_spans: tuple = ()


@dataclass(frozen=True, slots=True)
class BridgeResult:
    """A verified relationship between two rendered generation prompts.

    ``prefix_len`` is the exact sampled-history prefix for ``EXTEND`` and the
    observed common prefix for ``REJECT``. ``FULL_RENDER`` starts a new branch,
    so its bridge prefix is always zero even when a common token prefix exists.
    """

    action: BridgeAction | str
    prompt: RenderedPrompt | None
    prefix_len: int
    reason: str | None = None
    diagnostics: tuple[str, ...] = ()
    history_rewrite: HistoryRewriteProof | None = None

    def __post_init__(self) -> None:
        action = self.action
        if isinstance(action, str):
            try:
                action = BridgeAction(action)
            except ValueError:
                valid = ", ".join(sorted(member.value for member in BridgeAction))
                raise ValueError(
                    f"action must be one of: {valid}; got {self.action!r}"
                ) from None
        if not isinstance(action, BridgeAction):
            raise ValueError(f"action must be a BridgeAction, got {type(self.action).__name__}")
        object.__setattr__(self, "action", action)
        if isinstance(self.prefix_len, bool) or not isinstance(self.prefix_len, int):
            raise ValueError("prefix_len must be an integer")
        if self.prefix_len < 0:
            raise ValueError("prefix_len must be nonnegative")
        if action is BridgeAction.REJECT:
            if self.prompt is not None:
                raise ValueError("REJECT bridge results cannot carry a prompt")
        elif self.prompt is None:
            raise ValueError(f"{action.value} bridge results require a prompt")
        if self.prompt is not None and self.prefix_len > len(self.prompt.token_ids):
            raise ValueError("prefix_len must not exceed the rendered prompt length")
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if self.history_rewrite is not None:
            if action is not BridgeAction.FULL_RENDER or self.prefix_len != 0:
                raise ValueError("history rewrite proof requires a zero-prefix FULL_RENDER")
            if self.history_rewrite.after_tokens != self.prompt.token_ids:
                raise ValueError("history rewrite proof after_tokens differ from rendered prompt")


class FamilyMessageRenderer:
    """Adapter from family message encoders to the RL renderer interface."""

    uses_base_images = False

    def __init__(
        self, tokenizer: Any, family: str, *, reasoning_effort=None, system_instruction=None,
        image_budget=None, image_prompt_tokens=None,
    ) -> None:
        from titaninfra.data.native_encoder import image_options

        self.image_budget, self.image_prompt_tokens = image_options(family, image_budget, image_prompt_tokens)
        self.reasoning_effort = reasoning_effort
        self.system_instruction = system_instruction
        self._tokenizer = tokenizer
        self.family = family
        if family == "inkling2_loop":
            from titaninfra.rl.environments.inkling_base import base_stop_policy

            base = base_stop_policy(tokenizer)
            if base is not None:
                if any(option is not None for option in (reasoning_effort, system_instruction, image_budget)):
                    raise ValueError("Mini Base image prompts exclude effort, system instructions and image budgets")
                self.uses_base_images = True
                self._stop_policy = base
                return
        self._stop_policy = stop_policy_for(tokenizer, family)

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return self._stop_policy.stop_token_ids

    @property
    def stop_policy(self) -> StopPolicy:
        return self._stop_policy

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        history: HistoryWindow | None = None,
        history_policy: HistoryPolicy | None = None,
    ) -> RenderedPrompt:
        if history is not None and history_policy is not None:
            raise ValueError("history and history_policy are mutually exclusive")
        if history_policy is not None and not isinstance(history_policy, HistoryPolicy):
            raise TypeError("history_policy must be a HistoryPolicy")
        if self.uses_base_images:
            from titaninfra.rl.environments.inkling_base import render_question

            if history is not None or history_policy is not None:
                raise ValueError("Mini Base supports one image question without history")
            return render_question(self._tokenizer, messages, self._stop_policy)
        if self.family == 'inkling2_loop':
            from titaninfra.data.native_encoder import render_native_prompt

            sample = {"messages": [dict(m) for m in messages]}
            if history_policy is not None:
                sample["history_policy"] = history_policy
            if self.reasoning_effort is not None:
                sample["thinking_intent"] = {"effort": self.reasoning_effort}
            if self.system_instruction:
                sample["system"] = self.system_instruction
            return render_native_prompt(
                sample, self._tokenizer, self.family, history,
                image_budget=self.image_budget, image_prompt_tokens=self.image_prompt_tokens,
            )
        for message in messages:
            blocks = message.get('blocks') or message.get('content')
            if isinstance(blocks, (list, tuple)) and any(
                isinstance(block, Mapping) and block.get('type') == 'image' for block in blocks
            ):
                raise ValueError('RL image inputs require the Kimi-VL renderer')
        sample = {"messages": [dict(m) for m in messages]}
        if history_policy is not None:
            sample["history_policy"] = history_policy
        return render_prompt(sample, self._tokenizer,
                             family=self.family, history=history)

    def render_prompt(
        self, messages: Sequence[Mapping[str, Any]], *, history_policy: HistoryPolicy | None = None,
    ) -> tuple[int, ...]:
        return tuple(self.render(messages, history_policy=history_policy).token_ids)

    def bridge(self, previous_prompt_ids, previous_completion_ids, messages, *,
               allow_full_render: bool = False, history: HistoryWindow | None = None,
               history_policy: HistoryPolicy | None = None) -> BridgeResult:
        if self.image_budget is not None:
            return BridgeResult(BridgeAction.REJECT, None, 0, "image budgeting requires a fresh single-turn render")
        previous_prompt, previous_completion = tuple(previous_prompt_ids), tuple(previous_completion_ids)
        if not previous_prompt or not previous_completion:
            raise ValueError("previous prompt and completion ids must be nonempty")
        rendered = self.render(messages, history=history, history_policy=history_policy)
        previous = (*previous_prompt, *previous_completion)
        prefix = 0
        for a, b in zip(previous, rendered.token_ids, strict=False):
            if a != b:
                break
            prefix += 1
        if previous_completion[-1] not in self.stop_token_ids:
            return BridgeResult(
                BridgeAction.REJECT, None, prefix,
                "previous completion has no sampled family stop token",
            )
        if prefix == len(previous):
            return BridgeResult(BridgeAction.EXTEND, rendered, prefix)
        if allow_full_render:
            rewrite = None
            if history_policy is not None:
                from titaninfra.rl.agent.trajectory import HistoryRewriteProof

                rewrite = HistoryRewriteProof.create(
                    before_tokens=previous,
                    after_tokens=tuple(rendered.token_ids),
                    policy=history_policy,
                )
            return BridgeResult(
                BridgeAction.FULL_RENDER, rendered, 0,
                f"history_policy rewrite after token prefix divergence at offset {prefix}"
                if rewrite is not None else f"token prefix diverged at offset {prefix}; starting a new branch",
                history_rewrite=rewrite,
            )
        return BridgeResult(BridgeAction.REJECT, None, prefix, f"token prefix diverged at offset {prefix}")

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(token_ids))

    def parse_completion(self, token_ids, finish_reason, context=None):
        if self.uses_base_images:
            from titaninfra.rl.environments.inkling_base import parse_answer

            return parse_answer(self._tokenizer, token_ids, finish_reason)
        # Family parsers already have a verbatim, unterminated-token path.
        # Reuse only that rendering behavior, preserving the actual stop evidence.
        repeated = finish_reason == "repetition"
        parsed = parse_completion(
            token_ids, tokenizer=self._tokenizer, family=self.family,
            finish_reason="length" if repeated else finish_reason, context=context,
        )
        if not repeated:
            return parsed
        return replace(
            parsed, finish_reason=finish_reason,
            diagnostics=tuple(
                note.replace("finish_reason='length'", "finish_reason='repetition'") for note in parsed.diagnostics
            ),
        )


def renderer_for_family(tokenizer: Any, family: str) -> FamilyMessageRenderer:
    """Build the RL renderer for a family with a declared stop policy."""
    if family == "kimi_vl":
        return KimiVLRenderer(tokenizer)
    return FamilyMessageRenderer(tokenizer, family)


def build_configured_renderer(
    tokenizer: Any,
    config: RendererConfig,
    *,
    max_prompt_tokens: int | None = None,
    max_response_tokens: int | None = None,
    max_context_tokens: int | None = None,
) -> FamilyMessageRenderer:
    """Build the native renderer with the same limits for runtime and isolated probes."""
    limit = config.image_prompt_limit(
        max_prompt_tokens=max_prompt_tokens,
        max_response_tokens=max_response_tokens,
        max_context_tokens=max_context_tokens,
    )
    if config.text_stop_token_ids:
        from titaninfra.rl.environments.text_renderer import SingleTurnTextRenderer

        return SingleTurnTextRenderer(tokenizer, config.family)
    if config.family == "inkling2_loop" or config.image_budget is not None:
        return FamilyMessageRenderer(
            tokenizer,
            config.family,
            reasoning_effort=config.reasoning_effort,
            system_instruction=config.system_instruction,
            image_budget=config.image_budget,
            image_prompt_tokens=limit,
        )
    return renderer_for_family(tokenizer, config.family)


class KimiVLRenderer(FamilyMessageRenderer):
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
        super().__init__(tokenizer, "kimi_vl")
        self._stop_policy = kimi_stop_policy(tokenizer)

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        """Kimi family end-of-turn ids — a projection of the family stop policy."""
        return self._stop_policy.stop_token_ids

    @property
    def stop_policy(self) -> StopPolicy:
        """The full family stop contract (server EOS relation, retention evidence)."""
        return self._stop_policy

    family = "kimi_vl"

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        history: HistoryWindow | None = None,
        history_policy: HistoryPolicy | None = None,
    ) -> RenderedPrompt:
        """Full prompt view: ids, stop policy, spans and receipt."""
        from titaninfra.rl.vision import placeholder_ranges, prepare_images

        sample_json = {"messages": [dict(message) for message in messages]}
        images = prepare_images(sample_json["messages"])
        if history is not None and history_policy is not None:
            raise ValueError("history and history_policy are mutually exclusive")
        if history_policy is not None and not isinstance(history_policy, HistoryPolicy):
            raise TypeError("history_policy must be a HistoryPolicy")
        prompt = render_prompt(
            {**sample_json, **({"history_policy": history_policy} if history_policy is not None else {})},
            self._tokenizer, family=self.family, history=history,
        )
        if not images:
            return prompt
        placeholder_ranges(prompt.token_ids, images)
        return replace(prompt, multimodal=images)

    def render_prompt(
        self, messages: Sequence[Mapping[str, Any]], *, history_policy: HistoryPolicy | None = None,
    ) -> tuple[int, ...]:
        """Return the prompt token ids for ``messages`` as a tuple."""
        return tuple(self.render(messages, history_policy=history_policy).token_ids)

    def bridge(
        self,
        previous_prompt_ids: Sequence[int],
        previous_completion_ids: Sequence[int],
        messages: Sequence[Mapping[str, Any]],
        *,
        allow_full_render: bool = False,
        previous_images: tuple = (),
        history: HistoryWindow | None = None,
        history_policy: HistoryPolicy | None = None,
    ) -> BridgeResult:
        """Prove that a new prompt extends the original sampled token history.

        The new prompt is rendered once through the same pure-Python family
        encoder. ``EXTEND`` requires both a sampled family stop token and an
        exact ``previous_prompt + previous_completion`` prefix. Divergent
        histories may start a fresh ``FULL_RENDER`` branch only when explicitly
        permitted. Unterminated histories are always rejected because their
        partial assistant turn is not a trustworthy bridge. No token is
        synthesized to repair a rejected history.
        """
        previous_prompt = tuple(previous_prompt_ids)
        previous_completion = tuple(previous_completion_ids)
        if not previous_prompt:
            raise ValueError("previous_prompt_ids must be nonempty")
        if not previous_completion:
            raise ValueError("previous_completion_ids must be nonempty")
        rendered = self.render(messages, history=history, history_policy=history_policy)
        previous = (*previous_prompt, *previous_completion)
        candidate = rendered.token_ids
        prefix_len = 0
        for previous_id, candidate_id in zip(previous, candidate, strict=False):
            if previous_id != candidate_id:
                break
            prefix_len += 1

        if previous_completion[-1] not in self.stop_token_ids:
            return BridgeResult(
                action=BridgeAction.REJECT,
                prompt=None,
                prefix_len=prefix_len,
                reason="previous completion has no sampled family stop token",
            )
        from titaninfra.rl.vision import MEDIA_PAD, placeholder_ranges

        images = rendered.multimodal or ()
        if previous_images or images or MEDIA_PAD in previous:
            if (prefix_len != len(previous) or images[:len(previous_images)] != previous_images
                    or MEDIA_PAD in previous_completion):
                return BridgeResult(action=BridgeAction.REJECT, prompt=None, prefix_len=prefix_len,
                                    reason='multimodal history changed')
            placeholder_ranges(previous_prompt, previous_images)
            placeholder_ranges(candidate[prefix_len:], images[len(previous_images):])
        if prefix_len == len(previous):
            return BridgeResult(
                action=BridgeAction.EXTEND,
                prompt=rendered,
                prefix_len=prefix_len,
            )
        if allow_full_render:
            rewrite = None
            if history_policy is not None:
                from titaninfra.rl.agent.trajectory import HistoryRewriteProof

                rewrite = HistoryRewriteProof.create(
                    before_tokens=previous,
                    after_tokens=tuple(candidate),
                    policy=history_policy,
                )
            return BridgeResult(
                action=BridgeAction.FULL_RENDER,
                prompt=rendered,
                prefix_len=0,
                reason=(f"history_policy rewrite after token prefix divergence at offset {prefix_len}"
                        if rewrite is not None else
                        f"token prefix diverged at offset {prefix_len}; starting a new branch"),
                history_rewrite=rewrite,
            )
        return BridgeResult(
            action=BridgeAction.REJECT,
            prompt=None,
            prefix_len=prefix_len,
            reason=f"token prefix diverged at offset {prefix_len}",
        )

    def detokenize(self, token_ids: Sequence[int]) -> str:
        """Map sampled token ids back to text via the wrapped tokenizer."""
        return self._tokenizer.decode(list(token_ids))

    _THINK_MARKERS = ("◁think▷", "◁/think▷")

    @classmethod
    def answer_text(cls, text: str) -> str:
        """Return only the final answer for scoring, leaving sampled tokens untouched."""
        opening, closing = cls._THINK_MARKERS
        if opening not in text and closing not in text:
            return text
        if not text.startswith(opening) or text.count(opening) != 1 or text.count(closing) != 1:
            return ""
        return text.partition(closing)[2]

    def supervision_spans(self, ids, parsed):
        from titaninfra.data.sft.types import SegKind, completion_span

        text = parsed.content
        if any(marker in text for marker in ("<tool_call>", "</tool_call>", "◁tool", "<|tool", "<tool_response>")):
            raise ValueError("Kimi-VL has no verified tool spans")
        opening, closing = self._THINK_MARKERS
        if "\ufffd" in text:
            raise ValueError("ambiguous UTF-8 in sampled Kimi completion")
        if opening not in text and closing not in text:
            return parsed.token_spans
        if not text.startswith(opening) or text.count(opening) != 1 or text.count(closing) != 1:
            raise ValueError("incomplete or ambiguous Kimi thinking span")
        prefix, _, suffix = text.partition(closing)
        prefix += closing
        end = parsed.token_spans[0].end
        lo, hi = 1, end
        while lo < hi:
            mid = (lo + hi) // 2
            if self._tokenizer.decode(list(ids[:mid])).startswith(prefix):
                hi = mid
            else:
                lo = mid + 1
        if (self._tokenizer.decode(list(ids[:lo])) != prefix
                or self._tokenizer.decode(list(ids[lo:end])) != suffix):
            raise ValueError("Kimi thinking boundary does not align with sampled tokens")
        spans = [completion_span(0, lo, SegKind.THINKING)]
        if lo < end:
            spans.append(completion_span(lo, end, SegKind.CONTENT))
        return (*spans, *parsed.token_spans[1:])

    def parse_completion(
        self,
        token_ids: Sequence[int],
        finish_reason: str,
        context: Any = None,
    ) -> ParsedCompletion:
        parsed = super().parse_completion(token_ids, finish_reason, context=context)
        return ParsedCompletion(
            parsed.content, parsed.stop_token_id, parsed.finish_reason, parsed.diagnostics, parsed.token_spans
        )
