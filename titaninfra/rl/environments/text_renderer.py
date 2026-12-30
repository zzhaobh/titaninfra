"""Single-turn RL text rendering against local DeepSeek and Qwen3.5 snapshots."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from titaninfra.config import RendererConfig
from titaninfra.data.schema import TextBlock, ThinkingBlock
from titaninfra.data.sft.encoders.qwen3 import special_id
from titaninfra.data.sft.types import ParseContext, ParsedCompletion, RenderedPrompt
from titaninfra.rl.environments.renderer import FamilyMessageRenderer

# Hash the selected local template, including a possible chat_template.jinja
# override. The upstream files and tokenizer_config.json differ by a final LF.
_V3_TEMPLATE = "3b8267e54b67df6500f231ffa969955cc9d26b3444a291ced4eb96ca7d3ca1ea"
_QWEN_TEMPLATES = {
    # Qwen/Qwen3.5-2B and 0.8B start with an empty thinking envelope.
    "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80": False,
    # Qwen/Qwen3.5-9B and the other larger variants open the envelope.
    "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715": True,
}


def _template_digest(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        raise ValueError("Expected one local chat template")
    return hashlib.sha256(template.rstrip("\n").encode()).hexdigest()


class SingleTurnTextRenderer(FamilyMessageRenderer):
    """Reuse native encoders and parse the original sampled IDs without re-tokenizing."""

    def __init__(self, tokenizer: Any, family: str) -> None:
        expected = RendererConfig(family=family).text_stop_token_ids
        if not expected:
            raise ValueError(f"Unsupported single-turn text renderer {family!r}")
        super().__init__(tokenizer, family)
        if self.stop_token_ids != expected or tokenizer.eos_token_id != expected[0]:
            raise ValueError(f"{family} tokenizer disagrees with the family stop tokens")
        self._thinking_open = family == "deepseek_v4"
        self._suffix = ""
        if family == "qwen3_5":
            digest = _template_digest(tokenizer)
            if digest not in _QWEN_TEMPLATES or special_id(tokenizer, "<|im_start|>") != 248045:
                raise ValueError("Expected a supported Qwen3.5 chat template and tokenizer")
            self._thinking_open = _QWEN_TEMPLATES[digest]
            self._suffix = "<think>\n" if self._thinking_open else "<think>\n\n</think>\n\n"
        else:
            for marker, token_id in (
                ("<｜begin▁of▁sentence｜>", 0),
                ("<｜User｜>", 128803),
                ("<｜Assistant｜>", 128804),
            ):
                if special_id(tokenizer, marker) != token_id:
                    raise ValueError(f"Unexpected {family} role marker")
            if family == "deepseek_v3" and _template_digest(tokenizer) != _V3_TEMPLATE:
                raise ValueError("Expected the DeepSeek-V3 chat template")
            if family == "deepseek_v4":
                # DeepSeek-V4 ships encoding_dsv4.py. Use the native encoder
                # in thinking mode, never import code from the snapshot.
                special_id(tokenizer, "｜DSML｜")
        if family != "deepseek_v3":
            expected_think = (248068, 248069) if family == "qwen3_5" else (128821, 128822)
            if tuple(special_id(tokenizer, marker) for marker in ("<think>", "</think>")) != expected_think:
                raise ValueError(f"Unexpected {family} thinking markers")
        self._suffix_ids = tuple(tokenizer.encode(self._suffix, add_special_tokens=False)) if self._suffix else ()

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        history=None,
        history_policy=None,
    ) -> RenderedPrompt:
        if history is not None or history_policy is not None:
            raise ValueError("Single-turn text prompts do not accept history")
        if any(not isinstance(m, Mapping) for m in messages) or tuple(m.get("role") for m in messages) not in (
            ("user",),
            ("system", "user"),
        ):
            raise ValueError("Expected an optional system message followed by one user message")
        clean = []
        for message in messages:
            text = message.get("content")
            if set(message) != {"role", "content"} or not isinstance(text, str) or not text.strip():
                raise ValueError("Expected nonempty plain text without tools, images or extra fields")
            if self.family == "qwen3_5":
                text = text.strip()
                if (
                    message["role"] == "user"
                    and text.startswith("<tool_response>")
                    and text.endswith("</tool_response>")
                ):
                    raise ValueError("A tool response cannot start a Qwen3.5 text rollout")
            clean.append({"role": message["role"], "content": text})
        prompt = super().render(clean)
        if not self._suffix_ids:
            return prompt
        # The shared Qwen3.5 SFT encoder stops at the ChatML assistant header.
        # The native generation trailer also includes the template's thinking
        # prefix. It belongs to the prompt, never to sampled policy actions.
        if prompt.receipt.generation_trailer != "<|im_start|>assistant\n":
            raise ValueError("Unexpected Qwen3.5 assistant prefix")
        ids = (*prompt.token_ids, *self._suffix_ids)
        spans = (*prompt.token_spans[:-1], replace(prompt.token_spans[-1], end=len(ids)))
        receipt = replace(
            prompt.receipt,
            renderer="titaninfra.rl.environments.text_renderer/qwen3_5-v1",
            generation_trailer=prompt.receipt.generation_trailer + self._suffix,
            options={**prompt.receipt.options, "generation_start": len(ids), "thinking_open": self._thinking_open},
        )
        return replace(prompt, token_ids=ids, receipt=receipt, token_spans=spans)

    def parse_completion(
        self, token_ids: Sequence[int], finish_reason: str, context: ParseContext | None = None
    ) -> ParsedCompletion:
        context = context or ParseContext()
        if context.thinking_open is not None and context.thinking_open != self._thinking_open:
            raise ValueError("Parse context conflicts with the pinned prompt")
        parsed = super().parse_completion(token_ids, finish_reason, replace(context, thinking_open=self._thinking_open))
        if any(not isinstance(block, (TextBlock, ThinkingBlock)) for block in parsed.message.blocks):
            raise ValueError("Single-turn text rollouts cannot execute tool calls")
        return parsed

    def bridge(self, *args, **kwargs):
        raise ValueError("Single-turn text rollouts cannot extend a conversation")


def build_text_renderer(hf_ckpt_path: str | Path, family: str) -> SingleTurnTextRenderer:
    """Resolve the renderer from the same local assets on the trainer and generator."""
    from titaninfra.data.sft_utils import load_tokenizer

    root = Path(hf_ckpt_path)
    config = json.loads((root / "config.json").read_bytes())
    model_type = config.get("model_type")
    if family == "qwen3_5":
        if (
            model_type not in ("qwen3_5", "qwen3_5_moe")
            or config.get("text_config", {}).get("model_type") != model_type + "_text"
        ):
            raise ValueError("Expected a Qwen3.5 dense or MoE model configuration")
        config = config["text_config"]
    elif model_type != family or family not in ("deepseek_v3", "deepseek_v4"):
        raise ValueError("Snapshot model type does not match the renderer family")
    tokenizer = load_tokenizer(str(root), local_files_only=True, trust_remote_code=False)
    renderer = SingleTurnTextRenderer(tokenizer, family)
    # Qwen3.5 text_config names endoftext. Its tokenizer names im_end and
    # generation_config accepts both. DeepSeek uses one EOS throughout.
    eos = config.get("eos_token_id")
    if type(eos) is not int or eos != renderer.stop_token_ids[-1]:
        raise ValueError(f"{family} model and renderer disagree on stop tokens")
    generation_path = root / "generation_config.json"
    if generation_path.is_file():
        stops = json.loads(generation_path.read_bytes()).get("eos_token_id")
        stops = (stops,) if type(stops) is int else stops
        if (
            not isinstance(stops, (list, tuple))
            or any(type(t) is not int for t in stops)
            or tuple(stops) != renderer.stop_token_ids
        ):
            raise ValueError(f"{family} generation config disagrees with renderer stop tokens")
    return renderer
