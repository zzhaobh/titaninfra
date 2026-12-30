"""Two-turn Kimi-VL grid tools with per-sibling, private answer verification."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from titaninfra.data.schema import ToolResultBlock, ToolUseBlock
from titaninfra.monitoring.resources import phase
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.gym.image_qa import image_qa_dataset
from titaninfra.rl.types import RolloutStatus, Sample, SessionScore

_PROMPT = (
    "Pick one tool to reveal a second grid. Reply with just "
    '{"name":"left","arguments":{}} or {"name":"right","arguments":{}}. '
    "Wait for its result before counting."
)


def image_tool_dataset(count: int = 64) -> Iterator[Sample]:
    """One visible grid and two different choices, derived from the image QA dataset."""
    grids = image_qa_dataset(count + 2)
    first, left = next(grids), next(grids)
    for right in grids:
        prompt = [first.messages[0]["blocks"][0], {"type": "text", "text": _PROMPT}]
        tools = {
            name: {"grid": sample.messages[0]["blocks"][0], "answer": sample.metadata["answer"]}
            for name, sample in (("left", left), ("right", right))
        }
        yield Sample(
            "tools-" + first.sample_id,
            ({"role": "user", "blocks": prompt},),
            {"first": first.metadata["answer"], "tools": tools},
        )
        first, left = left, right


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in tool call")
    return fields


@dataclass(frozen=True, slots=True)
class _GridTool:
    name: str
    png: str
    answer: int

    async def invoke(self, call: ToolUseBlock) -> tuple[ToolResultBlock, str]:
        if call.name != self.name or call.input:
            raise ValueError("wrong grid tool dispatch")
        text = f"Tool {self.name} returned this grid. Count red squares in both grids combined. Reply with one integer."
        return ToolResultBlock(call.id, text), self.png


class ImageToolEnv:
    """One JSON action, one visual observation and one answer per sibling."""

    def __init__(self) -> None:
        self._session: str | None = None
        self._sample_id: str | None = None
        self._tools: dict[str, _GridTool] = {}
        self._selected: str | None = None
        self._observation_sha256: str | None = None
        self._answer: int | None = None
        self._first = 0
        self._turns = 0
        self._terminal = False
        self._closed = False

    def bind_session(self, session_id: str) -> None:
        if self._closed or self._session is not None or self._sample_id is not None:
            raise RuntimeError("image tool session already bound")
        self._session = session_id

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed or self._sample_id is not None:
            raise RuntimeError("image tool session cannot be reused")
        self._sample_id = env_input.sample_id
        self._first = env_input.metadata["first"]
        for name in ("left", "right"):
            tool = env_input.metadata["tools"][name]
            source = tool["grid"]["source"]
            if source["type"] != "base64":
                raise RuntimeError("expected an inline PNG")
            self._tools[name] = _GridTool(name, source["data"], tool["answer"])
        return EnvInit(env_input.messages)

    async def step(self, assistant_message: Mapping[str, Any]) -> EnvStep:
        if self._closed or self._sample_id is None or self._terminal:
            raise RuntimeError("inactive image tool session")
        self._turns += 1
        text = KimiVLRenderer.answer_text(assistant_message["content"]).strip()
        if self._turns == 2:
            self._terminal = True
            if not re.fullmatch(r"[0-9]{1,2}", text):
                return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
            self._answer = int(text)
            return EnvStep(done=True)

        try:
            action = json.loads(text, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            self._terminal = True
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE, tool_event="parse")
        if (
            not isinstance(action, dict)
            or action.keys() != {"name", "arguments"}
            or action["name"] not in ("left", "right")
            or action["arguments"] != {}
        ):
            self._terminal = True
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE, tool_event="schema")

        tool = self._tools[action["name"]]
        call = ToolUseBlock(f"{self._session or self._sample_id}-turn-0", tool.name, action["arguments"])
        try:
            with phase("tool.call", tool=tool.name, tool_calls=1):
                result, png = await tool.invoke(call)
            if result.tool_use_id != call.id or result.is_error or not result.text or not png or png != tool.png:
                raise ValueError("missing or mismatched image tool result")
            # The grid dataset supplies the same RGB PNG representation as the Kimi renderer.
            self._observation_sha256 = hashlib.sha256(base64.b64decode(png, validate=True)).hexdigest()
        except Exception:
            self._terminal = True
            return EnvStep(
                done=True,
                status=RolloutStatus.ERROR_INFRA,
                tool_event="failure",
                infra_error="image tool execution failed",
            )
        self._selected = tool.name
        # Kimi-VL renders images in user messages. This continues the same query.
        blocks = [
            {"type": "text", "text": result.text},
            {"type": "image", "source": {"type": "base64", "data": png}},
        ]
        return EnvStep(({"role": "user", "blocks": blocks},), user_query=False, tool_event="success")

    async def score_session(self, session_id: str, policy_version: int) -> SessionScore:
        if self._closed or self._sample_id is None or not self._terminal or self._session not in (None, session_id):
            raise RuntimeError("image tool score outside its terminal session")
        score = 0.0
        target = None
        if self._selected is not None and self._answer is not None:
            target = self._first + self._tools[self._selected].answer
            score = 1.0 / (1 + abs(self._answer - target))
        state = [session_id, self._sample_id, policy_version, self._turns, self._selected, self._answer, target]
        if self._observation_sha256 is not None:
            state.append(self._observation_sha256)
        digest = hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()
        return SessionScore(
            session_id,
            self._sample_id,
            policy_version,
            self._turns,
            score,
            digest,
            observation_sha256=self._observation_sha256,
        )

    async def close(self) -> None:
        self._closed = True
        self._tools.clear()
