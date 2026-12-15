import ast
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from titaninfra.rl import gym
from titaninfra.rl.environments.message import ToolCallError
from titaninfra.rl.gym.tools import SEARCH_SYSTEM_PROMPT, TOOL_MATH_SYSTEM_PROMPT, calculator, make_search_tool
from titaninfra.rl.types import Sample

_ROOT = Path(__file__).resolve().parents[2]


def test_core_does_not_import_examples():
    violations = []
    for path in sorted((_ROOT / "titaninfra").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            if any(name.partition(".")[0] == "examples" for name in modules):
                violations.append(f"{path.relative_to(_ROOT)}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, "\n".join(violations)


def test_gym_without_examples():
    script = dedent("""
        import asyncio
        import json
        import sys

        sys.path.insert(0, sys.argv[1])
        def assert_isolated():
            assert not [name for name in sys.modules if name.partition(".")[0] == "examples"]

        assert_isolated()
        from titaninfra.rl.gym import RLGym
        from titaninfra.rl.gym.config import ArithmeticConfig, SearchConfig
        from titaninfra.rl.gym.tasks import build_task

        async def run(sample, name, arguments, expected, answer):
            assert_isolated()
            env = RLGym()
            try:
                assert (await env.init(sample)).messages == sample.messages
                call = json.dumps({"name": name, "arguments": arguments})
                step = await env.step({"role": "assistant", "content": call})
                assert not step.done
                assert step.messages == ({"role": "user", "content": f"Observation: {expected}"},)
                assert (await env.step({"role": "assistant", "content": answer})).done
            finally:
                await env.close()
            assert_isolated()

        arithmetic = build_task("arithmetic", ArithmeticConfig(), seed=0, index=0)
        asyncio.run(run(arithmetic, "calculator", {"expression": "15/60"}, "0.25", "0.25"))
        search = build_task("search", SearchConfig(), seed=0, index=0)
        asyncio.run(run(search, "search", {"query": "Eiffel Tower"}, "The Eiffel Tower is in Paris.", "Paris"))
    """)
    subprocess.run([sys.executable, "-I", "-c", script, str(_ROOT)], check=True, timeout=60)


def test_tool_exports():
    from examples.rl import kimi_search_qa, kimi_tool_math

    assert kimi_tool_math.tool_math_messages is gym.tool_math_messages
    assert kimi_search_qa.search_qa_messages is gym.search_qa_messages
    assert kimi_tool_math.SYSTEM_PROMPT == TOOL_MATH_SYSTEM_PROMPT == gym.TOOL_MATH_SYSTEM_PROMPT
    assert kimi_search_qa.SYSTEM_PROMPT == SEARCH_SYSTEM_PROMPT == gym.SEARCH_SYSTEM_PROMPT
    assert kimi_tool_math.calculator is calculator is gym.calculator
    assert kimi_search_qa.make_search_tool is make_search_tool is gym.make_search_tool


def test_calculator():
    assert calculator({"expression": " -(2 - 8) * 7 "}) == "42"
    assert calculator({"expression": "(1000-24)/7"}) == "139.42857142857142"


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("1/0", "division by zero"),
        ("abs(-1)", "unsupported expression element: Call"),
        ("1" * 129, "expression is too long"),
        ("+".join(["1"] * 22), "too many operations"),
        ("1e100*2", "intermediate result magnitude exceeds"),
    ],
)
def test_invalid_expression(expression, error):
    with pytest.raises(ToolCallError, match=error):
        calculator({"expression": expression})


def test_search():
    sample = Sample(
        sample_id="tower",
        messages=({"role": "user", "content": "Where is the Eiffel Tower?"},),
        metadata={"context": "Paris"},
    )
    search = make_search_tool([sample])
    assert search({"query": "eiffel"}) == "Paris"
    assert search({"query": "the moon"}) == "No matching documents."
