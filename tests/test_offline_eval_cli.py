from __future__ import annotations

import ast
from pathlib import Path

from click.testing import CliRunner


def test_cli():
    from titaninfra.eval.cli import main

    r = CliRunner()
    assert r.invoke(main, ["run", "--help"]).exit_code == 0
    assert r.invoke(main, ["run", "--limit", "0"]).exit_code == 2
    assert r.invoke(main, ["compare"]).exit_code == 2


def test_guard():
    forbidden = {"torch", "torchtitan", "datasets", "vllm", "math_verify", "transformers"}
    for p in Path("titaninfra/eval").glob("*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert not ast.unparse(node.func).endswith("apply_chat_template")
        pending = list(tree.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in forbidden
            if isinstance(node, ast.Import):
                assert not forbidden.intersection(a.name.split(".")[0] for a in node.names)
            pending.extend(ast.iter_child_nodes(node))
