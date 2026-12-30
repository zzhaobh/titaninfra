"""Contracts for the offline, task-independent precision helpers."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

from titaninfra.diagnostics.precision import compare_values, pool_errors, summarize_deltas

ROOT = Path(__file__).resolve().parents[1]


def test_generic_comparison_uses_the_callers_units_and_returns_no_verdict():
    stats = compare_values([1.0, 2.0, 3.0], [1.0, 2.125, 2.5], atol=0.125)
    assert (stats.count, stats.different, stats.over) == (3, 2, 1)
    assert stats.mae == pytest.approx(0.625 / 3)
    assert stats.max_abs == 0.5 and stats.over_fraction == pytest.approx(1 / 3)
    assert stats.mean_excess == stats.max_excess == 0.375
    assert not hasattr(stats, "verdict")


def test_uneven_partitions_and_empty_shards_match_a_single_comparison():
    groups = [[], [0, 0, 0, 0.25], [-0.5, 0.75]]
    pooled = pool_errors((summarize_deltas(row, atol=0.25) for row in groups), atol=0.25)
    assert pooled == summarize_deltas((x for row in groups for x in row), atol=0.25)
    empty = pool_errors([], atol=0.25)
    assert empty.count == 0 and empty.mae is empty.over_fraction is empty.max_excess is None


def test_incompatible_inputs_are_never_truncated_or_silently_pooled():
    with pytest.raises(ValueError, match="shorter"):
        compare_values([1, 2], [1], atol=0.01)
    with pytest.raises(ValueError, match="different absolute tolerances"):
        pool_errors([summarize_deltas([0.0], atol=0.01)], atol=0.1)


@pytest.mark.parametrize("bad", [-1, True, float("nan"), float("inf")])
def test_invalid_tolerance_is_rejected_even_for_empty_inputs(bad):
    with pytest.raises(ValueError, match="atol"):
        summarize_deltas([], atol=bad)


def test_training_code_does_not_import_development_diagnostics():
    package = ROOT / "titaninfra"
    violations = []
    for path in package.rglob("*.py"):
        if path.relative_to(package).parts[0] in ("diagnostics", "tools"):
            continue
        source = path.read_text(encoding="utf-8")
        if "diagnostics" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                parent = ".".join(path.parent.relative_to(ROOT).parts)
                module = resolve_name("." * node.level + (node.module or ""), parent)
                # The public eval API re-exports the offline checks for existing recipes.
                if path == package / "eval/pretrain_checks.py" and module == "titaninfra.diagnostics.training_checks":
                    assert all(alias.name == alias.asname and not alias.name.startswith("_") for alias in node.names)
                    continue
                names = [f"{module}.{alias.name}" for alias in node.names]
            else:
                continue
            if any(name == "titaninfra.diagnostics" or name.startswith("titaninfra.diagnostics.") for name in names):
                violations.append((str(path.relative_to(ROOT)), node.lineno))
    assert not violations


def test_monitoring_and_offline_checks_load_independently():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
import titaninfra.monitoring
assert "titaninfra.diagnostics" not in sys.modules
import titaninfra.diagnostics.score_drift
import titaninfra.diagnostics.training_checks
assert not {"torch", "vllm", "torchtitan", "titaninfra.trainer"}.intersection(sys.modules)
""",
        ],
        cwd=ROOT,
        check=True,
    )
