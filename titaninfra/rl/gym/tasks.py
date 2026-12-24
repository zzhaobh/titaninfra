"""Deterministic task generators with self-contained verifier metadata."""

from __future__ import annotations

import ast
from decimal import Decimal, localcontext
from random import Random
from typing import Any

from titaninfra.config import (
    ArithmeticConfig,
    DecimalArithmeticConfig,
    LegCountingConfig,
    SearchConfig,
    WordSortingConfig,
)
from titaninfra.config.gym import RL_GYM_VERSION, RLGymModel
from titaninfra.rl.environments.message import ToolCallError
from titaninfra.rl.gym.tools import calculator, search_qa_messages, tool_math_messages
from titaninfra.rl.types import Sample

ANIMAL_LEGS = {
    "snake": 0,
    "sea slug": 0,
    "jellyfish": 0,
    "flatworm": 0,
    "leech": 0,
    "chicken": 2,
    "bird": 2,
    "human": 2,
    "duck": 2,
    "dog": 4,
    "cat": 4,
    "cow": 4,
    "horse": 4,
    "lion": 4,
    "elephant": 4,
    "giraffe": 4,
    "tiger": 4,
    "deer": 4,
    "sheep": 4,
    "starfish": 5,
    "insect": 6,
    "ant": 6,
    "butterfly": 6,
    "beetle": 6,
    "bee": 6,
    "wasp": 6,
    "grasshopper": 6,
    "cricket": 6,
    "cockroach": 6,
    "praying mantis": 6,
    "firefly": 6,
    "spider": 8,
    "scorpion": 8,
    "crab": 10,
    "lobster": 10,
    "shrimp": 10,
    "woodlouse": 14,
}

_IRREGULAR_PLURALS = {"deer": "deer", "sheep": "sheep", "woodlouse": "woodlice"}


def plural_animal(animal: str, count: int) -> str:
    if count <= 1:
        return animal
    if animal in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[animal]
    if animal.endswith("y") and animal[-2] not in "aeiou":
        return f"{animal[:-1]}ies"
    if animal.endswith(("s", "x", "z", "ch", "sh")):
        return f"{animal}es"
    return f"{animal}s"


def _sample(
    *,
    kind: str,
    index: int,
    messages: tuple[dict[str, str], ...],
    answer: str,
    task_config: RLGymModel,
    difficulty: dict[str, Any],
    metadata: dict[str, Any],
) -> Sample:
    return Sample(
        sample_id=f"rl_gym-{kind}-{index:06d}",
        messages=messages,
        metadata={
            "kind": kind,
            "task_id": f"{kind}-{index:06d}",
            "source": "rl_gym",
            "source_dataset": kind,
            "source_index": index,
            "difficulty": difficulty,
            "env_version": RL_GYM_VERSION,
            "verifier_version": f"rl_gym/{RL_GYM_VERSION}",
            "task_config": task_config.model_dump(mode="json"),
            "answer": answer,
            "expected": answer,
            **metadata,
        },
    )


def _arithmetic_task(config: ArithmeticConfig, index: int) -> Sample:
    expression = config.expressions[index % len(config.expressions)]
    try:
        answer = calculator({"expression": expression})
    except (ToolCallError, ValueError) as exc:
        raise ValueError(f"invalid arithmetic expression {expression!r}: {exc}") from exc
    return _sample(
        kind="arithmetic",
        index=index,
        messages=tuple(tool_math_messages(f"Compute {expression}.")),
        answer=answer,
        task_config=config,
        difficulty={"mode": "fixed_expression"},
        metadata={"expression": expression},
    )


def _search_task(config: SearchConfig, index: int) -> Sample:
    task = config.tasks[index % len(config.tasks)]
    corpus = [{"question": item.question, "context": item.context} for item in config.tasks]
    return _sample(
        kind="search",
        index=index,
        messages=tuple(search_qa_messages(task.question, few_shot=config.few_shot.model_dump())),
        answer=task.references[0],
        task_config=config,
        difficulty={"mode": "local_lexical_search"},
        metadata={
            "question": task.question,
            "context": task.context,
            "references": list(task.references),
            "search_corpus": corpus,
        },
    )


def _grouped_expression(operands: list[str], operators: list[str], rng: Random) -> str:
    if len(operands) == 1:
        return operands[0]
    split = rng.randint(1, len(operands) - 1)
    left = _grouped_expression(operands[:split], operators[: split - 1], rng)
    right = _grouped_expression(operands[split:], operators[split:], rng)
    expression = f"{left}{operators[split - 1]}{right}"
    return f"({expression})" if rng.choice((True, False)) else expression


def _evaluate_decimal(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, (int, float)):
            return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_decimal(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = _evaluate_decimal(node.left)
        right = _evaluate_decimal(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError(f"unsupported decimal expression element: {type(node).__name__}")


def _decimal_task(config: DecimalArithmeticConfig, seed: int, index: int) -> Sample:
    rng = Random(seed + index)
    for _ in range(64):
        terms = rng.randint(config.min_terms, config.max_terms)
        operands = []
        decimal_places = []
        for _ in range(terms):
            places = rng.randint(config.min_num_decimal_places, config.max_num_decimal_places)
            value = Decimal(rng.randint(1, 10 * 10**places)).scaleb(-places)
            operands.append(f"{value:.{places}f}")
            decimal_places.append(places)
        operators = [rng.choice("+-*/") for _ in range(terms - 1)]
        expression = _grouped_expression(operands, operators, rng)
        try:
            with localcontext() as context:
                context.prec = config.precision
                answer = _evaluate_decimal(ast.parse(expression, mode="eval").body)
        except ArithmeticError:
            continue
        if not answer.is_finite():
            continue
        return _sample(
            kind="decimal_arithmetic",
            index=index,
            messages=(
                {
                    "role": "user",
                    "content": (
                        f"Compute {expression} to at most {config.precision} significant "
                        "digits. Reply with the final number."
                    ),
                },
            ),
            answer=str(answer),
            task_config=config,
            difficulty={
                "decimal_places": [
                    config.min_num_decimal_places,
                    config.max_num_decimal_places,
                ],
                "num_terms": [config.min_terms, config.max_terms],
            },
            metadata={
                "expression": expression,
                "decimal_places": max(decimal_places),
                "num_terms": terms,
                "tolerance": str(Decimal(1).scaleb(-config.max_num_decimal_places)),
            },
        )
    raise RuntimeError(f"could not generate a finite decimal task at index {index}")


def _leg_counting_task(config: LegCountingConfig, seed: int, index: int) -> Sample:
    rng = Random(seed + index)
    names = rng.sample(list(ANIMAL_LEGS), rng.randint(config.min_animals, config.max_animals))
    animals = {name: rng.randint(config.min_instances, config.max_instances) for name in names}
    total = sum(ANIMAL_LEGS[name] * count for name, count in animals.items())
    description = ", ".join(f"{count} {plural_animal(name, count)}" for name, count in animals.items())
    return _sample(
        kind="leg_counting",
        index=index,
        messages=(
            {
                "role": "user",
                "content": f"How many legs are there in total if you have {description}?",
            },
        ),
        answer=str(total),
        task_config=config,
        difficulty={
            "num_animals": [config.min_animals, config.max_animals],
            "num_instances": [config.min_instances, config.max_instances],
        },
        metadata={"animals": animals, "total_legs": total},
    )


def _word_sorting_task(config: WordSortingConfig, seed: int, index: int) -> Sample:
    rng = Random(seed + index)
    vocabulary = sorted(
        {word for word in config.vocabulary if config.min_word_length <= len(word) <= config.max_word_length}
    )
    if len(vocabulary) < config.max_words:
        raise ValueError(f"word_sorting has {len(vocabulary)} eligible words, fewer than max_words={config.max_words}")
    words = rng.sample(vocabulary, rng.randint(config.min_words, config.max_words))
    if config.transformation == "lowercase":
        words = [word.lower() for word in words]
    elif config.transformation == "uppercase":
        words = [word.upper() for word in words]
    elif config.transformation == "randomcase":
        words = [
            "".join(char.upper() if rng.choice((True, False)) else char.lower() for char in word) for word in words
        ]
    direction = rng.choice(("ascending", "descending"))
    sorted_words = sorted(words, reverse=direction == "descending")
    return _sample(
        kind="word_sorting",
        index=index,
        messages=(
            {
                "role": "user",
                "content": (
                    f"Sort these words in {direction} ASCII/Unicode order and return "
                    f"only a comma-separated list: {', '.join(words)}"
                ),
            },
        ),
        answer=", ".join(sorted_words),
        task_config=config,
        difficulty={
            "num_words": [config.min_words, config.max_words],
            "word_length": [config.min_word_length, config.max_word_length],
        },
        metadata={
            "transformed_words": words,
            "sorted_words": sorted_words,
            "direction": direction,
        },
    )


def build_task(kind: str, config: RLGymModel, *, seed: int, index: int) -> Sample:
    if kind == "curriculum":
        from titaninfra.rl.gym.curriculum import invoice

        return invoice(config, seed, index)
    if kind == "arithmetic":
        return _arithmetic_task(config, index)
    if kind == "search":
        return _search_task(config, index)
    if kind == "decimal_arithmetic":
        return _decimal_task(config, seed, index)
    if kind == "leg_counting":
        return _leg_counting_task(config, seed, index)
    if kind == "word_sorting":
        return _word_sorting_task(config, seed, index)
    raise ValueError(f"unsupported rl_gym task kind {kind!r}")


__all__ = ["ANIMAL_LEGS", "build_task", "plural_animal"]
