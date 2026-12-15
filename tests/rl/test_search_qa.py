"""SQuAD local-search environment and two-turn QA recipe contracts."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from titaninfra.rl.environments import ToolCallError
from titaninfra.rl.types import Sample


def _row(sample_id: str, context: str, question: str, answer: str) -> dict:
    return {
        "id": sample_id,
        "context": context,
        "question": question,
        "answers": {"text": [answer], "answer_start": [context.find(answer)]},
    }


def _rows():
    return [
        _row("paris", "The Eiffel Tower is in Paris.", "Where is the Eiffel Tower?", "Paris"),
        _row("python", "Python was created by Guido van Rossum.", "Who created Python?", "Guido van Rossum"),
        _row("bad-answer", "A passage without the answer.", "What is missing?", "Absent"),
        _row("overlong", "x" * 1700, "Overlong?", "x"),
    ]


def _adapter_module():
    from titaninfra.rl.datasets import squad_search

    return squad_search


def test_squad_search_adapter_keeps_context_out_of_prompt_and_preserves_provenance(monkeypatch):
    module = _adapter_module()
    monkeypatch.setattr(module, "load_squad_rows", lambda split, revision: copy.deepcopy(_rows()))

    samples = list(module.SQuADSearchDataset.Config(split="train", max_samples=2).build())

    assert len(samples) == 2
    assert samples[0].sample_id == "paris"
    assert samples[0].messages == (
        {"role": "user", "content": "Where is the Eiffel Tower?"},
    )
    assert samples[0].metadata["context"] == "The Eiffel Tower is in Paris."
    assert samples[0].metadata["references"] == ["Paris"]
    assert samples[0].metadata["source"] == "rajpurkar/squad"
    assert samples[0].metadata["revision"] == module.SQUAD_REVISION
    assert samples[0].metadata["split"] == "train"
    assert all(
        sample.metadata["context"] not in str(sample.messages)
        for sample in samples
    )


def test_squad_search_adapter_rejects_insufficient_answerable_rows(monkeypatch):
    module = _adapter_module()
    monkeypatch.setattr(module, "load_squad_rows", lambda split, revision: [])
    with pytest.raises(RuntimeError, match="answerable"):
        list(module.SQuADSearchDataset.Config(split="train", max_samples=2).build())


def test_local_search_env_retrieves_by_query_and_validates_arguments():
    from examples.rl.kimi_search_qa import make_search_tool
    from titaninfra.rl.environments import LocalToolEnv

    samples = [
        Sample(
            sample_id="paris",
            messages=({"role": "user", "content": "Where is the Eiffel Tower?"},),
            metadata={"context": "The Eiffel Tower is in Paris.", "references": ["Paris"]},
        ),
        Sample(
            sample_id="python",
            messages=({"role": "user", "content": "Who created Python?"},),
            metadata={"context": "Python was created by Guido van Rossum.", "references": ["Guido van Rossum"]},
        ),
    ]
    search_tool = make_search_tool(samples)
    env = LocalToolEnv("search", search_tool)

    async def exercise():
        await env.init(samples[0])
        step = await env.step(
            {
                "role": "assistant",
                "content": '{"name":"search","arguments":{"query":"Eiffel Tower location"}}',
            }
        )
        assert step.done is False
        assert step.messages[0]["content"] == "Observation: The Eiffel Tower is in Paris."
        await env.close()

    asyncio.run(exercise())
    with pytest.raises(ToolCallError):
        search_tool({"query": ""})


def test_search_qa_recipe_uses_message_factory_and_qa_outcome_reward(monkeypatch):
    from examples.rl import kimi_search_qa

    raw = Sample(
        sample_id="paris",
        messages=({"role": "user", "content": "Where is the Eiffel Tower?"},),
        metadata={"context": "The Eiffel Tower is in Paris.", "references": ["Paris"]},
    )
    monkeypatch.setattr(
        kimi_search_qa,
        "SQuADSearchDataset",
        SimpleNamespace(
            Config=lambda **kwargs: SimpleNamespace(build=lambda: iter([raw]))
        ),
    )
    samples = list(kimi_search_qa.search_qa_dataset())
    rendered = str(samples[0].messages)
    assert "The Eiffel Tower is in Paris." not in rendered
    assert 'strict JSON' in rendered
    assert 'Observation:' in rendered
    assert '\\boxed' not in rendered

    config = kimi_search_qa.make_kimi_search_qa_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )
    assert config.environment.dataset == "examples.rl.kimi_search_qa:search_qa_dataset"
    assert config.environment.factory == "examples.rl.kimi_search_qa:make_environment"
    assert config.rubric.fn == "titaninfra.rl.rubrics.qa:qa_reward"
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.train.global_batch_size == 16
    assert config.train.steps == 2
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True


def test_search_qa_messages_explicit_eiffel_few_shot_matches_legacy_default():
    from examples.rl.kimi_search_qa import search_qa_messages

    question = "What is the capital of France?"
    legacy = search_qa_messages(question)
    explicit = search_qa_messages(
        question,
        few_shot={
            "question": "Which city contains the Eiffel Tower?",
            "query": "Eiffel Tower city",
            "context": "The Eiffel Tower is a landmark in Paris.",
            "references": ["Paris"],
        },
    )

    assert explicit == legacy
    # The pinned legacy dialog stays byte-identical, turn for turn.
    assert legacy[1]["content"] == "Which city contains the Eiffel Tower?"
    assert legacy[2]["content"] == (
        '{"name":"search","arguments":{"query":"Eiffel Tower city"}}'
    )
    assert legacy[3]["content"] == "Observation: The Eiffel Tower is a landmark in Paris."
    assert legacy[4]["content"] == "Paris"
    assert legacy[5] == {"role": "user", "content": question}


def test_search_qa_messages_renders_explicit_disjoint_few_shot():
    from examples.rl.kimi_search_qa import search_qa_messages

    messages = search_qa_messages(
        "Which city contains the Eiffel Tower?",
        few_shot={
            "question": "Which instrument measures atmospheric pressure?",
            "query": "barometer atmospheric pressure",
            "context": "A barometer measures atmospheric pressure.",
            "references": ["barometer"],
        },
    )

    assert messages[0]["role"] == "system"
    assert messages[1] == {
        "role": "user",
        "content": "Which instrument measures atmospheric pressure?",
    }
    assert messages[2] == {
        "role": "assistant",
        "content": '{"name":"search","arguments":{"query":"barometer atmospheric pressure"}}',
    }
    assert messages[3] == {
        "role": "user",
        "content": "Observation: A barometer measures atmospheric pressure.",
    }
    assert messages[4] == {"role": "assistant", "content": "barometer"}
    assert messages[5] == {
        "role": "user",
        "content": "Which city contains the Eiffel Tower?",
    }


def test_search_qa_messages_explicit_few_shot_defaults_query_to_question():
    from examples.rl.kimi_search_qa import search_qa_messages

    messages = search_qa_messages(
        "Which city contains the Eiffel Tower?",
        few_shot={
            "question": "Which instrument measures atmospheric pressure?",
            "context": "A barometer measures atmospheric pressure.",
            "references": ("barometer",),
        },
    )

    assert messages[2]["content"] == (
        '{"name":"search","arguments":{"query":"Which instrument measures atmospheric pressure?"}}'
    )


@pytest.mark.parametrize(
    "query",
    [
        'what is "pressure"',
        "50\\% barometer",
        "line1\nline2",
        "C:\\barometer",
    ],
)
def test_search_qa_messages_few_shot_query_serializes_as_strict_json(query):
    from examples.rl.kimi_search_qa import search_qa_messages

    messages = search_qa_messages(
        "Which city contains the Eiffel Tower?",
        few_shot={
            "question": "Which instrument measures atmospheric pressure?",
            "query": query,
            "context": "A barometer measures atmospheric pressure.",
            "references": ["barometer"],
        },
    )

    content = messages[2]["content"]
    assert isinstance(content, str)
    parsed = json.loads(content)
    assert parsed == {"name": "search", "arguments": {"query": query}}


def test_search_qa_messages_legacy_serialization_is_byte_identical():
    from examples.rl.kimi_search_qa import search_qa_messages

    legacy = search_qa_messages("Which city contains the Eiffel Tower?")
    assert legacy[2]["content"] == (
        '{"name":"search","arguments":{"query":"Eiffel Tower city"}}'
    )
    barometer = search_qa_messages(
        "Which city contains the Eiffel Tower?",
        few_shot={
            "question": "Which instrument measures atmospheric pressure?",
            "query": "barometer atmospheric pressure",
            "context": "A barometer measures atmospheric pressure.",
            "references": ["barometer"],
        },
    )
    assert barometer[2]["content"] == (
        '{"name":"search","arguments":{"query":"barometer atmospheric pressure"}}'
    )


@pytest.mark.parametrize(
    "few_shot",
    [
        {},
        {"question": ""},
        {"question": "Which instrument measures atmospheric pressure?"},
        {
            "question": "Which instrument measures atmospheric pressure?",
            "context": "",
        },
        {
            "question": "Which instrument measures atmospheric pressure?",
            "context": "A barometer measures atmospheric pressure.",
        },
        {
            "question": "Which instrument measures atmospheric pressure?",
            "context": "A barometer measures atmospheric pressure.",
            "references": [],
        },
        {
            "question": "Which instrument measures atmospheric pressure?",
            "context": "A barometer measures atmospheric pressure.",
            "references": ["barometer"],
            "query": "",
        },
    ],
)
def test_search_qa_messages_rejects_invalid_explicit_few_shot(few_shot):
    from examples.rl.kimi_search_qa import search_qa_messages

    with pytest.raises(ValueError, match="few_shot"):
        search_qa_messages("Which city contains the Eiffel Tower?", few_shot=few_shot)


def test_search_qa_dataset_keeps_legacy_eiffel_few_shot(monkeypatch):
    from examples.rl import kimi_search_qa

    raw = Sample(
        sample_id="paris",
        messages=({"role": "user", "content": "Where is the Eiffel Tower?"},),
        metadata={"context": "The Eiffel Tower is in Paris.", "references": ["Paris"]},
    )
    monkeypatch.setattr(
        kimi_search_qa,
        "SQuADSearchDataset",
        SimpleNamespace(Config=lambda **kwargs: SimpleNamespace(build=lambda: iter([raw]))),
    )

    (sample,) = tuple(kimi_search_qa.search_qa_dataset())

    assert sample.messages == kimi_search_qa.search_qa_messages("Where is the Eiffel Tower?")
    assert sample.messages[1]["content"] == "Which city contains the Eiffel Tower?"
