"""Exercise task pairing at the production config, dataset and worker seams."""

import asyncio
import inspect
import io
import json

import pytest
from PIL import Image

from examples.rl import kimi_geometry3k, kimi_gsm8k_tool, kimi_search_qa, kimi_vlm_grpo
from titaninfra.config import RLConfig
from titaninfra.rl.datasets import geometry3k, gsm8k_tool, squad_search
from titaninfra.rl.runtime.monarch import _resolve_rubric_callables, _resolve_trusted_path
from titaninfra.rl.trainer import _fixed_batch_samples, _resolve_dataset_iterator, _skip_samples
from titaninfra.rl.types import Completion

TASKS = ("geometry", "grid", "calculator", "search")


def _recipe(name):
    kwargs = dict(dump_folder="/outputs/run", ckpt_subdir="checkpoints")
    return {
        "geometry": kimi_geometry3k.build_config,
        "grid": kimi_vlm_grpo.build_config,
        "calculator": lambda: kimi_gsm8k_tool.make_kimi_gsm8k_tool_config(**kwargs),
        "search": lambda: kimi_search_qa.make_kimi_search_qa_config(**kwargs),
    }[name]()


@pytest.fixture
def sources(monkeypatch):
    png = io.BytesIO()
    Image.new("RGB", (28, 28), "red").save(png, "PNG")

    def row(question):
        return {"problem": "<image>" + question, "images": [{"bytes": png.getvalue()}], "answer": "3"}

    rows = {"train": [row("x?"), row("x?"), row("y?")], "test": [row("z?")], "validation": [row("w?")]}
    monkeypatch.setattr(geometry3k, "_rows", lambda root, split: iter(rows[split]))
    monkeypatch.setattr(
        gsm8k_tool,
        "load_gsm8k_rows",
        lambda split, revision: [
            {"question": question, "answer": "Half <<1/2=0.5>> then round.\n#### 1"} for question in ("One?", "Two?")
        ],
    )
    corpus = [
        {
            "id": city,
            "context": f"{city} has {item}.",
            "question": f"Where is {item}?",
            "answers": {"text": [city], "answer_start": [0]},
        }
        for city, item in (("Paris", "Eiffel"), ("London", "Big Ben"))
    ]
    monkeypatch.setattr(squad_search, "load_squad_rows", lambda split, revision: list(corpus))
    return corpus


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("field", ["factory", "rubric", "dataset_kwargs", "dataset"])
def test_reject_crossed_pair_before_loading(name, field):
    data = _recipe(name).model_dump()
    other = _recipe({"geometry": "grid", "grid": "geometry", "calculator": "search", "search": "calculator"}[name])
    if field == "rubric":
        data[field] = other.rubric.model_dump()
    elif field == "dataset_kwargs":
        data["environment"][field] = {"split": "test"}
    elif field == "factory":
        data["environment"][field] = _recipe("search" if name != "search" else "calculator").environment.factory
    else:
        data["environment"][field] = other.environment.dataset
    with pytest.raises(ValueError, match="task pair"):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("name", TASKS)
def test_resolved_pair_and_cursor(name, sources):
    from titaninfra.rl.task_pair import resolve_task_pair, verify_task_pair

    config = RLConfig.model_validate_json(_recipe(name).model_dump_json())
    pair = resolve_task_pair(config)
    verify_task_pair(config, pair.digest)
    env = config.environment
    iterator = _resolve_dataset_iterator(env.dataset, env.dataset_kwargs)
    first, second = next(iterator), next(iterator)
    assert pair.content["sample_ids"][:2] == [first.sample_id, second.sample_id]
    if env.dataset_mode == "fixed_batch":
        # Resume counts prompt slots but rematerializes the same unique batch.
        assert _fixed_batch_samples(config) == (first, second)
        assert pair.content["dataset_seed"] == 0
    else:
        restored = _resolve_dataset_iterator(env.dataset, env.dataset_kwargs)
        _skip_samples(restored, 1, env.dataset)
        assert next(restored) == second
    if name == "geometry":
        assert pair.content["exclusions"][0]["sample_id"] == "geometry3k:train:1"
    if name in ("grid", "geometry"):
        assert [block["type"] for block in first.messages[0]["blocks"]] == ["image", "text"]

    async def exercise():
        session = _resolve_trusted_path(env.factory, what="factory")()
        try:
            assert (await session.init(first)).messages == first.messages
            if name in ("search", "calculator"):
                if name == "calculator":
                    arguments = {"expression": first.metadata["expression"]}
                    observation = "0.5"
                else:
                    arguments = {"query": first.messages[-1]["content"]}
                    observation = first.metadata["context"]
                tool = json.dumps({"name": name, "arguments": arguments})
                step = await session.step({"role": "assistant", "content": tool})
                assert not step.done and step.messages[0]["content"] == "Observation: " + observation
            good, wrong = {
                "geometry": (r"\boxed{7} \boxed{3}", "3"),
                "grid": ("4", r"\boxed{4}"),
                "calculator": ("0.5", "1"),
                "search": (first.metadata.get("references", [""])[0], "Unknown"),
            }[name]
            assert (await session.step({"role": "assistant", "content": good})).done
            reward, group = _resolve_rubric_callables(config)
            assert group is None
            for text, expected in ((good, 1.0), (wrong, 0.0)):
                completion = Completion((1,), (-0.5,), "stop", 0, {"role": "assistant", "content": text}, "q")
                result = reward(first, completion)
                if inspect.isawaitable(result):
                    result = await result
                assert getattr(result, "reward", result) == expected
        finally:
            await session.close()

    asyncio.run(exercise())


def test_content_identity_ignores_mounts_but_detects_runtime_seed_and_source_changes(sources):
    from titaninfra.rl.task_pair import resolve_task_pair, verify_task_pair

    config = _recipe("geometry")
    digest = resolve_task_pair(config).digest
    data = config.model_dump()
    for section in ("environment", "evaluation"):
        data[section]["dataset_kwargs"]["path"] = "/other/mount"
    verify_task_pair(RLConfig.model_validate(data), digest)
    data["evaluation"]["seed"] += 1
    with pytest.raises(ValueError, match="task pair"):
        verify_task_pair(RLConfig.model_validate(data), digest)
    with pytest.raises(ValueError, match="task pair"):
        verify_task_pair(config, digest, runtime_identity={"processor": "changed"})
    search = _recipe("search")
    original = resolve_task_pair(search).digest
    sources[0]["context"] += " Extra passage text."
    with pytest.raises(ValueError, match="task pair"):
        verify_task_pair(search, original)


@pytest.mark.parametrize("name", ["calculator", "search"])
def test_tool_binding_cannot_be_removed_or_forged(name):
    from titaninfra.rl.task_pair import resolve_task_pair

    data = _recipe(name).model_dump()
    declaration = data.pop("task_pair")
    with pytest.raises(ValueError, match="task pair"):
        resolve_task_pair(RLConfig.model_validate(data))
    data["task_pair"] = dict(declaration, tool="search" if name == "calculator" else "calculator")
    with pytest.raises(ValueError, match="task pair"):
        resolve_task_pair(RLConfig.model_validate(data))


def test_custom_recipe_stays_lazy():
    from titaninfra.rl.task_pair import resolve_task_pair

    data = _recipe("search").model_dump()
    del data["task_pair"]
    data["environment"]["dataset"] = "not_installed:tasks"
    assert resolve_task_pair(RLConfig.model_validate(data)) is None
