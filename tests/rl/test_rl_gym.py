"""Contracts for the project-owned, deterministic RL gym."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from titaninfra.rl.types import Completion, RolloutStatus, Sample


def _completion(text: str, request_id: str = "completion") -> Completion:
    return Completion(
        token_ids=(1,),
        behavior_logprobs=(-0.1,),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": text},
        request_id=request_id,
    )


def _sample(kind: str, answer: str = "0.25", **metadata) -> Sample:
    return Sample(
        sample_id=f"rl_gym-{kind}-test",
        messages=({"role": "user", "content": "Answer the task."},),
        metadata={
            "kind": kind,
            "source_dataset": kind,
            "source_index": 0,
            "answer": answer,
            "expected": answer,
            **metadata,
        },
    )


def _only_task(config: str, task_config):
    from titaninfra.rl.gym import RLGymConfig

    return RLGymConfig(
        size=3,
        arithmetic=None,
        search=None,
        **{config: task_config},
    )


def test_default_tasks_have_reproducible_identity_and_metadata():
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset

    samples = list(RLGymDataset(RLGymConfig()).build())

    assert [sample.metadata["kind"] for sample in samples] == ["arithmetic", "search"]
    assert len({sample.sample_id for sample in samples}) == 2
    arithmetic, search = samples
    assert arithmetic.metadata["expression"] == "15/60"
    assert arithmetic.metadata["answer"] == "0.25"
    assert search.metadata["references"] == ["Paris"]
    assert "Eiffel Tower" in search.metadata["context"]
    for index, sample in enumerate(samples):
        assert sample.metadata["source"] == "rl_gym"
        assert sample.metadata["source_dataset"] == sample.metadata["kind"]
        assert sample.metadata["source_index"] == index
        assert "difficulty" in sample.metadata
        assert sample.metadata["env_version"] == "1"
        assert sample.metadata["verifier_version"] == "rl_gym/1"
        assert sample.metadata["task_config"]


def test_default_search_prompt_uses_disjoint_barometer_few_shot():
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset

    _, search = RLGymDataset(RLGymConfig()).build()
    messages = search.messages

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
    # The target question must appear exactly once: the few-shot dialog is
    # disjoint from the real task, so the model cannot copy the answer.
    rendered = "\n".join(str(message["content"]) for message in messages)
    assert rendered.count("Which city contains the Eiffel Tower?") == 1
    assert "barometer" in rendered

    # The serialized task config carries the few-shot, keeping the rendered
    # prompt reproducible from metadata alone.
    few_shot = search.metadata["task_config"]["few_shot"]
    assert few_shot["question"] == "Which instrument measures atmospheric pressure?"
    assert few_shot["query"] == "barometer atmospheric pressure"
    assert few_shot["context"] == "A barometer measures atmospheric pressure."
    assert few_shot["references"] == ["barometer"]


def test_search_few_shot_must_be_disjoint_from_task_questions_and_references():
    from pydantic import ValidationError

    from titaninfra.rl.gym import SearchConfig, SearchTaskConfig

    barometer = SearchTaskConfig(
        question="Which instrument measures atmospheric pressure?",
        query="barometer atmospheric pressure",
        context="A barometer measures atmospheric pressure.",
        references=("barometer",),
    )
    # The default few-shot is disjoint from the default Eiffel task.
    config = SearchConfig(few_shot=barometer)
    assert config.few_shot.question == "Which instrument measures atmospheric pressure?"

    # A few-shot that repeats a task question leaks the target task itself.
    with pytest.raises(ValidationError, match="few_shot"):
        SearchConfig(
            tasks=(
                SearchTaskConfig(question="Which instrument measures atmospheric pressure?"),
            )
        )
    # Normalization is case- and whitespace-insensitive.
    with pytest.raises(ValidationError, match="few_shot"):
        SearchConfig(
            tasks=(
                SearchTaskConfig(question="  WHICH INSTRUMENT MEASURES ATMOSPHERIC PRESSURE? "),
            )
        )
    # A few-shot that repeats a task reference leaks the answer.
    with pytest.raises(ValidationError, match="few_shot"):
        SearchConfig(
            tasks=(
                SearchTaskConfig(
                    context="A barometer measures atmospheric pressure.",
                    references=("barometer",),
                ),
            )
        )
    with pytest.raises(ValidationError, match="few_shot"):
        SearchConfig(
            tasks=(
                SearchTaskConfig(
                    context="A BAROMETER measures atmospheric pressure.",
                    references=("Barometer",),
                ),
            )
        )


def test_search_few_shot_reference_overlap_is_whitespace_normalized():
    from pydantic import ValidationError

    from titaninfra.rl.gym import SearchConfig, SearchTaskConfig

    # The default task answers "Paris"; padding the few-shot reference with
    # leading/trailing whitespace must not dodge the duplicate-answer check.
    few_shot = SearchTaskConfig(
        question="Which city is the capital of France?",
        query="capital of France",
        context="The city of   Paris   is the capital of France.",
        references=("  Paris  ",),
    )
    with pytest.raises(ValidationError, match="few_shot"):
        SearchConfig(few_shot=few_shot)


def test_search_task_config_query_is_optional_and_validated():
    from pydantic import ValidationError

    from titaninfra.rl.gym import SearchTaskConfig

    assert SearchTaskConfig().query is None
    task = SearchTaskConfig(query="Eiffel Tower city")
    assert task.query == "Eiffel Tower city"
    with pytest.raises(ValidationError, match="query"):
        SearchTaskConfig(query="")
    with pytest.raises(ValidationError, match="query"):
        SearchTaskConfig(query="   ")


def test_dataset_config_is_deterministic_and_round_robin():
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset, rl_gym_dataset

    config = RLGymConfig(size=4, seed=17)
    first = list(RLGymDataset(config).build())
    second = list(rl_gym_dataset(**config.model_dump(mode="json")))

    assert first == second
    assert first == list(RLGymDataset(config).build())
    assert [sample.metadata["kind"] for sample in first] == [
        "arithmetic",
        "search",
        "arithmetic",
        "search",
    ]
    assert [sample.metadata["source_index"] for sample in first] == list(range(4))


def test_environment_dispatches_tools_and_has_clean_lifecycle():
    from titaninfra.rl.gym import RLGym, RLGymConfig, RLGymDataset

    arithmetic, search = RLGymDataset(RLGymConfig()).build()

    async def exercise():
        env = RLGym()
        await env.close()
        await env.close()
        with pytest.raises(ValueError, match="closed"):
            await env.init(arithmetic)

        env = RLGym()
        with pytest.raises(ValueError, match="init"):
            await env.step({"role": "assistant", "content": "{}"})
        await env.init(arithmetic)
        step = await env.step(
            {
                "role": "assistant",
                "content": '{"name":"calculator","arguments":{"expression":"15/60"}}',
            }
        )
        assert step.messages[0]["content"] == "Observation: 0.25"
        assert (await env.step({"role": "assistant", "content": "\\boxed{0.25}"})).done
        assert (await env.step({"role": "assistant", "content": "again"})).done
        await env.close()
        await env.close()

        search_env = RLGym()
        await search_env.init(search)
        result = await search_env.step(
            {
                "role": "assistant",
                "content": '{"name":"search","arguments":{"query":"Eiffel Tower city"}}',
            }
        )
        assert "Eiffel Tower is in Paris" in result.messages[0]["content"]
        assert (await search_env.step({"role": "assistant", "content": "Paris"})).done
        await search_env.close()

        invalid = RLGym()
        await invalid.init(arithmetic)
        bad_call = await invalid.step({"role": "assistant", "content": "{}"})
        assert bad_call.status is RolloutStatus.ERROR_PARSE
        await invalid.close()

    asyncio.run(exercise())


def test_environment_rejects_unknown_task_and_closes_after_failed_init():
    from titaninfra.rl.gym import RLGym

    async def exercise():
        env = RLGym()
        with pytest.raises(ValueError, match="kind"):
            await env.init(_sample("not_registered"))
        await env.close()
        await env.close()

    asyncio.run(exercise())


def test_search_environment_uses_full_corpus_across_local_documents():
    from titaninfra.rl.gym import RLGym, RLGymConfig, RLGymDataset, SearchConfig, SearchTaskConfig

    config = RLGymConfig(
        size=2,
        arithmetic=None,
        search=SearchConfig(
            tasks=(
                SearchTaskConfig(
                    question="Which city contains the Eiffel Tower?",
                    context="The Eiffel Tower is in Paris.",
                    references=("Paris",),
                ),
                SearchTaskConfig(
                    question="Which river flows through the center of London?",
                    context="The River Thames flows through the center of London.",
                    references=("River Thames",),
                ),
            )
        ),
    )
    samples = list(RLGymDataset(config).build())
    assert len(samples) == 2
    corpus = samples[0].metadata["search_corpus"]
    assert len(corpus) == 2
    assert all(set(document) == {"question", "context"} for document in corpus)

    async def exercise():
        env = RLGym()
        await env.init(samples[0])
        result = await env.step(
            {
                "role": "assistant",
                "content": '{"name":"search","arguments":{"query":"River Thames London"}}',
            }
        )
        assert "River Thames flows through the center of London" in result.messages[0]["content"]
        await env.close()

        env = RLGym()
        await env.init(samples[1])
        result = await env.step(
            {
                "role": "assistant",
                "content": '{"name":"search","arguments":{"query":"Eiffel Tower city"}}',
            }
        )
        assert "Eiffel Tower is in Paris" in result.messages[0]["content"]
        await env.close()

    asyncio.run(exercise())


def test_search_corpus_never_exposes_answers_to_the_tool():
    from titaninfra.rl.gym import RLGym

    sample = _sample(
        "search",
        answer="Paris",
        question="Which city contains the Eiffel Tower?",
        context="The Eiffel Tower is in Paris.",
        references=["Paris"],
        search_corpus=[
            {
                "question": "Which city contains the Eiffel Tower?",
                "context": "The Eiffel Tower is in Paris.",
                "references": ["River Thames London decoy"],
                "answer": "River Thames London decoy",
            },
            {
                "question": "Which river flows through the center of London?",
                "context": "The River Thames flows through the center of London.",
                "references": ["Eiffel Tower city decoy"],
                "answer": "Eiffel Tower city decoy",
            },
        ],
    )

    async def exercise():
        env = RLGym()
        await env.init(sample)
        result = await env.step(
            {
                "role": "assistant",
                "content": '{"name":"search","arguments":{"query":"River Thames London"}}',
            }
        )
        assert "River Thames flows through the center of London" in result.messages[0]["content"]
        await env.close()

    asyncio.run(exercise())


def test_search_environment_requires_search_corpus_metadata():
    from titaninfra.rl.gym import RLGym

    async def exercise():
        legacy = _sample(
            "search",
            answer="Paris",
            question="Which city contains the Eiffel Tower?",
            context="The Eiffel Tower is in Paris.",
            references=["Paris"],
        )
        env = RLGym()
        with pytest.raises(ValueError, match="search_corpus"):
            await env.init(legacy)
        await env.close()

        env = RLGym()
        with pytest.raises(ValueError, match="search_corpus"):
            await env.init(_sample("search", answer="Paris", search_corpus=[]))
        await env.close()

        env = RLGym()
        with pytest.raises(ValueError, match="context"):
            await env.init(_sample("search", answer="Paris", search_corpus=[{"question": "Missing context?"}]))
        await env.close()

    asyncio.run(exercise())


def test_decimal_tasks_use_seed_index_and_bounded_decimal_arithmetic():
    from titaninfra.rl.gym import (
        DecimalArithmeticConfig,
        RLGymDataset,
        decimal_arithmetic_reward,
    )

    config = _only_task(
        "decimal_arithmetic",
        DecimalArithmeticConfig(min_terms=2, max_terms=4, precision=12),
    )
    samples = list(RLGymDataset(config).build())
    assert samples == list(RLGymDataset(config).build())
    assert samples[0].metadata["kind"] == "decimal_arithmetic"
    assert len({sample.metadata["expression"] for sample in samples}) > 1
    assert Decimal(samples[0].metadata["answer"]).is_finite()

    sample = _sample("decimal_arithmetic", "10.000", tolerance="0.001")
    assert decimal_arithmetic_reward(sample, _completion("\\boxed{10.001}")).reward == 1.0
    assert decimal_arithmetic_reward(sample, _completion("10.002")).reward == 0.0
    assert decimal_arithmetic_reward(sample, _completion("not a number")).reward == 0.0


def test_leg_counting_generation_and_pluralization():
    from titaninfra.rl.gym import LegCountingConfig, RLGymDataset
    from titaninfra.rl.gym.tasks import ANIMAL_LEGS, plural_animal

    config = _only_task(
        "leg_counting",
        LegCountingConfig(min_animals=2, max_animals=4, min_instances=1, max_instances=3),
    )
    samples = list(RLGymDataset(config).build())
    assert samples == list(RLGymDataset(config).build())
    for sample in samples:
        animals = sample.metadata["animals"]
        total = sum(ANIMAL_LEGS[name] * count for name, count in animals.items())
        assert sample.metadata["total_legs"] == total
        assert sample.metadata["answer"] == str(total)
        assert plural_animal("deer", 1) == "deer"

    assert plural_animal("deer", 2) == "deer"
    assert plural_animal("sheep", 3) == "sheep"
    assert plural_animal("woodlouse", 2) == "woodlice"
    assert plural_animal("butterfly", 2) == "butterflies"
    assert plural_animal("fox", 2) == "foxes"


def test_word_sorting_supports_unicode_direction_and_partial_scores():
    from titaninfra.rl.gym import RLGymDataset, WordSortingConfig, word_sorting_score

    config = _only_task(
        "word_sorting",
        WordSortingConfig(min_words=3, max_words=5, transformation="original"),
    )
    samples = list(RLGymDataset(config).build())
    assert samples == list(RLGymDataset(config).build())
    for sample in samples:
        words = sample.metadata["transformed_words"]
        expected = sorted(words, reverse=sample.metadata["direction"] == "descending")
        assert sample.metadata["sorted_words"] == expected

    expected = ["Zebra", "apple"]
    assert word_sorting_score("Zebra, apple", expected) == 1.0
    assert word_sorting_score("apple, Zebra", expected) == 0.2
    assert word_sorting_score("Zebra, pear", expected) == 0.5
    assert word_sorting_score("", expected) == 0.0
    assert word_sorting_score(None, expected) == 0.0


def test_word_sorting_can_finish_without_a_tool_call():
    from titaninfra.rl.gym import RLGym, RLGymDataset, WordSortingConfig

    sample = next(RLGymDataset(_only_task("word_sorting", WordSortingConfig())).build())

    async def exercise():
        env = RLGym()
        await env.init(sample)
        result = await env.step({"role": "assistant", "content": sample.metadata["answer"]})
        assert result.done
        assert result.status is RolloutStatus.COMPLETED
        await env.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("task", ["decimal_arithmetic", "leg_counting"])
def test_direct_answer_tasks_complete_without_a_tool_call(task):
    from titaninfra.rl.gym import (
        DecimalArithmeticConfig,
        LegCountingConfig,
        RLGym,
        RLGymDataset,
        rl_gym_reward,
    )

    config = (
        DecimalArithmeticConfig(min_terms=2, max_terms=4, precision=12)
        if task == "decimal_arithmetic"
        else LegCountingConfig(min_animals=2, max_animals=4, min_instances=1, max_instances=3)
    )
    sample = next(RLGymDataset(_only_task(task, config)).build())
    answer = sample.metadata["answer"]

    async def exercise():
        env = RLGym()
        await env.init(sample)
        result = await env.step({"role": "assistant", "content": answer})
        assert result.done
        assert result.status is RolloutStatus.COMPLETED
        await env.close()
        await env.close()

    asyncio.run(exercise())

    completion = _completion(f"\\boxed{{{answer}}}")
    assert rl_gym_reward(sample, completion).reward == 1.0


def test_rl_gym_reward_dispatches_without_a_judge_model():
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset, rl_gym_reward

    arithmetic, search = RLGymDataset(RLGymConfig()).build()
    assert rl_gym_reward(arithmetic, _completion("\\boxed{0.25}")).reward == 1.0
    assert rl_gym_reward(arithmetic, _completion("\\boxed{0.5}")).reward == 0.0
    assert rl_gym_reward(search, _completion("Paris")).reward == 1.0
    assert rl_gym_reward(search, _completion("Lyon")).reward == 0.0
    result = rl_gym_reward(arithmetic, _completion("0.25"))
    assert result.breakdown["verifier_version"] == "rl_gym/1"
    assert result.breakdown["source_dataset"] == "arithmetic"
    with pytest.raises(ValueError, match="kind"):
        rl_gym_reward(_sample("unknown"), _completion("0.25"))


def test_config_validation_is_explicit_and_strict():
    from pydantic import ValidationError

    from titaninfra.rl.gym import (
        DecimalArithmeticConfig,
        LegCountingConfig,
        RLGymConfig,
        WordSortingConfig,
    )

    with pytest.raises(ValueError, match="at least one"):
        RLGymConfig(arithmetic=None, search=None)
    with pytest.raises(ValueError, match="precision"):
        DecimalArithmeticConfig(max_num_decimal_places=6, precision=7)
    with pytest.raises(ValueError, match="min_animals"):
        LegCountingConfig(min_animals=0)
    with pytest.raises(ValueError, match="available animals"):
        LegCountingConfig(max_animals=100)
    with pytest.raises(ValueError, match="min_instances"):
        LegCountingConfig(min_instances=0)
    with pytest.raises(ValueError, match="min_words"):
        WordSortingConfig(min_words=0)
    with pytest.raises(ValueError, match="max_word_length"):
        WordSortingConfig(min_word_length=5, max_word_length=4)
    with pytest.raises(ValidationError):
        RLGymConfig(size=True)


def test_environment_config_is_a_typed_rl_environment():
    from titaninfra.rl import RLGymEnvironmentConfig
    from titaninfra.rl.gym import RLGymConfig

    config = RLGymEnvironmentConfig(max_context_tokens=1024)

    assert config.dataset == "titaninfra.rl.gym:rl_gym_dataset"
    assert config.factory == "titaninfra.rl.gym:make_rl_gym_environment"
    assert config.dataset_mode == "fixed_batch"
    assert config.gym == RLGymConfig()
    assert config.dataset_kwargs["size"] == 2
    assert config.dataset_kwargs["arithmetic"]["expressions"] == ["15/60"]


def test_recipe_preserves_rl_gym_type_on_round_trip_and_checks_batch_size():
    from examples.rl.kimi_rl_gym import make_kimi_rl_gym_config
    from examples.rl.kimi_tool_math import make_kimi_tool_math_config
    from titaninfra.rl import MessageEnvironmentConfig, RLConfig, RLGymEnvironmentConfig
    from titaninfra.rl.gym import RLGymConfig

    config = make_kimi_rl_gym_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )
    assert type(config.environment) is RLGymEnvironmentConfig
    assert config.rubric.fn == "titaninfra.rl.gym:rl_gym_reward"
    assert config.train.global_batch_size == 16
    assert config.train.steps == 2
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True
    restored = RLConfig.model_validate(config.model_dump(mode="json"))
    assert type(restored.environment) is RLGymEnvironmentConfig
    assert restored.environment.dataset_kwargs == restored.environment.gym.model_dump(mode="json")

    with pytest.raises(ValueError, match="gym.size"):
        make_kimi_rl_gym_config(
            dump_folder="/nonexistent/runs",
            ckpt_subdir="/nonexistent/ckpt",
            gym=RLGymConfig(size=3),
        )

    base = make_kimi_tool_math_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )
    ordinary = RLConfig.model_validate(base.model_dump(mode="json"))
    assert type(ordinary.environment) is MessageEnvironmentConfig


def test_recipe_factory_and_existing_tools_remain_compatible():
    from examples.rl import kimi_rl_gym, kimi_tool_math
    from titaninfra.rl.gym import RLGym

    assert isinstance(kimi_rl_gym.make_environment(), RLGym)
    assert kimi_tool_math.calculator({"expression": "15/60"}) == "0.25"


def test_legacy_rl_gym_trusted_paths_normalize_to_the_unified_gym():
    """Historical resolved configs carrying ``titaninfra.rl.rl_gym`` paths keep
    validating and resolving through the one shared normalizer — no shim
    modules, no duplicate gym tree."""
    from examples.rl.kimi_rl_gym import make_kimi_rl_gym_config
    from titaninfra.rl import RLConfig, RLGymEnvironmentConfig
    from titaninfra.rl.gym.config import normalize_trusted_path

    assert normalize_trusted_path("titaninfra.rl.rl_gym:rl_gym_dataset") == "titaninfra.rl.gym:rl_gym_dataset"
    assert normalize_trusted_path("titaninfra.rl.rl_gym:make_environment") == "titaninfra.rl.gym:make_rl_gym_environment"
    assert normalize_trusted_path("titaninfra.rl.rl_gym:rl_gym_reward") == "titaninfra.rl.gym:rl_gym_reward"
    assert (
        normalize_trusted_path("titaninfra.rl.rl_gym.scoring:rl_gym_reward")
        == "titaninfra.rl.gym.scoring:rl_gym_reward"
    )
    # Non-gym paths and non-string values pass through untouched.
    assert (
        normalize_trusted_path("examples.rl.kimi_tool_math:make_environment")
        == "examples.rl.kimi_tool_math:make_environment"
    )
    assert normalize_trusted_path(None) is None

    config = make_kimi_rl_gym_config(dump_folder="/nonexistent/runs", ckpt_subdir="/nonexistent/ckpt")
    payload = config.model_dump(mode="json")
    payload["environment"]["dataset"] = "titaninfra.rl.rl_gym:rl_gym_dataset"
    payload["environment"]["factory"] = "titaninfra.rl.rl_gym:make_environment"
    payload["rubric"]["fn"] = "titaninfra.rl.rl_gym:rl_gym_reward"
    restored = RLConfig.model_validate(payload)
    assert type(restored.environment) is RLGymEnvironmentConfig
    assert restored.environment.dataset == "titaninfra.rl.gym:rl_gym_dataset"
    assert restored.environment.factory == "titaninfra.rl.gym:make_rl_gym_environment"
    assert restored.rubric.fn == "titaninfra.rl.gym:rl_gym_reward"


def test_runtime_resolvers_accept_legacy_gym_paths():
    from titaninfra.rl.gym import make_rl_gym_environment, rl_gym_dataset
    from titaninfra.rl.runtime.monarch import _resolve_trusted_path
    from titaninfra.rl.trainer import _resolve_dataset_iterator

    resolved = _resolve_trusted_path("titaninfra.rl.rl_gym:make_environment", what="environment.factory")
    assert resolved is make_rl_gym_environment
    samples = list(_resolve_dataset_iterator("titaninfra.rl.rl_gym:rl_gym_dataset"))
    assert samples == list(rl_gym_dataset())


# ---------------------------------------------------------------------------
# RLGym behind the CPU environment-actor session seam
# ---------------------------------------------------------------------------


def _session_service():
    from titaninfra.rl.gym import make_rl_gym_environment
    from titaninfra.rl.services.environment import EnvironmentSessionService

    return EnvironmentSessionService(make_rl_gym_environment)


def test_rl_gym_paths_are_public_lazy_gym_exports():
    import titaninfra.rl.gym as gym_package
    from titaninfra.rl.gym.config import (
        RL_GYM_DATASET_PATH,
        RL_GYM_FACTORY_PATH,
        RL_GYM_REWARD_FN_PATH,
    )

    for name in ("RL_GYM_DATASET_PATH", "RL_GYM_FACTORY_PATH", "RL_GYM_REWARD_FN_PATH"):
        assert name in gym_package.__all__
        assert name in dir(gym_package)
    assert gym_package.RL_GYM_DATASET_PATH == RL_GYM_DATASET_PATH
    assert gym_package.RL_GYM_FACTORY_PATH == RL_GYM_FACTORY_PATH
    assert gym_package.RL_GYM_REWARD_FN_PATH == RL_GYM_REWARD_FN_PATH


def test_rl_gym_tool_task_runs_a_two_turn_session_behind_the_service():
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset

    arithmetic, _ = RLGymDataset(RLGymConfig()).build()

    async def exercise():
        service = _session_service()
        init = await service.start_session("req-calc-1", arithmetic)
        assert init.messages == tuple(arithmetic.messages)
        observation = await service.step_session(
            "req-calc-1",
            {
                "role": "assistant",
                "content": '{"name":"calculator","arguments":{"expression":"15/60"}}',
            },
        )
        assert observation.done is False
        assert observation.messages[0]["content"] == "Observation: 0.25"
        final = await service.step_session(
            "req-calc-1", {"role": "assistant", "content": "\\boxed{0.25}"}
        )
        # The tool env's terminal step carries no explicit status; the
        # message runner maps a done step to COMPLETED.
        assert final.done is True
        assert final.status is None
        assert await service.close_session("req-calc-1") is None
        # The session left the registry: the teardown sweep finds nothing.
        assert await service.close_all_sessions() == 0

    asyncio.run(exercise())


def test_rl_gym_direct_task_completes_in_one_service_step():
    from titaninfra.rl.gym import RLGymDataset, WordSortingConfig
    from titaninfra.rl.types import RolloutStatus

    sample = next(RLGymDataset(_only_task("word_sorting", WordSortingConfig())).build())

    async def exercise():
        service = _session_service()
        init = await service.start_session("req-direct-1", sample)
        assert init.messages == tuple(sample.messages)
        step = await service.step_session(
            "req-direct-1", {"role": "assistant", "content": sample.metadata["answer"]}
        )
        assert step.done is True
        assert step.status is RolloutStatus.COMPLETED
        assert await service.close_session("req-direct-1") is None
        assert await service.close_all_sessions() == 0

    asyncio.run(exercise())


def test_rl_gym_session_failures_travel_as_value_envelopes_and_close_cleanly():
    from titaninfra.rl.environments.actor import EnvRemoteError
    from titaninfra.rl.environments.message import EnvInit
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset

    async def exercise():
        service = _session_service()
        # An unknown task kind fails init: the failure is a value_error
        # envelope, the partially created env is closed exactly once and no
        # session registers.
        failed = await service.start_session("req-bad-1", _sample("not_registered"))
        assert failed == EnvRemoteError(
            kind="value_error",
            type_name="ValueError",
            message="unsupported rl_gym task kind 'not_registered'",
        )
        unknown = await service.step_session(
            "req-bad-1", {"role": "assistant", "content": "x"}
        )
        assert unknown.kind == "value_error"
        assert "unknown environment session" in unknown.message
        assert await service.close_all_sessions() == 0

        arithmetic, _ = RLGymDataset(RLGymConfig()).build()
        assert isinstance(await service.start_session("req-dup-1", arithmetic), EnvInit)
        duplicate = await service.start_session("req-dup-1", arithmetic)
        assert duplicate.kind == "value_error"
        assert "already active" in duplicate.message
        assert await service.close_session("req-dup-1") is None
        after_close = await service.step_session(
            "req-dup-1", {"role": "assistant", "content": "x"}
        )
        assert after_close.kind == "value_error"
        assert await service.close_all_sessions() == 0

    asyncio.run(exercise())


class _ServiceEndpoint:
    """One session endpoint dispatching ``call_one`` to a real service method."""

    def __init__(self, fn):
        self._fn = fn
        self.calls = []

    async def call_one(self, *args):
        self.calls.append(args)
        return await self._fn(*args)


class _ServiceRank:
    """One environment worker: a real session service behind three endpoints."""

    def __init__(self, service):
        self.service = service
        self.start_session = _ServiceEndpoint(service.start_session)
        self.step_session = _ServiceEndpoint(service.step_session)
        self.close_session = _ServiceEndpoint(service.close_session)


class _ServiceHandle:
    """Minimal multi-rank environment-actor double over real session services."""

    def __init__(self, services):
        self.ranks = [_ServiceRank(service) for service in services]

    def flatten(self, dimension):
        assert dimension == "rank"
        return self

    def slice(self, *, rank):
        return self.ranks[rank]


def test_rl_gym_sessions_pin_to_two_environment_workers():
    """Each gym session's start/step/close stays on the worker that accepted
    its start: the rollout-side client leases two real session services."""
    from titaninfra.rl.environments.message import EnvInit
    from titaninfra.rl.gym import RLGymConfig, RLGymDataset, WordSortingConfig
    from titaninfra.rl.runtime.actors import _EnvironmentClient
    from titaninfra.rl.types import RolloutStatus

    arithmetic, _ = RLGymDataset(RLGymConfig()).build()
    direct = next(RLGymDataset(_only_task("word_sorting", WordSortingConfig())).build())
    services = [_session_service(), _session_service()]

    async def exercise():
        handle = _ServiceHandle(services)
        client = _EnvironmentClient(handle, 2)

        # Round-robin: the tool session lands on worker 0, the direct one on
        # worker 1, and every later call of a session reuses its lease.
        assert isinstance(await client.start_session("req-w0", arithmetic), EnvInit)
        assert isinstance(await client.start_session("req-w1", direct), EnvInit)
        observation = await client.step_session(
            "req-w0",
            {
                "role": "assistant",
                "content": '{"name":"calculator","arguments":{"expression":"15/60"}}',
            },
        )
        assert observation.messages[0]["content"] == "Observation: 0.25"
        final = await client.step_session(
            "req-w0", {"role": "assistant", "content": "\\boxed{0.25}"}
        )
        assert final.done is True
        direct_step = await client.step_session(
            "req-w1", {"role": "assistant", "content": direct.metadata["answer"]}
        )
        assert direct_step.done is True and direct_step.status is RolloutStatus.COMPLETED
        assert await client.close_session("req-w0") is None
        assert await client.close_session("req-w1") is None

        rank0, rank1 = handle.ranks
        assert [call[0] for call in rank0.start_session.calls] == ["req-w0"]
        assert [call[0] for call in rank1.start_session.calls] == ["req-w1"]
        assert [call[0] for call in rank0.step_session.calls] == ["req-w0", "req-w0"]
        assert [call[0] for call in rank1.step_session.calls] == ["req-w1"]
        assert [call[0] for call in rank0.close_session.calls] == ["req-w0"]
        assert [call[0] for call in rank1.close_session.calls] == ["req-w1"]
        # Both services closed every gym session: nothing is left to sweep.
        assert await services[0].close_all_sessions() == 0
        assert await services[1].close_all_sessions() == 0

    asyncio.run(exercise())


def test_inline_and_actor_rl_gym_environments_receive_the_same_task():
    """The gym message env behaves identically inline and behind the actor
    session adapter: same init messages, tool observation and terminal step."""
    from titaninfra.rl.environments.actor import ActorMessageEnv
    from titaninfra.rl.gym import RLGym, RLGymConfig, RLGymDataset

    arithmetic, _ = RLGymDataset(RLGymConfig()).build()

    class _ServiceSessionClient:
        """Session-client double over one real single-worker service."""

        def __init__(self):
            self.service = _session_service()

        async def start_session(self, session_id, env_input):
            return await self.service.start_session(session_id, env_input)

        async def step_session(self, session_id, assistant_message):
            return await self.service.step_session(session_id, assistant_message)

        async def close_session(self, session_id):
            return await self.service.close_session(session_id)

    async def exercise():
        client = _ServiceSessionClient()
        inline = RLGym()
        actor = ActorMessageEnv(client)
        actor.bind_session("req-gym-1")

        inline_init = await inline.init(arithmetic)
        actor_init = await actor.init(arithmetic)
        assert actor_init == inline_init
        assert actor_init.messages == tuple(arithmetic.messages)

        call = {
            "role": "assistant",
            "content": '{"name":"calculator","arguments":{"expression":"15/60"}}',
        }
        assert await actor.step(call) == await inline.step(call)
        final = {"role": "assistant", "content": "\\boxed{0.25}"}
        inline_final = await inline.step(final)
        actor_final = await actor.step(final)
        assert actor_final == inline_final
        assert actor_final.done is True

        await inline.close()
        assert await actor.close() is None
        # The adapter's close closed the remote session: nothing to sweep.
        assert await client.service.close_all_sessions() == 0

    asyncio.run(exercise())


@pytest.mark.parametrize('mode', [None, 'stream'])
@pytest.mark.parametrize('resume', [False, True])
def test_actor_gym_rejects_non_fixed_batch_on_fresh_and_resume(mode, resume):
    from examples.rl.kimi_rl_gym import make_kimi_rl_gym_config
    from titaninfra.rl import RLConfig

    config = make_kimi_rl_gym_config(dump_folder='/nonexistent/runs', ckpt_subdir='/nonexistent/ckpt')
    payload = config.model_dump(mode='json')
    payload['environment'].pop('gym')
    payload['environment']['workers'] = 1
    if mode is None:
        payload['environment'].pop('dataset_mode')
    else:
        payload['environment']['dataset_mode'] = mode
    if resume:
        payload['train']['resume_from'] = '/nonexistent/source/step-1'
    with pytest.raises(ValueError, match='fixed_batch'):
        RLConfig.model_validate(payload)
