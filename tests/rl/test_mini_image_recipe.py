"""The Mini Base image recipe must reach the existing framework entry points."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from recipes.inkling2_mini.grpo import config, geometry3k_config
from titaninfra.config import DistMuonConfig, RLConfig
from titaninfra.rl.datasets import geometry3k, geometry3k_base
from titaninfra.rl.types import Sample

IDS = [f"geometry3k:train:{number}" for number in (5, 2, 0, 8, 7, 14, 38, 27)]


def _recipe(tmp_path):
    return geometry3k_config(path="/training", train_ids=IDS, output=str(tmp_path))


def test_image_configuration_roundtrip_keeps_native_ownership(tmp_path):
    source = config.model_dump_json()
    recipe = RLConfig.model_validate_json(_recipe(tmp_path).model_dump_json())
    assert config.model_dump_json() == source
    assert recipe.environment.dataset_kwargs["train_ids"] == IDS
    assert recipe.train.steps == 2 and recipe.algorithm.max_candidate_groups is None
    assert recipe.train.freeze_params == ["vision_encoder"]
    assert isinstance(recipe.train.optimizer, DistMuonConfig)
    assert recipe.train.optimizer == config.train.optimizer
    assert recipe.algorithm.expert_replay == config.algorithm.expert_replay.model_copy(
        update={"record_artifacts": True}
    )
    assert recipe.train.logging.rl.parity.mode == "report"
    assert config.train.logging.rl.parity.mode == "native"
    assert recipe.algorithm.expert_replay.enabled
    assert recipe.generator.image_inputs and recipe.generator.stop_token_ids == (199999,)
    assert recipe.generator.inkling2_r3_cache_isolation
    assert recipe.rollout.effort is recipe.renderer.reasoning_effort is None
    assert recipe.weights.match_inkling2_hf_export_dtypes
    assert recipe.generator.max_tokens == 3584
    assert config.generator.stop_token_ids == (200006,) and not config.generator.image_inputs


def test_only_the_finite_reader_turns_ordered_train_ids_into_a_draw_budget(tmp_path):
    from examples.rl.kimi_geometry3k_dist_muon import build_config
    from titaninfra.config.task_pair import screened_draw_ids

    base = _recipe(tmp_path)
    split = build_config().model_dump()
    split["environment"]["dataset_kwargs"]["train_ids"] = IDS
    ordinary = RLConfig.model_validate(split)
    assert base.generator.image_inputs and ordinary.generator.image_inputs
    assert base.environment.dataset_kwargs["train_ids"] == ordinary.environment.dataset_kwargs["train_ids"]
    assert screened_draw_ids(base) == tuple(IDS)
    assert screened_draw_ids(ordinary) is None
    assert screened_draw_ids(config) is None


def test_screened_grpo_counts_follow_the_algorithm_through_empty_draws_and_exhaustion(tmp_path):
    from titaninfra.config.task_pair import screened_draw_ids
    from titaninfra.rl.trainer import _check_image_cursor

    # Exercise accounting without constructing an unqualified worker configuration.
    base = _recipe(tmp_path)
    algorithm = base.algorithm.model_copy(update={"num_prompts_per_step": 2, "group_size": 3})
    budget = SimpleNamespace(
        environment=base.environment,
        schedule=base.schedule,
        algorithm=algorithm,
        train=base.train.model_copy(update={"steps": 4}),
    )
    ids = screened_draw_ids(budget)
    assert ids == tuple(IDS)
    budget.train = base.train
    with pytest.raises(ValueError, match="train.steps"):
        screened_draw_ids(budget)

    def check(draws, cursor, updates, accepted, excluded, empty):
        state = {
            "step_serial": draws,
            "data_cursor": cursor,
            "policy_version": updates,
            "totals": {"accepted": accepted, "excluded": excluded, "pending": 0},
        }
        _check_image_cursor(state, ids, empty, algorithm=algorithm)

    check(0, 0, 0, 0, 0, 0)
    check(1, 2, 0, 0, 6, 1)
    check(2, 4, 1, 6, 6, 0)
    check(3, 6, 1, 6, 12, 1)
    check(4, 8, 2, 8, 16, 0)
    for broken in (
        (2, 5, 1, 6, 9, 0),  # Count closure alone cannot prove the prompt cursor.
        (2, 4, 1, 7, 5, 0),  # More siblings than one nonempty draw can admit.
        (2, 4, 1, 6, 10, 0),  # Wrong sibling count.
        (5, 10, 2, 8, 22, 1),  # The finite screen has already ended.
        (4, 8, 2, 8, 16, 3),  # A resumed empty streak cannot include a committed update.
    ):
        with pytest.raises(ValueError, match="data_cursor"):
            check(*broken)


@pytest.mark.parametrize("prompts,replies", [(2, 8), (8, 2)])
def test_image_worker_rejects_unqualified_shapes_even_with_matching_slot_counts(tmp_path, prompts, replies):
    recipe = _recipe(tmp_path)
    before = recipe.model_dump_json()
    with pytest.raises(ValueError, match="4 prompts and 4 replies"):
        recipe.model_copy(
            update={
                "algorithm": {"num_prompts_per_step": prompts, "group_size": replies},
                "train": {"steps": len(IDS) // prompts},
            }
        )
    assert recipe.model_dump_json() == before


def test_screened_budget_checks_survive_recipe_serialization(tmp_path):
    ids = [f"geometry3k:train:{i}" for i in range(80)]
    recipe = geometry3k_config(path="/training", train_ids=ids, output=str(tmp_path))
    restored = RLConfig.model_validate_json(recipe.model_dump_json())
    assert restored.train.steps == 20
    assert restored.environment.dataset_kwargs["train_ids"] == ids
    exact = restored.model_copy(update={"schedule": {"max_consecutive_empty_steps": 20}})
    assert exact.schedule.max_consecutive_empty_steps == exact.train.steps
    with pytest.raises(ValueError, match="max_consecutive_empty_steps"):
        restored.model_copy(update={"schedule": {"max_consecutive_empty_steps": 19}})

    # Bypassing the recipe with a serialized config must not widen current admission.
    raw = restored.model_dump()
    raw["train"]["steps"] = 21
    raw["environment"]["dataset_kwargs"]["train_ids"] = ids + [f"geometry3k:train:{i}" for i in range(80, 84)]
    with pytest.raises(ValueError, match="80"):
        RLConfig.model_validate(raw)


def test_screened_empty_draw_cannot_claim_training_or_publication():
    from titaninfra.rl.scheduling.controller import RunState, StepResult
    from titaninfra.rl.trainer import _check_image_commit

    empty = StepResult(RunState.COMMITTED, 2, 0, 16, 0, False)
    _check_image_commit(empty, previous=2)
    for change in ({"trained_version": 3}, {"published_version": 2}, {"policy_age": 1}):
        with pytest.raises(RuntimeError, match="committed policy"):
            _check_image_commit(replace(empty, **change), previous=2)


def test_each_mini_image_layout_has_its_own_resume_identity(tmp_path):
    from titaninfra.rl.task_pair import _runtime_identity

    base = _recipe(tmp_path)
    modes = set()
    for documents in (None, 1):
        for alignment in (None, 128):
            arm = base.model_copy(update={"max_num_documents": documents, "packed_trim_alignment": alignment})
            identity = _runtime_identity(arm, ())
            assert ("packed_trim_alignment" in identity) == (alignment is not None)
            modes.add((identity.get("max_num_documents"), identity.get("packed_trim_alignment")))
    assert len(modes) == 4


@pytest.mark.parametrize(
    "change",
    [
        {"generator": {"stop_token_ids": (200006,)}},
        {"generator": {"image_inputs": False}},
        {"generator": {"enforce_eager": False}},
        {"generator": {"async_scheduling": True}},
        {"generator": {"inkling2_single_decode_split": True}},
        {"resources": {"sleep_level": 2}},
        {"train": {"logging": {"rl": {"rollout_lance": True}}}},
        {"algorithm": {"expert_replay": {"enabled": False}}},
        {"weights": {"match_inkling2_hf_export_dtypes": False}},
        {"train": {"steps": 1}},
        {"model": {"freeze_expert_bias": False}},
        {"renderer": {"system_instruction": "Use Chat"}},
        {"rollout": {"effort": 0.0}},
        {"environment": {"dataset": "titaninfra.rl.datasets.geometry3k:split_tasks"}},
        {"resources": {"sleep_preserve_parameter_names": []}},
    ],
)
def test_unsupported_image_policies_fail_before_opening_data(tmp_path, change):
    with pytest.raises(ValueError):
        _recipe(tmp_path).model_copy(update=change)


@pytest.mark.parametrize(
    "ids",
    [[], IDS[:3], IDS[:4] * 2, IDS[:3] + ["geometry3k:validation:1"], [f"geometry3k:train:{i}" for i in range(84)]],
)
def test_reject_invalid_training_order(tmp_path, ids):
    with pytest.raises(ValueError):
        geometry3k_config(path="/training", train_ids=ids, output=str(tmp_path))


@pytest.mark.parametrize("ids,resume,pin", [(IDS, None, "a"), (IDS[:4], "/old", "a"), (IDS[:4], None, "b")])
def test_fixed_capture_is_only_for_a_fresh_draw_of_its_origin(tmp_path, ids, resume, pin):
    from recipes.inkling2_mini.grpo import run_geometry3k

    recipe = geometry3k_config(path="/training", train_ids=ids, output=str(tmp_path), resume_from=resume)
    with pytest.raises(ValueError, match="one fresh draw"):
        run_geometry3k(
            recipe, hf="/hf", receipt_sha256="a" * 64, raw_config="/raw", directory=str(tmp_path),
            fixed_actions=SimpleNamespace(receipt_sha256=pin * 64),
        )


@pytest.mark.parametrize("problem", ["<image>Question", "Question<image>", "A<image>" + geometry3k._INSTRUCTION])
def test_base_prompt_omits_only_the_added_instruction(monkeypatch, problem):
    native = geometry3k._message(problem, b"original png")
    sample = Sample(IDS[0], (native,), {"answer": "private"})
    monkeypatch.setattr(geometry3k, "split_tasks", lambda **kwargs: iter([sample]))
    result = next(geometry3k_base.tasks(path="/training", split="train", train_ids=IDS[:1]))
    assert result.metadata == sample.metadata
    assert result.messages[0]["role"] == "user"
    blocks = result.messages[0]["blocks"]
    assert "".join(b.get("text", "<image>") for b in blocks) == problem
    assert native == geometry3k._message(problem, b"original png")
    assert "private" not in str(result.messages)
    malformed = replace(sample, messages=({"role": "user", "blocks": blocks[:-1]},))
    monkeypatch.setattr(geometry3k, "split_tasks", lambda **kwargs: iter([malformed]))
    with pytest.raises(ValueError):
        next(geometry3k_base.tasks(path="/training", split="train", train_ids=IDS[:1]))
