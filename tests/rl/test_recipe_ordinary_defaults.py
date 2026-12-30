"""Ordinary Kimi draws derive slots independently of serving concurrency."""

import pytest

from examples.rl.kimi_geometry3k import make_kimi_geometry3k_config
from examples.rl.kimi_math import make_kimi_math_config
from examples.rl.kimi_math16 import make_kimi_math16_config
from examples.rl.kimi_openmath16 import make_kimi_openmath16_config
from titaninfra.config import DisjointGPUConfig, RLConfig, SyncConfig
from titaninfra.config.gpu import resolve_generator_slots

_PATHS = {"dump_folder": "/runs", "ckpt_subdir": "checkpoints"}


def _pool(**kwargs):
    return DisjointGPUConfig(trainer_gpus=2, generator_gpus=2, **kwargs)


@pytest.mark.parametrize(
    "factory,kwargs,prompts,siblings,requests",
    [
        (make_kimi_math_config, {}, 1, 2, 2),
        (make_kimi_math16_config, {}, 1, 16, 16),
        (make_kimi_geometry3k_config, {"path": "/images"}, 4, 4, 4),
        (make_kimi_geometry3k_config, {"path": "/images", "smoke": True}, 1, 2, 2),
        (make_kimi_openmath16_config, {}, 2, 16, 32),
        (make_kimi_openmath16_config, {"fixed_batch": True}, 16, 16, 32),
    ],
)
def test_ordinary_recipe_uses_one_draw_and_an_editable_nominal_batch(factory, kwargs, prompts, siblings, requests):
    recipe = factory(**_PATHS, **kwargs)
    assert isinstance(recipe.schedule, SyncConfig)
    assert recipe.environment.max_turns == 1
    assert recipe.algorithm.max_candidate_groups is None
    assert recipe.stream_training is None
    assert (recipe.algorithm.num_prompts_per_step, recipe.algorithm.group_size) == (prompts, siblings)
    assert recipe.train.global_batch_size == prompts * siblings
    assert "global_batch_size" not in recipe.train.model_fields_set
    assert recipe.resources.max_concurrent_rollouts == requests
    assert recipe.max_num_documents is recipe.packed_trim_alignment is None
    assert recipe.model.attn_backend == "flex" and recipe.model.attn_mask_type == "block_causal"
    assert recipe.train.local_batch_size == 1
    # Smaller groups can use existing credits. No other scheduling change is needed.
    if siblings > 2:
        smaller = recipe.model_copy(update={"algorithm": {"group_size": 2}})
        assert smaller.train.global_batch_size == prompts * 2
        assert smaller.resources == recipe.resources
    with pytest.raises(ValueError, match="global_batch_size"):
        recipe.model_copy(update={"train": {"global_batch_size": prompts * siblings + 1}})


def test_one_prompt_needs_no_manual_concurrency_override():
    auto = make_kimi_openmath16_config(**_PATHS, num_prompts_per_step=1)
    explicit = make_kimi_openmath16_config(**_PATHS, num_prompts_per_step=1, max_concurrent_rollout_groups=1)
    assert auto == explicit
    assert auto.resources.max_concurrent_rollout_groups == 1
    assert auto.resources.max_concurrent_rollouts == 16
    with pytest.raises(ValueError, match="max_concurrent_rollout_groups"):
        make_kimi_openmath16_config(**_PATHS, num_prompts_per_step=1, max_concurrent_rollout_groups=2)


def test_explicit_credits_limit_independent_groups_but_can_queue_shared_requests():
    for shared, groups in ((False, 1), (True, 2)):
        pool = _pool(global_rollout_pool=shared, max_concurrent_rollouts=12)
        cfg = make_kimi_openmath16_config(**_PATHS, resources=pool)
        assert cfg.resources.max_concurrent_rollout_groups == groups
        assert cfg.resources.max_concurrent_rollouts == 12
        assert "max_concurrent_rollout_groups" not in pool.model_fields_set
    with pytest.raises(ValueError, match="concurrent group fan-out"):
        make_kimi_openmath16_config(
            **_PATHS, resources=_pool(max_concurrent_rollouts=12), max_concurrent_rollout_groups=2
        )


def test_explicit_group_sources_must_agree_and_may_exceed_replica_count():
    pool = _pool(max_concurrent_rollout_groups=4)
    cfg = make_kimi_openmath16_config(**_PATHS, fixed_batch=True, resources=pool)
    assert cfg.resources.max_concurrent_rollouts == 64
    assert cfg.resources.max_concurrent_rollout_groups == 4
    assert cfg == make_kimi_openmath16_config(
        **_PATHS, fixed_batch=True, resources=pool, max_concurrent_rollout_groups=4
    )
    with pytest.raises(ValueError, match="max_concurrent_rollout_groups"):
        make_kimi_openmath16_config(**_PATHS, fixed_batch=True, resources=pool, max_concurrent_rollout_groups=2)


def test_explicit_shared_pool_can_use_evaluation_backlog():
    cfg = make_kimi_openmath16_config(
        **_PATHS,
        resources=_pool(global_rollout_pool=True, max_concurrent_rollout_groups=4, max_concurrent_rollouts=11),
    )
    assert cfg.algorithm.num_prompts_per_step == 2 and cfg.evaluation.sample_count == 16
    assert cfg.resources.max_concurrent_rollout_groups == 4
    assert cfg.resources.max_concurrent_rollouts == 11


def test_historical_fixed_set_request_budget_is_not_repriced_on_restore():
    current = make_kimi_openmath16_config(**_PATHS, fixed_batch=True)
    assert resolve_generator_slots(current.resources, current.generator, replicas=2) == 16
    saved = current.model_dump(mode="json")
    saved["resources"]["max_concurrent_rollouts"] = 256
    restored = RLConfig.from_manifest(saved)
    assert restored.train.global_batch_size == restored.resources.max_concurrent_rollouts == 256
    assert restored.model_dump(mode="json") == saved
    assert resolve_generator_slots(restored.resources, restored.generator, replicas=2) == 128
    with pytest.raises(ValueError, match="global_batch_size"):
        restored.model_copy(update={"algorithm": {"group_size": 8}})


def test_image_layout_is_opt_in_and_checked():
    recipe = make_kimi_geometry3k_config(**_PATHS, path="/images", context_tokens=4608)
    explicit = recipe.model_copy(update={"max_num_documents": 1, "packed_trim_alignment": 128})
    assert explicit.train.global_batch_size == 16
    assert explicit.packed_trim_alignment == 128 and explicit.max_num_documents == 1
    assert explicit.rollout.max_response_tokens == 3584
    with pytest.raises(ValueError, match="packed_trim_alignment"):
        recipe.model_copy(update={"packed_trim_alignment": 127})
