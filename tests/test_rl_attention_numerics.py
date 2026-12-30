"""RL numerical preflight, observed call boundaries and fixed-action identity."""

import io
import math
import sys
from dataclasses import replace

import pytest

from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config
from titaninfra.config import ClusterConfig, KernelConfig, MoonViTSDPA, RendererConfig, RLConfig, preflight
from titaninfra.diagnostics.rl_attention import (
    PolicyEvidence,
    attention_calls,
    fixed_action_drift,
    verify_fresh_request,
)
from titaninfra.rl.numerics import (
    resolve_generator_replica,
    resolve_numerics,
    trainer_precision,
    verify_generator_sampling,
)


def _mini():
    return _make_config(
        model=make_test_model_config(name="inkling2_loop/Mini"),
        renderer=RendererConfig(family="inkling2_loop"),
        generator=_generator(stop_token_ids=()),
    )


def test_preflight_resolves_both_sides_without_claiming_execution(monkeypatch):
    recipe = _make_config()
    for name in ("torch", "torchtitan", "vllm", "triton"):
        monkeypatch.setitem(sys.modules, name, None)
    plan = preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=3))
    settings = plan.explain(rl=recipe).rl_numerics.settings
    assert settings.attention.native_qk_clip and settings.attention.muon_qk_clip_tau is None
    assert settings.attention.trainer_backend == "flex"
    assert settings.attention.attn_mask_type == recipe.model.attn_mask_type
    assert settings.attention.expert_replay == recipe.algorithm.expert_replay.enabled
    assert attention_calls(settings) == {"trainer": None, "prefill": None, "cached_decode": None}


def test_historical_kimi_varlen_loads_but_cannot_launch_without_native_qk_maxima():
    recipe = make_kimi_fixed_math_config(
        dump_folder="runs/test", ckpt_subdir="checkpoints", max_prompt_tokens=384
    ).model_copy(update={"model": {"attn_backend": "varlen"}, "max_num_documents": 16})
    original = RLConfig.model_validate_json(recipe.model_dump_json())
    assert original.model.attn_backend == "varlen"
    with pytest.raises(ValueError, match="QK-Clip"):
        preflight(rl=original, cluster=ClusterConfig(gpus_per_node=8))
    with pytest.raises(ValueError, match="QK-Clip"):
        resolve_generator_replica(original, 0)
    with pytest.raises(ValueError, match="QK-Clip"):
        trainer_precision(original)


def test_sft_vision_override_does_not_admit_an_rl_worker():
    from titaninfra.rl.services.kernel_binding import bind_trainer_kernels

    recipe = _make_config()
    recipe.model.kernels = KernelConfig(overrides=(MoonViTSDPA(),))
    with pytest.raises(ValueError, match="kernels|MoonViT"):
        preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=3))
    with pytest.raises(ValueError, match="kernels|MoonViT"):
        resolve_generator_replica(recipe, 0)
    with pytest.raises(ValueError, match="kernels|MoonViT"):
        bind_trainer_kernels(recipe, object())


def test_mini_needs_flex_and_speculation_requires_its_own_evidence(tmp_path):
    from tests.rl._dspark_test_support import _factory_config

    config = _mini()
    config.model.attn_backend = "varlen"
    with pytest.raises(ValueError, match="requires.*flex"):
        resolve_numerics(config)
    factory = _factory_config(tmp_path)
    settings = resolve_numerics(factory)
    assert attention_calls(settings)["target_verification"] is None
    replica = factory.generator_for_replica()
    verify_generator_sampling(settings, replica)
    for key, changed in (("inkling2_single_decode_split", True), ("inkling2_dspark_verify_cap", 3)):
        with pytest.raises(ValueError, match=key):
            verify_generator_sampling(settings, replica.model_copy(update={key: changed}))


@pytest.mark.parametrize("field", ["image_inputs", "enable_prefix_caching", "enforce_eager"])
def test_serving_intent_cannot_drift_when_a_replica_restarts(field):
    config = _make_config()
    replica = config.generator_for_replica()
    changed = replica.model_copy(update={field: not getattr(replica, field)})
    with pytest.raises(ValueError, match=field):
        verify_generator_sampling(resolve_numerics(config), changed)


def test_mini_base_launch_precision_and_eos_are_distinct_from_chat(tmp_path):
    from recipes.inkling2_mini.grpo import config, geometry3k_config

    ids = [f"geometry3k:train:{i}" for i in range(8)]
    base = geometry3k_config(path="/unused", train_ids=ids, output=str(tmp_path))
    image = resolve_numerics(base)
    chat = resolve_numerics(config)
    assert image.mini_base and not chat.mini_base
    assert image.generator_dtype == "bfloat16" and image.match_inkling2_hf_export_dtypes
    assert image.stop_token_ids == (199999,) and chat.stop_token_ids == (200006,)
    assert {"generator_cast_points", "transfer_tensor_dtypes", "stop_rules"} <= set(image.pending)
    swapped = base.generator_for_replica().model_copy(update={"stop_token_ids": chat.stop_token_ids})
    with pytest.raises(ValueError, match="stop_token_ids"):
        verify_generator_sampling(image, swapped)


@pytest.mark.parametrize("damage", ["renderer", "temperature"])
def test_both_kimi_workers_reject_unbound_recipe_edits_before_setup(damage):
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec
    from titaninfra.rl.services.trainer import _default_engine_factory

    config = _make_config()
    if damage == "renderer":
        object.__setattr__(config, "renderer", RendererConfig(family="deepseek_v3"))
    else:
        object.__setattr__(config.generator, "temperature", 0.5)
    for build in (_default_generator_server_spec, _default_engine_factory):
        with pytest.raises(ValueError, match=damage):
            build(config, "/unused")


def test_trainer_checks_the_second_publication_target_before_engine_setup(tmp_path):
    import asyncio
    from unittest.mock import Mock

    from tests.rl.public_config_fixtures import _resources
    from titaninfra.rl.services.trainer import RLTrainerService

    config = _make_config(resources=_resources(generator_gpus=2))
    first = resolve_generator_replica(config, 0)
    second = resolve_generator_replica(config, 1).model_copy(update={"stop_token_ids": (123,)})
    factory = Mock()
    service = RLTrainerService(config, str(tmp_path), engine_factory=factory, generator_configs=(first, second))
    with pytest.raises(ValueError, match="stop_token_ids"):
        asyncio.run(service.initialize())
    factory.assert_not_called()


@pytest.mark.parametrize("damage", ["provider", "logprobs-mode", "stop_token_ids"])
def test_managed_replica_rechecks_its_actual_launch_before_opening_the_snapshot(damage, monkeypatch):
    from titaninfra.rl.runtime import monarch

    cfg = _make_config()
    replica = resolve_generator_replica(cfg, 0)
    command, port, env = monarch._default_generator_server_spec(cfg, "/unused")
    if damage == "stop_token_ids":
        replica = replica.model_copy(update={damage: (123,)})
        expected = damage
    else:
        expected = "--worker-extension-cls" if damage == "provider" else "--logprobs-mode"
        command = list(command)
        command[command.index(expected) + 1] = "unverified"
        command = tuple(command)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *a, **kw: pytest.fail("opened snapshot"))
    with pytest.raises(ValueError, match=expected):
        monarch.GeneratorServiceFactory(
            vllm_config=replica,
            numerics=resolve_numerics(cfg),
            weights=cfg.weights,
            expert_replay=cfg.algorithm.expert_replay,
            hf_ckpt_path="/unused",
            model_family=cfg.model.family,
            renderer_family=cfg.renderer.family,
            server_command=command,
            server_port=port,
            server_env=env,
        ).build()


def _worker(cached, branch):
    q = 1 if cached else 3
    decode = branch == "decode"
    return {
        "positions": [{"positions": [0, 1]}, {"positions": [2]}] if cached else [{"positions": [0, 1, 2]}],
        "attention": [
            {
                "query_lens": [q],
                "kv_lens": [3],
                "decode_tokens": q if decode else 0,
                "prefill_tokens": 0 if decode else q,
                "executed_branch": branch,
                "decode_splits": 4,
                "executed_splits": 4 if decode else 1,
                "local": local,
            }
            for local in (True, False)
        ],
    }


def test_cached_single_query_can_run_a_different_kernel_than_the_decode_plan():
    settings = resolve_numerics(_mini())
    stages = [(name, object()) for name in ("flex.relative_query", "flex.output", "flex.lse", "attention.output")]
    both = [_worker(False, "prefill"), _worker(True, "prefill"), _worker(True, "decode")]
    calls = attention_calls(settings, trainer_frames=[{"width": 3, "attention_stages": stages}], prefix_workers=both)
    assert calls == {
        "trainer": {"flex": 1},
        "prefill": {"local.prefill": 1, "full.prefill": 1},
        "cached_decode": {"local.decode": 1, "local.prefill": 1, "full.decode": 1, "full.prefill": 1},
    }
    with pytest.raises(ValueError, match="another model"):
        attention_calls(resolve_numerics(_make_config()), prefix_workers=both)
    with pytest.raises(ValueError, match="trainer"):
        attention_calls(settings, trainer_frames=[{"width": 3, "attention_stages": stages[:-2]}])
    with pytest.raises(ValueError, match="extent"):
        malformed = _worker(True, "decode")
        malformed["attention"][0]["kv_lens"] = [1]
        attention_calls(settings, prefix_workers=[malformed])
    for row in both[-1]["attention"]:
        del row["executed_branch"]
    assert attention_calls(settings, prefix_workers=both[-1:])["cached_decode"] is None


def _trajectory(request_id, version, routes=None):
    from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

    completion = Completion(
        (3, 4),
        (-1.0, -2.0),
        "stop",
        version,
        {"role": "assistant", "content": ""},
        request_id,
        routed_experts=routes,
    )
    return Rollout("s", version, RolloutStatus.COMPLETED, (Turn(completion, (1, 2)),))


@pytest.mark.parametrize(
    ("version", "weights", "request_id"), [(1, "b", "publish"), (1, "b", "resume"), (0, "a", "rollback")]
)
def test_after_each_transition_a_live_receiver_and_fresh_action_are_required(version, weights, request_id):
    evidence = PolicyEvidence(version, weights * 64, "c" * 64, 1.0)
    rollout = _trajectory(request_id, version)
    verify_fresh_request(rollout, expected=evidence, observed=evidence, previous_requests={"before"})
    with pytest.raises(ValueError, match="Reused"):
        verify_fresh_request(rollout, expected=evidence, observed=evidence, previous_requests={request_id})
    for change in ({"version": 1 - version}, {"weights_sha256": "d" * 64}, {"support_sha256": "e" * 64}):
        with pytest.raises(ValueError, match="policy"):
            verify_fresh_request(
                rollout, expected=evidence, observed=replace(evidence, **change), previous_requests=set()
            )
    (stop,) = rollout.turns
    early = replace(stop, completion=replace(stop.completion, finish_reason="length", request_id="early"))
    with pytest.raises(ValueError, match="complete trajectory"):
        verify_fresh_request(
            replace(rollout, turns=(early, stop)), expected=evidence, observed=evidence, previous_requests=set()
        )


def test_fixed_actions_require_real_shift_mask_ordered_routes_and_global_denominator():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torchtitan")
    from titaninfra.rl.diagnostics.lance_records import LanceDraw
    from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
    from titaninfra.rl.types import RolloutGroup

    config = _make_config(algorithm=_algorithm(expert_replay={"enabled": True}))
    policy = PolicyEvidence(1, "a" * 64, "b" * 64, config.rollout.temperature)
    routes = np.tile(np.arange(6, dtype=np.uint8), (3, 27, 1))
    buffer = io.BytesIO()
    np.save(buffer, routes, allow_pickle=False)
    artifact = RoutedExpertsArtifact(buffer.getvalue(), routes.shape, "uint8")
    groups, rows = [], {}
    for group_id in ("g0", "g1"):
        siblings = tuple(_trajectory(f"{group_id}-{i}", 1, artifact) for i in range(2))
        groups.append(RolloutGroup(group_id, "s", siblings, (1.0, -1.0)))
        for i in range(2):
            rows[group_id, i] = {
                "request_ids": [f"{group_id}-{i}"],
                "input_ids": [1, 2, 3],
                "labels": [2, 3, 4],
                "positions": [0, 1, 2],
                "padding_mask": [False, False, False],
                "loss_mask": [False, True, True],
                "action_indices": [1, 2],
                "temperature": [0, 1, 1],
                "advantages": [0, 1 - 2 * i, 1 - 2 * i],
                "behavior_logprobs": [-1, -2],
                "current_logprobs": [-1, -2],
                "routed_experts": routes,
            }
    rows["g0", 0]["current_logprobs"] = [-0.75, -2]
    draw = LanceDraw(1, tuple(groups), tuple(groups), None, 2, True, 2, True, rank_by_group={"g0": 0, "g1": 1})

    def report(inputs, *, tokens=8, trainer=policy):
        return fixed_action_drift(config, draw, inputs, behavior=policy, trainer=trainer, expected_tokens=tokens)

    result = report(rows)
    assert result["count"] == 8 and result["over_0_1"] == 1
    assert result["mae"] == 0.25 / 8 and result["over_0_1_fraction"] == 1 / 8
    assert result["max_excess"] == result["mean_excess"] == 0.15
    assert result["k3"] == pytest.approx((math.expm1(0.25) - 0.25) / 8)
    assert result["ess_fraction"] == pytest.approx((7 + math.exp(0.25)) ** 2 / (8 * (7 + math.exp(0.5))))
    assert result["binding_clips"] == 1 and result["ratio_clipped_fraction"] == 1 / 8
    with pytest.raises(ValueError, match="count"):
        report(rows, tokens=7)
    with pytest.raises(ValueError, match="temperature"):
        report(rows, trainer=replace(policy, temperature=0.5))
    for field, value in (
        ("loss_mask", [True, False, True]),
        ("padding_mask", [False, False, True]),
        ("action_indices", [2, 1]),
        ("temperature", [0, 0.5, 1]),
        ("positions", [0, 1, 0]),
        ("labels", [2, 4, 3]),
        ("image_sha256", ["f" * 64]),
        ("routed_experts", routes[:, :, ::-1]),
        ("behavior_logprobs", [-1, -3]),
        ("current_logprobs", [math.nan, -2]),
        ("old_logprobs", [-1, -2]),
    ):
        with pytest.raises(ValueError):
            report(rows | {("g1", 1): rows["g1", 1] | {field: value}})
