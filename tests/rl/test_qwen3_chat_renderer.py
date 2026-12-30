"""Qwen3 text rendering and stop handling, independent of public kernel admission."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _generator, _make_config, _resources
from titaninfra.config import RendererConfig
from titaninfra.rl.runtime.monarch import (
    _build_renderer,
    _resolve_renderer_family,
    _validate_renderer_family,
    _with_renderer_stop_policy,
)

STOPS = (151645, 151643)


def _chat_config():
    return _make_config(
        model=make_test_model_config(
            name="qwen3/0.6B", dp_shard=1, attn_backend="varlen", attn_mask_type="block_causal"
        ),
        resources=_resources(trainer_gpus=1, generator_gpus=1, max_concurrent_rollouts=4),
        renderer=RendererConfig(family="qwen3"),
        generator=_generator(
            stop_token_ids=STOPS, enforce_eager=True, enable_prefix_caching=False, async_scheduling=False
        ),
    )


def test_explicit_text_pair_and_legacy_mappings():
    assert RendererConfig().family == "kimi_vl"
    assert _resolve_renderer_family(_make_config()) == "kimi_vl"
    assert _validate_renderer_family("kimi_vl", "kimi_vl") == "kimi_vl"
    assert _validate_renderer_family("inkling2_loop", "inkling2_loop") == "inkling2_loop"
    cfg = _chat_config()
    assert _resolve_renderer_family(cfg) == "qwen3"
    with pytest.raises(ValueError, match="does not match"):
        _resolve_renderer_family(SimpleNamespace(model=cfg.model, renderer=RendererConfig(), generator=cfg.generator))
    for model, selected in [("qwen3", "inkling2_loop"), ("kimi_vl", "qwen3"), ("inkling2_loop", "qwen3")]:
        with pytest.raises(ValueError, match="does not match"):
            _validate_renderer_family(model, selected)
    with pytest.raises(ValueError, match="text-only"):
        _resolve_renderer_family(
            SimpleNamespace(
                model=make_test_model_config(name="qwen3/1.7B"), renderer=cfg.renderer, generator=cfg.generator
            )
        )
    with pytest.raises(ValueError, match="text-only"):
        _resolve_renderer_family(
            SimpleNamespace(
                model=cfg.model,
                renderer=cfg.renderer,
                generator=cfg.generator.model_copy(update={"image_inputs": True}),
            )
        )


@pytest.mark.parametrize("extra", [{"reasoning_effort": 0.0}, {"system_instruction": "unbound"}])
def test_no_silently_ignored_options(extra):
    with pytest.raises(ValueError, match="native messages"):
        RendererConfig(family="qwen3", **extra)


def test_reject_mismatched_actor_and_wrong_width_before_tokenizer(tmp_path):
    with pytest.raises(ValueError, match="configured renderer"):
        _build_renderer(str(tmp_path), model_family="qwen3", renderer_family="qwen3", renderer_config=RendererConfig())
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 28,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "tie_word_embeddings": True,
            }
        )
    )
    with pytest.raises(ValueError, match="tied Qwen3"):
        _build_renderer(str(tmp_path), model_family="qwen3", renderer_family="qwen3")


@pytest.fixture(scope="module")
def snapshot():
    location = os.environ.get("TITANINFRA_QWEN3_06B_HF")
    if not location:
        pytest.skip("requires the local Qwen/Qwen3-0.6B tokenizer and configs")
    return Path(location)


def test_both_actors_match_hf_chat_template_and_stops(snapshot):
    from titaninfra.data.sft_utils import load_tokenizer

    cfg = _chat_config()
    tokenizer = load_tokenizer(str(snapshot), local_files_only=True, trust_remote_code=False)
    family = _resolve_renderer_family(cfg)
    for renderer_config in [None, cfg.renderer]:
        renderer = _build_renderer(
            str(snapshot), model_family=cfg.model.family, renderer_family=family, renderer_config=renderer_config
        )
        for messages in [
            [{"role": "user", "content": "What is 1 + 2?\n1+2="}],
            [{"role": "system", "content": "Respond in Chinese."}, {"role": "user", "content": "你好"}],
        ]:
            prompt = renderer.render_prompt(messages)
            expected = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
            assert prompt == tuple(expected)
            assert prompt[-5:] == (151645, 198, 151644, 77091, 198)
        assert renderer.stop_token_ids == STOPS
        for stop in STOPS:
            parsed = renderer.parse_completion((18, stop), "stop")
            assert (parsed.content, parsed.stop_token_id) == ("3", stop)
            assert parsed.token_spans[-1].start == 1 and parsed.token_spans[-1].end == 2
        assert renderer.parse_completion((18,), "length").stop_token_id is None
        with pytest.raises(ValueError, match="image"):
            renderer.render_prompt([{"role": "user", "content": [{"type": "image"}]}])
        explicit = cfg.generator_for_replica()
        assert _with_renderer_stop_policy(explicit, renderer) is explicit
        empty = explicit.model_copy(update={"stop_token_ids": ()})
        assert _with_renderer_stop_policy(empty, renderer).stop_token_ids == STOPS
        wrong = explicit.model_copy(update={"stop_token_ids": STOPS[::-1]})
        with pytest.raises(ValueError, match="stop policy"):
            _with_renderer_stop_policy(wrong, renderer)


def test_reject_foreign_snapshot_settings(snapshot, tmp_path):
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"):
        (tmp_path / name).symlink_to((snapshot / name).resolve())
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": STOPS[::-1]}))
    with pytest.raises(ValueError, match="stop tokens"):
        _build_renderer(str(tmp_path), model_family="qwen3", renderer_family="qwen3")
    (tmp_path / "chat_template.jinja").write_text("different")
    with pytest.raises(ValueError, match="chat template"):
        _build_renderer(str(tmp_path), model_family="qwen3", renderer_family="qwen3")


@pytest.mark.parametrize("fused", [False, True])
def test_same_chat_request_reaches_the_default_server_and_trainer(fused, tmp_path):
    from titaninfra.config import FusedSwiGLU, KernelConfig, RLConfig
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec
    from titaninfra.rl.services.kernel_binding import requested_swiglu_depth

    cfg = _chat_config()
    if fused:
        cfg.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    restored = RLConfig.from_manifest(cfg.model_dump(mode="json"))
    command, _, _ = _default_generator_server_spec(restored, str(tmp_path))
    assert ("--worker-cls" in command) is fused
    assert requested_swiglu_depth(restored) == (28 if fused else 0)
    assert restored.train.receives_rollouts and not restored.train.uses_grain


def test_chat_export_format_does_not_grant_renderer_or_kernel_support():
    from titaninfra.rl.numerics import resolve_numerics, verify_worker_numerics

    recipe = _chat_config()
    settings = verify_worker_numerics(recipe)
    assert settings.weight_export == "qwen3_chat" and settings.renderer_family == "qwen3"
    assert settings.stop_token_ids == STOPS
    assert settings.generator_dtype is None and "generator_cast_points" in settings.pending
    historical = recipe.model_copy(update={"renderer": RendererConfig()})
    assert resolve_numerics(historical).weight_export == settings.weight_export
    with pytest.raises(ValueError, match="qwen3 chat renderer"):
        verify_worker_numerics(historical)


def test_chat_renderer_uses_the_declared_worker_not_the_name_or_export(monkeypatch):
    from titaninfra.config import _rl_numerics
    from titaninfra.config._decoder import RLWorker

    recipe = _chat_config()
    alias = SimpleNamespace(
        model=SimpleNamespace(name="qwen3/equivalent", family="qwen3"),
        renderer=recipe.renderer,
        generator=recipe.generator,
    )
    # The template adapter alone does not grant checkpoint publication.
    monkeypatch.setattr(_rl_numerics, "rl_worker", lambda _: RLWorker(qwen3_chat=True))
    assert _resolve_renderer_family(alias) == "qwen3"
    monkeypatch.setattr(_rl_numerics, "rl_worker", lambda _: RLWorker(weight_export="qwen3_chat"))
    with pytest.raises(ValueError, match="text-only"):
        _resolve_renderer_family(recipe)


def test_legacy_engine_probe_cannot_start_a_runtime_or_publish_without_a_template(tmp_path):
    import asyncio
    from unittest.mock import Mock

    from titaninfra.config._rl_numerics import requires_worker_renderer
    from titaninfra.rl.numerics import verify_worker_numerics
    from titaninfra.rl.runtime.monarch import MonarchRuntime
    from titaninfra.rl.services.trainer import RLTrainerService

    legacy = _make_config(model=make_test_model_config(name="qwen3/8B"))
    assert not requires_worker_renderer(legacy)
    assert verify_worker_numerics(legacy).renderer_family == "kimi_vl"
    assert requires_worker_renderer(_chat_config())
    assert requires_worker_renderer(_make_config())
    with pytest.raises(ValueError, match="does not match"):
        MonarchRuntime(legacy, hf_ckpt_path=str(tmp_path))

    transfer = Mock()
    service = RLTrainerService(legacy, str(tmp_path), transfer_factory=transfer)
    service._initialized = True
    service._version = 0
    with pytest.raises(ValueError, match="does not match"):
        asyncio.run(service.publish_weights(0))
    transfer.assert_not_called()
    assert not service._publish_incomplete


@pytest.mark.parametrize("flag", ["--worker-cls", "--worker_cls=unverified"])
def test_unrequested_generator_kernel_provider_is_rejected_at_the_actor_boundary(flag):
    from titaninfra.rl.runtime.monarch import GeneratorServiceFactory

    cfg = _chat_config()
    options = (flag,) if "=" in flag else (flag, "unverified")
    with pytest.raises(ValueError, match="kernel worker"):
        GeneratorServiceFactory(
            vllm_config=cfg.generator_for_replica(),
            hf_ckpt_path="/unused",
            model_family="qwen3",
            renderer_family="qwen3",
            server_command=("vllm", "serve", "/unused", *options),
            server_port=18090,
        )


@pytest.mark.parametrize(
    ("section", "change"),
    [
        ("generator", {"stop_token_ids": (151643,)}),
        ("generator", {"enforce_eager": False}),
        ("generator", {"enable_prefix_caching": True}),
        ("generator", {"image_inputs": True}),
        ("weights", {"verification_mode": "sampled"}),
        ("model", {"compile": True}),
        ("resources", {"trainer_gpus": 2}),
        ("model", {"name": "qwen3/1.7B"}),
    ],
)
def test_chat_rechecks_nested_changes_on_role_construction(section, change):
    from titaninfra.rl.services.trainer import _default_engine_factory

    config = _chat_config()
    for k, value in change.items():
        object.__setattr__(getattr(config, section), k, value)
    with pytest.raises(ValueError, match="Qwen3"):
        config.generator_for_replica()
    with pytest.raises(ValueError, match="Qwen3"):
        _default_engine_factory(config, "unused")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("field,value", [("temperature", 0.75), ("top_p", 0.7), ("seed", 19)])
def test_direct_worker_requires_the_same_sampling_point(fused, field, value):
    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec
    from titaninfra.rl.services.trainer import _default_engine_factory

    config = _chat_config()
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    object.__setattr__(config.generator, field, value)
    for build in (_default_generator_server_spec, _default_engine_factory):
        with pytest.raises(ValueError, match=field):
            build(config, "/unused")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("change", ["omitted", "matching", "extra", "endpoint", "slots", "sampling", "seed_type"])
def test_trainer_checks_actual_publication_target_before_engine(tmp_path, fused, change):
    import asyncio
    from unittest.mock import Mock

    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.rl.runtime.monarch import _generator_configs
    from titaninfra.rl.services.trainer import RLTrainerService

    config = _chat_config()
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    (target,) = _generator_configs(config)
    assert target.max_num_seqs == 4
    malformed = target.model_copy()
    object.__setattr__(malformed, "seed", False)
    targets = {
        "omitted": None,
        "matching": (target,),
        "extra": (target, target),
        "endpoint": (target.model_copy(update={"base_url": "http://127.0.0.1:18987"}),),
        "slots": (target.model_copy(update={"max_num_seqs": 5}),),
        "sampling": (target.model_copy(update={"temperature": 0.75}),),
        "seed_type": (malformed,),
    }[change]
    create = Mock(side_effect=AssertionError("reached engine"))
    service = RLTrainerService(config, str(tmp_path), generator_configs=targets, engine_factory=create)
    if change in {"omitted", "matching"}:
        with pytest.raises(AssertionError, match="reached engine"):
            asyncio.run(service.initialize())
        assert service._generator_configs == (target,)
        assert service._generator_configs[0] is not target
    else:
        with pytest.raises(ValueError, match="generator|Generator"):
            asyncio.run(service.initialize())
        create.assert_not_called()


def test_legacy_recipe_stays_readable_but_cannot_start_either_worker():
    from titaninfra.rl.runtime.monarch import MonarchRuntime, _default_generator_server_spec
    from titaninfra.rl.services.trainer import _default_engine_factory

    config = _chat_config().model_copy(update={"renderer": RendererConfig()})
    for build in (_default_generator_server_spec, _default_engine_factory):
        with pytest.raises(ValueError, match="qwen3 chat renderer"):
            build(config, "/unused")
    with pytest.raises(ValueError, match="does not match"):
        MonarchRuntime(config, hf_ckpt_path="/unused")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_qwen3_local_endpoint_matches_managed_listener(fused, host):
    from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, RLConfig, preflight
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec, _generator_configs

    config = _chat_config()
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    raw = config.model_dump(mode="json")
    raw["generator"]["base_url"] = f"http://{host}:18093/"
    config = RLConfig.model_validate(raw)
    preflight(rl=config, cluster=ClusterConfig(gpus_per_node=2)).require_valid()
    command, port, _ = _default_generator_server_spec(config, "/unused")
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == str(port) == "18093"
    assert _generator_configs(config)[0].base_url == f"http://{host}:18093"


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "url",
    [
        "http://remote.invalid:18090",
        "https://127.0.0.1:18090",
        "http://localhost",
        "http://127.0.0.1:18090/proxy",
        "http://localhost:18090?query",
        "http://localhost:18090#fragment",
        "http://user@localhost:18090",
    ],
)
def test_qwen3_refuses_a_client_disconnected_from_its_managed_listener(fused, url):
    from titaninfra.config import FusedSwiGLU, KernelConfig, RLConfig
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec

    config = _chat_config()
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    raw = config.model_dump(mode="json")
    raw["generator"]["base_url"] = url
    with pytest.raises(ValueError, match=r"Qwen3.*generator\.base_url"):
        RLConfig.model_validate(raw)
    object.__setattr__(config.generator, "base_url", url)
    with pytest.raises(ValueError, match=r"Qwen3.*generator\.base_url"):
        _default_generator_server_spec(config, "/unused")


def test_endpoint_restriction_does_not_change_other_recipes():
    url = "https://remote.invalid:18090/proxy"
    config = _make_config(generator=_generator(base_url=url))
    assert config.generator_for_replica().base_url == url
