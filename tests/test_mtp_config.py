"""Shared MTP recipe checks. No training stack or model weights required."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config
from titaninfra.compile_cache.profile import recipe_profile
from titaninfra.config import (
    AdamWConfig,
    DistMuonConfig,
    MTPConfig,
    ResolutionPolicy,
    RLConfig,
    StreamConfig,
    TrainConfig,
)
from titaninfra.config._execution import resolve_execution
from titaninfra.config._pipeline import validate_pipeline_batch
from titaninfra.config.mtp import prediction_lr, resolve_mtp_optimizer, validate_mtp, validate_mtp_assets


def _ordinary(**options):
    return make_test_train_config(data_loading="full_preload", **options)


def _profile(model, train, rl=None):
    return recipe_profile(model, train, world_size=2, rl=rl, role="rl" if rl else "trainer")


def test_disabled_and_builtin_round_trip():
    default = _ordinary()
    assert "mtp" not in default.model_dump()
    assert _ordinary(mtp=None).model_dump_json() == default.model_dump_json()
    enabled = default.model_copy(update={"mtp": {}})
    assert enabled.model_dump() == default.model_dump() | {"mtp": {"mtp_scale": 0.3}}
    assert TrainConfig.model_validate_json(enabled.model_dump_json()).mtp == MTPConfig()
    assert not enabled.mtp.detached
    assert resolve_execution(enabled).disable_accelerator_graphs
    with pytest.raises(ValueError, match="mtp"):
        enabled.model_copy(update={"accelerator_graph": "all_groups"})


@pytest.mark.parametrize("invalid", [True, 0, -1, "0.1", float("nan"), float("inf")])
def test_scale_is_numeric_finite_positive(invalid):
    with pytest.raises(ValueError, match="mtp_scale"):
        MTPConfig(mtp_scale=invalid)


@pytest.mark.parametrize("invalid", [
    {"beta1": 0.9}, {"anchors_per_microbatch": 4}, {"num_mtp_layers": 1},
    {"warm_start_path": "/sft"}, {"raw_model_path": "relative"},
])
def test_builtin_cannot_silently_drop_draft_or_architecture_choices(invalid):
    with pytest.raises(ValueError):
        MTPConfig.model_validate(invalid)


@pytest.mark.parametrize("rate", [1e-5, 7e-6])
def test_builtin_rate_preserves_explicit_default_across_recipe_and_compact_roundtrips(rate):
    original = _ordinary(mtp=MTPConfig())
    changed = original.model_copy(update={"mtp": {"lr": rate}})
    assert prediction_lr(None) is prediction_lr(original.mtp) is None
    assert prediction_lr(MTPConfig(raw_model_path="/draft", lr=rate)) is None
    assert original.mtp.model_dump() == {"mtp_scale": 0.3}
    assert changed.mtp.model_dump() == {"mtp_scale": 0.3, "lr": rate}
    assert changed.mtp.model_dump(exclude={"lr"}) == original.mtp.model_dump()
    assert changed.mtp.model_dump(include={"mtp_scale"}) == original.mtp.model_dump()
    assert changed.optimizer == original.optimizer
    assert prediction_lr(TrainConfig.model_validate_json(changed.model_dump_json()).mtp) == rate
    for options in ({"exclude_unset": True}, {"exclude_defaults": True}):
        assert prediction_lr(MTPConfig.model_validate_json(original.mtp.model_dump_json(**options))) is None
        assert prediction_lr(MTPConfig.model_validate_json(changed.mtp.model_dump_json(**options))) == rate
    with pytest.raises(ValueError, match="main optimizer"):
        resolve_mtp_optimizer(changed.mtp, changed.optimizer)


@pytest.mark.parametrize("invalid", [None, True, 0, -1, "1e-5", float("nan"), float("inf")])
def test_private_rate_requires_finite_positive_values(invalid):
    for draft in (MTPConfig(), MTPConfig(raw_model_path="/draft")):
        with pytest.raises(ValueError, match="lr"):
            draft.model_copy(update={"lr": invalid})
        assert "lr" not in draft.model_fields_set


def test_builtin_rate_keeps_legacy_grouping_and_rejects_unverified_matrix_overrides():
    from recipes.inkling2_mini import pretrain

    model = make_test_model_config(name="deepseek_v3/debugmodel")
    legacy = _ordinary(mtp=MTPConfig(), optimizer={"name": "MuonAdamW"})
    validate_mtp(model, legacy, legacy.mtp)
    explicit = MTPConfig(lr=1e-5)
    for rl in (False, True):
        validate_mtp(model, _ordinary(), explicit, rl=rl)
        for train in (legacy, pretrain.train):
            with pytest.raises(ValueError, match="Explicit built-in mtp.lr requires the native AdamW optimizer"):
                validate_mtp(model, train, explicit, rl=rl)


def test_detached_adamw_preserves_historical_settings_and_identity():
    from titaninfra.speculative.checkpoint import draft_recipe_sha256

    draft = MTPConfig(raw_model_path="/draft", lr=7e-6, beta1=0.81, beta2=0.91, eps=1e-7, weight_decay=0.03)
    main = _ordinary().optimizer.model_copy(update={
        "layer_lr_overrides": {"backbone": 0.5}, "state_dtype": "bf16", "adamw_moment_cpu_offload_fraction": 0.5,
    })
    historical = _ordinary(optimizer={"name": "MuonAdamW"}).optimizer
    for source in (None, main, historical):
        private = resolve_mtp_optimizer(draft, source)
        assert private == AdamWConfig(
            lr=7e-6, beta1=0.81, beta2=0.91, eps=1e-7, weight_decay=0.03,
            state_dtype="fp32", implementation="for-loop",
        )
        assert private is not source
        assert draft_recipe_sha256(draft, private) == draft_recipe_sha256(draft)
    assert main.layer_lr_overrides == {"backbone": 0.5}
    assert main.adamw_moment_cpu_offload_fraction == 0.5
    with pytest.raises(ValueError, match="validated"):
        resolve_mtp_optimizer(draft, SimpleNamespace(name="AdamW"))


@pytest.mark.parametrize("stage", ["pretrain", "sft", "grpo"])
def test_detached_dist_muon_uses_draft_rates_and_native_matrix_policy(stage):
    from recipes.inkling2_mini import grpo, pretrain, sft
    from titaninfra.speculative.checkpoint import draft_recipe_sha256

    target = {"pretrain": pretrain.train, "sft": sft.train, "grpo": grpo.config.train}[stage].optimizer
    draft = MTPConfig(raw_model_path="/draft", lr=7e-6, beta1=0.84, beta2=0.99, eps=1e-7, weight_decay=0.04)
    before = target.model_dump_json()
    private = resolve_mtp_optimizer(draft, target)
    assert isinstance(private, DistMuonConfig)
    assert private.lr == private.muon_lr == draft.lr
    assert (private.beta1, private.beta2, private.eps, private.weight_decay) == (0.84, 0.99, 1e-7, 0.04)
    assert private.muon_weight_decay == target.muon_weight_decay
    assert private.state_dtype == "fp32" and private.implementation == "for-loop"
    assert private.layer_lr_overrides is None and private.max_nccl_ctas_for_comms is None
    assert private.muon_gather_mode and not private.muon_include_router
    assert private.muon_scale_factor == 0.2 and private.muon_min_ndim_size == 4096
    assert private.dist_muon_ns_backend == "titaninfra" and not private.dist_muon_compile_ns
    assert private.muon_ns_dtype == "bf16"
    assert resolve_mtp_optimizer(draft, private) == private
    identity = draft_recipe_sha256(draft, private)
    assert identity != draft_recipe_sha256(draft)
    for target_edit in (
        {"lr": 0.001}, {"muon_lr": 0.03}, {"layer_lr_overrides": {"backbone": 0.1}}, {"max_nccl_ctas_for_comms": 2},
    ):
        moved = resolve_mtp_optimizer(draft, target.model_copy(update=target_edit))
        assert moved == private
        assert draft_recipe_sha256(draft, moved) == identity
    rerated = resolve_mtp_optimizer(draft.model_copy(update={"lr": 2e-5}), target)
    assert rerated.model_dump() == private.model_dump() | {"lr": 2e-5, "muon_lr": 2e-5}
    edits = {"muon_weight_decay": 0.06, "muon_momentum": 0.85, "muon_nesterov": False, "muon_ns_steps": 4}
    changed = resolve_mtp_optimizer(draft, target.model_copy(update=edits))
    assert changed.model_dump() == private.model_dump() | edits
    assert draft_recipe_sha256(draft, changed) != identity
    assert target.model_dump_json() == before


def test_detached_dist_muon_rejects_unavailable_math_and_unrelated_matrix_layouts():
    from recipes.inkling2_mini import pretrain

    draft = MTPConfig(raw_model_path="/draft")
    for edits in ({"dist_muon_ns_backend": "torchtitan"}, {"dist_muon_compile_ns": True}, {"muon_ns_dtype": "fp32"}):
        with pytest.raises(ValueError, match="eager TitanInfra BF16"):
            resolve_mtp_optimizer(draft, pretrain.train.optimizer.model_copy(update=edits))
    named = DistMuonConfig(lr=1e-5, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1, state_dtype="fp32")
    for target in (named, named.model_copy(update={"muon_min_ndim_size": 1})):
        with pytest.raises(ValueError, match="threshold-based complete matrices"):
            resolve_mtp_optimizer(draft, target)


@pytest.mark.parametrize("name", [
    "deepseek_v3/debugmodel", "deepseek_v3/671B", "deepseek_v3/671B_titaninfra",
    "deepseek_v4/debugmodel", "deepseek_v4/debugmodel-p3", "deepseek_v4/debugmodel-p3-gather",
    "deepseek_v4/debugmodel-p3-32k", "deepseek_v4/16B", "deepseek_v4/16B-csa", "deepseek_v4/16B-csa_titaninfra",
    "deepseek_v4/Flash", "deepseek_v4/Pro",
    "qwen3_5/debugmodel", "qwen3_5/debugmodel_moe", "qwen3_5/0.8B_titaninfra",
    "qwen3_5/2B", "qwen3_5/4B", "qwen3_5/9B", "qwen3_5/27B",
    "qwen3_5/35B-A3B", "qwen3_5/122B-A10B", "qwen3_5/397B-A17B",
])
def test_builtin_preflight_for_both_ordinary_stages(name):
    model = make_test_model_config(name=name)
    train = _ordinary(mtp=MTPConfig(mtp_scale=0.15))
    for stage in ("pretrain", "sft"):
        validate_pipeline_batch(model, train, stage=stage)
    with pytest.raises(ValueError, match="fsdp_unshard"):
        validate_pipeline_batch(model.model_copy(update={"fsdp_unshard_in_current_stream": True}), train)


@pytest.mark.parametrize("name", [
    "deepseek_v3/16B", "deepseek_v3/236B", "deepseek_v3/kimi_vl_a3b",
    "deepseek_v3/moonlight_16b_a3b", "qwen3/0.6B", "inkling2_loop/Mini",
])
def test_no_implicit_head_on_derivatives_or_detached_models(name):
    model = make_test_model_config(name=name)
    with pytest.raises(ValueError, match="mtp requires"):
        validate_pipeline_batch(model, _ordinary(mtp=MTPConfig()))


@pytest.mark.parametrize("flavor", ["16B-unknown", "16B-csa-extra", "debugmodel-p3-other", "Pro-csa"])
def test_v4_unregistered_mtp_suffix_fails_before_training_or_rl(flavor):
    model = make_test_model_config(name=f"deepseek_v4/{flavor}")
    for stage in ("pretrain", "sft"):
        with pytest.raises(ValueError, match=flavor):
            validate_pipeline_batch(model, _ordinary(mtp=MTPConfig()), stage=stage)
    with pytest.raises(ValueError, match=flavor):
        _make_config(
            model=model, renderer={"family": model.family}, generator=_generator(stop_token_ids=()),
            algorithm=_algorithm(expert_replay={"enabled": False}), mtp=MTPConfig(),
        )


def test_equivalent_prediction_layout_under_another_name_drives_grain_and_planning(monkeypatch):
    from titaninfra.config import _mtp_layout
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.planning.shapes import inspect_shapes

    source = make_test_model_config(name="deepseek_v4/16B-csa")
    alias = make_test_model_config(name="fixture/renamed")
    train = make_test_train_config(mtp=MTPConfig())
    with pytest.raises(ValueError, match="trainable prediction heads"):
        validate_mtp(alias, train, train.mtp)
    layout = _mtp_layout.prediction_layout(source, None)
    expected = inspect_shapes(source, train=train, dp_shard=1, layouts=False)
    monkeypatch.setattr(_mtp_layout, "prediction_layout", lambda model, base: layout)
    assert validate_grain_decoder(alias, train) == "builtin_mtp"
    assert inspect_shapes(alias, train=train, dp_shard=1, layouts=False) == expected
    validate_mtp(alias, train, train.mtp, rl=True)
    # The same dimensions do not qualify a hybrid predictor for Grain.
    hybrid = layout._replace(block="hybrid_full_attention")
    monkeypatch.setattr(_mtp_layout, "prediction_layout", lambda model, base: hybrid)
    with pytest.raises(ValueError, match="Hybrid Grain mtp"):
        validate_grain_decoder(alias, train)


def test_qwen_decoder_dimensions_alone_cannot_grant_a_predictor():
    from titaninfra.config import _mtp_layout
    from titaninfra.config._decoder import decoder_shape

    known = make_test_model_config(name="qwen3_5/0.8B")
    unknown = make_test_model_config(name="qwen3_5/other")
    with pytest.raises(ValueError, match="Unknown Qwen3.5 mtp"):
        _mtp_layout.prediction_layout(unknown, decoder_shape(known))


@pytest.mark.parametrize("rl", [False, True])
@pytest.mark.parametrize("actual", [0, 1, 3])
def test_mtp_binding_checks_materialized_prediction_depth(rl, actual):
    from titaninfra.config.mtp import validate_prediction_updates

    spec = SimpleNamespace(num_nextn_predict_layers=2, mtp_layers=[object(), object()])
    decoder = SimpleNamespace(config=spec, mtp_layers=[object() for _ in range(actual)])
    with pytest.raises(ValueError, match="materialize all configured prediction layers"):
        validate_prediction_updates(_ordinary(), decoder, rl=rl)


def test_qwen35_text_only_guard_covers_training_and_validation():
    model = make_test_model_config(name="qwen3_5/debugmodel")
    mtp = MTPConfig()
    text = StreamConfig(local="/text", tokenizer_name="qwen3_5")
    media = StreamConfig(local="/media", tokenizer_name="qwen3_5", resolution_policy=ResolutionPolicy())
    validate_mtp(model, _ordinary(mtp=mtp), mtp, streams=[text])
    with pytest.raises(ValueError, match="resolution_policy"):
        validate_mtp(model, _ordinary(mtp=mtp), mtp, streams=[text, media])
    with pytest.raises(ValueError, match="resolution_policy"):
        validate_pipeline_batch(model, _ordinary(mtp=mtp, val_streams=[media], eval_steps=1))


def test_qwen35_moe_keeps_the_existing_expert_layout_options():
    with pytest.warns(UserWarning, match="ep=2"):
        model = make_test_model_config(name="qwen3_5/debugmodel_moe", ep=2)
    validate_pipeline_batch(model, _ordinary(mtp=MTPConfig()), world_size=2)


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4"])
def test_grain_builtin_profile_selects_supervised_predictors(family):
    from titaninfra.config._grain import validate_grain_decoder

    model = make_test_model_config(name=f"{family}/debugmodel")
    train = make_test_train_config(mtp=MTPConfig())
    for stage in ("pretrain", "sft"):
        validate_pipeline_batch(model, train, stage=stage)
    assert validate_grain_decoder(model, train) == "builtin_mtp"
    with pytest.raises(ValueError, match="text-only"):
        validate_mtp(model, train, train.mtp, streams=[
            StreamConfig(local="/media", tokenizer_name="qwen3", resolution_policy=ResolutionPolicy()),
        ])


def test_builtin_rejects_unfrozen_hybrid_and_compiled_model():
    model = make_test_model_config(name="deepseek_v3/debugmodel")
    with pytest.raises(ValueError, match="Hybrid Grain mtp"):
        validate_pipeline_batch(make_test_model_config(name="qwen3_5/debugmodel"), make_test_train_config(mtp=MTPConfig()))
    with pytest.raises(ValueError, match="model.compile=False"):
        validate_pipeline_batch(model.model_copy(update={"compile": True}), _ordinary(mtp=MTPConfig()))


def test_mini_saved_recipe_and_hash_are_unchanged(tmp_path):
    from titaninfra.speculative.checkpoint import MINI_CONFIG_SHA256, MINI_DRAFT_SHA256, draft_recipe_sha256

    saved = {
        "lr": 1e-5, "mtp_scale": 0.3, "max_grad_norm": 1.0,
        "anchors_per_microbatch": 4, "anchor_chunk_size": 1,
    }
    identity = {"schema": 1, "train": saved, "assets": [MINI_DRAFT_SHA256, MINI_CONFIG_SHA256]}
    draft = MTPConfig(raw_model_path=str(tmp_path))
    assert draft.model_dump() == saved | {"raw_model_path": str(tmp_path)}
    assert draft_recipe_sha256(draft) == hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    assert TrainConfig.model_validate_json(_ordinary(mtp=draft).model_dump_json()).mtp == draft
    validate_mtp_assets(None)
    validate_mtp_assets(MTPConfig())
    with pytest.raises(ValueError, match="config.json"):
        validate_mtp_assets(draft)
    config = tmp_path / "config.json"
    config.write_text("{}")
    with pytest.raises(ValueError, match="Expected Inkling2 Loop"):
        validate_mtp_assets(draft)
    config.write_text('{"model_type": "inkling2_loop"}')
    with pytest.raises(ValueError, match="mtp_config"):
        validate_mtp_assets(draft)


def test_asset_admission_is_lazy_and_runs_without_rl(tmp_path):
    # A fresh interpreter must reach the real draft shape check without
    # relying on an RL import cached by a different test.
    config = {"model_type": "inkling2_loop", "text_config": {}, "mtp_config": {"num_hidden_layers": 2}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    script = dedent("""
        import sys
        sys.path.insert(0, sys.argv[1])

        class Guard:
            def find_spec(self, fullname, path, target=None):
                if fullname in {"titaninfra.rl", "monarch", "vllm"}:
                    raise AssertionError(f"Draft asset validation imported {fullname}")

        sys.meta_path.insert(0, Guard())
        from titaninfra.config import MTPConfig
        from titaninfra.config.mtp import validate_mtp_assets

        validate_mtp_assets(None)
        validate_mtp_assets(MTPConfig())
        draft = MTPConfig(raw_model_path=sys.argv[2])
        assert "titaninfra.speculative.checkpoint" not in sys.modules
        try:
            validate_mtp_assets(draft)
        except ValueError as exc:
            assert "num_hidden_layers" in str(exc), exc
        else:
            raise AssertionError("Accepted a two-layer draft for the three-layer decoder")
        assert "titaninfra.speculative.checkpoint" in sys.modules
    """)
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(Path(__file__).resolve().parents[1]), str(tmp_path)],
        check=True,
        timeout=60,
    )


def test_detached_capability_is_independent_of_builtin_prediction_and_routing(monkeypatch):
    from titaninfra.config import _mtp_layout

    train = _ordinary(mtp=MTPConfig(raw_model_path="/mini"))
    alias = make_test_model_config(name="fixture/renamed")
    with pytest.raises(ValueError, match="requires detached BF16"):
        validate_mtp(alias, train, train.mtp)
    monkeypatch.setattr(_mtp_layout, "detached_draft", lambda model: model is alias)
    validate_mtp(alias, train, train.mtp)
    validate_mtp(alias, train, train.mtp, rl=True)
    with pytest.raises(ValueError, match="raw_model_path"):
        validate_mtp(alias, train, MTPConfig())
    with pytest.raises(ValueError, match="requires detached BF16"):
        validate_mtp(make_test_model_config(name="inkling2_loop/Mini"), train, train.mtp)


def test_mini_dcp_requires_private_state_but_hf_initialization_is_allowed():
    model = make_test_model_config(name="inkling2_loop/Mini")
    draft = MTPConfig(raw_model_path="/mini")
    train = _ordinary(mtp=draft, initial_load_model_only=True, initial_load_path="/init")
    with pytest.raises(ValueError, match="full DCP"):
        validate_pipeline_batch(model, train)
    validate_pipeline_batch(model, train.model_copy(update={"initial_load_in_hf": True}))
    with pytest.raises(ValueError, match="anchors_per_document"):
        validate_pipeline_batch(model, _ordinary(mtp=draft.model_copy(update={"anchors_per_document": 2})))


@pytest.mark.parametrize("name", [
    "deepseek_v3/debugmodel", "deepseek_v4/debugmodel", "qwen3_5/debugmodel", "qwen3_5/debugmodel_moe",
])
def test_rl_location_objective_and_generator_are_independent(name):
    model = make_test_model_config(name=name)
    disabled = _make_config(
        model=model, renderer={"family": model.family}, generator=_generator(stop_token_ids=()),
        algorithm=_algorithm(expert_replay={"enabled": False}),
    )
    enabled = disabled.model_copy(update={"mtp": MTPConfig()})
    assert enabled.generator == disabled.generator
    assert enabled.model_dump() == disabled.model_dump() | {"mtp": {"mtp_scale": 0.3}}
    assert RLConfig.model_validate_json(enabled.model_dump_json()).mtp == MTPConfig()
    changed = enabled.model_copy(update={"mtp": {"lr": 1e-5}})
    assert prediction_lr(RLConfig.model_validate_json(changed.model_dump_json()).mtp) == 1e-5
    assert changed.train.optimizer == disabled.train.optimizer and changed.generator == disabled.generator
    for config in (disabled, enabled):
        with pytest.raises(ValueError, match="RLConfig.mtp"):
            config.model_copy(update={"train": {"mtp": MTPConfig()}})
    with pytest.raises(ValueError, match="RLConfig.mtp"):
        enabled.train.mtp = MTPConfig()
    with pytest.raises(ValueError, match="token-mean"):
        enabled.model_copy(update={"algorithm": {"loss_reduction": "sequence_mean"}})
    assert _profile(model, enabled.train, enabled) != _profile(model, disabled.train, disabled)


def test_profile_binds_objective_and_anchor_geometry_without_mount_paths():
    model = make_test_model_config(name="deepseek_v3/debugmodel")
    default = _profile(model, _ordinary())
    enabled = _profile(model, _ordinary(mtp=MTPConfig()))
    assert enabled != default
    assert enabled != _profile(model, _ordinary(mtp=MTPConfig(mtp_scale=0.2)))
    mini = make_test_model_config(name="inkling2_loop/Mini")
    draft = MTPConfig(raw_model_path="/private/draft")
    profile = _profile(mini, _ordinary(mtp=draft))
    assert "/private" not in json.dumps(profile)
    assert profile == _profile(mini, _ordinary(mtp=draft.model_copy(update={"raw_model_path": "/moved"})))
    assert profile != _profile(mini, _ordinary(mtp=draft.model_copy(update={"anchors_per_microbatch": 8})))


@pytest.mark.parametrize("language", ["en", "zh-CN"])
def test_guides_distinguish_training_from_serving(language):
    docs = Path(__file__).resolve().parents[1] / "docs" / language
    for page in ("config.md", "rl-settings.md"):
        text = (docs / page).read_text(encoding="utf-8")
        for entry in (
            "TrainConfig.mtp", "RLConfig.mtp", "TrainConfig.speculative", "RLConfig.speculative",
            "MTPConfig()", "DSparkConfig(raw_model_path=", "mtp_scale=0.3",
        ):
            assert entry in text
