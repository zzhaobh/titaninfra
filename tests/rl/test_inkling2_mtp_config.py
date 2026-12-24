"""Mini's draft objective is opt-in, separately bounded and single-turn only."""

import pytest
import torch

from examples.rl.inkling2_mini_grpo import build_config
from tests.conftest import _MUON_DEFAULTS
from titaninfra.config import Inkling2MTPConfig, RLConfig
from titaninfra.rl.services.inkling2_mtp import _draft_rows
from titaninfra.rl.services.trainer import TrainerService


@pytest.mark.parametrize(
    "gpus, ep, expected",
    [
        (4, None, (1, 4, 4)),
        (8, None, (1, 8, 8)),
        (8, 8, (1, 8, 8)),
        (8, 4, (2, 4, 4)),
    ],
)
def test_mini_training_mesh(gpus, ep, expected):
    recipe = build_config(gpus=gpus, ep=ep)
    assert (
        recipe.model.dp_replicate,
        recipe.model.dp_shard,
        recipe.model.ep,
    ) == expected
    assert recipe.resources.trainer_gpus == gpus
    routes = recipe.algorithm.expert_replay
    assert routes.enabled
    assert (routes.num_hidden_layers, routes.num_route_layers, routes.top_k, routes.num_experts) == (24, 48, 8, 128)
    assert recipe.generator.enable_prefix_caching
    assert recipe.generator.inkling2_r3_cache_isolation


@pytest.mark.parametrize("gpus, ep", [(4, 8), (8, 2), (8, 4.0), (8, True)])
def test_mini_rejects_invalid_ep(gpus, ep):
    with pytest.raises(ValueError, match="Inkling EP"):
        build_config(gpus=gpus, ep=ep)


@pytest.mark.parametrize("backend", ["standard", "deepep"])
@pytest.mark.parametrize("ep, expected", [(None, (1, 8, 8)), (4, (2, 4, 4))])
def test_saturated_mtp_r3_training_mesh(tmp_path, ep, expected, backend):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    recipe = build_mtp_config(mtp=draft, ep=ep, rollout_draft="factory", deterministic_training=True)
    recipe = recipe.model_copy(update={"model": {"ep_backend": backend}})
    restored = RLConfig.model_validate_json(recipe.model_dump_json())
    assert restored.model.ep_backend == backend and restored.deterministic_training
    with pytest.raises(ValueError, match="deterministic_training"):
        restored.model_copy(update={"train": {"seed": None}})
    with pytest.raises(ValueError, match="packed trimming"):
        restored.model_copy(update={"packed_trim_alignment": 128})
    assert (
        restored.model.dp_replicate,
        restored.model.dp_shard,
        restored.model.ep,
    ) == expected
    assert restored.algorithm.expert_replay.enabled
    assert restored.algorithm.expert_replay.num_route_layers == 48
    assert restored.generator.enable_prefix_caching
    assert restored.generator.inkling2_r3_cache_isolation
    assert restored.mtp == draft and restored.generator.inkling2_dspark == "factory"
    packed = recipe.model_dump()
    packed["balance_packed_rows"] = True
    if ep == 4:
        assert RLConfig.model_validate(packed).balance_packed_rows
    else:
        with pytest.raises(ValueError, match="balance_packed_rows requires"):
            RLConfig.model_validate(packed)


@pytest.mark.parametrize(
    ("settings", "window", "response"),
    [
        ({}, 32768, 16384),
        ({"context_tokens": 8192, "max_response_tokens": 4096}, 8192, 4096),
    ],
)
def test_draft_config_is_separate_from_policy_and_rollout(tmp_path, settings, window, response):
    disabled = build_config(tmp_path, saturated=True, **settings)
    assert disabled.mtp is None and "mtp" not in disabled.model_dump()
    assert disabled.model_dump_json() == disabled.model_copy(update={"mtp": None}).model_dump_json()
    config = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    assert config.mtp_scale == 0.3
    assert config.anchors_per_microbatch == 4 and config.anchor_chunk_size == 1
    assert all(field.description for field in type(config).model_fields.values())
    enabled = build_config(tmp_path, saturated=True, mtp=config, **settings)
    assert enabled.model_dump(exclude={"mtp"}) == disabled.model_dump()
    assert RLConfig.model_validate_json(enabled.model_dump_json()).mtp == config
    assert enabled.algorithm.expert_replay.enabled
    assert enabled.train.seq_len == enabled.generator.max_model_len == window
    assert enabled.rollout.max_response_tokens == enabled.generator.max_tokens == response
    assert "mtp_layers" not in enabled.model.model_dump()
    with pytest.raises(ValueError, match="mtp"):
        enabled.model_copy(update={"packed_trim_alignment": 128})
    with pytest.raises(ValueError, match="mtp"):
        enabled.model_copy(update={"environment": {**disabled.environment.model_dump(), "max_turns": 2}})


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_mtp_rejects_non_bf16_target_model(tmp_path, dtype):
    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    enabled = build_config(tmp_path, saturated=True, mtp=draft)
    data = enabled.model_dump()
    data["model"]["dtype"] = dtype
    with pytest.raises(ValueError, match="mtp requires detached BF16"):
        RLConfig.model_validate(data)


def test_mtp_rejects_vocab_override_at_trainer_construction(tmp_path, monkeypatch):
    from titaninfra.recipes.action import assets

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    enabled = build_config(tmp_path, saturated=True, mtp=draft)
    monkeypatch.setattr(assets, "read_override", lambda path: {"action": True})

    with pytest.raises(ValueError, match="original Inkling-2-Mini vocabulary"):
        TrainerService(enabled, str(tmp_path))


@pytest.mark.parametrize(
    "changes",
    [
        {"raw_model_path": "relative/path"},
        {"raw_model_path": ""},
        {"raw_model_path": "/"},
        {"raw_model_path": "/tmp/ "},
        {"lr": False},
        {"lr": "1e-5"},
        {"lr": float("inf")},
        {"beta1": False},
        {"beta1": -0.01},
        {"beta2": 1},
        {"beta2": "0.95"},
        {"eps": 0},
        {"eps": float("nan")},
        {"weight_decay": -0.01},
        {"weight_decay": float("inf")},
        {"mtp_scale": float("nan")},
        {"mtp_scale": -1},
        {"max_grad_norm": 0},
        {"anchors_per_microbatch": True},
        {"anchors_per_microbatch": 0},
        {"anchors_per_microbatch": 65},
        {"anchors_per_microbatch": 64.0},
        {"anchors_per_microbatch": "64"},
        {"anchors_per_document": 0},
        {"anchors_per_document": 33},
        {"anchors_per_document": True},
        {"anchors_per_document": "2"},
        {"anchor_chunk_size": 0},
        {"anchors_per_microbatch": 64, "anchor_chunk_size": 33},
        {"anchors_per_microbatch": 64, "anchor_chunk_size": False},
        {"anchor_chunk_size": 3, "anchors_per_microbatch": 2},
        {"num_mtp_layers": 1},
        {"speculative": True},
    ],
)
def test_draft_config_rejects_invalid_or_unrelated_knobs(changes):
    with pytest.raises(ValueError):
        Inkling2MTPConfig.model_validate({"raw_model_path": "/inputs/mini", **changes})


def test_draft_rows_preserve_document_and_finite_behavior_boundaries():
    from types import SimpleNamespace

    from titaninfra.rl.draft_supervision import build_draft_targets

    positions = torch.tensor([0, 1, 2, 0, 1, 0])
    padding = torch.tensor([False] * 5 + [True])
    leaf = SimpleNamespace(
        positions=positions,
        labels=torch.tensor([3, 4, 5, 6, 7, -100]),
        loss_mask=~padding,
        padding_mask=padding,
        generator_logprobs=torch.tensor([-1.0, float("nan"), -3.0, -1.0, -2.0, -1.0]),
    )
    taps = SimpleNamespace(
        positions=positions.clone(),
        padding_mask=padding.clone(),
        features=torch.zeros(6, 4, 2),
    )
    rows = _draft_rows(leaf, taps)
    assert rows.document_ids.tolist() == [1, 1, 1, 2, 2, -1]
    assert rows.action_mask.tolist() == [True, False, True, True, True, False]
    targets = build_draft_targets(rows.labels, rows.action_mask, rows.document_ids, rows.turn_ids, block_size=8)
    assert targets.counts.tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert targets.token_ids[3, 0] == 7
    taps.positions[3] = 3
    with pytest.raises(ValueError, match="align"):
        _draft_rows(leaf, taps)


@pytest.mark.parametrize("mode", [None, "factory", "online"])
def test_eight_gpu_mtp_recipe_keeps_the_same_target_and_data(tmp_path, mode):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    base = build_config(tmp_path, saturated=True)
    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path), mtp_scale=0.1, anchors_per_microbatch=8)
    recipe = build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode)
    assert recipe.mtp == draft
    assert recipe.generator.inkling2_dspark == mode
    assert recipe.model_dump(exclude={"mtp": True, "generator": {"inkling2_dspark"}}) == base.model_dump()
    assert recipe.algorithm.num_loss_chunks == 8 and recipe.mtp.anchor_chunk_size == 1
    assert recipe.resources.global_rollout_pool
    with pytest.raises(ValueError, match="Inkling2MTPConfig"):
        build_mtp_config(tmp_path, mtp=None)
    with pytest.raises(ValueError, match="inkling2_dspark"):
        build_mtp_config(tmp_path, mtp=draft, rollout_draft="unverified")


def test_deterministic_training_keeps_sampling_and_draft_choices(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    default = build_mtp_config(tmp_path, mtp=draft, rollout_draft="online")
    enabled = build_mtp_config(tmp_path, mtp=draft, rollout_draft="online", deterministic_training=True)
    assert "deterministic_training" not in default.model_dump()
    assert default.train.seed is None
    assert enabled.deterministic_training and enabled.train.seed == 0
    expected = default.model_dump()
    expected["deterministic_training"] = True
    expected["train"]["seed"] = 0
    assert enabled.model_dump() == expected
    assert RLConfig.model_validate_json(enabled.model_dump_json()).deterministic_training
    with pytest.raises(ValueError, match="train.seed"):
        default.model_copy(update={"deterministic_training": True})
    with pytest.raises(ValueError):
        enabled.model_copy(update={"deterministic_training": 1})
    with pytest.raises(ValueError, match="RLConfig.deterministic_training"):
        enabled.model_copy(update={"train": enabled.train.model_copy(update={"deterministic_training": True})})


def test_deterministic_trainer_seed_binds_both_sides_of_recovery(tmp_path):
    from titaninfra.rl.services.trainer import (
        TrainerStateError,
        _check_training_determinism,
    )

    config = build_config(tmp_path, saturated=True, deterministic_training=True)
    sidecar = {"deterministic_training_seed": 0}
    _check_training_determinism(config, sidecar, dict(sidecar))
    ordinary = build_config(tmp_path, saturated=True)
    _check_training_determinism(ordinary, {}, {})
    for bad in (
        {},
        {"deterministic_training_seed": 1},
        {"deterministic_training_seed": False},
    ):
        with pytest.raises(TrainerStateError, match="deterministic"):
            _check_training_determinism(config, sidecar, bad)
        with pytest.raises(TrainerStateError, match="deterministic"):
            _check_training_determinism(config, bad, sidecar)
    with pytest.raises(TrainerStateError, match="deterministic"):
        _check_training_determinism(ordinary, sidecar, sidecar)


@pytest.mark.parametrize("mode", (True, False))
def test_muon_compiler_policy_binds_both_recovery_records_and_identity(tmp_path, mode):
    from titaninfra.checkpointing.grain import _muon_recipe
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.rl.services.trainer import (
        TrainerStateError,
        _check_training_determinism,
        _optimizer_bindings,
    )
    from titaninfra.rl.task_pair import _runtime_identity

    legacy = build_config(tmp_path, saturated=True)
    key = "muon_ns_inductor_deterministic"
    assert key not in legacy.train.optimizer.model_dump()
    assert key not in _muon_recipe(legacy.train)
    assert _optimizer_bindings(legacy) == {}
    assert key not in _runtime_identity(legacy, ())["optimization"]
    cfg = legacy.model_copy(update={"train": {"optimizer": {key: mode}}})
    wire = {key: mode}
    assert _optimizer_bindings(cfg) == wire
    assert _muon_recipe(cfg.train) == {**_muon_recipe(legacy.train), **wire}
    assert _runtime_identity(cfg, ())["optimization"][key] is mode
    assert getattr(_build_optimizer_config(cfg.train, [], cfg.model, stage="rl"), key) is mode
    assert getattr(RLConfig.model_validate_json(cfg.model_dump_json()).train.optimizer, key) is mode
    _check_training_determinism(cfg, wire, dict(wire))
    for bad in ({}, {key: not mode}, {key: int(mode)}, {key: None}):
        with pytest.raises(TrainerStateError, match=key):
            _check_training_determinism(cfg, wire, bad)
        with pytest.raises(TrainerStateError, match=key):
            _check_training_determinism(cfg, bad, wire)
    with pytest.raises(TrainerStateError, match=key):
        _check_training_determinism(legacy, wire, wire)
    for invalid in ("true", 0, 1):
        with pytest.raises(ValueError, match=key):
            legacy.train.model_copy(update={"optimizer": {key: invalid}})
    plain = cfg.train.optimizer.model_dump(exclude={*_MUON_DEFAULTS, "muon_qk_clip_tau", key})
    adam = {**plain, "name": "AdamW"}
    for value in (mode, None):
        with pytest.raises(ValueError, match=key):
            cfg.train.model_copy(update={"optimizer": {**adam, key: value}})
    with pytest.raises(ValueError, match="Field required"):
        cfg.train.model_copy(update={"optimizer": {"name": "AdamW"}})
    switched = cfg.model_copy(update={"train": {"optimizer": adam}}).train
    assert switched.receives_rollouts and not switched.uses_grain
    assert switched.optimizer.name == "AdamW"
    assert key not in switched.optimizer.model_dump()
    assert getattr(cfg.train.optimizer, key) is mode


def test_projected_flex_binds_only_strict_torchtitan_options(monkeypatch):
    from titaninfra.models.inkling2_loop import attention

    options = {
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "triton.enable_fp_fusion": False,
    }
    captured = {}
    monkeypatch.setattr(attention.FlexInnerAttention, "inductor_configs", options)
    monkeypatch.setattr(attention, "_compiled_projected_flex_attention", None)
    monkeypatch.setattr(attention, "compile", lambda fn, **kw: captured.update(kw) or fn)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
    with pytest.raises(ValueError, match="strict"):
        attention.bind_deterministic_flex()
    monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
    assert attention.bind_deterministic_flex() == options
    assert captured["options"] == options and captured["fullgraph"]
    assert attention._compiled_projected_flex_attention is attention._projected_flex_attention
    options["triton.enable_fp_fusion"] = True
    with pytest.raises(ValueError, match="triton.enable_fp_fusion"):
        attention.bind_deterministic_flex()


def test_mtp_document_cap_reserves_all_anchor_slots_and_preserves_default_receipt(
    tmp_path,
):
    from examples.rl.inkling2_mini_grpo import build_mtp_config
    from titaninfra.rl.inkling2_draft import draft_recipe_sha256

    ordinary = Inkling2MTPConfig(raw_model_path=str(tmp_path), anchors_per_microbatch=8)
    assert "anchors_per_document" not in ordinary.model_dump()
    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path), anchors_per_document=2, anchors_per_microbatch=8)
    assert draft_recipe_sha256(draft) != draft_recipe_sha256(ordinary)
    cfg = build_mtp_config(tmp_path, mtp=draft, max_num_documents=4)
    assert cfg.max_num_documents == 4
    assert RLConfig.model_validate_json(cfg.model_dump_json()).mtp.anchors_per_document == 2
    for cap in (None, 5):
        with pytest.raises(ValueError, match="max_num_documents"):
            build_mtp_config(tmp_path, mtp=draft, max_num_documents=cap)
    with pytest.raises(ValueError, match="anchors_per_document"):
        Inkling2MTPConfig(raw_model_path=str(tmp_path), anchors_per_document=5)


@pytest.mark.parametrize(
    "settings",
    [
        {"warm_start_path": "/sft"},
        {"warm_start_manifest_sha256": "b" * 64},
        {"warm_start_path": "relative", "warm_start_manifest_sha256": "b" * 64},
        {"warm_start_path": "/sft", "warm_start_manifest_sha256": "A" * 64},
        {"warm_start_path": "/sft", "warm_start_manifest_sha256": "b" * 63},
        {"warm_start_path": "/sft", "warm_start_manifest_sha256": "z" * 64},
    ],
)
def test_warm_draft_requires_an_absolute_path_and_trusted_manifest(settings):
    with pytest.raises(ValueError, match="warm_start"):
        Inkling2MTPConfig(raw_model_path="/raw", **settings)


def test_warm_draft_identity_survives_relocation_and_requires_calibrated_online_boot(
    tmp_path,
):
    from examples.rl.inkling2_mini_grpo import build_mtp_config
    from titaninfra.rl.inkling2_draft import draft_recipe_sha256

    def identity(path, pin):
        return Inkling2MTPConfig(raw_model_path="/raw", warm_start_path=path, warm_start_manifest_sha256=pin)

    warm = identity("/source", "a" * 64)
    assert draft_recipe_sha256(warm) == draft_recipe_sha256(identity("/relocated", "a" * 64))
    assert draft_recipe_sha256(warm) != draft_recipe_sha256(identity("/source", "b" * 64))
    assert draft_recipe_sha256(warm) != draft_recipe_sha256(Inkling2MTPConfig(raw_model_path="/raw"))
    assert build_mtp_config(tmp_path, mtp=warm).generator.inkling2_dspark is None
    assert build_mtp_config(tmp_path, mtp=warm, rollout_draft="factory").generator.inkling2_dspark == "factory"
    train_only = build_mtp_config(tmp_path, mtp=warm).model_dump()
    field = "inkling2_warm_target_pair_sha256"
    assert field not in train_only["generator"]
    train_only["generator"]["inkling2_dspark"] = "online"
    with pytest.raises(ValueError, match=field):
        RLConfig.model_validate(train_only)
    train_only["generator"][field] = "c" * 64
    online = RLConfig.model_validate(train_only)
    assert online.generator.inkling2_warm_target_pair_sha256 == "c" * 64
    assert RLConfig.model_validate_json(online.model_dump_json()).generator.inkling2_warm_target_pair_sha256 == "c" * 64

    for mode in (None, "factory"):
        with pytest.raises(ValueError, match=field):
            RLConfig.model_validate(train_only | {"generator": train_only["generator"] | {"inkling2_dspark": mode}})
    for invalid in ("C" * 64, "c" * 63, 123):
        with pytest.raises(ValueError, match=field):
            RLConfig.model_validate(train_only | {"generator": train_only["generator"] | {field: invalid}})
    ordinary = build_mtp_config(tmp_path, mtp=Inkling2MTPConfig(raw_model_path="/raw"), rollout_draft="online")
    assert field not in ordinary.model_dump()["generator"]
    with pytest.raises(ValueError, match=field):
        RLConfig.model_validate(train_only | {"mtp": ordinary.mtp.model_dump()})


def test_64_anchor_budget_keeps_independent_chunk_and_document_caps(tmp_path):
    draft = Inkling2MTPConfig(
        raw_model_path=str(tmp_path),
        anchors_per_microbatch=64,
        anchor_chunk_size=32,
        anchors_per_document=32,
    )
    config = build_config(tmp_path, saturated=True, mtp=draft, max_num_documents=2)
    assert RLConfig.model_validate_json(config.model_dump_json()).mtp == draft
    with pytest.raises(ValueError, match="max_num_documents"):
        build_config(tmp_path, saturated=True, mtp=draft, max_num_documents=3)


@pytest.mark.parametrize("mode", ["factory", "online"])
def test_verification_cap_never_reconfigures_draft_training(tmp_path, mode):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path), anchors_per_microbatch=64, anchor_chunk_size=4)
    base = build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode)
    capped = build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode, dspark_verify_cap=1)
    assert capped.generator.inkling2_dspark_verify_cap == 1
    assert capped.model_dump(exclude={"generator": {"inkling2_dspark_verify_cap"}}) == base.model_dump()
    with pytest.raises(ValueError, match="inkling2_dspark_verify_cap"):
        build_mtp_config(tmp_path, mtp=draft, dspark_verify_cap=1)
    with pytest.raises(ValueError, match="inkling2_dspark_verify_cap"):
        build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode, dspark_verify_cap=True)


def test_independent_mtp_loss_probe_is_separate_from_auto_logging(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    data = build_mtp_config(tmp_path, mtp=draft).model_dump()
    name = "inkling2_mtp_loss_probe"
    probes = data["train"]["logging"].setdefault("rl", {})
    assert name not in probes
    probes[name] = True
    assert RLConfig.model_validate(data).train.logging.rl.inkling2_mtp_loss_probe
    with pytest.raises(ValueError, match=name):
        RLConfig.model_validate(data | {"mtp": None})
    probes[name] = 1
    with pytest.raises(ValueError, match=name):
        RLConfig.model_validate(data)


def test_first_forward_probe_is_opt_in_and_requires_mini_mtp_determinism(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    base = build_mtp_config(tmp_path, mtp=draft, deterministic_training=True)
    data = base.model_dump()
    probes = data["train"]["logging"].setdefault("rl", {})
    assert "inkling2_forward_probe" not in probes
    probes["inkling2_forward_probe"] = True
    assert RLConfig.model_validate(data).train.logging.rl.inkling2_forward_probe
    for change in ({"mtp": None}, {"deterministic_training": False}):
        with pytest.raises(ValueError, match="inkling2_forward_probe"):
            RLConfig.model_validate(data | change)
    probes["inkling2_forward_probe"] = 1
    with pytest.raises(ValueError, match="inkling2_forward_probe"):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("mode", [None, "factory", "online"])
def test_decode_split_never_changes_the_mtp_training_recipe(tmp_path, mode):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    stock = build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode)
    trial = build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode, single_decode_split=True)
    assert trial.generator.inkling2_single_decode_split is True
    assert trial.model_dump(exclude={"generator": {"inkling2_single_decode_split"}}) == stock.model_dump()
    with pytest.raises(ValueError, match="inkling2_single_decode_split"):
        build_mtp_config(tmp_path, mtp=draft, rollout_draft=mode, single_decode_split=1)


def test_mini_ep8_runtime_probe_uses_the_allocated_rank_count(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    base = build_mtp_config(tmp_path, mtp=draft, ep=8, deterministic_training=True)
    config = base.model_copy(
        update={
            "model": {"ep_backend": "deepep", "dp_shard": -1},
            "train": {
                "optimizer": {"muon_ns_inductor_deterministic": False},
                "logging": {"rl": {"inkling2_muon_runtime_probe": True}},
            },
        }
    )
    assert config.train.logging.rl.inkling2_muon_runtime_probe
    assert config.resources.trainer_gpus == config.model.ep == 8
    with pytest.raises(ValueError, match="inkling2_muon_runtime_probe requires DP8/EP8"):
        config.model_copy(update={"model": {"ep": 4}})


def test_muon_expert_probe_requires_the_supported_training_recipe(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    base = build_mtp_config(
        tmp_path,
        mtp=Inkling2MTPConfig(raw_model_path=str(tmp_path)),
        deterministic_training=True,
    )
    key = "inkling2_muon_expert_probe"
    assert key not in base.model_dump()["train"]["logging"].get("rl", {})
    explicit = base.model_copy(update={"train": {"logging": {"rl": base.train.logging.rl}}})
    disabled = explicit.model_copy(update={"train": {"logging": {"rl": {key: False}}}})
    assert disabled.model_dump() == explicit.model_dump()
    active = explicit.model_dump()
    active["train"]["logging"]["rl"].update(inkling2_forward_probe=True, inkling2_muon_expert_probe=True)
    enabled = RLConfig.model_validate(active)
    restored = RLConfig.model_validate_json(enabled.model_dump_json())
    assert restored.train.logging.rl.inkling2_muon_expert_probe is True
    missing_forward = enabled.train.model_dump()
    missing_forward["logging"]["rl"]["inkling2_forward_probe"] = False
    # Reach the probe eligibility check with a valid AdamW recipe.
    adam = enabled.train.optimizer.model_dump(
        exclude={*_MUON_DEFAULTS, "muon_qk_clip_tau", "muon_ns_inductor_deterministic"}
    )
    for change in (
        {"train": active["train"] | {"optimizer": adam | {"name": "AdamW"}}},
        {"train": missing_forward},
        {"deterministic_training": False},
        {"mtp": None},
        {"algorithm": active["algorithm"] | {"expert_replay": {"enabled": False}}},
        *(
            {"train": active["train"] | {"optimizer": active["train"]["optimizer"] | {field: value}}}
            for field, value in (
                ("muon_ns_dtype", "fp32"),
                ("muon_gather_mode", True),
            )
        ),
    ):
        with pytest.raises(ValueError, match=key):
            RLConfig.model_validate(active | change)


def test_public_router_probe_requires_forward_probe(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    base = build_mtp_config(tmp_path, mtp=draft, deterministic_training=True)
    assert "inkling2_router_probe" not in base.model_dump()["train"]["logging"].get("rl", {})
    with pytest.raises(ValueError, match="requires.*forward_probe"):
        OnlineDraft(draft, probe_router=True)


def test_public_mix_probe_requires_router_probe(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    draft = Inkling2MTPConfig(raw_model_path=str(tmp_path))
    base = build_mtp_config(tmp_path, mtp=draft, deterministic_training=True)
    assert "inkling2_mix_probe" not in base.model_dump()["train"]["logging"].get("rl", {})
    with pytest.raises(ValueError, match="requires.*router_probe"):
        OnlineDraft(draft, probe_forward=True, probe_mix=True)
