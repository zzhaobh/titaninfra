"""Keep training choices, admission and optimizer identities stable across the MTP API migration."""

import json

import pytest

from recipes.inkling2_mini import grpo, pretrain, sft
from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_preflight_mtp import _policy
from titaninfra.config import (
    AdamWConfig,
    ClusterConfig,
    DistMuonConfig,
    DSparkConfig,
    MTPConfig,
    RLConfig,
    TrainConfig,
    preflight,
)
from titaninfra.planning.admission import bind_launch
from titaninfra.planning.plan import digest
from titaninfra.speculative.binding import bind_draft_optimizer

# Original Mini draft payload and schema-1 optimizer receipt, before either
# public request was called "speculative". No asset directory is needed.
_DRAFT = {
    "raw_model_path": "/models/mini-raw",
    "mtp_scale": 0.3,
    "lr": 1e-5,
    "max_grad_norm": 1.0,
    "anchors_per_microbatch": 4,
    "anchor_chunk_size": 1,
}
_ADAMW_V1 = "2bdebbec399be4159ee18296013b841bae397c49c8fe71b054f4a68293903c0d"


def _recipe(model, config: TrainConfig | RLConfig):
    return {"rl": config} if isinstance(config, RLConfig) else {"model": model, "train": config}


def _v2_fingerprint(model, control, mtp):
    """Rebuild the historical input independently of both enabled serializers."""
    fields = control.model_dump(mode="json") | {"mtp": mtp}
    payload = fields if isinstance(control, RLConfig) else {"model": model.model_dump(mode="json"), "train": fields}
    optimizer = payload["train"]["optimizer"]
    if optimizer.get("layer_lr_overrides") is not None:
        optimizer["layer_lr_overrides"] = list(optimizer["layer_lr_overrides"].items())
    return digest(payload)


def _round_trip(control, old, new, wire):
    for key, config in (("mtp", old), ("speculative", new)):
        expected = control.model_dump(mode="json") | {key: wire}
        assert json.loads(config.model_dump_json()) == expected
        restored = type(control).model_validate_json(json.dumps(expected))
        assert type(restored.speculative) is type(new.speculative)
        assert restored.speculative == config.speculative == new.speculative
        assert restored.model_dump(mode="json") == expected


@pytest.mark.parametrize("control", [sft.train, grpo.config], ids=["train", "rl"])
def test_training_disabled_and_duplicate_sources_rejected_before_admission(control):
    disabled = control.model_copy(update={"speculative": None})
    assert disabled.speculative is control.speculative is None
    assert disabled.model_dump() == control.model_dump()
    assert {"speculative", "mtp"}.isdisjoint(disabled.model_dump())
    draft = DSparkConfig(raw_model_path=_DRAFT["raw_model_path"])
    on = control.model_copy(update={"speculative": draft})
    assert on.model_copy(update={"speculative": None}).model_dump() == disabled.model_dump()
    for legacy in (_DRAFT, {"mtp_scale": 0.3}):
        with pytest.raises(ValueError, match="speculative"):
            type(control).model_validate(control.model_dump(mode="json") | {"mtp": legacy, "speculative": _DRAFT})
    with pytest.raises(ValueError, match="speculative"):
        on.model_copy(update={"mtp": MTPConfig(raw_model_path=draft.raw_model_path)})
    with pytest.raises(ValueError, match="draft_only"):
        control.model_copy(update={"mtp": DSparkConfig(raw_model_path=draft.raw_model_path, draft_only=True)})


@pytest.mark.parametrize("top_level", [False, True])
def test_rl_cannot_choose_a_training_objective_inside_train(top_level):
    draft = DSparkConfig(raw_model_path=_DRAFT["raw_model_path"])
    update = {"train": {"speculative": draft}}
    if top_level:
        update["speculative"] = draft
    with pytest.raises(ValueError, match="RLConfig|[Ss]peculative"):
        grpo.config.model_copy(update=update)


@pytest.mark.parametrize("recipe", [sft, grpo], ids=["train", "rl"])
def test_private_rate_changes_invalidate_admission_but_explicit_defaults_do_not(recipe):
    control = recipe.config if recipe is grpo else recipe.train
    minimal = DSparkConfig(raw_model_path=_DRAFT["raw_model_path"])
    old = control.model_copy(update={"mtp": MTPConfig(raw_model_path=minimal.raw_model_path)})
    previous = preflight(cluster=recipe.cluster, **_recipe(recipe.model, old))
    for draft in (minimal, DSparkConfig(**_DRAFT)):
        enabled = control.model_copy(update={"speculative": draft})
        plan = preflight(cluster=recipe.cluster, **_recipe(recipe.model, enabled))
        assert plan.to_json() == previous.to_json()
        assert plan.require_valid().draft_optimizer == previous.require_valid().draft_optimizer
    changed = control.model_copy(update={"speculative": minimal.model_copy(update={"lr": 7e-6})})
    edited = _recipe(recipe.model, changed)
    assert preflight(cluster=recipe.cluster, **edited).recipe_sha256 != previous.recipe_sha256
    with pytest.raises(ValueError, match="differs from preflight"):
        previous.explain(**edited)


@pytest.mark.parametrize("rl", [False, True], ids=["train", "rl"])
@pytest.mark.parametrize("options", [{}, {"lr": 1e-5, "mtp_scale": 0.2}], ids=["inherit", "explicit-default-lr"])
def test_builtin_heads_stay_joint_and_preserve_explicit_group_rates(rl, options):
    from titaninfra.rl.task_pair import resolve_task_pair

    name = "deepseek_v3/debugmodel"
    model = make_test_model_config(name=name)
    if rl:
        # _policy explicitly supplies mtp=None. Start with neither request field set.
        control = RLConfig.model_validate_json(_policy(name, enabled=False).model_dump_json())
    else:
        control = make_test_train_config(data_loading="full_preload")
    wire = {"mtp_scale": 0.3} | options
    old = control.model_copy(update={"mtp": MTPConfig(**options)})
    new = control.model_copy(update={"speculative": MTPConfig(**options)})
    assert type(new.speculative) is MTPConfig and not new.speculative.detached
    _round_trip(control, old, new, wire)
    if rl:
        assert new.train.speculative is None and new.generator == control.generator
        assert new.generator.speculative is None
        pair = resolve_task_pair(new)
        assert pair is not None and pair == resolve_task_pair(old)
    cluster = ClusterConfig(gpus_per_node=3 if rl else 1)
    old_plan = preflight(cluster=cluster, **_recipe(model, old))
    plan = preflight(cluster=cluster, **_recipe(model, new))
    assert plan.recipe_sha256 == _v2_fingerprint(model, control, wire)
    assert plan.to_json() == old_plan.to_json()
    candidate = plan.require_valid()
    assert candidate.draft_optimizer is None
    assert candidate.shapes.effective_layers == candidate.shapes.num_layers + 1
    explanation = old_plan.explain(**_recipe(model, new))
    assert explanation.speculative.training == "mtp"
    assert explanation.speculative.owner == "target"
    assert explanation.speculative.generation is None
    rates = explanation.learning_rates
    private = [rate for rate in rates if rate.role == "prediction"]
    assert [rate.initial_lr.resolved for rate in private] == ([1e-5] if options else [])
    assert all(rate.optimizer_type == "AdamW" for rate in private)


@pytest.mark.parametrize("recipe", [pretrain, sft, grpo], ids=["pretrain", "sft", "rl"])
@pytest.mark.parametrize("options", [{}, {"lr": 7e-6, "beta1": 0.81, "max_grad_norm": 0.7, "anchor_chunk_size": 2}])
def test_dspark_reuses_legacy_plan_and_backbone_layout(recipe, options, tmp_path, monkeypatch):
    rl = recipe is grpo
    control = recipe.config if rl else recipe.train
    model = recipe.model
    wire = _DRAFT | options
    args = {"raw_model_path": wire["raw_model_path"]} | options
    legacy = MTPConfig(**args)
    old = control.model_copy(update={"mtp": legacy})
    new = control.model_copy(update={"speculative": DSparkConfig(**args)})
    assert type(old.speculative) is type(new.speculative) is DSparkConfig
    _round_trip(control, old, new, wire)
    current = _recipe(model, new)
    plan = preflight(cluster=recipe.cluster, analyze_shapes=True, **current)
    previous = preflight(cluster=recipe.cluster, analyze_shapes=True, **_recipe(model, old))
    description = previous.explain(**current)
    assert description.speculative.training == "dspark"
    assert description.speculative.owner == "draft"
    assert description.speculative.raw_model_path == wire["raw_model_path"]
    assert description.speculative.generation is None
    assert description.speculative == previous.explain(**_recipe(model, old)).speculative
    assert description.draft_optimizer.independent_state.source.endswith(".speculative.raw_model_path")
    reloaded = type(control).model_validate_json(new.model_dump_json())
    repeated = preflight(cluster=recipe.cluster, analyze_shapes=True, **_recipe(model, reloaded))
    assert plan.version == 2 and plan.recipe_sha256 == _v2_fingerprint(model, control, wire)
    assert previous.to_json() == plan.to_json() == repeated.to_json()
    path = tmp_path / "legacy.json"
    path.write_text(previous.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE" if rl else "LOCAL_WORLD_SIZE", "8")
    selected = bind_launch(**current, world_size=None if rl else 8)
    assert selected == plan.require_valid()

    baseline = preflight(cluster=recipe.cluster, analyze_shapes=True, **_recipe(model, control)).require_valid()
    assert baseline.draft_optimizer is None
    assert selected.inputs == baseline.inputs and selected.mesh == baseline.mesh
    assert selected.shapes.layouts and digest(selected.shapes.layouts) == digest(baseline.shapes.layouts)
    assert selected.shapes == baseline.shapes
    if rl:
        from titaninfra.rl.task_pair import mini_dist_muon_digest

        assert new.train.speculative is None and new.train == control.train
        assert new.generator == control.generator and new.algorithm == control.algorithm
        assert new.generator.speculative is None and new.generator.inkling2_dspark is None
        assert (new.max_num_documents, new.packed_trim_alignment) == (1, None)
        assert mini_dist_muon_digest(new) == mini_dist_muon_digest(old) == mini_dist_muon_digest(control)
        assert mini_dist_muon_digest(new)
        train = new.train
    else:
        from titaninfra.checkpointing.grain import _mini_dist_muon_recipe
        from titaninfra.config._grain_schedule import layer_rates, schedule_recipe
        from titaninfra.config.mtp import validate_mtp

        (stream,) = recipe.streams
        validate_mtp(model, new, new.speculative, streams=[stream])
        assert stream.pack_strategy.value == ("hard_truncate" if recipe is pretrain else "full_sample")
        assert selected.inputs.token_target == 16 * new.seq_len
        mesh = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
        assert _mini_dist_muon_recipe(new, mesh) == _mini_dist_muon_recipe(control, mesh)
        assert (schedule_recipe(new), layer_rates(new)) == (schedule_recipe(control), layer_rates(control))
        train = new

    target = train.optimizer
    original = bind_draft_optimizer(legacy, target)
    bound = bind_draft_optimizer(
        new.speculative, target, planned=selected.draft_optimizer, saved=original.recipe_sha256
    )
    assert original == bound and bound.optimizer == repeated.require_valid().draft_optimizer
    assert isinstance(bound.optimizer, DistMuonConfig) and bound.optimizer is not target
    assert bound.optimizer.lr == bound.optimizer.muon_lr == wire["lr"]
    assert bound.optimizer.beta1 == wire.get("beta1", 0.9)
    assert bound.optimizer.layer_lr_overrides is None and target.layer_lr_overrides
    if not options:
        saved = bind_draft_optimizer(new.speculative, target, planned=selected.draft_optimizer, saved=_ADAMW_V1)
        assert saved.recipe_sha256 == _ADAMW_V1 and isinstance(saved.optimizer, AdamWConfig)
    else:
        with pytest.raises(ValueError, match="draft recipe"):
            bind_draft_optimizer(new.speculative, target, saved=_ADAMW_V1)
