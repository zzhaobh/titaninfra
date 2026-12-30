"""The Mini Base image trainer and all target-only replicas must start from the same B."""

import asyncio
import base64
import hashlib
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.rl import test_mini_base_serving as serving
from tests.rl import test_mtp_base_handoff as handoff
from titaninfra.config import DSparkConfig
from titaninfra.rl.weights import inkling_base

bundle = serving.bundle
private_draft = handoff.private_draft


def _bound_service(root, recipe):
    """Leave the native R3 and draft constructors intact. Stop before building model shards."""
    from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine

    from titaninfra.config import ClusterConfig, preflight
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer
    from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine
    from titaninfra.rl.services.trainer import RLTrainerService, TrainerStateError
    from titaninfra.rl.task_pair import bind_task_pair
    from titaninfra.speculative.binding import bind_draft_optimizer

    class BeforeModelInit(Exception):
        pass

    hf = str(root)
    plan = preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=8)).require_valid()
    binding = bind_task_pair(recipe, hf)
    assert binding is not None
    digest = binding.verify()
    with pytest.raises(TrainerStateError, match="bound task pair"):
        RLTrainerService(recipe, hf)
    with pytest.raises(TrainerStateError, match="native image replay batcher"):
        RLTrainerService(recipe, hf, task_pair_digest=digest, batcher_factory=object())
    private = None
    if recipe.speculative is not None:
        private = bind_draft_optimizer(recipe.speculative, recipe.train.optimizer, planned=plan.draft_optimizer)
    service = RLTrainerService(recipe, hf, task_pair_digest=digest, draft_optimizer=private)
    with (
        patch.object(TorchTitanTrainingEngine, "__init__", autospec=True, return_value=None) as init,
        patch.object(TorchTitanTrainingEngine, "initialize", autospec=True, side_effect=BeforeModelInit) as setup,
        pytest.raises(BeforeModelInit),
    ):
        asyncio.run(service.initialize())
    init.assert_called_once()
    setup.assert_called_once()
    engine, config = init.call_args.args
    assert isinstance(engine, ExpertReplayTrainingEngine)
    assert engine._expert_replay_expected_layers == tuple(range(48))
    assert setup.call_args.args == (engine,) and setup.call_args.kwargs["hf_assets_path"] == hf
    states = setup.call_args.kwargs["extra_states"]
    if private is None:
        assert service._mtp is plan.draft_optimizer is None and "inkling2_mtp" not in states
    else:
        assert states["inkling2_mtp"] is service._mtp
        assert service._mtp.optimizer_config == plan.draft_optimizer
        assert service._mtp.receipt(0)["recipe_sha256"] == private.recipe_sha256
    optimizer = config.optim.optimizer
    assert isinstance(optimizer, Inkling2DistMuonContainer.Config)
    assert optimizer.ep == 8 and optimizer.muon_adjust_lr_fn == "match_rms_adamw"
    assert optimizer.muon_lr == recipe.train.optimizer.muon_lr
    assert optimizer.adamw.lr == recipe.train.optimizer.lr
    assert optimizer.layer_lr_overrides == recipe.train.optimizer.layer_lr_overrides
    spec = init.call_args.kwargs["model_config"]
    routers = {
        cfg.replay_layer_index: ExpertReplayRouter(cfg) for _, cfg, _, _ in spec.traverse(ExpertReplayRouter.Config)
    }
    assert set(routers) == set(range(24))
    return service, routers


def test_bound_image_service_resolves_dist_muon_and_replays_the_same_48_visits(bundle, monkeypatch):
    from recipes.inkling2_mini.grpo import geometry3k_config
    from tests.rl.test_geometry3k_split import _single_shard, _synthetic_rows
    from tests.rl.test_mini_image_layout import _layout

    root, options = bundle
    serving._live_bundle(bundle)
    _single_shard(root.parent, monkeypatch, "train", _synthetic_rows("train"))
    recipe = geometry3k_config(
        path=str(root.parent),
        train_ids=[f"geometry3k:train:{i}" for i in range(4)],
        output=str(root.parent / "output"),
    ).model_copy(update={"packed_trim_alignment": 128})
    monkeypatch.setenv("WORLD_SIZE", "8")
    with inkling_base.activate(root, **options):
        service, routers = _bound_service(root, recipe)
        _layout(recipe, root, routers, factory=service._batcher_factory)


def test_fixed_image_service_binds_paired_dspark_without_changing_target_inputs(bundle, private_draft, monkeypatch):
    from tests.rl import test_mini_image_fixed_actions as capture
    from tests.rl import test_mtp_image_actions as actions
    from tests.rl.test_geometry3k_split import _single_shard, _synthetic_rows
    from tests.rl.test_mini_image_layout import _batcher, _check_visits
    from titaninfra.config import DistMuonConfig
    from titaninfra.rl.services.fixed_actions import FixedActions
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    root, options = bundle
    _, sft, reference, manifest = handoff._prepare(bundle, private_draft)
    pin = options["receipt_sha256"]
    # Use this fixture's B identity when creating the synthetic capture, before sealing any requests.
    monkeypatch.setattr(capture, "_B", pin)
    monkeypatch.setattr(actions, "_B", pin)
    colors = ("red", "green", "blue", "yellow")
    base, groups, _, expected = asyncio.run(actions._classify_draw(root.parent, monkeypatch, colors=colors))
    rows = _synthetic_rows("train")
    for row, color in zip(rows[:4], colors, strict=True):
        png = actions.question(color)[0]["blocks"][1]["source"]["data"]
        row.update(images=[{"bytes": base64.b64decode(png)}], problem="A <image> ?", answer="4")
    _single_shard(root.parent, monkeypatch, "train", rows)
    dataset = {**base.environment.dataset_kwargs, "path": str(root.parent)}
    base = base.model_copy(update={"environment": {"dataset_kwargs": dataset}})
    path = root.parent / "fixed.json"
    fixed = FixedActions(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), pin)
    draft = DSparkConfig.model_validate(reference.config.model_dump(exclude_unset=True))
    paired = base.model_copy(update={"speculative": draft})
    assert not draft.draft_only and paired.mtp.detached
    assert paired.generator == base.generator and paired.generator.inkling2_dspark is None
    assert paired.generator.seed == 42 and paired.generator.policy_version == 0
    with pytest.raises(ValueError, match="packed trimming"):
        paired.model_copy(update={"packed_trim_alignment": 128})

    monkeypatch.setenv("WORLD_SIZE", "8")
    with inkling_base.activate(root, **options, fixed_actions=fixed):
        assert inkling_base.verified_fixed_actions(root) == fixed
        before = None
        for cfg in (base, paired):
            _, args, _ = inkling_base.launch_spec(cfg, cfg.generator_for_replica(), str(root))
            assert "--speculative-config" not in args
            service, routers = _bound_service(root, cfg)
            batcher = _batcher(cfg, root, service._batcher_factory)
            batch, versions = service._pack_training_groups(batcher, groups)
            assert versions == {0: 15 * len(actions._ACTION)}
            assert int(batch.global_loss_token_counts) == sum(map(len, expected.values())) == versions[0]
            leaves = [leaf for (row,) in batch.microbatch_groups for leaf in row]
            if before is None:
                before = leaves
                continue
            fields = ("input", "labels", "loss_mask", "positions", "padding_mask", "advantages", "generator_logprobs")
            for left, right in zip(before, leaves, strict=True):
                for name in fields:
                    torch.testing.assert_close(
                        getattr(left, name), getattr(right, name), rtol=0, atol=0, equal_nan=True
                    )
                assert torch.equal(
                    left.model_kwargs["routed_experts"].tensor, right.model_kwargs["routed_experts"].tensor
                )
            _check_visits(next(leaf for leaf in leaves if leaf.loss_mask.any()), routers)
            online = service._mtp
            assert isinstance(online, OnlineDraft) and isinstance(online.optimizer_config, DistMuonConfig)
            assert online.optimizer_config.lr == online.optimizer_config.muon_lr == draft.lr
            assert online.receipt(0) == reference.receipt(0)
            online.initialize(torch.device("cpu"))
            handoff._load(online, root)
            assert online.sft_warm_start_receipt == manifest
            assert online.receipt(0)["draft_version"] == 0
            handoff.drafts._assert_equal_state(
                online.state_dict(), reference.state_dict() | {"decoder": sft.decoder.state_dict()}
            )


def test_image_grpo_rejects_an_adamw_only_optimizer(tmp_path):
    from titaninfra.config import AdamWConfig, RLConfig

    recipe = serving._image_config(tmp_path)
    fields = set(AdamWConfig.model_fields) - {"name"}
    adamw = AdamWConfig(**recipe.train.optimizer.model_dump(include=fields))
    manifest = recipe.model_dump()
    manifest["train"]["optimizer"] = adamw.model_dump()
    with pytest.raises(ValueError, match="native DP8/EP8 DistMuon"):
        RLConfig.model_validate(manifest)


@pytest.mark.parametrize("draft", [False, True], ids=["control", "train-draft"])
def test_mini_image_draft_training_cannot_start_trainer_from_another_hf_policy(bundle, draft):
    root, options = bundle
    serving._live_bundle(bundle)
    recipe = serving._image_config(root.parent)
    if draft:
        recipe = recipe.model_copy(update={"speculative": DSparkConfig(raw_model_path="/private/draft")})
        assert recipe.speculative.warm_start_path is None
    assert recipe.generator.inkling2_dspark is None
    assert recipe.train.optimizer.name == "DistMuon"
    assert recipe.algorithm.expert_replay.num_route_layers == 48

    # This HF checkpoint has the same model, tokenizer and tensor layout as B.
    # A matching prompt or route cannot attest to the policy used to rescore it.
    other = shutil.copytree(root, root.parent / "other-policy")
    weights = load_file(str(root / "model.safetensors"))
    weights["lm_head.weight"] = -weights["lm_head.weight"]
    save_file(weights, str(other / "model.safetensors"))

    with inkling_base.activate(root, **options):
        _, args, _ = inkling_base.launch_spec(recipe, recipe.generator_for_replica(), str(root))
        assert "--speculative-config" not in args
        explicit = recipe.model_copy(update={"train": {"initial_load_path": str(root), "initial_load_in_hf": True}})
        inkling_base.launch_spec(explicit, explicit.generator_for_replica(), str(root))
        with pytest.raises(ValueError, match="initial_load_path|Mini Base"):
            conflicting = recipe.model_copy(
                update={"train": {"initial_load_path": str(other), "initial_load_in_hf": True}}
            )
            inkling_base.launch_spec(conflicting, conflicting.generator_for_replica(), str(root))


def test_version_zero_uses_the_actual_read_and_keeps_full_continuation_separate(bundle, monkeypatch):
    from titaninfra.checkpointing.manager import CheckpointManager, TitanInfraCheckpointManager

    root, options = bundle
    serving._live_bundle(bundle)
    manager = object.__new__(TitanInfraCheckpointManager)
    manager.initial_load_path = str(root)
    manager.initial_load_model_only = True
    engine = SimpleNamespace(num_completed_steps=0, checkpointer=manager)
    monkeypatch.setattr(CheckpointManager, "_load_checkpoint", lambda *args, **kwargs: None)
    with inkling_base.activate(root, **options):
        manager._load_checkpoint({}, str(root), from_hf=True, from_quantized=False)
        inkling_base.verify_trainer_origin(engine, str(root), loaded=True)
        with pytest.raises(ValueError, match="did not load"):
            inkling_base.verify_trainer_origin(engine, str(root), loaded=False)
        # The configured HF path remains correct even if a local seed DCP wins.
        manager._load_checkpoint({}, "step-0", from_hf=False, from_quantized=False)
        with pytest.raises(ValueError, match="version zero"):
            inkling_base.verify_trainer_origin(engine, str(root), loaded=True)
        engine.num_completed_steps = 2
        inkling_base.verify_trainer_origin(engine, str(root), loaded=True)
        engine.num_completed_steps = 0
        manager._load_checkpoint({}, str(root.parent / "other"), from_hf=True, from_quantized=False)
        with pytest.raises(ValueError, match="version zero"):
            inkling_base.verify_trainer_origin(engine, str(root), loaded=True)
