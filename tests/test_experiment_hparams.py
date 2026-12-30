"""Verify SDK settings independently of scalar history and summaries."""

import json
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.monitoring.experiment import selected_hparams


def test_selected_hparams_use_validated_defaults_and_final_overrides():
    # Keep the historical MuonAdamW SDK keys. Projection alone does not
    # authorize this optimizer and layer rule for a Mini training run.
    model = make_test_model_config(name="inkling2_loop/Mini", dp_replicate=2)
    train = make_test_train_config(
        optimizer={"name": "MuonAdamW", "layer_lr_overrides": {r"^layers\.6\.": 0.5}},
        scheduler={"warmup_ratio": 0.25, "decay_ratio": 0.5},
        seed=7,
        dump_folder="/private/checkpoints",
        wandb_notes="secret prompt",
    ).model_copy(update={"steps": 19, "optimizer": {"lr": 0.001, "muon_lr": 0.012}})
    values = selected_hparams(model, train)
    assert values == {
        "model": "inkling2_loop/Mini",
        "performance": {
            "execution_source": "recipe",
            "requested": {
                "dtype": "bf16",
                "param_dtype": "fp32",
                "reduce_dtype": "fp32",
                "fsdp_defer_gradient_reduction": False,
                "fsdp_symm_mem_scope": None,
                "fsdp_unshard_in_current_stream": False,
                "cpu_offload": False,
                "ac_mode": "none",
                "compile": False,
                "ac_save_regions_count": None,
                "ac_recompute_regions_count": None,
                "ac_offload_regions_count": None,
                "local_compile_regions_count": None,
                "enable_sequence_parallel": True,
                "num_pp_microbatches": 1,
                "accelerator_graph": "auto",
                "preprocess_microbatch_groups_lazily": False,
            },
            "resolved": {
                "compute_dtype": "bfloat16",
                "master_dtype": "float32",
                "reduce_dtype": "float32",
                "sequence_parallel_degree": 1,
                "accelerator_graph": "off",
                "preprocess_microbatch_groups_lazily": False,
            },
        },
        "dp_replicate": 2,
        "dp_shard": -1,
        "tp": 1,
        "cp": 1,
        "pp": 1,
        "ep": 1,
        "optimizer_name": "MuonAdamW",
        "lr": 0.001,
        "muon_lr": 0.012,
        "muon_scale_factor": 1.0,
        "layer_lr_overrides": {"0": 0.5},
        "lr_decay_type": "cosine",
        "decay_ratio": 0.5,
        "resolved_decay_steps": 10,
        "min_lr_ratio": 0.1,
        "weight_decay": 0.1,
        "muon_weight_decay": 0.0,
        "warmup_ratio": 0.25,
        "warmup_steps": 4,
        "global_batch_size": -1,
        "local_batch_size": 1,
        "seq_len": 4096,
        "steps": 19,
        "seed": 7,
        "save_weights": True,
        "log_interval": 10,
        "ckpt_interval": 500,
    }
    values["layer_lr_overrides"].clear()
    assert train.optimizer.layer_lr_overrides == {r"^layers\.6\.": 0.5}


def test_sdk_layer_multipliers_preserve_recipe_order_without_regex_text():
    model = make_test_model_config(name="inkling2_loop/Mini")
    rules = {r"^layers\.(?#/private/source?token=SECRET)8\.": 0.25, r"^embed\.": 0.5, r"^head\.": 0.25}
    train = make_test_train_config(optimizer={"layer_lr_overrides": rules})
    local = train.model_dump_json()
    assert json.loads(local)["optimizer"]["layer_lr_overrides"] == rules
    for recipe in (train, type(train).model_validate_json(local)):
        settings = selected_hparams(model, recipe)
        assert settings["layer_lr_overrides"] == {"0": 0.25, "1": 0.5, "2": 0.25}
        assert all(marker not in json.dumps(settings) for marker in ("/private/source", "SECRET", "^layers", "^embed"))


@pytest.mark.parametrize(
    "request_mode,disabled,per_group,effective",
    [
        ("off", True, False, "off"),
        ("all_groups", False, False, "all_groups"),
        ("per_group", False, True, "per_group"),
        ("auto", False, False, "all_groups"),
        ("auto", False, True, "per_group"),
        ("auto", True, False, "off"),
    ],
)
def test_execution_uses_only_the_final_trainer_flags(request_mode, disabled, per_group, effective):
    # Keep TP4 coverage of disabled sequence parallelism on the eager arm.
    # Grain group replay requires a dense, block-causal TP1 layout.
    model = make_test_model_config(
        name="qwen3/8B", tp=4 if request_mode == "off" else 1, attn_mask_type="block_causal",
        enable_sequence_parallel=False, reduce_dtype="bf16",
    )
    train = make_test_train_config(
        steps=4, accelerator_graph=request_mode,
        grain_end_policy="infinite",
        grain_budget_policy="cumulative" if per_group else "exact",
    )
    config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=disabled,
            accelerator_graph_per_microbatch_group=per_group,
            preprocess_microbatch_groups_lazily=False,
            model_path="/private/weights",
        ),
        api_key="SECRET",
    )
    plan = selected_hparams(model, train)["performance"]
    assert plan["execution_source"] == "recipe"
    assert plan["requested"]["enable_sequence_parallel"] is False
    if request_mode == "auto":
        assert "accelerator_graph" not in plan["resolved"]
    else:
        assert plan["resolved"]["accelerator_graph"] == request_mode
    params = selected_hparams(model, train, trainer_config=config)
    assert params["tp"] == model.tp
    assert all(value not in json.dumps(params) for value in ("SECRET", "/private/weights"))
    performance = params["performance"]
    assert performance["requested"]["accelerator_graph"] == request_mode
    assert performance["execution_source"] == "trainer_config"
    assert performance["resolved"] == {
        "accelerator_graph": effective,
        "disable_accelerator_graphs": disabled,
        "accelerator_graph_per_microbatch_group": per_group,
        "preprocess_microbatch_groups_lazily": False,
        "compute_dtype": "bfloat16",
        "master_dtype": "float32",
        "reduce_dtype": "bfloat16",
        "sequence_parallel_degree": 1,
    }
    if request_mode in ("all_groups", "per_group"):
        with pytest.raises(ValueError, match="TP=CP=PP=EP=1"):
            selected_hparams(model.model_copy(update={"tp": 4}), train)


@pytest.mark.parametrize("lookahead,stored", [("auto", "auto"), ("full", "full"), ((1, 2), [1, 2])])
def test_pipeline_and_lazy_execution_keep_requested_layout_and_known_decisions(lookahead, stored):
    model = make_test_model_config(
        name="qwen3/8B",
        attn_mask_type="block_causal",
        tp=2,
        pp=2,
        num_pp_microbatches=4,
        pipeline_parallel_schedule="Interleaved1F1B",
        pipeline_parallel_layers_per_stage=4,
        pipeline_parallel_first_stage_less_layers=0,
        pipeline_parallel_last_stage_less_layers=2,
        pipeline_parallel_max_outstanding_sends=3,
        pp_max_unsharded_active_stages=2,
        pp_num_unshard_lookahead_factor=lookahead,
        fsdp_defer_gradient_reduction=True,
    )
    train = make_test_train_config(preprocess_microbatch_groups_lazily=True)
    performance = selected_hparams(model, train)["performance"]
    requested = performance["requested"]
    assert requested["num_pp_microbatches"] == 4 and requested["fsdp_defer_gradient_reduction"]
    assert requested["pipeline_parallel_schedule"] == "Interleaved1F1B"
    assert requested["pipeline_parallel_layers_per_stage"] == 4
    assert requested["pipeline_parallel_first_stage_less_layers"] == 0
    assert requested["pipeline_parallel_last_stage_less_layers"] == 2
    assert requested["pipeline_parallel_max_outstanding_sends"] == 3
    assert requested["pp_max_unsharded_active_stages"] == 2
    assert requested["pp_num_unshard_lookahead_factor"] == stored
    assert requested["accelerator_graph"] == "auto"
    assert performance["resolved"]["accelerator_graph"] == "off"
    assert performance["resolved"]["preprocess_microbatch_groups_lazily"]
    assert performance["resolved"]["sequence_parallel_degree"] == 2
    config = SimpleNamespace(
        parallelism=model.to_torchtitan_parallelism_config(),
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=True,
        ),
    )
    observed = selected_hparams(model, train, trainer_config=config)["performance"]["resolved"]
    for key in (
        "num_pp_microbatches",
        "fsdp_defer_gradient_reduction",
        "pipeline_parallel_schedule",
        "pipeline_parallel_layers_per_stage",
        "pipeline_parallel_first_stage_less_layers",
        "pipeline_parallel_last_stage_less_layers",
        "pipeline_parallel_max_outstanding_sends",
        "pp_max_unsharded_active_stages",
    ):
        assert observed[key] == requested[key]
    if stored == "auto":
        assert "pp_num_unshard_lookahead_factor" not in observed
    else:
        assert observed["pp_num_unshard_lookahead_factor"] == stored
    assert json.loads(json.dumps(observed)) == observed


@pytest.mark.parametrize(
    "field,value",
    [
        ("fsdp_symm_mem_scope", "dense"),
        ("fsdp_symm_mem_scope", "all"),
        ("fsdp_unshard_in_current_stream", True),
        ("cpu_offload", True),
    ],
)
def test_fsdp_settings_need_a_bound_config_before_reporting_engine_values(field, value, monkeypatch):
    import torch

    model = make_test_model_config(name="qwen3/8B", dp_shard=2, **{field: value})
    train = make_test_train_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("SDK projection probed the accelerator"))
    recipe = selected_hparams(model, train)["performance"]
    assert recipe["requested"][field] == value
    assert field not in recipe["resolved"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=model.to_torchtitan_parallelism_config(),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("SDK projection repeated the device probe"))
    bound = selected_hparams(model, train, trainer_config=config)["performance"]
    assert bound["resolved"][field] == value
    assert bound["requested"] == recipe["requested"]


def test_region_text_stays_local_even_if_the_worker_supplies_unvalidated_names():
    model = make_test_model_config(
        name="qwen3/8B",
        ac_mode="selective",
        compile=True,
        ac_recompute_regions=("feed_forward.w13.linear",),
        ac_offload_regions=("attention.inner_attention",),
        local_compile_regions=("rope", "fused_binary_activation"),
    )
    train = make_test_train_config()
    config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=SimpleNamespace(fsdp_symm_mem_scope="SECRET"),
        activation_remat=SimpleNamespace(save_regions=["/private/recipe"]),
        local_compile_regions=["/private/kernel"],
    )
    fields = ("ac_save_regions", "ac_recompute_regions", "ac_offload_regions", "local_compile_regions")
    for saved in (False, True):
        if saved:
            model = model.model_copy(
                update={"ac_recompute_regions": None, "ac_save_regions": ("attention.inner_attention",)}
            )
        settings = selected_hparams(model, train, trainer_config=config)
        performance = settings["performance"]
        local = json.loads(model.model_dump_json())
        assert not any(token in json.dumps(settings) for token in ("SECRET", "/private"))
        for field in fields:
            names = local.get(field)
            assert performance["requested"][field + "_count"] == (None if names is None else len(names))
            assert field not in performance["requested"] and field not in performance["resolved"]
            assert field + "_count" not in performance["resolved"]
            assert not any(name in json.dumps(settings) for name in names or ())


def test_rl_preflight_leaves_device_dependent_auto_selection_open():
    from tests.rl.public_config_fixtures import _make_config, _resources

    model = make_test_model_config(name="qwen3/8B", attn_mask_type="block_causal")
    for trainers, mode in ((2, "off"), (4, None)):
        recipe = _make_config(model=model, resources=_resources(trainer_gpus=trainers))
        settings = selected_hparams(model, recipe.train, rl=recipe)["performance"]
        assert settings["execution_source"] == "recipe"
        assert settings["requested"]["accelerator_graph"] == "auto"
        assert settings["resolved"].get("accelerator_graph") == mode
        assert "disable_accelerator_graphs" not in settings["resolved"]


@pytest.mark.parametrize("cap,limit", [(None, 8), (0, 0), (4, 4)])
def test_dist_muon_projects_the_configured_cap_separately_from_the_resolved_limit(cap, limit):
    model = make_test_model_config(name="kimi_k3/debugmodel", attn_backend="varlen", attn_mask_type="block_causal")
    train = make_test_train_config(
        optimizer={
            "name": "DistMuon",
            "max_nccl_ctas_for_comms": cap,
        },
    )
    params = selected_hparams(model, train)
    assert params["muon_scale_factor"] == 0.2
    performance = params["performance"]
    assert performance["requested"]["max_nccl_ctas_for_comms"] == cap
    assert performance["resolved"]["max_nccl_ctas_for_comms"] == limit


def test_mini_dist_muon_has_no_implicit_nccl_cap():
    from tests.test_inkling2_grain_profile import _mini_dist_settings

    model = make_test_model_config(name="inkling2_loop/Mini", dp_replicate=1, dp_shard=8, ep=8)
    train = make_test_train_config(**_mini_dist_settings())
    performance = selected_hparams(model, train)["performance"]
    assert performance["requested"]["max_nccl_ctas_for_comms"] is None
    assert performance["resolved"]["max_nccl_ctas_for_comms"] == 0


def test_grain_planning_width_is_observed_only_on_the_bound_loader():
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config()
    assert train.uses_grain and train.prefetch_depth == 2
    pending = selected_hparams(model, train)["performance"]
    assert all("grain_planner_window" not in pending[part] for part in ("requested", "resolved"))

    training = SimpleNamespace(
        disable_accelerator_graphs=True,
        accelerator_graph_per_microbatch_group=False,
        preprocess_microbatch_groups_lazily=False,
    )
    config = SimpleNamespace(training=training, dataloader=SimpleNamespace())
    for window in (None, True, 0, 1025, 16):
        config.dataloader.window = window
        bound = selected_hparams(model, train, trainer_config=config)["performance"]
        assert "grain_planner_window" not in bound["requested"]
        if window == 16:
            assert bound["resolved"]["grain_planner_window"] == 16
        else:
            assert "grain_planner_window" not in bound["resolved"]
    # A historical non-Grain loader must ignore an unrelated window attribute.
    legacy = make_test_train_config(data_loading="full_preload")
    inactive = selected_hparams(model, legacy, trainer_config=config)["performance"]
    assert all("grain_planner_window" not in inactive[part] for part in ("requested", "resolved"))


def test_saved_grain_window_survives_raw_readback_without_becoming_a_recipe_request():
    from titaninfra.config import TrainConfig

    model = make_test_model_config(name="qwen3/8B")
    raw = make_test_train_config(data_loading="streaming").model_dump(mode="json", exclude_unset=True)
    raw.update(prefetch_factor=3, grain_planner_window=128)
    original = json.dumps(raw, sort_keys=True)
    restored = TrainConfig.from_manifest(raw)
    assert restored.prefetch_depth == 3
    pending = selected_hparams(model, restored)["performance"]
    assert all("grain_planner_window" not in pending[section] for section in ("requested", "resolved"))
    config = SimpleNamespace(dataloader=SimpleNamespace(window=128))
    bound = selected_hparams(model, restored, trainer_config=config)["performance"]
    assert "grain_planner_window" not in bound["requested"]
    assert bound["resolved"]["grain_planner_window"] == 128
    assert json.dumps(raw, sort_keys=True) == original


def test_local_only_records_bound_execution_without_sdk_or_loader_state(tmp_path):
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(dump_folder=str(tmp_path), enable_wandb=False)
    with OrdinaryRunOutput(model, train, [], stage="pretrain", hf_ckpt_path=None, task_name=None) as output:
        training = SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=False,
        )
        output.trainer = SimpleNamespace(config=SimpleNamespace(training=training), close=lambda: None)
        recipe = output.paths.resolved_config.read_bytes()
        output.initialize_experiment(train)
        assert output._hparams is None
        worker = json.loads(output.worker_state.read_text())
        assert worker["performance"]["requested"]["accelerator_graph"] == "auto"
        assert worker["performance"]["resolved"]["accelerator_graph"] == "off"
        assert worker["performance"]["execution_source"] == "trainer_config"
    assert json.loads(output.paths.run_manifest.read_text())["performance"] == worker["performance"]
    assert output.paths.resolved_config.read_bytes() == recipe


@pytest.mark.parametrize("legacy", [False, True], ids=["grain-default", "historical-preload"])
def test_ordinary_init_waits_for_loader_and_keeps_auto_batch_input(tmp_path, monkeypatch, legacy):
    from titaninfra.monitoring import adapters
    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.utils.wandb import build_metrics_config

    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(
        dump_folder=str(tmp_path), enable_wandb=True, scheduler={"warmup_ratio": 0.25},
        **({"data_loading": "full_preload"} if legacy else {}),
    )
    assert train.uses_grain is not legacy
    paths = resolve_lifecycle(train, inferred_task="cpt").paths
    assert paths.project is None
    settings = build_metrics_config(train, run_paths=paths, model_config=model, defer_wandb=True)
    calls = []
    monkeypatch.setattr(adapters, "RunWandBLogger", lambda config, **kwargs: calls.append(kwargs))
    pending = settings.loggers[1].build(
        log_dir="unused", tag="model", config_dict={"token": "sensitive", "prompt": "private sample"}
    )
    assert calls == [] and "sensitive" not in repr(pending)
    with pytest.raises(RuntimeError, match="initialized"):
        pending.log({}, 1)
    owner = object.__new__(OrdinaryRunOutput)
    owner.state, owner.persist = {}, lambda: None
    owner._model = model
    owner._train = train.model_copy(update={"steps": 30}) if legacy else train
    owner.metrics_rank = owner.rank = 0
    owner.trainer = SimpleNamespace(
        metrics_processor=SimpleNamespace(loggers=[pending]),
        dataloader=SimpleNamespace(main_steps=17),
        grain_target=8 * train.seq_len,
    )
    if legacy:
        # The old loader replaced the requested steps before logger startup.
        owner.initialize_experiment(train.model_copy(update={"steps": 17}), resolved_global_batch_size=8)
    else:
        owner.initialize_experiment(train)
    (call,) = calls
    assert call["log_dir"] == str(paths.attempt_root) and call["tag"] == "model"
    params = call["config_dict"]
    assert owner.state["performance"] == params["performance"]
    assert params["global_batch_size"] == -1 and params["resolved_global_batch_size"] == 8
    assert params["steps"] == 17 and params["warmup_steps"] == 4
    if legacy:
        assert params["requested_steps"] == 30
    else:
        assert "requested_steps" not in params
    assert "muon_lr" not in params and "token" not in params and "prompt" not in params
    assert str(tmp_path) not in json.dumps(params)


@pytest.mark.parametrize(
    ("legacy", "warmup", "decay_type", "decay_steps"),
    [
        pytest.param(False, 8, "linear", 0, id="grain-default-linear"),
        pytest.param(False, 2, "constant", 2, id="grain-default-constant"),
        pytest.param(True, 2, "constant", 2, id="historical-preload-constant"),
    ],
)
def test_effective_phases_match_bound_scheduler_and_exclude_calibration(legacy, warmup, decay_type, decay_steps):
    from unittest.mock import MagicMock

    import torch

    from titaninfra.engine._pretrain_helpers import apply_calibration_schedule, build_torchtitan_trainer_config
    from titaninfra.engine.grain import bind_schedule
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.utils.resume import CheckpointSetup

    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(
        steps=4,
        scheduler={"warmup_steps": warmup, "decay_ratio": 0.75, "name": decay_type},
        moe_bias_schedule={"calibration_steps": 2},
        logging={"trackio": {"enabled": True}},
        **({"data_loading": "full_preload"} if legacy else {}),
    )
    assert train.uses_grain is not legacy
    config = build_torchtitan_trainer_config(
        model_spec=MagicMock(),
        model_config=model,
        train_config=train,
        hf_assets_path="/fake/tokenizer",
        dump_folder="./outputs",
        dataloader_cfg=MagicMock(),
        validator_cfg=MagicMock(),
        ckpt_setup=CheckpointSetup("checkpoints", "./outputs", None, False),
        ckpt_dir="checkpoints",
    )
    loader = SimpleNamespace(main_steps=4, cfg=SimpleNamespace(calibration=2))
    if train.uses_grain:
        bind_schedule(config, train, loader)
        # Grain constructs the scheduler on the main phase, then prepends calibration.
        config.training.steps = loader.main_steps
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=train.optimizer.lr)
    schedules = config.optim.lr_scheduler.build(optimizers=[optimizer], training_steps=config.training.steps)
    phases = schedules.schedulers[0].lr_lambdas[0].keywords
    owner = object.__new__(OrdinaryRunOutput)
    owner.state, owner.persist = {}, lambda: None
    owner._model, owner._train = model, train
    owner.rank = owner.metrics_rank = 0
    owner.trainer = SimpleNamespace(
        config=config,
        engine=SimpleNamespace(optim=SimpleNamespace(lr_schedulers=schedules)),
        metrics_processor=SimpleNamespace(loggers=[]),
        dataloader=loader,
        grain_target=4 * train.seq_len,
    )
    if train.uses_grain:
        apply_calibration_schedule(owner.trainer, train)
    owner.initialize_experiment(train, resolved_global_batch_size=4)
    if legacy:
        # This path historically prepended calibration only after SDK binding.
        apply_calibration_schedule(owner.trainer, train)
    settings = owner._hparams
    observed = settings["performance"]
    assert observed["execution_source"] == "trainer_config"
    assert observed["resolved"]["disable_accelerator_graphs"] == config.training.disable_accelerator_graphs
    assert observed["resolved"]["compute_dtype"] == config.precision.param_dtype
    assert observed["resolved"]["master_dtype"] == config.precision.dtype
    assert observed["resolved"]["reduce_dtype"] == config.precision.reduce_dtype
    assert observed["resolved"]["enable_sequence_parallel"] == config.parallelism.enable_sequence_parallel
    assert observed["resolved"]["num_pp_microbatches"] == config.parallelism.num_pp_microbatches
    assert observed["resolved"]["fsdp_defer_gradient_reduction"] == config.parallelism.fsdp_defer_gradient_reduction
    assert settings["steps"] == 4 and settings["calibration_steps"] == 2
    assert settings["resolved_steps"] == config.training.steps == 6
    assert settings["warmup_steps"] == warmup and settings["decay_ratio"] == 0.75
    assert settings.get("resolved_warmup_steps", warmup) == phases["warmup_steps"] == min(warmup, 4)
    assert settings["resolved_decay_steps"] == phases["decay_steps"] == decay_steps
    assert settings["min_lr_ratio"] == 0.1
    assert settings.get("resolved_min_lr_ratio", 0.1) == phases["min_lr_factor"]


def test_rl_without_project_never_passes_the_full_recipe(tmp_path, monkeypatch):
    from tests.rl.public_config_fixtures import _make_config, _rollout, _train
    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.rl import metrics_export
    from titaninfra.utils import wandb

    config = _make_config(
        train=_train(enable_wandb=True, dump_folder=str(tmp_path), wandb_notes="private prompt"),
        rollout=_rollout(temperature=0.75),
    )
    identity = resolve_lifecycle(config.train, inferred_task="rl")
    assert identity.paths.project is None
    captured = []
    logger = SimpleNamespace(close=lambda: None, wandb=SimpleNamespace(run=SimpleNamespace(id="sdk-id")))

    def capture(self, *, config_dict, **kwargs):
        captured.append(config_dict)
        return logger

    monkeypatch.setattr(wandb, "setup_wandb_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(wandb, "save_wandb_run_id", lambda *args, **kwargs: None)
    monkeypatch.setattr(metrics_export.RunTensorBoardConfig, "build", lambda self, **kwargs: logger)
    monkeypatch.setattr(metrics_export.RLRunWandBConfig, "build", capture)
    with ExitStack() as cleanup, ExitStack() as stack:
        output = SimpleNamespace(
            identity=identity,
            paths=identity.paths,
            state={"wandb": {}},
            metrics_sink=None,
            resume_folders=(),
            stack=stack,
            monitor=None,
            persist=lambda: None,
        )
        exporter = metrics_export.build_rl_metrics_exporter(config, output)
        cleanup.callback(exporter.close)
    (params,) = captured
    assert output.state["performance"] == params["performance"]
    assert params["performance"]["execution_source"] == "recipe"
    assert params["algorithm"] == "grpo"
    assert params["group_size"] == params["num_prompts_per_step"] == 2
    assert params["global_batch_size"] == 4 and "resolved_global_batch_size" not in params
    assert params["warmup_steps"] == 200 and params["resolved_warmup_steps"] == params["steps"] == 2
    assert "calibration_steps" not in params
    assert (params["temperature"], params["top_k"], params["top_p"]) == (0.75, 0, 1.0)
    assert params["rollout_seed"] == 42 and params["max_response_tokens"] == 256
    assert {"train", "generator", "environment", "wandb_notes"}.isdisjoint(params)
    assert str(tmp_path) not in json.dumps(params) and "private prompt" not in json.dumps(params)
