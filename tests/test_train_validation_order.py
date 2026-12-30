"""Pin first failures and derived settings at the training recipe boundary."""

import pytest
from pydantic import ValidationError

from tests.conftest import _OPTIMIZER_DEFAULTS, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import TrainConfig


@pytest.mark.parametrize(
    ("options", "first"),
    [
        pytest.param(
            dict(
                accelerator_graph="per_group",
                use_torchtitan_npu=True,
                optimizer={"name": "DistMuon", "max_nccl_ctas_for_comms": 1},
            ),
            "train.accelerator_graph='per_group' cannot run because train.data_loading='streaming' "
            "needs exact looping text rows or strict no_pack with explicit steps and a positive global_batch_size. "
            "Set train.accelerator_graph='off'.",
            id="execution-before-communication",
        ),
        pytest.param(
            dict(
                use_torchtitan_npu=True,
                optimizer={"name": "DistMuon", "max_nccl_ctas_for_comms": 1},
                logging={"project": "demo"},
                wandb_project="other",
            ),
            "Positive train.optimizer.max_nccl_ctas_for_comms requires CUDA/NCCL with GPU-resident parameters. "
            "Disable train.use_torchtitan_npu and model.cpu_offload or set train.optimizer.max_nccl_ctas_for_comms=0.",
            id="communication-before-logging",
        ),
        pytest.param(
            dict(logging={"project": "demo", "metrics": {"interval": 2}}, wandb_project="other", log_interval=3),
            "conflicting logging configuration and wandb_project",
            id="project-before-schedule",
        ),
        pytest.param(
            dict(
                use_torchtitan_npu=True,
                logging={"checkpoint": {"save_last": False, "enabled": False}},
                last_save_model_only=True,
                optimizer={"adamw_moment_cpu_offload_fraction": 0.5},
            ),
            "save_last=False conflicts with explicit final checkpoint export",
            id="final-save-before-offload",
        ),
        pytest.param(
            dict(
                use_torchtitan_npu=True,
                optimizer={"adamw_moment_cpu_offload_fraction": 0.5},
                vision_training={},
            ),
            "train.optimizer.adamw_moment_cpu_offload_fraction requires fused Grain AdamW on CUDA. "
            "Set train.optimizer.adamw_moment_cpu_offload_fraction=0.0 to disable it.",
            id="offload-before-vision",
        ),
        pytest.param(
            dict(vision_training={}, deterministic_training=True),
            "vision_training requires a backbone or connector rule",
            id="vision-before-seed",
        ),
        pytest.param(
            dict(deterministic_training=True, data_loading="full_preload", prefetch_depth=1),
            "deterministic_training requires a training seed",
            id="seed-before-prefetch",
        ),
        pytest.param(
            dict(data_loading="full_preload", prefetch_depth=1, grain_max_bytes=0),
            "train.grain_max_bytes requires train.data_loading='streaming'. Omit it for full_preload and RL.",
            id="limits-before-prefetch",
        ),
        pytest.param(
            dict(grain_trim_alignment=128, loss_num_chunks=2),
            "grain_trim_alignment requires Grain AdamW, local_batch_size=1 and chunked_loss",
            id="alignment-before-loss",
        ),
        pytest.param(
            dict(grain_budget_policy="cumulative", grain_end_policy="drop_last", optimizer={"name": "DistMuon"}),
            "cumulative requires grain_end_policy='strict' or 'infinite'",
            id="input-budget-before-dist-muon",
        ),
        pytest.param(
            dict(optimizer={"name": "DistMuon"}, async_checkpoint="async"),
            "Grain requires synchronous full checkpoints",
            id="named-matrices-still-require-sync-recovery",
        ),
        pytest.param(
            dict(async_checkpoint="async", keep_latest_k=1),
            "Grain requires synchronous full checkpoints",
            id="grain-recovery-before-retention",
        ),
    ],
)
def test_first_training_error(options, first):
    with pytest.raises(ValidationError) as error:
        make_test_train_config(**options)
    assert [(item["loc"], item["msg"]) for item in error.value.errors()] == [((), f"Value error, {first}")]


@pytest.mark.parametrize(
    ("options", "errors"),
    [
        pytest.param(
            dict(accelerator_graph="per_group", optimizer={"max_nccl_ctas_for_comms": 1}),
            [("optimizer", "AdamW", "max_nccl_ctas_for_comms")],
            id="inactive-communication-before-execution",
        ),
        pytest.param(
            dict(optimizer={"max_nccl_ctas_for_comms": 1, "muon_lr": 0.02}),
            [("optimizer", "AdamW", "max_nccl_ctas_for_comms"), ("optimizer", "AdamW", "muon_lr")],
            id="all-inactive-optimizer-fields",
        ),
        pytest.param(
            dict(optimizer={"muon_lr": 0.02}, logging={"project": "demo"}, wandb_project="other"),
            [("optimizer", "AdamW", "muon_lr")],
            id="inactive-fields-before-logging",
        ),
    ],
)
def test_inactive_fields_report_the_selected_optimizer_before_parent_checks(options, errors):
    with pytest.raises(ValidationError) as error:
        make_test_train_config(**options)
    assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
        (loc, "extra_forbidden") for loc in errors
    ]


@pytest.mark.parametrize(
    ("options", "location", "first"),
    [
        pytest.param(
            dict(
                optimizer={
                    "adamw_moment_cpu_offload_fraction": 0.5,
                    "state_dtype": "bf16",
                    "implementation": "foreach",
                },
            ),
            ("optimizer", "AdamW"),
            "adamw_moment_cpu_offload_fraction requires fused Grain AdamW on CUDA, got implementation='foreach'",
            id="offload-before-precision",
        ),
        pytest.param(
            dict(optimizer={"state_dtype": "bf16", "implementation": "foreach"}, vision_training={}),
            ("optimizer", "AdamW"),
            "state_dtype='bf16' requires implementation='fused' or 'fused_opt_states_bf16', got 'foreach'",
            id="precision-before-vision",
        ),
        pytest.param(
            dict(
                grain_budget_policy="cumulative", grain_end_policy="drop_last",
                optimizer={"name": "DistMuon", "muon_scale_factor": 1.0},
            ),
            ("optimizer", "DistMuon"),
            "K3 DistMuon fixes muon_scale_factor=0.2, muon_ns_dtype='bf16' and muon_include_router=True",
            id="dist-muon-before-input-budget",
        ),
        pytest.param(
            dict(optimizer={"name": "DistMuon", "muon_scale_factor": 1.0}, async_checkpoint="async"),
            ("optimizer", "DistMuon"),
            "K3 DistMuon fixes muon_scale_factor=0.2, muon_ns_dtype='bf16' and muon_include_router=True",
            id="dist-muon-before-grain-optimizer",
        ),
        pytest.param(
            dict(async_checkpoint="async", scheduler={"warmup_steps": 0, "warmup_ratio": 0.25}),
            ("scheduler", "cosine"),
            "set exactly one of warmup_steps and warmup_ratio, got warmup_steps=0, warmup_ratio=0.25. "
            "Use warmup_steps=0 for no warmup.",
            id="warmup-before-grain-recovery",
        ),
    ],
)
def test_choice_validation_precedes_cross_field_checks(options, location, first):
    with pytest.raises(ValidationError) as error:
        make_test_train_config(**options)
    assert [(item["loc"], item["msg"]) for item in error.value.errors()] == [(location, f"Value error, {first}")]


def test_choice_errors_precede_checkpoint_retention_without_mutating_the_recipe():
    train = make_test_train_config(scheduler={"warmup_steps": 0})
    original = train.model_dump_json()
    edits = {"optimizer": {**_OPTIMIZER_DEFAULTS, "name": "MuonAdamW"}, "keep_latest_k": 1}
    # During an edit, the same-tag scheduler merges into the current branch.
    # A full constructor can report both independent local failures together.
    with pytest.raises(ValidationError, match="set exactly one of warmup_steps and warmup_ratio"):
        train.model_copy(update={**edits, "scheduler": {"warmup_ratio": 0.25}})
    with pytest.raises(ValidationError) as error:
        TrainConfig.model_validate(
            {
                **train.model_dump(),
                **edits,
                "scheduler": {**train.scheduler.model_dump(), "warmup_ratio": 0.25},
            }
        )
    assert [item["loc"] for item in error.value.errors()] == [("optimizer", "MuonAdamW"), ("scheduler", "cosine")]
    with pytest.raises(ValidationError, match="MuonAdamW requires explicit Muon settings"):
        train.model_copy(update=edits)
    with pytest.raises(ValidationError, match="keep_latest_k=1"):
        train.keep_latest_k = 1
    assert train.model_dump_json() == original


def test_schedule_derivation_preserves_omitted_fields_and_rolls_back_late_failures():
    source = make_test_train_config(
        scheduler={"warmup_ratio": 0.25},
        logging={
            "project": "source",
            "wandb": {"enabled": True},
            "metrics": {"interval": 3},
            "checkpoint": {"interval": 7, "save_first": True, "keep_latest_k": 4},
        },
    )
    derived = {
        "wandb_project",
        "enable_wandb",
        "wandb_mode",
        "log_interval",
        "ckpt_interval",
        "enable_first_step_checkpoint",
        "keep_latest_k",
    }
    assert "warmup_steps" not in source.scheduler.model_fields_set
    assert derived.isdisjoint(source.model_fields_set)
    assert (source.wandb_project, source.enable_wandb, source.wandb_mode) == ("source", True, "offline")
    assert (source.log_interval, source.ckpt_interval, source.enable_first_step_checkpoint) == (3, 7, True)
    assert source.keep_latest_k == 4
    edited = source.model_copy(update={"logging": {"project": "edited", "checkpoint": {"interval": 9}}})
    assert (edited.wandb_project, edited.ckpt_interval, edited.keep_latest_k) == ("edited", 9, 4)
    assert (source.wandb_project, source.ckpt_interval) == ("source", 7)
    assert edited.model_fields_set == source.model_fields_set
    assert TrainConfig.model_validate_json(edited.model_dump_json(exclude_unset=True)) == edited
    snapshot = edited.model_dump_json()
    with pytest.raises(ValidationError, match="set exactly one of warmup_steps and warmup_ratio"):
        edited.scheduler.warmup_steps = 0
    assert edited.model_dump_json() == snapshot
    assert derived.isdisjoint(edited.model_fields_set)
    assert "warmup_steps" not in edited.scheduler.model_fields_set


def test_nested_rollout_edit_preserves_the_input_context_and_error_location():
    recipe = _make_config()
    before = recipe.model_dump_json()
    fields = recipe.train.model_fields_set.copy()
    with pytest.raises(ValidationError) as error:
        recipe.model_copy(update={"train": {"grain_planner_window": 16, "prefetch_depth": 1}})
    assert [(item["loc"], item["msg"]) for item in error.value.errors()] == [
        (("train",), "Value error, Remove train.grain_planner_window. Grain manages the planning window internally.")
    ]
    with pytest.raises(ValidationError, match="num_workers"):
        recipe.train.num_workers = 1
    with pytest.raises(ValidationError, match="prefetch_depth"):
        recipe.train.prefetch_depth = 1
    assert recipe.model_dump_json() == before and recipe.train.model_fields_set == fields
    edited = recipe.model_copy(update={"train": {"logging": {"metrics": {"interval": 3}}}})
    assert edited.train.log_interval == 3 and "log_interval" not in edited.train.model_fields_set
    assert edited.train.receives_rollouts and not edited.train.uses_grain
    assert {"data_loading", "num_workers"}.isdisjoint(edited.model_dump()["train"])
