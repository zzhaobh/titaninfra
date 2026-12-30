"""CPU admission and restart contracts, without constructing a model or reading images."""

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config as mini_grpo
from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from examples.rl.kimi_geometry3k import build_config as geometry3k
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import RLConfig
from titaninfra.config._dist_muon import (
    KIMI_VL_DIST_MUON_LAYOUT,
    kimi_vl_dist_muon_recipe,
    validate_kimi_vl_dist_muon,
    validate_muon_layout,
)
from titaninfra.config._grain_schedule import schedule_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.planning.recovery import plan_recovery
from titaninfra.rl.task_pair import dist_muon_binding


def _text():
    return make_kimi_fixed_math_config(dump_folder="/outputs/kimi", ckpt_subdir="checkpoints", max_prompt_tokens=273)


def _image():
    config = geometry3k()
    return config.model_copy(
        update={
            "model": {"dp_replicate": 2, "dp_shard": 2, "ep_backend": "standard"},
            "resources": {"trainer_gpus": 4},
            "train": {"optimizer": _text().train.optimizer, "freeze_params": ["vision_encoder"]},
        }
    )


def _grain():
    model = make_test_model_config(
        name="kimi_k2_7/Kimi-VL-A3B",
        ep_backend="standard",
        dp_replicate=2,
        dp_shard=-1,
        ep=2,
        ac_mode="full",
        attn_mask_type="block_causal",
    )
    train = make_test_train_config(
        data_loading="streaming",
        optimizer=_text().train.optimizer,
        freeze_params=["vision_encoder"],
        chunked_loss=True,
        loss_num_chunks=8,
        global_batch_size=8,
        steps=20,
        scheduler={"warmup_steps": 0},
    )
    return model, train


def test_image_grpo_keeps_the_language_optimizer_and_its_checkpoint_binding():
    config = _image()
    assert config.generator.image_inputs and not config.algorithm.expert_replay.enabled
    assert config.model.ep_backend == "standard" and config.train.optimizer.name == "DistMuon"
    assert (config.train.optimizer.lr, config.train.optimizer.muon_lr) == (1e-6, 5e-6)
    saved = dist_muon_binding(config)
    assert set(saved) == {"kimi_vl_dist_muon_sha256"}
    assert dist_muon_binding(RLConfig.model_validate_json(config.model_dump_json())) == saved
    for change in ({"optimizer": {"muon_lr": 2e-6}}, {"scheduler": {"min_lr_ratio": 0.5}}):
        assert dist_muon_binding(config.model_copy(update={"train": change})) != saved
    assert _text().model.ep_backend == "deepep"
    assert geometry3k().train.optimizer.name == "AdamW"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"train": {"freeze_params": ["projector"]}}, "vision_encoder"),
        ({"train": {"exclude_from_loading": ["optimizer"]}}, "checkpoint"),
        ({"train": {"exclude_from_loading": ["lr_scheduler"]}}, "checkpoint"),
        ({"train": {"optimizer": {"dist_muon_compile_ns": True}}}, "eager BF16"),
        ({"train": {"optimizer": {"state_dtype": "bf16"}}}, "FP32"),
        ({"model": {"ep_backend": "deepep"}}, "Kimi-VL image DistMuon requires standard EP"),
        ({"environment": {"max_turns": 2}}, "single-turn"),
        ({"packed_trim_alignment": 128}, "QK-Clip"),
        ({"algorithm": {"tis": {"cap": 2.0}}}, "no TIS"),
        ({"train": {"accelerator_graph": "per_group"}}, "accelerator_graph"),
        ({"model": {"attn_mask_type": "causal"}}, "block-causal"),
        ({"algorithm": {"loss_reduction": "sequence_mean"}}, "token-mean"),
        ({"resources": {"sleep_preserve_parameter_names": ["vision_tower.*"]}}, "projector"),
        ({"resources": {"sleep_preserve_parameter_names": ["*"]}}, "projector"),
    ],
)
def test_image_grpo_rejects_unsafe_edits_without_mutating_the_recipe(change, message):
    config = _image()
    original = config.model_dump_json()
    with pytest.raises(ValidationError, match=message):
        config.model_copy(update=change)
    assert config.model_dump_json() == original


def test_mini_does_not_inherit_kimi_image_publication():
    config = mini_grpo(saturated=True, optimizer_name="DistMuon", muon_lr=5e-6)
    assert set(dist_muon_binding(config)) == {"mini_dist_muon_sha256"}
    with pytest.raises(ValidationError, match="single-turn, fixed-draw Mini Base message GRPO"):
        config.model_copy(update={"generator": {"image_inputs": True}})


def test_kimi_grain_requires_the_resolved_shard_and_preserves_k3():
    model, train = _grain()
    validate_muon_layout(train, model)
    assert validate_kimi_vl_dist_muon(train, model, 2) == KIMI_VL_DIST_MUON_LAYOUT
    with pytest.raises(ValueError, match="HSDP"):
        validate_kimi_vl_dist_muon(train, model, 4)
    with pytest.raises(ValueError, match="HSDP"):
        validate_muon_layout(train, model.model_copy(update={"dp_shard": 4}))
    with pytest.raises(ValueError, match="standard EP"):
        validate_muon_layout(train, model.model_copy(update={"ep_backend": "deepep"}))
    with pytest.raises(ValueError, match="Grain SFT"):
        validate_muon_layout(train.model_copy(update={"data_loading": "full_preload"}), model)
    k3 = make_test_model_config(name="kimi_k3/debugmodel")
    original = make_test_train_config(data_loading="full_preload", optimizer={"name": "DistMuon"})
    validate_muon_layout(original, k3)
    with pytest.raises(ValueError, match="muon_min_ndim_size=4096"):
        validate_muon_layout(original, model)
    with pytest.raises(ValueError, match="Kimi K3"):
        validate_muon_layout(train, k3)


def _header(train):
    return {
        "dp": 4,
        "world_size": 4,
        "source_mesh": {"dp_replicate": 2, "dp_shard": 2, "ep": 2},
        "schedule": {
            "end": train.steps,
            "calibration": 0,
            "recipe": schedule_recipe(train),
            "scheduler": resolve_lr_schedule(train, main_steps=train.steps),
            "expert_parallel_degree": 2,
            "kimi_vl_dist_muon": kimi_vl_dist_muon_recipe(train),
        },
    }


def test_kimi_header_does_not_replace_a_cursor_or_a_checkpoint():
    model, train = _grain()
    info = _header(train)
    plan = plan_recovery(model, train, dp=4, checkpoint={"info": info})
    assert plan.saved_dp == 4 and plan.pending and plan.cursor is None
    del info["schedule"]["kimi_vl_dist_muon"]
    with pytest.raises(ValueError, match="kimi_vl_dist_muon"):
        plan_recovery(model, train, dp=4, checkpoint={"info": info})


@pytest.mark.parametrize("field", ["source_mesh", "layout", "compile_ns", "muon_lr", "adamw_lr", "scheduler"])
def test_kimi_grain_rejects_optimizer_and_schedule_drift(field):
    model, train = _grain()
    info = _header(train)
    schedule = info["schedule"]
    header = schedule["kimi_vl_dist_muon"]
    if field == "source_mesh":
        info.pop("source_mesh")
    elif field == "layout":
        header["layout"] = "mini-hsdp2x4-ep4-full-matrix-v1"
    elif field == "compile_ns":
        header["compile_ns"] = 0  # JSON integer zero must not impersonate false.
    elif field == "muon_lr":
        header["muon"]["muon_lr"] *= 2
    elif field == "adamw_lr":
        schedule["recipe"][0] *= 2
    else:
        schedule["scheduler"]["warmup_steps"] += 1
    with pytest.raises(ValueError, match="source_mesh|schedule"):
        plan_recovery(model, train, dp=4, checkpoint={"info": info})
