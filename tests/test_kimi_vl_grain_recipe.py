"""Check the public four-GPU recipe without starting any workers."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import titaninfra
from titaninfra.config import DistMuonConfig, ResolutionPolicy, preflight
from titaninfra.config._grain import validate_dist_muon_stream
from titaninfra.config.data import validate_scheduling_combination

RECIPE = Path(__file__).resolve().parents[1] / "recipes/kimi_vl/sft_dist_muon.py"


def test_instruct_sft_preflight():
    recipe = runpy.run_path(str(RECIPE))
    model, train = recipe["model"], recipe["train"]
    candidate = preflight(model=model, train=train, cluster=recipe["cluster"]).require_valid()
    mesh, inputs = candidate.mesh, candidate.inputs
    assert mesh is not None and inputs is not None
    assert (mesh.world_size, mesh.dp_replicate, mesh.dp_shard, mesh.ep) == (4, 2, 2, 2)
    assert (inputs.kind, inputs.budget_policy, inputs.token_target) == ("grain", "cumulative", 8 * 2048)
    assert model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert (model.ep_backend, model.ac_mode, model.compile) == ("standard", "full", False)
    assert (model.attn_backend, model.attn_mask_type) == ("flex", "block_causal")
    assert (model.dtype, model.param_dtype) == ("bf16", "fp32")
    assert model.freeze_expert_bias and not model.freeze_router
    assert tuple(train.freeze_params) == ("vision_encoder",) and train.vision_training is None
    assert train.initial_load_in_hf and train.initial_load_path == train.tokenizer_path == recipe["hf"]
    assert Path(recipe["hf"]).name == "Kimi-VL-A3B-Instruct"
    assert (train.local_batch_size, train.global_batch_size, train.seq_len) == (1, 8, 2048)
    assert train.chunked_loss and train.loss_num_chunks == 8
    opt = train.optimizer
    assert isinstance(opt, DistMuonConfig)
    assert (opt.lr, opt.muon_lr, opt.state_dtype) == (1e-6, 5e-6, "fp32")
    assert opt.dist_muon_compile_ns is False and opt.muon_gather_mode and not opt.muon_include_router


def test_image_stream_uses_one_finite_pass():
    recipe = runpy.run_path(str(RECIPE))
    streams, train = recipe["streams"], recipe["train"]
    (stream,) = streams
    assert stream.local.endswith(".parquet") and stream.remote is None
    assert stream.family == stream.tokenizer_name == "kimi_vl"
    assert (stream.data_type, stream.sft_mask_mode, stream.pack_strategy) == ("messages", "manual", "full_sample")
    assert stream.resolution_policy == ResolutionPolicy() and not stream.add_bos_eos
    assert stream.repeat == 1 and "steps" not in train.model_fields_set
    assert (train.grain_budget_policy, train.grain_end_policy) == ("cumulative", "strict")
    validate_scheduling_combination(streams, train)
    validate_dist_muon_stream(recipe["model"], train, stream)
    with pytest.raises(ValueError, match="automatic steps"):
        validate_scheduling_combination(streams, train.model_copy(update={"steps": 2}))
    with pytest.raises(ValueError, match="strict"):
        validate_scheduling_combination(streams, train.model_copy(update={"grain_end_policy": "infinite"}))
    with pytest.raises(ValueError, match="kimi_vl"):
        validate_dist_muon_stream(recipe["model"], train, stream.model_copy(update={"family": "kimi_k2_7"}))


def test_torchrun_validates_mesh_before_trainer(monkeypatch):
    trainer = Mock()
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", trainer)
    monkeypatch.setattr(sys, "argv", [str(RECIPE)])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError):
        runpy.run_path(str(RECIPE), run_name="__main__")
    trainer.assert_not_called()
    monkeypatch.setenv("WORLD_SIZE", "4")
    recipe = runpy.run_path(str(RECIPE), run_name="__main__")
    trainer.assert_called_once_with(model=recipe["model"], train=recipe["train"], streams=recipe["streams"])
    trainer.return_value.run.assert_called_once_with()
