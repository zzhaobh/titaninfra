"""Real DCP reads on CPU with virtual data-parallel sizes."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.training_engine import TrainingEngine

from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.config import StreamConfig
from titaninfra.data import token_dataloader
from titaninfra.data.token_dataloader import TokenTextDataLoader


def _restore(tmp_path, monkeypatch, old, new, *, tag=None, step=1, seen=None, exclude=(), batch=4, version=1):
    cp, width = 2, 8
    stream = StreamConfig(local="input", stream_id="test", choose=1)
    pool = [({"input": torch.full((width,), i)}, torch.full((width,), i + 1)) for i in range(12)]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: pool)
    monkeypatch.setattr(token_dataloader, "pack_stream_pool", lambda rows, *args, **kwargs: rows)
    cfg = TokenTextDataLoader.Config(
        streams=[stream], gas=batch // new, shuffle=False, training_steps=3, legacy_quotas=True,
    )
    loader = TokenTextDataLoader(
        cfg,
        dp_world_size=new,
        dp_rank=0,
        tokenizer=None,
        max_context_length=width,
        num_tokens_per_microbatch=width,
    )
    count = batch // old
    cursor = count if version == 1 else (count, 1, count, width)
    seen = count * (width // cp) if seen is None else seen
    path = tmp_path / "step-1"
    dcp.save(
        {
            "weight": torch.ones(1, 1),
            "dataloader": {"token_loader_version": version, "world_size": old, "yielded": cursor},
            "train_state": {"step": step, "ntokens_seen": seen},
        },
        checkpoint_id=path,
        no_dist=True,
    )

    # Use the actual state_dict/load_state_dict and manager dispatch without
    # creating a distributed engine, process groups or a model checkpoint writer.
    engine = object.__new__(TrainingEngine)
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.sdc_replayer = None
    engine.parallelism_context = SimpleNamespace(cp=cp)
    manager = object.__new__(TitanInfraCheckpointManager)
    manager._execution_tag = tag
    manager.states = {
        "model": ModelWrapper(torch.nn.Linear(1, 1, bias=False)),
        "dataloader": loader,
        "train_state": engine,
    }
    manager.exclude_from_loading = list(exclude)
    manager._load_checkpoint(manager._states_to_load(False), str(path), from_hf=False, from_quantized=False)
    return engine, loader


@pytest.mark.parametrize("old,new", [(2, 4), (4, 2), (2, 2)])
@pytest.mark.parametrize("tag", [None, ""])
def test_loaded_preload_counts_are_local_to_the_new_dp_cp_mesh(tmp_path, monkeypatch, old, new, tag):
    engine, loader = _restore(tmp_path, monkeypatch, old, new, tag=tag)
    assert engine.num_completed_steps == 1
    assert engine.ntokens_seen * new * engine.parallelism_context.cp == 32
    assert loader.state_dict()["yielded"] == (4 // new, 1, 4 // new, 8)
    assert next(loader).input.tolist() == [4] * 8


@pytest.mark.parametrize("old,new", [(248, 256), (256, 248)])
def test_preload_v2_preserves_planned_31_and_32_node_position(tmp_path, monkeypatch, old, new):
    batch = 7936
    engine, loader = _restore(tmp_path, monkeypatch, old, new, batch=batch, version=2)
    assert loader.state_dict()["yielded"] == (batch // new, 1, batch // new, 8)
    assert engine.ntokens_seen * new * engine.parallelism_context.cp == batch * 8
    assert next(loader).input.tolist() == [batch % 12] * 8


@pytest.mark.parametrize("new", [2, 4])
@pytest.mark.parametrize("bad,reason", [({"step": 2}, "step"), ({"seen": 5}, "ntokens_seen")])
def test_loaded_preload_counters_must_agree(tmp_path, monkeypatch, new, bad, reason):
    with pytest.raises(ValueError, match=reason):
        _restore(tmp_path, monkeypatch, 2, new, **bad)


def test_preload_resize_cannot_verify_an_excluded_train_state(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="train_state"):
        _restore(tmp_path, monkeypatch, 2, 4, exclude=("train_state",))


@pytest.mark.parametrize("excluded", ["train_state", "dataloader"])
def test_preload_same_grid_keeps_explicit_partial_loads(tmp_path, monkeypatch, excluded):
    engine, loader = _restore(tmp_path, monkeypatch, 2, 2, exclude=(excluded,))
    assert engine.num_completed_steps == int(excluded != "train_state")
    assert loader.state_dict()["yielded"][0] == (0 if excluded == "dataloader" else 2)
