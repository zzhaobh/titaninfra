"""CPU controls for the Grain GPU smoke driver. No training runs in this module."""

import json
from contextlib import closing
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests import gpu_grain as smoke
from tests.conftest import make_test_train_config
from titaninfra.checkpointing import grain
from titaninfra.config import TrainConfig
from titaninfra.config.data import validate_scheduling_combination

MODEL = "qwen3/0.6B"


def test_historical_async_hf_configuration_is_readable():
    # Preserve the old shell driver's compound configuration as a manifest fixture only.
    original = make_test_train_config().model_dump(mode="json")
    original.update(
        data_loading="full_preload",
        async_checkpoint="async",
        last_save_model_only=True,
        last_save_in_hf=True,
        export_dtype="bfloat16",
    )
    saved = TrainConfig.from_manifest(original)
    assert saved.async_checkpoint == "async" and saved.last_save_model_only and saved.last_save_in_hf
    assert saved.export_dtype == "bfloat16"


def test_grain_smoke_recipes_share_horizon_and_original_fixtures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, fresh, source = smoke.recipe(tmp_path, "pretrain", MODEL, 2)
    again, resume, replay = smoke.recipe(tmp_path, "resume", MODEL, 2)
    assert model == again and source == replay
    assert source.data_type == "text" and Path(source.local).is_file()
    assert fresh.uses_grain and resume.uses_grain
    assert fresh.steps == resume.steps == smoke.STEPS > fresh.ckpt_interval == smoke.MIDPOINT
    assert fresh.global_batch_size == 2 and fresh.deterministic_training
    assert fresh.resume_from is None
    assert resume.resume_from == str(smoke.checkpoint(tmp_path, "resume", smoke.MIDPOINT))
    assert fresh.dump_folder != resume.dump_folder
    ignored = {"dump_folder", "resume_from"}
    assert fresh.model_dump(exclude=ignored) == resume.model_dump(exclude=ignored)
    validate_scheduling_combination([source], fresh)
    validate_scheduling_combination([replay], resume)

    _, sft, messages = smoke.recipe(tmp_path, "sft", MODEL, 2)
    assert sft.uses_grain and sft.resume_from is None
    assert messages.data_type == "messages" and messages.pack_strategy == "full_sample"
    assert Path(messages.local).is_file()
    validate_scheduling_combination([messages], sft)
    override = tmp_path / "sft_data.parquet"
    with pytest.raises(FileNotFoundError):
        smoke.recipe(tmp_path, "sft", MODEL, 2, override)
    override.touch()
    assert smoke.recipe(tmp_path, "sft", MODEL, 2, override)[2].local == str(override.resolve())


def test_packed_qwen3_pretrain_has_one_full_microbatch_per_step(tmp_path):
    from titaninfra.config._execution import resolve_execution
    from titaninfra.engine import grain as engine
    from titaninfra.engine.pretrain import build_model_spec

    model, train, stream = smoke.recipe(tmp_path, "pretrain", MODEL, 1)
    assert stream.pack_strategy == "hard_truncate" and model.attn_mask_type == "block_causal"
    spec = build_model_spec(model, train)
    assert resolve_execution(train, model, model_spec=spec, graphs_supported=True).mode == "off"
    cfg, _ = engine.loaders([stream], train, model, spec, train.tokenizer_path)
    loader = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=train.seq_len,
        num_tokens_per_microbatch=train.seq_len * train.local_batch_size,
    )
    with closing(loader):
        for _ in range(smoke.STEPS):
            update = loader.prepare_step()
            smoke.check_packed_step(vars(update), 1)
            batch = next(iter(loader))
            assert batch.input.shape == batch.labels.shape == (smoke.WIDTH,)
            assert not batch.padding_mask.any() and not batch.labels.eq(-100).any()
            loader.commit(update.step)
        with pytest.raises(AssertionError):
            smoke.check_packed_step(
                dict(vars(update), gas=2, dummy_slots=smoke.WIDTH, physical_slots=2 * smoke.WIDTH), 1
            )


def test_smoke_isolation_and_stale_resume_rejection(tmp_path, monkeypatch):
    root = smoke.checkpoint(tmp_path, "pretrain", smoke.MIDPOINT).parent
    for step in (smoke.MIDPOINT, smoke.STEPS):
        path = root / f"step-{step}"
        dcp.save({"step": step}, checkpoint_id=path, no_dist=True)
        (path / "steps.jsonl").write_bytes(b"")
        grain._write_ready(path, hash_workers=1)
    pin = grain.verify(root / f"step-{smoke.MIDPOINT}", full=True)
    (tmp_path / "reference.json").write_text(json.dumps({"midpoint": pin}))
    smoke.main(["isolate", str(tmp_path)])
    copied = smoke.checkpoint(tmp_path, "resume", smoke.MIDPOINT)
    assert grain.latest(root) == root / f"step-{smoke.STEPS}"
    assert grain.latest(copied.parent) == copied and grain.verify(copied, full=True) == pin
    with pytest.raises(FileExistsError):
        smoke.main(["isolate", str(tmp_path)])
    later = smoke.checkpoint(tmp_path, "resume", smoke.STEPS)
    later.mkdir()
    (later / ".metadata").touch()
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr("titaninfra.OfflineTrainer", lambda **_: pytest.fail("stale resume reached OfflineTrainer"))
    with pytest.raises(ValueError, match="isolated midpoint"):
        smoke.main(["train", str(tmp_path), "resume", MODEL])


def test_smoke_sees_optimizer_drift_with_identical_weights(tmp_path):
    reference, replay, drift = (tmp_path / name for name in ("reference", "replay", "drift"))
    for path in (reference, replay, drift):
        state = {
            "layer.weight": torch.ones(2),
            "optimizer": {"state.layer.weight.exp_avg": torch.tensor([float(path == drift)])},
            "train_state": {"step": 10, "ntokens_seen": 1280},
            "lr_scheduler": {"last_epoch": 10},
            "grain": {"snapshot": path.name.encode()},
            "dataloader": {"data_plan": b"cursor"},
        }
        dcp.save(state, checkpoint_id=path, no_dist=True)
    smoke.compare_training_state(reference, replay)
    with pytest.raises(ValueError, match="exp_avg"):
        smoke.compare_training_state(reference, drift)


def test_smoke_replay_requires_fresh_suffix_and_matching_next_update():
    reference = [
        dict(
            step_id=i,
            start=0,
            parent=None,
            logical=str(i),
            coordinates={"first_row": i},
            row_hashes=[str(i)],
            rank_inputs=[128],
            rank_losses=[128],
            weight_sum=128,
            lr=1e-4,
        )
        for i in range(smoke.STEPS)
    ]
    with pytest.raises(AssertionError):
        smoke.check_replay(reference, reference, "mid")
    rows = [
        row if row["step_id"] < smoke.MIDPOINT else dict(row, start=smoke.MIDPOINT, parent="mid") for row in reference
    ]
    smoke.check_replay(rows, reference, "mid")
    for field, value in (("row_hashes", ["other"]), ("rank_losses", [127]), ("lr", 0.0)):
        changed = rows.copy()
        changed[smoke.MIDPOINT] = {**changed[smoke.MIDPOINT], field: value}
        with pytest.raises(AssertionError, match=field):
            smoke.check_replay(changed, reference, "mid")
