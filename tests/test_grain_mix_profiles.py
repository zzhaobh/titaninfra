"""CPU Grain data paths and static model admission. No accelerator model is built."""

import io
import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from examples.inkling2_loop import build_config
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.grain_trim import trim_microbatch_groups
from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer
from titaninfra.engine import grain
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.monitoring.stream_loss import active_stream_window

_TOKENIZERS = Path(__file__).parent / "fixtures/tokenizers"
_MINI = os.getenv("INKLING2_TOKENIZER", str(_TOKENIZERS / "inkling2_loop"))
_MOE = "qwen3/30B-A3B_titaninfra"


def _mini(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    visual = mode == "vision-sft"
    model, train, (first,) = build_config(
        mode,
        hf_path=_MINI,
        data=str(tmp_path / ("first.parquet" if visual else "first.jsonl")),
        output=str(tmp_path / "out"),
        seq_len=512 if visual else 64,
        global_batch_size=1,
        grain_budget_policy="cumulative" if visual else "exact",
        grain_trim_alignment=128 if visual else None,
        freeze_vision_encoder=visual,
    )
    train = train.model_copy(
        update={
            "steps": 3,
            "scheduler": {"warmup_steps": 1},
            "shuffle": False,
            "accelerator_graph": "off",
            "logging": {"metrics": {"interval": 1, "stream_loss": visual}},
        }
    )
    first = first.model_copy(update={"stream_id": "z", "proportion": 0.5})
    second = first.model_copy(update={"stream_id": "a", "proportion": 0.5, "local": str(tmp_path / "second.jsonl")})
    return model, train, [first, second]


def _loader(cfg, size):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=Inkling2Tokenizer.Config().build(tokenizer_path=_MINI),
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    )


def test_mini_pretraining_mixes_whole_rows_and_restores_a_split_document(tmp_path, monkeypatch):
    model, train, streams = _mini(tmp_path, monkeypatch, "pretrain")
    for stream, token in zip(streams, (" cat", " dog"), strict=True):
        Path(stream.local).write_text(json.dumps({"text": token * 194}) + "\n")
    cfg, val = grain.loaders(streams, train, model, build_model_spec(model, train), _MINI)
    assert cfg.mix_unit is cfg.saved_mix_unit is None
    assert not cfg.weighted and not cfg.stream_loss_ids and val is None
    with _loader(cfg, 64) as dl:
        assert dl.mix_unit == "input_tokens"
        it = iter(dl)
        first = dl.prepare_step()
        assert first.per_stream["z"].input_tokens == first.global_input_tokens == 64
        next(it)
        dl.commit(0)
        assert dl.committed_stream_epochs() == {"z": 0.0, "a": 0.0}
        saved = dl.state_dict()
        expected = dl.prepare_step()
        assert expected.per_stream["a"].input_tokens == expected.global_loss_tokens == 64
        row = next(it)
        dl.commit(1)
    with _loader(cfg, 64) as resumed:
        resumed.load_state_dict(saved)
        assert resumed.prepare_step() == expected
        actual = next(iter(resumed))
        assert torch.equal(actual.input, row.input) and torch.equal(actual.labels, row.labels)
        resumed.commit(1)


def _messages(path, *, visual):
    blocks = [{"type": "text", "text": "ask"}]
    if visual:
        buffer = io.BytesIO()
        Image.new("RGB", (41, 43), "red").save(buffer, format="PNG")
        source = {"type": "bytes", "data": buffer.getvalue()}
        blocks.append({"type": "image", "source": source})
    # Each complete conversation occupies more than half of the original row.
    reply = {"type": "text", "text": "a" + " b" * 295}
    messages = [
        {"role": "user", "blocks": blocks},
        {"role": "assistant", "blocks": [reply], "weight": 0.5 if visual else 1.0},
    ]
    if visual:
        pq.write_table(pa.table({"messages": [messages] * 8}), path)
    else:
        path.write_text((json.dumps({"messages": messages}) + "\n") * 8)


@pytest.mark.parametrize("saved_unit", [None, "loss_tokens"])
def test_mini_mixed_sft_trims_each_owner_and_reports_only_committed_passes(tmp_path, monkeypatch, saved_unit):
    model, train, (visual, plain) = _mini(tmp_path, monkeypatch, "vision-sft")
    visual = visual.model_copy(
        update={
            "sft_mask_mode": "manual",
            "image_budget": {"min_side": 40, "max_side": 4096, "max_tokens_per_image": 4, "max_tokens_total": 6},
        }
    )
    plain = plain.model_copy(update={"resolution_policy": None})
    _messages(Path(visual.local), visual=True)
    _messages(Path(plain.local), visual=False)
    cfg, _ = grain.loaders(
        [visual, plain], train, model, build_model_spec(model, train), _MINI, saved_mix_unit=saved_unit
    )
    assert cfg.mix_unit is None and cfg.saved_mix_unit == saved_unit
    assert cfg.weighted and cfg.stream_loss_ids == ("z", "a")

    reports = []
    inputs, supervised, records = Counter(), Counter(), Counter()
    monkeypatch.setattr(grain, "record", Mock())

    def step(trainer, it, update, lr):
        dl = trainer.dataloader
        groups = [[next(it)] for _ in range(update.gas)]
        trimmed, _ = trim_microbatch_groups(groups, loader=dl, update=update, alignment=train.grain_trim_alignment)
        for (batch,), ref in zip(trimmed, dl.planner.refs, strict=True):
            sid = ref.row.stream_id
            # Equal proportions choose the stream with fewer committed plus
            # provisional positions. Only an old cursor uses shifted targets.
            shares = inputs if saved_unit is None else supervised
            assert sid == ("z" if shares["z"] <= shares["a"] else "a")
            fields = batch.model_kwargs["loss_kwargs"]
            owners, weights = fields["stream_ids"], fields["loss_weights"]
            live = ~batch.padding_mask
            valid = batch.labels != -100
            assert batch.input.numel() < train.seq_len and batch.input.numel() % 128 == 0
            assert owners[live].eq(cfg.stream_loss_ids.index(sid)).all() and owners[~live].eq(-1).all()
            assert valid.any() and (live & ~valid).any() and torch.equal(weights > 0, valid)
            assert weights[valid].eq(0.5 if sid == "z" else 1.0).all()
            assert (batch.input == 200054).sum() == (4 if sid == "z" else 0)
            records[sid] += 1
            inputs[sid] += int(live.sum())
            supervised[sid] += int(valid.sum())
            # Exercise the real update and monitoring boundaries without a model forward.
            active_stream_window().observe(owners, torch.ones_like(weights), weights, batch.labels, weights)
        trainer.engine.num_completed_steps += 1
        return reports.append if update.step == 1 else None

    with _loader(cfg, train.seq_len) as dl:
        assert dl.mix_unit == (saved_unit or "input_tokens")
        optim = Mock()
        optim.parallelism_context.get_optional_mesh.return_value = None
        optim.lr_schedulers.get_metrics.return_value = {}
        trainer = NS(
            dataloader=dl,
            engine=NS(device="cpu", num_completed_steps=0, optim=optim),
            config=NS(training=train),
            metrics_processor=NS(scalars_enabled=True),
        )
        epochs = Mock(wraps=dl.committed_stream_epochs)
        monkeypatch.setattr(dl, "committed_stream_epochs", epochs)
        it = iter(dl)
        grain.update(trainer, step, it)
        epochs.assert_not_called()
        assert not reports
        grain.update(trainer, step, it)
        epochs.assert_called_once_with()
        (metrics,) = reports
        for sid in cfg.stream_loss_ids:
            assert records[sid] > 0
            assert metrics[f"input_ratio_stream/{sid}"] == pytest.approx(inputs[sid] / inputs.total())
            assert metrics[f"ratio_stream/{sid}"] == pytest.approx(supervised[sid] / supervised.total())
            assert metrics[f"data_epoch_stream/{sid}"] == pytest.approx(records[sid] / 8)


def test_mini_checks_native_policy_and_trim_for_the_second_stream(tmp_path, monkeypatch):
    model, train, (first, second) = _mini(tmp_path, monkeypatch, "vision-sft")
    spec = build_model_spec(model, train)
    loader = Mock()
    monkeypatch.setattr(grain, "data_loaders", loader)
    for change in (
        {"remote": "remote-only"},
        {"resolution_policy": ResolutionPolicy(min_pixels=1, max_pixels=2048**2)},
    ):
        with pytest.raises(ValueError, match="unsupported Inkling-2-Mini Grain"):
            grain.loaders([first, second.model_copy(update=change)], train, model, spec, _MINI)
    text = StreamConfig(local=second.local, family=model.family, tokenizer_name=model.family, proportion=0.5)
    with pytest.raises(ValueError, match="grain_trim_alignment"):
        grain.loaders([first, text], train, model, spec, _MINI)
    loader.assert_not_called()


def test_training_unit_does_not_change_validation_or_admit_quotas(tmp_path):
    streams = []
    for sid in ("one", "two", "eval"):
        path = tmp_path / f"{sid}.jsonl"
        path.write_text('{"text":"sample"}' + "\n")
        streams.append(
            StreamConfig(local=str(path), stream_id=sid, add_bos_eos=False, proportion=None if sid == "eval" else 0.5)
        )
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = make_test_train_config(
        steps=2,
        scheduler={"warmup_steps": 0},
        seq_len=64,
        mix_unit="input_tokens",
        val_streams=streams[-1:],
        eval_steps=1,
    )
    spec = NS(layers=[], vocab_size=152064)
    path = _TOKENIZERS / "qwen3"
    cfg, validator = grain.loaders(streams[:2], train, model, spec, path)
    assert cfg.mix_unit == "input_tokens" and validator.dataloader.mix_unit == "row"
    assert validator.dataloader.saved_mix_unit is None
    quota = [s.model_copy(update={"proportion": None, "repeat": 1}) for s in streams[:2]]
    with pytest.raises(ValueError, match="mix_unit.*proportion"):
        grain.loaders(quota, train, model, spec, path)


@pytest.mark.parametrize("unit", ["row", "loss_tokens"])
def test_grain_resume_uses_the_original_draw_unit_before_reading_data(tmp_path, unit):
    streams = []
    for sid in ("books", "code"):
        path = tmp_path / f"{sid}.jsonl"
        path.write_text(json.dumps({"text": f" {sid}" * 512}) + "\n")
        streams.append(StreamConfig(local=str(path), stream_id=sid, add_bos_eos=False, proportion=0.5))
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = make_test_train_config(
        steps=2, seq_len=64, scheduler={"warmup_steps": 0}, val_streams=streams[:1], eval_steps=1
    )
    spec = NS(layers=[], vocab_size=152064)
    path = _TOKENIZERS / "qwen3"

    def build(cfg):
        return closing(
            cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64)
        )

    # Model a run that inherited supervision mixing from an older cursor.
    # Only packed-row mixing can still be requested directly by this pair.
    if unit == "loss_tokens":
        with pytest.raises(ValueError, match="Omit mix_unit"):
            train.model_copy(update={"mix_unit": unit})
        cfg, _ = grain.loaders(streams, train, model, spec, path, saved_mix_unit=unit)
        assert cfg.mix_unit is None
    else:
        original = train.model_copy(update={"mix_unit": unit})
        cfg, _ = grain.loaders(streams, original, model, spec, path)
        assert cfg.mix_unit == unit
    with build(cfg) as dl:
        assert dl.mix_unit == unit
        first = dl.prepare_step()
        next(iter(dl))
        dl.commit(first.step)
        saved = dl.state_dict()
        expected = dl.prepare_step()
    data = json.loads(saved["data_plan"])
    if unit == "row":
        assert "mix_unit" not in data and "mix_unit" not in data["planner"]
    else:
        assert data["mix_unit"] == data["planner"]["mix_unit"] == unit
    mismatch = dict(data, planner=dict(data["planner"], mix_unit="input_tokens"))
    with pytest.raises(ValueError, match="cursor and planner mix_unit disagree"):
        grain.resume_options(mismatch, train)
    options = grain.resume_options(data, train)
    assert options["saved_mix_unit"] == unit
    cfg, validator = grain.loaders(streams, train, model, spec, path, **options)
    assert cfg.mix_unit is None and cfg.saved_mix_unit == unit
    assert validator.dataloader.mix_unit == "row" and validator.dataloader.saved_mix_unit is None
    with build(cfg) as dl:
        assert dl.mix_unit == unit
        dl.load_state_dict(saved)
        assert dl.prepare_step() == expected
        next(iter(dl))
        dl.commit(expected.step)
        updated = json.loads(dl.state_dict()["data_plan"])
        assert updated.get("mix_unit", "row") == updated["planner"].get("mix_unit", "row") == unit
    conflict = train.model_copy(update={"mix_unit": "input_tokens"})
    with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
        grain.resume_options(data, conflict)
    with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
        grain.loaders(streams, conflict, model, spec, tmp_path / "missing-tokenizer", **options)


@pytest.mark.parametrize("name, dp", [("gpt_oss/20b_titaninfra", 2), (_MOE, 8)])
def test_moe_mixed_text_admission_keeps_full_row_layout(monkeypatch, tmp_path, name, dp):
    monkeypatch.setenv("WORLD_SIZE", str(dp))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(dp))
    gpt = dp == 2
    model = make_test_model_config(
        name=name,
        param_dtype="bf16" if gpt else "fp32",
        attn_mask_type="block_causal" if gpt else "causal",
        ac_mode="full" if gpt else "selective",
    )
    train = make_test_train_config(
        global_batch_size=dp,
        seq_len=4096 if gpt else 2048,
        scheduler={"warmup_steps": 0},
        optimizer={"name": "MuonAdamW" if gpt else "AdamW"},
        grain_end_policy="infinite",
        steps=3,
        shuffle=False,
        mix_unit="input_tokens",
    )
    streams = [StreamConfig(local="a", proportion=0.25), StreamConfig(local="b", proportion=0.75)]
    loader = Mock(return_value=(NS(), None))
    monkeypatch.setattr(grain, "data_loaders", loader)
    spec = build_model_spec(model, train)
    cfg, _ = grain.loaders(streams, train, model, spec, tmp_path)
    assert cfg.moe and loader.call_args.kwargs["_causal_text"] is (not gpt)
    with pytest.raises(ValueError, match="Grain"):
        grain.loaders(streams, train.model_copy(update={"global_batch_size": 2 * dp}), model, spec, tmp_path)
    bad = streams[1].model_copy(update={"add_bos_eos": False})
    with pytest.raises(ValueError, match="Grain"):
        grain.loaders([streams[0], bad], train, model, spec, tmp_path)
    loader.assert_called_once()


def test_cp4_fixed_sft_requires_every_source_to_be_a_supported_bundle(tmp_path, monkeypatch):
    from titaninfra.data.grain_records import convert

    monkeypatch.setenv("WORLD_SIZE", "32")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    model = make_test_model_config(
        name=_MOE, cp=4, ep=8, ep_backend="deepep", attn_mask_type="block_causal", ac_mode="selective", compile=True
    )
    train = make_test_train_config(
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        local_batch_size=6,
        global_batch_size=96,
        steps=50,
        scheduler={"warmup_steps": 0},
        seq_len=32768,
        optimizer={"name": "MuonAdamW", "muon_gather_mode": True, "muon_include_router": True},
        shuffle=True,
        shuffle_seed=9176,
        mix_unit="input_tokens",
    )
    streams = []
    for name in ("first", "second"):
        source = tmp_path / f"{name}.jsonl"
        messages = [
            {"role": role, "blocks": [{"type": "text", "text": text}]}
            for role, text in (("user", "2+2?"), ("assistant", "4"))
        ]
        source.write_text(json.dumps({"id": name, "messages": messages}) + "\n")
        bundle = tmp_path / f"{name}.parquet"
        convert(source, bundle, stream_id=name)
        streams.append(
            StreamConfig(
                local=str(bundle),
                family="qwen3",
                data_type="messages",
                pack_strategy="full_sample",
                add_bos_eos=False,
                proportion=0.5,
            )
        )
    loader = Mock(return_value=(NS(), None))
    monkeypatch.setattr(grain, "data_loaders", loader)
    spec = build_model_spec(model, train)
    cfg, _ = grain.loaders(streams, train, model, spec, tmp_path)
    assert cfg.moe
    assert [s.stream_id for s in loader.call_args.args[0]] == ["first", "second"]
    for change in ({"local": str(tmp_path / "not-a-bundle")}, {"sft_mask_mode": "manual"}, {"proportion": None}):
        with pytest.raises(ValueError, match="unsupported CP SFT"):
            grain.loaders([streams[0], streams[1].model_copy(update=change)], train, model, spec, tmp_path)
    loader.assert_called_once()
