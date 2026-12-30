"""Global full-preload draws, exact replay and the Mini alignment entry point."""

import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_stream_loss_data import _IDS, _build, _streams
from titaninfra.config import StreamConfig
from titaninfra.data import token_dataloader
from titaninfra.data.token_dataloader import TokenTextDataLoader
from titaninfra.engine.pretrain import _validate_mini


def _config(path, unit, **kwargs):
    return TokenTextDataLoader.Config(
        streams=_streams(path, short=True), shuffle_seed=17, mix_unit=unit, stream_loss_ids=_IDS, **kwargs
    )


def _legacy_loss_state(loader, *, yielded=0):
    """Build the historical v4 bytes leaf against this exact source and packing plan."""
    cfg = loader.config
    return {
        "token_loader_version": 4,
        "yielded": (
            yielded, loader.local_bs, cfg.gas, loader.size, loader._image_recipes(),
            ("loss_tokens", cfg.shuffle, cfg.shuffle_seed, loader._mix_digest()),
        ),
        "world_size": loader.dp_world_size,
    }


def _sparse_labels(monkeypatch):
    encode = token_dataloader.process_window

    def mask(rows, stream, *args, **kwargs):
        outcomes = encode(rows, stream, *args, **kwargs)
        if stream.stream_id == "a":
            for result in outcomes:
                # Four shifted inputs, only the final target supervised.
                result.document[:-1] = [(token, -100) for token, _ in result.document[:-1]]
        return outcomes

    monkeypatch.setattr(token_dataloader, "process_window", mask)


def _step(loaders):
    records = []
    inputs = []
    for _ in range(loaders[0].config.gas):
        for loader in loaders:
            batch = next(loader)
            inputs.extend(batch.input[~batch.padding_mask].tolist())
        assert all(loader.last_draw == loaders[0].last_draw for loader in loaders)
        # All DP ranks consumed the same global draws. Count each slot once.
        records.extend(loaders[0].last_draw)
    return records, inputs


def test_seeded_row_draws_remain_unchanged_with_or_without_monitoring(tmp_path):
    cfg = _config(tmp_path, "row", gas=2)
    old = TokenTextDataLoader.Config(streams=cfg.streams, shuffle_seed=cfg.shuffle_seed, gas=2, mix_unit="row")
    rng = random.Random(cfg.shuffle_seed)
    with _build(cfg) as tracked, _build(old) as plain:
        assert tracked.file_counts == (1, 1) and plain.file_counts == ()
        for _ in range(8):
            a, b = next(tracked), next(plain)
            assert torch.equal(a.input, b.input) and torch.equal(a.labels, b.labels)
            assert [r.stream for r in tracked.last_draw] == rng.choices([0, 1], weights=[0.5, 0.5], k=2)
            assert plain.last_draw == () and plain.data_epochs is None and plain.exclusions == ()
            assert plain.state_dict() == tracked.state_dict()
            assert plain.state_dict()["token_loader_version"] == 2


def test_omitted_mix_unit_uses_input_tokens_only_for_fresh_proportional_training(tmp_path):
    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path, short=True), stream_loss_ids=_IDS)
    with _build(cfg) as auto, _build(replace(cfg, mix_unit="input_tokens")) as explicit:
        assert cfg.mix_unit is None and auto.mix_unit == "input_tokens"
        for _ in range(4):
            assert _step([auto]) == _step([explicit])
            assert auto.state_dict() == explicit.state_dict()
    for alternative in (
        replace(cfg, repeat=False),
        replace(cfg, streams=[cfg.streams[0]], stream_loss_ids=_IDS[:1]),
        replace(cfg, streams=[s.model_copy(update={"proportion": None}) for s in cfg.streams]),
    ):
        with _build(alternative) as loader:
            assert loader.mix_unit == "row"


@pytest.mark.parametrize("version", [1, 2, 3])
def test_real_dcp_legacy_row_overrides_fresh_token_template(tmp_path, monkeypatch, version):
    cfg = _config(tmp_path, None)
    if version == 3:
        # Exercise the v3 tuple layout. Image-recipe changes are checked separately.
        monkeypatch.setattr(TokenTextDataLoader, "_image_recipes", lambda self: ((0, "pinned-image-recipe"),))
    with _build(replace(cfg, mix_unit="row")) as prior, _build(cfg) as restored:
        for _ in range(3):
            next(prior)
        saved = prior.state_dict()
        if version == 1:
            saved.update(token_loader_version=1, yielded=saved["yielded"][0])
        assert saved["token_loader_version"] == version
        checkpoint = tmp_path / "step-3"
        dcp.save({"dataloader": saved}, checkpoint_id=checkpoint, no_dist=True)
        assert restored.mix_unit == "input_tokens" and restored.state_dict()["token_loader_version"] == 4
        # Load the actual Stateful leaf, including the destination's prebuilt v4 template.
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        assert restored.config.mix_unit is None and restored.mix_unit == "row"
        assert restored.state_dict() == prior.state_dict()
        for _ in range(4):
            assert _step([restored]) == _step([prior])


@pytest.mark.parametrize("repeat", [True, False])
def test_explicit_loss_tokens_rejected_before_source_read(monkeypatch, repeat):
    streams = [StreamConfig(local=f"/unused/{sid}", proportion=0.5) for sid in _IDS]
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda *a, **kw: pytest.fail("read source"))
    with pytest.raises(ValueError, match="loss_tokens.*Omit mix_unit.*row"):
        TokenTextDataLoader.Config(streams=streams, mix_unit="loss_tokens", repeat=repeat)
    cfg = TokenTextDataLoader.Config(streams=streams, repeat=repeat)
    cfg.mix_unit = "loss_tokens"
    with pytest.raises(ValueError, match="loss_tokens.*Omit mix_unit.*row"):
        _build(cfg)


def test_fresh_masks_change_supervision_but_leave_admission_and_input_draws_unchanged(tmp_path, monkeypatch):
    cfg = _config(tmp_path, None)

    def trace(config):
        with _build(config) as loader:
            inputs, order = [], []
            count = 0
            for _ in range(4):
                batch = next(loader)
                inputs.append((batch.input.tolist(), batch.positions.tolist(), batch.padding_mask.tolist()))
                order.extend(row.stream for row in loader.last_draw)
                assert batch.loss_token_counts.item() == sum(row.loss_tokens for row in loader.last_draw)
                count += batch.loss_token_counts.item()
            return inputs, order, count, loader.stream_exposure(completed_steps=4, steps=4)

    full = trace(cfg)
    _sparse_labels(monkeypatch)
    sparse = trace(cfg)
    assert sparse == trace(replace(cfg, mix_unit="input_tokens"))
    assert full[:2] == sparse[:2] and sparse[1] == [0, 1, 0, 0, 1, 0, 0, 1]
    assert (full[2], sparse[2]) == (22, 13)
    assert [s.input_tokens for s in sparse[3]] == [10, 12]
    assert [s.loss_tokens for s in sparse[3]] == [10, 3]
    assert all(s.proportional and s.unit == "input_tokens" for s in sparse[3])


def test_real_dcp_implicit_resume_reprices_cached_pools_for_saved_loss_tokens(tmp_path, monkeypatch):
    cfg = _config(tmp_path, None)
    _sparse_labels(monkeypatch)
    with _build(cfg) as prior, _build(cfg) as restored, _build(cfg) as second:
        # v4 debited two targets from z and one from a. The current default
        # would debit two and four respectively, producing a different draw.
        checkpoint = tmp_path / "step-1"
        dcp.save({"dataloader": _legacy_loss_state(prior, yielded=1)}, checkpoint_id=checkpoint, no_dist=True)
        prior.load_state_dict(_legacy_loss_state(prior))
        order = [r.stream for r in _step([prior])[0]]
        assert restored.mix_unit == "input_tokens"
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        assert restored.config.mix_unit is None and restored.mix_unit == "loss_tokens"
        assert restored.state_dict() == prior.state_dict()
        for _ in range(3):
            expected = _step([prior])
            assert _step([restored]) == expected
            order.extend(r.stream for r in expected[0])
        assert order == [0, 1, 1, 0, 1, 1, 0, 1]
        saved = restored.state_dict()
        assert saved == _legacy_loss_state(restored, yielded=4)
        checkpoint = tmp_path / "step-4"
        dcp.save({"dataloader": saved}, checkpoint_id=checkpoint, no_dist=True)
        dcp.load({"dataloader": second}, checkpoint_id=checkpoint, no_dist=True)
        assert second.mix_unit == "loss_tokens"
        observed = second.stream_exposure(completed_steps=4, steps=9)
        assert observed == prior.stream_exposure(completed_steps=4, steps=9)
        assert [s.input_tokens for s in observed] == [6, 20]
        assert [s.loss_tokens for s in observed] == [6, 5]
        for _ in range(5):
            assert _step([second]) == _step([restored]) == _step([prior])
            assert second.state_dict() == restored.state_dict() == prior.state_dict()


def test_only_intact_v4_cursor_can_restore_legacy_loss_schedule(tmp_path, monkeypatch):
    with _build(_config(tmp_path, None)) as loader:
        state = loader.state_dict()
        saved = _legacy_loss_state(loader, yielded=1)
        *prefix, plan = saved["yielded"]
        monkeypatch.setattr(loader, "_draw_rows", lambda: pytest.fail("unexpected replay"))
        for invalid in (
            saved | {"token_loader_version": 2},
            saved | {"yielded": (*prefix, (*plan[:-1], "stale"))},
            saved | {"yielded": (*prefix, ("row", *plan[1:]))},
        ):
            with pytest.raises(ValueError, match="cursor|mix_unit|mixing plan"):
                loader.load_state_dict(invalid)
            assert loader.mix_unit == "input_tokens" and loader.state_dict() == state


@pytest.mark.parametrize("source,target", [
    ("row", "input_tokens"), ("input_tokens", "row"), ("loss_tokens", "row"), ("loss_tokens", "input_tokens"),
])
def test_explicit_conflict_before_any_replay_draw(tmp_path, monkeypatch, source, target):
    cfg = _config(tmp_path, None if source == "loss_tokens" else source)
    with _build(cfg) as prior, _build(replace(cfg, mix_unit=target)) as restored:
        if source == "loss_tokens":
            prior.load_state_dict(_legacy_loss_state(prior))
        next(prior)
        before = restored.state_dict()
        monkeypatch.setattr(restored, "_draw_rows", lambda: pytest.fail("unexpected draw"))
        with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
            restored.load_state_dict(prior.state_dict())
        assert restored.state_dict() == before and restored.mix_unit == target


def test_engine_applies_token_mixing_to_training_only(tmp_path, monkeypatch):
    from titaninfra.engine import pretrain

    class Configured(Exception):
        pass

    def inspect(*, dataloader_cfg, validator_cfg, **kwargs):
        assert dataloader_cfg.mix_unit == "input_tokens" and dataloader_cfg.repeat
        assert validator_cfg.dataloader.mix_unit == "row"
        assert not validator_cfg.dataloader.shuffle
        assert validator_cfg.dataloader.streams == train.val_streams
        raise Configured

    streams = _streams(tmp_path, short=True)
    train = make_test_train_config(
        data_loading="full_preload", steps=2, scheduler={"warmup_steps": 0}, dump_folder=str(tmp_path),
        val_streams=[StreamConfig(local="/unused", choose=1)], eval_steps=1, mix_unit="input_tokens",
        logging={"enabled": False},
    )
    monkeypatch.setattr(pretrain, "worker_world_size", lambda: 1)
    monkeypatch.setattr(pretrain, "build_torchtitan_trainer_config", inspect)
    with pytest.raises(Configured):
        pretrain._run_torchtitan_token_backend(
            make_test_model_config(name="qwen3/8B"), train, streams, None, None, None,
            SimpleNamespace(paths=SimpleNamespace()), SimpleNamespace(vocab_size=256), "/unused", "pretrain",
        )


@pytest.mark.parametrize("unit", ["input_tokens", "loss_tokens"])
def test_pool_rollover_reuse_and_dcp_replay_after_resize(tmp_path, unit):
    cfg = _config(tmp_path, None if unit == "loss_tokens" else unit, gas=4)
    with _build(cfg) as before, _build(replace(cfg, stream_loss_ids=())) as plain:
        if unit == "loss_tokens":
            for loader in (before, plain):
                loader.load_state_dict(_legacy_loss_state(loader))
        first, _ = _step([before])
        # Two shifted tokens from z, four from a. One usable row per stream.
        assert [r.stream for r in first] == [0, 1, 0, 0, 1, 0, 0, 1]
        assert [r.reused for r in first] == [False, False] + [True] * 6
        assert all(r.input_tokens == r.loss_tokens == (2, 4)[r.stream] for r in first)
        assert before.data_epochs == {"z": 5.0, "a": 3.0}
        for _ in range(cfg.gas):
            next(plain)
        saved = plain.state_dict()
        assert saved == before.state_dict() and saved["token_loader_version"] == 4
        checkpoint = tmp_path / "step-1"
        metadata = dcp.save({"dataloader": saved}, checkpoint_id=checkpoint, no_dist=True)
        assert set(metadata.state_dict_metadata) == {f"dataloader.{key}" for key in saved}
        resized = replace(cfg, gas=2)
        with _build(resized, dp=2, rank=0) as left, _build(resized, dp=2, rank=1) as right:
            for loader in (left, right):
                state = {"dataloader": loader.state_dict()}
                dcp.load(state, checkpoint_id=checkpoint, no_dist=True)
                loader.load_state_dict(state["dataloader"])
                assert loader.mix_unit == unit
                assert loader.data_epochs == before.data_epochs
            for _ in range(3):
                expected = _step([before])
                assert _step([left, right]) == expected
                assert not expected[0][0].reused
                assert left.data_epochs == right.data_epochs == before.data_epochs


def test_reuse_tracks_record_identity_across_shuffled_pools(tmp_path):
    path = tmp_path / "different_records.jsonl"
    path.write_text((json.dumps({"text": "xyz"}) + "\n") * 3)
    stream = StreamConfig(local=str(path), add_bos_eos=False, pack_strategy="no_pack", proportion=1, stream_id="x")
    cfg = TokenTextDataLoader.Config(
        streams=[stream], gas=2, stream_loss_ids=("x",), shuffle=True, shuffle_seed=43, mix_unit="input_tokens"
    )
    with _build(cfg) as loader:
        first, _ = _step([loader])
        assert [r.reused for r in first] == [False, False, False, True]
        # An interrupted batch must replay the same remaining slots and reuse markers.
        next(loader)
        state = loader.state_dict()
        expected = next(loader)
        records = loader.last_draw
        loader.load_state_dict(state)
        assert torch.equal(next(loader).labels, expected.labels)
        assert loader.last_draw == records


def test_token_cursor_rejects_unit_seed_or_source_plan_drift_without_advancing(tmp_path):
    cfg = _config(tmp_path, "input_tokens", gas=1)
    with _build(cfg) as loader, _build(replace(cfg, mix_unit="row")) as old:
        next(loader)
        saved = loader.state_dict()
        with pytest.raises(ValueError, match="mix_unit"):
            loader.load_state_dict(old.state_dict())
        with pytest.raises(ValueError, match="mix_unit"):
            old.load_state_dict(saved)
        assert loader.state_dict() == saved
    for changed in (
        replace(cfg, shuffle_seed=99),
        replace(cfg, streams=cfg.streams[::-1], stream_loss_ids=_IDS[::-1]),
        replace(cfg, streams=[cfg.streams[0].model_copy(update={"proportion": 0.3}), cfg.streams[1]]),
    ):
        with _build(changed) as loader, pytest.raises(ValueError, match="mix_unit"):
            loader.load_state_dict(saved)


@pytest.mark.parametrize("quota", [{"choose": 2}, {"repeat": 2}, {}])
def test_explicit_token_mix_requires_proportions(quota):
    stream = StreamConfig(local="/unused", **quota)
    with pytest.raises(ValueError, match="explicit proportion"):
        TokenTextDataLoader.Config(streams=[stream], mix_unit="input_tokens")


def test_zero_target_pool_never_stalls_sampler(tmp_path, monkeypatch):
    cfg = _config(tmp_path, None, gas=1)

    def documents(rows, stream, *args, **kwargs):
        valid = stream.stream_id == "a"
        tokens = [(1, -100), (2, 2 if valid else -100)]
        return [SimpleNamespace(reason=None, occurrence=SimpleNamespace(index=r.index), document=tokens) for r in rows]

    monkeypatch.setattr(token_dataloader, "process_window", documents)
    with _build(cfg) as loader:
        assert next(loader).loss_token_counts.item() == 1
        assert [r.loss_tokens for r in loader.last_draw] == [0, 1]
        saved = loader.state_dict()
        with pytest.raises(ValueError, match="stream 'z'.*zero loss_tokens"):
            loader.load_state_dict(_legacy_loss_state(loader))
        assert loader.state_dict() == saved
    zero = cfg.streams[0].model_copy(update={"proportion": 0})
    with _build(replace(cfg, streams=[zero, cfg.streams[1]])) as loader:
        loader.load_state_dict(_legacy_loss_state(loader))
        next(loader)
        assert [r.stream for r in loader.last_draw] == [1, 1]


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft", "vision-sft"])
def test_mini_alignment_validates_every_mixed_stream(monkeypatch, mode):
    from examples.inkling2_loop import build_config

    monkeypatch.setenv("WORLD_SIZE", "4")
    model, train, (source,) = build_config(
        mode, hf_path="/test/hf", data="/test/first", output="/test/output",
        seq_len=2048, dp_shard=4, ep=2 if mode == "pretrain" else 4, global_batch_size=4,
    )
    train = train.model_copy(update={"enable_first_step_checkpoint": mode != "pretrain", "mix_unit": "input_tokens"})
    streams = [source.model_copy(update={"local": f"/test/{i}", "stream_id": str(i), "proportion": 0.5}) for i in range(2)]
    _validate_mini(model, train, streams, None, mode)
    streams[1] = streams[1].model_copy(update={"tokenizer_name": "other"})
    with pytest.raises(ValueError, match="Mini Grain"):
        _validate_mini(model, train, streams, None, mode)
