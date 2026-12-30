"""Preflight reads only the selected loader cursor before constructing the LR schedule."""

from types import SimpleNamespace

import pytest
import torch.distributed.checkpoint as dcp

from titaninfra.utils.resume import CheckpointSetup


def _resume(tmp_path, initial=None, *, hf=False, model_only=False, exclude=(), steps=None):
    from titaninfra.checkpointing.preload import quota_resume

    train = SimpleNamespace(
        initial_load_model_only=model_only,
        exclude_from_loading=exclude,
        model_fields_set=set() if steps is None else {"steps"},
        steps=steps or 100,
    )
    setup = CheckpointSetup("checkpoints", str(tmp_path), str(initial) if initial else None, hf)
    return quota_resume(setup, train)


def _cursor(path, version, *, digest="d" * 64):
    count = (2, 1, 2, 128)
    payload = {1: 2, 2: count, 3: (*count, ((0, "identity"),)), 5: (*count, (), digest, 3)}
    dcp.save(
        {"dataloader": {"token_loader_version": version, "yielded": payload.get(version, count), "world_size": 2}},
        checkpoint_id=path, no_dist=True,
    )


def test_archived_loss_manifest_requires_selected_v4_cursor_before_loading_data(tmp_path):
    from tests.grain_train_support import recipe
    from titaninfra.checkpointing.preload import check_mix_cursor
    from titaninfra.config import TrainConfig

    fields = recipe(steps=4, data_loading="full_preload").model_dump()
    train = TrainConfig.from_manifest(fields | {"mix_unit": "loss_tokens"})
    setup = CheckpointSetup("checkpoints", str(tmp_path), None, False)
    root = tmp_path / "checkpoints"
    with pytest.raises(ValueError, match="v4 loss_tokens"):
        check_mix_cursor(setup, train)
    explicit = TrainConfig.model_validate(fields | {"mix_unit": "input_tokens"})
    assert check_mix_cursor(setup, explicit) is None
    for step, unit in enumerate(("input_tokens", "loss_tokens"), start=1):
        payload = (step, 1, 2, 128, (), (unit, (), (), ()))
        dcp.save(
            {"dataloader": {"token_loader_version": 4, "yielded": payload}},
            checkpoint_id=root / f"step-{step}", no_dist=True,
        )
        if unit == "input_tokens":
            with pytest.raises(ValueError, match="v4 loss_tokens"):
                check_mix_cursor(setup, train)
            assert check_mix_cursor(setup, explicit) == unit
    assert check_mix_cursor(setup, train) == "loss_tokens"
    for requested in ("input_tokens", "row"):
        with pytest.raises(ValueError, match="train.mix_unit.*fresh cursor"):
            check_mix_cursor(setup, explicit.model_copy(update={"mix_unit": requested}))
    with pytest.raises(ValueError, match="v4 loss_tokens"):
        check_mix_cursor(setup, train.model_copy(update={"exclude_from_loading": ["dataloader"]}))


def test_explicit_input_mix_rejects_legacy_row_before_opening_streams(tmp_path, monkeypatch):
    from tests.grain_train_support import recipe
    from titaninfra.checkpointing import preload

    setup = CheckpointSetup("checkpoints", str(tmp_path), None, False)
    _cursor(tmp_path / "checkpoints" / "step-1", 2)
    train = recipe(steps=4, data_loading="full_preload")
    with pytest.raises(ValueError, match="train.mix_unit.*row.*fresh cursor"):
        preload.check_mix_cursor(setup, train.model_copy(update={"mix_unit": "input_tokens"}))
    assert preload.check_mix_cursor(setup, train.model_copy(update={"mix_unit": "row"})) == "row"
    monkeypatch.setattr(preload, "_saved_cursor", lambda *_: pytest.fail("redundant DCP read"))
    assert preload.check_mix_cursor(setup, train) is None


@pytest.mark.parametrize("version", [1, 2, 3])
def test_historical_full_resume_uses_weighted_sampler_and_original_steps(tmp_path, version):
    src = tmp_path / "source"
    _cursor(src, version)
    cursor = _resume(tmp_path, src, steps=9)
    assert cursor.legacy and cursor.version == version
    assert not _resume(tmp_path, src, model_only=True).legacy
    assert not _resume(tmp_path, src, exclude=("dataloader",)).legacy
    assert not _resume(tmp_path, src, hf=True).legacy


def test_preload_selected_folder_wins_and_unfinished_save_is_ignored(tmp_path):
    initial, root = tmp_path / "initial", tmp_path / "checkpoints"
    _cursor(initial, 2)
    _cursor(root / "step-0", 3)
    assert _resume(tmp_path, initial).version is None
    _cursor(root / "step-1", 2)
    assert _resume(tmp_path, initial, model_only=True).legacy
    _cursor(root / "step-2", 5)
    (root / "step-10").mkdir()
    saved = _resume(tmp_path, initial)
    assert saved.version == 5 and not saved.legacy
    saved.validate(steps=3, digest="d" * 64)
    with pytest.raises(ValueError, match="quota"):
        saved.validate(steps=4, digest="d" * 64)
    with pytest.raises(ValueError, match="quota"):
        saved.validate(steps=3, digest="e" * 64)


@pytest.mark.parametrize("version", [0, 4, 6, True])
def test_incompatible_or_unknown_quota_cursor_fails_before_packing(tmp_path, version):
    _cursor(tmp_path / "initial", version)
    with pytest.raises(ValueError, match="quota"):
        _resume(tmp_path, tmp_path / "initial")


def test_explicit_steps_must_match_derived_horizon_on_fresh_quota(tmp_path):
    saved = _resume(tmp_path, steps=4)
    assert saved.version is None and not saved.legacy
    saved.validate(steps=4, digest="a" * 64)
    with pytest.raises(ValueError, match="steps"):
        saved.validate(steps=5, digest="a" * 64)


@pytest.mark.parametrize("kind,steps", [("choose", 1), ("repeat", 2)])
def test_preload_schedule_builds_once_and_restores_the_same_horizon(tmp_path, monkeypatch, kind, steps):
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    from tests.test_grain_plan import Text
    from tests.test_shared_quotas import _sources
    from titaninfra.data import preload_quota
    from titaninfra.data.token_dataloader import TokenTextDataLoader
    from titaninfra.engine.pretrain import _preload_quota_schedule

    streams = [s.config for s in _sources(tmp_path, kind)]
    train = SimpleNamespace(
        initial_load_model_only=False, exclude_from_loading=[], model_fields_set=set(), steps=100,
        local_batch_size=1, seq_len=6, shuffle=False, shuffle_seed=17, mtp=None,
        model_copy=lambda *, update: SimpleNamespace(**update),
    )
    monkeypatch.setattr(HuggingFaceTokenizer.Config, "build", lambda *args, **kwargs: Text())

    def schedule():
        return _preload_quota_schedule(
            SimpleNamespace(family="qwen3"), train, streams,
            CheckpointSetup("checkpoints", str(tmp_path), None, False), "", dp=8, gas=2, global_bs=16,
        )

    effective, plan, version = schedule()
    assert effective.steps == plan.steps == steps and version is None
    with monkeypatch.context() as patch:
        patch.setattr(preload_quota, "build_quota_plan", lambda *a, **kw: pytest.fail("packed twice"))
        config = TokenTextDataLoader.Config(
            streams=streams, training_steps=steps, shuffle=False, shuffle_seed=17, quota_plan=plan, gas=2,
        )
        loader = TokenTextDataLoader(
            config, dp_world_size=8, dp_rank=0, tokenizer=Text(), max_context_length=6, num_tokens_per_microbatch=6,
        )
        next(loader)
        next(loader)
        dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "checkpoints" / "step-1", no_dist=True)
        loader.close()
    effective, recovered, version = schedule()
    assert version == 5 and recovered.digest == plan.digest and effective.steps == steps
    train.shuffle_seed += 1
    with pytest.raises(ValueError, match="quota"):
        schedule()
