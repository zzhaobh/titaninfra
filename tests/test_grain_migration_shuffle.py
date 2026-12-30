"""Single-source legacy row permutations, independent of the sampler's choices RNG."""

import json
import random
from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from tests import test_grain_migration as fixture
from tests.test_grain_plan import plan, stream
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.grain_migration import (
    MigrationError,
    PreloadControl,
    checkpoint_sha256,
    prepare_replay,
    verify_migration,
)
from titaninfra.data.grain_packing import digest


def _named_step(trainer):
    # The fixture's mixed flag asks its trace observer to include actual
    # stream IDs. The sole source must also be named when its pool wraps.
    trainer.mixed = True
    result = fixture._advance(trainer)
    assert result["stream_0"].eq(0).all()
    return result


def _control(stack, tmp_path, *, v1, local):
    src = tmp_path / "original"
    cfg = fixture._source_config(tmp_path, local=local, seed=37, shuffle=True)
    source = stream(tmp_path, [c * 897 for c in "ijk"], name="sole", pack_strategy="no_pack", repeat=1.5)
    cfg = replace(cfg, streams=[source.config], stream_loss_ids=(source.sid,))
    old = fixture._trainer(stack, src, replace(cfg, mix_unit="row"), old=True, v1=v1, local=local)
    assert old.dataloader.quota_plan is None and old.dataloader._pool_rows == [3]
    # 4.5 historical slots become three updates of two rows. The second
    # update must change pool epoch between its two physical examples.
    assert old.dataloader._max_microbatches == 6 // local
    first = _named_step(old)
    assert old.engine.checkpointer.save(1)
    fixture._archive(src, old, cfg, "full_preload", omit_row=not v1, v1=v1)
    second = _named_step(old)
    prefix = old.trace
    last = _named_step(old)
    checkpoint = src / "checkpoints/step-1"
    control = PreloadControl(
        backend="full_preload",
        sampler_version=old.engine.checkpointer.states["dataloader"].state_dict()["token_loader_version"],
        world_size=1,
        run_sha256=fixture._sha(src / "run.json"),
        checkpoint_sha256=checkpoint_sha256(checkpoint),
        source_sha256=fixture._sha(source.config.local),
        assets_sha256=digest([fixture._sha(path) for path in cfg.asset_files[0]]),
        admitted_records=len(old.dataloader._rows[0]),
        excluded_records=sum(old.dataloader.exclusions[0].values()),
        trace_sha256=old.trace,
        engine_sha256=fixture._ORIGIN_ENGINE if v1 else None,
    )
    origin = dict(control=control, source_attempt=src, source_checkpoint=checkpoint)
    return origin, cfg, (first, second, last), prefix


@pytest.mark.parametrize("v1,local", [(True, 1), (False, 2)])
def test_single_source_permutations_roll_over_and_survive_two_native_restores(tmp_path, v1, local):
    with ExitStack() as stack:
        origin, cfg, updates, _ = _control(stack, tmp_path, v1=v1, local=local)
        prepared = prepare_replay(**origin, cfg=cfg)
        assert prepared.preload_v2 and prepared.saved_mix_unit == "row"
        assert prepared.steps == 3 and prepared.packed_trace is None
        assert prepared.streams[0].repeat is prepared.streams[0].proportion is None
        assert cfg.streams[0].repeat == 1.5 and not cfg.preload_v2
        # Neither resume supplies a migration flag. The paired markers
        # and RNG state must come from the sealed native checkpoint.
        recipe = replace(cfg, streams=prepared.streams)
        dst = tmp_path / "replay"
        run = fixture._trainer(stack, dst, prepared, local=local)
        selector = random.Random(cfg.seed)
        observed = []
        for step, reference in enumerate(updates, 1):
            actual = _named_step(run)
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            assert actual["grad"].abs().sum() > 0 and actual["delta"].abs().sum() > 0
            for slot in range(2 // local):
                for epoch, ((index, start, stop),) in actual[f"spans_{slot}"]:
                    assert (start, stop) == (0, 897)
                    observed.append((epoch, index))
            for _ in range(2 // local):
                selector.choices([0], weights=[1.0], k=local)
            saved = run.dataloader.state_dict()
            cursor = json.loads(saved["data_plan"])
            state = cursor["planner"]["state"]
            assert cursor["preload_v2"] is cursor["planner"]["preload_v2"] is True
            assert state["draw"] == 2 * step and state["positions"] == {"sole": [2 * step, 0]}
            assert state["rng"] == json.loads(json.dumps(selector.getstate()))
            if step == len(updates):
                break
            assert run.transaction.save(step)
            next_digest = grain.peek(run)
            if step == 1:
                fixture._archive(dst, run, recipe, "streaming")
                probe = fixture._fresh(stack, prepared, local)
                result = verify_migration(
                    **origin, grain_attempt=dst, grain_checkpoint=dst / "checkpoints/step-1", loader=probe
                )
                assert probe.index == probe.drawn == 0 and result.next_digest == next_digest
            run = fixture._trainer(stack, dst, recipe, attempt=step + 1, local=local)
            assert run.dataloader.state_dict() == saved and run.dataloader.preload_v2
            assert grain.peek(run) == next_digest
        expected = []
        for epoch in range(2):
            order = list(range(3))
            random.Random(cfg.seed + 10007 * epoch).shuffle(order)
            expected.extend((epoch, index) for index in order)
        assert observed == expected and run.dataloader.prepare_step() is None
        assert checkpoint_sha256(origin["source_checkpoint"]) == origin["control"].checkpoint_sha256


def test_single_shuffle_requires_the_whole_horizon_and_original_role(tmp_path):
    with ExitStack() as stack:
        origin, cfg, _, prefix = _control(stack, tmp_path, v1=False, local=1)
        control = origin["control"]
        with pytest.raises(MigrationError, match="through update 3"):
            prepare_replay(**(origin | {"control": replace(control, trace_sha256=prefix)}), cfg=cfg)
        for changes in (
            dict(seed=cfg.seed + 1),
            dict(shuffle=False),
            dict(preload_v2=True),
            dict(saved_mix_unit="row"),
            dict(mix_unit="input_tokens"),
            dict(steps=2),
        ):
            with pytest.raises(MigrationError):
                prepare_replay(**origin, cfg=replace(cfg, **changes))
        for changes in (dict(world_size=2), dict(sampler_version=4), dict(excluded_records=1)):
            with pytest.raises(MigrationError):
                prepare_replay(**(origin | {"control": replace(control, **changes)}), cfg=cfg)


@pytest.mark.parametrize("v1", [True, False])
def test_single_shuffle_inside_one_pool_preserves_the_existing_trace_format(tmp_path, v1):
    with ExitStack() as stack:
        options, _, expected, cfg = fixture._pair(stack, tmp_path, v1=v1, v2=not v1, shuffle=True)
        proof = verify_migration(**options)
        resumed = fixture._trainer(stack, options["grain_attempt"], cfg, attempt=2)
        assert grain.peek(resumed) == proof.next_digest
        torch.testing.assert_close(fixture._advance(resumed), expected, atol=0, rtol=0)
        if v1:
            unknown = replace(proof.control, engine_sha256=None)
            with pytest.raises(MigrationError, match="engine source unknown"):
                verify_migration(**(options | {"control": unknown}))


def test_single_shuffle_needs_the_paired_replay_and_unfiltered_pool(tmp_path):
    source = stream(tmp_path, ["abc", "abc", "abcd"], pack_strategy="no_pack")
    options = dict(steps=1, preload_v2=True, shuffle=True, saved_mix_unit="row")
    for change in (dict(saved_mix_unit=None), dict(shuffle=False)):
        with pytest.raises(ValueError, match="preload_v2"):
            plan([source], 2, 2, **(options | change))
    proportional = replace(source, config=source.config.model_copy(update={"proportion": 1.0}))
    with pytest.raises(ValueError, match="preload_v2"):
        plan([proportional], 2, 2, **options)
    planner = plan([source], 2, 2, **options)
    with pytest.raises(ValueError, match="unfiltered full-width"):
        planner.validate_preload_shuffle()
