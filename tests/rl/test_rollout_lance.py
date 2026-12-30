"""CPU tests for opt-in Lance capture and replay without an environment."""

import hashlib
import json
import shutil
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from pydantic import ValidationError

from titaninfra.config import RLDiagnosticsConfig
from titaninfra.diagnostics.precision import compare_values
from titaninfra.rl.diagnostics.lance import RolloutLanceWriter, read_rollout_lance
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn


def _writer(root, capacity=2):
    return RolloutLanceWriter(
        root, capacity, run_id="run-g", attempt=1, artifact_revision="model-r1", processor_revision="processor-r2"
    )


def _submit(writer, step, group):
    writer.submit(
        step,
        (group,),
        admitted=(group,),
        drawn_groups=2,
        committed=True,
        optimizer_updated=True,
        committed_version=4,
        rank_by_group={group.group_id: 1},
        index_by_group={group.group_id: 0},
        rejections=(tuple(None if i in group.candidate_indices else "length" for i in range(len(group.rollouts))),),
    )


def _text():
    c = Completion(
        (9, 8),
        (-0.5, -0.1),
        "stop",
        3,
        {"role": "assistant", "content": "yes", "weight": 0.5, "authorization": "private-key"},
        "req",
        stop_reason=8,
        sampling_seed=19,
        weight_version_spans=((0, 2, 3),),
    )
    t = Turn(c, (1, 2), token_scales=(0, 1), message_mask_json='{"history_scope":"last_assistant"}')
    good = Rollout("a", 3, RolloutStatus.COMPLETED, (t,), RubricOutput(0, {"private": "private-key"}))
    cut = replace(
        good,
        turns=(replace(t, completion=replace(c, request_id="cut", finish_reason="length", stop_reason=None)),),
        reward=None,
    )
    other = replace(good, turns=(replace(t, completion=replace(c, request_id="other")),), reward=RubricOutput(1))
    return RolloutGroup("group", "a", (good, cut, other), (-1.0, None, 1.0))


def test_lance_config_opt_in():
    cfg = RLDiagnosticsConfig()
    assert not cfg.rollout_lance and not cfg.needs_rollout_groups
    assert not any("lance" in key for key in cfg.model_dump())
    enabled = cfg.model_copy(update={"rollout_lance": True, "rollout_lance_queue_size": 3})
    assert enabled.needs_rollout_groups and RLDiagnosticsConfig.model_validate(enabled.model_dump()) == enabled
    for bad in (0, True, -1):
        with pytest.raises(ValidationError):
            cfg.model_copy(update={"rollout_lance_queue_size": bad})


def test_lance_text_masks_zero_turns_and_restart(tmp_path):
    group = _text()
    writer = _writer(tmp_path)
    _submit(writer, 1, group)
    with pytest.raises(ValueError, match="duplicate"):
        _submit(writer, 1, group)
    with pytest.raises(ValueError, match="pending"):
        read_rollout_lance(tmp_path)
    writer.close()
    assert writer.counts["bytes"] > 0 and writer.counts["lost_steps"] == []
    zero = RolloutGroup("failed", "a", (Rollout("a", 3, RolloutStatus.ERROR_INFRA, ()),))
    writer = _writer(tmp_path)
    writer.submit(
        2,
        (zero,),
        drawn_groups=1,
        admitted=None,
        rejections=(("all_infra_failure",),),
        committed=False,
        optimizer_updated=False,
        committed_version=4,
    )
    writer.close()
    first, last = read_rollout_lance(tmp_path, expected_steps=[1, 2])
    assert first.drawn_groups == 2 and len(first.groups) == 1 and first.committed
    assert first.groups[0].candidate_indices == (0, 2)
    assert first.rejections == ((None, "length", None),)
    assert first.groups[0].rollouts[0].reward.reward == 0
    assert first.groups[0].rollouts[1].is_truncated
    assert first.rank_loss_tokens == {1: 2}
    left, right = first.training_samples
    assert left.loss_mask.tolist() == [False, False, False, True]
    assert right.loss_weight.tolist() == [0, 0, 0, 0.5]
    assert last.admitted is None and last.training_samples == () and last.rank_loss_tokens is None
    assert last.groups == (zero,) and not last.committed and last.committed_version == 4
    assert all(b"private-key" not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    with pytest.raises(ValueError, match="unexpected"):
        read_rollout_lance(tmp_path, expected_steps=[1, 2, 3])
    writer = _writer(tmp_path)
    _submit(writer, 2, group)
    writer.close()
    with pytest.raises(ValueError, match="duplicate"):
        read_rollout_lance(tmp_path)


@pytest.mark.asyncio
async def test_lance_multimodal_harness(tmp_path):
    from tests.rl.multimodal_harness_fixture import make_harness_case

    case = await make_harness_case(tmp_path)
    repeated = await make_harness_case(tmp_path / "repeated", repeat_left=True)
    writer = _writer(tmp_path)
    _submit(writer, 1, case.group)
    _submit(writer, 2, repeated.group)
    writer.close()
    shutil.rmtree(case.source_dir)
    shutil.rmtree(repeated.source_dir)
    draw, again = read_rollout_lance(tmp_path)
    assert again.admitted == (repeated.group,)
    assert [r.reward.reward for r in draw.groups[0].rollouts] == [1.0, 0.5]
    assert [r.reward.reward for r in again.groups[0].rollouts] == [0.5, 1.0]
    assert draw.admitted[0].advantages == (1.0, -1.0)
    assert again.admitted[0].advantages == (-1.0, 1.0)
    for original, replay in zip(draw.groups[0].rollouts, again.groups[0].rollouts, strict=True):
        previous, current = original.turns[-1], replay.turns[-1]
        assert previous.prompt_token_ids == current.prompt_token_ids
        assert previous.completion.token_ids == current.completion.token_ids
        assert previous.images[-1].digest != current.images[-1].digest
        assert replay.environment_score.observation_sha256 == current.images[-1].digest
        assert replay.environment_score.score == replay.reward.reward
    assert again.training_samples[0].images[0].data == again.training_samples[0].images[1].data
    assert len(again.training_samples[0].image_placeholders) == 2
    assert draw.admitted == (case.group,)
    assert draw.identity == {
        "run_id": "run-g",
        "attempt": 1,
        "artifact_revision": "model-r1",
        "processor_revision": "processor-r2",
    }
    count = sum(int(s.loss_mask.sum()) for s in case.samples)
    assert draw.rank_loss_tokens == {1: count} and count > 0
    for original, rebuilt in zip(case.samples, draw.training_samples, strict=True):
        np.testing.assert_array_equal(original.loss_mask, rebuilt.loss_mask)
        np.testing.assert_array_equal(original.token_ids, rebuilt.token_ids)
        for a, b in ((original.logprobs, rebuilt.logprobs), (original.advantage, rebuilt.advantage)):
            stats = compare_values(a, b, atol=0.0)
            assert stats.count == len(a) and stats.different == 0
        assert rebuilt.rollout_id == original.rollout_id
        assert rebuilt.image_placeholders == original.image_placeholders
        assert len(rebuilt.images) == 2
        for x, y in zip(original.images, rebuilt.images, strict=True):
            assert (x.data, x.hash_value, x.grid_thw) == (y.data, y.hash_value, y.grid_thw)
    media = list((writer.directory / "media").glob("*.png"))
    assert len(media) == len({i.hash_value for sample in case.samples for i in sample.images})
    media[0].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt media"):
        read_rollout_lance(tmp_path)
    media[0].unlink()
    with pytest.raises(ValueError, match="missing media"):
        read_rollout_lance(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["image", "digest", "score", "score_and_event"])
async def test_lance_rejects_replaced_tool_image_with_original_score(tmp_path, monkeypatch, damage):
    from tests.rl.multimodal_harness_fixture import make_harness_case
    from titaninfra.rl.diagnostics import lance

    case = await make_harness_case(tmp_path)
    writer = _writer(tmp_path)
    _submit(writer, 1, case.group)
    writer.close()
    shutil.rmtree(case.source_dir)
    restore = lance.restore

    def swap_after_file_verification(rows, meta, media):
        # Both PNGs exist and have the same grid. The first sibling keeps its original score.
        first, tool = rows[1]["image_sha256"]
        assert first != tool
        if damage == "image":
            rows[1]["image_sha256"] = [first, first]
        else:
            for row in rows[:2]:
                if damage == "digest":
                    row["environment_score"].pop("observation_sha256")
                else:
                    row.pop("environment_score")
                    if damage == "score_and_event":
                        row["tool_events"] = None
        return restore(rows, meta, media)

    monkeypatch.setattr(lance, "restore", swap_after_file_verification)
    with pytest.raises(ValueError, match="inconsistent Lance" if damage == "score_and_event" else "observation"):
        read_rollout_lance(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_rows", [False, True])
async def test_lance_v1_image_compatibility_and_downgrade(tmp_path, monkeypatch, legacy_rows):
    from tests.rl.multimodal_harness_fixture import make_harness_case
    from titaninfra.rl.diagnostics import lance

    case = await make_harness_case(tmp_path)
    flatten = lance._flatten

    def v1_row(identity, draw, record, names):
        record = {**record, "environment_score": dict(record["environment_score"])}
        record.pop("schema_version")
        record.pop("observation_bound")
        record["environment_score"].pop("observation_sha256")
        return flatten(identity, draw, record, names)

    if legacy_rows:
        monkeypatch.setattr(lance, "_flatten", v1_row)
    writer = _writer(tmp_path)
    _submit(writer, 1, case.group)
    writer.close()
    index = tmp_path / writer.counts["delivery"]
    report = json.loads(index.read_bytes())

    def reseal():
        report.pop("sha256")
        report["sha256"] = hashlib.sha256(lance._json(report).encode()).hexdigest()
        index.write_text(lance._json(report))

    assert report["versions"]["schema"] == "titaninfra.rl.linear.v2"
    if not legacy_rows:
        assert read_rollout_lance(tmp_path)[0].schema_version == 2
    report["versions"]["schema"] = "titaninfra.rl.linear.v1"
    reseal()
    with pytest.raises(ValueError, match="schema"):
        read_rollout_lance(tmp_path)
    report["parts"][0]["draw"].pop("columns")
    reseal()
    if not legacy_rows:
        with pytest.raises(ValueError, match="inconsistent Lance"):
            read_rollout_lance(tmp_path)
        return
    (draw,) = read_rollout_lance(tmp_path)
    assert draw.schema_version == 1 and draw.columns is None
    assert draw.groups[0].rollouts[0].environment_score.observation_sha256 is None
    assert draw.rank_loss_tokens == {1: sum(int(s.loss_mask.sum()) for s in case.samples)}
    report["versions"]["pyarrow"] = "wrong"
    reseal()
    with pytest.raises(ValueError, match="revision"):
        read_rollout_lance(tmp_path)


@pytest.mark.asyncio
async def test_lance_v2_requires_binding_only_after_scored_image_tool(tmp_path):
    from tests.rl.multimodal_harness_fixture import make_harness_case
    from titaninfra.rl.diagnostics.lance_records import _public

    case = await make_harness_case(tmp_path)
    original = case.group.rollouts[0]
    zero = replace(original, status=RolloutStatus.ERROR_PARSE, reward=RubricOutput(0.0))
    zero = replace(zero, environment_score=replace(original.environment_score, score=0.0))
    assert _public(zero, require_binding=True).reward.reward == 0
    missing = replace(zero, environment_score=replace(zero.environment_score, observation_sha256=None))
    with pytest.raises(ValueError, match="observation"):
        _public(missing, require_binding=True)
    assert _public(replace(missing, tool_events=None), require_binding=True).reward.reward == 0
    first, last = original.turns
    cut = replace(last, completion=replace(last.completion, finish_reason="length", stop_reason=None))
    truncated = replace(original, turns=(first, cut), reward=None, environment_score=None)
    assert _public(truncated, require_binding=True).is_truncated


@pytest.mark.parametrize("damage", ["manifest", "part", "abort", "failed"])
def test_lance_incomplete(tmp_path, damage):
    writer = _writer(tmp_path)
    group = _text()
    if damage == "failed":
        _submit(writer, 1, replace(group, advantages=None))
        with pytest.raises(RuntimeError, match="lance failed"):
            writer.close()
        assert writer.counts["lost_steps"] == [1]
    else:
        _submit(writer, 1, group)
        writer.close(aborted=damage == "abort")
    index = tmp_path / writer.counts["delivery"]
    doc = json.loads(index.read_bytes())
    if damage == "manifest":
        doc["identity"]["attempt"] += 1
        index.write_text(json.dumps(doc))
    if damage == "part":
        part = doc["parts"][0]
        (writer.directory / part["path"] / next(iter(part["files"]))).unlink()
    with pytest.raises(ValueError):
        read_rollout_lance(tmp_path)


def test_lance_bounded_queue(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    writer = _writer(tmp_path, capacity=1)
    write = writer._write

    def blocked(step, draw):
        entered.set()
        assert release.wait(30)
        return write(step, draw)

    monkeypatch.setattr(writer, "_write", blocked)
    try:
        _submit(writer, 1, _text())
        assert entered.wait(30)
        _submit(writer, 2, _text())
        _submit(writer, 3, _text())
    finally:
        release.set()
        writer.close()
    assert writer.counts["lost_steps"] == [3] and writer.counts["peak_depth"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        read_rollout_lance(tmp_path)
