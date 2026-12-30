"""CPU evidence for T25.I, below the still-closed Kimi image stream gate.

Fixed actions exercise the native controller, renderer, batcher, objective
and trainer accumulation. A scalar head replaces the VLM. The CPU image
processor only patchifies solid RGB inputs. Publication observes the
controller call, without starting a GPU worker or sending weights.
"""

import asyncio
import base64
import io
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from examples.rl.kimi_geometry3k import build_config
from tests.rl.test_pipelined_controller import _services
from tests.rl.test_stream_trainer import _Engine
from tests.rl.test_vlm_rl import Tokenizer
from titaninfra.config import AsyncConfig, StreamTrainingConfig
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.scheduling.controller import RunState, SyncController
from titaninfra.rl.services.stream_training import StreamTrainingUpdate
from titaninfra.rl.services.trainer import RLTrainerService, TrainerStateError, _batcher_layout, _default_loss_config
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample, Turn
from titaninfra.rl.vision import MEDIA_PAD
from titaninfra.rl.vision_batcher import VisionBatcher

# Two matching grids with different pixels, then two opposite aspect ratios.
_IMAGES = (((28, 28), 17), ((28, 28), 73), ((56, 28), 113), ((28, 56), 191))
_VOCAB = 64


class _Patches:
    def preprocess(self, images, *, return_tensors):
        assert return_tensors == "pt"
        grids = []
        patches = []
        for image in images:
            h, w = image.height // 14, image.width // 14
            grids.append((h, w))
            assert image.mode == "RGB" and image.getextrema()[0][0] == image.getextrema()[0][1]
            patches.append(torch.full((h * w, 3, 14, 14), float(image.getpixel((0, 0))[0])))
        return {"pixel_values": torch.cat(patches), "image_grid_hws": torch.tensor(grids)}


@pytest.fixture
def fixed(monkeypatch):
    monkeypatch.setattr(VisionBatcher, "image_processor", _Patches())
    config = build_config()
    assert config.generator.image_inputs and not config.algorithm.expert_replay.enabled
    assert config.max_num_documents is None and config.packed_trim_alignment is None
    samples, groups = [], []
    renderer = KimiVLRenderer(Tokenizer())
    for i, (size, red) in enumerate(_IMAGES):
        stream = io.BytesIO()
        Image.new("RGB", size, (red,) * 3).save(stream, "PNG")
        source = {"type": "base64", "data": base64.b64encode(stream.getvalue()).decode()}
        blocks = [{"type": "image", "source": source}, {"type": "text", "text": f"Find x in figure {i}."}]
        sample = Sample(f"geometry3k:train:{i}", ({"role": "user", "blocks": blocks},), {})
        samples.append(sample)
        prompt = renderer.render(sample.messages)
        replies = []
        for j in range(4):
            slot = 4 * i + j
            marker = 33 + slot
            cut = slot == 0
            length = config.rollout.max_response_tokens if cut else i + j + 1
            action = (marker,) * length
            completion = Completion(
                action,
                tuple(-math.log(_VOCAB) - 0.001 * (slot + k) for k in range(length)),
                "length" if cut else "stop",
                0,
                {"role": "assistant", "content": chr(marker) * length},
                f"r-{slot}",
            )
            turn = Turn(completion, prompt.token_ids, images=prompt.multimodal)
            status = RolloutStatus.TRUNCATED_MAX_LENGTH if cut else RolloutStatus.COMPLETED
            replies.append(Rollout(sample.sample_id, 0, status, (turn,), None if cut else RubricOutput(j % 2)))
        groups.append(RolloutGroup(f"g1-{i}", sample.sample_id, tuple(replies)))
    return config, samples, groups


def _oracle(config, groups):
    selection = SyncController(None, None, None, config.algorithm)._classify(groups)
    assert (selection.accepted, selection.excluded, selection.excluded_by_reason["length"]) == (15, 1, 1)
    assert selection.admitted[0].candidate_indices == (1, 2, 3)
    assert selection.admitted[0].advantages[0] is None
    expected = {}
    for i, group in enumerate(selection.admitted):
        for j in group.candidate_indices:
            (turn,) = group.rollouts[j].turns
            assert turn.completion.routed_experts is None
            # Population normalization over [1, 0, 1] after removing slot 0.
            advantage = ((1 if j % 2 else -2) / math.sqrt(2)) if i == 0 else (1 if j % 2 else -1)
            assert group.advantages[j] == pytest.approx(advantage)
            expected[33 + 4 * i + j] = (turn, advantage, _IMAGES[i])
    return selection.admitted, expected


def _reference(config, expected):
    # At the common initial parameter every class has logit zero. The head
    # differentiates odd classes with slope one and even classes with zero.
    # Check the unclipped objective directly from the original responses.
    terms, gradients = [], []
    for marker, (turn, advantage, _) in expected.items():
        for old in turn.completion.behavior_logprobs:
            ratio = math.exp(-math.log(_VOCAB) - old)
            assert abs(ratio - 1) < config.algorithm.clip_epsilon
            terms.append(-advantage * ratio)
            gradients.append(terms[-1] * (marker % 2 - 0.5) / config.rollout.temperature)
    assert len(terms) == 63
    return math.fsum(terms) / len(terms), math.fsum(gradients) / len(terms)


def _check_leaf(leaf, expected):
    """Identify siblings by fixed response tokens, independently of the pack order."""
    starts = ((leaf.positions == 0) & ~leaf.padding_mask).nonzero().flatten().tolist()
    kwargs = leaf.model_kwargs
    assert "routed_experts" not in kwargs
    if not starts:
        assert leaf.padding_mask.all() and not leaf.loss_mask.any()
        assert "pixel_values" not in kwargs and "grid_thw" not in kwargs
        return
    assert kwargs["special_tokens"]["image_id"] == MEDIA_PAD
    actual_mask = torch.zeros_like(leaf.loss_mask)
    grids, colors = [], []
    for start, stop in zip(starts, starts[1:] + [len(leaf.input)], strict=True):
        labels = leaf.labels[start:stop][leaf.loss_mask[start:stop]]
        turn, advantage, ((width, height), red) = expected.pop(labels[0].item())
        prompt = list(turn.prompt_token_ids)
        action = list(turn.completion.token_ids)
        first = start + len(prompt) - 1
        end = first + len(action)
        assert end <= stop and not leaf.padding_mask[start:end].any() and leaf.padding_mask[end:stop].all()
        assert leaf.input[start:end].tolist() == prompt + action[:-1]
        assert leaf.labels[start:end].tolist() == prompt[1:] + action
        assert leaf.positions[start:end].tolist() == list(range(end - start))
        actual_mask[first:end] = True
        assert leaf.generator_logprobs[first:end].tolist() == pytest.approx(turn.completion.behavior_logprobs)
        assert leaf.advantages[first:end].tolist() == pytest.approx([advantage] * len(action))
        h, w = height // 14, width // 14
        grids.append([1, h, w])
        colors.extend([red] * (h * w))
        offset = prompt.index(MEDIA_PAD)
        assert (leaf.input[start:end] == MEDIA_PAD).nonzero().flatten().tolist() == list(
            range(offset, offset + h * w // 4)
        )
    assert torch.equal(leaf.loss_mask, actual_mask)
    assert kwargs["grid_thw"].tolist() == grids
    assert kwargs["pixel_values"][:, 0].tolist() == colors


class _Probe(_Engine):
    def __init__(self, cfg, dp):
        super().__init__()
        self.parallelism_context.dp_size = dp
        policy = _default_loss_config(cfg.algorithm, global_vocab_size=_VOCAB)
        self.objective = getattr(policy, "loss_fn", policy).build()
        self.leaves = []
        self.backward = asyncio.Event()

    def forward_backward(self, *, global_loss_token_counts, **kwargs):
        self.begin_update(int(global_loss_token_counts))
        return self.accumulate(**kwargs)

    def accumulate(self, *, microbatch_groups, global_routing_token_counts):
        self.calls.append("backward")
        leaves = [leaf for group in microbatch_groups for leaf in group]
        self.leaves.extend(leaves)
        assert sum(int((~leaf.padding_mask).sum()) for leaf in leaves) == int(global_routing_token_counts)
        losses = []
        for leaf in leaves:
            # All sampled labels are ASCII 33..48. The compact probe needs
            # no vocabulary entries for masked prompt and padding labels.
            classes = torch.arange(_VOCAB).remainder(2).float()
            logits = ((self.parameter - 0.5) * classes).expand(len(leaf.labels), -1).contiguous()
            loss, _ = self.objective(
                logits,
                leaf.labels.masked_fill(~leaf.loss_mask, 0).long(),
                global_loss_token_counts=torch.tensor([self.denominator]),
                generator_logprobs=leaf.generator_logprobs,
                temperature=leaf.temperature,
                advantages=leaf.advantages,
                loss_mask=leaf.loss_mask,
            )
            losses.append(loss)
        total = torch.stack(losses).sum()
        total.backward()
        self.backward.set()
        return SimpleNamespace(loss=total.detach(), loss_metrics=[[{"loss/mean": total.detach()}]])

    def optim_step(self):
        self.before_clip = self.parameter.grad.item()
        return super().optim_step()


def _service(config, tmp_path, *, dp=1):
    service = RLTrainerService(config, str(tmp_path))
    service._engine = _Probe(config, dp)
    service._batcher_kwargs = dict(
        **_batcher_layout(config.model, config.train, service._engine),
        num_prompts_per_train_step=config.algorithm.num_prompts_per_step,
        max_num_documents=config.max_num_documents,
        image_inputs=True,
        image_family=config.renderer.family,
        temperature=config.rollout.temperature,
        pad_id=0,
        rdma_min_tensor_bytes=None,
        hf_assets_path=str(tmp_path),
    )
    service._batcher = service._batcher_factory(**service._batcher_kwargs)
    assert isinstance(service._batcher, VisionBatcher)
    service._initialized = True
    return service


async def _open(service, version):
    # Exercise only the internal accumulator. Public begin_stream and
    # RLConfig must still reject images until the complete route qualifies.
    service._check_stream_version(version)
    service._require_no_open_stream()
    width = service._config.train.seq_len
    service._engine.begin_update(width)
    service._stream_update = StreamTrainingUpdate(width)


async def _run(tmp_path, fixed, mode, *, abort=False, empty=False):
    config, samples, groups = fixed
    service = _service(config, tmp_path)
    engine = service._engine
    rpc = _services()
    trainer = rpc.trainer
    trainer.train_with_metrics = service.train_with_metrics
    trainer.begin_stream = lambda version: _open(service, version)
    trainer.accumulate_stream = service.accumulate_stream
    trainer.finalize_stream = service.finalize_stream
    trainer.abort_stream = service.abort_stream

    async def serial(batches, version):
        await _open(service, version)
        for batch in batches:
            await service.accumulate_stream(batch, version)
        return await service.finalize_stream(version)

    trainer.train_stream_with_metrics = serial
    release = asyncio.Event()

    async def replay(sample, group_id, group_size, version):
        assert version == 0 and group_size == 4 and service._version == 0
        if mode == "early" and not empty and sample == samples[-1]:
            await release.wait()
            if abort:
                raise RuntimeError("delayed image failed")
        group = groups[samples.index(sample)]
        assert group.group_id == group_id
        if empty:
            return replace(group, rollouts=tuple(replace(r, reward=RubricOutput(0)) for r in group.rollouts))
        return group

    rpc.rollout.run_group = replay
    stream = None if mode == "whole" else StreamTrainingConfig(dispatch=mode)
    controller = SyncController(
        rpc.rollout,
        trainer,
        rpc.generator,
        config.algorithm,
        stream_training=stream,
        max_concurrent_rollout_groups=len(samples),
    )
    task = asyncio.create_task(controller.run_step(samples))
    if mode == "early" and not empty:
        try:
            await asyncio.wait_for(engine.backward.wait(), timeout=10)
            assert not task.done() and engine.parameter.grad is not None and engine.optimizer_calls == 0
            assert service._version == 0 and not rpc.events and not trainer.saved_states
        finally:
            release.set()
    result = await task
    publications = [event for event in rpc.events if event[0] == "publish"]
    if abort:
        assert result.state is RunState.FAILED and "delayed image failed" in result.error
        assert engine.calls[-1] == "abort" and engine.parameter.grad is None
        assert not trainer.saved_states and not publications and engine.optimizer_calls == 0
        return
    assert result.state is RunState.COMMITTED, result.error
    (saved,) = trainer.saved_states
    assert saved["data_cursor"] == 4
    if empty:
        assert not result.optimizer_updated and result.committed_version == 0
        assert not engine.calls and not publications
        return
    assert (result.accepted, result.excluded, result.pending) == (15, 1, 0)
    assert result.committed_version == 1 and engine.optimizer_calls == 1 and publications == [("publish", 1)]
    metrics = result.training_metrics
    _, expected = _oracle(config, groups)
    assert metrics["batch/num_loss_tokens"] == sum(len(t.completion.token_ids) for t, _, _ in expected.values())
    loss, gradient = _reference(config, expected)
    assert metrics["loss"] == pytest.approx(loss, abs=1e-6)
    assert engine.before_clip == pytest.approx(gradient, abs=1e-6)
    assert not any(key.startswith("expert_replay/") for key in metrics)
    if stream:
        assert metrics["stream/num_dispatches"] == 4
        assert all(item["stream/behavior_versions"] == (0,) for item in metrics["stream/dispatches"])
    for leaf in engine.leaves:
        _check_leaf(leaf, expected)
    assert not expected
    assert abs(engine.before_clip) > 1e-4 and engine.parameter.item() != 0.5
    return metrics["loss"], engine.before_clip, engine.parameter.item() - 0.5


@pytest.mark.asyncio
async def test_whole_serial_and_early_image_gradients_and_policy_barrier(tmp_path, fixed):
    whole = await _run(tmp_path, fixed, "whole")
    for mode in ("serial", "early"):
        assert await _run(tmp_path, fixed, mode) == pytest.approx(whole, abs=1e-6)


@pytest.mark.asyncio
async def test_empty_draw_and_failed_late_group_never_publish(tmp_path, fixed):
    await _run(tmp_path, fixed, "early", empty=True)
    await _run(tmp_path, fixed, "early", abort=True)
    # A fresh controller and pristine probe can replay the original actions.
    await _run(tmp_path, fixed, "serial")


def test_partial_dispatch_preserves_empty_dp_columns(tmp_path, fixed):
    config, _, groups = fixed
    admitted, expected = _oracle(config, groups)
    service = _service(config, tmp_path, dp=4)
    batcher = service._batcher_for_group_count(1, fresh=True)
    batch, counts = service._pack_training_groups(batcher, admitted[:1])
    assert counts == {0: 2 + 3 + 4}
    assert int(batch.global_loss_token_counts) == 9
    leaves = []
    for rank in range(4):
        service._engine.parallelism_context.dp_rank = rank
        _, column = service._packed_rank_column(batch, 0, {})
        for group in column:
            for leaf in group:
                leaves.append(leaf)
                _check_leaf(leaf.preprocess_images(), expected)
    assert any(leaf.padding_mask.all() for leaf in leaves)
    assert sorted(expected) == list(range(37, 49))


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["digest", "grid", "stale"])
async def test_bad_dispatch_discards_prior_gradients(tmp_path, fixed, fault):
    config, _, groups = fixed
    (first, _, other, _), _ = _oracle(config, groups)
    service = _service(config, tmp_path)
    await _open(service, 0)
    await service.accumulate_stream((first,), 0)
    assert service._engine.parameter.grad is not None
    reply, *siblings = other.rollouts
    (turn,) = reply.turns
    (image,) = turn.images
    if fault == "stale":
        reply = replace(reply, policy_version=1)
        error = "mixed"
    else:
        if fault == "digest":
            image = replace(image, digest="f" * 64)
            error = "image digest mismatch"
        else:
            # Same placeholder count, a different visual grid.
            image = replace(image, grid_thw=(1, 4, 2))
            error = "processor grid differs"
        reply = replace(reply, turns=(replace(turn, images=(image,)),))
    with pytest.raises((ValueError, TrainerStateError), match=error):
        await service.accumulate_stream((replace(other, rollouts=(reply, *siblings)),), 0)
    assert service._stream_update is None and service._engine.parameter.grad is None
    assert service._version == service._engine.optimizer_calls == 0


@pytest.mark.asyncio
async def test_image_stream_and_global_delivery_still_require_qualification(tmp_path, fixed):
    config, _, _ = fixed
    service = _service(config, tmp_path)
    with pytest.raises(TrainerStateError, match="text"):
        await service.begin_stream(0)
    with pytest.raises(TrainerStateError, match="text"):
        service.packed_stream_options()
    assert not service._engine.calls
    for update in (
        {"stream_training": StreamTrainingConfig(dispatch="early")},
        {"stream_training": StreamTrainingConfig(), "environment": {"max_turns": 2}},
        {"schedule": AsyncConfig(group_mode=True, stale_policy="drop")},
    ):
        with pytest.raises(ValueError, match="stream_training|group_mode"):
            config.model_copy(update=update)
    with pytest.raises(ValueError, match="expert replay"):
        config.model_copy(update={"algorithm": {"expert_replay": {"enabled": True}}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault,reason",
    [
        ("single_swap", "source image"),
        ("all_swap", "source image"),
        ("mutate_input", "source image"),
        ("missing", "source image"),
        ("text_source", "without source images"),
        ("extra_turn", "single turn"),
        ("prompt", "sibling prompt"),
        ("placeholders", "image placeholders"),
        ("routes", "routed experts"),
    ],
)
async def test_bad_image_group_aborts_before_its_backward(tmp_path, fixed, fault, reason):
    import numpy as np

    from titaninfra.rl.expert_replay import RoutedExpertsArtifact

    cfg, samples, groups = fixed
    first, second = groups[:2]
    if fault == "text_source":
        samples[1] = replace(samples[1], messages=({"role": "user", "content": "Find x."},))
    stolen = first.rollouts[1].turns[0].images
    original = second.rollouts[0].turns[0].images
    assert stolen[0].grid_thw == original[0].grid_thw and stolen[0].digest != original[0].digest
    service = _service(cfg, tmp_path)
    engine = service._engine
    rpc = _services()
    rpc.trainer.begin_stream = lambda version: _open(service, version)
    rpc.trainer.accumulate_stream = service.accumulate_stream
    rpc.trainer.abort_stream = service.abort_stream

    async def replay(sample, group_id, group_size, version):
        group = groups[samples.index(sample)]
        if group is not second:
            return group
        # The first dispatch has already contributed real gradients. The
        # second group must be checked against the original source before
        # it is offered, even if every sibling agrees on a foreign image.
        await engine.backward.wait()
        if fault == "text_source":
            return group
        if fault == "mutate_input":
            sample.messages[0]["blocks"][0] = samples[0].messages[0]["blocks"][0]
        replies = list(group.rollouts)
        for index in range(group_size if fault in {"all_swap", "mutate_input"} else 1):
            (turn,) = replies[index].turns
            if fault == "routes":
                rows = len(turn.prompt_token_ids) + len(turn.completion.token_ids) - 1
                ids = np.tile(np.arange(6, dtype=np.uint8), (rows, 27, 1))
                stream = io.BytesIO()
                np.save(stream, ids, allow_pickle=False)
                routes = RoutedExpertsArtifact(stream.getvalue(), ids.shape, "uint8")
                turn = replace(turn, completion=replace(turn.completion, routed_experts=routes))
            elif fault == "prompt":
                turn = replace(turn, prompt_token_ids=(1000, *turn.prompt_token_ids[1:]))
            elif fault == "placeholders":
                turn = replace(turn, prompt_token_ids=tuple(t for t in turn.prompt_token_ids if t != MEDIA_PAD))
            elif fault == "extra_turn":
                extra = replace(turn, completion=replace(turn.completion, request_id="extra"))
                replies[index] = replace(replies[index], turns=(turn, extra))
                continue
            else:
                turn = replace(turn, images=() if fault == "missing" else stolen)
            replies[index] = replace(replies[index], turns=(turn,))
        return replace(group, rollouts=tuple(replies))

    rpc.rollout.run_group = replay
    controller = SyncController(
        rpc.rollout, rpc.trainer, rpc.generator, cfg.algorithm, stream_training=StreamTrainingConfig(dispatch="early")
    )
    with pytest.raises(ValueError, match=reason):
        await asyncio.wait_for(controller.run_step(samples), timeout=10)
    assert engine.calls == ["begin", "backward", "abort"] and engine.parameter.grad is None
    assert service._version == engine.optimizer_calls == 0
    assert not rpc.trainer.saved_states and not any(e[0] == "publish" for e in rpc.events)


@pytest.mark.asyncio
async def test_saved_image_stream_needs_source_prompts(fixed):
    cfg, _, groups = fixed
    rpc = _services()
    replay = SyncController(
        rpc.rollout, rpc.trainer, rpc.generator, cfg.algorithm, stream_training=StreamTrainingConfig()
    )
    with pytest.raises(ValueError, match="source samples"):
        await replay.commit_saved_groups(groups)
    assert not rpc.events and not rpc.trainer.saved_states
    # Whole-batch historical playback retains the previous contract.
    whole = SyncController(rpc.rollout, rpc.trainer, rpc.generator, cfg.algorithm)
    result = await whole.commit_saved_groups(groups)
    assert result.state is RunState.COMMITTED and len(rpc.trainer.received_groups) == 1
    assert all(
        received.rollouts is source.rollouts
        for received, source in zip(rpc.trainer.received_groups[0], groups, strict=True)
    )
