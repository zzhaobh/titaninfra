"""CPU fixed actions and a synthetic commit marker, with real vision packing, GRPO and Lance."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.rl.multimodal_harness_fixture import VERSION, classify, make_harness_case
from tests.rl.test_rollout_lance import _writer
from tests.rl.test_trainer_service import _algorithm
from titaninfra.rl.diagnostics.lance import read_rollout_lance
from titaninfra.rl.diagnostics.lance_records import capture_column, encode_rows
from titaninfra.rl.gym.image_harness import ImageToolEnv, _GridTool
from titaninfra.rl.services.trainer import _build_training_sample_group, _default_batcher_factory, _default_loss_config
from titaninfra.rl.vision import MEDIA_PAD


class _GridPatches:
    """Keep each pixel of the two 224px fixture grids without downloading a processor."""

    def preprocess(self, images, *, return_tensors):
        assert return_tensors == "pt" and len(images) == 2
        pixels = torch.from_numpy(np.stack([np.asarray(image) for image in images])).float()
        patches = pixels.reshape(2, 16, 14, 16, 14, 3).permute(0, 1, 3, 5, 2, 4)
        return {"pixel_values": patches.reshape(-1, 3, 14, 14), "image_grid_hws": torch.tensor([[16, 16]] * 2)}


def _pack(group, algorithm, indices):
    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=2048,
        max_context_length=2048,
        num_prompts_per_train_step=1,
        dp_degree=2,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="",
        image_inputs=True,
        image_family="kimi_vl",
        max_num_documents=1,
    )
    batcher.image_processor = _GridPatches()
    batcher.record_lance = True
    converted = _build_training_sample_group(group, algorithm, indices[group.group_id])
    batch, _ = batcher.add_training_samples(training_sample_group=converted)
    ((row,),) = batch.microbatch_groups
    assert len(row) == 2
    columns = tuple(
        capture_column(rank, 2, indices, [[leaf]], batch.global_loss_token_counts) for rank, leaf in enumerate(row)
    )
    return row, columns


def _objective(algorithm, leaf, total):
    # Use the real action IDs, including the stop token. Only materialize vocabulary
    # rows for actions, with a differentiable logit matching each behavior score.
    vocab = 163840
    policy = _default_loss_config(algorithm, global_vocab_size=vocab)
    objective = getattr(policy, "loss_fn", policy).build()
    active = leaf.loss_mask
    labels = leaf.labels[active].long()
    scores = leaf.generator_logprobs[active].float()
    targets = ((vocab - 1) / torch.expm1(-scores)).log().requires_grad_()
    logits = torch.zeros((len(labels), vocab)).scatter(1, labels[:, None], targets[:, None])
    loss, _ = objective(
        logits,
        labels,
        global_loss_token_counts=torch.tensor([total]),
        generator_logprobs=scores,
        temperature=leaf.temperature[active],
        advantages=leaf.advantages[active],
        loss_mask=active[active],
        loss_weight=None if leaf.loss_weight is None else leaf.loss_weight[active],
    )
    (gradient,) = torch.autograd.grad(loss, targets)
    assert torch.isfinite(gradient).all() and (gradient * leaf.advantages[active] < 0).all()
    return loss.detach(), gradient


@pytest.mark.asyncio
async def test_image_tools_reproduce_grpo_columns_and_reject_shifted_mask(tmp_path, monkeypatch):
    case = await make_harness_case(tmp_path)
    algorithm = _algorithm(group_size=2, num_prompts_per_step=1)
    indices = {case.group.group_id: 17}
    row, columns = _pack(case.group, algorithm, indices)
    total = sum(len(t.completion.token_ids) for r in case.group.rollouts for t in r.turns)
    assert {c["global_tokens"] for c in columns} == {total}
    assert sorted(c["documents"][0][1] for c in columns) == [0, 1]
    before = [_objective(algorithm, leaf, total) for leaf in row]
    writer = _writer(tmp_path)
    writer.submit(
        1,
        (replace(case.group, advantages=None),),
        admitted=(case.group,),
        drawn_groups=1,
        committed=True,
        optimizer_updated=True,
        committed_version=VERSION + 1,
        index_by_group=indices,
        columns=columns,
        rejections=((None, None),),
    )
    writer.close()
    shutil.rmtree(case.source_dir)

    def offline(*args, **kwargs):
        pytest.fail("offline replay must not call tools or private scoring")

    monkeypatch.setattr(_GridTool, "invoke", offline)
    monkeypatch.setattr(ImageToolEnv, "score_session", offline)
    (draw,) = read_rollout_lance(tmp_path, expected_steps=[1])
    assert draw.admitted == classify(draw.groups[0]).admitted == (case.group,)
    assert draw.columns == columns and draw.rank_loss_tokens == {c["rank"]: c["tokens"] for c in columns}
    restored, receipts = _pack(draw.admitted[0], algorithm, draw.index_by_group)
    assert receipts == columns
    for original, replay, expected in zip(row, restored, before, strict=True):
        for key in ("pixel_values", "grid_thw"):
            assert torch.equal(original.model_kwargs[key], replay.model_kwargs[key])
        for key in ("labels", "loss_mask", "advantages", "generator_logprobs"):
            torch.testing.assert_close(getattr(original, key), getattr(replay, key), rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(_objective(algorithm, replay, total), expected, atol=0, rtol=0)

    # A misplaced action on an image placeholder preserves both denominators.
    leaf = restored[0]
    mask = leaf.loss_mask.clone()
    mask[mask.nonzero()[0]] = False
    mask[(leaf.labels == MEDIA_PAD).nonzero()[0]] = True
    assert int(mask.sum()) == receipts[0]["tokens"]
    forged = capture_column(0, 2, indices, [[replace(leaf, loss_mask=mask)]], torch.tensor([total]))
    with pytest.raises(ValueError, match="packed slot or mask mismatch"):
        encode_rows(replace(draw, columns=(forged, receipts[1])), writer.media, writing=False)
