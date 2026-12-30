import copy
from types import SimpleNamespace as NS

import pytest
import torch
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

from tests.grain_train_support import recipe
from titaninfra.config import BlockMetricsConfig
from titaninfra.data.block_metrics import BlockWindow
from titaninfra.data.loss import WeightedCELoss


def test_chunk_budget():
    assert recipe(chunked_loss=True, loss_num_chunks=8).chunked_loss
    assert recipe(chunked_loss=True, seq_len=897, local_batch_size=2, loss_num_chunks=2).chunked_loss
    with pytest.raises(ValueError, match="divisible"):
        recipe(chunked_loss=True, loss_num_chunks=3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("case", ["binary", "fractional", "zero_valid_weight", "all_ignored"])
def test_native_and_weighted_ce_reductions(device, dtype, case):
    """Compare the native sum and the per-token reduction on the same logits."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires one CUDA device")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16 support")

    labels = torch.tensor([-100, 2, 4, 1, -100, 9, 0, -100], device=device)
    if case == "all_ignored":
        labels.fill_(-100)
    valid = labels.ne(-100)
    weights = valid.float()
    if case == "fractional":
        weights[1], weights[2] = 0.25, 2.0
    elif case == "zero_valid_weight":
        # The values are binary, but the mask differs from the label mask.
        weights[1] = 0.0
    original = labels.clone(), weights.clone()
    logits = torch.randn(len(labels), 17, generator=torch.Generator().manual_seed(73))
    logits = logits.to(device=device, dtype=dtype).requires_grad_()
    # Other ranks or microbatches contribute valid labels even when this one is empty.
    denominator = torch.tensor(19, device=device)
    native = CrossEntropyLoss.Config().build()
    plain, _ = native(logits, labels, denominator)
    (d_plain,) = torch.autograd.grad(plain, logits)
    window = BlockWindow(BlockMetricsConfig(enabled=True))
    with window.capture():
        scaled, _ = WeightedCELoss(native)(
            logits, labels, denominator, loss_weights=weights, block_type_ids=valid.to(torch.uint8)
        )
    (d_scaled,) = torch.autograd.grad(scaled, logits)

    assert torch.equal(labels, original[0]) and torch.equal(weights, original[1])
    ce = -logits.detach().float().log_softmax(-1).gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    ce.masked_fill_(~valid, 0)
    torch.testing.assert_close(plain, ce.sum() / denominator)
    torch.testing.assert_close(scaled, (ce * weights).sum() / denominator)
    # Powers of two make the expected row scaling exact even after a BF16 cast.
    torch.testing.assert_close(d_scaled, d_plain * weights[:, None].to(dtype), atol=0, rtol=0)
    assert not d_plain[~valid].any() and not d_scaled[~valid].any()
    if case in ("binary", "all_ignored"):
        torch.testing.assert_close(plain, scaled)
        assert torch.equal(d_plain, d_scaled)
    else:
        assert not torch.equal(d_plain, d_scaled)

    measured = window.flush()
    active = valid & weights.gt(0)
    count = int(active.sum())
    assert measured["tokens_block/text"] == count
    if count:
        assert measured["loss_block/text"] == pytest.approx(float(ce[active].mean()), rel=1e-6)
        assert measured["loss_contribution/text"] == pytest.approx(float((ce * weights).sum()) / count, rel=1e-6)
    else:
        assert "loss_block/text" not in measured


@pytest.mark.parametrize("chunks", [1, 2, 8])
@pytest.mark.parametrize("train_weighted,eval_weighted", [(False, False), (True, False), (False, True), (True, True)])
def test_native_chunks(chunks, train_weighted, eval_weighted):
    from titaninfra.engine._pretrain_helpers import _build_loss_config
    from titaninfra.engine.pretrain import _wire_grain_loss

    train = recipe(chunked_loss=True, loss_num_chunks=chunks)
    wrapper = _build_loss_config(train, ChunkedLossWrapper, CrossEntropyLoss).build()
    torch.manual_seed(37)
    head = torch.nn.Linear(4, 7, bias=False)
    reference = copy.deepcopy(head)
    wrapper.set_lm_head(head)
    trainer = NS(engine=NS(loss_fn=wrapper), validator=NS())
    for _ in range(2):
        _wire_grain_loss(trainer, train_weighted, eval_weighted)
    assert trainer.engine.loss_fn is trainer.validator.loss_fn is wrapper
    if train_weighted or eval_weighted:
        assert isinstance(wrapper.loss_fn, WeightedCELoss) and not isinstance(wrapper.loss_fn._inner, WeightedCELoss)
    x = torch.randn(16, 4, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    labels = torch.tensor([-100] * 8 + [1, 2, 3, 4, 5, -100, 0, 1])
    weights = torch.tensor([0.0] * 8 + [1.0, 0.25, 2.0, 1.0, 0.5, 0.0, 1.0, 1.0])
    ids = torch.where(labels == -100, 0, 1).to(torch.uint8)
    denominator = torch.tensor(19)
    ce = torch.nn.functional.cross_entropy(reference(y), labels, reduction="none")
    expected = (ce * weights if train_weighted else ce).sum() / denominator
    expected.backward()

    def kwargs(enabled):
        return dict(loss_weights=weights, block_type_ids=ids) if enabled else {}

    window = BlockWindow(BlockMetricsConfig(enabled=True))
    with window.capture():
        loss, _ = wrapper(x, labels, denominator, **kwargs(train_weighted))
    loss.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(head.weight.grad, reference.weight.grad)
    torch.testing.assert_close(x.grad, y.grad)
    if train_weighted:
        stats = window.flush()
        assert stats["tokens_block/text"] == 7
        assert stats["loss_block/text"] == pytest.approx(ce.detach().sum().item() / 7)
    with torch.no_grad(), window.capture():
        total, _ = trainer.validator.loss_fn(x.detach(), labels, **kwargs(eval_weighted))
        torch.testing.assert_close(total, (ce * weights if eval_weighted else ce).sum())
    if eval_weighted:
        assert window.flush("eval_")["eval_tokens_block/text"] == 7
    dummy = torch.randn_like(x, requires_grad=True)
    head.zero_grad()
    zero, _ = wrapper(dummy, torch.full_like(labels, -100), denominator, **kwargs(train_weighted))
    zero.backward()
    assert zero.item() == 0 and not dummy.grad.any() and not head.weight.grad.any()
