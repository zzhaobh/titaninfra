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
