"""Single-process NTP reference for selecting supervised rows before the LM head."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

from titaninfra.config.diagnostics import BlockMetricsConfig
from titaninfra.data.block_metrics import BlockWindow
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine.pretrain import _wire_grain_loss
from titaninfra.models.inkling2_loop.model import Inkling2LMHead

_IGNORE = -100
_SOFTCAP = 30.0
_VOCAB = 19
_WIDTH = 7
_CHUNKS = 4


def _selective_loss(head, hidden, labels, denominator, loss_kwargs):
    """Use actual CE on gathered rows and let index-select backward scatter."""
    loss_fn = CrossEntropyLoss.Config().build()
    if loss_kwargs:
        loss_fn = WeightedCELoss(loss_fn)
    # Preserve the original chunk order but allow varying selected row counts.
    width = labels.numel() // _CHUNKS
    losses = []
    for start in range(0, labels.numel(), width):
        end = start + width
        targets = labels[start:end]
        kwargs = {key: value[start:end] for key, value in loss_kwargs.items()}
        include = targets.ne(_IGNORE)
        if kwargs:
            include &= kwargs["loss_weights"].ne(0)
        rows = include.nonzero().flatten()
        logits = head(hidden[start:end].index_select(0, rows))
        loss, metrics = loss_fn(
            logits,
            targets.index_select(0, rows),
            denominator,
            **{key: value.index_select(0, rows) for key, value in kwargs.items()},
        )
        assert not metrics
        losses.append(loss)
    return sum(losses)


def _dense_loss(head, hidden, labels, denominator, loss_kwargs):
    wrapper = ChunkedLossWrapper.Config(num_chunks=_CHUNKS).build()
    wrapper.set_lm_head(head)
    trainer = SimpleNamespace(engine=SimpleNamespace(loss_fn=wrapper))
    _wire_grain_loss(trainer, train_weighted=bool(loss_kwargs), eval_weighted=None)
    loss, metrics = trainer.engine.loss_fn(hidden, labels, denominator, **loss_kwargs)
    assert not metrics
    return loss


def _model(tied):
    embedding = torch.nn.Embedding(_VOCAB, _WIDTH)
    head = Inkling2LMHead.Config(
        in_features=_WIDTH, out_features=_VOCAB, softcap=_SOFTCAP, inplace_wgrad_accum=False
    ).build()
    with torch.no_grad():
        embedding.weight.mul_(8)
        head.weight.mul_(26)
    if tied:
        head.weight = embedding.weight
    return torch.nn.ModuleDict({"embedding": embedding, "head": head})


def _context(model, tokens):
    # A supervised hidden row can depend on every preceding input token.
    embeddings = model["embedding"](tokens)
    return embeddings.cumsum(dim=0) / torch.arange(1, len(tokens) + 1).unsqueeze(1)


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize("weighted", [False, True], ids=["ce", "weighted-ce"])
@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "zero-label-rank"])
def test_selective_head_matches_dense_chunked_ntp(tied, weighted, empty):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        dense = _model(tied)
    selected = copy.deepcopy(dense)
    tokens = torch.arange(16)
    # The labels are already next-token shifted. The second chunk is empty.
    labels = tokens + 1
    labels[[0, 2, 4, 5, 6, 7, 9, 12, 14, 15]] = _IGNORE
    weights = torch.tensor([0, 0.5, 2, 0, 0, 0, 0, 0, 0.25, 0, 1, 0.75, 0, 1, 0, 0])
    block_ids = torch.tensor([0, 1, 4, 1, 0, 0, 0, 0, 2, 0, 3, 2, 0, 4, 0, 0], dtype=torch.uint8)
    if empty:
        labels.fill_(_IGNORE)
        weights.zero_()
    # A different rank contributes another 11 valid labels. Zero-weight rows
    # with valid labels still belong to this external count.
    denominator = labels.ne(_IGNORE).sum() + 11
    active = labels.ne(_IGNORE)
    if weighted:
        active &= weights.ne(0)
    kwargs = {"loss_weights": weights, "block_type_ids": block_ids} if weighted else {}

    # Calculate the objective independently over all rows, with explicit softcap.
    with torch.no_grad():
        raw_logits = F.linear(_context(dense, tokens), dense["head"].weight)
        logits = _SOFTCAP * torch.tanh(raw_logits.float() / _SOFTCAP)
        ce = F.cross_entropy(logits, labels, ignore_index=_IGNORE, reduction="none")
        expected = ((ce * weights).sum() if weighted else ce.sum()) / denominator
        if not empty:
            assert not torch.isclose(
                expected,
                (
                    F.cross_entropy(raw_logits, labels, ignore_index=_IGNORE, reduction="none")
                    * (weights if weighted else 1.0)
                ).sum()
                / denominator,
            )

    results = []
    for model, run_loss in ((dense, _dense_loss), (selected, _selective_loss)):
        head = model["head"]
        assert (head.weight is model["embedding"].weight) == tied
        hidden = _context(model, tokens)
        # Keep a distinct reference to each full hidden gradient after scatter.
        hidden.retain_grad()
        projections = []
        options = BlockMetricsConfig(enabled=weighted)
        window = BlockWindow(options)

        def record_projection(_head, args, widths=projections):
            widths.append(args[0].shape[0])

        with head.register_forward_pre_hook(record_projection), window.capture():
            loss = run_loss(head, hidden, labels, denominator, kwargs)
        loss.backward()
        torch.testing.assert_close(loss, expected, rtol=2e-5, atol=2e-6)
        assert torch.count_nonzero(hidden.grad[~active]) == 0
        if empty:
            assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())
        else:
            assert torch.count_nonzero(hidden.grad[active]) > 0
            # Skipping the head at an ignored position must preserve its
            # gradient contribution through causal context in the decoder.
            assert torch.count_nonzero(model["embedding"].weight.grad[tokens[0]]) > 0
        gradients = {name: param.grad.clone() for name, param in model.named_parameters(remove_duplicate=False)}
        metrics = window.flush() if weighted else {}
        before = {name: param.detach().clone() for name, param in model.named_parameters(remove_duplicate=False)}
        torch.optim.SGD(model.parameters(), lr=0.02).step()
        deltas = {name: param.detach() - before[name] for name, param in model.named_parameters(remove_duplicate=False)}
        results.append((hidden.grad, gradients, deltas, metrics, projections))

    dense_hidden, dense_grads, dense_deltas, dense_metrics, dense_rows = results[0]
    selected_hidden, selected_grads, selected_deltas, selected_metrics, selected_rows = results[1]
    assert dense_rows == [4, 4, 4, 4]
    expected_rows = [0, 0, 0, 0] if empty else ([1, 0, 3, 1] if weighted else [2, 0, 3, 1])
    assert selected_rows == expected_rows
    torch.testing.assert_close(selected_hidden, dense_hidden, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(selected_grads, dense_grads, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(selected_deltas, dense_deltas, rtol=2e-5, atol=2e-6)
    assert selected_metrics == pytest.approx(dense_metrics, rel=2e-5, abs=2e-6)
    if weighted:
        assert sum(value for key, value in selected_metrics.items() if key.startswith("tokens_block/")) == int(
            active.sum()
        )
