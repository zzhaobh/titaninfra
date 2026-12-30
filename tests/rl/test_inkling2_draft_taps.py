"""Check the independent DSpark feature ABI at the real Loop call sites."""

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchtitan.models.common.aux_loss import AuxLoss

from titaninfra.models.inkling2_loop import model as inkling
from titaninfra.models.inkling2_loop import model_registry
from titaninfra.models.inkling2_loop.draft_taps import TARGET_LAYER_IDS, capture_draft_taps


class _TraceBlock(nn.Module):
    def __init__(self, layer, trace):
        super().__init__()
        self.layer = layer
        self.trace = trace
        self.recomputable_calls = 0
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16))

    def compute(self, value):
        self.recomputable_calls += 1
        return value * self.weight + (self.layer + 1) / 8

    def forward(self, value, *blocks, messages_TQD=None, **_kwargs):
        self.trace.append((self.layer, messages_TQD is not None, value.detach().clone()))
        if self.layer % 6 == 0:
            blocks = (*blocks, value)
        return checkpoint(self.compute, value, use_reentrant=False), *blocks


class _Backbone(inkling.Inkling2Mini):
    def __init__(self):
        nn.Module.__init__(self)
        self.trace = []
        self.config = model_registry("Mini")
        # Match Decoder.__init__'s preprocessing contract without allocating the real blocks.
        self._uses_aux_loss = next(self.config.traverse(AuxLoss.Config), None) is not None
        self.loop = self.config.loop
        self.layers = nn.ModuleDict({str(i): _TraceBlock(i, self.trace) for i in range(len(self.config.layers))})
        self.norm = nn.Identity()
        self.eps = 1e-5
        self._skip_lm_head = True
        self.final_query = torch.zeros(2304)
        self.message_query = torch.zeros(12, 4, 2304)

    def _pre_lm_head_norm_and_gather(self, hidden):
        # Distinguish the final-norm tap from the last partial block.
        return self.norm(hidden) + 2


@pytest.fixture
def backbone(monkeypatch):
    def mix(query, partial, *_blocks, **_kwargs):
        return partial[:, None].expand(-1, query.reshape(-1, 2304).shape[0], -1)

    monkeypatch.setattr(inkling, "_mix_blocks", mix)
    return _Backbone()


def _forward(model, value, positions, padding_mask):
    return model.forward_embeddings(value, positions, {}, padding_mask=padding_mask)


def test_taps_capture_previsit_partials_and_the_final_norm_after_packing(backbone):
    positions = torch.tensor([0, 1, 0, 1])
    padding = torch.tensor([False, False, True, True])
    value = torch.ones(4, 2304, dtype=torch.bfloat16, requires_grad=True)
    with capture_draft_taps(backbone) as taps:
        result = _forward(backbone, value, positions, padding)
        result.sum().backward()

    assert TARGET_LAYER_IDS == (5, 23, 41, 48)
    assert len(taps) == 1
    first = taps[0]
    assert first.features.shape == (4, 4, 2304)
    assert first.features.dtype == torch.bfloat16
    assert first.features.grad_fn is None and not first.features.requires_grad
    assert torch.equal(first.positions, positions)
    assert torch.equal(first.padding_mask, padding)
    assert first.positions.data_ptr() != positions.data_ptr()
    assert first.padding_mask.data_ptr() != padding.data_ptr()
    assert torch.count_nonzero(first.features[padding]).item() == 0
    assert len(backbone.trace) == 48
    assert sum(layer.recomputable_calls for layer in backbone.layers.values()) > 48
    for index, visit in enumerate(TARGET_LAYER_IDS[:-1]):
        layer, looped, partial = backbone.trace[visit]
        assert (layer, looped) == [(5, False), (11, True), (17, True)][index]
        assert torch.equal(first.features[~padding, index], partial[~padding])
    assert torch.equal(first.features[~padding, -1], result.detach()[~padding])
    assert value.grad is not None


def test_multiple_microbatches_including_empty_rank_follow_forward_order(backbone):
    with capture_draft_taps(backbone) as taps:
        for width, empty in ((3, True), (5, False)):
            value = torch.ones(width, 2304, dtype=torch.bfloat16, requires_grad=True)
            _forward(backbone, value, torch.arange(width), torch.full((width,), empty)).sum().backward()
            assert value.grad is not None

    assert [row.features.shape[0] for row in taps] == [3, 5]
    assert torch.count_nonzero(taps[0].features).item() == 0
    assert torch.count_nonzero(taps[1].features).item() > 0


def test_capture_does_not_change_backbone_output_gradients_or_state(backbone):
    def evaluate():
        backbone.zero_grad(set_to_none=True)
        data = torch.ones(4, 2304, dtype=torch.bfloat16, requires_grad=True)
        result = _forward(backbone, data, torch.arange(4), torch.zeros(4, dtype=torch.bool))
        result.sum().backward()
        return result.detach().clone(), data.grad.clone(), {k: v.grad.clone() for k, v in backbone.named_parameters()}

    expected, expected_grad, expected_params = evaluate()
    prior = {key: val.clone() for key, val in backbone.state_dict().items()}
    with capture_draft_taps(backbone) as taps:
        observed, observed_grad, observed_params = evaluate()
    assert len(taps) == 1
    assert torch.equal(expected, observed) and torch.equal(expected_grad, observed_grad)
    assert all(torch.equal(expected_params[key], observed_params[key]) for key in expected_params)
    assert prior.keys() == backbone.state_dict().keys()
    assert all(torch.equal(before, backbone.state_dict()[key]) for key, before in prior.items())


def test_capture_validates_layout_and_rolls_back_failed_scope(backbone):
    hidden = torch.ones(2, 2304, dtype=torch.bfloat16)
    positions = torch.arange(2)
    with pytest.raises(ValueError, match="padding mask"):
        with capture_draft_taps(backbone) as failed:
            _forward(backbone, hidden, positions, torch.zeros(2, dtype=torch.bool))
            _forward(backbone, hidden, positions, None)
    assert not failed

    with capture_draft_taps(backbone):
        with pytest.raises(RuntimeError, match="nested"):
            with capture_draft_taps(backbone):
                pytest.fail("nested capture must not start")
    backbone.loop = inkling.Inkling2Loop(start=6, end=18, passes=2)
    with pytest.raises(ValueError, match="published Mini loop layout"):
        with capture_draft_taps(backbone):
            pytest.fail("unsupported loop must not capture")
