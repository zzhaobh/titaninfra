"""Check the legacy CSA gather at the actual case 43 attention boundary on CPU."""

import sys
from types import SimpleNamespace

import pytest
import torch

from titaninfra.models.deepseek_v4.config_registry import _debugmodel_p3_gather


@pytest.fixture
def csa():
    spec = _debugmodel_p3_gather("flex", "standard")
    cfg = spec.layers[3].attention
    assert cfg.use_gather_kernel and cfg.compress_rate == 4 and cfg.sliding_window == 8
    attn = cfg.build().train()
    attn.init_states(buffer_device=torch.device("cpu"))
    return cfg, attn


@pytest.mark.parametrize("lengths", [(32,), (13, 2, 17)])
def test_base_window_and_compressed_slots_stay_in_their_document(csa, lengths):
    cfg, attn = csa
    positions = torch.cat([torch.arange(n) for n in lengths])
    metadata = cfg.inner_attention.build_attention_metadata(positions)
    # Include a genuine local zero, a sentinel, a future group and an invalid index.
    choices = [1, -1, 0, 3, 99]
    indices = torch.tensor(choices, dtype=torch.int32).expand(len(positions), -1)
    actual = attn._csa_combined_gather_index(indices, positions, metadata)
    expected = []
    start, pool = 0, len(positions)
    for length in lengths:
        for pos in range(length):
            window = [start + pos - offset if offset <= pos else -1 for offset in range(8)]
            selected = [pool + i if 0 <= i and (i + 1) * 4 <= pos + 1 else -1 for i in choices]
            expected.append(window + selected)
        start += length
        pool += length // 4
    torch.testing.assert_close(actual, torch.tensor(expected))


def test_case43_gather_matches_native_csa_and_isolates_gradients(csa, monkeypatch):
    cfg, attn = csa
    positions = torch.cat((torch.arange(13), torch.arange(19)))
    metadata = cfg.inner_attention.build_attention_metadata(positions)
    x = torch.randn(len(positions), cfg.dim, requires_grad=True)
    calls = []

    def torch_gather(q, kv, sink, indices, scale):
        calls.append(indices.shape)
        columns = torch.arange(kv.size(-2))
        keep = (indices[..., None] == columns).any(dim=-2)
        logits = (q @ kv.transpose(-1, -2) * scale).masked_fill(~keep[:, None], -torch.inf)
        sinks = sink[None, :, None, None].expand_as(logits[..., :1])
        weights = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)
        return weights[..., :-1] @ kv

    # Replace only the Triton operation. The real indexer, compressor, rotary
    # embeddings and document metadata feed both attention implementations.
    monkeypatch.setitem(
        sys.modules, "titaninfra.models.deepseek_v4.sparse_attn", SimpleNamespace(sparse_attn_gather=torch_gather)
    )
    out = attn(x, metadata, positions)
    assert len(calls) == 1
    out[13:].square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad[:13].count_nonzero() == 0 and x.grad[13:].count_nonzero() > 0
    attn.use_gather_kernel = False
    with torch.no_grad():
        reference = attn(x, metadata, positions)
    assert len(calls) == 1
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-4)
