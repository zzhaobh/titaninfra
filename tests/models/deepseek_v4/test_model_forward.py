"""Flat, packed forward and loss on the historical V4 debug decoder."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchtitan.models.common.attention")
pytest.importorskip("torchtitan.models.common.moe")

from titaninfra.models import load_model_spec  # noqa: E402


@torch.no_grad()
def test_debugmodel_forward_and_loss_sane():
    spec = load_model_spec("deepseek_v4", "debugmodel")
    model = spec.build()
    model.init_states(buffer_device=torch.device("cpu"))
    # Shift within each document before packing so the boundary is never
    # trained as a transition. Both documents start at position zero.
    vocab = spec.vocab_size
    docs = torch.randint(0, vocab, (2, 17), generator=torch.Generator().manual_seed(183))
    tokens = docs[:, :-1].flatten()
    labels = docs[:, 1:].flatten()
    positions = torch.arange(16).repeat(2)
    metadata = model._get_attention_metadata(positions)
    logits = model(tokens, positions=positions, attention_metadata=metadata)
    assert logits.shape == (32, vocab)
    assert torch.isfinite(logits).all()
    ce = torch.nn.functional.cross_entropy(logits.float(), labels)
    assert 0 < ce < math.log(vocab) * 1.5

    changed = tokens.clone()
    changed[:16] = (changed[:16] + 1) % vocab
    other = model(changed, positions=positions, attention_metadata=metadata)
    assert not torch.equal(other[:16], logits[:16])
    torch.testing.assert_close(other[16:], logits[16:])


def test_debugmodel_forward_accepts_engine_padding_and_aux_loss_kwargs():
    """Regression: the training engine forwards both upstream keyword arguments."""
    from titaninfra.models.deepseek_v4.config_registry import model_registry

    cfg = model_registry("debugmodel")
    model = cfg.build()
    model.init_states(buffer_device=torch.device("cpu"))
    seq_len = 16
    tokens = torch.randint(0, cfg.vocab_size, (seq_len,))
    padding_mask = torch.arange(seq_len) >= 13
    positions = torch.arange(seq_len).masked_fill(padding_mask, 0)
    metadata = model._get_attention_metadata(positions, padding_mask=padding_mask)
    aux_loss_denominators = (~padding_mask).sum().reshape(1)
    with torch.no_grad():
        logits = model(
            tokens,
            positions,
            metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
    assert logits.shape == (seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    for layer in list(model.layers.values())[1:]:
        router = layer.feed_forward.router
        assert router.tokens_per_expert_E.sum().item() == 13 * router.top_k
