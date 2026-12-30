"""A stop marker must contribute at its own next-token prediction, within its document."""

import json
from pathlib import Path

import pytest
import torch

from titaninfra.diagnostics.training_checks import make_batch_validator, validate_sft_batch

SEQ_LEN = 32
STOP_TOKEN = 151645  # <|im_end|> for qwen family


def _make_batch(token_ids, positions, loss_weights):
    """Shift weights and targets once, as in the packed SFT loaders."""
    inputs = torch.tensor([token_ids], dtype=torch.long)
    pos = torch.tensor([positions], dtype=torch.long)
    weights = torch.tensor([loss_weights[1:] + [0.0]], dtype=torch.float32)
    targets = torch.tensor([token_ids[1:] + [-100]], dtype=torch.long)
    labels = torch.where(weights > 0, targets, -100)
    input_dict = {"input": inputs, "positions": pos, "loss_weights": weights}
    return input_dict, labels


def test_stop_marker_trained_passes():
    """Stop marker token with loss > 0 → passes."""
    n_content = 10
    tokens = [100] + list(range(200, 200 + n_content)) + [STOP_TOKEN] + [-1] * (SEQ_LEN - n_content - 2)
    positions = list(range(n_content + 2)) + [-1] * (SEQ_LEN - n_content - 2)
    weights = [0.0] + [1.0] * n_content + [1.0] + [0.0] * (SEQ_LEN - n_content - 2)

    input_dict, labels = _make_batch(tokens, positions, weights)
    validate_sft_batch(1, input_dict, labels, seq_len=SEQ_LEN, stop_marker_token=STOP_TOKEN)


def test_stop_marker_all_masked_fails():
    """Stop marker present but weight=0 everywhere → AssertionError (F1 regression)."""
    n_content = 10
    tokens = [100] + list(range(200, 200 + n_content)) + [STOP_TOKEN] + [-1] * (SEQ_LEN - n_content - 2)
    positions = list(range(n_content + 2)) + [-1] * (SEQ_LEN - n_content - 2)
    weights = [0.0] + [1.0] * n_content + [0.0] + [0.0] * (SEQ_LEN - n_content - 2)

    input_dict, labels = _make_batch(tokens, positions, weights)
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        validate_sft_batch(1, input_dict, labels, seq_len=SEQ_LEN, stop_marker_token=STOP_TOKEN)


def test_user_turn_marker_masked_no_false_positive():
    """Same token in user turn (masked) + assistant turn (trained) → passes.

    Conservative check: >=1 trained marker in the doc is enough.
    """
    tokens = (
        [100, STOP_TOKEN]  # user header + user-turn stop (masked)
        + list(range(200, 210))  # assistant content
        + [STOP_TOKEN]  # assistant stop (trained)
        + [-1] * (SEQ_LEN - 13)
    )
    positions = list(range(13)) + [-1] * (SEQ_LEN - 13)
    weights = (
        [0.0, 0.0]  # user region masked
        + [1.0] * 10  # assistant content
        + [1.0]  # assistant stop trained
        + [0.0] * (SEQ_LEN - 13)
    )

    input_dict, labels = _make_batch(tokens, positions, weights)
    validate_sft_batch(1, input_dict, labels, seq_len=SEQ_LEN, stop_marker_token=STOP_TOKEN)


def test_no_stop_marker_token_skips_check():
    """When stop_marker_token=None, no assertion runs (backward compat)."""
    n_content = 10
    tokens = [100] + list(range(200, 200 + n_content)) + [STOP_TOKEN] + [-1] * (SEQ_LEN - n_content - 2)
    positions = list(range(n_content + 2)) + [-1] * (SEQ_LEN - n_content - 2)
    weights = [0.0] + [1.0] * n_content + [0.0] + [0.0] * (SEQ_LEN - n_content - 2)

    input_dict, labels = _make_batch(tokens, positions, weights)
    validate_sft_batch(1, input_dict, labels, seq_len=SEQ_LEN, stop_marker_token=None)


@pytest.mark.parametrize("doc", [0, 1, 2])
def test_next_token_and_adjacent_documents_cannot_cover_a_masked_marker(doc):
    tokens = [100, 101, STOP_TOKEN, 102] * 3
    weights = [0.0, 1.0, 1.0, 1.0] * 3
    weights[4 * doc + 2] = 0.0
    data, labels = _make_batch(tokens, [0, 1, 2, 3] * 3, weights)
    assert labels[0, 4 * doc + 2] == 102
    with pytest.raises(AssertionError, match=rf"doc {doc} .*STOP_MARKER loss regression"):
        validate_sft_batch(1, data, labels, seq_len=len(tokens), stop_marker_token=STOP_TOKEN)


def test_next_document_first_token_does_not_belong_to_previous_document():
    tokens = [100, 101, STOP_TOKEN, 102, STOP_TOKEN, 201, 202, STOP_TOKEN]
    data, labels = _make_batch(tokens, [0, 1, 2, 3] * 2, [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert labels[0, 3] == STOP_TOKEN
    with pytest.raises(AssertionError, match="doc 0 .*STOP_MARKER loss regression"):
        validate_sft_batch(1, data, labels, seq_len=8, stop_marker_token=STOP_TOKEN)


def test_late_all_masked_update_with_visible_marker_is_not_padding():
    data, labels = _make_batch([100, 101, STOP_TOKEN, 102], [0, 1, 2, 3], [0.0] * 4)
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        validate_sft_batch(2, data, labels, seq_len=4, stop_marker_token=STOP_TOKEN)


def test_tools_validator_checks_stop_supervision_on_scheduled_steps():
    from titaninfra.tools.training_checks import make_batch_validator as tools_validator

    validate = tools_validator(seq_len=4, stop_marker_token=STOP_TOKEN, every_n_steps=3)
    data, labels = _make_batch([100, 101, STOP_TOKEN, 102], [0, 1, 2, 3], [0.0, 1.0, 0.0, 0.0])
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        validate(1, data, labels)
    validate(2, data, labels)
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        validate(3, data, labels)


@pytest.mark.parametrize("weighted", [False, True])
def test_marker_requires_matching_label_even_if_next_loss_is_positive(weighted):
    data, labels = _make_batch([100, 101, STOP_TOKEN, 102], [0, 1, 2, 3], [0.0, 1.0, 1.0, 1.0])
    if not weighted:
        del data["loss_weights"]
    labels[0, 1] = 101
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        validate_sft_batch(1, data, labels, seq_len=4, stop_marker_token=STOP_TOKEN)


@pytest.mark.parametrize("family", ["qwen2_5", "kimi_vl"])
def test_grain_stop_label_through_native_2d_validator(tmp_path, family):
    from tests.test_grain_unified_mix import build
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_kimi_tokenizer import KimiProcessor, kimi_tokenizer_files
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.sft.encoders.kimi_vl import KIMI_VL_IM_END_TOKEN_ID
    from titaninfra.engine.grain import Processor
    from titaninfra.engine.train_step import _microbatch_to_legacy_2d

    root = Path(__file__).parent / "fixtures/tokenizers" / family
    path = tmp_path / "chat.jsonl"
    messages = [dict(role="user", content="hello"), dict(role="assistant", content="answer")]
    path.write_text(json.dumps(dict(messages=messages, id=1)) + "\n")
    stream = StreamConfig(
        local=str(path), stream_id="chat", family=family, data_type="messages", pack_strategy="full_sample", choose=1
    )
    kimi = family == "kimi_vl"
    stop = KIMI_VL_IM_END_TOKEN_ID if kimi else STOP_TOKEN
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[KimiProcessor(str(root), True) if kimi else Processor(str(root), True, family)],
        asset_files=[kimi_tokenizer_files(root) if kimi else (str(root / "tokenizer.json"),)],
        label_vocab_size=163840 if kimi else 152064,
        budget_policy="cumulative",
        shuffle=False,
    )
    width = 128
    with build(cfg, width) as loader:
        update = loader.prepare_step()
        data, labels = _microbatch_to_legacy_2d(next(iter(loader)), local_batch_size=1, seq_len=width)
        loader.commit(update.step)
    end = int(data["positions"].ge(0).sum())
    (target,) = labels[0].eq(stop).nonzero(as_tuple=True)[0].tolist()
    assert data["input"][0, :target].eq(stop).any()  # Masked user turn.
    if kimi:
        assert target == end - 1  # The last token is only present in labels.
    else:
        assert target == end - 2 and data["input"][0, target + 1] == stop
    markers = [stop, 163587] if kimi else [151644, stop]
    check = make_batch_validator(seq_len=width, expected_markers=markers, stop_marker_token=stop)
    check(1, data, labels)
    data["loss_weights"][0, target] = 0
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        check(1, data, labels)
    labels[0, target] = -100
    with pytest.raises(AssertionError, match="STOP_MARKER loss regression"):
        check(1, data, labels)
