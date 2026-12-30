"""A text decoder may use an explicit alternate tokenizer only from scratch and on its own Grain cursor."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_grain_unified_mix import build
from titaninfra.checkpointing.grain import Selection
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._grain_inputs import GrainInputs, resolve_text_inputs
from titaninfra.config._grain_schedule import text_input_binding
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.engine import grain
from titaninfra.models import deepseek_v3

ASSETS = Path(__file__).parent / "fixtures/tokenizers/qwen3"
DECODER = "deepseek_v3/moonlight_16b_a3b"


@pytest.fixture
def model():
    return make_test_model_config(name=DECODER, attn_mask_type="block_causal")


@pytest.fixture(scope="module")
def tokenizer():
    return grain.Processor(str(ASSETS), True)()


def _stream(path, **changes):
    return StreamConfig(**({"local": str(path), "tokenizer_name": "qwen3"} | changes))


def _resume(path, data):
    # Selection is normally produced by the checkpoint reader after verifying the DCP.
    binding = {"decoder": DECODER, "tokenizer": "qwen3"}
    info = {"step": 1, "schedule": {"text_input": binding}}
    return Selection(path / "step-1", "a" * 64, data=data, info=info)


def _advance(loader):
    update = loader.prepare_step()
    it = iter(loader)
    batches = [next(it) for _ in range(update.gas)]
    assert sum(batch.labels.ne(-100).sum().item() for batch in batches) == update.global_loss_tokens > 0
    loader.commit(update.step)
    return update, [(b.input.tolist(), b.labels.tolist(), b.positions.tolist()) for b in batches]


@pytest.mark.parametrize("thought", ["", "a greeting"])
def test_template_probe_keeps_empty_and_real_thinking_supervision(tokenizer, thought):
    blocks = [{"type": "thinking", "text": thought}, {"type": "text", "text": "hi"}]
    reply = {"blocks": blocks} if thought else {"content": "hi"}
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", **reply}]
    sample = tokenize_sample({"messages": messages}, tokenizer, "qwen3")
    prefix = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    envelope = f"<think>\n{thought}\n</think>"
    end = "\n\nhi<|im_end|>\n"
    masked = tokenizer.encode(prefix if thought else prefix + envelope, add_special_tokens=False)
    inputs = tokenizer.encode(prefix + envelope + end, add_special_tokens=False)
    assert list(sample.input_ids) == inputs
    assert list(sample.labels) == [-100] * len(masked) + inputs[len(masked):]


def test_scratch_sft_masks_validation_and_next_grain_update(tmp_path, model, tokenizer):
    path = tmp_path / "chat.jsonl"
    row = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": " yes" * 25}]}
    path.write_text(json.dumps(row) + "\n")
    stream = _stream(path, data_type="messages", pack_strategy="full_sample")
    validation = _stream(path, family="qwen3", data_type="messages", pack_strategy="full_sample")
    train = recipe(
        tokenizer_path=str(ASSETS), steps=2, seq_len=64, global_batch_size=1,
        grain_budget_policy="cumulative", grain_end_policy="infinite", val_streams=[validation], eval_steps=1,
    )
    assert validate_grain_decoder(model, train) == "sequence_aux"
    spec = deepseek_v3.model_registry(model.flavor)
    cfg, validator = grain.loaders([stream], train, model, spec, ASSETS, source=Selection())
    assert model.name == DECODER and stream.family is None
    assert cfg.label_vocab_size == spec.lm_head.out_features
    assert cfg.weighted and validator.dataloader.weighted
    assert cfg.budget_policy == "cumulative" and validator.dataloader.budget_policy == "exact"
    for bound in (cfg.streams[0], validator.dataloader.streams[0]):
        assert bound.tokenizer_name == bound.family == "qwen3"
    gold = tokenize_sample(row, tokenizer, "qwen3")
    assert -100 in gold.labels and any(i >= 0 for i in gold.labels)
    with build(validator.dataloader) as evaluation:
        batch = next(iter(evaluation))
        assert batch.input[: len(gold.input_ids) - 1].tolist() == list(gold.input_ids[:-1])
        assert batch.labels[: len(gold.labels) - 1].tolist() == list(gold.labels[1:])
    with build(cfg) as loader:
        _, first = _advance(loader)
        assert first[0][1][: len(gold.labels) - 1] == list(gold.labels[1:])
        saved = loader.state_dict()
        source = _resume(tmp_path, grain.state(loader))
        expected = _advance(loader)
    options = grain.resume_options(source.data, train)
    resumed, _ = grain.loaders([stream], train, model, spec, ASSETS, source=source, **options)
    with build(resumed) as loader:
        loader.load_state_dict(saved)
        assert _advance(loader) == expected
    changed = stream.model_copy(update={"sft_mask_mode": "manual"})
    with pytest.raises(ValueError, match="stream identity drift"):
        grain.loaders([changed], train, model, spec, ASSETS, source=source, **options)


def test_text_training_and_message_validation_share_assets(tmp_path, model, tokenizer):
    train_path = tmp_path / "train.jsonl"
    train_path.write_text('{"text":"hello world"}\n')
    val_path = tmp_path / "eval.jsonl"
    val_path.write_text('{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}\n')
    train = recipe(
        tokenizer_path=str(ASSETS), steps=2, grain_end_policy="infinite",
        val_streams=[_stream(val_path, data_type="messages")], eval_steps=1,
    )
    stream = _stream(train_path, add_bos_eos=True, pack_strategy="hard_truncate")
    spec = deepseek_v3.model_registry(model.flavor)
    cfg, validator = grain.loaders([stream], train, model, spec, ASSETS, source=Selection())
    assert not cfg.weighted and validator.dataloader.weighted
    assert cfg.asset_files == validator.dataloader.asset_files
    tokens = cfg.processors[0]().encode("hello world", add_bos=True, add_eos=True)
    assert tokens == [*tokenizer.encode("hello world", add_special_tokens=False), tokenizer.eos_token_id]
    with pytest.raises(ValueError, match="tokenizer_name must match"):
        grain.loaders([stream], train, model, spec, ASSETS)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"tokenizer_name": None}, "one explicit tokenizer_name"),
        ({"tokenizer_name": "deepseek_v3"}, "one explicit tokenizer_name"),
        ({"tokenizer_name": "qwen2_5"}, "one explicit tokenizer_name"),
        ({"family": "deepseek_v3"}, "family must match"),
        ({"remote": "s3://example/data.parquet"}, "local native sources"),
        ({"resolution_policy": ResolutionPolicy()}, "text-only assets"),
    ],
)
def test_all_training_and_validation_sources_must_agree(tmp_path, model, changes, reason):
    train = recipe(tokenizer_path=str(ASSETS))
    stream = _stream(tmp_path / "train")
    other = _stream(tmp_path / "other", **changes)
    with pytest.raises(ValueError, match=reason):
        resolve_text_inputs(model, train, [stream, other], path=ASSETS, source=Selection())
    validation = train.model_copy(update={"val_streams": [other], "eval_steps": 1})
    with pytest.raises(ValueError, match=reason):
        resolve_text_inputs(model, validation, [stream], path=ASSETS, source=Selection())
    with pytest.raises(ValueError, match=reason):
        validate_grain_decoder(model, validation, streams=[stream])


def test_preflight_rejects_incompatible_validation(tmp_path, model):
    stream = _stream(tmp_path / "eval")
    train = recipe(tokenizer_path=str(ASSETS), val_streams=[stream], eval_steps=1)
    for changes in (
        {"initial_load_path": "weights"}, {"tokenizer_path": None},
        {"last_save_in_hf": True, "last_save_model_only": True},
    ):
        with pytest.raises(ValueError, match="scratch training only"):
            validate_grain_decoder(model, train.model_copy(update=changes))
    with pytest.raises(ValueError, match="verified Qwen3"):
        validate_grain_decoder(model, train.model_copy(update={"val_streams": [_stream("eval", tokenizer_name="qwen2_5")]}))
    dense = make_test_model_config(name="llama3/8B", attn_mask_type="block_causal")
    with pytest.raises(ValueError, match="tokenizer_name must match"):
        validate_grain_decoder(dense, train)


def test_no_seed_weights_legacy_cursor_or_path_substitution(tmp_path, model):
    stream = _stream(tmp_path / "train")
    train = recipe(tokenizer_path=str(ASSETS))
    for source in (
        Selection(tmp_path, model_only=True),
        Selection(tmp_path, model_only=True, hf=True),
        Selection(tmp_path, hf=True),
    ):
        with pytest.raises(ValueError, match="scratch training only"):
            resolve_text_inputs(model, train, [stream], path=ASSETS, source=source)
    for path, legacy in ((ASSETS, True), (tmp_path, False)):
        with pytest.raises(ValueError, match="scratch training only"):
            resolve_text_inputs(model, train, [stream], path=path, source=Selection(), legacy=legacy)
    with pytest.raises(ValueError, match="fresh model"):
        resolve_text_inputs(model, train, [stream], path=ASSETS, source=Selection(), saved_streams=["saved"])


def test_resume_requires_sealed_decoder_and_original_streams(tmp_path, model):
    train = recipe(tokenizer_path=str(ASSETS), resume_from=str(tmp_path))
    streams = [_stream(tmp_path / "train")]
    source = _resume(tmp_path, {"streams": ["saved"]})
    assert text_input_binding(model, "qwen3") == source.info["schedule"]["text_input"]
    assert text_input_binding(model, "deepseek_v3") is None
    assert resolve_text_inputs(model, train, streams, path=ASSETS, source=source, saved_streams=["saved"]).family == "qwen3"
    switched = model.model_copy(update={"name": "deepseek_v3/kimi_vl_a3b"})
    for decoder, saved, identities in (
        (switched, source, ["saved"]),
        (model, replace(source, info={"step": 1, "schedule": {}}), ["saved"]),
        (model, replace(source, info={"step": 1, "schedule": None}), ["saved"]),
        (model, replace(source, receipt=None), ["saved"]),
        (model, replace(source, info={**source.info, "step": 0}), ["saved"]),
        (model, source, ["other"]),
        (model, source, None),
    ):
        with pytest.raises(ValueError, match="original full Grain checkpoint"):
            resolve_text_inputs(decoder, train, streams, path=ASSETS, source=saved, saved_streams=identities)


def test_alternate_token_ids_must_fit_actual_matrices(tmp_path, tokenizer, monkeypatch):
    inputs = GrainInputs("qwen3")
    vocab = tokenizer.get_vocab()
    rows = max(vocab.values()) + 1
    spec = NS(vocab_size=2 * rows, tok_embeddings=NS(num_embeddings=rows), lm_head=NS(out_features=rows))
    inputs.validate_assets(spec, tokenizer, path=tmp_path, label_vocab_size=rows)
    for count, output, labels in ((rows - 1, rows, rows), (rows, rows - 1, rows - 1), (rows, rows - 1, rows)):
        spec.tok_embeddings.num_embeddings = count
        spec.lm_head.out_features = output
        with pytest.raises(ValueError, match="fit both|LM head dimensions"):
            inputs.validate_assets(spec, tokenizer, path=tmp_path, label_vocab_size=labels)
    spec.lm_head.out_features = rows
    for bad in (-1, rows + 1024):
        monkeypatch.setattr(tokenizer, "get_vocab", lambda bad=bad: {**vocab, "outlier": bad})
        with pytest.raises(ValueError, match="fit both"):
            inputs.validate_assets(spec, tokenizer, path=tmp_path, label_vocab_size=rows)


def test_alternate_adapter_rejects_template_drift_and_vocabulary_overrides(tmp_path, tokenizer, monkeypatch):
    spec = deepseek_v3.model_registry("moonlight_16b_a3b")
    inputs = GrainInputs("qwen3")
    with monkeypatch.context() as patch:
        suffix = "{% if '</think>' in messages[-1].content %}drift{% endif %}"
        patch.setattr(tokenizer, "chat_template", tokenizer.chat_template + suffix)
        with pytest.raises(ValueError, match="chat template disagrees"):
            inputs.validate_assets(spec, tokenizer, path=tmp_path, label_vocab_size=spec.lm_head.out_features)
    (tmp_path / "vocab_override.json").write_text("{}")
    with pytest.raises(ValueError, match="without vocabulary overrides"):
        inputs.validate_assets(spec, tokenizer, path=tmp_path, label_vocab_size=spec.lm_head.out_features)
