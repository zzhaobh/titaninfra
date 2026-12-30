from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from titaninfra.data.sft import encoders
from titaninfra.data.sft.dispatch import EmptyAssistantError, tokenize_sample
from titaninfra.data.sft.encoders import get_encoder, register, unregister
from titaninfra.data.sft.encoders.qwen3 import Qwen3Encoder


@pytest.fixture(scope="module")
def tok():
    return PreTrainedTokenizerFast.from_pretrained(
        str(Path(__file__).parents[1] / "fixtures/tokenizers/qwen3"), local_files_only=True
    )


def sample():
    return {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "blocks": [{"type": "text", "text": "answer"}]},
        ]
    }


@pytest.fixture
def alias():
    try:
        yield "probe_custom"
    finally:
        unregister("probe_custom")


def test_supported_names_match_lazy_errors_without_importing_unknown_modules(alias, monkeypatch):
    attempted = []
    monkeypatch.setattr(encoders, "import_module", lambda module: attempted.append(module))
    register(alias)(Qwen3Encoder)
    names = encoders.list_encoders()
    assert names == sorted(set(names))
    assert {alias, "gemma4", "kimi_vl", "inkling2_loop", "deepseek_v4", "qwen3"} <= set(names)
    with pytest.raises(ValueError, match="Unknown encoder") as error:
        get_encoder("unregistered.submodule", None)
    assert str(error.value).endswith(f"Available: {names!r}")
    assert not attempted
    unregister(alias)
    assert alias not in encoders.list_encoders()


def test_lazy_factory_is_resolved_once_for_capabilities_and_tokenization(tok, monkeypatch):
    imports = []

    def load(module):
        imports.append(module)
        register("probe_lazy")(Qwen3Encoder)

    monkeypatch.setattr(encoders, "import_module", load)
    monkeypatch.setitem(encoders._REGISTRY, "probe_lazy", None)
    assert encoders.get_capabilities("probe_lazy") == encoders.get_capabilities("qwen3")
    assert encoders.supervision_types("probe_lazy") == encoders.supervision_types("qwen3")
    actual = tokenize_sample(sample(), tok, family="probe_lazy")
    gold = tokenize_sample(sample(), tok, family="qwen3")
    assert (actual.input_ids, actual.labels, actual.loss_weights) == (gold.input_ids, gold.labels, gold.loss_weights)
    assert imports == [f"{encoders.__name__}.probe_lazy"]


def test_empty_registered_blocks(tok, alias):
    class Restricted(Qwen3Encoder):
        SUPPORTED_BLOCKS = frozenset()

    @register(alias)
    class Child(Restricted):
        pass

    with pytest.raises(EmptyAssistantError):
        tokenize_sample(sample(), tok, family=alias)
    with pytest.raises(ValueError, match="already registered"):
        register(alias)(Qwen3Encoder)
    unregister(alias)
    register(alias)(Qwen3Encoder)
    assert isinstance(get_encoder(alias, tok), Qwen3Encoder)
    assert (
        tokenize_sample(sample(), tok, family=alias).input_ids
        == tokenize_sample(sample(), tok, family="qwen3").input_ids
    )


@pytest.mark.parametrize("embedded", [True, False])
def test_factory_features(tok, alias, embedded):
    def factory(tokenizer):
        return Qwen3Encoder(tokenizer)

    factory.SUPPORTED_FEATURES = frozenset()
    register(alias)(factory)
    config = {"type_overrides": {"text": 0.25}}
    row = sample()
    if embedded:
        row["loss_config"] = config
    with pytest.raises(ValueError, match="type_overrides"):
        tokenize_sample(row, tok, family=alias, loss_config=None if embedded else config)


def test_inline_loss(tok):
    config = {"type_overrides": {"text": 0.25}}
    explicit = tokenize_sample(sample(), tok, family="qwen3", loss_config=config)
    inline = tokenize_sample(dict(sample(), loss_config=config), tok, family="qwen3")
    assert explicit.loss_weights and inline.loss_weights == explicit.loss_weights


@pytest.mark.parametrize("family", ["qwen3_5", "deepseek_v4", "gemma4", "gpt_oss"])
@pytest.mark.parametrize("embedded", [False, True])
def test_partial_override_capability(tok, family, embedded):
    cfg = {"type_overrides": {"text": 0.0}}
    row = sample()
    if embedded:
        row["loss_config"] = cfg
    with pytest.raises(ValueError, match=rf"{family}.*text"):
        tokenize_sample(row, tok, family=family, loss_config=None if embedded else cfg)


def test_distinct_weight_capabilities(tok):
    row = sample()
    row["messages"][-1]["blocks"][0]["weight"] = 0.0
    with pytest.raises(ValueError, match="qwen3_5.*text"):
        tokenize_sample(row, tok, family="qwen3_5", sft_mask_mode="manual")
    out = tokenize_sample(
        row, tok, family="qwen3", sft_mask_mode="manual", loss_config={"type_overrides": {"text": 0.5}}
    )
    assert out.labels[out.input_ids.index(tok.convert_tokens_to_ids("answer"))] == -100
    assert tok.convert_tokens_to_ids("<|im_end|>") in out.labels


@pytest.mark.parametrize("family", ["llama3", "qwen2_5", "kimi_vl", "deepseek_v3", "qwen3_5"])
def test_tool_override_guard(tok, family):
    with pytest.raises(ValueError, match=rf"{family}.*tool_use"):
        tokenize_sample(sample(), tok, family=family, loss_config={"type_overrides": {"tool_use": 2}})


@pytest.mark.parametrize("family", ["deepseek_v4", "gemma4", "gpt_oss", "qwen3_5"])
@pytest.mark.parametrize("embedded", [False, True])
def test_reject_nan_thinking(tok, family, embedded):
    from titaninfra.data.schema import InvalidSampleError

    row = sample()
    row["messages"][-1]["blocks"].insert(0, dict(type="thinking", text="reason"))
    config = {"type_overrides": {"thinking": float("nan")}}
    if embedded:
        row["loss_config"] = config
    with pytest.raises(InvalidSampleError, match="thinking"):
        tokenize_sample(row, tok, family=family, loss_config=None if embedded else config)


@pytest.mark.parametrize("family", ["deepseek_v4", "gemma4", "gpt_oss", "qwen3_5", "qwen3", "inkling2_loop"])
def test_unknown_unit_override(tok, family):
    from titaninfra.data.schema import InvalidSampleError

    with pytest.raises(InvalidSampleError, match="unknown"):
        tokenize_sample(sample(), tok, family=family, loss_config={"type_overrides": {"unknown": 1}})


@pytest.mark.parametrize("value", [True, "1", -1, float("nan"), float("inf"), 1e39, 10**400])
@pytest.mark.parametrize("position", ["message", "block", "override"])
def test_numeric_guard(tok, position, value):
    from titaninfra.data.schema import InvalidSampleError

    row = sample()
    assistant = row["messages"][-1]
    if position == "override":
        row["loss_config"] = {"type_overrides": {"text": value}}
    else:
        target = assistant if position == "message" else assistant["blocks"][0]
        target["weight"] = value
    with pytest.raises(InvalidSampleError, match="weight|text"):
        tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual")


@pytest.fixture(scope="module")
def inkling_tokenizer():
    path = Path(__file__).parents[1] / "fixtures/tokenizers/inkling2_loop/tokenizer.json"
    return PreTrainedTokenizerFast(tokenizer_file=str(path))


@pytest.mark.parametrize("inline", [True, False])
def test_inkling_text_only_zero_guard(inkling_tokenizer, inline):
    from titaninfra.data.schema import InvalidSampleError

    row = sample()
    baseline = tokenize_sample(row, inkling_tokenizer, "inkling2_loop", sft_mask_mode="manual")
    assert "answer" in inkling_tokenizer.decode([y for y in baseline.labels if y != -100])
    config = {"type_overrides": {"text": 0.0}}
    if inline:
        row["loss_config"] = config
    with pytest.raises(InvalidSampleError, match="inkling2_loop: no supervised target"):
        tokenize_sample(
            row, inkling_tokenizer, "inkling2_loop", sft_mask_mode="manual", loss_config=None if inline else config
        )


@pytest.mark.parametrize("explicit", [False, True])
def test_inkling_zero_text_with_reasoning(inkling_tokenizer, explicit):
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    tok = inkling_tokenizer
    row = sample()
    reply = row["messages"][-1]
    reply["weight"] = 0.5
    if explicit:
        reply["blocks"][0]["weight"] = 0.0
    reply["blocks"].insert(0, dict(type="thinking", text="TIGER"))
    config = {"type_overrides": {"text": 2.0 if explicit else 0.0, "thinking": 0.5}}
    out = tokenize_sample(row, tok, "inkling2_loop", sft_mask_mode="manual", loss_config=config)
    row["loss_config"] = config
    inline = tokenize_sample(row, tok, "inkling2_loop", sft_mask_mode="manual")
    assert (inline.input_ids, inline.labels, inline.loss_weights) == (out.input_ids, out.labels, out.loss_weights)
    ids = list(out.input_ids)
    end = tok.convert_tokens_to_ids("<|end_message|>")
    boundaries = [i + 1 for i, x in enumerate(ids) if x == end]
    prompt, reason, text = boundaries[-3:]
    assert "TIGER" in tok.decode(ids[prompt:reason]) and "answer" in tok.decode(ids[reason:text])
    assert text == len(ids) - 1
    weights = [0.0] * prompt + [0.25] * (reason - prompt) + [0.0] * (text - reason) + [0.5]
    labels = [x if w else -100 for x, w in zip(ids, weights, strict=True)]
    assert list(out.labels) == labels and list(out.loss_weights) == weights
    stream = StreamConfig(
        local="unused", stream_id="ink", family="inkling2_loop", data_type="messages", sft_mask_mode="manual"
    )
    (result,) = process_window([RawRow("s", 0, row)], stream, tok, seq_len=512, epoch=0, start_ordinal=0)
    assert result.reason is None
    assert result.document == list(zip(ids, labels, weights, strict=True))
