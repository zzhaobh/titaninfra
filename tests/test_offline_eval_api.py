from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from titaninfra.config import EvalConfig
from titaninfra.eval import Evaluator, compare, run_eval
from titaninfra.eval.vllm_backend import Generation


class Tokenizer:
    eos_token_id = 99

    def __init__(self):
        self.ids = {}

    def convert_tokens_to_ids(self, t):
        return self.ids.setdefault(t, len(self.ids) + 100)

    def encode(self, t, **kwargs):
        return [self.convert_tokens_to_ids(t)]

    def decode(self, ids, **kwargs):
        return "2" if 1 in ids else "wire<script>"

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError


@pytest.fixture
def model(tmp_path, monkeypatch):
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "step-12"
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").touch()
    return path


@pytest.fixture
def tok():
    return Tokenizer()


@pytest.fixture
def engine(tok):
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    outputs = iter(
        [
            Generation((1, stop), "stop", stop, "raw"),
            Generation((1,), "length", None),
            Generation((1,), "stop", None),
            Generation((1,), "stop", 99),
        ]
    )
    backend = Mock(vllm_version="fake")
    backend.generate.side_effect = lambda prompts, **kw: [next(outputs) for p in prompts]
    return backend


@pytest.fixture
def ev(model, tok, engine):
    with Evaluator(model, family="qwen3", backend=engine, tokenizer_loader=lambda *a, **kw: tok) as evaluator:
        yield evaluator


ROWS = [dict(question="q", gold="2", id=str(i)) for i in range(3)]


def test_preflight(model, tok, monkeypatch):
    factory = Mock()
    monkeypatch.setattr("titaninfra.eval.api.VLLMOfflineBackend", factory)
    with pytest.raises((ValueError, KeyError)):
        Evaluator(model, family="unknown", tokenizer_loader=lambda *a, **kw: tok)
    factory.assert_not_called()


def test_generate(ev, tok, engine):
    from titaninfra.data.sft.renderer import render_prompt

    messages = [{"role": "system", "content": "short"}, {"role": "user", "content": "q"}]
    assert ev.render(messages).token_ids == render_prompt({"messages": messages}, tok, "qwen3").token_ids
    with pytest.raises(ValueError, match="Last message"):
        ev.render(messages[:1])
    g = ev.generate(messages, max_new_tokens=8, temperature=0.5, top_p=0.9)
    assert g.content == "2" and g.raw_text == "raw" and "stop" in g._repr_markdown_()
    assert engine.generate.call_args.kwargs["sampling_overrides"] == dict(temperature=0.5, top_p=0.9, max_tokens=8)
    assert ev.generate("q").finish_reason == "length"
    assert engine.generate.call_args.kwargs["sampling_overrides"]["max_tokens"] == 1024
    assert ev.generate("q").diagnostics
    with pytest.raises(RuntimeError, match="stop-token"):
        ev.generate("q")


def test_context_and_close(model, tok, engine):
    with Evaluator(
        model, family="qwen3", max_model_len=10, backend=engine, tokenizer_loader=lambda *a, **kw: tok
    ) as ev:
        with pytest.raises(ValueError, match="exceeds"):
            ev.generate("q")
        with pytest.raises(ValueError, match="exceeds"):
            ev.run("jsonl", ROWS)
    ev.close()
    engine.close.assert_called_once_with()
    engine.generate.assert_not_called()


def test_rows(ev, engine):
    with pytest.raises(ValueError, match="<memory>:2"):
        ev.run("gsm8k", [dict(question="q", answer="#### 2"), {}], batch_size=1)
    with pytest.raises(ValueError, match="batch_size"):
        ev.run("jsonl", ROWS, batch_size=0)
    engine.generate.assert_not_called()
    assert ev.run("gsm8k", iter([dict(question="q", answer="#### 2"), {}]), limit=1).accuracy == 1


def test_views(ev, engine, capsys):
    res = ev.run("jsonl", [ROWS[0], ROWS[1], dict(ROWS[2], gold="<script>")], batch_size=2)
    assert [len(c.args[0]) for c in engine.generate.call_args_list] == [2, 1]
    assert [s["sample_id"] for s in res.samples] == ["0", "1", "2"]
    assert res.correct().samples == [res.get("0")]
    assert res.truncated().samples == [res.get("1")]
    assert res.unparseable().samples == res.wrong().samples == [res.get("2")]
    with pytest.raises(KeyError):
        res.get("missing")
    res.wrong().show()
    assert "wire<script>" in capsys.readouterr().out
    assert "<script>" not in res._repr_html_() and "&lt;script&gt;" in res._repr_html_()
    assert list(res.to_pandas().prompt_text) == ["wire<script>"] * 3
    assert engine.generate.call_count == 2


def test_cli_parity(ev, model, tok, engine, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("titaninfra.data.sft_utils.load_tokenizer", lambda *a, **kw: tok)
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    res = ev.run("jsonl", path, batch_size=None, step=2)
    engine.generate.side_effect = None
    engine.generate.return_value = [
        Generation(tuple(r["completion_token_ids"]), r["finish_reason"], r["stop_reason"], r["raw_text"])
        for r in res.samples
    ]
    cli = tmp_path / "cli"
    summary = run_eval(EvalConfig(model, path, cli, "qwen3", "jsonl", step=2), backend=engine)
    saved = res.save(tmp_path / "api")
    assert json.loads((saved / "summary.json").read_text()) == res.summary
    assert (cli / "samples.jsonl").read_bytes() == (saved / "samples.jsonl").read_bytes()
    assert summary["timing"].keys() == res.summary["timing"].keys()
    assert dict(summary, timing=None) == dict(res.summary, timing=None)
    other = ev.run("jsonl", ROWS, step=1, output_dir=tmp_path / "other")
    cmp = compare([res, cli, other, tmp_path / "other" / "summary.json"], output_dir=tmp_path / "cmp")
    assert cmp.table[1][0] == "1" and len(cmp.to_pandas()) == 4
    assert (tmp_path / "cmp" / "comparison.md").read_text() == cmp._repr_markdown_()
    assert "Accuracy" in cmp._repr_html_()
    cmp.show()
    assert "Accuracy" in capsys.readouterr().out
    with pytest.raises(ValueError, match="sampling"):
        compare([res, ev.run("jsonl", ROWS, temperature=0.5)])


def test_engine_reuse(model, tok, monkeypatch):
    from types import SimpleNamespace

    from titaninfra.eval.vllm_backend import VLLMOfflineBackend

    llm = Mock()
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    output = SimpleNamespace(token_ids=[1, stop], finish_reason="stop", stop_reason=stop, text="2")
    llm.generate.return_value = [SimpleNamespace(outputs=[output])]

    def init(self, config, model, tokenizer):
        self.config = config
        self.llm = llm
        self._params = dict
        self._tokens = dict

    monkeypatch.setattr(VLLMOfflineBackend, "__init__", init)
    monkeypatch.setattr(VLLMOfflineBackend, "close", lambda self: self.llm.close())
    with Evaluator(model, family="qwen3", tokenizer_loader=lambda *a, **kw: tok) as session:
        session.generate("q", temperature=0.7, max_new_tokens=7)
        session.generate("q")
    assert [(c.args[1]["temperature"], c.args[1]["max_tokens"]) for c in llm.generate.call_args_list] == [
        (0.7, 7),
        (0, 1024),
    ]
    llm.close.assert_called_once()
