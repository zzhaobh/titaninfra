from __future__ import annotations

import json
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    from titaninfra.config import EvalConfig

    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    p = tmp_path / "step-12"
    p.mkdir()
    (p / "config.json").write_text("{}")
    (p / "model.safetensors").touch()
    data = tmp_path / "q.jsonl"
    data.write_text('{"question":"q","gold":"2"}\n' * 3)
    return EvalConfig(p, data, tmp_path / "out", "qwen3", "jsonl")


class Tokenizer:
    eos_token_id = 99

    def __init__(self):
        self.ids = {}

    def convert_tokens_to_ids(self, t):
        return self.ids.setdefault(t, len(self.ids) + 100)

    def encode(self, t, **kwargs):
        return [self.convert_tokens_to_ids(t)]

    def decode(self, ids, **kwargs):
        return "2"


@pytest.fixture
def engine(monkeypatch):
    import titaninfra.data.sft_utils as utils
    from titaninfra.eval.vllm_backend import Generation

    tok = Tokenizer()
    monkeypatch.setattr(utils, "load_tokenizer", lambda path, **kwargs: tok)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    b = Mock(vllm_version="test")
    b.generate.return_value = [
        Generation((1, stop), "stop", stop, "wrong"),
        Generation((1,), "length", None),
        Generation((1,), "stop", None),
    ]
    return b


def test_run_compare(cfg, engine):
    from titaninfra.eval import run_eval
    from titaninfra.eval.reporting import compare_summaries

    a = run_eval(cfg, backend=engine)
    p = cfg.output_dir / "summary.json"
    assert json.loads(p.read_text()) == a and a["status"] == "complete" and a["checkpoint"]["step"] == 12
    assert a["counts"] == dict(total=3, correct=1, stopped=2, truncated=1, unparseable=1)
    assert a["metrics"]["accuracy_on_stopped"] == 0.5
    rows = list(map(json.loads, (cfg.output_dir / "samples.jsonl").read_text().splitlines()))
    assert rows[1]["truncated"] and rows[1]["score"] == 0 and rows[2]["parse_error"]
    assert all("token_ids" not in r for r in rows)
    assert all(len(r["prompt_token_ids"]) == r["prompt_tokens"] for r in rows)
    assert all(len(r["completion_token_ids"]) == r["completion_tokens"] for r in rows)
    with pytest.raises(ValueError):
        run_eval(cfg, backend=engine)
    second = replace(cfg, output_dir=cfg.output_dir.with_name("two"), step=2)
    run_eval(second, backend=engine)
    q = second.output_dir / "summary.json"
    out = p.parent.parent / "compare"
    compare_summaries([p, q], out)
    assert (out / "comparison.csv").read_text().splitlines()[1].startswith("2,") and (out / "comparison.md").exists()
    a["task"]["data_sha256"] = "different"
    p.write_text(json.dumps(a))
    with pytest.raises(ValueError, match="data_sha256"):
        compare_summaries([p, q], out.with_name("bad"))
    a["task"]["data_sha256"] = q.read_text() and json.loads(q.read_text())["task"]["data_sha256"]
    a["task"]["scorer_version"] = "exact-v0"
    p.write_text(json.dumps(a))
    with pytest.raises(ValueError, match="scorer_version"):
        compare_summaries([p, q], out.with_name("bad-scorer"))


def test_fatal(cfg, engine):
    from titaninfra.eval import run_eval

    with pytest.raises(ValueError, match="row-000000"):
        run_eval(replace(cfg, max_model_len=1), backend=engine)
    engine.generate.assert_not_called()
    engine.generate.return_value[-1] = replace(engine.generate.return_value[-1], stop_reason=99)
    with pytest.raises(RuntimeError, match="stop-token"):
        run_eval(cfg, backend=engine)
    assert not (cfg.output_dir / "summary.json").exists()


def test_owned_backend_closed(cfg, monkeypatch):
    import titaninfra.data.sft_utils as utils
    import titaninfra.eval.offline as offline
    from titaninfra.eval.vllm_backend import Generation

    tok = Tokenizer()
    monkeypatch.setattr(utils, "load_tokenizer", lambda path, **kwargs: tok)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    created = []

    class FakeBackend:
        def __init__(self, *args):
            self.closed = False
            created.append(self)

        def generate(self, prompts):
            return [Generation((1, stop), "stop", stop)] * len(prompts)

        def close(self):
            self.closed = True

    monkeypatch.setattr(offline, "VLLMOfflineBackend", FakeBackend)
    summary = offline.run_eval(cfg)
    assert summary["metrics"]["accuracy"] == 1.0
    assert created[0].closed
    engine = Mock()
    engine.generate.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        offline.run_eval(replace(cfg, output_dir=cfg.output_dir.with_name("err")), backend=engine)
    assert not engine.close.called


def test_paths(cfg, monkeypatch):
    from titaninfra.eval.offline import resolve_checkpoint, run_eval

    with pytest.raises(ValueError):
        run_eval(replace(cfg, output_dir=cfg.checkpoint / "out"))
    (cfg.checkpoint / "model.safetensors.index.json").write_text('{"weight_map":{"a":"missing"}}')
    with pytest.raises(ValueError):
        resolve_checkpoint(cfg)
    monkeypatch.setitem(sys.modules, "math_verify", None)
    with pytest.raises(ImportError, match="pip install"):
        run_eval(replace(cfg, scorer="math_verify"))


def test_dcp(cfg, monkeypatch):
    import titaninfra
    from titaninfra.eval.offline import resolve_checkpoint

    export = cfg.output_dir.with_name("export")
    assets = export.with_name("assets")
    assets.mkdir()
    d = replace(cfg, checkpoint_format="dcp", export_dir=export, hf_assets=assets, model_name="qwen3/8B")
    with pytest.raises(ValueError):
        resolve_checkpoint(d)
    (cfg.checkpoint / ".metadata").touch()

    def convert(**kw):
        assert kw["export_dtype"] == "bfloat16" and kw["hf_assets_path"] == str(assets)
        export.mkdir(exist_ok=True)
        (export / "config.json").touch()
        (export / "pytorch_model.bin").touch()

    monkeypatch.setitem(titaninfra.__dict__, "to_hf", convert)
    assert resolve_checkpoint(d) == export
    with pytest.raises(ValueError):
        resolve_checkpoint(d)
