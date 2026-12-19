from __future__ import annotations

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("bad", [None, "count", "many", "abort"])
def test_tito(tmp_path, monkeypatch, bad):
    from titaninfra.eval.offline import EvalConfig
    from titaninfra.eval.vllm_backend import VLLMOfflineBackend

    llm = Mock()
    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=llm, SamplingParams=dict, TokensPrompt=dict, __version__="test"))
    c = EvalConfig(tmp_path, tmp_path, tmp_path, "kimi_vl", "jsonl")
    b = VLLMOfflineBackend(c, tmp_path, tmp_path)
    g = NS(token_ids=[7, 163586], finish_reason="abort" if bad == "abort" else "stop", stop_reason=163586, text="x")
    llm.return_value.generate.return_value = [] if bad == "count" else [NS(outputs=[g, g] if bad == "many" else [g])]
    prompts = [NS(token_ids=(2,), stop_policy=NS(stop_token_ids=(163586,)))]
    if bad:
        with pytest.raises(RuntimeError):
            b.generate(prompts)
        return
    assert b.generate(prompts)[0].token_ids == (7, 163586)
    inputs, params = llm.return_value.generate.call_args.args
    assert inputs == [{"prompt_token_ids": [2]}]
    assert (
        params["stop_token_ids"] == [163586] and not params["ignore_eos"] and "stop" not in params and params["n"] == 1
    )
    assert "max_model_len" not in llm.call_args.kwargs
