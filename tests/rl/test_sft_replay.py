import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_records import read
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("torchtitan.rl.trainer.training_sample_builder")
    if not os.getenv("KIMI_VL_TOKENIZER_DIR"):
        pytest.skip("set KIMI_VL_TOKENIZER_DIR to trusted Thinking-2506 assets")
    root = Path(os.environ["KIMI_VL_TOKENIZER_DIR"])
    for name, digest in {
        "tokenization_moonshot.py": "0ae85e29c37689fefe41b8bfdb7aebd9a0152defedbf37fae0f8413000512029",
        "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
        "tokenizer_config.json": "d7861718cab22c7962e14b4693b4009dd526115cd392dc779069a8173be95703",
    }.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=True)


def case(tok, tmp_path, history=False):
    user = dict(role="user", content="2+2?")
    answer = dict(role="assistant", content="Four.")
    messages = ([user, answer] if history else []) + [user, answer]
    ids = tuple(tok.encode("Four.<|im_end|>", add_special_tokens=False))
    c = Completion(ids, (-0.5,) * len(ids), "stop", 2, answer, "req", stop_reason=ids[-1])
    turn = Turn(c, tuple(KimiVLRenderer(tok).render_prompt(messages[:-1])))
    rollout = Rollout("s", 2, RolloutStatus.COMPLETED, (turn,))
    cfg = StreamConfig(
        local=str(tmp_path),
        stream_id="test",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        data_type="messages",
        sft_mask_mode="manual",
    )
    return rollout, dict(sample_id="s", messages=messages), cfg


def replay(tok, rollout, row, cfg):
    from titaninfra.rl.sft_replay import verified_sft_record

    return verified_sft_record(rollout, row, cfg, tok, seq_len=128)


def test_stop_round_trip(tok, tmp_path):
    rollout, row, cfg = case(tok, tmp_path)
    record = replay(tok, rollout, row, cfg)
    path = tmp_path / "verified.jsonl"
    path.write_text(json.dumps(record) + "\n")
    (saved,) = read(path, stream_id="test")
    assert replay(tok, rollout, saved.payload, cfg) == record
    (turn,) = record["rl_replay"]
    assert turn["prompt_token_ids"] == list(rollout.turns[0].prompt_token_ids)
    assert turn["completion_token_ids"] == [42629, 13, 163586]
    assert turn["loss_weights"] == [1, 1, 1] and turn["provenance"] == "behavior"
    for key, value in [
        ("request_id", "other"),
        ("finish_reason", "length"),
        ("turn_index", False),
        ("loss_weights", [1, 0, 1]),
        ("policy_version", 1),
        ("completion_token_ids", [1]),
    ]:
        with pytest.raises(ValueError, match="evidence"):
            replay(tok, rollout, dict(row, rl_replay=[dict(turn, **{key: value})]), cfg)


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("length", "length"),
        ("history", "label"),
        ("zero", "zero"),
        ("fraction", "weight"),
        ("source", "behavior"),
        ("id", "sample_id"),
        ("prompt", "token"),
        ("span", "span"),
        ("tool", "tool"),
    ],
)
def test_reject(tok, tmp_path, kind, reason):
    rollout, row, cfg = case(tok, tmp_path, history=kind == "history")
    (turn,) = rollout.turns
    c = turn.completion
    if kind == "length":
        c = replace(
            c,
            token_ids=c.token_ids[:-1],
            behavior_logprobs=c.behavior_logprobs[:-1],
            finish_reason="length",
            stop_reason=None,
        )
    elif kind in ("fraction", "zero"):
        c = replace(c, message=dict(c.message, weight=0.5 if kind == "fraction" else 0))
    elif kind == "source":
        c = replace(c, provenance="rendered")
    elif kind == "id":
        row["sample_id"] = "other"
    elif kind == "prompt":
        turn = replace(turn, prompt_token_ids=(9,) + turn.prompt_token_ids[1:])
    elif kind == "span":
        turn = replace(turn, message_mask_json="{}")
    elif kind == "tool":
        row["messages"][0] = dict(role="tool", content="external")
    with pytest.raises(ValueError, match=reason):
        replay(tok, replace(rollout, turns=(replace(turn, completion=c),)), row, cfg)


def test_resolved_scales(tok, tmp_path):
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    rollout, row, cfg = case(tok, tmp_path)
    masked = apply_message_mask(rollout, KimiVLRenderer(tok), MessageMaskConfig())
    (evidence,) = replay(tok, masked, row, cfg)["rl_replay"]
    assert evidence["message_mask"]["history_scope"] == "all_assistant"
    forged = replace(masked.turns[0], token_scales=(0.5, 1.0, 1.0))
    with pytest.raises(ValueError, match="span scales"):
        replay(tok, replace(masked, turns=(forged,)), row, cfg)


def chain(tok, tmp_path, scope=None, weight=1.0):
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    rollout, row, cfg = case(tok, tmp_path)
    (first,) = rollout.turns
    renderer = KimiVLRenderer(tok)
    msgs = row["messages"]
    msgs.append(dict(role="user", content="Again?"))
    bridge = renderer.bridge(first.prompt_token_ids, first.completion.token_ids, msgs)
    answer = dict(role="assistant", content="Four.", weight=weight)
    msgs.append(answer)
    second = Turn(
        replace(first.completion, request_id="next", message=answer),
        bridge.prompt.token_ids,
        bridge.prefix_len,
        bridge.action,
    )
    rollout = replace(rollout, turns=(first, second))
    if scope:
        mask = MessageMaskConfig(history_scope=scope)
        rollout = apply_message_mask(rollout, renderer, mask, user_start=1)

    return rollout, row, cfg


@pytest.mark.parametrize("scope", [None, "all_assistant", "last_user_turn", "last_assistant"])
def test_extend(tok, tmp_path, scope):
    rollout, row, cfg = chain(tok, tmp_path, scope, 0.5 if scope else 1.0)
    record = replay(tok, rollout, row, cfg)
    first, second = record["rl_replay"]
    assert first["loss_weights"] == [float(scope in (None, "all_assistant"))] * 3
    assert second["loss_weights"] == [0.5 if scope else 1.0] * 3
    assert second["turn_index"] == 1 and second["prompt_prefix_len"] == 23
    path = tmp_path / "chain.jsonl"
    path.write_text(json.dumps(record) + "\n")
    (saved,) = read(path, stream_id="test")
    assert replay(tok, rollout, saved.payload, cfg) == record
    second["prompt_token_ids"][0] += 1
    with pytest.raises(ValueError, match="evidence"):
        replay(tok, rollout, record, cfg)


@pytest.mark.parametrize(
    "bad", ["prefix", "prompt", "policy", "source", "length", "stop", "tool", "scope", "history", "weight"]
)
def test_bad_extend(tok, tmp_path, bad):
    rollout, row, cfg = chain(tok, tmp_path, "last_user_turn" if bad == "scope" else "all_assistant")
    first, second = rollout.turns
    if bad == "prefix":
        second = replace(second, prompt_prefix_len=22)
    elif bad == "prompt":
        second = replace(second, prompt_token_ids=(9,) + second.prompt_token_ids[1:])
    elif bad == "tool":
        row["messages"][2] = dict(role="user", blocks=[dict(type="tool_result", text="Again?")])
    elif bad == "scope":
        first = replace(first, token_scales=(1.0,) * 3)
    elif bad == "history":
        row["messages"][:0] = row["messages"][:2]
    elif bad == "weight":
        row["messages"][-1] = dict(row["messages"][-1], weight=0.25)
    else:
        change = {
            "policy": dict(policy_version=1),
            "source": dict(provenance="rendered"),
            "length": dict(finish_reason="length"),
            "stop": dict(stop_reason=3),
        }[bad]
        first = replace(first, completion=replace(first.completion, **change))
    with pytest.raises(ValueError):
        replay(tok, replace(rollout, turns=(first, second)), row, cfg)


def history_chain(tok, tmp_path, scope):
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    rollout, row, cfg = case(tok, tmp_path)
    mask = MessageMaskConfig(history_scope=scope)
    renderer = KimiVLRenderer(tok)
    msgs = [dict(role="user", content="A?"), dict(role="assistant", content="A", weight=0)]
    turns = []
    for query, answer, weight in [("1+1?", "2", 0.25), ("2+2?", "4", 0.5)]:
        msgs.append(dict(role="user", content=query))
        reply = dict(role="assistant", content=answer, weight=weight)
        ids = tuple(tok.encode(answer + "<|im_end|>", add_special_tokens=False))
        c = Completion(ids, (-0.5,) * len(ids), "stop", 2, reply, answer, stop_reason=ids[-1])
        if turns:
            bridge = renderer.bridge(turns[0].prompt_token_ids, turns[0].completion.token_ids, msgs)
            turns.append(Turn(c, bridge.prompt.token_ids, bridge.prefix_len, bridge.action))
        else:
            turns.append(Turn(c, tuple(renderer.render_prompt(msgs))))
        msgs.append(reply)
    rollout = apply_message_mask(replace(rollout, turns=tuple(turns)), renderer, mask, user_start=1)
    return rollout, dict(row, messages=msgs), cfg.model_copy(update={"message_mask": mask})


@pytest.mark.parametrize("scope", ["all_assistant", "last_user_turn", "last_assistant"])
@pytest.mark.parametrize("native", [True, False])
def test_history_chain(tok, tmp_path, scope, native):
    rollout, row, cfg = history_chain(tok, tmp_path, scope)
    if not native:
        cfg = cfg.model_copy(update={"message_mask": None})
    record = replay(tok, rollout, row, cfg)
    if native:
        assert record["messages"] == row["messages"]
    first, last = record["rl_replay"]
    assert [len(t["prompt_token_ids"]) for t in (first, last)] == [31, 44]
    assert last["prompt_prefix_len"] == 33
    assert first["loss_weights"] == [0.25 if scope == "all_assistant" else 0.0] * 2
    assert last["loss_weights"] == [0.5, 0.5]
    assert replay(tok, rollout, json.loads(json.dumps(record)), cfg) == record


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("scope", "mask"),
        ("leak", "history"),
        ("missing", "history"),
        ("forged", "prompt"),
        ("boundary", "prefix"),
        ("auto", "manual"),
        ("weight", "weight"),
        ("role", "history"),
    ],
)
def test_native_reject(tok, tmp_path, bad, reason):
    from titaninfra.config.message_mask import MessageMaskConfig

    rollout, row, cfg = history_chain(tok, tmp_path, "last_user_turn")
    if bad == "scope":
        cfg = cfg.model_copy(update={"message_mask": MessageMaskConfig(history_scope="last_assistant")})
    elif bad == "auto":
        cfg = cfg.model_copy(update={"sft_mask_mode": "auto"})
    elif bad == "boundary":
        first, last = rollout.turns
        rollout = replace(rollout, turns=(first, replace(last, prompt_prefix_len=32)))
    elif bad == "weight":
        row["messages"][-1] = dict(row["messages"][-1], weight=0.25)
    elif bad == "forged":
        row["messages"][0]["content"] = "B?"
    elif bad == "role":
        row["messages"][0]["role"] = "assistant"
    elif bad == "missing":
        del row["messages"][1]["weight"]
    else:
        row["messages"][1]["weight"] = 1
    with pytest.raises(ValueError, match=reason):
        replay(tok, rollout, row, cfg)


def test_observation_boundary(tok, tmp_path):
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    rollout, row, cfg = chain(tok, tmp_path)
    mask = MessageMaskConfig(history_scope="last_user_turn")
    with pytest.raises(ValueError, match="ambiguous"):
        apply_message_mask(rollout, KimiVLRenderer(tok), mask)
    marked = replace(rollout, turns=tuple(replace(t, query_start=0) for t in rollout.turns))
    resolved = apply_message_mask(marked, KimiVLRenderer(tok), mask)
    saved = replay(tok, resolved, row, cfg)
    assert [item["query_start"] for item in saved["rl_replay"]] == [0, 0]
    assert saved["rl_replay"][0]["loss_weights"] == [1.0] * 3
    assert replay(tok, resolved, saved, cfg) == saved


@pytest.mark.parametrize("last", [1, 2])
def test_three_queries(tok, tmp_path, last):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.rl.message_mask import apply_message_mask

    renderer = KimiVLRenderer(tok)
    rollout, row, cfg = case(tok, tmp_path)
    mask = MessageMaskConfig(history_scope="last_user_turn")
    msgs = []
    turns = []
    for query, answer, w, start in [("A?", "A", 0.25, 0), ("1+1?", "2", 0.5, 1), ("2+2?", "4", 1.0, last)]:
        msgs.append(dict(role="user", content=query))
        reply = dict(role="assistant", content=answer, weight=w)
        ids = tuple(tok.encode(answer + "<|im_end|>", add_special_tokens=False))
        c = Completion(ids, (-0.5,) * len(ids), "stop", 2, reply, answer, stop_reason=ids[-1])
        if turns:
            prev = turns[-1]
            b = renderer.bridge(prev.prompt_token_ids, prev.completion.token_ids, msgs)
            turns.append(Turn(c, b.prompt.token_ids, b.prefix_len, b.action, query_start=start))
        else:
            turns.append(Turn(c, tuple(renderer.render_prompt(msgs)), query_start=start))
        msgs.append(reply)
    r = apply_message_mask(replace(rollout, turns=tuple(turns)), renderer, mask)
    row = dict(row, messages=msgs)
    original = json.dumps(row)
    for native in (True, False):
        config = cfg.model_copy(update={"message_mask": mask if native else None})
        saved = replay(tok, r, row, config)
        assert json.dumps(row) == original
        path = tmp_path / "query.jsonl"
        path.write_text(json.dumps(saved) + "\n")
        (record,) = read(path, stream_id="test")
        assert replay(tok, r, record.payload, config) == saved
        path = tmp_path / "query.parquet"
        pq.write_table(
            pa.Table.from_pylist([{k: json.dumps(v) if isinstance(v, list) else v for k, v in saved.items()}]), path
        )
        (record,) = read(path, stream_id="test")
        restored = dict(record.payload)
        for k in ("messages", "rl_replay"):
            restored[k] = json.loads(restored[k])
        assert replay(tok, r, restored, config) == saved
        (out,) = process_window([RawRow("test", 0, restored)], config, tok, seq_len=128, epoch=0, start_ordinal=0)
        assert len(out.document) == 46
        assert [i for i, t in enumerate(out.document) if t[1] != -100] == ([31, 32, 44, 45] if last == 1 else [44, 45])
        assert saved["rl_replay"][1]["loss_weights"] == ([0.5, 0.5] if last == 1 else [0.0, 0.0])
        if last == 1:
            assert saved["messages"][4]["user_query"] is False
            del restored["messages"][4]["user_query"]
            with pytest.raises(ValueError, match="user_query"):
                replay(tok, r, restored, config)
    for index, value in [(4, last == 1), (4, 1), (3, False)]:
        forged = json.loads(original)
        forged["messages"][index]["user_query"] = value
        with pytest.raises(ValueError, match="user_query"):
            replay(tok, r, forged, cfg)
