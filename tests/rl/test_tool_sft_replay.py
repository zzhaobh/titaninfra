import asyncio
import os

import pytest

from titaninfra.config import MessageMaskConfig, StreamConfig
from titaninfra.rl.environments.message import LocalToolEnv
from titaninfra.rl.environments.renderer import FamilyMessageRenderer
from titaninfra.rl.message_mask import apply_message_mask
from titaninfra.rl.sft_replay import verified_sft_record
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Sample, Turn


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    if not os.getenv("QWEN3_TOKENIZER_DIR"):
        pytest.skip("requires Qwen3 tokenizer")
    return AutoTokenizer.from_pretrained(
        os.environ["QWEN3_TOKENIZER_DIR"], local_files_only=True, trust_remote_code=False
    )


def tool_case(tok, tmp_path, thought):
    r = FamilyMessageRenderer(tok, "qwen3")
    u = dict(role="user", content="2+2?")
    prompt = r.render_prompt([u])
    raw = '<tool_call>\n{"name": "sum", "arguments": {"x": 2}}\n</tool_call><|im_end|>'
    ids = tuple(tok.encode(raw, add_special_tokens=False))
    parsed = r.parse_completion(ids, "stop")
    (call,) = parsed.message.blocks
    assert call.name == "sum" and call.input == {"x": 2} and call.id not in raw

    async def execute():
        env = LocalToolEnv("sum", lambda args: str(args["x"] + 2))
        try:
            await env.init(Sample("s", (u,)))
            return await env.step(dict(role="assistant", blocks=[call], content=""))
        finally:
            await env.close()

    step = asyncio.run(execute())
    receipt = step.messages[0]["blocks"][0]
    assert receipt.tool_use_id == call.id and receipt.text == "4" and step.user_query is False
    a = dict(role="assistant", blocks=[dict(type="tool_use", id=call.id, name=call.name, input=call.input)])
    import msgspec

    tool = dict(role="tool", tool_call_id=call.id, blocks=[msgspec.to_builtins(receipt)])
    from titaninfra.rl.types import BridgeAction

    bridge = r.bridge(prompt, ids, [u, a, tool])
    assert bridge.action is BridgeAction.EXTEND
    assert bridge.prefix_len == len(prompt) + len(ids)
    assert tuple(bridge.prompt.token_ids[: bridge.prefix_len]) == (*prompt, *ids)
    assert tuple(bridge.prompt.token_ids) == r.render_prompt([u, a, tool])
    assert len(bridge.prompt.token_ids) == 45 and bridge.prefix_len == 31
    assert len(step.messages) == 2
    for messages in [
        [u, tool],
        [u, a, tool, tool],
        [u, a, dict(tool, tool_call_id="bad")],
        [u, a, dict(tool, blocks=[])],
        [u, a, dict(tool, blocks=[dict(tool["blocks"][0], tool_use_id="bad")])],
    ]:
        with pytest.raises(ValueError):
            r.render_prompt(messages)
    c = Completion(ids, (-0.5,) * len(ids), "stop", 2, dict(a, content=parsed.content), "req", stop_reason=ids[-1])
    mask = MessageMaskConfig(history_scope="last_user_turn", type_overrides={"tool_use": 2.0})
    rollout = apply_message_mask(
        Rollout("s", 2, RolloutStatus.TRUNCATED_MAX_TURNS, (Turn(c, prompt, query_start=0),)), r, mask
    )
    assert rollout.turns[0].token_scales == (2.0,) * 18 + (1.0,)
    cfg = StreamConfig(
        local=str(tmp_path), family="qwen3", data_type="messages", sft_mask_mode="manual", message_mask=mask
    )
    row = dict(sample_id="s", messages=[u, a, tool, dict(role="assistant", content="4")])
    from titaninfra.data.grain_documents import RawRow, process_window

    with pytest.raises(ValueError, match="completed current-policy"):
        verified_sft_record(rollout, row, cfg, tok, seq_len=128)
    from titaninfra.rl.sft_replay import _verify_tool_exchange

    _verify_tool_exchange(r, c, a, tool)
    for key, value in (("id", "bad"), ("name", "other"), ("input", {"x": 3})):
        with pytest.raises(ValueError, match="call"):
            _verify_tool_exchange(r, c, dict(a, blocks=[dict(a["blocks"][0], **{key: value})]), tool)
    for bad in [
        dict(tool, tool_call_id="bad"),
        dict(tool, blocks=[]),
        dict(tool, blocks=tool["blocks"] * 2),
        dict(tool, blocks=[dict(tool["blocks"][0], tool_use_id="bad")]),
    ]:
        with pytest.raises(ValueError, match="receipt"):
            _verify_tool_exchange(r, c, a, bad)
    final = dict(role="assistant", content="4")
    wire = "4<|im_end|>"
    if thought:
        final = dict(role="assistant", blocks=[dict(type="thinking", text="two plus two"), dict(type="text", text="4")])
        wire = "<think>\ntwo plus two\n</think>\n\n4<|im_end|>"
    candidate = dict(row, messages=[u, a, tool, final])
    out = process_window([RawRow("r", 0, candidate)], cfg, tok, seq_len=128, epoch=0, start_ordinal=0)[0]
    assert out.reason is None
    doc = out.document
    assert tuple(x[0] for x in doc[:45]) == tuple(bridge.prompt.token_ids)
    assert doc[31] == (198, 198, 1.0)
    assert all(x[1] == -100 for x in doc[32:45])
    final_ids = tuple(tok.encode(wire, add_special_tokens=False))
    assert tuple(x[0] for x in doc[45:-1]) == (() if thought else (151667, 271, 151668, 271)) + final_ids
    assert doc[-1] == (198, 198, 1.0)
    last = Completion(
        final_ids,
        (-0.5,) * len(final_ids),
        "stop",
        2,
        dict(role="assistant", content=r.parse_completion(final_ids, "stop").content),
        "final",
        stop_reason=151645,
    )
    complete = apply_message_mask(
        Rollout(
            "s",
            2,
            RolloutStatus.COMPLETED,
            (
                Turn(c, prompt, query_start=0),
                Turn(last, bridge.prompt.token_ids, bridge.prefix_len, bridge.action, query_start=0),
            ),
        ),
        r,
        mask,
    )
    from titaninfra.rl.training import rollout_to_training_sample

    sample = rollout_to_training_sample(complete, 1.0)
    assert not sample.loss_mask[31:45].any()
    assert sample.loss_mask.sum() == 19 + len(final_ids)

    return complete, candidate, cfg, sample


@pytest.mark.parametrize("thought", [False, True])
def test_tool_boundary(tok, tmp_path, thought):
    import json
    from copy import deepcopy

    from titaninfra.data.grain_documents import RawRow, process_window

    complete, candidate, cfg, sample = tool_case(tok, tmp_path, thought)
    saved = verified_sft_record(complete, candidate, cfg, tok, seq_len=128)
    wire_row = json.loads(json.dumps(saved))
    assert verified_sft_record(complete, wire_row, cfg, tok, seq_len=128) == saved

    def read(row):
        return process_window([RawRow("r", 0, row)], cfg, tok, seq_len=128, epoch=0, start_ordinal=0)[0]

    result = read(wire_row)
    assert result.reason is None and len(result.document) == (55 if thought else 47)
    assert result.document == [
        (int(i), int(i) if m else -100, float(w))
        for i, m, w in zip(sample.token_ids, sample.loss_mask, sample.loss_weight, strict=True)
    ]
    assert result.document[31] == (198, -100, 0.0)
    for key in [
        "prompt_token_ids",
        "completion_token_ids",
        "loss_weights",
        "stop_reason",
        "prompt_prefix_len",
        "policy_version",
        "query_start",
    ]:
        bad = deepcopy(saved)
        ev = bad["rl_replay"][1]
        if isinstance(ev[key], list):
            ev[key][0] += 1
        else:
            ev[key] += 1
        with pytest.raises(ValueError):
            verified_sft_record(complete, bad, cfg, tok, seq_len=128)
        assert read(bad).reason is not None
    for i, k, v in [(1, "id", "forged"), (1, "input", {"x": 3}), (2, "text", "5"), (2, "tool_use_id", "wrong")]:
        bad = deepcopy(saved)
        bad["messages"][i]["blocks"][0][k] = v
        with pytest.raises(ValueError):
            verified_sft_record(complete, bad, cfg, tok, seq_len=128)
        assert read(bad).reason is not None


@pytest.mark.parametrize("thought", [False, True])
def test_replay_length(tok, tmp_path, thought):
    from titaninfra.data.grain_documents import RawRow, process_window

    complete, candidate, cfg, sample = tool_case(tok, tmp_path, thought)
    cfg = cfg.model_copy(update={"pack_strategy": type(cfg.pack_strategy)("full_sample")})
    size = len(sample.token_ids) - 1
    saved = verified_sft_record(complete, candidate, cfg, tok, seq_len=128)

    def read(n, stream):
        return process_window([RawRow("r", 0, saved)], stream, tok, seq_len=n, epoch=0, start_ordinal=0)[0]

    fallback = cfg.model_copy(update={"family": None, "tokenizer_name": "qwen3", "pack_strategy": "no_pack"})
    exact = read(size, cfg)
    assert exact.reason is None and read(size, fallback).document == exact.document
    for stream in (cfg, fallback):
        assert read(size - 1, stream).reason == "overlength"


def observation_case(tok, tmp_path, thought):
    from titaninfra.config import MessageRolloutConfig
    from titaninfra.rl.environments.message import run_message_rollout
    from titaninfra.rl.training import rollout_to_training_sample

    r = FamilyMessageRenderer(tok, "qwen3")
    mask = MessageMaskConfig(history_scope="last_user_turn", type_overrides={"tool_use": 2.0})
    user = dict(role="user", content="2+2?")
    outputs = iter(
        [
            '<tool_call>\n{"name": "sum", "arguments": {"x": 2}}\n</tool_call><|im_end|>',
            ("<think>\ntwo plus two\n</think>\n\n" if thought else "") + "4<|im_end|>",
        ]
    )

    async def generate(request_id, ids, **kwargs):
        tokens = tuple(tok.encode(next(outputs), add_special_tokens=False))
        return Completion(
            tokens,
            (-0.5,) * len(tokens),
            "stop",
            2,
            dict(role="assistant", content=r.parse_completion(tokens, "stop").content),
            request_id,
            stop_reason=tokens[-1],
        )

    env = LocalToolEnv("sum", lambda args: str(args["x"] + 2))
    rollout = asyncio.run(
        run_message_rollout(
            Sample("s", (user,)),
            environment=env,
            renderer=r,
            generate_ids_fn=generate,
            request_id_prefix="query",
            policy_version=2,
            config=MessageRolloutConfig(max_turns=2, message_mask=mask),
        )
    )
    assert rollout.status == RolloutStatus.COMPLETED
    assert [t.query_start for t in rollout.turns] == [0, 0]
    assert [len(t.prompt_token_ids) for t in rollout.turns] == [12, 53]
    assert rollout.turns[1].prompt_prefix_len == 31
    call = r.parse_completion(rollout.turns[0].completion.token_ids, "stop").message.blocks[0]
    action = dict(role="assistant", blocks=[dict(type="tool_use", id=call.id, name=call.name, input=call.input)])
    tool = dict(role="tool", tool_call_id=call.id, blocks=[dict(type="tool_result", text="4", tool_use_id=call.id)])
    final = (
        dict(role="assistant", content="4")
        if not thought
        else dict(role="assistant", blocks=[dict(type="thinking", text="two plus two"), dict(type="text", text="4")])
    )
    row = dict(sample_id="s", messages=[user, action, tool, dict(role="user", content="Observation:"), final])
    cfg = StreamConfig(
        local=str(tmp_path),
        family="qwen3",
        data_type="messages",
        sft_mask_mode="manual",
        message_mask=mask,
        pack_strategy="full_sample",
    )
    return rollout, row, cfg, rollout_to_training_sample(rollout, 1.0)


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
@pytest.mark.parametrize("thought", [False, True])
@pytest.mark.parametrize("factory", [tool_case, observation_case])
def test_replay_loader(tok, tmp_path, thought, fmt, factory):
    import json
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_sources import IndexedSource
    from titaninfra.engine.grain import Processor

    complete, candidate, cfg, sample = factory(tok, tmp_path, thought)
    size = len(sample.token_ids) - 1
    path = tmp_path / ("data." + fmt)
    cfg = cfg.model_copy(
        update={"local": str(path), "stream_id": "q", "pack_strategy": type(cfg.pack_strategy)("full_sample")}
    )
    row = verified_sft_record(complete, candidate, cfg, tok, seq_len=size)
    if fmt == "jsonl":
        path.write_text(json.dumps(row) + "\n")
    else:
        table = pa.Table.from_pylist([{k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}])
        if fmt == "parquet":
            pq.write_table(table, path)
        else:
            import lance

            lance.write_dataset(table, str(path))
    assert "rl_replay" in IndexedSource.from_stream(cfg)[0].data
    root = os.environ["QWEN3_TOKENIZER_DIR"]
    loader = GrainLoader.Config(
        streams=[cfg],
        processors=[Processor(root, True)],
        asset_files=[(str(Path(root) / "tokenizer.json"),)],
        label_vocab_size=152064,
        steps=1,
        shuffle=False,
        lookahead=1,
    ).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=size,
        num_tokens_per_microbatch=size,
    )
    try:
        info = loader.prepare_step()
        it = iter(loader)
        batch = next(it)
        assert info.global_loss_tokens == int(sample.loss_mask.sum())
        assert info.global_input_tokens == size
        assert batch.input.tolist() == sample.token_ids[:-1].tolist()
        assert batch.labels.tolist() == [
            int(i) if m else -100 for i, m in zip(sample.token_ids[1:], sample.loss_mask[1:], strict=True)
        ]
        assert batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == sample.loss_weight[1:].tolist()
        assert batch.labels[-1] == 151645 and batch.labels[30] == -100
        loader.commit(info.step)
    finally:
        loader.close()


@pytest.mark.parametrize("thought", [False, True])
def test_observation(tok, tmp_path, thought):
    from copy import deepcopy

    from titaninfra.data.grain_documents import RawRow, process_window

    r, row, cfg, s = observation_case(tok, tmp_path, thought)
    size = 62 if thought else 54
    saved = verified_sft_record(r, row, cfg, tok, seq_len=size)
    assert saved["messages"][3]["user_query"] is False and "user_query" not in row["messages"][3]
    assert verified_sft_record(r, saved, cfg, tok, seq_len=size) == saved

    def read(x, n=size):
        return process_window([RawRow("r", 0, x)], cfg, tok, seq_len=n, epoch=0, start_ordinal=0)[0]

    assert read(saved, size - 1).reason == "overlength"
    doc = read(saved).document
    assert len(doc) == size + 1
    assert doc == [
        (int(i), int(i) if m else -100, float(w))
        for i, m, w in zip(s.token_ids, s.loss_mask, s.loss_weight, strict=True)
    ]
    assert not s.loss_mask[31:53].any() and s.loss_mask.sum() == (29 if thought else 21)
    assert s.loss_weight.sum() == (47 if thought else 39)
    for field, value in [("content", "other"), ("user_query", True), ("user_query", None)]:
        bad = deepcopy(saved)
        if value is None:
            del bad["messages"][3][field]
        else:
            bad["messages"][3][field] = value
        with pytest.raises(ValueError):
            verified_sft_record(r, bad, cfg, tok, seq_len=size)
        assert read(bad).reason is not None
    bad = deepcopy(saved)
    bad["messages"][2]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError):
        verified_sft_record(r, bad, cfg, tok, seq_len=size)
    assert read(bad).reason is not None
    bad = deepcopy(saved)
    del bad["rl_replay"][1]["query_start"]
    assert read(bad).reason is not None
