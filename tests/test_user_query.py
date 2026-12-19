import msgspec
import pytest

from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.loss_policy import masked_messages
from titaninfra.data.sft.message_converter import to_ir_messages
from titaninfra.data.sft.normalize import from_sft_sample


def sample():
    return [
        dict(role=r, content=c)
        for r, c in [("user", "query"), ("assistant", "action"), ("user", "observation"), ("assistant", "final")]
    ]


@pytest.mark.parametrize("flag", [False, True, None])
def test_round_trip(flag):
    messages = sample()
    if flag is not None:
        messages[2]["user_query"] = flag
    blocks = to_ir_messages(messages)
    if flag is not None:
        blocks[2]["user_query"] = flag
    wire = msgspec.json.decode(msgspec.json.encode(decode_sample(msgspec.json.encode(dict(messages=blocks)))))[
        "messages"
    ]
    assert wire[2].get("user_query") is flag
    assert all("user_query" not in m for i, m in enumerate(wire) if i != 2 or flag is None)
    for view in (messages, to_ir_messages(messages), blocks, wire):
        normalized = from_sft_sample(dict(messages=view))
        assert normalized.messages[2].user_query is flag
        assert normalized.messages[1].turn_role == ("current" if flag is False else "history")
        scoped, _ = masked_messages(view, MessageMaskConfig(history_scope="last_user_turn"), None)
        assert [m.get("weight") != 0 for m in scoped] == [False, flag is False, False, True]


@pytest.mark.parametrize("index,value", [(2, 1), (2, 0), (2, "false"), (2, None), (1, False), (1, True)])
def test_invalid(index, value):
    ms = to_ir_messages(sample())
    ms[index]["user_query"] = value
    for fn in [
        lambda: decode_sample(msgspec.json.encode(dict(messages=ms))),
        lambda: to_ir_messages(ms),
        lambda: from_sft_sample(dict(messages=ms)),
        lambda: masked_messages(ms, MessageMaskConfig(), None),
    ]:
        with pytest.raises(ValueError, match="user_query"):
            fn()
