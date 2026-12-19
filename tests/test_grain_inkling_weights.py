import base64
import io
from pathlib import Path

import pytest
from PIL import Image

from examples.inkling2_loop import build_config
from titaninfra.data.grain_documents import _document
from titaninfra.engine.grain import Processor


@pytest.fixture(scope="module")
def tokenizer():
    return Processor(str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"), True)()


@pytest.mark.parametrize("key", ["blocks", "content"])
@pytest.mark.parametrize("mode, visual", [("sft", False), ("vision-sft", False), ("vision-sft", True)])
def test_mini_supervision(tmp_path, tokenizer, key, mode, visual):
    root = Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"
    _, _, streams = build_config(
        mode, hf_path=str(root), data=str(tmp_path), output=str(tmp_path), seq_len=2048, check_data=True
    )
    cfg = streams[0]
    user = [dict(type="text", text="question")]
    if visual:
        buf = io.BytesIO()
        Image.new("RGB", (41, 43)).save(buf, "PNG")
        user.append(dict(type="image", source=dict(type="base64", data=base64.b64encode(buf.getvalue()).decode())))

    def encode(policy, weight, block=None):
        answer = dict(type="text", text="answer")
        if block is not None:
            answer["weight"] = block
        row = {
            "messages": [
                {"role": "user", key: user},
                {"role": "assistant", key: [answer], "weight": weight},
                {"role": "user", key: [dict(type="text", text="again")]},
                {"role": "assistant", key: [dict(type="text", text="done")], "weight": 1.0},
            ]
        }
        d = _document(row, cfg.model_copy(update={"sft_mask_mode": policy}), tokenizer, 4096, 0)
        if visual:
            assert d.images[0].shape[0] == 4
            return d.tokens
        return d

    def unpack(tokens):
        return [(x[0], x[1], x[2] if len(x) == 3 else float(x[1] != -100)) for x in tokens]

    auto = unpack(encode("auto", 0.5))
    manual = unpack(encode("manual", 0.5))
    scaled = unpack(encode("manual", 0.5, 0.25))
    assert [x[:2] for x in auto] == [x[:2] for x in manual] == [x[:2] for x in scaled]
    stop = next(i for i, x in enumerate(auto) if x[0] == 200006 and x[1] != -100)
    assert auto[stop][2] == 1 and manual[stop][2] == scaled[stop][2] == 0.5
    assert any(x[1] != -100 for x in auto[:stop])
    for i, (_, label, _) in enumerate(auto[:stop]):
        assert manual[i][2] == (0.5 if label != -100 else 0.0)
        assert scaled[i][2] == (0.125 if label != -100 else 0.0)
    for policy in ("auto", "manual"):
        zero = unpack(encode(policy, 0.0))
        assert [x[0] for x in zero] == [x[0] for x in auto]
        assert all(x[1:] == (-100, 0.0) for x in zero[: stop + 1])
        assert zero[stop + 1 :] == auto[stop + 1 :]
    print(mode, visual, key, len(auto), stop, [x[2] for x in scaled if x[1] != -100])
