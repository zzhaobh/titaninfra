"""An action keeps its original text and token boundaries across post-training."""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from tests.multimodal.test_inkling2_loop import image
from tests.rl.vllm_response_support import _config, _FakeTransport, _tokens_response
from tests.sft.test_inkling2_loop import roundtrip
from titaninfra import MessageCenter
from titaninfra.config import MessageMaskConfig, ResolutionPolicy, StreamConfig
from titaninfra.data.native_documents import _make_messages_doc_iter
from titaninfra.data.schema import ActionBlock
from titaninfra.data.sft.dispatch import finish_tokenize_sample, prepare_tokenize_sample, tokenize_sample
from titaninfra.data.sft.segment import SegKind
from titaninfra.recipes import ActionRecipe
from titaninfra.recipes.action.assets import asset_hashes, bind_override, copy_override, read_override
from titaninfra.recipes.action.portable import encoder_hashes, export_native_encoder
from titaninfra.recipes.action.protocol import PROTOCOLS
from titaninfra.recipes.action.vocabulary import prepare_vocab_override
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.message_mask import apply_message_mask
from titaninfra.rl.sft_replay import verified_sft_record
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

MINI = "inkling2_loop"
OPEN = "<|content_action|>"
FIXTURES = Path(__file__).parents[1] / "fixtures/tokenizers"
USER = {"role": "user", "content": "Move the gripper."}
ONLY = {"supervise_only": ["action"]}


def _source(root, family):
    src = root / "original"
    shutil.copytree(FIXTURES / family, src)
    n, m = (201024, 200058) if family == MINI else (151936, 151936)
    config = dict(model_type=family)
    if family == MINI:
        config["text_config"] = dict(vocab_size=n, unpadded_vocab_size=m)
    else:
        config["vocab_size"] = n
    (src / "config.json").write_text(json.dumps(config))
    profile = PROTOCOLS[family]
    save_file({
        profile.embedding_key: torch.arange(n * 2, dtype=torch.float32).reshape(n, 2),
        profile.head_key: torch.arange(m * 2, dtype=torch.float32).reshape(m, 2) + 1,
    }, src / "model.safetensors")
    return src


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("actions")
    recipe = ActionRecipe(family=MINI, reserved_ids={OPEN: 200007})
    return recipe.prepare(_source(root, MINI), root / "slot").path


def _row(*actions):
    return {"messages": [USER, {"role": "assistant", "blocks": list(actions)}]}


def _action(text, **kwargs):
    return {"type": "action", "text": text, **kwargs}


def test_recipe_is_local_and_original_sft_and_rl_are_unchanged(mini):
    original = mini.parent / "original"
    recipe = ActionRecipe(family=MINI, reserved_ids={OPEN: 200007})
    model = recipe.attach(mini)
    assert model.train_options["initial_load_path"] == str(mini)
    assert model.stream_options["message_mask"] == model.rollout_options["message_mask"]
    assert model.stream_options["message_mask"].supervise_only == ["action"]
    with pytest.raises(ValueError, match="recipe"):
        ActionRecipe(family=MINI).attach(mini)
    assert not (mini / "chat_template.jinja").exists()
    assert (original / "chat_template.jinja").is_file()
    assert read_override(original) is None
    assert "supervise_only" not in MessageMaskConfig().model_dump()
    base = MessageCenter.from_pretrained(original, family=MINI)
    custom = model.message_center()
    row = _row(dict(type="text", text="hello"))
    raw = tokenize_sample(row, base.tokenizer, MINI)
    extended = tokenize_sample(row, custom.tokenizer, MINI)
    assert (raw.input_ids, raw.labels) == (extended.input_ids, extended.labels)
    assert base.render([USER]).token_ids == custom.render([USER]).token_ids
    assert base.tokenizer.convert_ids_to_tokens(200007) == "<|unused_200007|>"
    assert base.decode((200001, 200004, 200010, 200006), finish_reason="stop").token_spans == ()
    assert not (original / "encoding").exists()


def test_action_recipe_fails_closed_on_partial_or_changed_assets(mini, tmp_path):
    recipe = ActionRecipe(family=MINI, reserved_ids={OPEN: 200007})
    copy = tmp_path / "broken"
    shutil.copytree(mini, copy)
    parser = copy / "encoding/recipes/action/parsing.py"
    parser.write_text("# incompatible parser")
    with pytest.raises(ValueError, match="portable encoder changed"):
        recipe.attach(copy)
    parser.unlink()
    with pytest.raises(ValueError, match="portable encoder changed"):
        recipe.attach(copy)
    shutil.rmtree(copy / "encoding")
    with pytest.raises(ValueError, match="missing its portable encoder"):
        recipe.attach(copy)
    (copy / "vocab_override.json").unlink()
    with pytest.raises(ValueError, match="missing action recipe manifest"):
        MessageCenter.from_pretrained(copy, family=MINI)


def test_recipe_rejects_manifest_drift_even_if_the_tokenizer_is_unchanged(mini, tmp_path):
    plan = read_override(mini)
    copy_override(mini, tmp_path, plan)
    manifest = tmp_path / "vocab_override.json"
    manifest.write_text(json.dumps(dict(plan, ids={OPEN: 200009})))
    with pytest.raises(ValueError, match="IDs disagree"):
        read_override(tmp_path)
    manifest.write_text(json.dumps(dict(plan, output=plan["input"])))
    with pytest.raises(ValueError, match="dimensions"):
        read_override(tmp_path)


@pytest.mark.parametrize("family", sorted(PROTOCOLS))
def test_portable_encoder_pins_its_config_dependencies(family, tmp_path):
    expected = encoder_hashes(family)
    assert {"config/__init__.py", "config/_base.py", "config/message_mask.py"} <= expected.keys()
    image_sources = {"config/image_budget.py", "data/budget.py"}
    assert image_sources.intersection(expected) == (image_sources if family == MINI else set())
    export_native_encoder(tmp_path, family=family, expected=expected)

    code = """
import sys
from pathlib import Path
sys.modules["titaninfra"] = sys.modules["torchtitan"] = None
sys.path.insert(0, str(Path.cwd()))
from encoding.config import MessageMaskConfig
from encoding.data.sft.loss_policy import masked_messages

mask = MessageMaskConfig(type_overrides={"action": 0.5})
_, weights = masked_messages([], mask, None)
assert weights == {"action": 0.5}
if sys.argv[1] == "inkling2_loop":
    from encoding.config import ImageBudgetConfig, Inkling2ImageBudgetConfig
    from encoding.data.native_encoder import image_options

    budget = Inkling2ImageBudgetConfig()
    assert isinstance(budget, ImageBudgetConfig)
    assert image_options(sys.argv[1], budget, 4096) == (budget, 4096)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, family], cwd=tmp_path, check=True, timeout=30)


def test_safetensors_bundle_is_standalone(mini, tmp_path):
    # Running in isolated mode prevents a source checkout from hiding missing files.
    copy = tmp_path / "relocated"
    shutil.copytree(mini, copy)
    expected = MessageCenter.from_pretrained(mini).render([USER]).token_ids
    code = """
import json, sys
from pathlib import Path
sys.modules["titaninfra"] = None
sys.modules["torchtitan"] = None
sys.path.insert(0, str(Path.cwd()))
from encoding import load_encoder
enc = load_encoder()
messages = json.loads(sys.argv[1])
expected = json.loads(sys.argv[2])
assert enc.encode_messages(messages) == expected
assert enc.apply_chat_template(messages, add_generation_prompt=True) == expected
answer = [200001, 200007] + enc.tokenizer.encode("3,4", add_special_tokens=False) + [200010, 200006]
result = enc.verify_action(messages, answer, finish_reason="stop")
assert result.parsed.content == "3,4"
row = messages + [dict(role="assistant", blocks=[dict(type="action", text="3,4")])]
assert enc.apply_chat_template(row) == expected + answer
assert enc.decode_completion(answer, finish_reason="stop").content == "3,4"
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, json.dumps([USER]), json.dumps(expected)],
        cwd=copy, check=True, timeout=90,
    )


def test_reserved_slot_and_append_do_not_confuse_embedding_with_head(mini, tmp_path):
    src = mini.parent / "original"
    baseline = asset_hashes(src)
    old = load_file(src / "model.safetensors")
    assert read_override(mini)["ids"] == {OPEN: 200007}
    for name, tensor in load_file(mini / "model.safetensors").items():
        assert torch.equal(old[name], tensor)
    dest = prepare_vocab_override(src, tmp_path / "append", family=MINI, extra_tokens=("<|grip|>",))
    plan = read_override(dest, MINI)
    assert plan["ids"] == {OPEN: 200058, "<|grip|>": 200059}
    spec = SimpleNamespace(
        vocab_size=201024, tok_embeddings=SimpleNamespace(num_embeddings=201024),
        lm_head=SimpleNamespace(out_features=200058),
    )
    bind_override(spec, MINI, dest)
    assert (spec.vocab_size, spec.lm_head.out_features) == (201024, 200060)
    tensors = load_file(dest / "model.safetensors")
    for name, tensor in tensors.items():
        assert torch.equal(tensor[:200058], old[name][:200058])
        assert tensor.shape[0] == (200060 if name == "lm_head.weight" else 201024)
    assert asset_hashes(src) == baseline
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    copy_override(dest, checkpoint, plan)
    center = MessageCenter.from_pretrained(checkpoint, family=MINI)
    assert center.tokenizer.encode(OPEN, add_special_tokens=False) == [200058]
    assert center.tokenizer.convert_tokens_to_ids("<|unused_200054|>") == 200054
    (checkpoint / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        MessageCenter.from_pretrained(checkpoint, family=MINI)


@pytest.mark.parametrize("invalid", [200054, 200006, 200004, 199999, 199998, 200058])
def test_protect_protocol_and_image_ids(mini, invalid, tmp_path):
    with pytest.raises(ValueError, match="reserved|protected"):
        prepare_vocab_override(mini.parent / "original", tmp_path / "bad", family=MINI, reserved_ids={OPEN: invalid})
    assert not (tmp_path / "bad").exists()


def test_forced_action_prefix_and_strict_mask(mini):
    tok = MessageCenter.from_pretrained(mini, family=MINI).tokenizer
    text = dict(type="text", text="context", weight=1.0)
    row = _row(text, _action("1,2;", weight=0), _action("3,4"))
    joined = _row(text, _action("1,2;3,4"))
    direct = tokenize_sample(row, tok, MINI, loss_config=ONLY)
    assert direct.input_ids == tokenize_sample(joined, tok, MINI).input_ids
    assert direct.input_ids.count(200007) == direct.input_ids.count(200006) == 1
    assert [i for i in direct.labels if i != -100] == tok.encode("3,4", add_special_tokens=False)
    split = finish_tokenize_sample(prepare_tokenize_sample(row, tok, MINI, loss_config=ONLY), tok, None)
    assert (split.input_ids, split.labels) == (direct.input_ids, direct.labels)
    with pytest.raises(ValueError, match="boundary"):
        tokenize_sample(_row(_action("h", weight=0), _action("ello")), tok, MINI, loss_config=ONLY)
    with pytest.raises(ValueError, match="no supervised target"):
        tokenize_sample(_row(text, _action("a", weight=0)), tok, MINI, loss_config=ONLY)
    with pytest.raises(ValueError, match="assistant"):
        tokenize_sample({"messages": [{"role": "user", "blocks": [_action("x")]}]}, tok, MINI)
    with pytest.raises(ValueError, match="action"):
        tokenize_sample(_row(_action("")), tok, MINI)
    with pytest.raises(ValueError, match="action"):
        tokenize_sample(row, tok, "llama3")
    with pytest.raises(ValueError, match="special token"):
        tokenize_sample(row, AutoTokenizer.from_pretrained(FIXTURES / MINI, local_files_only=True), MINI)


def _rollout(center, messages, ids):
    prompt = center.render(messages)
    answer = dict(role="assistant", content="3,4")
    c = Completion(ids, (-0.5,) * len(ids), "stop", 2, answer, "req", stop_reason=ids[-1])
    turn = Turn(c, tuple(prompt.token_ids), images=tuple(prompt.multimodal or ()))
    raw = Rollout("sample", 2, RolloutStatus.COMPLETED, (turn,))
    rollout = apply_message_mask(raw, center.renderer, MessageMaskConfig(**ONLY))
    assert rollout.turns[0].completion is c
    assert rollout.turns[0].completion.behavior_logprobs == (-0.5,) * len(ids)
    return rollout


def test_image_action_replay_and_inference_without_jinja(mini, tmp_path, monkeypatch):
    center = MessageCenter.from_pretrained(mini, family=MINI)
    tok = center.tokenizer
    monkeypatch.setattr(tok, "apply_chat_template", lambda *a, **kw: pytest.fail("unexpected Jinja"))
    views = [image(256, 256) for _ in range(4)]
    messages = [{"role": "user", "blocks": [*views, {"type": "text", "text": USER["content"]}]}]
    payload = tok.encode("3,4", add_special_tokens=False)
    ids = (200001, 200007, *payload, 200010, 200006)
    reply = center.verify_action(messages, ids, finish_reason="stop")
    assert reply.parsed.message.blocks == [ActionBlock("3,4")]
    assert reply.prompt.token_ids.count(200054) == 4 * 49
    rollout = _rollout(center, messages, ids)
    assert rollout.turns[0].token_scales == (0.0, 1.0, *(1.0 for _ in payload), 0.0, 0.0)
    cfg = StreamConfig(
        local=str(tmp_path), stream_id="test", family=MINI, tokenizer_name=MINI, data_type="messages",
        message_mask=ONLY, resolution_policy=ResolutionPolicy(), pack_strategy="full_sample",
    )
    row = dict(sample_id="sample", messages=[*messages, dict(role="assistant", content="3,4")])
    replay = verified_sft_record(rollout, row, cfg, tok, seq_len=512)
    assert verified_sft_record(rollout, replay, cfg, tok, seq_len=512) == replay
    (doc,) = _make_messages_doc_iter(roundtrip(tmp_path, [replay]), tok, cfg, 512, image_decode_workers=1)
    assert [t[1] for t in doc.tokens if t[1] != -100] == [200007, *payload]
    with pytest.raises(ValueError, match="complete"):
        center.verify_action(messages, ids[:-2], finish_reason="length")
    with pytest.raises(ValueError, match="envelope"):
        center.decode(ids[:-2] + (200006,), finish_reason="stop")


def test_vllm_token_request(mini):
    center = MessageCenter.from_pretrained(mini, family=MINI)
    ids = (200001, 200007, *center.tokenizer.encode("3,4", add_special_tokens=False), 200010, 200006)
    body = _tokens_response(ids, [-0.5] * len(ids), stop_reason=200006)
    transport = _FakeTransport(HttpResponse(status=200, headers={}, body=json.dumps(body).encode()))
    reply = asyncio.run(center.generate(
        [USER], config=_config(), request_id="req-1", verify_action=True, transport=transport,
    ))
    assert reply.token_ids == ids
    (sent,) = transport.requests
    assert sent["path"] == "/inference/v1/generate"
    assert sent["json_body"]["token_ids"] == list(reply.prompt.token_ids)
    assert sent["json_body"]["sampling_params"]["stop_token_ids"] == [200006]


def test_qwen3_delimiters_are_native_and_atomic(tmp_path):
    family = "qwen3"
    output = prepare_vocab_override(_source(tmp_path, family), tmp_path / "prepared", family=family)
    center = MessageCenter.from_pretrained(output, family=family)
    tok = center.tokenizer
    row = _row(_action("3,4"))
    encoded = tokenize_sample(row, tok, family, loss_config=ONLY)
    wanted = tok.encode("<action>3,4</action>", add_special_tokens=False)
    assert [label for label in encoded.labels if label != -100] == wanted
    ids = tuple(tok.encode("<think>\n\n</think>\n\n<action>3,4</action><|im_end|>", add_special_tokens=False))
    result = center.verify_action([USER], ids, finish_reason="stop")
    assert result.parsed.message.blocks[-1] == ActionBlock("3,4")
    (span,) = [span for span in result.parsed.token_spans if span.kind is SegKind.ACTION]
    rollout = _rollout(center, [USER], ids)
    assert list(ids[span.start:span.end]) == wanted
    assert sum(rollout.turns[0].token_scales) == len(wanted)
