"""A sealed Mini v0 draw re-enters the ordinary image environment and native vLLM decoder."""

import base64
import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from recipes.inkling2_mini.grpo import geometry3k_config
from tests.rl.test_inkling_base_renderer import Tokenizer, question
from tests.rl.test_mini_image_request_ids import _ACTION, _IDS, _expected, _Wire
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.environments.renderer import renderer_for_family
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.fixed_actions import FixedActions
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import RolloutStatus, Sample

_B = "b" * 64


def _pin(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return FixedActions(str(path), hashlib.sha256(raw).hexdigest(), _B)


async def _draw(tmp_path):
    config = geometry3k_config(path="/dataset", train_ids=_IDS[:4], output=str(tmp_path))
    renderer = renderer_for_family(Tokenizer(), "inkling2_loop")
    wire = _Wire(renderer)
    client = VLLMGenerateClient(
        config.generator_for_replica().model_copy(update={"seed": 134}),
        transport=wire,
        expert_replay=config.algorithm.expert_replay,
    )
    (image,) = wire.prompt.multimodal
    rows = []
    for i in range(16):
        key, _ = _expected(0, *divmod(i, 4))
        payload = client._build_payload(
            key, list(wire.prompt.token_ids), None, cache_salt=f"inkling2-r3:{i:032x}", images=(image,)
        )
        payload["request_id"] = f"mini-fixed-v1.{i:032x}.{key}"
        response = await wire.request("POST", "/inference/v1/generate", json_body=payload)
        rows.append(
            dict(
                sample_id=_IDS[i // 4],
                request_id=key,
                image_sha256=image.digest,
                grid_thw=list(image.grid_thw),
                request=payload,
                response=json.loads(response.body),
            )
        )
    data = dict(
        format="mini-base-fixed-actions-v1",
        purpose="fixed_action_probe",
        receipt_sha256=_B,
        policy_version=0,
        rows=rows,
    )
    return config, renderer, wire, data


@pytest.mark.asyncio
async def test_fixed_draw_uses_native_rollout_reward_routes_and_distinct_sampling_seed(tmp_path, monkeypatch):
    config, renderer, wire, data = await _draw(tmp_path)
    fixed = _pin(tmp_path / "fixed.json", data)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    factory = monarch.RolloutServiceFactory(config, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    for i in reversed(range(4)):
        source = fixed.build(config, renderer, receipt_sha256=_B, worker_index=i)
        with pytest.raises(ValueError, match="incomplete"):
            source.verify_complete()
        group = await factory.build(generator=source).run_group(
            Sample(_IDS[i], tuple(question()), {"answer": "4"}), f"g1-{i}", 4, 0
        )
        source.verify_complete()
        assert len(group.rollouts) == 4
        for j, rollout in enumerate(group.rollouts):
            key, online_seed = _expected(0, i, j)
            c = rollout.turns[0].completion
            assert (c.request_id, c.policy_version, c.cached_tokens) == (key, 0, 0)
            assert c.sampling_seed == online_seed ^ 42 ^ 134
            assert c.wall_time_ms is None and list(c.token_ids) == _ACTION
            assert c.behavior_logprobs == (-0.25,) * len(_ACTION)
            assert c.weight_version_spans == ((0, len(_ACTION), 0),)
            assert rollout.reward.reward == 1.0
            sample = rollout_to_training_sample(rollout, 1.0)
            np.testing.assert_array_equal(sample.routed_experts, wire.ordered(key))
            assert sample.images[0].hash_value == wire.prompt.multimodal[0].digest
        with pytest.raises(ValueError, match="slot"):
            await source.generate(key, wire.prompt.token_ids, images=wire.prompt.multimodal)
    assert config.generator.seed == 42


@pytest.mark.asyncio
async def test_length_action_is_consumed_but_never_scored_or_admitted(tmp_path, monkeypatch):
    config, renderer, wire, data = await _draw(tmp_path)
    choice = data["rows"][0]["response"]["choices"][0]
    tokens = [*_ACTION[:-1], *([65] * (3585 - len(_ACTION)))]
    routes = np.broadcast_to(np.arange(8, dtype=np.uint8), (len(wire.prompt.token_ids) + len(tokens) - 1, 48, 8))
    stream = io.BytesIO()
    np.save(stream, routes, allow_pickle=False)
    choice.update(
        finish_reason="length",
        stop_reason=None,
        token_ids=tokens,
        routed_experts=base64.b64encode(stream.getvalue()).decode(),
        logprobs={"content": [{"token_id": token, "logprob": -0.25} for token in tokens]},
        weight_versions=[{"start": 0, "end": len(tokens), "version": "default"}],
    )
    source = _pin(tmp_path / "fixed.json", data).build(config, renderer, receipt_sha256=_B, worker_index=0)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    factory = monarch.RolloutServiceFactory(config, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    group = await factory.build(generator=source).run_group(
        Sample(_IDS[0], tuple(question()), {"answer": "4"}), "g1-0", 4, 0
    )
    source.verify_complete()
    cut = group.rollouts[0]
    assert cut.status is RolloutStatus.TRUNCATED_MAX_LENGTH and cut.reward is None
    assert cut.turns[0].completion.token_ids == tuple(tokens)
    assert group.candidate_indices == (1, 2, 3)


@pytest.mark.asyncio
async def test_fixed_rejects_other_draw_receipt_worker_and_reordered_or_reused_actions(tmp_path):
    config, renderer, wire, data = await _draw(tmp_path)
    path = tmp_path / "fixed.json"
    fixed = _pin(path, data)
    with pytest.raises(ValueError):
        fixed.build(config, renderer, receipt_sha256="d" * 64, worker_index=0)
    with pytest.raises(ValueError):
        fixed.build(
            geometry3k_config(path="/dataset", train_ids=_IDS, output=str(tmp_path)),
            renderer,
            receipt_sha256=_B,
            worker_index=0,
        )
    source = fixed.build(config, renderer, receipt_sha256=_B, worker_index=1)
    with pytest.raises(ValueError, match="slot"):
        await source.generate(data["rows"][0]["request_id"], wire.prompt.token_ids, images=wire.prompt.multimodal)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        fixed.build(config, renderer, receipt_sha256=_B, worker_index=0)
    rows = data["rows"]
    # The v1 capture binds exactly one 16-action draw, independent of reusable accounting.
    for altered in ({"format": "mini-base-fixed-actions-v2"}, {"rows": rows[:-1]}, {"rows": rows + rows[:1]}):
        with pytest.raises(ValueError, match="sealed v0 fixed action probe with 16 actions"):
            _pin(path, {**data, **altered}).build(config, renderer, receipt_sha256=_B, worker_index=0)
    for altered in (
        {"purpose": "screen"},
        {"policy_version": 1},
        {"policy_version": False},
        {"rows": rows[::-1]},
        {"rows": [*rows[:-1], rows[0]]},
        {"rows": [{**rows[0], "sample_id": _IDS[2]}, *rows[1:]]},
    ):
        with pytest.raises(ValueError):
            _pin(path, {**data, **altered}).build(config, renderer, receipt_sha256=_B, worker_index=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "image",
        "grid",
        "prompt",
        "echo",
        "wire",
        "seed",
        "cache",
        "version",
        "mixed_versions",
        "prompt_budget",
        "response_budget",
        "logprob",
        "shape",
        "dtype",
        "trailing",
        "graded",
        "vocab",
        "reused_salt",
    ],
)
async def test_rejects_corrupt_draw_even_after_repin(tmp_path, fault):
    config, renderer, wire, data = await _draw(tmp_path)
    row = data["rows"][0]
    response = row["response"]
    choice = response["choices"][0]
    prompt = wire.prompt
    if fault == "image":
        prompt = renderer.render(question("blue"))
    elif fault == "grid":
        row["grid_thw"] = [1, 2, 3]
    elif fault == "prompt":
        row["request"]["token_ids"][2] += 1
    elif fault == "echo":
        response["request_id"] += "-other"
    elif fault == "wire":
        row["request"]["request_id"] = row["request_id"]
        response["request_id"] = row["request_id"]
    elif fault == "seed":
        row["request"]["sampling_params"]["seed"] = _expected(0, 0, 0)[1]
    elif fault == "cache":
        response["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
    elif fault == "version":
        choice["weight_versions"][0]["version"] = "1"
    elif fault == "mixed_versions":
        choice["weight_versions"] = [
            {"start": 0, "end": 1, "version": "default"},
            {"start": 1, "end": len(_ACTION), "version": "1"},
        ]
    elif fault == "prompt_budget":
        response["prompt_token_ids"] = [1] * 4609
    elif fault == "response_budget":
        choice["token_ids"] = [1] * 3585
    elif fault == "logprob":
        choice["logprobs"]["content"][0]["token_id"] = 3
    elif fault == "graded":
        choice["reward"] = 1.0
    elif fault == "vocab":
        choice["token_ids"][0] = choice["logprobs"]["content"][0]["token_id"] = 200058
    elif fault == "reused_salt":
        row["request"]["cache_salt"] = data["rows"][1]["request"]["cache_salt"]
    else:
        array = wire.ordered(row["request_id"])
        stream = io.BytesIO()
        np.save(
            stream,
            array[:-1] if fault == "shape" else array.astype(np.uint16) if fault == "dtype" else array,
            allow_pickle=False,
        )
        raw = stream.getvalue() + (b"x" if fault == "trailing" else b"")
        choice["routed_experts"] = base64.b64encode(raw).decode()
    message = {
        "mixed_versions": "VLLMVersionMismatchError",
        "prompt_budget": "fixed prompt or response budget",
        "response_budget": "fixed prompt or response budget",
    }.get(fault)
    with pytest.raises(ValueError, match=message):
        source = _pin(tmp_path / "fixed.json", data).build(config, renderer, receipt_sha256=_B, worker_index=0)
        await source.generate(row["request_id"], prompt.token_ids, images=prompt.multimodal)


@pytest.mark.asyncio
async def test_version_failure_is_fatal_to_the_whole_group(tmp_path, monkeypatch):
    config, renderer, _, data = await _draw(tmp_path)
    data["rows"][2]["response"]["choices"][0]["weight_versions"][0]["version"] = "1"
    source = _pin(tmp_path / "fixed.json", data).build(config, renderer, receipt_sha256=_B, worker_index=0)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    factory = monarch.RolloutServiceFactory(config, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    with pytest.raises(RolloutPolicyError, match="VLLMVersionMismatchError"):
        await factory.build(generator=source).run_group(
            Sample(_IDS[0], tuple(question()), {"answer": "4"}), "g1-0", 4, 0
        )
    with pytest.raises(RolloutPolicyError, match="incomplete"):
        source.verify_complete()
