"""Mini Base pairs logical sampling slots across learners and fresh worker attempts."""

import asyncio
import base64
import hashlib
import io
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from recipes.inkling2_mini.grpo import geometry3k_config
from tests.rl.test_inkling2_base_image_batcher import NATIVE, _assets, _kwargs
from tests.rl.test_inkling_base_renderer import ANSWER, EOS, THOUGHT, Tokenizer, question
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.errors import VLLMResponseError, VLLMVersionMismatchError
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.diagnostics.rollouts import rollout_json_records
from titaninfra.rl.environments.renderer import renderer_for_family
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.rollout import training_request_id
from titaninfra.rl.services.trainer import _mini_base_image_batcher
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Sample
from titaninfra.rl.vision import server_ranges

_IDS = [f"geometry3k:train:{i}" for i in range(12)]
_ACTION = [*THOUGHT, *ANSWER, EOS]


def _expected(draw: int, question_index: int, sibling: int) -> tuple[str, int]:
    # Independent copy of the paired screen's draw-major integer and seed.
    serial = 16 * draw + 4 * question_index + sibling + 1
    request = f"g{draw + 1}-{question_index}-{sibling}-{serial}-turn-0"
    seed = (42 ^ int(hashlib.sha256(request.encode()).hexdigest()[:16], 16)) & 0x7FFFFFFF
    return request, seed


class _Wire:
    """The HTTP boundary is synthetic. The renderer, client, rollout and sample conversion are real."""

    def __init__(self, renderer):
        self.prompt = renderer.render(question())
        self.version = 0
        self.payloads = {}
        self.fault = None
        rows = len(self.prompt.token_ids) + len(_ACTION) - 1
        token, visit, slot = np.indices((rows, 48, 8))
        self.pattern = token * 7 + visit + slot * 13

    def ordered(self, request):
        # Different siblings on an identical image must never exchange R3 rows.
        serial = int(request.rsplit("-", 3)[1])
        return ((self.pattern + serial) % 128).astype(np.uint8)

    async def request(self, method, path, *, json_body):
        assert (method, path) == ("POST", "/inference/v1/generate")
        key = json_body["request_id"]
        assert key not in self.payloads
        self.payloads[key] = json_body
        stream = io.BytesIO()
        ordered = self.ordered(key)
        if self.fault == "duplicate":
            ordered[-1, 47, 7] = ordered[-1, 47, 0]
        if self.fault == "uint16":
            ordered = ordered.astype(np.uint16)
        np.save(stream, ordered[:-1] if self.fault == "routes" else ordered, allow_pickle=False)
        label = "default" if not self.version or self.fault == "stale" else str(self.version)
        prompt = self.prompt
        response = {
            "request_id": "generate-tokens-" + (key + "-old" if self.fault == "id" else key),
            "prompt_token_ids": list(prompt.token_ids),
            "mm_placeholders": {"image": server_ranges(prompt.token_ids, prompt.multimodal)},
            "usage": {"prompt_tokens_details": {"cached_tokens": int(self.fault == "cache")}},
            "choices": [
                {
                    "token_ids": _ACTION,
                    "finish_reason": "stop",
                    "stop_reason": EOS,
                    "logprobs": {"content": [{"token_id": token, "logprob": -0.25} for token in _ACTION]},
                    "routed_experts": base64.b64encode(stream.getvalue()).decode("ascii"),
                    "weight_versions": [{"start": 0, "end": len(_ACTION), "version": label}],
                }
            ],
        }
        if self.fault == "image":
            response["mm_placeholders"]["image"][0]["offset"] += 1
        await asyncio.sleep(0)
        return HttpResponse(200, {}, json.dumps(response).encode())


def _client(config, renderer, wire, attempt):
    version = wire.version
    replica = config.generator_for_replica().model_copy(
        update={"policy_version": version, "expected_weight_version": str(version) if version else "default"}
    )
    return VLLMGenerateClient(
        replica,
        transport=wire,
        parse_completion=renderer.parse_completion,
        expert_replay=config.algorithm.expert_replay,
        request_namespace=f"attempt{attempt}",
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    recipe = geometry3k_config(path="/training", train_ids=_IDS, output=str(tmp_path))
    renderer = renderer_for_family(Tokenizer(), "inkling2_loop")
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    return recipe, renderer, _Wire(renderer)


@pytest.mark.asyncio
async def test_global_slots_survive_new_workers_and_empty_draw_without_policy_advance(setup):
    recipe, renderer, wire = setup
    workers = recipe.resources.rollout_workers
    assert workers == 4 and recipe.resources.max_concurrent_rollout_groups == 4
    factory = monarch.RolloutServiceFactory(recipe, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    salts = set()

    async def draw(draw, version, attempt):
        # A new service and HTTP client have no request history on restore.
        wire.version = version
        services = [factory.build(generator=_client(recipe, renderer, wire, attempt)) for _ in range(workers)]
        positions = range(4) if attempt == 1 else range(3, -1, -1)
        groups = await asyncio.gather(
            *[
                services[i].run_group(
                    Sample(_IDS[4 * draw + i], tuple(question()), {"answer": "4"}), f"g{draw + 1}-{i}", 4, version
                )
                for i in positions
            ]
        )
        records = rollout_json_records(
            groups,
            record_artifacts=recipe.algorithm.expert_replay.record_artifacts,
            record_cache=recipe.generator.inkling2_r3_cache_isolation,
        )
        logged = {r["request_id"]: r for r in records}
        assert len(logged) == 16
        for i, group in zip(positions, groups, strict=True):
            assert len(group.rollouts) == 4
            for j, rollout in enumerate(group.rollouts):
                expected, seed = _expected(draw, i, j)
                (turn,) = rollout.turns
                completion = turn.completion
                assert (completion.request_id, completion.sampling_seed) == (expected, seed)
                assert completion.weight_version_spans == ((0, len(_ACTION), version),)
                assert completion.policy_version == version and completion.cached_tokens == 0
                salt = completion.cache_salt
                assert re.fullmatch(r"inkling2-r3:[0-9a-f]{32}", salt) and salt not in salts
                salts.add(salt)
                record = logged[expected]
                assert record["sampling_seed"] == seed
                assert record["prefix_cache"] == {
                    "salt_sha256": hashlib.sha256(salt.encode()).hexdigest(),
                    "cached_tokens": 0,
                }
                assert record["image_sha256"] == [wire.prompt.multimodal[0].digest]
                saved = np.load(
                    io.BytesIO(base64.b64decode(record["routed_experts"], validate=True)), allow_pickle=False
                )
                np.testing.assert_array_equal(saved, wire.ordered(expected))
                sample = rollout_to_training_sample(rollout, 1.0)
                np.testing.assert_array_equal(sample.routed_experts, saved)
                assert sample.images[0].hash_value == wire.prompt.multimodal[0].digest
        return {rid: row["sampling_seed"] for rid, row in logged.items()}

    first = await draw(0, 0, 1)
    second = await draw(1, 1, 1)
    replayed = await draw(1, 1, 2)
    third = await draw(2, 1, 2)
    assert second == replayed
    assert len(set(first.values()) | set(second.values()) | set(third.values())) == 48
    assert len(wire.payloads) == len(salts) == 64
    for key, payload in wire.payloads.items():
        request = key.rsplit(".", 1)[-1]
        assert payload["sampling_params"]["seed"] == (first | second | third)[request]
        assert payload["sampling_params"]["stop_token_ids"] == [EOS]
        assert payload["sampling_params"]["max_tokens"] == 3584
        assert payload["cache_salt"] in salts
        assert payload["content_parts"] == [
            {"type": "image_url", "url": "data:image/png;base64," + wire.prompt.multimodal[0].png}
        ]
        assert payload["token_ids"] == [t for t in wire.prompt.token_ids if t != 200054]


@pytest.mark.asyncio
async def test_restored_worker_delivers_image_and_ordered_routes_to_native_batcher(setup, tmp_path):
    recipe, renderer, wire = setup
    wire.version = 1
    factory = monarch.RolloutServiceFactory(recipe, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    worker = factory.build(generator=_client(recipe, renderer, wire, 2))
    sample = Sample(_IDS[5], tuple(question()), {"answer": "4"})
    group = await worker.run_group(sample, "g2-1", 4, policy_version=1)
    build = _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path))
    options = _kwargs(tmp_path)
    options.update(num_tokens_per_microbatch_per_dp_rank=128, max_context_length=128)
    batcher = build(**options)
    for index, rollout in enumerate(group.rollouts):
        request, _ = _expected(1, 1, index)
        example = rollout_to_training_sample(rollout, 1.0)
        leaf = batcher._pack_training_samples([example])
        values = leaf.preprocess_images().to_input_dict(device="cpu")
        packed = values["routed_experts"].tensor
        tokens = [*wire.prompt.token_ids, *_ACTION]
        size = len(tokens) - 1
        assert values["grid_thw"].tolist() == [[1, 3, 2]]
        assert leaf.input[:size].tolist() == tokens[:-1] and leaf.labels[:size].tolist() == tokens[1:]
        assert leaf.loss_mask.tolist() == [False] * (len(wire.prompt.token_ids) - 1) + [True] * len(_ACTION) + [
            False
        ] * (128 - size)
        np.testing.assert_array_equal(packed[:size].numpy(), wire.ordered(request))
        assert packed[size:].eq(-1).all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("id", VLLMResponseError),
        ("image", ValueError),
        ("cache", VLLMResponseError),
        ("routes", VLLMResponseError),
        ("stale", VLLMVersionMismatchError),
    ],
)
async def test_changed_wire_or_pre_restore_policy_fails_before_delivery(setup, fault, error):
    recipe, renderer, wire = setup
    wire.version = 1
    wire.fault = fault
    client = _client(recipe, renderer, wire, 2)
    with pytest.raises(error):
        await client.generate(_expected(1, 0, 0)[0], wire.prompt.token_ids, images=wire.prompt.multimodal)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["duplicate", "uint16"])
async def test_invalid_base_routes_are_fatal_even_before_group_selection(setup, fault):
    recipe, renderer, wire = setup
    wire.fault = fault
    factory = monarch.RolloutServiceFactory(recipe, "/fixture", task_binding=SimpleNamespace(verify=lambda *args: None))
    worker = factory.build(generator=_client(recipe, renderer, wire, 1))
    sample = Sample(_IDS[0], tuple(question()), {"answer": "4"})
    with pytest.raises(RolloutPolicyError, match="Mini Base R3"):
        await worker.run_group(sample, "g1-0", 4, policy_version=0)


def test_historical_worker_local_and_variable_width_ordinals_are_unchanged():
    assert training_request_id("g2-1", 0, 4, prompts=4, workers=4) == "g2-1-0-5"
    assert training_request_id("g2-6", 1, 4, prompts=None, workers=4) == "g2-6-1-6"
