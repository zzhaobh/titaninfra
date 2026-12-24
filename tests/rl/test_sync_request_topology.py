"""Exercise the production worker factory for seeded synchronous Mini requests."""

import asyncio
from types import SimpleNamespace

import pytest

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.config import RLConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.rollout import evaluation_request_id, training_request_id
from titaninfra.rl.types import Completion, Sample


def _config(root):
    data = build_config(
        root,
        saturated=True,
        gpus=8,
        ep=8,
        deterministic_training=True,
        context_tokens=8192,
        max_prompt_tokens=1024,
        max_response_tokens=4096,
        reasoning_effort=0.0,
        temperature=0.5,
    ).model_dump()
    data["algorithm"]["num_prompts_per_step"] = 4
    data["train"]["global_batch_size"] = 16
    data["resources"].update(max_concurrent_rollout_groups=4, max_concurrent_rollouts=16)
    data["generator"].update(max_num_seqs=2, inkling2_r3_cache_isolation=True)
    return RLConfig.model_validate(data)


class _Generator:
    def __init__(self, config):
        self.client = VLLMGenerateClient(config.generator_for_replica(), expert_replay=config.algorithm.expert_replay)
        self.policy_version = 0
        self.seeds = {}

    async def generate(self, request_id, token_ids):
        params = self.client._build_payload(request_id, list(token_ids), 8)["sampling_params"]
        self.seeds[request_id] = params["seed"]
        return Completion(
            token_ids=(45,),
            behavior_logprobs=(-0.25,),
            finish_reason="stop",
            policy_version=self.policy_version,
            message={"role": "assistant", "content": r"\boxed{2}"},
            request_id=request_id,
        )


def _factory(config, monkeypatch, *, attempt=1):
    renderer = SimpleNamespace(render=lambda messages: SimpleNamespace(token_ids=(1, 2), multimodal=()))
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
    identity = None if attempt is None else SimpleNamespace(run_id="ep8-resume", attempt=attempt)
    gen = _Generator(config)
    factory = monarch.RolloutServiceFactory(
        config, "/converted-mini-hf", run_identity=identity
    )
    return factory.build(generator=gen), gen


async def _draw(service, generator, serial, version, positions):
    generator.policy_version = version
    samples = {
        index: Sample(f"openmath:{serial}:{index}", ({"role": "user", "content": "1+1?"},), {"answer": "2"})
        for index in positions
    }
    groups = await asyncio.gather(*[service.run_group(samples[i], f"g{serial}-{i}", 4, version) for i in positions])
    return {
        rollout.turns[0].completion.request_id: generator.seeds[rollout.turns[0].completion.request_id]
        for group in groups
        for rollout in group.rollouts
    }


def test_refill_keeps_worker_ordinals_across_a_variable_width_resume(tmp_path, monkeypatch):
    config = _config(tmp_path).model_copy(update={"algorithm": {"max_candidate_groups": 6}})
    original, gen = _factory(config, monkeypatch)
    resumed, new_gen = _factory(config, monkeypatch, attempt=2)
    first = asyncio.run(_draw(original, gen, 1, 0, range(4)))
    extra = asyncio.run(_draw(original, gen, 1, 0, [4]))
    live = asyncio.run(_draw(original, gen, 2, 1, range(5, 9)))
    replay = asyncio.run(_draw(resumed, new_gen, 2, 1, range(8, 4, -1)))
    assert live == replay
    assert list(first | extra | live) == [
        f"g{1 if i < 5 else 2}-{i}-{k}-{i * 4 + k + 1}" for i in range(9) for k in range(4)
    ]


def test_refill_absolute_positions_rotate_across_workers():
    assert training_request_id("g3-11", 1, 2, prompts=None, workers=3) == "g3-11-1-8"
    with pytest.raises(ValueError, match="slot"):
        training_request_id("g3-11", 1, 2, prompts=4, workers=3)


def test_seeded_sync_mini_factory_preserves_real_w133_logical_slots(tmp_path, monkeypatch):
    config = _config(tmp_path)
    original, gen = _factory(config, monkeypatch)
    resumed, new_gen = _factory(config, monkeypatch, attempt=2)
    baseline = asyncio.run(_draw(original, gen, 1, 0, range(4)))
    live = asyncio.run(_draw(original, gen, 2, 1, range(4)))
    replay = asyncio.run(_draw(resumed, new_gen, 2, 1, range(3, -1, -1)))
    assert list(baseline) == [f"g1-{group}-{k}-{group * 4 + k + 1}" for group in range(4) for k in range(4)]
    assert list(live) == [f"g2-{group}-{k}-{group * 4 + k + 17}" for group in range(4) for k in range(4)]
    assert live == replay
    # Read from the sealed W133 v0/v1 rollout archives.
    assert baseline["g1-0-0-1"] == 718489419
    assert live["g2-0-0-17"] == 836532373
    assert live["g2-3-3-32"] == 939168818
    assert len(set(live.values())) == 16

    sample = Sample("openmath:evaluation", ({"role": "user", "content": "1+1?"},), {"answer": "2"})
    evaluation = asyncio.run(resumed.run_group(sample, "diagnostic1-0", 4, 1, request_seed=1729))
    assert [rollout.turns[0].completion.request_id for rollout in evaluation.rollouts] == [
        evaluation_request_id(1729, sample.sample_id, i) for i in range(4)
    ]


@pytest.mark.parametrize("workers", [2, 3, 4])
def test_independent_workers_replay_each_ordered_draw_after_restart(tmp_path, monkeypatch, workers):
    config = _config(tmp_path).model_copy(
        update={"resources": {"global_rollout_pool": False, "rollout_workers": workers}}
    )
    all_ids = set()
    for worker in range(workers):
        positions = range(worker, 4, workers)
        original, gen = _factory(config, monkeypatch)
        restored, new_gen = _factory(config, monkeypatch, attempt=2)
        # A worker-local counter would miss the first draw after a restart.
        asyncio.run(_draw(original, gen, 1, 0, positions))
        live = asyncio.run(_draw(original, gen, 2, 1, positions))
        replay = asyncio.run(_draw(restored, new_gen, 2, 1, positions[::-1]))
        expected = [
            f"g2-{position}-{sibling}-{(len(positions) + offset) * 4 + sibling + 1}"
            for offset, position in enumerate(positions)
            for sibling in range(4)
        ]
        assert list(live) == expected
        assert live == replay
        assert all_ids.isdisjoint(live)
        all_ids.update(live)
    assert len(all_ids) == 16


def test_unscoped_runtime_keeps_the_existing_allocator(tmp_path, monkeypatch):
    service, generator = _factory(_config(tmp_path), monkeypatch, attempt=None)
    assert list(asyncio.run(_draw(service, generator, 2, 1, (0,)))) == [f"g2-0-{i}-{i + 1}" for i in range(4)]
