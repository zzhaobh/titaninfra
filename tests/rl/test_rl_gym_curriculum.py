import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.config import RLGymConfig
from titaninfra.rl.gym import RLGym, RLGymDataset, rl_gym_reward


def build(seed):
    return list(RLGymDataset(RLGymConfig(seed=seed, size=3, arithmetic=None, search=None, curriculum={})).build())


def test_seeded_curriculum():
    samples = build(17)
    assert samples == build(17)
    assert [s.metadata["level"] for s in samples] == [1, 2, 3]
    assert all(a.messages != b.messages for a, b in zip(samples, build(0), strict=True))


@pytest.mark.parametrize("index", range(3))
def test_exact_chain(index):
    sample = build(17)[index]
    calls = sample.metadata["expressions"]
    answer = sample.metadata["answer"]
    env = RLGym()
    asyncio.run(env.init(sample))
    for call in calls:
        step = asyncio.run(env.step({"role": "assistant", "content": call}))
        assert not step.done and "INVALID" not in step.messages[0]["content"]
    assert "FINAL" in step.messages[0]["content"]
    assert asyncio.run(env.step({"role": "assistant", "content": answer})).done

    def score(actions):
        turns = [
            SimpleNamespace(completion=SimpleNamespace(message={"content": a}, finish_reason="stop")) for a in actions
        ]
        return rl_gym_reward(sample, SimpleNamespace(turns=turns)).reward

    with pytest.raises(ValueError, match="group rubric"):
        rl_gym_reward(sample, SimpleNamespace(message={"content": answer}))
    assert score([*calls, answer]) == 1
    assert score([*calls, answer + " cents"]) == 0.5
    assert score(["bad", *calls[1:], answer]) < 0.5
