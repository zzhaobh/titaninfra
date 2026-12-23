"""CPU integration of message supervision through the actual RL trainer factories."""

from dataclasses import replace

import pytest

pytest.importorskip("torchtitan.rl.trainer.batcher")
import torch
from torchtitan.rl.trainer.training_sample_builder import TrainingSample, TrainingSampleGroup

from titaninfra.rl.config import GRPOConfig, PPOConfig
from titaninfra.rl.services.trainer import _default_batcher_factory, _default_loss_config
from titaninfra.rl.training import rollout_to_actor_critic_training_sample, rollout_to_training_sample
from titaninfra.rl.types import BridgeAction, Completion, Rollout, RolloutStatus, RubricOutput, Turn


def _rollout(**fields):
    c = Completion((3, 4), (-0.5, -0.75), "stop", 0, dict(role="assistant", content="A", **fields), "r", stop_reason=4)
    return Rollout("s", 0, RolloutStatus.COMPLETED, (Turn(c, (1, 2)),), RubricOutput(2.0))


def _run(kind, samples, vocab=5):
    algorithm = kind(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=32,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="",
    )
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=samples, metrics=[])
    )
    mb = batch.microbatch_groups[0][0][0]
    assert mb.loss_token_counts.shape == mb.routing_token_counts.shape == (1,)
    assert torch.equal(batch.global_loss_token_counts, mb.loss_token_counts)
    assert torch.equal(batch.global_routing_token_counts, mb.routing_token_counts)
    logits = torch.zeros(*mb.labels.shape, vocab)
    if vocab > 1000:
        logits.scatter_(-1, mb.labels.long().unsqueeze(-1), 11.0)
    logits.requires_grad_()
    fn = _default_loss_config(algorithm, global_vocab_size=vocab).build()
    loss, _ = fn(logits, mb.labels, batch.global_loss_token_counts, **mb.as_input_dict()["loss_kwargs"])
    loss.backward()
    return batch.global_loss_token_counts.item(), loss.item(), logits.grad.abs().sum(-1), mb


@pytest.mark.parametrize("kind", [GRPOConfig, PPOConfig])
def test_weighted_actor(kind):
    plain = rollout_to_training_sample(_rollout(), 1.0)
    assert type(plain) is TrainingSample
    count, baseline, grad, _ = _run(kind, [plain])
    assert count == 2 and baseline == pytest.approx(-0.3765721321)
    for weight in (0.0, 0.25, 1.0):
        sample = rollout_to_training_sample(_rollout(weight=weight), 1.0)
        assert sample.logprobs.tolist() == plain.logprobs.tolist()
        assert sample.advantage.tolist() == plain.advantage.tolist()
        count, loss, scaled, _ = _run(kind, [sample])
        assert count == (2 if weight else 0)
        assert loss == pytest.approx(baseline * weight)
        torch.testing.assert_close(scaled, grad * weight)


def test_mixed_documents_and_tool_bridge():
    r = _rollout(weight=0.0)
    second = Turn(_rollout(weight=0.25).turns[0].completion, (1, 2, 3, 4, 2), 4, BridgeAction.EXTEND)
    sample = rollout_to_training_sample(replace(r, turns=(*r.turns, second)), 1.0)
    full = rollout_to_training_sample(_rollout(), 1.0, rollout_index=1)
    count, loss, grad, mb = _run(GRPOConfig, [sample, full])
    assert count == 4
    assert sample.loss_mask.tolist() == [False] * 5 + [True, True]
    assert loss == pytest.approx(-0.3765721321 * 0.625)
    assert mb.loss_weight[mb.loss_mask].tolist() == [0.25, 0.25, 1.0, 1.0]
    assert not grad[~mb.loss_mask].any()
    assert grad[mb.loss_mask].tolist() == pytest.approx(
        [0.26379538 / 8, 0.33871996 / 8, 0.26379538 / 2, 0.33871996 / 2]
    )


@pytest.mark.parametrize("weight", [-1, 1.1, float("nan"), float("inf"), True, "0", None])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        rollout_to_training_sample(_rollout(weight=weight), 1.0)


def test_unsupported_weights():
    with pytest.raises(ValueError, match="span"):
        rollout_to_training_sample(_rollout(blocks=[dict(type="thinking", text="A", weight=0)]), 1.0)
    for weight in (0.0, 0.25):
        with pytest.raises(ValueError, match="GAE"):
            rollout_to_actor_critic_training_sample(_rollout(weight=weight))


def test_version_still_checked():
    with pytest.raises(ValueError):
        rollout_to_training_sample(replace(_rollout(weight=0.0), policy_version=1), 1.0)


@pytest.mark.parametrize(
    "scope,role,count",
    [
        ("last_assistant", "tool", 2),
        ("last_user_turn", "tool", 4),
        ("last_user_turn", "observation", 4),
        ("last_user_turn", "user", 2),
        ("all_assistant", "user", 4),
    ],
)
def test_service_mask(scope, role, count):
    import asyncio
    import pickle
    from types import SimpleNamespace

    from titaninfra.data.sft.types import SegKind, completion_span
    from titaninfra.rl.config import MessageEnvironmentConfig, RolloutConfig
    from titaninfra.rl.environments.message import EnvInit, EnvStep
    from titaninfra.rl.services.rollout import RolloutService
    from titaninfra.rl.types import Sample

    cfg = RolloutConfig(
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_prompt_tokens=16,
        max_response_tokens=2,
        logprobs_mode="processed_logprobs",
        seed=1,
        message_mask=dict(history_scope=scope, type_overrides={"text": 2.0}),
    )
    assert RolloutConfig.model_validate_json(cfg.model_dump_json()) == cfg

    class Env:
        async def init(self, sample):
            self.first = True
            return EnvInit(sample.messages)

        async def step(self, msg):
            if self.first:
                self.first = False
                if role == "observation":
                    return EnvStep((dict(role="user", content="next"),), user_query=False)
                return EnvStep((dict(role=role, content="next"),))
            return EnvStep((dict(role="user", content="terminal"),), done=True, user_query=True)

        async def close(self):
            pass

    class Renderer:
        def render(self, messages):
            return SimpleNamespace(token_ids=(1, 2))

        def bridge(self, ids, out, messages, **kwargs):
            return SimpleNamespace(
                action=BridgeAction.EXTEND,
                prompt=SimpleNamespace(token_ids=(*ids, *out, 2), multimodal=()),
                prefix_len=4,
            )

        def parse_completion(self, ids, reason):
            return SimpleNamespace(
                content="A",
                stop_token_id=4,
                token_spans=(completion_span(0, 1, SegKind.CONTENT), completion_span(1, 2, SegKind.STOP_MARKER)),
            )

    class Generator:
        async def generate(self, request_id, ids, **kwargs):
            return replace(_rollout(weight=0.25).turns[0].completion, request_id=request_id)

    service = RolloutService(
        Renderer(),
        Generator(),
        reward_fn=lambda *_: 2.0,
        config=MessageEnvironmentConfig(factory="tests:env", max_context_tokens=16),
        environment_factory=Env,
        message_mask=cfg.message_mask,
    )
    group = asyncio.run(service.run_group(Sample("s", (dict(role="user", content="q"),)), "g", 1, 0))
    r = pickle.loads(pickle.dumps(group.rollouts[0]))
    assert len(r.turns) == 2 and r.reward.reward == 2.0
    sample = rollout_to_training_sample(r, 1.0)
    assert sample.loss_weight.tolist() == [0, 0] + ([0.5, 0.25] if count == 4 else [0, 0]) + [0, 0.5, 0.25]
    assert [t.query_start for t in r.turns] == [0, int(role == "user")]
    from titaninfra.rl.diagnostics.parquet import _table
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    for rows in (rollout_json_records((group,)), _table(1, (group,), False).to_pylist()):
        assert rows[1]["query_start"] == int(role == "user")
        assert rows[1]["prompt_prefix_len"] == 4
        assert rows[1]["bridge_action"] == BridgeAction.EXTEND.value
    n, loss, grad, mb = _run(GRPOConfig, [sample])
    assert n == count
    assert loss == pytest.approx(-(0.5 * 0.32974425 + 0.25 * 0.4234000) / 2)
    assert not grad[~mb.loss_mask].any()


@pytest.mark.parametrize("explicit,expected", [(None, 2.0), (0.0, 0.0), (0.5, 0.5)])
def test_function_renderer_weights(explicit, expected):
    import asyncio

    from tests.rl.test_message_env import _make_renderer
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.services.rollout import RolloutService
    from titaninfra.rl.types import Sample

    renderer, tokenizer = _make_renderer()
    stop = renderer.stop_token_ids[0]

    class Generator:
        async def generate(self, request_id, ids):
            message = dict(role="assistant", content="A", blocks=[dict(type="text", text="A", weight=explicit)])
            return Completion((65, stop), (-0.5, -0.75), "stop", 0, message, request_id, stop_reason=stop)

    service = RolloutService(
        renderer, Generator(), reward_fn=lambda *_: 2.0, message_mask=MessageMaskConfig(type_overrides={"text": 2.0})
    )
    group = asyncio.run(service.run_group(Sample("s", (dict(role="user", content="q"),)), "g", 1, 0))
    r = group.rollouts[0]
    assert r.turns[0].token_scales == (expected, 1.0)
    assert rollout_to_training_sample(r, 1.0).loss_weight[-2:].tolist() == [expected, 1.0]


def test_kimi_sampled_thinking():
    import os

    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.environments.renderer import KimiVLRenderer
    from titaninfra.rl.message_mask import apply_message_mask

    if not os.getenv("KIMI_TOKENIZER_DIR"):
        pytest.skip("requires verified local Moonshot assets")
    import hashlib
    from pathlib import Path

    from transformers import AutoTokenizer

    for filename, digest in {
        "tokenization_moonshot.py": "0ae85e29c37689fefe41b8bfdb7aebd9a0152defedbf37fae0f8413000512029",
        "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
        "tokenizer_config.json": "d7861718cab22c7962e14b4693b4009dd526115cd392dc779069a8173be95703",
    }.items():
        assert hashlib.sha256(Path(os.environ["KIMI_TOKENIZER_DIR"], filename).read_bytes()).hexdigest() == digest

    tok = AutoTokenizer.from_pretrained(os.environ["KIMI_TOKENIZER_DIR"], local_files_only=True, trust_remote_code=True)
    renderer = KimiVLRenderer(tok)
    ids = (17721, 223, 39964, 7058, 115, 32, 17721, 223, 14, 39964, 7058, 115, 33, 163586)
    assert tok.decode(ids[:-1]) == "◁think▷A◁/think▷B"
    cfg = MessageMaskConfig(type_overrides={"thinking": 0.0, "text": 2.0})

    def run(ids):
        c = Completion(
            ids,
            (-0.5,) * len(ids),
            "stop",
            0,
            dict(role="assistant", content=tok.decode(ids[:-1]), weight=0.25),
            "r",
            stop_reason=ids[-1],
        )
        return apply_message_mask(replace(_rollout(), turns=(Turn(c, (1, 2)),)), renderer, cfg)

    r = run(ids)
    assert r.turns[0].token_scales == (0.0,) * 12 + (2.0, 1.0)
    sample = rollout_to_training_sample(r, 1.0)
    assert sample.loss_weight.tolist() == [0.0] * 14 + [0.5, 0.25]
    assert sample.token_ids.tolist() == [1, 2, *ids]
    n, _, grad, mb = _run(GRPOConfig, [sample], vocab=163600)
    assert n == 2 and not grad[~mb.loss_mask].any() and (grad[mb.loss_mask] > 0).all()
    assert run(ids[-2:]).turns[0].token_scales == (2.0, 1.0)
    with pytest.raises(ValueError):
        run(ids[:6] + ids[-1:])
    with pytest.raises(ValueError):
        run((27, 20960, 21568, 29, 163586))


def test_qwen_tool_call_and_observation():
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer
    from titaninfra.rl.message_mask import apply_message_mask

    class Tokenizer:
        markers = {
            s: i
            for i, s in enumerate(
                ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>", "</think>"), 5
            )
        }

        def convert_tokens_to_ids(self, s):
            return self.markers[s]

        def encode(self, s, **kw):
            return [self.markers[s]]

        def decode(self, ids):
            return {1: '{"name":"sum","arguments":{}}', 2: "ok"}[ids[0]]

    renderer = FamilyMessageRenderer(Tokenizer(), "qwen3")

    def comp(ids):
        return Completion(ids, (-0.5,) * len(ids), "stop", 0, dict(role="assistant", content=""), "r", stop_reason=6)

    a = Turn(comp((8, 1, 9, 6)), (3,))
    b = Turn(comp((2, 6)), (3, 8, 1, 9, 6, 4, 4), 5, BridgeAction.EXTEND)
    cfg = MessageMaskConfig(history_scope="last_user_turn", type_overrides={"tool_use": 2.0})
    r = apply_message_mask(replace(_rollout(), turns=(a, b)), renderer, cfg, user_start=0)
    s = rollout_to_training_sample(r, 1.0)
    assert s.loss_weight.tolist() == [0, 2, 2, 2, 1, 0, 0, 1, 1]
    n, _, g, _ = _run(GRPOConfig, [s], vocab=12)
    assert n == 6 and not g[4:6].any() and g[3] > 0
    torch.testing.assert_close(g[:3], g[3].expand(3) * 2)


def test_inconsistent_stop():
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    r = _rollout()
    c = replace(r.turns[0].completion, stop_reason=3)
    with pytest.raises(ValueError, match="stop"):
        apply_message_mask(replace(r, turns=(Turn(c, (1, 2)),)), None, MessageMaskConfig())


@pytest.mark.parametrize("kind", [GRPOConfig, PPOConfig])
def test_length_trajectory_packed_gradient_matches_only_the_two_valid_siblings(kind):
    from titaninfra.rl.scheduling.controller import SyncController
    from titaninfra.rl.services.trainer import _build_training_sample_group
    from titaninfra.rl.types import RolloutGroup

    algorithm = kind(
        group_size=3, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6, loss_reduction="token_mean",
    )
    win = _rollout()
    turn, = win.turns
    cut = replace(
        win, status=RolloutStatus.TRUNCATED_MAX_LENGTH, reward=None,
        turns=(replace(turn, completion=replace(
            turn.completion, request_id="cut", finish_reason="length", stop_reason=None,
        )),),
    )
    lose = replace(
        win, reward=RubricOutput(0.0),
        turns=(replace(turn, completion=replace(turn.completion, request_id="lose")),),
    )
    group = RolloutGroup("g", "s", (win, cut, lose))
    selection = SyncController(None, None, None, algorithm)._classify((group,))
    assert selection.accepted == 2
    admitted, = selection.admitted
    samples = _build_training_sample_group(admitted, algorithm, 0).training_samples
    count, loss, grad, _ = _run(kind, samples)
    expected = [
        rollout_to_training_sample(win, 1.0, rollout_index=0),
        rollout_to_training_sample(lose, -1.0, rollout_index=2),
    ]
    expected_count, expected_loss, expected_grad, _ = _run(kind, expected)
    assert count == expected_count == 4
    assert loss == pytest.approx(expected_loss)
    assert expected_grad.any()
    torch.testing.assert_close(grad, expected_grad)


def test_length_does_not_parse_unclosed_thinking_for_supervision():
    from titaninfra.config.message_mask import MessageMaskConfig
    from titaninfra.rl.message_mask import apply_message_mask

    r = _rollout()
    c = replace(r.turns[0].completion, finish_reason="length", stop_reason=None,
                message={"role": "assistant", "content": "◁think▷ unfinished"})
    cut = replace(r, turns=(Turn(c, (1, 2)),), status=RolloutStatus.TRUNCATED_MAX_LENGTH)
    config = MessageMaskConfig(type_overrides={"thinking": 0.25})
    assert apply_message_mask(cut, None, config) is cut


@pytest.mark.parametrize("replay", [False, True])
def test_sparse_hsdp_row_preserves_documents_and_gradients(replay):
    from dataclasses import asdict

    import numpy as np

    from titaninfra.rl.expert_replay import ExpertReplayConfig
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample
    from titaninfra.rl.services import trainer

    kwargs = {}
    if replay:
        kwargs["expert_replay"] = ExpertReplayConfig(enabled=True, num_hidden_layers=2, num_experts=4, top_k=1)
    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=32,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=8,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="",
        max_num_documents=1,
        **kwargs,
    )
    samples = []
    for slot in range(4):
        sample = rollout_to_training_sample(_rollout(), 1.0 if slot < 2 else -0.5, rollout_index=slot)
        if replay:
            sample = ExpertReplayTrainingSample(
                **asdict(sample), routed_experts=np.full((len(sample.token_ids) - 1, 2, 1), slot, dtype=np.uint8)
            )
        samples.append(sample)
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=samples, metrics=[])
    )
    ((row,),) = batch.microbatch_groups
    original = tuple(row)
    assert [int(m.loss_token_counts.item()) for m in row] == [0, 0, 0, 0, 2, 2, 2, 2]
    placed = trainer._spread_sparse_row(row, dp_shard=4)
    assert list(map(id, row)) == list(map(id, original))
    assert sorted(map(id, placed)) == sorted(map(id, row))
    assert all({id(placed[i]), id(placed[i+4])} == {id(row[i]), id(row[i+4])} for i in range(4))
    assert [sum(int(m.loss_token_counts.item()) for m in group) for group in (placed[:4], placed[4:])] == [4, 4]
    assert int(batch.global_loss_token_counts.item()) == 8
    assert trainer._spread_sparse_row(placed, dp_shard=4) is placed
    if replay:
        for leaf in placed:
            assert leaf.model_kwargs["routed_experts"] is not None

    # Reordering the packed inputs must preserve the shared policy gradient.
    algorithm = GRPOConfig(
        group_size=4, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6, loss_reduction="token_mean",
    )
    fn = _default_loss_config(algorithm, global_vocab_size=5).build()

    def reduced(leaves):
        w = torch.zeros(5, requires_grad=True)
        loss = sum(
            fn(w.expand(*m.labels.shape, 5), m.labels, batch.global_loss_token_counts, **m.as_input_dict()["loss_kwargs"])[0]
            for m in leaves
        )
        return loss.detach(), torch.autograd.grad(loss, w)[0]

    reference = reduced(row)
    assert reference[1].abs().sum() > 0
    torch.testing.assert_close(reduced(placed), reference)


def test_sparse_hsdp_row_only_moves_complete_leaves_to_pure_padding():
    from types import SimpleNamespace

    from titaninfra.rl.services.trainer import _spread_sparse_row

    def leaf(loss, extra=0):
        return SimpleNamespace(loss_token_counts=torch.tensor([loss]), routing_token_counts=torch.tensor([loss + extra]))

    row = [leaf(n) for n in (126, 147, 148, 153, 0, 0, 0, 0)]
    placed = _spread_sparse_row(row, dp_shard=4)
    assert sorted(sum(int(m.loss_token_counts.item()) for m in half) for half in (placed[:4], placed[4:])) == [279, 295]
    row[6] = leaf(0, extra=4)
    assert _spread_sparse_row(row, dp_shard=4) is row
    singleton = [leaf(1), leaf(0), leaf(0), leaf(0)]
    assert _spread_sparse_row(singleton, dp_shard=2) is singleton
