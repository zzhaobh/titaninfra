from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.services.trainer import _default_loss_config


def _config(**kwargs):
    from titaninfra.config import GSPOConfig

    return GSPOConfig(**dict(dict(group_size=2, num_prompts_per_step=1, clip_epsilon=0.2), **kwargs))


@pytest.mark.parametrize('bad', [
    {'group_size': 1}, {'clip_epsilon': 1}, {'clip_epsilon': True}, {'num_loss_chunks': 2},
    {'off_policy_correction': 'ppo_clip'}, {'expert_replay': {'enabled': True}}, {'tis': {}},
    {'normalize_advantage': False}, {'advantage_epsilon': 0}, {'loss_reduction': 'sum'},
])
def test_strict_config(bad):
    with pytest.raises(ValueError):
        _config(**bad)


def test_group_standardization():
    group = SimpleNamespace(rollouts=[SimpleNamespace(reward=SimpleNamespace(reward=r)) for r in (0, 1)])
    assert advantages_for_groups([group], _config()) == ((-1, 1),)


def test_domain_sequence_ratios():
    from titaninfra.rl.algorithms.gspo import gspo_sequence_ratios

    assert gspo_sequence_ratios([0.0, -2.0], [-1.0, -1.0], [True, True]) == pytest.approx(1.0)
    assert gspo_sequence_ratios([0.0, -5.0], [-1.0, -1.0], [True, False]) == pytest.approx(2.718281828459045)
    assert gspo_sequence_ratios([0.0], [0.0], [False]) is None
    with pytest.raises(ValueError, match="finite"):
        gspo_sequence_ratios([float("nan")], [0.0], [True])
    with pytest.raises(ValueError, match="equal lengths"):
        gspo_sequence_ratios([0.0], [0.0, 0.0], [True])


@pytest.mark.parametrize('reduction,expected,grad', [
    ('sequence_mean', 0.05, -0.125), ('token_mean', -0.9 / 3, -1 / 6),
])
def test_packed_geometric_mean_and_gradients(reduction, expected, grad):
    fn = _default_loss_config(_config(loss_reduction=reduction), global_vocab_size=2).build()
    logits = torch.zeros(5, 2, requires_grad=True)
    # Ratios 2 and 0.5 give sequence ratio 1 and two live gradients. Token clipping kills the first.
    loss, metrics = fn(
        logits, torch.zeros(5, dtype=torch.long), torch.tensor([3]),
        generator_logprobs=torch.log(0.5 / torch.tensor([2.0, 1.0, 0.5, 1.1, 1.0])),
        temperature=torch.ones(5), advantages=torch.tensor([1., 0., 1., -1., 0.]),
        loss_mask=torch.tensor([True, False, True, True, False]),
        positions=torch.tensor([0, 1, 2, 0, 0]), global_sequences=torch.tensor(2),
    )
    loss.backward()
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    assert metrics['loss/ratio_mean'].item() == pytest.approx(1.05 if reduction == 'sequence_mean' else 3.1 / 3)
    torch.testing.assert_close(logits.grad[:3, 0], torch.tensor([grad, 0., grad]))
    assert logits.grad[3, 0].item() == pytest.approx(1.1 / 4 if reduction == 'sequence_mean' else 1.1 / 6)
    assert logits.grad[4].abs().sum() == 0


@pytest.mark.parametrize('advantage,ratio,expected', [(1., 2., -1.2), (-1., 0.6, 0.8)])
def test_sequence_clip_and_padding(advantage, ratio, expected):
    fn = _default_loss_config(_config(), global_vocab_size=2).build()
    logits = torch.zeros(4, 2, requires_grad=True)
    loss, _ = fn(
        logits, torch.zeros(4, dtype=torch.long), torch.tensor([2]),
        generator_logprobs=torch.log(0.5 / torch.tensor([ratio, ratio, 1., 1.])),
        temperature=torch.ones(4), advantages=torch.full((4,), advantage),
        loss_mask=torch.tensor([True, True, False, False]), positions=torch.tensor([0, 1, 0, 1]),
        global_sequences=torch.tensor(2),
    )
    loss.backward()
    assert loss.item() == pytest.approx(expected / 2)
    assert logits.grad.abs().sum() == 0


def test_sequence_mean_counts_only_active_documents_across_microbatches():
    from titaninfra.rl.backends.gspo import GSPOPositionMixin

    class Base:
        device = 'cpu'
        parallelism_context = SimpleNamespace(dp_enabled=False)

        def _preprocess_microbatch_group(self, group):
            return None, torch.zeros(4, dtype=torch.long), {}, {}

        def forward_backward(self, *, microbatch_groups):
            return [self._preprocess_microbatch_group(group)[-1] for group in microbatch_groups]

    class Engine(GSPOPositionMixin, Base):
        pass

    mb = SimpleNamespace(positions=torch.tensor([0, 1, 0, 1]), loss_mask=torch.tensor([True, True, True, False]),
                         generator_logprobs=torch.tensor([0., 0., float('nan'), 0.]))
    empty = SimpleNamespace(**{**vars(mb), 'loss_mask': torch.zeros(4, dtype=torch.bool)})
    inputs = Engine().forward_backward(microbatch_groups=[[mb], [empty]])
    for kwargs in inputs:
        assert kwargs['global_sequences'].item() == 1
        torch.testing.assert_close(kwargs['positions'], mb.positions)


def test_recipe_roundtrip_and_off_policy_gate():
    from examples.rl.kimi_dr_grpo import build_config
    from titaninfra.config import GSPOConfig, PipelinedConfig, RLConfig

    base = build_config()
    data = base.model_dump()
    data['algorithm'] = GSPOConfig(group_size=base.algorithm.group_size,
                                   num_prompts_per_step=base.algorithm.num_prompts_per_step)
    with pytest.raises(ValueError, match='expert_replay'):
        RLConfig(**data)
    data['algorithm'] = data['algorithm'].model_copy(update={'expert_replay': base.algorithm.expert_replay})
    recipe = RLConfig(**data)
    assert isinstance(RLConfig.model_validate_json(recipe.model_dump_json()).algorithm, GSPOConfig)
    data['schedule'] = PipelinedConfig(max_policy_age=0, overlap='dcp_save')
    with pytest.raises(ValueError, match='synchronous'):
        RLConfig(**data)


def test_gspo_rejects_chunk_local_backward_explicitly():
    with pytest.raises(ValueError, match='complete responses'):
        _config(num_loss_chunks=2)


@pytest.mark.parametrize("reduction", ["sequence_mean", "token_mean"])
@pytest.mark.parametrize("counts", [None, torch.tensor([5])])
def test_unmetered_gspo_preserves_sequence_clipping_and_mask(monkeypatch, reduction, counts):
    from titaninfra.rl.backends import gspo

    calls = []
    compute = gspo.compute_logprobs

    def observe(*args, **kwargs):
        calls.append(kwargs["return_entropy"])
        return compute(*args, **kwargs)

    monkeypatch.setattr(gspo, "compute_logprobs", observe)
    algorithm = _config(loss_reduction=reduction)
    # The first sequence has ratio one, the third clips, and the last has no valid token.
    ratios = torch.tensor([2.0, 0.5, 1.0, 1.1, 2.0, 2.0, float("nan"), 1.0])
    inputs = dict(
        generator_logprobs=torch.log(0.5 / ratios),
        temperature=torch.full((8,), 0.75),
        advantages=torch.tensor([1.0, 1.0, 0.0, -1.0, 1.0, 1.0, 1.0, -1.0]),
        loss_mask=torch.tensor([True, True, False, True, True, True, True, False]),
        positions=torch.tensor([0, 1, 2, 0, 0, 1, 0, 1]),
        global_sequences=torch.tensor(3),
    )

    def run(count, **options):
        loss_fn = _default_loss_config(algorithm, global_vocab_size=2, **options).build()
        logits = torch.zeros(8, 2, requires_grad=True)
        loss, metrics = loss_fn(logits, torch.zeros(8, dtype=torch.long), count, **inputs)
        loss.backward()
        return loss.detach(), logits.grad, metrics

    expected, gradient, full = run(counts)
    loss, grad, metrics = run(counts, collect_metrics=False)
    assert calls == [True, False]
    assert "trainer/entropy/mean" in full and "loss/ratio_clipped_frac" in full
    assert metrics.keys() == {"loss/mean"} and not metrics["loss/mean"].requires_grad
    assert torch.equal(metrics["loss/mean"], loss) and torch.equal(loss, expected)
    assert torch.equal(grad, gradient)
    assert grad.abs().sum(dim=1).nonzero().flatten().tolist() == [0, 1, 3]
    with pytest.raises(ValueError, match="global_loss_token_counts"):
        run(torch.tensor([5, 1]), collect_metrics=False)
