from __future__ import annotations

from copy import deepcopy

import torch

from titaninfra.rl.inkling2_markov import Inkling2MarkovHead

_HIDDEN = 3
_RANK = 2
_PADDED_VOCAB = 7
_VOCAB = 5
_EPS = 0.03
_SOFTCAP = 0.6


def _example():
    rng = torch.Generator().manual_seed(819)
    head = Inkling2MarkovHead(
        hidden_size=_HIDDEN,
        rank=_RANK,
        padded_vocab_size=_PADDED_VOCAB,
        vocab_size=_VOCAB,
        rms_norm_eps=_EPS,
        final_logit_softcapping=_SOFTCAP,
    )
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.3)
    hidden = torch.randn(2, 3, _HIDDEN, generator=rng, requires_grad=True)
    features = torch.randn(2, 4, _HIDDEN, generator=rng, requires_grad=True)
    anchor_ids = torch.tensor([4, 3])
    action_ids = torch.tensor([[0, 1, 2], [1, 2, 0]])
    lm_head_weight = torch.randn(_PADDED_VOCAB, _HIDDEN, generator=rng, requires_grad=True)
    return head, hidden, features, anchor_ids, action_ids, lm_head_weight


@torch.no_grad()
def test_markov_logits_match_vllm_recurrence_in_full_precision():
    head, hidden, features, anchors, actions, lm_head_weight = _example()
    weights = {name: parameter.double() for name, parameter in head.named_parameters()}
    expected = torch.empty(2, 3, _VOCAB)
    mixing = weights["fuse_weight"].softmax(dim=0)
    for batch in range(2):
        # vLLM computes one context from the last committed row for all steps.
        mixed = mixing @ features[batch].double()
        normalized = mixed / (mixed.square().mean() + _EPS).sqrt()
        context = normalized * weights["dflare_norm.weight"]
        state = torch.zeros(_RANK, dtype=torch.float64)
        predecessor = anchors[batch]
        for depth in range(3):
            draft = hidden[batch, depth].double()
            embedding = weights["markov_w1.weight"][predecessor]
            inputs = torch.cat((state, embedding, draft, context))
            raw = weights["rnn_proj.weight"] @ inputs + weights["rnn_proj.bias"]
            keep = raw[:_RANK].sigmoid()
            state = torch.lerp(raw[_RANK : 2 * _RANK].tanh(), state, keep)
            correction = weights["hidden_out.weight"] @ raw[2 * _RANK :].tanh() + weights["hidden_out.bias"]
            logits = lm_head_weight[:_VOCAB].double() @ (draft + correction)
            expected[batch, depth] = (logits / _SOFTCAP).tanh() * _SOFTCAP
            predecessor = actions[batch, depth]

    actual = head(hidden, features, anchors, actions, lm_head_weight)
    torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_ground_truth_actions_only_enter_as_predecessors():
    head, hidden, features, anchors, actions, lm_head_weight = _example()
    baseline = head(hidden, features, anchors, actions, lm_head_weight)

    modified_actions = actions.clone()
    modified_actions[0, 0] = 3
    changed_action = head(hidden, features, anchors, modified_actions, lm_head_weight)
    torch.testing.assert_close(changed_action[:, 0], baseline[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(changed_action[1], baseline[1], rtol=0, atol=0)
    assert not torch.allclose(changed_action[0, 1], baseline[0, 1])
    assert not torch.allclose(changed_action[0, 2], baseline[0, 2])

    modified_actions = actions.clone()
    modified_actions[:, -1] = 4
    changed_final_action = head(hidden, features, anchors, modified_actions, lm_head_weight)
    torch.testing.assert_close(changed_final_action, baseline, rtol=0, atol=0)

    modified_anchors = torch.tensor([3, 4])
    changed_anchor = head(hidden, features, modified_anchors, actions, lm_head_weight)
    assert not torch.allclose(changed_anchor[:, 0], baseline[:, 0])


def test_late_depth_loss_keeps_draft_gradients_and_detaches_target():
    head, hidden, features, anchors, actions, lm_head_weight = _example()
    logits = head(hidden, features, anchors, actions, lm_head_weight)
    loss = torch.nn.functional.cross_entropy(logits[:, -1], actions[:, -1])
    loss.backward()

    assert features.grad is None
    assert lm_head_weight.grad is None
    assert hidden.grad is not None
    assert torch.count_nonzero(hidden.grad[:, 0]) > 0
    assert torch.count_nonzero(hidden.grad[:, -1]) > 0
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    # The anchors occur only at step zero, and receive gradients through state.
    assert head.markov_w1.weight.grad is not None
    assert torch.count_nonzero(head.markov_w1.weight.grad[anchors], dim=1).min() > 0


def test_detached_draft_step_preserves_the_policy_update():
    """A synthetic policy loss control for gradient, clipping and optimizer isolation."""
    from titaninfra.rl.draft_supervision import build_draft_targets, draft_cross_entropy

    policy = torch.nn.ModuleDict(
        {
            "embedding": torch.nn.Embedding(_PADDED_VOCAB, _HIDDEN),
            "backbone": torch.nn.Linear(_HIDDEN, _HIDDEN),
            "lm_head": torch.nn.Linear(_HIDDEN, _PADDED_VOCAB, bias=False),
        }
    )
    draft_head, *_ = _example()
    draft_adapter = torch.nn.Linear(_HIDDEN, 3 * _HIDDEN)
    rng = torch.Generator().manual_seed(427)
    with torch.no_grad():
        for parameter in list(policy.parameters()) + list(draft_adapter.parameters()):
            parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.3)

    raw = torch.tensor([4, 3, 0, 1, 2])
    inputs, labels = raw[:-1], raw[1:]
    ids = torch.zeros_like(labels)
    targets = build_draft_targets(labels, torch.ones_like(labels, dtype=torch.bool), ids, ids, block_size=4)
    assert targets.counts.tolist() == [3, 2, 1]

    def run_update(*, train_draft: bool):
        branch_policy = deepcopy(policy)
        policy_optimizer = torch.optim.AdamW(branch_policy.parameters(), lr=0.01, weight_decay=0)
        embedded = branch_policy["embedding"](inputs)
        hidden = branch_policy["backbone"](embedded).tanh()
        policy_logits = branch_policy["lm_head"](hidden)[..., :_VOCAB]
        policy_loss = torch.nn.functional.cross_entropy(policy_logits, labels)
        assert policy_loss.item() > 0
        policy_loss.backward()

        if train_draft:
            branch_draft = torch.nn.ModuleDict({"adapter": deepcopy(draft_adapter), "head": deepcopy(draft_head)})
            draft_optimizer = torch.optim.AdamW(branch_draft.parameters(), lr=0.01, weight_decay=0)
            initial_draft_weights = {name: value.detach().clone() for name, value in branch_draft.named_parameters()}

            embedded = branch_policy["embedding"](inputs)
            hidden = branch_policy["backbone"](embedded).tanh()
            taps = torch.stack([embedded, hidden, hidden.sin(), hidden.square()], dim=1)
            anchor_embeddings = branch_policy["embedding"](labels).detach()
            draft_hidden = branch_draft["adapter"](anchor_embeddings).reshape(len(labels), 3, _HIDDEN)
            actions = targets.token_ids.masked_fill(~targets.valid_mask, 0)
            draft_logits = branch_draft["head"](draft_hidden, taps, labels, actions, branch_policy["lm_head"].weight)
            draft_loss = draft_cross_entropy(draft_logits, targets, targets.counts, dp_degree=1)
            assert draft_loss.item() > 0
            draft_loss.backward()
            assert torch.count_nonzero(branch_draft["adapter"].weight.grad) > 0
            assert torch.count_nonzero(branch_draft["head"].rnn_proj.weight.grad) > 0
            draft_norm = torch.nn.utils.clip_grad_norm_(branch_draft.parameters(), max_norm=0.01)
            assert torch.isfinite(draft_norm) and draft_norm > 0.01
            draft_optimizer.step()
            assert not torch.equal(branch_draft["adapter"].weight, initial_draft_weights["adapter.weight"])
            assert not torch.equal(branch_draft["head"].rnn_proj.weight, initial_draft_weights["head.rnn_proj.weight"])

        gradients = {}
        for name, parameter in branch_policy.named_parameters():
            assert parameter.grad is not None, name
            assert torch.count_nonzero(parameter.grad) > 0, name
            gradients[name] = parameter.grad.clone()
        policy_norm = torch.nn.utils.clip_grad_norm_(branch_policy.parameters(), max_norm=0.01)
        assert torch.isfinite(policy_norm) and policy_norm > 0.01
        policy_optimizer.step()
        for name, parameter in branch_policy.named_parameters():
            assert not torch.equal(parameter, policy.get_parameter(name)), name
        return gradients, policy_norm, branch_policy.state_dict(), policy_optimizer.state_dict()

    baseline = run_update(train_draft=False)
    with_draft = run_update(train_draft=True)
    torch.testing.assert_close(with_draft, baseline, rtol=0, atol=0)


@torch.no_grad()
def test_trimmed_target_projection_matches_padded_source():
    head, hidden, features, anchors, actions, lm_head_weight = _example()
    logits = head(hidden, features, anchors, actions, lm_head_weight)
    trimmed = head(hidden, features, anchors, actions, lm_head_weight[:_VOCAB])
    torch.testing.assert_close(logits, trimmed)
