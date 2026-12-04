"""Contracts for the typed composite rubric config and pure composition layer.

Pins the Task 1 surface of the composed-rubric plan:

- ``RewardTermConfig`` / ``GroupTermConfig`` / ``CompositeRubricConfig`` with
  explicit positive finite weights, trusted import paths and a nonempty
  terms-or-group requirement; the root ``RLConfig.rubric`` union.
- Pure ``ComposedRewardFn`` / ``GroupRewardFn`` builders producing composite
  evidence (``composite/1``) with raw term rewards, normalized weights,
  bidirectional ``None`` contracts and ``source_dataset`` propagation.
- Deterministic rl_gym verifiers ``decimal_exact_reward`` and
  ``word_sorting_rank_reward`` plus the evidence fields of the tolerance
  decimal verifier.

The rollout service is not wired to these builders yet; every test here is
pure CPU and constructs domain records directly.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from pydantic import ValidationError

from titaninfra.rl.types import Completion, Rollout, RolloutStatus, RubricOutput, Sample, Turn


def make_rollout(*, status=RolloutStatus.COMPLETED, with_turns=True, reward=None):
    completion = Completion(
        token_ids=(1,),
        behavior_logprobs=(0.0,),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": "answer"},
        request_id="request-1",
    )
    turns = (Turn(completion=completion, prompt_token_ids=(0,)),) if with_turns else ()
    return Rollout(sample_id="sample-1", policy_version=0, status=status, turns=turns, reward=reward)


def make_text_rollout(text, *, reward=None):
    rollout = make_rollout(reward=reward)
    completion = rollout.turns[-1].completion
    updated = dataclasses.replace(completion, message={"role": "assistant", "content": text})
    return dataclasses.replace(rollout, turns=(dataclasses.replace(rollout.turns[-1], completion=updated),))


def make_word_sample(expected):
    return Sample(
        sample_id="word-1",
        messages=({"role": "user", "content": "sort the words"},),
        metadata={"sorted_words": list(expected), "source_index": 0},
    )


def make_decimal_sample(answer="10.000", tolerance="0.001"):
    return Sample(
        sample_id="decimal-1",
        messages=({"role": "user", "content": "compute the decimal expression"},),
        metadata={
            "kind": "decimal_arithmetic",
            "source_dataset": "decimal_arithmetic",
            "source_index": 0,
            "answer": answer,
            "tolerance": tolerance,
        },
    )


def make_completion(text):
    return Completion(
        token_ids=(1,),
        behavior_logprobs=(-0.1,),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": text},
        request_id="completion-1",
    )


def make_rl_config(rubric):
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.rl import (
        FunctionEnvConfig,
        GRPOConfig,
        MonarchConfig,
        RLConfig,
        RolloutConfig,
        StabilityConfig,
        SyncConfig,
        VLLMConfig,
        VLLMWeightConfig,
    )

    return RLConfig(
        model=make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B"),
        train=make_test_train_config(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1),
        algorithm=GRPOConfig(
            group_size=2,
            num_prompts_per_step=2,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
            loss_reduction="token_mean",
        ),
        environment=FunctionEnvConfig(
            dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config",
            rollout_fn="examples.rl.math_env:rollout",
            max_turns=1,
            timeout_seconds=30,
        ),
        rubric=rubric,
        rollout=RolloutConfig(
            temperature=1,
            top_p=1,
            top_k=0,
            max_prompt_tokens=1024,
            max_response_tokens=256,
            logprobs_mode="processed_logprobs",
            seed=42,
        ),
        resources=MonarchConfig(
            trainer_gpus=2,
            generator_gpus=1,
            rollout_workers=1,
            max_concurrent_rollouts=8,
        ),
        generator=VLLMConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )


# ---------------------------------------------------------------------------
# Typed config: explicit positive weights, trusted paths, nonempty composite
# ---------------------------------------------------------------------------


def test_composite_requires_explicit_positive_weights_and_a_term():
    from titaninfra.rl import CompositeRubricConfig, RewardTermConfig

    with pytest.raises(ValidationError):
        CompositeRubricConfig(normalize="weight_sum")
    with pytest.raises(ValidationError):
        RewardTermConfig(fn="pkg.rewards:accuracy")
    for weight in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValidationError):
            RewardTermConfig(fn="pkg.rewards:accuracy", weight=weight)


def test_term_configs_are_frozen_forbid_extra_and_validate_trusted_paths():
    from titaninfra.rl import GroupTermConfig, RewardTermConfig

    term = RewardTermConfig(fn="pkg.rewards:accuracy", weight=0.5)
    assert term.fn == "pkg.rewards:accuracy"
    assert term.weight == 0.5
    group = GroupTermConfig(fn="pkg.rewards:rank", weight=2.0)
    assert group.weight == 2.0

    with pytest.raises(ValidationError):
        RewardTermConfig(fn="pkg.rewards:accuracy", weight=1.0, unknown=True)
    with pytest.raises(ValidationError):
        GroupTermConfig(fn="pkg.rewards:rank", weight=1.0, unknown=True)
    with pytest.raises(ValidationError):
        term.weight = 2.0  # frozen
    with pytest.raises(ValidationError):
        group.weight = 3.0  # frozen
    for bad_fn in ("", "no-colon-here", ":accuracy", "pkg.rewards:", "Bad Attr:x"):
        with pytest.raises(ValidationError):
            RewardTermConfig(fn=bad_fn, weight=1.0)
        with pytest.raises(ValidationError):
            GroupTermConfig(fn=bad_fn, weight=1.0)
    for weight in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValidationError):
            GroupTermConfig(fn="pkg.rewards:rank", weight=weight)
    # Dotted module and dotted attr stay admissible.
    assert RewardTermConfig(fn="pkg.rewards:inner.accuracy", weight=1.0).fn == "pkg.rewards:inner.accuracy"


def test_composite_config_admits_terms_group_or_both_but_never_neither():
    from titaninfra.rl import CompositeRubricConfig, GroupTermConfig, RewardTermConfig

    term = RewardTermConfig(fn="pkg.rewards:accuracy", weight=1.0)
    group = GroupTermConfig(fn="pkg.rewards:rank", weight=1.0)

    only_terms = CompositeRubricConfig(terms=(term,), normalize="weight_sum")
    assert only_terms.terms == (term,)
    assert only_terms.group is None
    only_group = CompositeRubricConfig(group=group, normalize="weight_sum")
    assert only_group.terms == ()
    assert only_group.group is group
    both = CompositeRubricConfig(terms=(term,), group=group, normalize="weight_sum")
    assert both.terms == (term,)
    assert both.group is group

    with pytest.raises(ValidationError):
        CompositeRubricConfig(terms=(term,))  # normalize is required
    with pytest.raises(ValidationError):
        CompositeRubricConfig(terms=(term,), normalize="sum")  # only weight_sum
    with pytest.raises(ValidationError):
        CompositeRubricConfig(terms=(term,), normalize="weight_sum", unknown=True)
    with pytest.raises(ValidationError):
        both.normalize = "weight_sum"  # frozen


def test_composite_config_rejects_group_fn_duplicating_a_term_fn():
    from titaninfra.rl import CompositeRubricConfig, GroupTermConfig, RewardTermConfig

    term = RewardTermConfig(fn="pkg.rewards:accuracy", weight=1.0)
    with pytest.raises(ValidationError, match="group fn"):
        CompositeRubricConfig(
            terms=(term,),
            group=GroupTermConfig(fn="pkg.rewards:accuracy", weight=1.0),
            normalize="weight_sum",
        )
    # Distinct term/group paths stay admissible.
    config = CompositeRubricConfig(
        terms=(term,),
        group=GroupTermConfig(fn="pkg.rewards:rank", weight=1.0),
        normalize="weight_sum",
    )
    assert config.group is not None
    assert config.group.fn == "pkg.rewards:rank"


def test_rl_config_rubric_union_accepts_function_and_composite_payloads():
    from titaninfra.rl import (
        CompositeRubricConfig,
        FunctionRubricConfig,
        GroupTermConfig,
        RewardTermConfig,
    )

    legacy = make_rl_config(FunctionRubricConfig(fn="examples.rl.math_env:reward"))
    assert type(legacy.rubric) is FunctionRubricConfig

    composite = CompositeRubricConfig(
        terms=(RewardTermConfig(fn="titaninfra.rl.rl_gym.scoring:decimal_exact_reward", weight=1.0),),
        group=GroupTermConfig(fn="titaninfra.rl.rl_gym.scoring:word_sorting_rank_reward", weight=3.0),
        normalize="weight_sum",
    )
    config = make_rl_config(composite)
    assert config.rubric is composite
    resolved = config.model_dump()
    assert resolved["rubric"]["normalize"] == "weight_sum"
    assert resolved["rubric"]["terms"] == (
        {"fn": "titaninfra.rl.rl_gym.scoring:decimal_exact_reward", "weight": 1.0},
    )
    assert resolved["rubric"]["group"] == {
        "fn": "titaninfra.rl.rl_gym.scoring:word_sorting_rank_reward",
        "weight": 3.0,
    }

    from_dict = make_rl_config(
        {
            "terms": [{"fn": "titaninfra.rl.rl_gym.scoring:decimal_exact_reward", "weight": 0.5}],
            "normalize": "weight_sum",
        }
    )
    assert type(from_dict.rubric) is CompositeRubricConfig
    assert from_dict.rubric.group is None
    assert from_dict.rubric.terms[0].weight == 0.5

    legacy_dict = make_rl_config({"fn": "examples.rl.math_env:reward"})
    assert type(legacy_dict.rubric) is FunctionRubricConfig


# ---------------------------------------------------------------------------
# ComposedRewardFn: weighted terms, composite evidence, loud failures
# ---------------------------------------------------------------------------


def test_composed_reward_uses_raw_terms_and_normalized_weights():
    from titaninfra.rl.rubrics.composed import COMPOSITE_VERIFIER_VERSION, ComposedRewardFn, ResolvedRewardTerm

    assert COMPOSITE_VERIFIER_VERSION == "composite/1"
    fn = ComposedRewardFn((
        ResolvedRewardTerm(path="pkg:first", fn=lambda sample, completion: 1.0, weight=1.0),
        ResolvedRewardTerm(path="pkg:second", fn=lambda sample, completion: 0.0, weight=3.0),
    ))
    output = fn(object(), object())
    assert output.reward == 0.25
    assert output.breakdown is not None
    assert output.breakdown["verifier_version"] == "composite/1"
    assert output.breakdown["normalize"] == "weight_sum"
    assert output.breakdown["weights"] == {"pkg:first": 0.25, "pkg:second": 0.75}
    assert output.breakdown["terms"]["pkg:first"]["reward"] == 1.0
    assert output.breakdown["terms"]["pkg:second"]["reward"] == 0.0


def test_composed_reward_preserves_term_breakdowns_in_evidence():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    fn = ComposedRewardFn((
        ResolvedRewardTerm(
            path="pkg:detailed",
            fn=lambda sample, completion: RubricOutput(0.5, {"matched": 2, "total": 4}),
            weight=1.0,
        ),
    ))
    output = fn(object(), object())
    assert output.reward == 0.5
    assert output.breakdown["terms"] == {"pkg:detailed": {"reward": 0.5, "breakdown": {"matched": 2, "total": 4}}}
    assert output.breakdown["weights"] == {"pkg:detailed": 1.0}


def test_composed_rejects_duplicate_and_empty_term_lists():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    with pytest.raises(ValueError, match="duplicate"):
        ComposedRewardFn((
            ResolvedRewardTerm(path="pkg:same", fn=lambda sample, completion: 1.0, weight=1.0),
            ResolvedRewardTerm(path="pkg:same", fn=lambda sample, completion: 0.0, weight=2.0),
        ))
    with pytest.raises(ValueError, match="at least one term"):
        ComposedRewardFn(())


def test_composed_propagates_non_finite_term_outputs_as_errors():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    for bad in (math.nan, math.inf, -math.inf):
        fn = ComposedRewardFn((
            ResolvedRewardTerm(path="pkg:bad", fn=lambda sample, completion, bad=bad: bad, weight=1.0),
        ))
        with pytest.raises(ValueError, match="finite"):
            fn(object(), object())


def test_composed_never_swallows_term_exceptions():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    def boom(sample, completion):
        raise RuntimeError("rubric bug")

    fn = ComposedRewardFn((ResolvedRewardTerm(path="pkg:boom", fn=boom, weight=1.0),))
    with pytest.raises(RuntimeError, match="rubric bug"):
        fn(object(), object())


def test_composed_rejects_wrong_term_return_types():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    fn = ComposedRewardFn((
        ResolvedRewardTerm(path="pkg:bad", fn=lambda sample, completion: {"reward": 1.0}, weight=1.0),
    ))
    with pytest.raises(TypeError):
        fn(object(), object())


def test_composed_propagates_unique_source_dataset_and_rejects_conflicts():
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    agree = ComposedRewardFn((
        ResolvedRewardTerm(
            path="pkg:a",
            fn=lambda sample, completion: RubricOutput(1.0, {"source_dataset": "decimal_arithmetic"}),
            weight=1.0,
        ),
        ResolvedRewardTerm(
            path="pkg:b",
            fn=lambda sample, completion: RubricOutput(0.0, {"source_dataset": "decimal_arithmetic"}),
            weight=1.0,
        ),
    ))
    output = agree(object(), object())
    assert output.breakdown["source_dataset"] == "decimal_arithmetic"

    conflict = ComposedRewardFn((
        ResolvedRewardTerm(
            path="pkg:a",
            fn=lambda sample, completion: RubricOutput(1.0, {"source_dataset": "dataset_a"}),
            weight=1.0,
        ),
        ResolvedRewardTerm(
            path="pkg:b",
            fn=lambda sample, completion: RubricOutput(0.0, {"source_dataset": "dataset_b"}),
            weight=1.0,
        ),
    ))
    with pytest.raises(ValueError, match="source_dataset"):
        conflict(object(), object())

    plain = ComposedRewardFn((ResolvedRewardTerm(path="pkg:a", fn=lambda sample, completion: 1.0, weight=1.0),))
    assert "source_dataset" not in plain(object(), object()).breakdown


# ---------------------------------------------------------------------------
# GroupRewardFn: bidirectional None contract, alpha/beta merge, evidence
# ---------------------------------------------------------------------------


def test_group_requires_outputs_exactly_where_rollouts_are_scoreable():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (0.0,) * len(rollouts),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    rollout = make_rollout(status=RolloutStatus.ERROR_INFRA, with_turns=False, reward=None)
    with pytest.raises(ValueError, match="must be None"):
        group(object(), (rollout,))


def test_group_requires_outputs_for_every_trainable_rollout():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (None,) * len(rollouts),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    with pytest.raises(ValueError, match="trainable"):
        group(object(), (make_rollout(),))


def test_group_rejects_wrong_output_count():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (0.0,),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    with pytest.raises(ValueError, match="outputs"):
        group(object(), (make_rollout(), make_rollout()))


def test_group_rejects_non_finite_outputs():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    for bad in (math.nan, math.inf, -math.inf):
        group = GroupRewardFn(
            group=ResolvedGroupTerm(
                path="pkg:rank",
                fn=lambda sample, rollouts, bad=bad: (bad,) * len(rollouts),
                weight=1.0,
            ),
            term_weight_sum=0.0,
        )
        with pytest.raises(ValueError, match="finite"):
            group(object(), (make_rollout(),))


def test_group_never_swallows_group_fn_exceptions():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    def boom(sample, rollouts):
        raise RuntimeError("group bug")

    group = GroupRewardFn(
        group=ResolvedGroupTerm(path="pkg:rank", fn=boom, weight=1.0),
        term_weight_sum=0.0,
    )
    with pytest.raises(RuntimeError, match="group bug"):
        group(object(), (make_rollout(),))


def test_group_only_wraps_group_reward_in_composite_evidence():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: tuple(0.25 * index for index in range(len(rollouts))),
            weight=2.0,
        ),
        term_weight_sum=0.0,
    )
    first, second = group(object(), (make_rollout(), make_text_rollout("another answer")))
    assert first.reward == 0.0
    assert second.reward == 0.25
    assert first.breakdown["verifier_version"] == "composite/1"
    assert first.breakdown["normalize"] == "weight_sum"
    assert first.breakdown["terms"] == {}
    assert first.breakdown["weights"] == {"pkg:rank": 1.0}
    assert first.breakdown["group"] == {"fn": "pkg:rank", "reward": 0.0, "breakdown": {}}
    assert second.breakdown["group"] == {"fn": "pkg:rank", "reward": 0.25, "breakdown": {}}


def test_group_merges_sibling_terms_and_group_reward_with_alpha_beta():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    first_reward = RubricOutput(
        reward=1.0,
        breakdown={
            "verifier_version": "composite/1",
            "normalize": "weight_sum",
            "terms": {"pkg:acc": {"reward": 1.0, "breakdown": {"source_dataset": "word_sorting"}}},
            "weights": {"pkg:acc": 1.0},
            "source_dataset": "word_sorting",
        },
    )
    second_reward = RubricOutput(
        reward=0.0,
        breakdown={
            "verifier_version": "composite/1",
            "normalize": "weight_sum",
            "terms": {"pkg:acc": {"reward": 0.0, "breakdown": {"source_dataset": "word_sorting"}}},
            "weights": {"pkg:acc": 1.0},
            "source_dataset": "word_sorting",
        },
    )
    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (
                RubricOutput(0.5, {"source_dataset": "word_sorting"}),
                RubricOutput(1.0, {"source_dataset": "word_sorting"}),
            ),
            weight=1.0,
        ),
        term_weight_sum=1.0,
    )
    first, second = group(
        object(),
        (make_rollout(reward=first_reward), make_rollout(reward=second_reward)),
    )
    # alpha = 1 / (1 + 1) = 0.5, beta = 0.5.
    assert first.reward == 0.5 * 1.0 + 0.5 * 0.5
    assert second.reward == 0.5 * 0.0 + 0.5 * 1.0
    assert first.breakdown["verifier_version"] == "composite/1"
    assert first.breakdown["terms"] == first_reward.breakdown["terms"]
    assert first.breakdown["weights"] == {"pkg:acc": 0.5, "pkg:rank": 0.5}
    assert first.breakdown["group"] == {
        "fn": "pkg:rank",
        "reward": 0.5,
        "breakdown": {"source_dataset": "word_sorting"},
    }
    assert first.breakdown["source_dataset"] == "word_sorting"
    assert second.breakdown["source_dataset"] == "word_sorting"


def test_group_requires_existing_sibling_reward_when_terms_exist():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (1.0,) * len(rollouts),
            weight=1.0,
        ),
        term_weight_sum=1.0,
    )
    with pytest.raises(ValueError, match="reward"):
        group(object(), (make_rollout(reward=None),))


def test_group_rejects_conflicting_child_and_group_source_dataset():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (RubricOutput(1.0, {"source_dataset": "dataset_b"}),),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    rollout = make_rollout(reward=RubricOutput(1.0, {"source_dataset": "dataset_a"}))
    with pytest.raises(ValueError, match="source_dataset"):
        group(object(), (rollout,))


def test_group_rejects_invalid_term_weight_sums():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    term = ResolvedGroupTerm(path="pkg:rank", fn=lambda sample, rollouts: (1.0,), weight=1.0)
    for bad in (-1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="term_weight_sum"):
            GroupRewardFn(group=term, term_weight_sum=bad)


def test_group_treats_trainable_zero_turn_rollouts_as_non_scoreable():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    zero_turns = make_rollout(with_turns=False)  # COMPLETED but carries no turns
    scored = make_rollout()
    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: tuple(None if not rollout.turns else 1.0 for rollout in rollouts),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    first, second = group(object(), (scored, zero_turns))
    assert first.reward == 1.0
    assert second is None

    # A group fn that scores the zero-turns sibling anyway is rejected loudly.
    bad = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (1.0,) * len(rollouts),
            weight=1.0,
        ),
        term_weight_sum=0.0,
    )
    with pytest.raises(ValueError, match="must be None"):
        bad(object(), (zero_turns,))


def test_group_rejects_wrong_outer_return_type():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    for wrong in ({"reward": 1.0}, "1.0", 1.0, None):
        group = GroupRewardFn(
            group=ResolvedGroupTerm(
                path="pkg:rank",
                fn=lambda sample, rollouts, wrong=wrong: wrong,
                weight=1.0,
            ),
            term_weight_sum=0.0,
        )
        with pytest.raises(TypeError, match="sequence"):
            group(object(), (make_rollout(),))


def test_group_rejects_unordered_outer_containers_and_keeps_list_tuple():
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    # The output contract is an ordered Sequence: unordered containers such as
    # set/frozenset are rejected just like Mapping/str/bytes, while list and
    # tuple outputs stay admissible.
    for wrong in ({0.0}, frozenset({0.0}), b"1.0"):
        group = GroupRewardFn(
            group=ResolvedGroupTerm(
                path="pkg:rank",
                fn=lambda sample, rollouts, wrong=wrong: wrong,
                weight=1.0,
            ),
            term_weight_sum=0.0,
        )
        with pytest.raises(TypeError, match="sequence"):
            group(object(), (make_rollout(),))

    for ordered in ([1.0], (1.0,)):
        group = GroupRewardFn(
            group=ResolvedGroupTerm(
                path="pkg:rank",
                fn=lambda sample, rollouts, ordered=ordered: ordered,
                weight=1.0,
            ),
            term_weight_sum=0.0,
        )
        (output,) = group(object(), (make_rollout(),))
        assert output.reward == 1.0


def _merge_group(term_weight_sum=1.0):
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    return GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (1.0,) * len(rollouts),
            weight=1.0,
        ),
        term_weight_sum=term_weight_sum,
    )


def test_group_merge_rejects_non_composite_sibling_rewards():
    # A plain hand-wired reward without composite evidence must fail loudly
    # instead of producing terms={} or joint weights summing below 1.
    with pytest.raises(ValueError, match="composite"):
        _merge_group()(object(), (make_rollout(reward=RubricOutput(0.7)),))
    with pytest.raises(ValueError, match="composite"):
        _merge_group()(object(), (make_rollout(reward=RubricOutput(0.7, {"source_dataset": "a"})),))
    # Composite version but missing/non-mapping terms or weights.
    with pytest.raises(ValueError, match="terms|weights"):
        _merge_group()(object(), (make_rollout(reward=RubricOutput(0.7, {"verifier_version": "composite/1"})),))
    with pytest.raises(ValueError, match="terms|weights"):
        _merge_group()(
            object(),
            (make_rollout(reward=RubricOutput(0.7, {
                "verifier_version": "composite/1",
                "terms": {},
                "weights": {},
            })),),
        )
    # Weight keys inconsistent with the terms evidence keys.
    with pytest.raises(ValueError, match="terms|weights"):
        _merge_group()(
            object(),
            (make_rollout(reward=RubricOutput(0.7, {
                "verifier_version": "composite/1",
                "terms": {"pkg:a": {"reward": 0.7, "breakdown": {}}},
                "weights": {"pkg:b": 1.0},
            })),),
        )
    # Non-finite or non-positive weight entries.
    with pytest.raises(ValueError, match="weights"):
        _merge_group()(
            object(),
            (make_rollout(reward=RubricOutput(0.7, {
                "verifier_version": "composite/1",
                "terms": {"pkg:a": {"reward": 0.7, "breakdown": {}}},
                "weights": {"pkg:a": math.nan},
            })),),
        )
    # Normalized weights that do not sum to 1 cannot anchor a joint merge.
    with pytest.raises(ValueError, match="sum"):
        _merge_group()(
            object(),
            (make_rollout(reward=RubricOutput(0.7, {
                "verifier_version": "composite/1",
                "terms": {"pkg:a": {"reward": 0.7, "breakdown": {}}},
                "weights": {"pkg:a": 0.5},
            })),),
        )


def test_group_merge_rejects_group_path_colliding_with_child_term_paths():
    # Hand-wired composite evidence whose term path equals the group path
    # passes every structural check, but merging would silently overwrite the
    # term weight and leave the joint weights summing below 1.
    colliding_reward = RubricOutput(
        reward=1.0,
        breakdown={
            "verifier_version": "composite/1",
            "normalize": "weight_sum",
            "terms": {"pkg:rank": {"reward": 1.0, "breakdown": {}}},
            "weights": {"pkg:rank": 1.0},
        },
    )
    with pytest.raises(ValueError, match="collides"):
        _merge_group()(object(), (make_rollout(reward=colliding_reward),))
    # Distinct child term paths still merge: the joint weights sum to 1.
    distinct_reward = RubricOutput(
        reward=1.0,
        breakdown={
            "verifier_version": "composite/1",
            "normalize": "weight_sum",
            "terms": {"pkg:acc": {"reward": 1.0, "breakdown": {}}},
            "weights": {"pkg:acc": 1.0},
        },
    )
    (merged,) = _merge_group()(object(), (make_rollout(reward=distinct_reward),))
    assert merged.breakdown["weights"] == {"pkg:acc": 0.5, "pkg:rank": 0.5}
    assert sum(merged.breakdown["weights"].values()) == 1.0


def test_group_merge_accepts_real_composed_sibling_rewards():
    from titaninfra.rl.rubrics.composed import (
        ComposedRewardFn,
        GroupRewardFn,
        ResolvedGroupTerm,
        ResolvedRewardTerm,
    )

    composed = ComposedRewardFn((
        ResolvedRewardTerm(path="pkg:acc", fn=lambda sample, completion: 1.0, weight=1.0),
        ResolvedRewardTerm(path="pkg:fmt", fn=lambda sample, completion: 0.0, weight=1.0),
    ))
    first_reward = composed(object(), object())
    second_reward = composed(object(), object())
    assert first_reward.reward == 0.5
    group = GroupRewardFn(
        group=ResolvedGroupTerm(
            path="pkg:rank",
            fn=lambda sample, rollouts: (1.0, 0.0),
            weight=1.0,
        ),
        term_weight_sum=2.0,
    )
    first, second = group(
        object(),
        (make_rollout(reward=first_reward), make_rollout(reward=second_reward)),
    )
    # alpha = 2/3, beta = 1/3.
    assert first.reward == (2.0 / 3.0) * 0.5 + (1.0 / 3.0) * 1.0
    assert second.reward == (2.0 / 3.0) * 0.5 + (1.0 / 3.0) * 0.0
    assert first.breakdown["verifier_version"] == "composite/1"
    assert first.breakdown["terms"] == first_reward.breakdown["terms"]
    assert first.breakdown["weights"] == {"pkg:acc": 1 / 3, "pkg:fmt": 1 / 3, "pkg:rank": 1 / 3}
    assert first.breakdown["group"] == {"fn": "pkg:rank", "reward": 1.0, "breakdown": {}}
    assert second.breakdown["weights"] == {"pkg:acc": 1 / 3, "pkg:fmt": 1 / 3, "pkg:rank": 1 / 3}


# ---------------------------------------------------------------------------
# rl_gym deterministic verifiers: decimal exact/tolerance and word rank
# ---------------------------------------------------------------------------


def test_decimal_exact_reward_matches_exactly_without_tolerance():
    from titaninfra.rl.rl_gym import decimal_exact_reward

    sample = make_decimal_sample()
    exact = decimal_exact_reward(sample, make_completion("\\boxed{10.000}"))
    assert exact.reward == 1.0
    assert exact.breakdown["correct"] == 1.0
    assert exact.breakdown["expected"] == "10.000"
    assert exact.breakdown["extracted"] == "10.000"
    assert exact.breakdown["verifier_version"] == "rl_gym/1"
    assert exact.breakdown["source_dataset"] == "decimal_arithmetic"
    assert exact.breakdown["source_index"] == 0
    assert "tolerance" not in exact.breakdown

    # 10.0005 sits inside the tolerance verifier's band but is not exactly equal.
    assert decimal_exact_reward(sample, make_completion("10.0005")).reward == 0.0
    assert decimal_exact_reward(sample, make_completion("10.002")).reward == 0.0
    assert decimal_exact_reward(sample, make_completion("not a number")).reward == 0.0


def test_decimal_tolerance_verifier_carries_gym_evidence():
    from titaninfra.rl.rl_gym import decimal_arithmetic_reward

    sample = make_decimal_sample()
    output = decimal_arithmetic_reward(sample, make_completion("\\boxed{10.001}"))
    assert output.reward == 1.0
    assert output.breakdown["correct"] == 1.0
    assert output.breakdown["extracted"] == "10.001"
    assert output.breakdown["expected"] == "10.000"
    assert output.breakdown["tolerance"] == "0.001"
    assert output.breakdown["verifier_version"] == "rl_gym/1"
    assert output.breakdown["source_dataset"] == "decimal_arithmetic"
    assert output.breakdown["source_index"] == 0


def test_decimal_exact_plus_tolerance_composition_scores():
    from titaninfra.rl.rl_gym import decimal_arithmetic_reward, decimal_exact_reward
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, ResolvedRewardTerm

    sample = make_decimal_sample()
    fn = ComposedRewardFn((
        ResolvedRewardTerm(path="gym:decimal_exact", fn=decimal_exact_reward, weight=1.0),
        ResolvedRewardTerm(path="gym:decimal_tolerance", fn=decimal_arithmetic_reward, weight=1.0),
    ))

    exact = fn(sample, make_completion("\\boxed{10.000}"))
    assert exact.reward == 1.0
    assert exact.breakdown["terms"]["gym:decimal_exact"]["reward"] == 1.0
    assert exact.breakdown["terms"]["gym:decimal_tolerance"]["reward"] == 1.0

    tolerance_only = fn(sample, make_completion("10.0005"))
    assert tolerance_only.reward == 0.5
    assert tolerance_only.breakdown["terms"]["gym:decimal_exact"]["reward"] == 0.0
    assert tolerance_only.breakdown["terms"]["gym:decimal_tolerance"]["reward"] == 1.0
    assert tolerance_only.breakdown["source_dataset"] == "decimal_arithmetic"

    outside = fn(sample, make_completion("10.002"))
    assert outside.reward == 0.0
    assert outside.breakdown["terms"]["gym:decimal_exact"]["reward"] == 0.0
    assert outside.breakdown["terms"]["gym:decimal_tolerance"]["reward"] == 0.0


def test_word_rank_uses_average_ties_and_ignores_input_order():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward

    sample = make_word_sample(expected=["apple", "banana", "cedar"])
    low = make_text_rollout("cedar, banana, apple", reward=None)
    high = make_text_rollout("apple, banana, cedar", reward=None)
    tied = make_text_rollout("cedar, banana, apple", reward=None)
    forward = word_sorting_rank_reward(sample, (low, high, tied))
    reverse = word_sorting_rank_reward(sample, (tied, high, low))
    assert forward[1].reward == 1.0
    assert forward[0].reward == forward[2].reward == 0.25
    assert reverse[0].reward == reverse[2].reward == 0.25
    assert forward[0].breakdown["rank"] == 2.5
    assert forward[0].breakdown["tie_count"] == 1
    assert forward[0].breakdown["eligible_count"] == 3
    assert forward[0].breakdown["base_reward"] == 1 / 3
    assert forward[0].breakdown["verifier_version"] == "rl_gym/1"
    assert forward[0].breakdown["source_dataset"] == "word_sorting"
    assert forward[0].breakdown["source_index"] == 0
    assert forward[1].breakdown["rank"] == 1.0
    assert forward[1].breakdown["tie_count"] == 0
    assert forward[1].breakdown["base_reward"] == 1.0
    assert reverse[1].breakdown["rank"] == 1.0


def test_word_rank_singleton_gets_half():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward

    sample = make_word_sample(expected=["apple", "banana"])
    (output,) = word_sorting_rank_reward(sample, (make_text_rollout("apple, banana"),))
    assert output.reward == 0.5
    assert output.breakdown["rank"] == 1.0
    assert output.breakdown["tie_count"] == 0
    assert output.breakdown["eligible_count"] == 1


def test_word_rank_all_equal_scores_get_half():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward

    sample = make_word_sample(expected=["apple", "banana", "cedar"])
    rollouts = tuple(make_text_rollout("cedar, banana, apple") for _ in range(3))
    outputs = word_sorting_rank_reward(sample, rollouts)
    assert [output.reward for output in outputs] == [0.5, 0.5, 0.5]
    assert all(output.breakdown["rank"] == 2.0 for output in outputs)
    assert all(output.breakdown["tie_count"] == 2 for output in outputs)
    assert all(output.breakdown["eligible_count"] == 3 for output in outputs)


def test_word_rank_skips_non_trainable_siblings():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward

    sample = make_word_sample(expected=["apple", "banana", "cedar"])
    good = make_text_rollout("apple, banana, cedar")
    infra = make_rollout(status=RolloutStatus.ERROR_INFRA, with_turns=False)
    other = make_text_rollout("cedar, banana, apple")
    outputs = word_sorting_rank_reward(sample, (good, infra, other))
    assert outputs[1] is None
    # Ranks are computed over the two scoreable siblings only.
    assert outputs[0].reward == 1.0
    assert outputs[2].reward == 0.0
    assert outputs[0].breakdown["eligible_count"] == 2
    assert outputs[2].breakdown["eligible_count"] == 2
    assert outputs[2].breakdown["rank"] == 2.0


def test_word_rank_treats_trainable_zero_turn_rollouts_as_non_scoreable():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward

    sample = make_word_sample(expected=["apple", "banana", "cedar"])
    good = make_text_rollout("apple, banana, cedar")
    zero_turns = make_rollout(with_turns=False)  # COMPLETED but carries no turns
    other = make_text_rollout("cedar, banana, apple")
    outputs = word_sorting_rank_reward(sample, (good, zero_turns, other))
    assert outputs[1] is None
    # The zero-turns sibling never enters the base/rank computation.
    assert outputs[0].reward == 1.0
    assert outputs[2].reward == 0.0
    assert outputs[0].breakdown["eligible_count"] == 2
    assert outputs[2].breakdown["eligible_count"] == 2
    assert outputs[2].breakdown["rank"] == 2.0


def test_word_rank_group_term_composes_with_group_reward_fn():
    from titaninfra.rl.rl_gym.scoring import word_sorting_rank_reward
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    sample = make_word_sample(expected=["apple", "banana", "cedar"])
    group = GroupRewardFn(
        group=ResolvedGroupTerm(path="rl_gym:word_sorting_rank", fn=word_sorting_rank_reward, weight=1.0),
        term_weight_sum=0.0,
    )
    rollouts = (
        make_text_rollout("apple, banana, cedar"),
        make_rollout(status=RolloutStatus.ERROR_INFRA, with_turns=False),
        make_text_rollout("cedar, banana, apple"),
    )
    first, infra, third = group(sample, rollouts)
    assert infra is None
    assert first.reward == 1.0
    assert third.reward == 0.0
    assert first.breakdown["group"]["fn"] == "rl_gym:word_sorting_rank"
    assert first.breakdown["group"]["breakdown"]["rank"] == 1.0
    assert first.breakdown["source_dataset"] == "word_sorting"
