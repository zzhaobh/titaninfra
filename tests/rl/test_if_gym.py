"""Contracts for the instruction-following gym: data, environment, scoring, recipes.

RED until ``titaninfra.rl.gym.config``/``dataset``/``environment``/``scoring``
and ``examples.rl.kimi_if`` land: every test imports the production surface
inside the test body so collection stays clean and each test fails as a
missing-name failure instead of a collection error.

Pinned contracts (plan Task 3):

* ``IFGymConfig`` — strict typed ``source``/``split``/``size``/``seed`` with a
  derived ``max_turns`` (1 for single-turn sources, 3 for multi-turn sources)
  and the immutable provenance constants (pinned revisions, trusted import
  paths, licenses).
* ``if_gym_dataset(**kwargs) -> list[Sample]`` — original builtin fixtures
  (BSD-3-Clause) plus pinned-revision IFEval (Apache-2.0) and Multi-IF
  (CC-BY-NC-2.0) adapters. Every external row is validated against the 25-ID
  registry: unknown IDs or malformed kwargs fail loudly and no unsupported
  row is ever filtered out. Deduplication keys on task identity plus the
  SHA-256 digest of the normalized conversation content; the digest
  partitions train/heldout deterministically so identical normalized content
  never crosses the split; selection is seeded and without replacement. HF
  loads are mocked in these tests — no network.
* ``IFMessageEnv`` — ``init`` returns the original sample messages and stores
  the follow-ups; a single-turn step is terminal; a three-turn conversation
  appends exactly two follow-up user messages and the final step is
  ``done=True, status=COMPLETED`` with no extra message; step-after-done and
  double-init fail loudly; close is idempotent.
* ``if_turn_rewards`` — the group-only rubric scores every assistant turn
  against that turn's cumulative constraints; the scalar is the constraint
  instance pass fraction over all turns with per-turn, strict-turn-average
  and strict-all evidence; non-scoreable siblings receive ``None``; unknown
  IDs, verifier errors and non-finite rewards fail loudly.
* ``make_kimi_if_config`` — synchronous critic-free PPO with the group-only
  composite rubric at weight 1.0 (the config matrix itself lives in
  ``test_public_config.py``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Sample, Turn

# ---------------------------------------------------------------------------
# Shared doubles and fixture-row factories
# ---------------------------------------------------------------------------


def _completion(text: str, request_id: str = "completion", policy_version: int = 0) -> Completion:
    return Completion(
        token_ids=(1,),
        behavior_logprobs=(-0.1,),
        finish_reason="stop",
        policy_version=policy_version,
        message={"role": "assistant", "content": text},
        request_id=request_id,
    )


def _rollout(
    sample_id: str,
    texts: tuple[str, ...],
    *,
    status: RolloutStatus = RolloutStatus.COMPLETED,
    policy_version: int = 0,
) -> Rollout:
    return Rollout(
        sample_id=sample_id,
        policy_version=policy_version,
        status=status,
        turns=tuple(
            Turn(completion=_completion(text, request_id=f"{sample_id}-turn-{index}"))
            for index, text in enumerate(texts)
        ),
    )


def _ifeval_row(key: int, prompt: str, ids: list[str], kwargs_list: list[dict]) -> dict:
    return {"key": key, "prompt": prompt, "instruction_id_list": ids, "kwargs": kwargs_list}


def _multi_if_row(key: str, turns: list[tuple[str, list[str], list[dict]]], language: str = "English") -> dict:
    """Fabricate one Multi-IF row in the real double-encoded JSON schema."""
    row = {"key": key, "turn_index": 0, "language": language}
    for number, (prompt, ids, kwargs_list) in enumerate(turns, start=1):
        row[f"turn_{number}_prompt"] = json.dumps({"role": "user", "content": prompt})
        row[f"turn_{number}_instruction_id_list"] = json.dumps(ids)
        row[f"turn_{number}_kwargs"] = json.dumps([json.dumps(kwargs) for kwargs in kwargs_list])
    return row


def _expected_partition(texts: tuple[str, ...]) -> str:
    """Test-local pin of the documented split rule: SHA-256 over the
    normalized ``user:<whitespace-collapsed content>`` lines, first 8 hex
    chars mod 10 == 0 -> heldout, else train."""
    normalized = "\n".join("user:" + " ".join(text.split()) for text in texts)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return "heldout" if int(digest[:8], 16) % 10 == 0 else "train"


def _three_turn_sample() -> Sample:
    prompts = (
        "Tell me a fun fact about octopuses. Your entire response must be in English and in all lowercase letters.",
        "Now give exactly 2 markdown bullet points about octopus intelligence, still in all lowercase letters.",
        'Finally, finish your response with the exact phrase "the end." and keep everything lowercase.',
    )
    lowercase = {"instruction_id": "change_case:english_lowercase", "kwargs": {}}
    bullets = {"instruction_id": "detectable_format:number_bullet_lists", "kwargs": {"num_bullets": 2}}
    end = {"instruction_id": "startend:end_checker", "kwargs": {"end_phrase": "the end."}}
    return Sample(
        sample_id="if-multi-test",
        messages=({"role": "user", "content": prompts[0]},),
        metadata={
            "kind": "if_multi",
            "task_id": "if-multi-test",
            "source": "builtin_multi",
            "source_dataset": "titaninfra.if_gym",
            "source_index": 0,
            "source_revision": "builtin",
            "license": "BSD-3-Clause",
            "env_version": "1",
            "verifier_version": "if_gym/1",
            "split": "train",
            "num_turns": 3,
            "turn_prompts": prompts,
            "turn_constraints": (
                (lowercase,),
                (lowercase, bullets),
                (lowercase, bullets, end),
            ),
            "followup_messages": (
                {"role": "user", "content": prompts[1]},
                {"role": "user", "content": prompts[2]},
            ),
            "content_digest": "test",
        },
    )


_PASSING_TURNS = (
    "here is a fun fact about octopuses.",
    "* octopuses have three hearts\n* they are very smart",
    "* eight arms\n* three hearts\nthe end.",
)
# Turn 0 violates english_lowercase; turns 1 and 2 pass their cumulative
# constraints. A final-completion-only rubric would score this rollout 1.0.
_EARLY_FAILURE_TURNS = (
    "Here Is A Fun Fact About Octopuses.",
    "* octopuses have three hearts\n* they are very smart",
    "* eight arms\n* three hearts\nthe end.",
)


# ---------------------------------------------------------------------------
# IFGymConfig and provenance constants
# ---------------------------------------------------------------------------


def test_if_gym_config_is_strict_frozen_and_derives_turns():
    from pydantic import ValidationError

    from titaninfra.rl.gym import IFGymConfig

    config = IFGymConfig()
    assert config.source == "builtin_single"
    assert config.split == "train"
    assert config.size == 4
    assert config.seed == 0
    assert config.max_turns == 1
    assert IFGymConfig(source="ifeval").max_turns == 1
    assert IFGymConfig(source="builtin_multi").max_turns == 3
    assert IFGymConfig(source="multi_if").max_turns == 3

    with pytest.raises(ValidationError):
        IFGymConfig(source="gsm8k")
    with pytest.raises(ValidationError):
        IFGymConfig(split="validation")
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValidationError):
            IFGymConfig(size=bad)
    for bad in (-1, True, 1.5, "0"):
        with pytest.raises(ValidationError):
            IFGymConfig(seed=bad)
    with pytest.raises(ValidationError):
        IFGymConfig(unknown=True)
    with pytest.raises(ValidationError):
        config.size = 8  # frozen


def test_pinned_provenance_constants():
    from titaninfra.rl.gym import config as if_config

    assert if_config.IFEVAL_REVISION == "966cd89545d6b6acfd7638bc708b98261ca58e84"
    assert if_config.MULTI_IF_REVISION == "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa"
    assert if_config.IF_DATASET_PATH == "titaninfra.rl.gym:if_gym_dataset"
    assert if_config.IF_FACTORY_PATH == "titaninfra.rl.gym:make_if_environment"
    assert if_config.IF_GROUP_REWARD_PATH == "titaninfra.rl.gym:if_turn_rewards"
    assert if_config.IFEVAL_DATASET == "google/IFEval"
    assert if_config.MULTI_IF_DATASET == "facebook/Multi-IF"
    assert if_config.IFEVAL_LICENSE == "Apache-2.0"
    assert if_config.MULTI_IF_LICENSE == "CC-BY-NC-2.0"


# ---------------------------------------------------------------------------
# Builtin fixtures
# ---------------------------------------------------------------------------


def test_builtin_single_train_fixtures_are_original_and_provenance_complete():
    from titaninfra.rl.gym import SUPPORTED_INSTRUCTION_IDS, if_gym_dataset

    samples = if_gym_dataset(source="builtin_single", split="train", size=6, seed=0)

    assert len(samples) == 6
    assert len({sample.sample_id for sample in samples}) == 6
    for sample in samples:
        metadata = sample.metadata
        assert metadata["kind"] == "if_single"
        assert metadata["source"] == "builtin_single"
        assert metadata["source_dataset"] == "titaninfra.if_gym"
        assert metadata["source_revision"] == "builtin"
        assert metadata["license"] == "BSD-3-Clause"
        assert metadata["env_version"] == "1"
        assert metadata["verifier_version"] == "if_gym/1"
        assert metadata["split"] == "train"
        assert metadata["num_turns"] == 1
        assert metadata["followup_messages"] == ()
        assert len(metadata["turn_constraints"]) == 1
        assert len(metadata["turn_prompts"]) == 1
        assert metadata["content_digest"]
        assert sample.messages == ({"role": "user", "content": metadata["turn_prompts"][0]},)
        for turn in metadata["turn_constraints"]:
            assert turn, "every turn must carry at least one constraint"
            for constraint in turn:
                assert constraint["instruction_id"] in SUPPORTED_INSTRUCTION_IDS
                assert isinstance(constraint["kwargs"], dict)


def test_builtin_multi_train_fixtures_are_three_turn_cumulative():
    from titaninfra.rl.gym import SUPPORTED_INSTRUCTION_IDS, if_gym_dataset

    samples = if_gym_dataset(source="builtin_multi", split="train", size=6, seed=0)

    assert len(samples) == 6
    assert len({sample.sample_id for sample in samples}) == 6
    for sample in samples:
        metadata = sample.metadata
        assert metadata["kind"] == "if_multi"
        assert metadata["source"] == "builtin_multi"
        assert metadata["num_turns"] == 3
        assert len(metadata["turn_constraints"]) == 3
        assert len(metadata["turn_prompts"]) == 3
        assert len(metadata["followup_messages"]) == 2
        for followup in metadata["followup_messages"]:
            assert followup["role"] == "user"
            assert followup["content"].strip()
        # The follow-ups are exactly the turn-2 and turn-3 user instructions.
        assert metadata["followup_messages"][0]["content"] == metadata["turn_prompts"][1]
        assert metadata["followup_messages"][1]["content"] == metadata["turn_prompts"][2]
        # Constraints accumulate: turn N's list starts with turn N-1's list.
        for earlier, later in zip(metadata["turn_constraints"], metadata["turn_constraints"][1:], strict=False):
            earlier_keys = [(c["instruction_id"], json.dumps(c["kwargs"], sort_keys=True)) for c in earlier]
            later_keys = [(c["instruction_id"], json.dumps(c["kwargs"], sort_keys=True)) for c in later]
            assert later_keys[: len(earlier_keys)] == earlier_keys
        for turn in metadata["turn_constraints"]:
            for constraint in turn:
                assert constraint["instruction_id"] in SUPPORTED_INSTRUCTION_IDS


def test_builtin_heldout_fixtures_are_disjoint_from_train():
    from titaninfra.rl.gym import if_gym_dataset

    for source in ("builtin_single", "builtin_multi"):
        train = if_gym_dataset(source=source, split="train", size=6, seed=0)
        heldout = if_gym_dataset(source=source, split="heldout", size=4, seed=0)
        assert len(heldout) == 4
        train_digests = {sample.metadata["content_digest"] for sample in train}
        heldout_digests = {sample.metadata["content_digest"] for sample in heldout}
        assert train_digests.isdisjoint(heldout_digests)
        assert {sample.sample_id for sample in train}.isdisjoint({sample.sample_id for sample in heldout})
        # The normalized content itself is disjoint, not only the digests.
        train_texts = {tuple(sample.metadata["turn_prompts"]) for sample in train}
        heldout_texts = {tuple(sample.metadata["turn_prompts"]) for sample in heldout}
        assert train_texts.isdisjoint(heldout_texts)
        for sample in heldout:
            assert sample.metadata["split"] == "heldout"


def test_builtin_dataset_selection_is_seeded_deterministic_without_replacement():
    from titaninfra.rl.gym import if_gym_dataset

    first = if_gym_dataset(source="builtin_single", split="train", size=3, seed=7)
    second = if_gym_dataset(source="builtin_single", split="train", size=3, seed=7)
    assert [sample.sample_id for sample in first] == [sample.sample_id for sample in second]
    assert len({sample.sample_id for sample in first}) == 3

    other_seed = if_gym_dataset(source="builtin_single", split="train", size=3, seed=8)
    assert [sample.sample_id for sample in other_seed] != [sample.sample_id for sample in first]

    # A full-pool draw selects every fixture regardless of the seed.
    full_a = if_gym_dataset(source="builtin_single", split="train", size=6, seed=7)
    full_b = if_gym_dataset(source="builtin_single", split="train", size=6, seed=0)
    assert {sample.sample_id for sample in full_a} == {sample.sample_id for sample in full_b}

    with pytest.raises(ValueError, match="size"):
        if_gym_dataset(source="builtin_single", split="train", size=7, seed=0)
    with pytest.raises(ValueError, match="size"):
        if_gym_dataset(source="builtin_multi", split="heldout", size=5, seed=0)


def test_dataset_kwargs_round_trip_through_json():
    from titaninfra.rl.gym import IFGymConfig, if_gym_dataset

    config = IFGymConfig(source="builtin_multi", split="heldout", size=2, seed=3)
    direct = if_gym_dataset(**config.model_dump(mode="json"))
    via_json = if_gym_dataset(**json.loads(json.dumps(config.model_dump(mode="json"))))
    assert [sample.sample_id for sample in direct] == [sample.sample_id for sample in via_json]
    assert len(direct) == 2


# ---------------------------------------------------------------------------
# External adapters (mocked HF rows; no network)
# ---------------------------------------------------------------------------


def _ifeval_fixture_rows() -> list[dict]:
    rows = []
    for index in range(24):
        rows.append(
            _ifeval_row(
                2000 + index,
                f"Write a short note about topic {index}. Do not use any commas in your response.",
                ["punctuation:no_comma"],
                [{}],
            )
        )
    # Schema corner cases: duplicate instruction IDs with different kwargs,
    # and a repeat_prompt row whose prompt_to_repeat mirrors the real data.
    rows.append(
        _ifeval_row(
            3000,
            "Use words with all capital letters to highlight key abilities, less than 5 times and at least 1 time.",
            ["change_case:capital_word_frequency", "change_case:capital_word_frequency"],
            [
                {"capital_relation": "less than", "capital_frequency": 5},
                {"capital_relation": "at least", "capital_frequency": 1},
            ],
        )
    )
    rows.append(
        _ifeval_row(
            3001,
            "Write an email to my boss telling him that I am quitting. First repeat the request word for word.",
            ["combination:repeat_prompt"],
            [{"prompt_to_repeat": "Write an email to my boss telling him that I am quitting."}],
        )
    )
    # A valid but deliberately hard row: validation must keep it (no filtering
    # of difficult rows); only unknown IDs or malformed kwargs may fail.
    rows.append(
        _ifeval_row(
            3002,
            "Write a very long essay about the history of the internet.",
            ["length_constraints:number_words"],
            [{"relation": "at least", "num_words": 5000}],
        )
    )
    return rows


def test_ifeval_adapter_parses_pinned_schema_and_keeps_every_valid_row(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset
    from titaninfra.rl.gym.config import IFEVAL_REVISION

    rows = _ifeval_fixture_rows()
    calls = []

    def fake_load(revision):
        calls.append(revision)
        return list(rows)

    monkeypatch.setattr(if_dataset, "load_ifeval_rows", fake_load)

    groups = {"train": [], "heldout": []}
    for row in rows:
        groups[_expected_partition((row["prompt"],))].append(f"ifeval-{row['key']}")
    assert groups["train"], "fixture rows must cover the train partition"
    assert groups["heldout"], "fixture rows must cover the heldout partition"

    for split, expected_ids in groups.items():
        samples = if_dataset.if_gym_dataset(source="ifeval", split=split, size=len(expected_ids), seed=0)
        assert sorted(sample.sample_id for sample in samples) == sorted(expected_ids)
        for sample in samples:
            metadata = sample.metadata
            assert metadata["source"] == "ifeval"
            assert metadata["source_dataset"] == "google/IFEval"
            assert metadata["source_revision"] == IFEVAL_REVISION
            assert metadata["license"] == "Apache-2.0"
            assert metadata["split"] == split
            assert metadata["kind"] == "if_single"
            assert metadata["num_turns"] == 1
            assert metadata["followup_messages"] == ()
            assert isinstance(metadata["source_index"], int)
    # The pinned revision is the only revision ever requested.
    assert calls and set(calls) == {IFEVAL_REVISION}

    # Row-level parsing: duplicate IDs with different kwargs are preserved.
    train = if_dataset.if_gym_dataset(source="ifeval", split="train", size=len(groups["train"]), seed=0)
    heldout = if_dataset.if_gym_dataset(source="ifeval", split="heldout", size=len(groups["heldout"]), seed=0)
    by_id = {sample.sample_id: sample for sample in (*train, *heldout)}
    duplicate = by_id["ifeval-3000"]
    assert [c["instruction_id"] for c in duplicate.metadata["turn_constraints"][0]] == [
        "change_case:capital_word_frequency",
        "change_case:capital_word_frequency",
    ]
    assert duplicate.metadata["turn_constraints"][0][0]["kwargs"] == {
        "capital_relation": "less than",
        "capital_frequency": 5,
    }
    repeat = by_id["ifeval-3001"]
    assert repeat.metadata["turn_constraints"][0][0]["instruction_id"] == "combination:repeat_prompt"
    assert repeat.metadata["turn_prompts"] == (repeat.messages[0]["content"],)


def test_multi_if_adapter_parses_double_encoded_turn_fields(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset
    from titaninfra.rl.gym.config import MULTI_IF_REVISION

    rows = []
    for index in range(8):
        rows.append(
            _multi_if_row(
                f"{1000 + index}:0:en",
                [
                    (
                        f"Write a short note about rivers, variation {index}. Answer in all lowercase letters.",
                        ["change_case:english_lowercase"],
                        [{}],
                    ),
                    (
                        "Now add exactly 2 markdown bullet points, still in all lowercase letters.",
                        ["change_case:english_lowercase", "detectable_format:number_bullet_lists"],
                        [{}, {"num_bullets": 2}],
                    ),
                    (
                        'Finish with the exact phrase "done." and keep everything lowercase.',
                        [
                            "change_case:english_lowercase",
                            "detectable_format:number_bullet_lists",
                            "startend:end_checker",
                        ],
                        [{}, {"num_bullets": 2}, {"end_phrase": "done."}],
                    ),
                ],
            )
        )
    calls = []

    def fake_load(revision):
        calls.append(revision)
        return list(rows)

    monkeypatch.setattr(if_dataset, "load_multi_if_rows", fake_load)

    groups = {"train": [], "heldout": []}
    for row in rows:
        texts = tuple(json.loads(row[f"turn_{n}_prompt"])["content"] for n in (1, 2, 3))
        groups[_expected_partition(texts)].append(f"multi-if-{row['key']}")
    assert groups["train"] and groups["heldout"]

    for split, expected_ids in groups.items():
        samples = if_dataset.if_gym_dataset(source="multi_if", split=split, size=len(expected_ids), seed=0)
        assert sorted(sample.sample_id for sample in samples) == sorted(expected_ids)
        for sample in samples:
            metadata = sample.metadata
            assert metadata["source"] == "multi_if"
            assert metadata["source_dataset"] == "facebook/Multi-IF"
            assert metadata["source_revision"] == MULTI_IF_REVISION
            assert metadata["license"] == "CC-BY-NC-2.0"
            assert metadata["kind"] == "if_multi"
            assert metadata["num_turns"] == 3
            assert metadata["language"] == "English"
            assert len(metadata["followup_messages"]) == 2
            # Cumulative constraints are preserved exactly as published.
            turn_ids = [[c["instruction_id"] for c in turn] for turn in metadata["turn_constraints"]]
            assert turn_ids[0] == ["change_case:english_lowercase"]
            assert turn_ids[1] == ["change_case:english_lowercase", "detectable_format:number_bullet_lists"]
            assert turn_ids[2] == [
                "change_case:english_lowercase",
                "detectable_format:number_bullet_lists",
                "startend:end_checker",
            ]
            assert metadata["turn_constraints"][2][1]["kwargs"] == {"num_bullets": 2}
            # The follow-ups are the parsed turn-2/turn-3 user messages.
            assert metadata["followup_messages"][0]["role"] == "user"
            assert metadata["followup_messages"][0]["content"] == metadata["turn_prompts"][1]
            assert metadata["followup_messages"][1]["content"] == metadata["turn_prompts"][2]
            assert sample.messages == ({"role": "user", "content": metadata["turn_prompts"][0]},)
    assert calls and set(calls) == {MULTI_IF_REVISION}


def test_multi_if_adapter_supports_published_two_turn_rows_and_rejects_partial_nulls(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset

    # 56 of the 4501 rows at the pinned revision carry turn_3_* as null
    # together: they are published two-turn conversations, not malformed rows,
    # and must be kept (never filtered) with one follow-up.
    rows = []
    for index in range(6):
        row = _multi_if_row(
            f"{2000 + index}:0:en",
            [
                (
                    f"Write a short note about deserts, variation {index}. Answer in all lowercase letters.",
                    ["change_case:english_lowercase"],
                    [{}],
                ),
                (
                    "Add exactly 2 markdown bullet points, still in all lowercase letters.",
                    ["change_case:english_lowercase", "detectable_format:number_bullet_lists"],
                    [{}, {"num_bullets": 2}],
                ),
            ],
        )
        row["turn_3_prompt"] = None
        row["turn_3_instruction_id_list"] = None
        row["turn_3_kwargs"] = None
        rows.append(row)
    monkeypatch.setattr(if_dataset, "load_multi_if_rows", lambda revision: list(rows))

    groups = {"train": [], "heldout": []}
    for row in rows:
        texts = tuple(json.loads(row[f"turn_{n}_prompt"])["content"] for n in (1, 2))
        groups[_expected_partition(texts)].append(f"multi-if-{row['key']}")
    assert groups["train"] and groups["heldout"]
    for split, expected_ids in groups.items():
        samples = if_dataset.if_gym_dataset(source="multi_if", split=split, size=len(expected_ids), seed=0)
        assert sorted(sample.sample_id for sample in samples) == sorted(expected_ids)
        for sample in samples:
            metadata = sample.metadata
            assert metadata["kind"] == "if_multi"
            assert metadata["num_turns"] == 2
            assert len(metadata["turn_constraints"]) == 2
            assert len(metadata["followup_messages"]) == 1
            assert metadata["followup_messages"][0]["content"] == metadata["turn_prompts"][1]

    # A two-turn sample drives the environment to completion after one follow-up.
    from titaninfra.rl.gym import IFMessageEnv

    sample = if_dataset.if_gym_dataset(source="multi_if", split="train", size=1, seed=0)[0]

    async def exercise():
        env = IFMessageEnv()
        await env.init(sample)
        first = await env.step({"role": "assistant", "content": "a1"})
        assert first.done is False
        assert first.messages == (sample.metadata["followup_messages"][0],)
        second = await env.step({"role": "assistant", "content": "a2"})
        assert second.done is True
        assert second.status is RolloutStatus.COMPLETED
        assert second.messages == ()
        await env.close()

    asyncio.run(exercise())

    # Partial-null turn fields are malformed: loud failure, never a guess.
    partial = _multi_if_row(
        "3000:0:en",
        [
            (
                "Write a short note about deserts. Answer in all lowercase letters.",
                ["change_case:english_lowercase"],
                [{}],
            ),
            ("Add exactly 2 markdown bullet points, still lowercase.", ["change_case:english_lowercase"], [{}]),
        ],
    )
    partial["turn_3_prompt"] = json.dumps({"role": "user", "content": "Keep going."})
    partial["turn_3_instruction_id_list"] = None
    partial["turn_3_kwargs"] = None
    monkeypatch.setattr(if_dataset, "load_multi_if_rows", lambda revision: [partial])
    with pytest.raises(ValueError, match="turn 3"):
        if_dataset.if_gym_dataset(source="multi_if", split="train", size=1, seed=0)

    # A single-turn row does not belong to the multi-turn source: loud failure.
    one_turn = _multi_if_row(
        "3001:0:en",
        [
            (
                "Write a short note about forests. Answer in all lowercase letters.",
                ["change_case:english_lowercase"],
                [{}],
            )
        ],
    )
    monkeypatch.setattr(if_dataset, "load_multi_if_rows", lambda revision: [one_turn])
    with pytest.raises(ValueError, match="at least 2 turns"):
        if_dataset.if_gym_dataset(source="multi_if", split="train", size=1, seed=0)


def test_external_rows_with_unknown_or_malformed_instructions_fail_loudly(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset

    def load_rows(rows):
        monkeypatch.setattr(if_dataset, "load_ifeval_rows", lambda revision: list(rows))

    load_rows([_ifeval_row(1, "Valid prompt.", ["keywords:does_not_exist"], [{}])])
    with pytest.raises(ValueError, match="unsupported instruction ID"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)

    load_rows([_ifeval_row(1, "Valid prompt.", ["keywords:frequency"], [{}])])
    with pytest.raises(ValueError, match="missing required kwargs"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)

    load_rows(
        [
            _ifeval_row(
                1,
                "Valid prompt.",
                ["keywords:frequency"],
                [{"keyword": "cat", "relation": "more than", "frequency": 2}],
            )
        ]
    )
    with pytest.raises(ValueError, match="relation"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)

    load_rows(
        [
            _ifeval_row(
                1,
                "Valid prompt.",
                ["keywords:frequency"],
                [{"keyword": "cat", "relation": "at least", "frequency": "high"}],
            )
        ]
    )
    with pytest.raises(TypeError, match="frequency"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)

    # A malformed row anywhere in the dataset fails the whole load loudly —
    # unsupported rows are never silently filtered out.
    load_rows(
        [
            _ifeval_row(1, "Valid prompt one.", ["punctuation:no_comma"], [{}]),
            _ifeval_row(2, "Broken prompt.", ["keywords:does_not_exist"], [{}]),
            _ifeval_row(3, "Valid prompt three.", ["punctuation:no_comma"], [{}]),
        ]
    )
    with pytest.raises(ValueError, match="unsupported instruction ID"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)


def test_external_dedup_keys_on_identity_and_normalized_content(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset

    original = _ifeval_row(10, "Write a note about the sea. Do not use any commas.", ["punctuation:no_comma"], [{}])
    # Same normalized content (whitespace-only difference), different key.
    whitespace_duplicate = _ifeval_row(
        11, "Write  a   note about the sea.   Do not use any commas.", ["punctuation:no_comma"], [{}]
    )
    fillers = [
        _ifeval_row(
            100 + index, f"Write a distinct note number {index}. No commas allowed.", ["punctuation:no_comma"], [{}]
        )
        for index in range(6)
    ]
    rows = [original, whitespace_duplicate, *fillers]
    monkeypatch.setattr(if_dataset, "load_ifeval_rows", lambda revision: list(rows))

    # Expected pools after dedup: first occurrence per normalized content.
    groups = {"train": [], "heldout": []}
    seen_normalized = set()
    for row in rows:
        normalized = " ".join(row["prompt"].split())
        if normalized in seen_normalized:
            continue
        seen_normalized.add(normalized)
        groups[_expected_partition((row["prompt"],))].append(row)
    assert groups["train"] and groups["heldout"]

    selected = []
    for split, group in groups.items():
        selected.extend(if_dataset.if_gym_dataset(source="ifeval", split=split, size=len(group), seed=0))

    # The whitespace duplicate shares the digest, lands in the same partition
    # and is deduplicated: exactly one sample carries the normalized content.
    digests = [sample.metadata["content_digest"] for sample in selected]
    assert len(digests) == len(set(digests))
    sea_samples = [sample for sample in selected if "sea" in sample.messages[0]["content"]]
    assert len(sea_samples) == 1
    assert sea_samples[0].sample_id == "ifeval-10"  # first occurrence wins

    # Identity collision with divergent content is data corruption: fail loud.
    colliding = [
        _ifeval_row(10, "Write a note about the sea. Do not use any commas.", ["punctuation:no_comma"], [{}]),
        _ifeval_row(10, "A completely different prompt about mountains.", ["punctuation:no_comma"], [{}]),
    ]
    monkeypatch.setattr(if_dataset, "load_ifeval_rows", lambda revision: list(colliding))
    with pytest.raises(ValueError, match="ifeval-10"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=1, seed=0)


def test_external_split_isolation_is_by_normalized_content_digest(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset

    rows = [
        _ifeval_row(
            400 + index, f"Write a distinct heldout probe note {index}. No commas.", ["punctuation:no_comma"], [{}]
        )
        for index in range(30)
    ]
    monkeypatch.setattr(if_dataset, "load_ifeval_rows", lambda revision: list(rows))

    groups = {"train": [], "heldout": []}
    for row in rows:
        groups[_expected_partition((row["prompt"],))].append(row)
    assert groups["train"] and groups["heldout"]

    train = if_dataset.if_gym_dataset(source="ifeval", split="train", size=len(groups["train"]), seed=0)
    heldout = if_dataset.if_gym_dataset(source="ifeval", split="heldout", size=len(groups["heldout"]), seed=0)
    train_digests = {sample.metadata["content_digest"] for sample in train}
    heldout_digests = {sample.metadata["content_digest"] for sample in heldout}
    assert train_digests.isdisjoint(heldout_digests)
    # Every row lands in exactly one partition: nothing is dropped or duplicated.
    assert len(train) + len(heldout) == len(rows)
    for sample in (*train, *heldout):
        assert (
            sample.metadata["content_digest"]
            == hashlib.sha256(("user:" + " ".join(sample.messages[0]["content"].split())).encode("utf-8")).hexdigest()
        )

    # Selection is seeded, deterministic and without replacement.
    again = if_dataset.if_gym_dataset(source="ifeval", split="train", size=2, seed=5)
    repeat = if_dataset.if_gym_dataset(source="ifeval", split="train", size=2, seed=5)
    assert [sample.sample_id for sample in again] == [sample.sample_id for sample in repeat]
    assert len({sample.sample_id for sample in again}) == 2
    with pytest.raises(ValueError, match="size"):
        if_dataset.if_gym_dataset(source="ifeval", split="train", size=len(rows) + 1, seed=0)


# ---------------------------------------------------------------------------
# IFMessageEnv
# ---------------------------------------------------------------------------


def test_single_turn_environment_step_is_terminal_and_lifecycle_is_strict():
    from titaninfra.rl.gym import IFMessageEnv, if_gym_dataset

    sample = if_gym_dataset(source="builtin_single", split="train", size=1, seed=0)[0]

    async def exercise():
        env = IFMessageEnv()
        with pytest.raises(ValueError, match="init"):
            await env.step({"role": "assistant", "content": "a"})
        init = await env.init(sample)
        assert init.messages == tuple(sample.messages)
        with pytest.raises(ValueError, match="already initialized"):
            await env.init(sample)
        step = await env.step({"role": "assistant", "content": "a"})
        assert step.done is True
        assert step.status is RolloutStatus.COMPLETED
        assert step.messages == ()
        with pytest.raises(ValueError, match="done"):
            await env.step({"role": "assistant", "content": "b"})
        await env.close()
        await env.close()  # idempotent
        with pytest.raises(ValueError, match="closed"):
            await env.init(sample)
        with pytest.raises(ValueError, match="closed"):
            await env.step({"role": "assistant", "content": "c"})

    asyncio.run(exercise())


def test_three_turn_environment_appends_exactly_two_followups_then_completes():
    from titaninfra.rl.gym import IFMessageEnv, if_gym_dataset

    sample = if_gym_dataset(source="builtin_multi", split="train", size=1, seed=0)[0]
    followups = sample.metadata["followup_messages"]

    async def exercise():
        env = IFMessageEnv()
        init = await env.init(sample)
        assert init.messages == tuple(sample.messages)

        first = await env.step({"role": "assistant", "content": "a1"})
        assert first.done is False
        assert first.status is None
        assert first.messages == (followups[0],)

        second = await env.step({"role": "assistant", "content": "a2"})
        assert second.done is False
        assert second.status is None
        assert second.messages == (followups[1],)

        third = await env.step({"role": "assistant", "content": "a3"})
        assert third.done is True
        assert third.status is RolloutStatus.COMPLETED
        assert third.messages == ()

        with pytest.raises(ValueError, match="done"):
            await env.step({"role": "assistant", "content": "a4"})
        await env.close()
        await env.close()

    asyncio.run(exercise())


def test_environment_rejects_malformed_followup_metadata_loudly():
    from titaninfra.rl.gym import IFMessageEnv, if_gym_dataset

    base = if_gym_dataset(source="builtin_multi", split="train", size=1, seed=0)[0]
    bad_values = (
        "not-a-sequence",
        ({"role": "assistant", "content": "forged"},),
        ({"role": "user", "content": ""},),
        ({"role": "user"},),
        ("plain text",),
    )
    for bad in bad_values:
        sample = Sample(
            sample_id=base.sample_id,
            messages=base.messages,
            metadata={**base.metadata, "followup_messages": bad},
        )

        async def exercise(sample=sample):
            env = IFMessageEnv()
            with pytest.raises(ValueError, match="followup"):
                await env.init(sample)
            await env.close()

        asyncio.run(exercise())


def test_make_environment_returns_a_fresh_env_per_call():
    from titaninfra.rl.gym import IFMessageEnv, make_if_environment

    first = make_if_environment()
    second = make_if_environment()
    assert type(first) is IFMessageEnv
    assert first is not second


# ---------------------------------------------------------------------------
# if_turn_rewards (cumulative per-turn group rubric)
# ---------------------------------------------------------------------------


def test_if_turn_rewards_scores_every_turn_and_exposes_the_early_failure():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    rollout = _rollout(sample.sample_id, _EARLY_FAILURE_TURNS)

    (output,) = if_turn_rewards(sample, (rollout,))

    # The final completion passes every cumulative constraint, so a
    # final-only rubric would return 1.0; the cumulative score must not.
    assert output.reward < 1.0
    assert output.reward == pytest.approx(5 / 6)
    breakdown = output.breakdown
    assert breakdown["verifier_version"] == "if_gym/1"
    assert breakdown["source_dataset"] == "titaninfra.if_gym"
    assert breakdown["strict_all"] == 0.0
    assert breakdown["strict_turn_average"] == pytest.approx(2 / 3)
    turns = breakdown["turns"]
    assert [turn["turn_index"] for turn in turns] == [0, 1, 2]
    # The failing early turn is identified, with the failing instruction named.
    assert turns[0]["pass_fraction"] == 0.0
    assert turns[0]["strict_pass"] is False
    assert turns[0]["instructions"][0]["instruction_id"] == "change_case:english_lowercase"
    assert turns[0]["instructions"][0]["passed"] is False
    assert turns[1]["pass_fraction"] == 1.0
    assert turns[2]["pass_fraction"] == 1.0
    # The evidence is JSON-safe for rollout dumps.
    json.dumps(breakdown)


def test_if_turn_rewards_full_pass_and_strict_metrics():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    (output,) = if_turn_rewards(sample, (_rollout(sample.sample_id, _PASSING_TURNS),))

    assert output.reward == 1.0
    assert output.breakdown["strict_all"] == 1.0
    assert output.breakdown["strict_turn_average"] == 1.0
    assert all(turn["strict_pass"] for turn in output.breakdown["turns"])


def test_if_turn_rewards_returns_none_for_non_scoreable_siblings():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    scoreable = _rollout(sample.sample_id, _PASSING_TURNS)
    infra = Rollout(sample_id=sample.sample_id, policy_version=0, status=RolloutStatus.ERROR_INFRA, turns=())
    empty = Rollout(sample_id=sample.sample_id, policy_version=0, status=RolloutStatus.COMPLETED, turns=())

    outputs = if_turn_rewards(sample, (scoreable, infra, empty))

    assert len(outputs) == 3
    assert outputs[0] is not None and outputs[0].reward == 1.0
    assert outputs[1] is None
    assert outputs[2] is None


def test_if_turn_rewards_fails_loudly_on_unknown_ids_and_contract_violations():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    rollout = _rollout(sample.sample_id, _PASSING_TURNS)

    unknown = Sample(
        sample_id=sample.sample_id,
        messages=sample.messages,
        metadata={
            **sample.metadata,
            "turn_constraints": (({"instruction_id": "keywords:does_not_exist", "kwargs": {}},),),
            "turn_prompts": ("x",),
        },
    )
    with pytest.raises(ValueError, match="unsupported instruction ID"):
        if_turn_rewards(unknown, (_rollout(sample.sample_id, ("x",)),))

    empty_constraints = Sample(
        sample_id=sample.sample_id,
        messages=sample.messages,
        metadata={**sample.metadata, "turn_constraints": ((),), "turn_prompts": ("x",)},
    )
    with pytest.raises(ValueError, match="constraint"):
        if_turn_rewards(empty_constraints, (_rollout(sample.sample_id, ("x",)),))

    # More sampled turns than constraint turns is a wiring bug, never a score.
    with pytest.raises(ValueError, match="turn"):
        if_turn_rewards(sample, (_rollout(sample.sample_id, ("a", "b", "c", "d")),))

    missing = Sample(sample_id=sample.sample_id, messages=sample.messages, metadata={"kind": "if_multi"})
    with pytest.raises(ValueError, match="turn_constraints"):
        if_turn_rewards(missing, rollout)


def test_group_reward_fn_wraps_if_turn_rewards_at_weight_one():
    from titaninfra.rl.gym import if_turn_rewards
    from titaninfra.rl.rubrics.composed import GroupRewardFn, ResolvedGroupTerm

    sample = _three_turn_sample()
    passing = _rollout(sample.sample_id, _PASSING_TURNS)
    early_failure = _rollout(sample.sample_id, _EARLY_FAILURE_TURNS)
    infra = Rollout(sample_id=sample.sample_id, policy_version=0, status=RolloutStatus.ERROR_INFRA, turns=())

    group = GroupRewardFn(
        group=ResolvedGroupTerm(path="titaninfra.rl.gym:if_turn_rewards", fn=if_turn_rewards, weight=1.0),
        term_weight_sum=0.0,
    )
    outputs = group(sample, (passing, infra, early_failure))

    assert len(outputs) == 3
    assert outputs[1] is None
    # Group-only composition: the group reward is the final reward (no alpha blend).
    assert outputs[0].reward == 1.0
    assert outputs[2].reward == pytest.approx(5 / 6)
    assert outputs[0].breakdown["weights"] == {"titaninfra.rl.gym:if_turn_rewards": 1.0}
    assert outputs[0].breakdown["group"]["fn"] == "titaninfra.rl.gym:if_turn_rewards"
    json.dumps(outputs[2].breakdown)


# ---------------------------------------------------------------------------
# Partial-turn scoring: unattempted turns count as failed, never as skipped
# ---------------------------------------------------------------------------


def _two_turn_sample() -> Sample:
    prompts = (
        "Write a short note about deserts. Answer in all lowercase letters.",
        "Add exactly 2 markdown bullet points, still in all lowercase letters.",
    )
    lowercase = {"instruction_id": "change_case:english_lowercase", "kwargs": {}}
    bullets = {"instruction_id": "detectable_format:number_bullet_lists", "kwargs": {"num_bullets": 2}}
    return Sample(
        sample_id="if-multi-two-turn",
        messages=({"role": "user", "content": prompts[0]},),
        metadata={
            "kind": "if_multi",
            "task_id": "if-multi-two-turn",
            "source": "multi_if",
            "source_dataset": "facebook/Multi-IF",
            "source_index": 0,
            "source_revision": "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa",
            "license": "CC-BY-NC-2.0",
            "env_version": "1",
            "verifier_version": "if_gym/1",
            "split": "train",
            "num_turns": 2,
            "turn_prompts": prompts,
            "turn_constraints": ((lowercase,), (lowercase, bullets)),
            "followup_messages": ({"role": "user", "content": prompts[1]},),
            "content_digest": "test-two-turn",
        },
    )


def test_partial_turn_timeout_counts_unattempted_turns_as_failed():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    # One passing turn and then a timeout on a three-turn task: the two
    # unattempted turns and all their constraint instances count as failed,
    # so the reward cannot be 1.
    rollout = _rollout(
        sample.sample_id,
        ("here is a fun fact about octopuses.",),
        status=RolloutStatus.ERROR_TIMEOUT,
    )
    (output,) = if_turn_rewards(sample, (rollout,))

    assert output.reward < 1.0
    assert output.reward == pytest.approx(1 / 6)
    breakdown = output.breakdown
    assert breakdown["missing_turns"] == [1, 2]
    assert breakdown["num_turns"] == 3
    assert breakdown["num_turns_attempted"] == 1
    assert breakdown["strict_all"] == 0.0
    assert breakdown["strict_turn_average"] == pytest.approx(1 / 3)
    assert breakdown["turns"][0]["missing"] is False
    assert breakdown["turns"][0]["pass_fraction"] == 1.0
    for index in (1, 2):
        assert breakdown["turns"][index]["missing"] is True
        assert breakdown["turns"][index]["pass_fraction"] == 0.0
        assert breakdown["turns"][index]["strict_pass"] is False
        assert all(not instruction["passed"] for instruction in breakdown["turns"][index]["instructions"])
    json.dumps(breakdown)


def test_partial_turn_truncated_max_turns_counts_missing_turns():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    # Two of three turns attempted and passing: the missing final turn's three
    # constraint instances still count as failed.
    rollout = _rollout(sample.sample_id, _PASSING_TURNS[:2], status=RolloutStatus.TRUNCATED_MAX_TURNS)
    (output,) = if_turn_rewards(sample, (rollout,))

    assert output.reward == pytest.approx(3 / 6)
    assert output.breakdown["missing_turns"] == [2]
    assert output.breakdown["strict_all"] == 0.0
    assert output.breakdown["strict_turn_average"] == pytest.approx((1 + 1 + 0) / 3)


def test_complete_rollouts_are_unchanged_by_missing_turn_accounting():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    (full_pass,) = if_turn_rewards(sample, (_rollout(sample.sample_id, _PASSING_TURNS),))
    assert full_pass.reward == 1.0
    assert full_pass.breakdown["missing_turns"] == []
    assert full_pass.breakdown["num_turns_attempted"] == 3
    assert full_pass.breakdown["strict_all"] == 1.0

    (early_failure,) = if_turn_rewards(sample, (_rollout(sample.sample_id, _EARLY_FAILURE_TURNS),))
    assert early_failure.reward == pytest.approx(5 / 6)
    assert early_failure.breakdown["missing_turns"] == []


def test_two_turn_task_scoring_is_unaffected_by_missing_turn_accounting():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _two_turn_sample()
    rollout = _rollout(sample.sample_id, ("a note about deserts.", "* one\n* two"))
    (output,) = if_turn_rewards(sample, (rollout,))

    assert output.reward == 1.0
    assert output.breakdown["missing_turns"] == []
    assert output.breakdown["num_turns"] == 2
    assert output.breakdown["strict_all"] == 1.0


def test_non_scoreable_partial_rollout_stays_none_never_a_negative_reward():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    infra = _rollout(sample.sample_id, ("here is a fun fact about octopuses.",), status=RolloutStatus.ERROR_INFRA)
    (output,) = if_turn_rewards(sample, (infra,))
    assert output is None


def test_more_turns_than_constraints_still_raises_with_missing_turn_accounting():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    with pytest.raises(ValueError, match="turn"):
        if_turn_rewards(sample, (_rollout(sample.sample_id, ("a", "b", "c", "d")),))


def test_missing_completion_content_raises_with_sample_and_turn_context():
    from titaninfra.rl.gym import if_turn_rewards

    sample = _three_turn_sample()
    completion = _completion("here is a fun fact about octopuses.")
    object.__setattr__(completion, "message", {"role": "assistant"})
    rollout = Rollout(
        sample_id=sample.sample_id,
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=(Turn(completion=completion),),
    )
    with pytest.raises(ValueError, match=r"if-multi-test.*turn 0.*content"):
        if_turn_rewards(sample, (rollout,))


# ---------------------------------------------------------------------------
# Deterministic cross-version selection: SHA-256(seed + content digest) order
# ---------------------------------------------------------------------------


def _expected_selection(rows, split, seed, size, key_of, *, partitioned=True):
    """Test-local recomputation of the documented selection rule: within the
    requested partition, order by ``sha256(f"{seed}:{content_digest}")`` and
    take the first ``size`` entries (no ``random`` module involvement).
    ``partitioned=False`` for builtin pools, whose train/heldout split is
    authored rather than digest-partitioned."""
    pool = [row for row in rows if not partitioned or _expected_partition(key_of(row)) == split]
    ordered = sorted(
        pool,
        key=lambda row: hashlib.sha256(f"{seed}:{_test_digest(key_of(row))}".encode()).hexdigest(),
    )
    return ordered[:size]


def _test_digest(texts):
    normalized = "\n".join("user:" + " ".join(text.split()) for text in texts)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def test_external_selection_is_sha256_ordered_and_independently_recomputed(monkeypatch):
    from titaninfra.rl.gym import dataset as if_dataset

    rows = [
        _ifeval_row(
            500 + index, f"Write a distinct selection probe note {index}. No commas.", ["punctuation:no_comma"], [{}]
        )
        for index in range(20)
    ]
    monkeypatch.setattr(if_dataset, "load_ifeval_rows", lambda revision: list(rows))

    key_of = lambda row: (row["prompt"],)  # noqa: E731
    for seed in (0, 5, 11):
        expected = _expected_selection(rows, "train", seed, 3, key_of)
        samples = if_dataset.if_gym_dataset(source="ifeval", split="train", size=3, seed=seed)
        assert [sample.sample_id for sample in samples] == [f"ifeval-{row['key']}" for row in expected]
    # Full-partition draws keep every row regardless of the seed.
    full = if_dataset.if_gym_dataset(
        source="ifeval", split="train", size=len(_expected_selection(rows, "train", 0, 99, key_of)), seed=3
    )
    assert len(full) == len(_expected_selection(rows, "train", 0, 99, key_of))


def test_builtin_selection_is_sha256_ordered_and_independently_recomputed():
    from titaninfra.rl.gym import if_gym_dataset

    first = if_gym_dataset(source="builtin_single", split="train", size=6, seed=0)
    rows = [{"prompt": sample.messages[0]["content"], "task_id": sample.sample_id} for sample in first]
    for seed in (0, 7, 8):
        expected = _expected_selection(rows, "train", seed, 3, lambda row: (row["prompt"],), partitioned=False)
        samples = if_gym_dataset(source="builtin_single", split="train", size=3, seed=seed)
        assert [sample.sample_id for sample in samples] == [row["task_id"] for row in expected]


# ---------------------------------------------------------------------------
# make_kimi_if_config recipe
# ---------------------------------------------------------------------------


def test_kimi_if_recipe_is_synchronous_critic_free_ppo_with_group_only_rubric():
    from examples.rl.kimi_if import make_kimi_if_config
    from titaninfra.rl import CompositeRubricConfig, PPOConfig, RLConfig, SyncConfig
    from titaninfra.rl.config import IFEnvironmentConfig

    config = make_kimi_if_config(dump_folder="/nonexistent/runs", ckpt_subdir="/nonexistent/ckpt")

    assert type(config.algorithm) is PPOConfig
    assert config.algorithm.advantage_estimator == "batch_mean"
    assert config.algorithm.kl_coef == 0.0
    assert isinstance(config.schedule, SyncConfig)
    assert type(config.environment) is IFEnvironmentConfig
    assert config.environment.max_turns == 1
    assert config.environment.dataset == "titaninfra.rl.gym:if_gym_dataset"
    assert config.environment.factory == "titaninfra.rl.gym:make_if_environment"
    assert config.environment.dataset_mode == "fixed_batch"
    # The default recipe is external-independent: original builtin fixtures.
    assert config.environment.gym.source == "builtin_single"
    assert config.environment.gym.split == "train"
    assert config.environment.gym.size == config.algorithm.num_prompts_per_step
    assert config.train.global_batch_size == config.algorithm.group_size * config.algorithm.num_prompts_per_step

    assert isinstance(config.rubric, CompositeRubricConfig)
    assert config.rubric.terms == ()
    assert config.rubric.group.fn == "titaninfra.rl.gym:if_turn_rewards"
    assert config.rubric.group.weight == 1.0
    assert config.rubric.normalize == "weight_sum"

    restored = RLConfig.model_validate(config.model_dump(mode="json"))
    assert type(restored.environment) is IFEnvironmentConfig
    assert type(restored.algorithm) is PPOConfig
    assert restored == config


def test_kimi_if_recipe_multi_source_derives_three_turns_and_matching_batch():
    from examples.rl.kimi_if import make_kimi_if_config
    from titaninfra.rl.gym import IFGymConfig

    gym = IFGymConfig(source="builtin_multi", split="train", size=2, seed=1)
    config = make_kimi_if_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
        gym=gym,
    )

    assert config.environment.max_turns == 3
    assert config.algorithm.num_prompts_per_step == 2
    assert config.train.global_batch_size == config.algorithm.group_size * 2
    assert config.environment.dataset_kwargs == gym.model_dump(mode="json")


def test_legacy_if_gym_trusted_paths_normalize_to_the_unified_gym():
    """Historical resolved configs carrying ``titaninfra.rl.if_gym`` paths keep
    validating; the derived IF invariants still fire after normalization, so a
    hand-written legacy payload can never bypass them."""
    from examples.rl.kimi_if import make_kimi_if_config
    from titaninfra.rl import GroupTermConfig, RLConfig
    from titaninfra.rl.config import IFEnvironmentConfig
    from titaninfra.rl.gym.config import normalize_trusted_path

    assert normalize_trusted_path("titaninfra.rl.if_gym:if_gym_dataset") == "titaninfra.rl.gym:if_gym_dataset"
    assert normalize_trusted_path("titaninfra.rl.if_gym:make_environment") == "titaninfra.rl.gym:make_if_environment"
    assert normalize_trusted_path("titaninfra.rl.if_gym:if_turn_rewards") == "titaninfra.rl.gym:if_turn_rewards"
    assert (
        normalize_trusted_path("titaninfra.rl.if_gym.scoring:if_turn_rewards")
        == "titaninfra.rl.gym.scoring:if_turn_rewards"
    )

    term = GroupTermConfig(fn="titaninfra.rl.if_gym:if_turn_rewards", weight=1.0)
    assert term.fn == "titaninfra.rl.gym:if_turn_rewards"

    config = make_kimi_if_config(dump_folder="/nonexistent/runs", ckpt_subdir="/nonexistent/ckpt")
    payload = config.model_dump(mode="json")
    payload["environment"]["dataset"] = "titaninfra.rl.if_gym:if_gym_dataset"
    payload["environment"]["factory"] = "titaninfra.rl.if_gym:make_environment"
    payload["rubric"]["group"]["fn"] = "titaninfra.rl.if_gym:if_turn_rewards"
    restored = RLConfig.model_validate(payload)
    assert type(restored.environment) is IFEnvironmentConfig
    assert restored.environment.dataset == "titaninfra.rl.gym:if_gym_dataset"
    assert restored.environment.factory == "titaninfra.rl.gym:make_if_environment"
    assert restored.rubric.group.fn == "titaninfra.rl.gym:if_turn_rewards"

    # The derived gym-size invariant fires identically for legacy paths.
    broken = config.model_dump(mode="json")
    broken["environment"]["dataset"] = "titaninfra.rl.if_gym:if_gym_dataset"
    broken["environment"]["factory"] = "titaninfra.rl.if_gym:make_environment"
    broken["environment"]["dataset_kwargs"]["size"] = 3
    with pytest.raises(ValueError, match="num_prompts_per_step|dataset_kwargs"):
        RLConfig.model_validate(broken)
