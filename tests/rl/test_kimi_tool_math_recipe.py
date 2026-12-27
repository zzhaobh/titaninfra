"""Minimal two-turn calculator-math recipe (plan Task 3).

Expected production interfaces (``examples/rl/kimi_tool_math.py`` is new; this
file must stay RED until it lands):

* ``make_kimi_tool_math_config(*, dump_folder, ckpt_subdir,
  base_url="http://127.0.0.1:18091") -> RLConfig`` — reuses the Kimi math16
  model/AdamW/NCCL/2-trainer+2-generator topology; two fixed unique prompts,
  ``group_size=8``, ``num_prompts_per_step=2``, ``global_batch_size=16``,
  ``steps=2``, ``fixed_batch`` dataset mode, per-turn budgets
  ``max_prompt_tokens=512`` / ``max_response_tokens=256``,
  ``max_context_tokens=1024`` with a configurable train seq_len and server context 2048;
  evaluation disabled, expert replay (R3), raw rollout records and weight
  ULP enabled, controlled sampling kept.
* ``make_environment() -> MessageEnv`` — a fresh ``LocalToolEnv`` wired to the
  safe calculator; a ``ToolCallError`` out of the tool becomes
  ``RolloutStatus.ERROR_PARSE``.
* ``calculator(arguments) -> str`` — no ``eval``: an AST whitelist accepting
  only numeric constants, parentheses, unary ``+``/``-`` and binary
  ``+ - * /``; expressions are capped at 128 characters and 64 AST nodes;
  constants and intermediate results must be finite with ``abs <= 1e100``;
  anything else raises ``ToolCallError``.
* ``tool_math_dataset() -> Iterator[Sample]`` — two fixed unique arithmetic
  problems whose reference answers agree with the calculator.

Fake backend only: the env test drives ``LocalToolEnv`` with plain message
dicts. No Monarch, no vLLM, no torch; no helpers are imported from other
test files.
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from titaninfra.config import MessageEnvironmentConfig, RLConfig
from titaninfra.rl.environments import LocalToolEnv, ToolCallError
from titaninfra.rl.types import RolloutStatus, Sample


def _make_config() -> RLConfig:
    from examples.rl.kimi_tool_math import make_kimi_tool_math_config

    return make_kimi_tool_math_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )


def _dataset_samples() -> list[Sample]:
    from examples.rl.kimi_tool_math import tool_math_dataset

    return list(tool_math_dataset())


# ---------------------------------------------------------------------------
# Recipe config
# ---------------------------------------------------------------------------


def test_tool_math_config_reuses_math16_model_optimizer_nccl_and_topology():
    config = _make_config()

    assert isinstance(config, RLConfig)
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.train.optimizer.name == "AdamW"
    assert config.weights.backend == "nccl"
    assert config.weights.transfer_dtype == "bfloat16"
    assert config.weights.nccl_base_port == 29500
    assert config.resources.trainer_gpus == 2
    assert config.resources.generator_gpus == 2
    assert config.resources.rollout_workers == 1
    assert config.resources.device_ids == ("0", "1", "2", "3")
    assert config.resources.max_concurrent_rollouts == 16
    # The request timeout has to cover the environment deadline, otherwise the
    # socket aborts before the rollout reaches its own timeout. ``None``
    # disables the socket deadline.
    request_timeout = config.generator.request_timeout_seconds
    assert request_timeout is None or request_timeout >= config.environment.timeout_seconds


def test_tool_math_config_uses_two_prompts_eight_siblings_fixed_batch_two_steps():
    config = _make_config()

    assert isinstance(config.environment, MessageEnvironmentConfig)
    assert config.algorithm.group_size == 8
    assert config.algorithm.num_prompts_per_step == 2
    assert config.train.global_batch_size == 16
    assert config.train.local_batch_size == 1
    assert config.train.steps == 2
    assert config.train.seq_len == 8192
    assert config.environment.dataset == "examples.rl.kimi_tool_math:tool_math_dataset"
    assert config.environment.factory == "examples.rl.kimi_tool_math:make_environment"
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.environment.max_turns == 2
    assert config.environment.max_context_tokens == 1024
    assert config.environment.timeout_seconds == 60.0
    assert config.environment.rollout_fn is None


def test_tool_math_config_two_turn_budgets_fit_train_and_server_context():
    config = _make_config()

    assert config.rollout.max_prompt_tokens == 512
    assert config.rollout.max_response_tokens == 256
    # One full turn plus the next response fits both the training sequence
    # and the served context.
    context_floor = config.rollout.max_prompt_tokens + config.rollout.max_response_tokens
    assert config.environment.max_context_tokens >= context_floor
    total_context = config.environment.max_context_tokens + config.rollout.max_response_tokens
    assert total_context <= config.train.seq_len == 8192
    assert config.generator.max_model_len == 2048
    assert config.generator.max_tokens == config.rollout.max_response_tokens


def test_tool_math_accepts_a_train_pack_width_independent_of_serving():
    from examples.rl.kimi_tool_math import make_kimi_tool_math_config

    config = make_kimi_tool_math_config(dump_folder="/runs", ckpt_subdir="ckpt", train_seq_len=4096)
    assert config.train.seq_len == 4096
    assert config.generator.max_model_len == 2048
    with pytest.raises(ValueError, match=r"fit train.seq_len"):
        make_kimi_tool_math_config(dump_folder="/runs", ckpt_subdir="ckpt", train_seq_len=1024)


def test_tool_math_config_keeps_controlled_sampling_mirrored_on_the_generator():
    config = _make_config()

    assert config.rollout.temperature == 0.5
    assert config.rollout.top_p == 1
    assert config.rollout.top_k == 0
    assert config.rollout.logprobs_mode == "processed_logprobs"
    assert config.rollout.seed == 0
    assert config.generator.temperature == 0.5
    assert config.generator.top_p == 1
    assert config.generator.top_k == 0
    assert config.generator.seed == 0


def test_tool_math_config_tolerates_empty_steps_like_math16_convergence():
    config = _make_config()

    # The two-turn tool protocol is strict by design: one model-negative
    # parse in a group of eight excludes the whole group, so early policy
    # versions can legitimately commit empty steps. The math16 convergence
    # recipe already raised the synchronous cap to 32 for exactly this
    # reason; the smoke-default 8 aborted the first real acceptance run
    # before any update could land.
    assert config.schedule.max_consecutive_empty_steps == 32


def test_tool_math_config_enables_r3_and_diagnostics_without_evaluation():
    config = _make_config()

    assert config.evaluation is None
    assert config.rollout_test is None
    assert config.algorithm.expert_replay.enabled
    assert config.generator.enable_prefix_caching
    assert config.train.logging.rl.record_rollouts is True
    assert config.train.logging.rl.weight_ulp_sample_size == 1024
    assert config.rubric.fn == "examples.rl.math_env:reward"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_tool_math_dataset_yields_two_unique_fixed_problems():
    samples = _dataset_samples()

    assert len(samples) == 2
    assert len({sample.sample_id for sample in samples}) == 2
    user_contents = [sample.messages[-1]["content"] for sample in samples]
    assert len(set(user_contents)) == 2
    assert all(isinstance(content, str) and content.strip() for content in user_contents)


def test_tool_math_dataset_preserves_pinned_decimal_problems():
    # The original panel remains available to replay the historical smoke.
    from examples.rl.kimi_tool_math import _PROBLEMS

    for _sample_id, _question, _expression, expected in _PROBLEMS:
        value = float(expected)
        assert len(expected) >= len("139.42857142857142") - 2
        assert not float(expected).is_integer()
        assert abs(value) < 1e6
    assert [p[3] for p in _PROBLEMS] == [
        "139.42857142857142",
        "162.33333333333334",
    ]


def test_tool_math_word_panel_round_trips_to_the_fixed_dataset_and_sampling_point():
    from examples.rl.kimi_tool_math import calculator, make_kimi_tool_math_config, tool_math_dataset
    from examples.rl.math_env import reward
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    policy = HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")})
    config = make_kimi_tool_math_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
        panel="word_problems",
        temperature=0.8,
        history_policy=policy,
    )
    config = RLConfig.model_validate_json(config.model_dump_json())
    assert isinstance(config.environment, MessageEnvironmentConfig)
    samples = list(tool_math_dataset(**config.environment.dataset_kwargs))
    assert [sample.sample_id for sample in samples] == [
        "tool-math-word-0001", "tool-math-word-0002", "tool-math-word-0003", "tool-math-word-0004",
    ]
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.algorithm.num_prompts_per_step == len(samples)
    assert config.train.global_batch_size == len(samples) * config.algorithm.group_size == 32
    assert config.rollout.temperature == config.generator.temperature == 0.8
    assert config.environment.history_policy == policy

    for sample, answer in zip(samples, ("3405", "20", "138264", "204"), strict=True):
        expression = sample.metadata["expression"]
        assert expression not in sample.messages[-1]["content"]
        result = calculator({"expression": expression})
        assert result == sample.metadata["expected"] == answer
        assert reward(sample, rf"\boxed{{{result}}}").reward == 1.0
        assert reward(sample, r"\boxed{0}").reward == 0.0


def test_tool_math_dataset_prompts_the_two_turn_protocol_and_carries_tool_consistent_answers():
    from examples.rl.kimi_tool_math import calculator

    for sample in _dataset_samples():
        assert sample.messages[0]["role"] == "system"
        system = sample.messages[0]["content"]
        # First turn: JSON-only calculator call; after the observation, one
        # final boxed answer.
        assert "JSON" in system
        assert "calculator" in system
        assert "\\boxed" in system
        assert sample.messages[-1]["role"] == "user"

        expected = sample.metadata["expected"]
        assert sample.metadata["answer"] == expected
        assert math.isfinite(float(expected))
        # The fixed reference answer is exactly what the safe calculator
        # returns for the pinned reference expression.
        assert calculator({"expression": sample.metadata["expression"]}) == expected


def test_tool_math_dataset_system_prompt_has_no_transcript_labels_to_echo():
    system = _dataset_samples()[0].messages[0]["content"]

    # In-prompt \"User:/Assistant:\" transcript examples backfired in real
    # runs: the model echoed those literal labels
    # into its first-turn completion. The worked few-shot dialog lives in the
    # message list instead (real chat roles), so the system text must not
    # carry transcript labels at all.
    assert "User:" not in system
    assert "Assistant:" not in system
    # Probe evidence (task5_probe_variants): a literal JSON template line in
    # the system text was imitated with trailing continuation (0-33%
    # compliance); with the JSON template removed and the format carried only
    # by the terminated dialog turns, turn-0 strict-JSON compliance measured
    # 48/48 at the pinned temperature-0.5 sampling point.
    assert '{"name"' not in system
    # The strict protocol and the hard stop rule stay.
    lowered = " ".join(system.lower().split())
    assert "strict" in lowered
    assert "json" in lowered
    assert "end your turn" in lowered
    assert 'never write the observation' in lowered


def test_tool_math_dataset_prepends_a_tool_consistent_few_shot_dialog():
    from examples.rl.kimi_tool_math import calculator

    for sample in _dataset_samples():
        messages = sample.messages
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        # One complete few-shot exchange sits between the system prompt and
        # the real question: JSON call, Observation, boxed answer — values
        # consistent with the safe calculator, so the pattern is trustworthy.
        dialog = messages[1:-1]
        assert [m["role"] for m in dialog] == ["user", "assistant", "user", "assistant"]
        assert dialog[1]["content"] == (
            '{"name": "calculator", "arguments": {"expression": "12 * 3 + 7"}}'
        )
        assert dialog[2]["content"] == "Observation: 43"
        assert dialog[2]["content"] == f"Observation: {calculator({'expression': '12 * 3 + 7'})}"
        assert dialog[3]["content"] == "\\boxed{43}"
        assert dialog[3]["content"] == f"\\boxed{{{calculator({'expression': '12 * 3 + 7'})}}}"


def test_tool_math_dataset_system_prompt_ends_the_first_turn_immediately():
    system = _dataset_samples()[0].messages[0]["content"]
    lowered = " ".join(system.lower().split())

    # Real acceptance runs showed the failure modes directly: first-turn
    # completions continued with a self-written Observation line and a final
    # answer, echoed role labels, or added an extra closing brace after the
    # JSON. All are model-negative parse rejects, so the prompt keeps the
    # hard turn-end rule.
    assert "end your turn" in lowered
    assert "never write the observation" in lowered


def test_tool_math_dataset_protocol_pins_exactly_two_turns():
    # Pin the real protocol contract the strict env enforces: exactly two
    # turns; turn 1 is the strict JSON tool call only (no Observation, no
    # answer); after the Observation, turn 2 is the single final boxed
    # answer and the exchange ends — no further tool call. (The older
    # wording's explicit "never call the calculator again" was folded into
    # "each calculator task takes exactly two turns" + "single final
    # answer"; the few-shot dialog below is the structural proof the pattern
    # has no third turn.)
    system = _dataset_samples()[0].messages[0]["content"]
    lowered = " ".join(system.lower().split())

    assert "exactly two turns" in lowered
    assert "one strict json object" in lowered
    assert "then end your turn" in lowered
    assert "never answer in the first turn" in lowered
    assert "single final answer" in lowered
    assert "\\boxed{<number>}" in system
    assert lowered.count("end your turn") == 2

    dialog = _dataset_samples()[0].messages[1:-1]
    assistant_turns = [m for m in dialog if m["role"] == "assistant"]
    assert len(assistant_turns) == 2
    # Turn 1 of the pattern is exactly the strict calculator call; turn 2 is
    # exactly the boxed answer — it neither calls the tool again nor writes
    # an Observation.
    assert json.loads(assistant_turns[0]["content"]) == {
        "name": "calculator",
        "arguments": {"expression": "12 * 3 + 7"},
    }
    assert assistant_turns[1]["content"] == "\\boxed{43}"
    assert "calculator" not in assistant_turns[1]["content"]
    assert "Observation" not in assistant_turns[1]["content"]


# ---------------------------------------------------------------------------
# make_environment: LocalToolEnv wired to the safe calculator
# ---------------------------------------------------------------------------


def test_make_environment_runs_the_full_two_turn_exchange():
    from examples.rl.kimi_tool_math import make_environment

    env = make_environment()
    assert isinstance(env, LocalToolEnv)
    sample = _dataset_samples()[0]

    async def exercise():
        init = await env.init(sample)
        assert init.messages == sample.messages
        call = json.dumps(
            {
                "name": "calculator",
                "arguments": {"expression": sample.metadata["expression"]},
            }
        )
        step = await env.step({"role": "assistant", "content": call})
        assert step.done is False
        assert step.status is None
        assert step.messages == (
            {"role": "user", "content": f"Observation: {sample.metadata['expected']}"},
        )
        final = await env.step(
            {"role": "assistant", "content": f"\\boxed{{{sample.metadata['expected']}}}"}
        )
        assert final.done is True
        assert final.status is None
        await env.close()

    asyncio.run(exercise())


def test_make_environment_maps_calculator_tool_call_error_to_error_parse():
    from examples.rl.kimi_tool_math import make_environment

    env = make_environment()

    async def exercise():
        await env.init(Sample(sample_id="s1", messages=({"role": "user", "content": "q"},)))
        # Malicious attempt: attribute access on a literal. The calculator
        # rejects it with ToolCallError and the env maps that to ERROR_PARSE.
        call = json.dumps(
            {"name": "calculator", "arguments": {"expression": "().__class__"}}
        )
        return await env.step({"role": "assistant", "content": call})

    step = asyncio.run(exercise())
    assert step.done is True
    assert step.status is RolloutStatus.ERROR_PARSE
    assert step.messages == ()


# ---------------------------------------------------------------------------
# calculator: safe AST evaluation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    (
        ("2+2", "4"),
        ("17*23-5", "386"),
        ("(128+72)/8", "25"),
        (" 2 * (3 + 4) ", "14"),
        ("-3+5", "2"),
        ("+7", "7"),
        ("--4", "4"),
        ("7/2", "3.5"),
        ("5/-2", "-2.5"),
        ("1/4", "0.25"),
        ("1e2+3", "103"),  # integral floats normalize to integer text
        ("0.1+0.2", "0.30000000000000004"),
    ),
)
def test_calculator_evaluates_whitelisted_arithmetic_canonically(expression, expected):
    from examples.rl.kimi_tool_math import calculator

    result = calculator({"expression": expression})
    assert isinstance(result, str)
    assert result == expected


@pytest.mark.parametrize(
    "arguments",
    (
        {},
        {"expression": 7},
        {"expression": None},
        {"expression": True},
        {"expression": ["2+2"]},
    ),
)
def test_calculator_rejects_a_missing_or_non_string_expression(arguments):
    from examples.rl.kimi_tool_math import calculator

    with pytest.raises(ToolCallError):
        calculator(arguments)


@pytest.mark.parametrize(
    "arguments",
    (
        "expression",
        ["expression"],
        7,
        None,
    ),
)
def test_calculator_rejects_non_mapping_arguments(arguments):
    from examples.rl.kimi_tool_math import calculator

    with pytest.raises(ToolCallError):
        calculator(arguments)


@pytest.mark.parametrize(
    "expression",
    (
        "",  # empty
        "2 +",  # syntax error
        "1/0",  # division by zero
        "1/(3-3)",  # nested division by zero
        "__import__('os').system('echo hi')",  # call + attribute + name
        "().__class__.__bases__",  # attribute access on a literal
        "abs(-1)",  # function call
        "x + 1",  # free name
        "2**8",  # power operator
        "5//2",  # floor division
        "5%2",  # modulo
        "1<<2",  # shift
        "True",  # boolean constant (bool is an int subclass)
        "'hello'",  # string constant
        "[1, 2]",  # list
        "(1, 2)",  # tuple
        "{1: 2}",  # dict
        "1 == 1",  # comparison
        "1 and 2",  # boolean operator
        "1 if 1 else 2",  # conditional expression
        "1e999",  # non-finite constant literal
        "1" + "0" * 120,  # constant magnitude above 1e100 (121 chars, within length)
        "9e99*9e99",  # intermediate magnitude above 1e100
        "1e308*10",  # non-finite intermediate result
        "1" + "*2" * 40,  # 122 AST nodes above 64 (81 chars, within length)
        "1+" + "1" * 200,  # 402 characters above 128
    ),
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression):
    from examples.rl.kimi_tool_math import calculator

    with pytest.raises(ToolCallError):
        calculator({"expression": expression})


def test_calculator_bounds_are_exactly_at_the_documented_limits():
    from examples.rl.kimi_tool_math import calculator

    # Exactly 62 AST nodes (Expression + 20 x (BinOp + Add) + 21 constants)
    # and 41 characters are accepted; one more add overflows the node budget
    # (65 nodes) even though the length stays far below 128. ``ast.walk``
    # counts the operator nodes too, so a binary add costs three nodes.
    assert calculator({"expression": "1" + "+1" * 20}) == "21"
    with pytest.raises(ToolCallError):
        calculator({"expression": "1" + "+1" * 21})
    # The largest allowed magnitude passes and the next float does not; an
    # integral float renders as the exact integer text of its double value.
    assert calculator({"expression": "1e100"}) == str(int(1e100))
    with pytest.raises(ToolCallError):
        calculator({"expression": "1.0000000000000002e100"})
