"""Invoice GRPO with a fixed hard benchmark or a seeded three-level curriculum."""

from collections.abc import Iterator

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.config import (
    CompactionConfig,
    CurriculumConfig,
    EvaluationConfig,
    MessageEnvironmentConfig,
    RLConfig,
    RLGymConfig,
)
from titaninfra.data.schema import HistoryPolicy
from titaninfra.rl.environments.message import EnvInit, EnvStep, ToolCallError
from titaninfra.rl.gym import rl_gym_dataset
from titaninfra.rl.gym.curriculum import invoice_reward
from titaninfra.rl.gym.tools import calculator
from titaninfra.rl.rubrics.composed import is_scoreable
from titaninfra.rl.types import Rollout, RubricOutput, Sample

MODULE = "examples.rl.kimi_long_horizon_agent"
TRIGGER = 320


def dataset(offset: int = 0, **gym) -> Iterator[Sample]:
    if gym:
        yield from rl_gym_dataset(**gym)
        return
    for i in range(offset, offset + 4):
        expressions = []
        value = str(123 + i)
        for op in (f"*{17 + i}", f"+{91 + i}", f"-{37 + i}"):
            expressions.append(value + op)
            value = calculator({"expression": expressions[-1]})
        final = f"*{13 + i}+29"
        yield Sample(
            f"invoice-{i}",
            (
                {
                    "role": "system",
                    "content": (
                        "Calculate invoices in stages. For each CALL copy only the requested expression, "
                        "without equals sign, prose or formatting. For FINAL reply only with the integer."
                    ),
                },
                {"role": "user", "content": "CALL 1: 100*12"},
                {"role": "assistant", "content": "100*12"},
                {"role": "user", "content": "Observation: 1200. CALL 2: 1200+40"},
                {"role": "assistant", "content": "1200+40"},
                {"role": "user", "content": "Observation: 1240. CALL 3: 1240-10"},
                {"role": "assistant", "content": "1240-10"},
                {"role": "user", "content": "Observation: 1230. FINAL: 1230*2+29"},
                {"role": "assistant", "content": "2489"},
                {"role": "user", "content": f"CALL 1: {expressions[0]}"},
            ),
            {"expressions": expressions, "final": final, "answer": calculator({"expression": value + final})},
        )


class CalculatorChain:
    async def init(self, sample: Sample) -> EnvInit:
        self.sample = sample
        self.turn = self.correct_calls = 0
        self.valid = True
        return EnvInit(sample.messages)

    async def step(self, message) -> EnvStep:
        if self.turn == 3:
            return EnvStep(done=True)
        expression = message["content"].strip()
        try:
            result = calculator({"expression": expression})
        except ToolCallError:
            result = "INVALID"
        reference = self.sample.metadata["expressions"]
        if expression == reference[self.turn]:
            self.correct_calls += 1
        else:
            self.valid = False
        self.turn += 1
        if self.turn < 3:
            task = f"CALL {self.turn + 1}: {reference[self.turn]}. Reply with the expression alone."
        elif self.valid:
            task = f"FINAL: compute {result}{self.sample.metadata['final']} mentally. Reply with the integer alone."
        else:
            task = "FINAL: invoice rejected due to an incorrect call. Reply INVALID."
        observation = (
            f"Observation: calculator transaction {self.turn} of 3 returned {result}. "
            f"Verified transactions: {self.correct_calls}. Invoice status: {'active' if self.valid else 'rejected'}. "
            "The first transaction multiplies unit price by quantity, the second adds freight, and the third "
            "subtracts the bulk discount. All amounts are in cents. The final order covers multiple shipments "
            "and a single handling fee. Follow the next instruction exactly. " + task
        )
        return EnvStep(messages=({"role": "user", "content": observation},))

    async def close(self):
        pass


def score(sample: Sample, rollouts: tuple[Rollout, ...]) -> tuple[RubricOutput | None, ...]:
    """Credit each exact calculator action and the final total once the chain is complete."""
    outputs = []
    for rollout in rollouts:
        if not is_scoreable(rollout):
            outputs.append(None)
            continue
        if sample.metadata.get("kind") == "curriculum":
            outputs.append(invoice_reward(sample, rollout))
            continue
        expected = sample.metadata["expressions"]
        correct = sum(
            turn.completion.finish_reason == "stop" and turn.completion.message["content"].strip() == expression
            for turn, expression in zip(rollout.turns[:3], expected, strict=False)
        )
        last = rollout.turns[-1].completion
        solved = (
            correct == 3
            and len(rollout.turns) == 4
            and last.finish_reason == "stop"
            and last.message["content"].strip() == sample.metadata["answer"]
        )
        outputs.append(
            RubricOutput((correct + solved) / 4, {"exact_calls": correct, "solved": solved}, success=solved)
        )
    return tuple(outputs)


def make_kimi_long_horizon_agent_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    steps: int = 2,
    base_url: str = "http://127.0.0.1:18091",
    curriculum: CurriculumConfig | None = None,
    history_policy: HistoryPolicy | None = None,
) -> RLConfig:
    # Compaction splits the token stream into segments without validated R3
    # route replay across the new boundaries.
    base = make_kimi_tool_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        expert_replay=history_policy is not None,
    )
    data = base.model_dump()
    data["train"].update(
        steps=steps,
        seq_len=4096,
        optimizer=base.train.optimizer.model_copy(update={"lr": 2e-6}),
        ckpt_interval=1,
        keep_latest_k=3,
    )
    data["train"]["logging"] = base.train.logging.model_copy(
        update={"rl": base.train.logging.rl.model_copy(update={"record_rollouts": True, "logprob_ulp": True})}
    )
    data["algorithm"].update(group_size=4, num_prompts_per_step=4, num_loss_chunks=8)
    data["resources"].update(max_concurrent_rollouts=16, max_concurrent_rollout_groups=4)
    train, held = {}, {"offset": 10}
    factory = f"{MODULE}:CalculatorChain"
    if curriculum:
        gym = RLGymConfig(seed=17, size=4, arithmetic=None, search=None, curriculum=curriculum)
        train = gym.model_dump(mode="json")
        held = dict(train, seed=0)
        factory = "titaninfra.rl.gym:make_rl_gym_environment"
    data["environment"] = MessageEnvironmentConfig(
        dataset=f"{MODULE}:dataset",
        dataset_kwargs=train,
        dataset_mode="fixed_batch",
        factory=factory,
        timeout_seconds=90,
        max_turns=4,
        max_context_tokens=512,
        compaction=(
            None if history_policy is not None else CompactionConfig(trigger_tokens=TRIGGER, max_compactions=2)
        ),
        history_policy=history_policy,
    )
    data["rubric"] = {"normalize": "weight_sum", "group": {"fn": f"{MODULE}:score", "weight": 1.0}}
    data["generator"].update(max_model_len=4096, max_tokens=64, seed=17, enable_prefix_caching=True)
    data["rollout"].update(max_prompt_tokens=256, max_response_tokens=64, seed=17)
    data["evaluation"] = EvaluationConfig(
        dataset=f"{MODULE}:dataset", dataset_kwargs=held, seed=0, interval=1, sample_count=4
    )
    return RLConfig.model_validate(data)
