"""Seeded invoice curriculum with exact calculator and catalogue actions."""

from random import Random

from titaninfra.config import CurriculumConfig
from titaninfra.rl.environments.message import EnvInit, EnvStep, Message, ToolCallError
from titaninfra.rl.gym.tools import calculator, make_search_tool
from titaninfra.rl.types import Rollout, RubricOutput, Sample


def invoice(config: CurriculumConfig, seed: int, index: int) -> Sample:
    level = config.levels[index % len(config.levels)]
    rng = Random(f"invoice:{seed}:{index}")
    price, units, fee = rng.randint(101, 299), rng.randint(3, 12), rng.randint(11, 89)
    product = f"{price}*{units}"
    calls = [product]
    if level >= 2:
        calls.append(f"{price * units}+{fee}")
    if level == 2:
        calls.append(f"{price * units + fee}-17")
    if level == 3:
        calls.insert(0, f"SKU{seed}X{index}")
    amount = int(calculator({"expression": calls[-1]}))
    handling = 0 if level == 1 else rng.randint(12, 95)
    messages = (
        {
            "role": "system",
            "content": (
                "Process invoices in stages. For SEARCH copy the product code alone. For CALL copy the requested "
                "expression alone without equals sign, spaces or prose. For FINAL reply with the integer alone."
            ),
        },
        {"role": "user", "content": "SEARCH: SKU42"},
        {"role": "assistant", "content": "SKU42"},
        {"role": "user", "content": "Observation: 100*12. CALL: 100*12"},
        {"role": "assistant", "content": "100*12"},
        {"role": "user", "content": "Observation: 1200. CALL: 1200+40"},
        {"role": "assistant", "content": "1200+40"},
        {"role": "user", "content": "Observation: 1240. FINAL: 1240+29"},
        {"role": "assistant", "content": "1269"},
        {"role": "user", "content": f"{'SEARCH' if level == 3 else 'CALL'}: {calls[0]}"},
    )
    return Sample(
        f"invoice-L{level}-{seed}-{index}",
        messages,
        dict(
            kind="curriculum",
            level=level,
            source_index=index,
            expressions=calls,
            handling=handling,
            answer=str(amount + handling),
            process_weight=config.process_weight,
        ),
    )


class InvoiceChain:
    async def init(self, sample: Sample) -> EnvInit:
        self.sample = sample
        self.turn = self.correct_calls = 0
        self.calls = sample.metadata["expressions"]
        if sample.metadata["level"] == 3:
            self.search = make_search_tool(
                [
                    Sample(code, ({"role": "user", "content": code},), {"context": value})
                    for code, value in (("SKU42", "100*12"), (self.calls[0], self.calls[1]))
                ]
            )
        return EnvInit(sample.messages)

    async def step(self, message: Message) -> EnvStep:
        if self.turn == len(self.calls):
            return EnvStep(done=True)
        data = self.sample.metadata
        action = message["content"].strip()
        searching = self.turn == 0 and data["level"] == 3
        try:
            result = self.search({"query": action}) if searching else calculator({"expression": action})
        except ToolCallError:
            result = "INVALID"
        self.correct_calls += int(action == self.calls[self.turn])
        self.turn += 1
        if self.turn < len(self.calls):
            expression = result if searching else self.calls[self.turn]
            task = f"CALL: {expression}. Reply with the expression alone."
        elif self.correct_calls < self.turn:
            task = "FINAL: invoice rejected. Reply INVALID."
        else:
            total = f"{result}+{data['handling']}" if data["handling"] else result
            task = f"FINAL: compute {total}. Reply with the integer alone."
        observation = (
            f"Observation: {'catalogue' if searching else 'calculator'} transaction {self.turn} of {len(self.calls)} "
            f"returned {result}. Verified transactions: {self.correct_calls}. "
            "The catalogue contains product codes and unit prices multiplied by order quantities. "
            "Freight and discounts are applied to the subtotal before the final handling fee. "
            "All invoice amounts are in cents. Do not convert to dollars or round. "
            "Follow the next instruction exactly. " + task
        )
        return EnvStep(messages=({"role": "user", "content": observation},))

    async def close(self) -> None:
        pass


def invoice_reward(sample: Sample, rollout: Rollout) -> RubricOutput:
    data = sample.metadata
    calls = data["expressions"]
    correct = sum(
        turn.completion.finish_reason == "stop" and turn.completion.message["content"].strip() == action
        for turn, action in zip(rollout.turns, calls, strict=False)
    )
    solved = (
        correct == len(calls)
        and len(rollout.turns) == len(calls) + 1
        and rollout.turns[-1].completion.finish_reason == "stop"
        and rollout.turns[-1].completion.message["content"].strip() == data["answer"]
    )
    process = correct / len(calls)
    reward = 1.0 if solved else data["process_weight"] * process
    return RubricOutput(reward, dict(exact_calls=correct, process=process, solved=solved), success=solved)
