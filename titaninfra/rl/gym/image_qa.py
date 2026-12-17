"""Offline image QA with deterministic colored grids."""

import base64
import hashlib
import io
import random
import re
from collections.abc import Iterator

from PIL import Image, ImageDraw

from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.types import Completion, Sample, SessionScore


def image_qa_dataset(count: int = 64) -> Iterator[Sample]:
    for index in range(count):
        image = Image.new('RGB', (224, 224), 'white')
        draw = ImageDraw.Draw(image)
        answer = 4 + index % 9
        red = set(random.Random(index).sample(range(16), answer))
        for cell in range(16):
            x, y = 56 * (cell % 4), 56 * (cell // 4)
            draw.rectangle((x + 3, y + 3, x + 52, y + 52), fill='red' if cell in red else 'blue')
        buf = io.BytesIO()
        image.save(buf, 'PNG')
        source = {'type': 'base64', 'data': base64.b64encode(buf.getvalue()).decode('ascii')}
        blocks = [{'type': 'image', 'source': source},
                  {'type': 'text', 'text': 'How many red squares are in the grid? Answer with just one integer.'}]
        yield Sample(f'image-qa-{index}', ({'role': 'user', 'blocks': blocks},),
                     {'kind': 'image_qa', 'answer': answer})


def image_qa_reward(sample: Sample, completion: Completion) -> float:
    answer = re.fullmatch(r'\s*([0-9]{1,2})\s*', completion.message['content'])
    if not answer:
        return 0.0
    return 1.0 / (1 + abs(int(answer[1]) - sample.metadata['answer']))


def image_lookup_dataset(count: int = 64) -> Iterator[Sample]:
    grids = image_qa_dataset(count + 1)
    first = next(grids)
    for second in grids:
        prompt = [first.messages[0]['blocks'][0], {'type': 'text', 'text': (
            'Call the lookup tool by answering with just the number of red squares in this grid. '
            'The tool will return another grid.')}]
        yield Sample('lookup-' + first.sample_id, ({'role': 'user', 'blocks': prompt},), {
            'answer': second.metadata['answer'], 'key': first.metadata['answer'],
            'grid': second.messages[0]['blocks'][0],
        })
        first = second


class ImageLookupEnv:
    async def init(self, env_input: Sample) -> EnvInit:
        self.sample = env_input
        self.answers = []
        return EnvInit(env_input.messages)

    async def step(self, assistant_message) -> EnvStep:
        self.answers.append(assistant_message['content'].strip())
        if len(self.answers) == 2:
            return EnvStep(done=True)
        hit = self.answers[0] == str(self.sample.metadata['key'])
        observation = 'Lookup: match.' if hit else 'Lookup: miss.'
        return EnvStep(({'role': 'user', 'blocks': [
            {'type': 'text', 'text': observation + ' Count red squares in this new grid. Reply with one integer.'},
            self.sample.metadata['grid'],
        ]},))

    async def score_session(self, session_id: str, policy_version: int) -> SessionScore:
        targets = (self.sample.metadata['key'], self.sample.metadata['answer'])
        score = sum(0.5 / (1 + abs(int(text) - target))
                    for text, target in zip(self.answers, targets, strict=False) if re.fullmatch(r'[0-9]{1,2}', text))
        digest = hashlib.sha256(repr((self.sample.sample_id, self.answers, targets)).encode()).hexdigest()
        return SessionScore(session_id, self.sample.sample_id, policy_version, len(self.answers), score, digest)

    async def close(self) -> None:
        pass
