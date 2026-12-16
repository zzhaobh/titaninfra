"""Offline image QA with deterministic colored grids."""

import base64
import io
import random
import re
from collections.abc import Iterator

from PIL import Image, ImageDraw

from titaninfra.rl.types import Completion, Sample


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
