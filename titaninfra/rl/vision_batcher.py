"""Pack Kimi-VL patches in sample order for MoonViT's contiguous scatter."""

import io
from dataclasses import dataclass, replace
from functools import cached_property

import torch
from PIL import Image
from torchtitan.rl.trainer.batcher import Batcher

from titaninfra.rl.vision import MEDIA_PAD


class KimiImageBatcher(Batcher):
    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        hf_assets_path: str

    def __init__(self, config: Config, **kwargs):
        super().__init__(config, **kwargs)
        self._assets = config.hf_assets_path

    @cached_property
    def image_processor(self):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(self._assets, trust_remote_code=True).image_processor

    def _pack_training_samples(self, training_samples):
        images = [image for sample in training_samples for image in sample.images]
        if not images:
            return super()._pack_training_samples(training_samples)
        # The upstream bank deduplicates images; Kimi needs one grid per run.
        text = [replace(sample, images=(), image_placeholders=()) for sample in training_samples]
        batch = super()._pack_training_samples(text)
        decoded = []
        for image in images:
            with Image.open(io.BytesIO(image.data)) as source:
                decoded.append(source.convert('RGB'))
        pixels = self.image_processor.preprocess(decoded, return_tensors='pt')
        grid = torch.tensor([image.grid_thw for image in images], dtype=torch.long)
        if not torch.equal(grid[:, 1:], pixels['image_grid_hws']):
            raise ValueError('Kimi-VL processor grid differs from rendered image placeholders')
        return replace(batch, model_kwargs={
            **batch.model_kwargs,
            'pixel_values': pixels['pixel_values'].flatten(1),
            'grid_thw': grid,
            'special_tokens': {'image_id': MEDIA_PAD, 'video_id': MEDIA_PAD},
        })
