"""Pack vision patches in sample order for contiguous scatter."""

import io
from dataclasses import dataclass, replace
from functools import cached_property

import torch
from PIL import Image

from titaninfra.rl.services.supervision import MessageBatcher as Batcher
from titaninfra.rl.vision import SPECS


class VisionBatcher(Batcher):
    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        hf_assets_path: str
        family: str = "kimi_vl"

    def __init__(self, config: Config, **kwargs):
        super().__init__(config, **kwargs)
        self.family = config.family
        self.spec = SPECS[self.family]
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
        grid = torch.tensor([image.grid_thw for image in images], dtype=torch.long)
        if self.spec.processor == 'sft':
            from titaninfra.data.multimodal.image_processor import preprocess_image

            patches, grids = zip(*(preprocess_image(image.data, family=self.family) for image in images), strict=True)
            values = torch.cat(patches)
            actual = torch.stack(grids)
        else:
            decoded = []
            for image in images:
                with Image.open(io.BytesIO(image.data)) as source:
                    decoded.append(source.convert('RGB'))
            pixels = self.image_processor.preprocess(decoded, return_tensors='pt')
            values = pixels['pixel_values'].flatten(1)
            actual = torch.cat((torch.ones_like(grid[:, :1]), pixels['image_grid_hws']), dim=1)
        if not torch.equal(grid, actual):
            raise ValueError('processor grid differs from rendered image placeholders')
        return replace(batch, model_kwargs={
            **batch.model_kwargs,
            'pixel_values': values,
            'grid_thw': grid,
            'special_tokens': {'image_id': self.spec.token, 'video_id': self.spec.token},
        })


KimiImageBatcher = VisionBatcher
