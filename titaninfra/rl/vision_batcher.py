"""Pack vision patches in sample order for contiguous scatter."""

import io
from dataclasses import dataclass, replace
from functools import cached_property

import torch
from PIL import Image

from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher
from titaninfra.rl.services.supervision import MessageBatcher
from titaninfra.rl.vision import SPECS


class VisionBatcher(MessageBatcher):
    @dataclass(kw_only=True, slots=True)
    class Config(MessageBatcher.Config):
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
        special_tokens = {"image_id": self.spec.token, "video_id": self.spec.token}
        images = [image for sample in training_samples for image in sample.images]
        if not images:
            batch = super()._pack_training_samples(training_samples)
            if self.family == "inkling2_loop":
                # Inkling runs a dummy vision forward on ranks without images.
                batch = replace(batch, model_kwargs={**batch.model_kwargs, "special_tokens": special_tokens})
            return batch
        # The upstream bank deduplicates images; contiguous scatter needs one grid per run.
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
            'special_tokens': special_tokens,
        })


class InklingVisionExpertReplayBatcher(VisionBatcher, ExpertReplayBatcher):
    """Pack Inkling vision inputs and replay routes on the same token layout."""

    @dataclass(kw_only=True, slots=True)
    class Config(ExpertReplayBatcher.Config):
        # Both parent configs add slots. Keep a single layout and inherit replay validation.
        hf_assets_path: str
        family: str = "inkling2_loop"

        def __post_init__(self):
            ExpertReplayBatcher.Config.__post_init__(self)
            if self.family != "inkling2_loop":
                raise ValueError("vision expert replay packing requires inkling2_loop")

    def _pack_training_samples(self, training_samples):
        batch = super()._pack_training_samples(training_samples)
        if self.pad_id == 199998:  # Mini Base export, distinct from Chat's 199999.
            from titaninfra.rl.inkling_base_routes import check_mini_image_packing

            check_mini_image_packing(training_samples, batch)
        return batch


KimiImageBatcher = VisionBatcher
