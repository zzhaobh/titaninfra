"""Collate multimodal Pretrain batches into TokenizedTrainingMicrobatch.

Text fields are concatenated into one flat token stream. Image patches are
also flattened to (total_patches, dim) without padding or image-wise stacking,
while grid_thw retains one entry per image in the same order as placeholders.
mrope_positions is built per sample and concatenated using the same layout as
input, labels, and positions. Text-only batches follow the same path without
image tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.data.multimodal.image_processor import normalized_kimi_pixels
from titaninfra.data.token_collators import _FlatTokenCollator


def _resolve_special_token_ids(tokenizer: Any) -> dict[str, int]:
    """Resolve vision special-token IDs from the tokenizer vocabulary.

    Avoid importing model modules: these IDs are tokenizer wire constants and
    should be resolved from the same vocab used by the data pipeline.
    """
    vocab = tokenizer.get_vocab()
    if "<|media_pad|>" in vocab:
        # MoonViT requires a shared placeholder even on image-only batches.
        pad = vocab["<|media_pad|>"]
        return {"image_id": pad, "video_id": pad, "media_start_id": vocab["<|media_start|>"]}
    if vocab.get("<|unused_200054|>") == 200054:
        return {"image_id": 200054}
    return {
        "image_id": vocab["<|image_pad|>"],
        "video_id": vocab["<|video_pad|>"],
        "vision_start_id": vocab["<|vision_start|>"],
        "vision_end_id": vocab["<|vision_end|>"],
    }


class _MRopeStub:
    """Provide the vision_processor.config shape required by _build_mrope_positions.

    Upstream reads spatial_merge_size through that nested path. Only the fields
    consumed by the helper are modeled; no other collator state is emulated.
    """

    @dataclass
    class _VisionProcessorConfigStub:
        spatial_merge_size: int

    @dataclass
    class _VisionProcessorStub:
        config: _MRopeStub._VisionProcessorConfigStub

    def __init__(self, spatial_merge_size: int) -> None:
        self.vision_processor = self._VisionProcessorStub(
            config=self._VisionProcessorConfigStub(spatial_merge_size=spatial_merge_size)
        )


class MMCollator(_FlatTokenCollator):
    """Collate text and multimodal batches into one flat microbatch.

    Text-only batches use the same concatenation path without image tensors.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        num_tokens_per_microbatch: int,
        max_context_length: int,
        pad_id: int,
        spatial_merge_size: int = 2,
        build_mrope_positions: bool = True,
    ) -> None:
        super().__init__(
            num_tokens_per_microbatch=num_tokens_per_microbatch, max_context_length=max_context_length, pad_id=pad_id
        )
        self.tokenizer = tokenizer
        self.spatial_merge_size = spatial_merge_size
        self._special_token_ids = _resolve_special_token_ids(tokenizer)
        self.build_mrope_positions = build_mrope_positions and "vision_start_id" in self._special_token_ids

    def __call__(
        self, batch: list[tuple[dict[str, Any], torch.Tensor]]
    ) -> TokenizedTrainingMicrobatch:
        outputs = [o for o, _ in batch]
        video_id = self._special_token_ids.get("video_id")
        for row in outputs:
            for key in ("videos", "video", "pixel_values_videos", "grid_thw_videos", "video_grid_thw"):
                value = row.get(key)
                if value is not None and (value.numel() if torch.is_tensor(value) else len(value)):
                    raise ValueError(f"unsupported video input in MMCollator: {key}")
            # A MoonViT image uses the shared media token. Only a distinct
            # placeholder can identify a video without a corresponding grid.
            if video_id is not None and video_id != self._special_token_ids["image_id"] and (
                row["input"] == video_id
            ).any():
                raise ValueError("unsupported video placeholder in MMCollator")
            grid = row.get("grid_thw")
            if grid is not None and any(t > 1 for t, _, _ in grid):
                raise ValueError("unsupported video temporal grid in MMCollator")
        result = super().__call__(batch)
        model_kwargs = result.model_kwargs
        # Vision models also need the image token ID on text-only batches.
        model_kwargs["special_tokens"] = dict(self._special_token_ids)

        if "vision_start_id" not in self._special_token_ids:
            for o in outputs:
                grid = o.get("grid_thw") or []
                patches = o.get("pixel_values")
                runs = torch.unique_consecutive(o["input"] == self._special_token_ids["image_id"], return_counts=True)
                merge = self.spatial_merge_size if "media_start_id" in self._special_token_ids else 1
                if runs[1][runs[0]].tolist() != [t * h * w // merge**2 for t, h, w in grid]:
                    raise ValueError("image token order or count disagrees with grid")
                if (0 if patches is None else len(patches)) != sum(t * h * w for t, h, w in grid):
                    raise ValueError("image patches disagree with grid")
        has_image = any("pixel_values" in o for o in outputs)
        if has_image:
            per_image_patches: list[torch.Tensor] = []
            grid_thw_list: list[tuple[int, int, int]] = []
            per_sample_grid_thw: list[list[tuple[int, int, int]]] = []
            for o in outputs:
                pv = o.get("pixel_values")
                gthw = o.get("grid_thw")
                per_sample_grid_thw.append(list(gthw) if gthw else [])
                if pv is None or not gthw:
                    continue
                if "media_start_id" in self._special_token_ids:
                    # Direct callers can also supply legacy custom-budget bytes.
                    pv = normalized_kimi_pixels(pv)
                cursor = 0
                for (t, h, w) in gthw:
                    n_patch = t * h * w
                    per_image_patches.append(pv[cursor : cursor + n_patch])
                    grid_thw_list.append((t, h, w))
                    cursor += n_patch

            if per_image_patches:
                # Flatten patches without padding or image-wise stacking, as
                # required by upstream collate_images and vision_encoder.
                model_kwargs["pixel_values"] = torch.cat(per_image_patches, dim=0)
                model_kwargs["grid_thw"] = torch.tensor(grid_thw_list, dtype=torch.long)

                if self.build_mrope_positions:
                    # Upstream moved MultiModalCollator under components.data.
                    from torchtitan.components.data.multimodal.mm_collator import (
                        MultiModalCollator,
                    )

                    stub = _MRopeStub(self.spatial_merge_size)
                    mrope_chunks = []
                    for o, gthw in zip(outputs, per_sample_grid_thw, strict=True):
                        grid_thw_i = (
                            torch.tensor(gthw, dtype=torch.long)
                            if gthw
                            else torch.zeros((0, 3), dtype=torch.long)
                        )
                        mrope_chunks.append(
                            MultiModalCollator._build_mrope_positions(
                                stub,
                                o["input"],
                                grid_thw_i,
                                None,  # Video grids are not supported by this pipeline.
                                o.get("positions"),
                                image_token_id=self._special_token_ids["image_id"],
                                video_token_id=self._special_token_ids["video_id"],
                            )
                        )
                    mrope_flat = torch.cat(mrope_chunks, dim=0)
                    num_tokens = len(mrope_flat)
                    pad_len = self._size - num_tokens
                    mrope_positions = torch.zeros((self._size, 3), dtype=mrope_flat.dtype)
                    mrope_positions[:num_tokens] = mrope_flat
                    if pad_len:
                        # Fill padding with safe positions on all three MRoPE
                        # axes; padding_mask excludes them from loss/routing.
                        pad_positions = torch.arange(pad_len) % self._max_context_length
                        mrope_positions[num_tokens:] = pad_positions.unsqueeze(-1).expand(
                            -1, 3
                        )
                    model_kwargs["mrope_positions"] = mrope_positions

        return result
