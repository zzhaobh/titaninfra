"""Budget accounting for the Grain data pipeline.

The pipeline had three different notions of how many bytes one image patch
costs, and the pipe budget doubled as the device memory guard. Both made the
limits drift with unrelated settings, so a window that was accepted on one
run was rejected on the next without any data change.

This module keeps the accounting in one place:

* :data:`PATCH_BYTES` is the real float32 footprint of one 16x16 vision
  patch; decoded pixels are converted to bytes with :data:`BYTES_PER_PIXEL`.
* The pipe budget bounds what a single window may read and decode. It is an
  upper bound, not a reservation: the number of windows in flight is already
  bounded by the prefetch depth, so dividing the budget by the depth again
  only lowered the fuse without lowering any real memory use.
* The device budget bounds what one rank keeps in device tensors for a step.
  It is a separate quantity, because the pipe budget must never be the thing
  that protects the device.
"""

from __future__ import annotations

# One vision patch is 16x16 pixels with 3 float32 colour channels.
PATCH_SIDE = 16
PATCH_PIXELS = PATCH_SIDE * PATCH_SIDE
BYTES_PER_PIXEL = 3 * 4
PATCH_BYTES = PATCH_PIXELS * BYTES_PER_PIXEL

# Spatial merge packs 2x2 patches into one vision token, so one Qwen token
# covers 32x32 = 1024 resized pixels and four 16x16 patches. Kimi-VL uses
# 14x14 patches with the same 2x2 merge (28x28 = 784 pixels). inkling2_loop
# does not merge patches: one token is one 40x40 block (1600 pixels), which
# is why its per-token pixel ratio is 1600 instead of 1024.
PATCHES_PER_TOKEN = 4
TOKEN_PIXELS = PATCH_PIXELS * PATCHES_PER_TOKEN
KIMI_PATCH_SIDE = 14
KIMI_TOKEN_PIXELS = (KIMI_PATCH_SIDE * 2) ** 2
INKLING_PATCH_SIDE = 40
INKLING_TOKEN_PIXELS = INKLING_PATCH_SIDE * INKLING_PATCH_SIDE

# One token of the hidden state, in float32.
TOKEN_BYTES = 4

# The pipe budget of a window.
DEFAULT_TEXT_MAX_BYTES = 1 << 30
DEFAULT_MULTIMODAL_MAX_BYTES = 32 << 30
DEFAULT_TEXT_MAX_PIXELS = 64 << 20
DEFAULT_MULTIMODAL_MAX_PIXELS = 1 << 30

# The raw byte budget of one local RecordV1 read batch in the CLI, token
# statistics and RL dataset tooling. This is a hard read cap, not the Grain
# training pipe fuse.
DEFAULT_RECORD_WINDOW_BYTES = 256 << 20

# The device budget of one rank's local batches, in bytes. Measured on the
# Honey fixture (300 rows / 400 images, seq_len=2048): the largest packed
# sequence carries 6596 patches -> 20.3 MB, so a 4-row microbatch at that
# worst row is 81 MB and a fully image-saturated 8-sequence step is 201 MB.
# 256 MiB covers both with headroom while still catching a pathological
# batch, unlike the previous 8 GiB placeholder.
DEFAULT_DEVICE_MEMORY_BUDGET = 256 << 20


def default_budgets(multimodal: bool) -> tuple[int, int]:
    """Return the pipe budget ``(max_bytes, max_pixels)`` for a stream set.

    A multimodal stream carries the raw image bytes of every row, so it gets
    a larger budget than a text-only group. The budget only acts as a fuse
    for a single pathological row; it is not a memory controller.
    """
    if multimodal:
        return DEFAULT_MULTIMODAL_MAX_BYTES, DEFAULT_MULTIMODAL_MAX_PIXELS
    return DEFAULT_TEXT_MAX_BYTES, DEFAULT_TEXT_MAX_PIXELS


def resolve_pipe_budgets(
    max_bytes: int, max_pixels: int, *, multimodal: bool
) -> tuple[int, int]:
    """Resolve the pipe budget, treating zero as "derive it from the data".

    An explicit non-zero value wins, so an operator can still tighten the
    fuse for a dataset with unusually large rows.
    """
    auto_bytes, auto_pixels = default_budgets(multimodal)
    resolved_bytes = max_bytes if max_bytes > 0 else auto_bytes
    resolved_pixels = max_pixels if max_pixels > 0 else auto_pixels
    return resolved_bytes, resolved_pixels


def token_pixels(family: str | None) -> int:
    """Return the decoded pixels one vision token covers for ``family``."""
    if family == "inkling2_loop":
        return INKLING_TOKEN_PIXELS
    if family == "kimi_vl":
        return KIMI_TOKEN_PIXELS
    return TOKEN_PIXELS


def patches_per_token(family: str | None) -> int:
    """Return how many grid patches make up one vision token."""
    if family == "inkling2_loop":
        return 1
    return PATCHES_PER_TOKEN


def patch_pixels(family: str | None) -> int:
    """Return the decoded pixels one grid patch covers for ``family``."""
    return token_pixels(family) // patches_per_token(family)


def patch_bytes(patches: int, family: str | None = None) -> int:
    """Return the float32 byte footprint of one decoded patch grid."""
    return patches * patch_pixels(family) * BYTES_PER_PIXEL


def image_charge_from_patches(patches: int, family: str | None = None) -> tuple[int, int]:
    """Return ``(bytes, pixels)`` charged for one image's patch grid.

    Both the worker pre-charge and the real window admission call this
    helper, so the same image costs the same on both sides of the ledger.
    """
    pixels = patches * patch_pixels(family)
    return pixels * BYTES_PER_PIXEL, pixels


def image_charge_from_tokens(tokens: int, family: str | None = None) -> tuple[int, int]:
    """Return ``(bytes, pixels)`` charged for one image from its token count."""
    patches = tokens * patches_per_token(family)
    return image_charge_from_patches(patches, family)


def device_bytes(patches: int, tokens: int, family: str | None = None) -> int:
    """Return the bytes one rank's local batches occupy in device memory.

    The patch term is the real float32 footprint of the pixel values for
    ``family`` and the token term the float32 hidden-state token slot.
    """
    return patch_bytes(patches, family) + tokens * TOKEN_BYTES
