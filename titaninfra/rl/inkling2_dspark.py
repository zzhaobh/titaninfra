"""Legacy training imports for existing Mini draft tools and RL adapters."""

from titaninfra.speculative.dspark import (
    INKLING2_TARGET_TAPS,
    Inkling2DraftBatch,
    Inkling2DSparkDecoder,
    Inkling2MarkovHead,
    packed_draft_batch,
    stack_target_taps,
)

__all__ = [
    "INKLING2_TARGET_TAPS",
    "Inkling2DSparkDecoder",
    "Inkling2DraftBatch",
    "Inkling2MarkovHead",
    "packed_draft_batch",
    "stack_target_taps",
]
