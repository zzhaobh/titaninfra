"""R3 training sample carrying the real captured MoE routing rows.

``ExpertReplayTrainingSample`` is the real upstream
:class:`torchtitan.rl.trainer.training_sample_builder.TrainingSample` with one
added field: ``routed_experts``, the decoded Task 1
:class:`~titaninfra.rl.expert_replay.RoutedExpertsArtifact` rows. The wire
contract gives row ``i`` as the routing of input position ``i`` of
``prompt + completion`` with the last sampled token unrouted, so a sample of
``L`` tokens carries exactly ``L - 1`` rows of shape
``(L - 1, num_route_layers, top_k)`` — dense layer 0 included, exactly the
length of the packed ``input_ids = raw[:-1]`` the upstream Batcher trains on.
The array is the artifact's fresh read-only decode: callers can never mutate
the captured record through the sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

__all__ = ["ExpertReplayTrainingSample"]


@dataclass(kw_only=True, slots=True)
class ExpertReplayTrainingSample(TrainingSample):
    """Upstream ``TrainingSample`` plus the completion's captured routing rows.

    ``routed_experts`` is ``None`` on samples whose completion carried no
    artifact; the expert-replay Batcher rejects such samples loudly instead of
    training without routing. Construction stays source-compatible with the
    upstream dataclass (the field trails every inherited one).
    """

    routed_experts: np.ndarray | None = None
    response_origin: tuple[str, int] | None = None
    """Opt-in request ID and first sampled label index after the upstream shift."""
