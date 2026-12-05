"""Actor-critic PPO services: samples, packing, value loss and the engine.

Model-neutral building blocks for the actor-critic arm
(``PPOConfig(advantage_estimator="gae")`` with a ``CriticConfig``): the
Batcher packs ``rewards``/``returns``/``old_values`` exactly like the upstream
advantage field and emits exact per-sample spans; the loss wrapper reuses the
existing clipped policy loss and adds the masked/clipped token-mean value
loss; the engine module (``titaninfra.rl.services.actor_critic.engine``)
attaches the shared value head to the decoder hidden-state output (the
``_skip_lm_head`` protocol), runs the no-grad value pre-pass on the training
preprocessing and composes the value loss into the single chunked backward.
"""

from titaninfra.rl.services.actor_critic.batcher import (
    ActorCriticBatcher,
    ActorCriticExpertReplayBatcher,
    ActorCriticSampleSpan,
    ActorCriticTrainingMicrobatch,
)
from titaninfra.rl.services.actor_critic.loss import ActorCriticLossWrapper

__all__ = [
    "ActorCriticBatcher",
    "ActorCriticExpertReplayBatcher",
    "ActorCriticLossWrapper",
    "ActorCriticSampleSpan",
    "ActorCriticTrainingMicrobatch",
]
