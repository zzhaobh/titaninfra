"""Dr. GRPO: reuse TorchTitan's symmetric surrogate and token diagnostics."""

from dataclasses import dataclass

from torchtitan.rl.trainer.losses.grpo import GRPOLoss

from titaninfra.rl.config import DrGRPOConfig

__all__ = ["DrGRPOConfig", "DrGRPOLoss"]


class DrGRPOLoss(GRPOLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(GRPOLoss.Config):
        global_token_budget: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.global_token_budget = config.global_token_budget

    def __call__(self, logits, labels, global_loss_token_counts=None, **kwargs):
        loss, metrics = super().__call__(logits, labels, global_loss_token_counts, **kwargs)
        if global_loss_token_counts is not None:
            count = global_loss_token_counts.reshape(-1)[0].clamp_min(1)
            loss = loss * count
        loss = loss / self.global_token_budget
        return loss, {**metrics, "loss/mean": loss.detach()}
