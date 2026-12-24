"""Resolve model-declared vision groups on the actual SFT model before AdamW builds state."""

import logging
import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from titaninfra.models.vision_training import resolve_vision_training

if TYPE_CHECKING:
    from titaninfra.config import TrainConfig

logger = logging.getLogger(__name__)


def bind_trainable_clipping(optim):
    """TorchTitan takes its clipping snapshot before the vision freeze hook runs."""
    active = [param for param in optim.parameters if param.requires_grad]
    owned = [
        p for optimizer in optim.optimizers.optimizers for group in optimizer.param_groups for p in group["params"]
    ]
    if (
        not active
        or len(active) != len(set(active))
        or len(owned) != len(active)
        or set(owned) != set(active)
        or any(p.grad is not None for p in optim.parameters if not p.requires_grad)
    ):
        raise ValueError("vision SFT optimizer and clipping ownership disagree")
    optim.parameters = active


def vision_optimizer_config(train: "TrainConfig", model_config, model_spec, streams, optimizers):
    from titaninfra.optimizers.resume import OptimizersContainer

    layout = getattr(getattr(model_spec, "_owner", None), "vision_parameter_layout", None)
    if not (
        layout is not None
        and train.uses_grain
        and train.optimizer.name == "AdamW"
        and not train.freeze_params
        and getattr(model_config, "pp", None) == 1
        and streams
        and all(stream.data_type == "messages" for stream in streams)
    ):
        raise ValueError("vision_training requires a declared vision layout and one-part Grain message SFT with AdamW")
    controls = train.vision_training
    has_images = any(stream.resolution_policy is not None for stream in streams)
    base = optimizers[-1]

    @dataclass(kw_only=True, slots=True)
    class GroupedVisionConfig(OptimizersContainer.Config):
        def build(self, *, model_parts, **kwargs):
            if len(model_parts) != 1:
                raise ValueError("vision_training requires a single model part")
            model = model_parts[0]
            if getattr(model, "vision_parameter_layout", None) != layout:
                raise ValueError("the model and model spec disagree on vision parameter layout")
            parameters = dict(model.named_parameters(remove_duplicate=False))
            plan = resolve_vision_training(controls, layout=layout, named_parameters=parameters.items(), stage="sft")
            if plan is None:
                raise ValueError("missing vision training rules")
            if not has_images and any(not group.frozen for group in plan.groups):
                raise ValueError("active vision groups require image-enabled message SFT")

            # Only the final catch-all can overlap. Otherwise the first matching
            # language rule could silently override the vision schedule.
            for rule in self.optimizers[:-1]:
                if any(
                    re.search(rule.pattern, name)
                    for name in parameters
                    if name.startswith(tuple(root + "." for root in layout.roots))
                ):
                    raise ValueError("layer_lr_overrides overlaps a declared vision group")
            extra, frozen, expected = [], [], {}
            for group in plan.groups:
                params = [parameters[name] for name in group.parameter_names]
                if any(p.grad is not None or not p.requires_grad for p in params):
                    raise ValueError(f"unexpected pre-existing gradient or freeze in vision {group.name}")
                if group.frozen:
                    frozen.extend(params)
                else:
                    rate = base.lr * group.lr_multiplier
                    if not math.isfinite(rate) or rate <= 0:
                        raise ValueError(f"invalid scaled learning rate for vision {group.name}")
                    pattern = r"\A(?:" + "|".join(map(re.escape, group.parameter_names)) + r")\Z"
                    extra.append(replace(base, pattern=pattern, lr=rate))
                    expected.update(dict.fromkeys(params, rate))

            for param in frozen:
                param.requires_grad_(False)
            try:
                config = OptimizersContainer.Config(optimizers=[*self.optimizers[:-1], *extra, base])
                result = OptimizersContainer(config=config, model_parts=model_parts, **kwargs)
                rates = {}
                for optimizer in result.optimizers:
                    for group in optimizer.param_groups:
                        for param in group["params"]:
                            if param in rates:
                                raise ValueError("duplicate parameter ownership in vision SFT")
                            rates[param] = float(group["lr"])
                if set(rates) != {p for p in model.parameters() if p.requires_grad}:
                    raise ValueError("vision SFT optimizer coverage mismatch")
                if any(not math.isclose(rates[p], lr, rel_tol=1e-6) for p, lr in expected.items()):
                    raise ValueError("vision optimizer rate disagrees with resolved rules")
                for group in plan.groups:
                    logger.info(
                        "SFT vision %s frozen=%s tensors=%d initial_lr=%s names=%s",
                        group.name,
                        group.frozen,
                        len(group.parameter_names),
                        rates.get(parameters[group.parameter_names[0]]),
                        group.parameter_names,
                    )
                return result
            except Exception:
                for param in frozen:
                    param.requires_grad_(True)
                raise

    return GroupedVisionConfig(optimizers=optimizers)
