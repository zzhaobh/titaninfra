"""
MixedOptimizersContainer — Muon for 2D linear params + AdamW for the rest.

Subclasses torchtitan's OptimizersContainer to provide full interface compatibility
(step, zero_grad, state_dict, load_state_dict, Stateful) while using two different
optimizers under the hood.

Param classification (per Moonlight/Kimi K2 best practices):
- param.ndim == 2 and param.numel() >= min_ndim_size
  AND not tok_embeddings/embed_tokens/output/lm_head/gate → Muon
- Everything else (embeddings, lm_head, output projection, MoE gate, norms, biases, small 2D) → AdamW

Param-group support:
- AdamW base hyperparams come from the catch-all `pattern='.*'` entry in
  `config.optimizers` (a real `AdamW.Config` -- upstream's current shape is a
  list of per-pattern, self-contained optimizer configs, first-match-wins;
  there is no more separate "ParamGroupConfig.optimizer_kwargs" indirection).
- Layer learning-rate multipliers are passed separately from optimizer configs.
  Both optimizers retain their own base LR and the scheduler scales each group.
  Parameters with requires_grad=False are excluded before matching.

This module is imported lazily from _pretrain_helpers.py only when
train.optimizer.name="MuonAdamW", so it has zero import cost for regular AdamW training.
"""

import functools
import logging
import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torchtitan.components.optim import AdamW as AdamWConfigurable
from torchtitan.components.optim import OptimizersContainer

from titaninfra.optimizers import _muon_selector
from titaninfra.optimizers.muon import Muon, _validate_expert_matrices

# Keep legacy imports working while inventory tools depend only on the selector.
_EXPERT_PARAM_PATTERNS = _muon_selector._EXPERT_PARAM_PATTERNS
_MUON_EXCLUDE_PATTERNS = _muon_selector._MUON_EXCLUDE_PATTERNS
_ROUTER_PATTERN = _muon_selector._ROUTER_PATTERN
_is_expert_param = _muon_selector._is_expert_param
_muon_exclude_patterns = _muon_selector._muon_exclude_patterns
_uses_muon = _muon_selector._uses_muon

logger = logging.getLogger(__name__)


def _classify_params(
    model: nn.Module,
    min_ndim_size: int,
    freeze_patterns: list[str] | None = None,
    include_router: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split model params into (muon_params, adamw_params).

    A parameter goes to Muon if: ndim == 2, numel >= min_ndim_size, requires_grad,
    not matched by any freeze pattern, and not an embedding/lm_head/gate param.
    Eligible 3D expert and packed 4D W13 matrices also use Muon.
    Everything else goes to AdamW. Frozen params are excluded from both lists.
    When ``include_router`` is True, the MoE router/gate is allowed into Muon.

    This is the sole classification path (the old multiplier-aware
    ``_classify_and_group_params`` was removed when upstream dropped
    ``ParamGroupConfig.lr_multiplier``).
    """
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    exclude_patterns = _muon_exclude_patterns(include_router)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if freeze_patterns and any(pat in name for pat in freeze_patterns):
            continue

        if _uses_muon(name, param, min_ndim_size, exclude_patterns):
            muon_params.append(param)
        else:
            adamw_params.append(param)

    return muon_params, adamw_params


def _check_matrix_layout(name: str, parameter: nn.Parameter, *, gather: bool) -> None:
    """Check the actual ND placements before Muon allocates momentum."""
    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    for axis, placement in enumerate(getattr(parameter, "placements", ())):
        if placement.is_replicate():
            continue
        if not isinstance(placement, (Shard, _StridedShard)):
            raise ValueError(f"MuonAdamW requires reduced parameters, got {placement!r} for {name}")
        if parameter.ndim == 2 and not gather and parameter.device_mesh.size(axis) > 1:
            raise ValueError(
                f"MuonAdamW requires the complete matrix for {name} with {placement!r}. "
                "Set train.optimizer.muon_gather_mode=True."
            )
    try:
        _validate_expert_matrices(parameter)
    except ValueError as error:
        raise ValueError(f"MuonAdamW cannot update {name}: {error}") from error


def _layer_lr_groups(model_parts, overrides, min_ndim_size, include_router):
    """Assign canonical parameter identities to one optimizer and one ordered LR group."""
    from torchtitan.components.checkpointer.utils import canonical_fqn

    rules = {}
    for pattern, scale in overrides.items():
        if not isinstance(pattern, str) or not pattern or type(scale) not in (int, float):
            raise ValueError(f"Invalid layer_lr_overrides entry {pattern!r}: {scale!r}")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError(f"Invalid layer_lr_overrides scale for {pattern!r}: {scale!r}")
        try:
            rules[pattern] = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"Invalid layer_lr_overrides pattern {pattern!r}: {error}") from error

    assignments = {}
    fqn_names = set()
    used = set()
    shadowed = set()
    by_part = []
    excludes = _muon_exclude_patterns(include_router)
    for model in model_parts:
        muon_groups, adamw_groups = {}, {}
        for name, param in model.named_parameters(remove_duplicate=False):
            if not param.requires_grad:
                continue
            name = canonical_fqn(name)
            matches = [pattern for pattern, regex in rules.items() if regex.search(name)]
            pattern = matches[0] if matches else None
            is_muon = _uses_muon(name, param, min_ndim_size, excludes)
            old = assignments.get(param)
            if old is not None:
                old_name, old_optimizer, old_pattern = old
                if (is_muon, pattern) != (old_optimizer, old_pattern):
                    raise ValueError(f"Conflicting optimizer groups for a shared parameter: {old_name!r} and {name!r}")
                continue
            if name in fqn_names:
                raise ValueError(f"Optimizer parameter name {name!r} is shared by distinct parameters")
            fqn_names.add(name)
            assignments[param] = name, is_muon, pattern
            used.add(pattern)
            shadowed.update(matches[1:])
            groups = muon_groups if is_muon else adamw_groups
            groups.setdefault(pattern, []).append(param)
        by_part.append((muon_groups, adamw_groups))

    unused = [pattern for pattern in rules if pattern not in used]
    if unused:
        raise ValueError(f"layer_lr_overrides patterns matched no unclaimed trainable parameters: {unused!r}")
    if shadowed:
        logger.warning("Earlier layer_lr_overrides take precedence over overlapping matches for %s", sorted(shadowed))
    return by_part


def _scaled_optimizer_groups(params_by_pattern, base_kwargs, overrides):
    # Keep the unscaled group first when present, then preserve user rule order.
    return [
        {"params": params_by_pattern[pattern], **base_kwargs, "lr": base_kwargs["lr"] * overrides.get(pattern, 1.0)}
        for pattern in (None, *overrides)
        if pattern in params_by_pattern
    ]


def _extract_adamw_base_kwargs(optimizers: list) -> dict[str, Any]:
    """Read base AdamW hyperparameters from the catch-all config entry.

    Upstream optimizer entries are self-contained configs with first-match-wins
    patterns. The mixed container supports exactly one catch-all AdamW entry;
    specific optimizer configs fail loudly because mixed groups carry LR
    multipliers separately from the base optimizer configuration.
    """
    catch_all = None
    specific = []
    for opt_cfg in optimizers:
        if opt_cfg.pattern == r".*" and isinstance(opt_cfg, AdamWConfigurable.Config):
            catch_all = opt_cfg
        else:
            specific.append(opt_cfg)

    if specific:
        raise NotImplementedError(
            "MixedOptimizersContainer requires a catch-all AdamW config. Pass layer_lr_overrides "
            "as multipliers and freeze parameters before building the optimizer. "
            f"Unexpected specific optimizer patterns: {[opt_cfg.pattern for opt_cfg in specific]}"
        )
    if catch_all is None:
        raise ValueError(
            "MixedOptimizersContainer 需要一个 pattern='.*' 的 catch-all "
            "AdamW.Config 条目承载 lr/betas/eps/weight_decay/fused/foreach/"
            "moment_dtype（由 _build_optimizer_config 组装）。"
            "config.optimizers 为空或缺 catch-all。"
        )
    return {
        "lr": catch_all.lr,
        "betas": catch_all.betas,
        "eps": catch_all.eps,
        "weight_decay": catch_all.weight_decay,
        "fused": catch_all.fused,
        "foreach": catch_all.foreach,
    }


class MixedOptimizersContainer(OptimizersContainer):
    """Mixed Muon+AdamW optimizer container compatible with torchtitan Trainer.

    For each model_part, creates:
    - Muon optimizer for 2D linear weight matrices (≥ min_ndim_size elements)
    - AdamW optimizer for everything else (embeddings, norms, biases, small matrices)

    AdamW base hyperparams (lr/betas/eps/weight_decay/fused/foreach) come from
    the catch-all ``pattern='.*'`` ``AdamW.Config`` entry in ``config.optimizers``
    (assembled by ``_build_optimizer_config``). The optional per-pattern
    multipliers apply separately to the AdamW and Muon base LRs.

    Inherits OptimizersContainer's full interface: step(), zero_grad(),
    state_dict(), load_state_dict(), and Stateful protocol.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        layer_lr_overrides: dict[str, float] | None = None
        """Ordered FQN regexes and their multipliers for both optimizer base LRs."""

        muon_lr: float = 0.02
        """Learning rate for Muon (2D linear params)."""

        muon_momentum: float = 0.95
        """Momentum decay factor for Muon."""

        muon_nesterov: bool = True
        """Use Nesterov momentum in Muon."""

        muon_ns_steps: int = 5
        """Number of Newton-Schulz iterations."""

        muon_weight_decay: float = 0.0
        """Decoupled weight decay for Muon params."""

        muon_min_ndim_size: int = 4096
        """Minimum numel for a 2D param to use Muon (smaller → AdamW)."""

        muon_ns_dtype: str = "bf16"
        """NS computation dtype: 'bf16' (default) or 'fp32'."""

        muon_ns_inductor_deterministic: bool | None = None
        """Bind Inductor determinism for Muon's Newton-Schulz only. None preserves historical compilation."""

        muon_scale_factor: float = 1.0
        """Muon update scale multiplier (1.0=original, 0.2=Moonlight)."""

        muon_include_router: bool = False
        """Route the MoE gate to Muon (default False = AdamW). See Moonlight 2502.16982."""

        muon_gather_mode: bool = False
        """Gather sharded 2D weights for NS. Local expert projections must remain complete in this mode."""

        require_full_matrices: bool = False
        """Require an active Muon group with complete logical matrices after parameter transforms."""

    _muon_optimizers: list[Muon | None]
    _adamw_optimizers: list[torch.optim.AdamW | None]

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        parallelism_context: Any | None = None,
        enable_accelerator_graph: bool = False,
    ) -> None:
        # Accepted for interface parity with upstream OptimizersContainer; the
        # custom Muon and torch.optim.AdamW instances built here do not consume it.
        self.parallelism_context = parallelism_context
        # Accept the upstream enable_accelerator_graph keyword for interface
        # compatibility, but reject enabling it until Muon's Newton-Schulz and
        # dtype-conversion paths are proven graph-capturable.
        if enable_accelerator_graph:
            raise NotImplementedError(
                "MixedOptimizersContainer（Muon+AdamW）尚未验证是否支持 "
                "accelerator graph 捕获——Muon 的 Newton-Schulz 迭代路径未经过 "
                "capturable 兼容性审计，强行开启可能静默产出错误的更新量。"
                "如需要这个特性，先完成针对 Muon.step() 的 capturable 审计。"
            )
        self.model_parts = model_parts
        self._muon_optimizers = []
        self._adamw_optimizers = []
        all_optimizers: list[torch.optim.Optimizer] = []
        all_params: list[nn.Parameter] = []

        # Read self-contained AdamW hyperparameters from the catch-all entry.
        # Plain torch.optim.AdamW is used here; bf16-moment hooks are not part
        # of the mixed Muon path.
        adamw_kwargs = _extract_adamw_base_kwargs(config.optimizers)
        ns_dtype = torch.bfloat16 if config.muon_ns_dtype == "bf16" else torch.float32
        muon_kwargs: dict[str, Any] = {
            "lr": config.muon_lr,
            "momentum": config.muon_momentum,
            "nesterov": config.muon_nesterov,
            "ns_steps": config.muon_ns_steps,
            "weight_decay": config.muon_weight_decay,
            "scale_factor": config.muon_scale_factor,
            "gather_mode": config.muon_gather_mode,
        }

        total_muon_params = 0
        total_adamw_params = 0

        overrides = config.layer_lr_overrides
        if overrides:
            groups = _layer_lr_groups(
                self.model_parts, overrides, config.muon_min_ndim_size, config.muon_include_router
            )
        else:
            groups = []
            for model in self.model_parts:
                muon, adamw = _classify_params(
                    model,
                    min_ndim_size=config.muon_min_ndim_size,
                    include_router=config.muon_include_router,
                )
                groups.append(({None: muon} if muon else {}, {None: adamw} if adamw else {}))

        if config.require_full_matrices:
            if not any(muon for muon, _ in groups):
                raise ValueError(
                    "MuonAdamW selected no trainable Muon matrices after the LoRA transform. "
                    "Check model.lora targets and train.optimizer.muon_min_ndim_size."
                )
            names = {id(p): name for model in model_parts for name, p in model.named_parameters()}
            for muon, _ in groups:
                for parameters in muon.values():
                    for parameter in parameters:
                        _check_matrix_layout(names[id(parameter)], parameter, gather=config.muon_gather_mode)

        for muon_groups, adamw_groups in groups:
            muon_param_groups = _scaled_optimizer_groups(muon_groups, muon_kwargs, overrides or {})
            if muon_param_groups:
                muon_opt = Muon(
                    muon_param_groups,
                    ns_dtype=ns_dtype,
                    ns_inductor_deterministic=config.muon_ns_inductor_deterministic,
                    **muon_kwargs,
                )
                self._muon_optimizers.append(muon_opt)
                all_optimizers.append(muon_opt)
                for group in muon_param_groups:
                    total_muon_params += len(group["params"])
                    all_params.extend(group["params"])
            else:
                self._muon_optimizers.append(None)

            adamw_param_groups = _scaled_optimizer_groups(adamw_groups, adamw_kwargs, overrides or {})
            if adamw_param_groups:
                adamw_opt = torch.optim.AdamW(adamw_param_groups, **adamw_kwargs)
                self._adamw_optimizers.append(adamw_opt)
                all_optimizers.append(adamw_opt)
                for group in adamw_param_groups:
                    total_adamw_params += len(group["params"])
                    all_params.extend(group["params"])
            else:
                self._adamw_optimizers.append(None)

        self.optimizers = all_optimizers

        logger.info(
            f"MixedOptimizer: {total_muon_params} Muon params "
            f"(2D, ≥{config.muon_min_ndim_size}), "
            f"{total_adamw_params} AdamW params (rest)"
        )

        if not all_params:
            raise ValueError(
                "MixedOptimizer: no parameters left to optimize. Check your model / param_group configuration."
            )

        self._post_init(all_params)

    def step(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.step(*args, **kwargs)

    def zero_grad(self, *args, **kwargs) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(*args, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        """Serialize all optimizer states via DCP.

        For each model_part, merge the state dicts from both the Muon and AdamW
        optimizers. Since they hold disjoint parameter sets, keys don't collide.
        """
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )

        merged = {}
        for i, model in enumerate(self.model_parts):
            muon_opt = self._muon_optimizers[i]
            adamw_opt = self._adamw_optimizers[i]

            if muon_opt is not None:
                muon_opt._prepare_checkpoint_state()
                merged.update(func(model, muon_opt))
            if adamw_opt is not None:
                merged.update(func(model, adamw_opt))

        return merged

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer states from DCP.

        Delegates to set_optimizer_state_dict for each (model_part, optimizer) pair.
        DCP resolves which keys belong to which optimizer based on parameter FQNs.
        """
        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )

        with torch.optim.preserve_state_dtype_on_load():
            for i, model in enumerate(self.model_parts):
                muon_opt = self._muon_optimizers[i]
                adamw_opt = self._adamw_optimizers[i]

                if muon_opt is not None:
                    muon_opt._prepare_checkpoint_state()
                    func(model, muon_opt)
                if adamw_opt is not None:
                    func(model, adamw_opt)
