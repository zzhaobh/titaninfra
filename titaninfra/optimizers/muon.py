"""
Muon optimizer — MomentUm Orthogonalized by Newton-Schulz.

Applies Newton-Schulz (NS) iteration to dense matrices and batches of
expert matrices. MixedOptimizersContainer routes other parameters to AdamW.

Key design choices:
- BlockMuon works on local shards. Gather mode reconstructs 2D matrices
  and requires each local expert projection to be complete.
- @torch.compile on NS inner loop only (pure tensor ops, no Python control flow).
- Per-step quintic coefficients from NVIDIA emerging_optimizers for faster convergence.

References:
- Jordan et al., "Muon: An optimizer for hidden layers in neural networks"
- Kimi K2 Technical Report (per-shard blockwise NS at scale)
- NVIDIA Megatron-LM emerging_optimizers (OrthogonalizedOptimizer)
- Su Jianlin blog: kexue.fm/archives/10592, 10739
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import FunctionType

import torch
from torch.optim import Optimizer

_ns_runtime_observation: ContextVar[dict[str, bool | None] | None] = ContextVar(
    "muon_ns_runtime_observation", default=None
)


@contextmanager
def observe_muon_ns_runtime():
    """Read the first callable used for each NS path in one optimizer update.

    Wrap the update in the calling context. The mapping starts empty and
    records a boolean per path, or None if the callable cannot report it.
    An absent path did not run in the observation scope.
    """
    observed: dict[str, bool | None] = {}
    token = _ns_runtime_observation.set(observed)
    try:
        yield observed
    finally:
        _ns_runtime_observation.reset(token)


def _record_ns_runtime(observed, path, kernel):
    try:
        config = kernel.get_compiler_config()
        value = config.get("deterministic") if isinstance(config, dict) else None
    except Exception:
        value = None
    observed[path] = value if type(value) is bool else None


def _validate_expert_matrices(param: torch.Tensor) -> None:
    """Check global placements once, including ranks with no local experts."""
    if param.ndim not in (3, 4) or not hasattr(param, "placements"):
        return

    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    # [E, m, n] and [E, 2, m, n] both run NS over the final two axes.
    # Only batch axes may be split. Singleton mesh axes store the full extent.
    for axis, placement in enumerate(param.placements):
        if not isinstance(placement, (Shard, _StridedShard)):
            continue
        if placement.dim % param.ndim >= param.ndim - 2 and param.device_mesh.size(axis) > 1:
            raise ValueError(
                "muon_gather_mode=True requires complete expert matrices. "
                f"Shape {tuple(param.shape)} has {placement!r} on mesh axis {axis}. "
                "Choose a layout that keeps both matrix dimensions local."
            )


def _should_gather(update) -> bool:
    """Decide whether a Muon update tensor needs all-gather for exact NS.

    Returns True only for 2D DTensors with at least one sharded dim. Returns
    False for:
    - plain tensors (single-card / non-distributed) — already a full matrix;
    - fully-replicated DTensors — every rank already holds the full matrix;
    - 3D and packed 4D expert tensors — gather mode checks complete
      projections at construction and runs batched NS locally.
    """
    if not hasattr(update, "to_local"):
        return False
    if all(p.is_replicate() for p in update.placements):
        return False
    if update.ndim in (3, 4):
        return False
    return True


_NS_COEFFS_QUINTIC = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _newton_schulz_impl(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration (pure computation, no compile decorator).

    Uses per-step quintic polynomial coefficients (NVIDIA emerging_optimizers)
    for faster convergence than fixed coefficients.

    Operates on whichever Gram matrix is smaller — min(m,n)². The iteration
    X_{k+1} = aX + (bA + cA²)X with A = XXᵀ is algebraically identical to
    X_{k+1} = aX + X(bG + cG²) with G = XᵀX, because (XXᵀ)X = X(XᵀX). When the
    input is tall (m > n) — which is the production case, since step()
    transposes every rectangular weight to tall before calling NS — the Gram
    form runs the dominant matmuls on the smaller n×n matrix instead of m×m,
    cutting NS FLOPs 3-18× on typical attention/FFN weights. For square or wide
    inputs the m ≤ n branch is byte-identical to the original formulation.
    """
    X = X / (X.norm() + 1e-7)
    m, n = X.shape[-2], X.shape[-1]
    if m <= n:
        for i in range(steps):
            a, b, c = _NS_COEFFS_QUINTIC[min(i, len(_NS_COEFFS_QUINTIC) - 1)]
            A = X @ X.mT
            B = b * A + c * A @ A
            X = a * X + B @ X
    else:
        for i in range(steps):
            a, b, c = _NS_COEFFS_QUINTIC[min(i, len(_NS_COEFFS_QUINTIC) - 1)]
            G = X.mT @ X
            B = b * G + c * G @ G
            X = a * X + X @ B
    return X


def _batched_newton_schulz_impl(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz for 3D expert tensors [E, m, n]. Per-expert independent.

    Treats dim-0 as a batch of independent matrices, running NS on each
    [m, n] slice via torch.bmm. Used for MoE expert weights where each
    expert's FFN projection is a separate linear transformation.

    Like the 2D path, picks the smaller Gram matrix (min(m,n)²) per the
    (XXᵀ)X = X(XᵀX) identity. step() transposes experts to tall before NS, so
    the m > n branch — Gram on the smaller n×n per expert — is the hot path.
    """
    X = X / (X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1) + 1e-7)
    m, n = X.shape[-2], X.shape[-1]
    if m <= n:
        for i in range(steps):
            a, b, c = _NS_COEFFS_QUINTIC[min(i, len(_NS_COEFFS_QUINTIC) - 1)]
            A = torch.bmm(X, X.transpose(-2, -1))
            B = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B, X)
    else:
        for i in range(steps):
            a, b, c = _NS_COEFFS_QUINTIC[min(i, len(_NS_COEFFS_QUINTIC) - 1)]
            G = torch.bmm(X.transpose(-2, -1), X)
            B = b * G + c * torch.bmm(G, G)
            X = a * X + torch.bmm(X, B)
    return X


@torch.library.custom_op("titaninfra::newton_schulz", mutates_args=())
def _newton_schulz_op(X: torch.Tensor, steps: int) -> torch.Tensor:
    return _newton_schulz_impl(X, steps)


@_newton_schulz_op.register_fake
def _newton_schulz_fake(X: torch.Tensor, steps: int) -> torch.Tensor:
    return torch.empty_like(X)


@torch.library.custom_op("titaninfra::batched_newton_schulz", mutates_args=())
def _batched_newton_schulz_op(X: torch.Tensor, steps: int) -> torch.Tensor:
    return _batched_newton_schulz_impl(X, steps)


@_batched_newton_schulz_op.register_fake
def _batched_newton_schulz_fake(X: torch.Tensor, steps: int) -> torch.Tensor:
    return torch.empty_like(X)


def _compile_ns(fn):
    # The ninth Mini matrix shape can otherwise fall back to eager when an
    # actor resets global Dynamo options. BF16 rounding then changes updates.
    # Keep the existing 16-shape budget local to each static NS kernel.
    return torch.compile(fn, dynamic=False, recompile_limit=16, isolate_recompiles=True)


_newton_schulz_compiled = _compile_ns(_newton_schulz_impl)
_batched_newton_schulz_compiled = _compile_ns(_batched_newton_schulz_impl)


@lru_cache(maxsize=4, typed=True)
def _compile_ns_with_determinism(fn, deterministic: bool):
    if type(deterministic) is not bool:
        raise ValueError("Muon Inductor determinism must be a boolean")
    # Isolated Dynamo regions can still consult non-isolated cache entries
    # attached to the same code object. Give each explicit policy its own
    # code identity, including when a diagnostic compiled the original
    # function for an identical shape earlier in the process.
    name = f"{fn.__name__}_inductor_deterministic_{deterministic}"
    isolated = FunctionType(
        fn.__code__.replace(co_name=name, co_qualname=name),
        fn.__globals__,
        name,
        fn.__defaults__,
    )
    # PyTorch 2.16's fullgraph context drops the compiler config from the
    # returned function's readback. Hold the same Inductor backend that
    # torch.compile uses for backend="inductor" and read its actual patches.
    backend = torch._TorchCompileInductorWrapper(mode=None, options={"deterministic": deterministic}, dynamic=False)

    def readback():
        config = backend.get_compiler_config()
        if (
            backend.config.get("deterministic") is not deterministic
            or not isinstance(config, dict)
            or config.get("deterministic") is not deterministic
        ):
            raise RuntimeError("PyTorch did not bind the requested Muon Inductor determinism")
        return config

    readback()
    kernel = torch.compile(
        isolated,
        backend=backend,
        dynamic=False,
        fullgraph=True,
        recompile_limit=16,
        isolate_recompiles=True,
    )
    if kernel is isolated or not callable(getattr(kernel, "get_compiler_config", None)):
        raise RuntimeError("PyTorch did not enable fullgraph compilation for the explicit Muon policy")
    kernel.get_compiler_config = readback
    return kernel


_newton_schulz_iter = _newton_schulz_impl
_batched_newton_schulz_iter = _batched_newton_schulz_impl


class Muon(Optimizer):
    """Muon optimizer for 2D weight matrices.

    Applies Newton-Schulz orthogonalization to momentum before updating parameters.
    Only handles 2D parameters — use MixedOptimizersContainer for models with
    embeddings, norms, and biases.

    Args:
        params: Dense matrices or batches of expert matrices to optimize.
        lr: Learning rate (default: 0.02).
        momentum: Momentum decay factor / EMA beta (default: 0.95).
        nesterov: Use Nesterov momentum (default: True).
        ns_steps: Number of Newton-Schulz iterations (default: 5).
        weight_decay: Decoupled weight decay coefficient (default: 0.0).
        ns_dtype: Dtype for NS computation (default: torch.bfloat16).
        scale_factor: Multiplier for sqrt(max(m,n)) scale (default: 1.0).
            Use 0.2 for Moonlight/Kimi K2 style shared LR.
        gather_mode: When True, 2D params needing gather (per _should_gather)
            are redistributed to the full matrix for exact Newton-Schulz, then
            re-sharded — replacing the default per-shard NS approximation.
            Batched expert projections must be complete on each rank.
            Defaults to False.
        ns_inductor_deterministic: Per-function Inductor deterministic mode.
            None preserves the historical compiler behavior. Both explicit
            modes bind only Newton-Schulz, without setting global ATen flags.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        ns_dtype: torch.dtype = torch.bfloat16,
        scale_factor: float = 1.0,
        gather_mode: bool = False,
        ns_inductor_deterministic: bool | None = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")

        if ns_inductor_deterministic is not None and type(ns_inductor_deterministic) is not bool:
            raise ValueError("Muon ns_inductor_deterministic must be a boolean or None")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "weight_decay": weight_decay,
            "scale_factor": scale_factor,
        }
        super().__init__(params, defaults)
        if gather_mode:
            for group in self.param_groups:
                for param in group["params"]:
                    _validate_expert_matrices(param)
        self._ns_dtype = ns_dtype
        self._gather_mode = gather_mode
        self._ns_inductor_deterministic = ns_inductor_deterministic

    def _prepare_checkpoint_state(self) -> None:
        """Match DCP's cold zero-LR step without compiling Newton-Schulz.

        PyTorch skips initialization when any state or gradient exists.
        Its synthetic first step leaves a zero momentum buffer and step 1.
        Loading then replaces both fields with the checkpoint values.
        """
        if self.state:
            return
        params = [p for group in self.param_groups for p in group["params"]]
        if any(p.grad is not None for p in params):
            return
        self.state.update({
            p: {"step": 1, "momentum_buffer": torch.zeros_like(p)} for p in params if p.requires_grad
        })

    def _compute_ns_update(self, p, buf, grad, group):
        """nesterov + Newton-Schulz (gather / per-shard 2D / batched 3D) + scale fold.

        Caller must have already updated `buf` (momentum lerp). Returns the
        orthogonalized update with the sqrt(max(m,n))·scale_factor scale folded
        in, so write-back is a plain `p.add_(update, alpha=-lr)`. Pure NS
        compute, no write-back. Does NOT mutate `buf`.
        """
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        sf = group["scale_factor"]
        observed = _ns_runtime_observation.get()
        deterministic = self._ns_inductor_deterministic
        ns_matrix, ns_batch = _newton_schulz_compiled, _batched_newton_schulz_compiled
        if deterministic is not None:
            ns_matrix = _compile_ns_with_determinism(_newton_schulz_impl, deterministic)
            ns_batch = _compile_ns_with_determinism(_batched_newton_schulz_impl, deterministic)

        update = grad.lerp(buf, group["momentum"]) if nesterov else buf

        gather = self._gather_mode and _should_gather(update)

        if gather:
            # Gather mode: redistribute the full matrix, run exact NS, then
            # restore the original sharding. Expert batches stay local.
            from torch.distributed.tensor import DTensor, Replicate

            orig_placements = update.placements
            mesh = update.device_mesh
            full = update.redistribute(placements=[Replicate()] * mesh.ndim)
            full_local = full.to_local()

            fm, fn = full_local.shape[-2], full_local.shape[-1]
            transposed = fm < fn
            if transposed:
                full_local = full_local.mT
            ns_input = full_local.to(self._ns_dtype)
            full_local = ns_matrix(ns_input, steps=ns_steps).to(full_local.dtype)
            if observed is not None and "matrix" not in observed:
                _record_ns_runtime(observed, "matrix", ns_matrix)
            if transposed:
                full_local = full_local.mT

            full = DTensor.from_local(full_local, mesh, [Replicate()] * mesh.ndim)
            update = full.redistribute(placements=orig_placements)
            is_dtensor = True
            # Scaling uses the global parameter shape in the DTensor branch.
            m, n = fm, fn
        else:
            is_dtensor = hasattr(update, "to_local")
            local = update.to_local() if is_dtensor else update

            orig_shape = local.shape
            if local.ndim == 1:
                local = local.unsqueeze(0)

            if local.ndim == 4:
                # Orthogonalize gate and up matrices separately for each local expert.
                local = local.flatten(0, 1)
            if local.ndim == 3:
                # 3D expert tensor [E, m, n]: run batched NS per expert.
                _, m, n = local.shape
                transposed = m < n
                if transposed:
                    local = local.transpose(-2, -1)
                ns_input = local.to(self._ns_dtype)
                ns_output = ns_batch(ns_input, steps=ns_steps)
                if observed is not None and "batched_experts" not in observed:
                    _record_ns_runtime(observed, "batched_experts", ns_batch)
                if (observer := getattr(self, "_batched_ns_observer", None)) is not None:
                    observer.observe_ns(p, buf, grad, group, ns_input, ns_output)
                local = ns_output.to(local.dtype)
                del ns_output
                if transposed:
                    local = local.transpose(-2, -1)
            else:
                # 2D matrix: standard Newton-Schulz iteration.
                m, n = local.shape[-2], local.shape[-1]
                transposed = m < n
                if transposed:
                    local = local.mT

                ns_input = local.to(self._ns_dtype)
                local = ns_matrix(ns_input, steps=ns_steps).to(local.dtype)
                if observed is not None and "matrix" not in observed:
                    _record_ns_runtime(observed, "matrix", ns_matrix)

                if transposed:
                    local = local.mT

            local = local.view(orig_shape)

            if is_dtensor:
                update = torch.distributed.tensor.DTensor.from_local(
                    local, update.device_mesh, update.placements, shape=update.shape, stride=update.stride()
                )
            else:
                update = local

        if is_dtensor:
            gs = p.shape
            scale = sf * math.sqrt(max(gs[-2], gs[-1]))
        else:
            scale = sf * math.sqrt(max(m, n))

        # Fold scale into a fresh update tensor for uniform foreach write-back
        # without mutating the momentum buffer.
        return update * scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]

            params, bufs, grads = [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(p)
                state["step"] += 1
                params.append(p)
                bufs.append(state["momentum_buffer"])
                grads.append(p.grad)

            if not params:
                continue

            # Batch momentum EMA across all params (foreach — 8× fewer launches).
            torch._foreach_lerp_(bufs, grads, 1.0 - beta)
            # Per-param NS (matmul — not foreach-able; gather redistributes per-param).
            updates = [self._compute_ns_update(p, buf, g, group) for p, buf, g in zip(params, bufs, grads, strict=True)]

            # Apply decoupled weight decay and scaled updates with uniform alpha.
            if wd != 0.0:
                torch._foreach_mul_(params, 1.0 - lr * wd)
            torch._foreach_add_(params, updates, alpha=-lr)
            if (observer := getattr(self, "_batched_ns_observer", None)) is not None:
                observer.observe_writeback(params, updates)

        return loss
