"""FSDP/EP sharded train state dict -> canonical HF weight source.

``KimiHFWeightSource`` adapts a sharded TitanInfra/TorchTitan training model
into the trainer-side ``WeightSource`` shape consumed by the native vLLM
0.35 dense ``nccl`` weight-transfer engine
(``WeightTransferTrainerFactory.trainer_init(..., source=...)``), without
importing vLLM: the records duck-type ``ParamMeta`` and the iteration
contract matches ``WeightSource.iter_full`` (metadata cached, identical on
every rank, iteration in metadata order, fresh pass per call).

Design invariants (see tests/rl/test_hf_weight_source.py for the executable
contract):

* The upstream ``StateDictAdapter.to_hf`` is reused whole-dict, one component
  at a time. Components group train-side keys by their outermost integer
  segment (one decoder layer per component) or by top-level module for
  unindexed keys, so fused parameters (w13, grouped experts, qkv) always
  convert whole and at most one component's full tensors are materialized at
  any moment.
* ``metadata`` never gathers: it dry-runs ``to_hf`` once per component on
  meta-device tensors built from shard shapes, and validates keys, shapes,
  dtypes, ownership, duplicates and scope closure from that.
* ``iter_full`` gathers each component's shards with ``full_tensor()`` (the
  FSDP/EP collective; every owner rank runs the same iteration, so non-sender
  ranks structurally join the gathers), converts through the real adapter,
  casts to the transfer dtype, validates every yielded tensor against its
  declared metadata, and yields in exactly metadata order.
* The export scope is explicit: trainable HF prefixes are exported, frozen
  prefixes (vision tower / multimodal projector in the text-first phase) are
  loaded by the inference side from the same model revision and are reported
  as frozen - never counted as exported. Runtime-recomputed RoPE buffers are
  reported separately; missing, duplicate, unknown or unclassified keys fail loudly.
* Publishing doubles as a bounded precision monitor: the first completed
  ``iter_full`` pass deterministically samples ``ulp_sample_size`` elements
  per exported tensor (fixed indices per key/shape) and diffs the sample
  against the previous pass - master fp32 movement vs served bf16 movement
  (``titaninfra.rl.weights.ulp``). Retained state is the bounded sample
  only; metrics attach nowhere on the wire and never add a gather.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import torch

from titaninfra.rl.weights.ulp import UlpPublishMonitor

__all__ = [
    "ExportReport",
    "ExportScope",
    "HFWeightMeta",
    "KimiHFWeightSource",
    "is_runtime_recomputed_hf_key",
]


def is_runtime_recomputed_hf_key(key: str) -> bool:
    """Whether the HF checkpoint stores a buffer the adapter never round-trips.

    Kimi stores rotary ``inv_freq`` in its HF index, while TorchTitan recomputes
    the buffer at runtime and explicitly skips it in both adapter directions.
    """
    return key.endswith("rotary_emb.inv_freq")


@dataclass(frozen=True)
class ExportScope:
    """Explicit declaration of which HF keys this source exports.

    Text-first RL freezes the vision tower and multimodal projector: the
    inference side loads them from ``revision`` at startup, and the weight
    update carries only the trainable LM scope. Every expected HF key must
    classify into exactly one side; anything else is an error, not a silent
    drop.
    """

    trainable_prefixes: tuple[str, ...]
    """HF key prefixes exported by this source, e.g. ``("language_model.",)``."""

    frozen_prefixes: tuple[str, ...]
    """HF key prefixes owned by the inference-side loader, e.g.
    ``("vision_tower.", "mm_projector.", "multi_modal_projector.")``."""

    revision: str
    """Model source revision both sides load from."""


@dataclass(frozen=True)
class ExportReport:
    """Closure of the export scope over the expected HF key universe."""

    exported: tuple[str, ...]
    """Trainable HF keys this source exports (metadata order)."""
    frozen: tuple[str, ...]
    """Expected HF keys owned by the inference-side loader."""
    missing: tuple[str, ...]
    """Expected keys neither exported nor declared frozen."""
    unexpected: tuple[str, ...]
    """HF keys the adapter produced but ``expected_hf_keys`` does not list."""
    unverified_frozen: tuple[str, ...]
    """Frozen keys with no source tensor in the train state dict."""
    runtime_recomputed: tuple[str, ...]
    """HF-stored buffers recomputed at runtime and excluded from the adapter."""


@dataclass(frozen=True)
class HFWeightMeta:
    """One exported parameter: HF name, wire dtype, full HF shape, owners.

    Attribute-compatible with vLLM 0.35 ``ParamMeta`` (``name``,
    ``dtype``, ``shape``, ``owners``); the supported TitanInfra fanout reads
    those attributes and requires ``owners`` to be ``None`` (every rank) or
    to start at rank 0 (single sender).
    """

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    owners: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"weight name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.dtype, torch.dtype):
            raise ValueError(
                f"weight {self.name!r} dtype must be a torch.dtype, got {self.dtype!r}"
            )
        shape = tuple(int(dim) for dim in self.shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"weight {self.name!r} has negative shape {shape}")
        object.__setattr__(self, "shape", shape)
        owners = self.owners
        if owners is not None:
            owners = tuple(owners)
            if (
                not owners
                or any(type(rank) is not int or rank < 0 for rank in owners)
                or len(set(owners)) != len(owners)
            ):
                raise ValueError(
                    f"weight {self.name!r} owners must be distinct non-negative "
                    f"ranks, got {self.owners!r}"
                )
            object.__setattr__(self, "owners", owners)


@dataclass
class _Component:
    """One gather/convert unit: a set of train-side keys and the HF keys the
    adapter produces from them."""

    component_id: tuple[str, ...]
    titan_keys: list[str] = field(default_factory=list)
    hf_keys: list[str] = field(default_factory=list)
    trainable_hf_keys: list[str] = field(default_factory=list)
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    dtypes: dict[str, torch.dtype] = field(default_factory=dict)
    owners: tuple[int, ...] | None = None


def _component_id(key: str) -> tuple[str, ...]:
    """Group key: one entry per outermost integer segment (a decoder layer),
    unindexed keys by their top-level module so unrelated tensors never share
    a gather unit."""
    parts = key.split(".")
    for index, part in enumerate(parts):
        if part.isdigit():
            return ("stack", ".".join(parts[:index]), part)
    return ("leaf", parts[0])


def _owners_of(value: Any) -> tuple[int, ...] | None:
    """Owner ranks of a sharded value: explicit ``owners`` (fake/DTensor-like)
    or the flattened device-mesh ranks; ``None`` for plain replicated
    tensors. Never triggers communication."""
    owners = getattr(value, "owners", None)
    if owners is None:
        mesh = getattr(value, "device_mesh", None)
        if mesh is None:
            return None
        owners = mesh.mesh.flatten().tolist()
    owners = tuple(owners)
    return owners or None


def _materialize_full(value: Any) -> Any:
    """``full_tensor()`` for FSDP/EP shards (a collective among owners), the
    value itself for plain tensors. Mirrors vLLM's ``materialize_full_tensor``."""
    full_tensor = getattr(value, "full_tensor", None)
    return full_tensor() if callable(full_tensor) else value


def _materialize_component(values: dict[str, Any]) -> dict[str, Any]:
    """Gather a whole component's shards in one coalesced communication.

    Every parameter of a component is gathered with its own collective, so
    a model with thousands of parameters pays thousands of round trips. The
    coalescing manager merges the collectives of one component into a single
    transfer, which is the difference between a publish that takes seconds
    and one that takes half an hour.
    """
    import torch.distributed as dist

    if not values:
        return {}
    # The gather is a collective, so every rank has to make the same
    # collectives in the same order. Under FSDP a parameter can be a plain
    # tensor on the rank that owns it and a shard on the others, so gathering
    # only the sharded ones gives the ranks different numbers of
    # collectives and the publish hangs waiting for a transfer that one rank
    # never starts. Gather every parameter of the component and let the
    # plain ones pass through.
    gathered: dict[str, Any] = {}
    coalesced = dist.is_available() and dist.is_initialized()
    if coalesced:
        with dist._coalescing_manager():
            for key, value in values.items():
                full_tensor = getattr(value, "full_tensor", None)
                gathered[key] = full_tensor() if callable(full_tensor) else value
    else:
        for key, value in values.items():
            full_tensor = getattr(value, "full_tensor", None)
            gathered[key] = full_tensor() if callable(full_tensor) else value
    return gathered


def hf_export_input_dtypes(state_dict, model_parts, transfer_dtype):
    """Apply the cold HF export's dtype rule without allocating model weights."""
    from torchtitan.components.checkpointer import export_state_dict
    from torchtitan.components.checkpointer.utils import canonical_fqn

    prototypes = {name: torch.empty((), device="meta", dtype=value.dtype) for name, value in state_dict.items()}
    exported = export_state_dict(prototypes, dtype=transfer_dtype, model_parts=model_parts)
    # convert.to_hf retains all persistent buffers after casting parameters.
    for model_part in model_parts:
        for name, _ in model_part.named_buffers():
            canonical = canonical_fqn(name)
            if canonical in prototypes:
                exported[canonical] = prototypes[canonical]
    return {name: value.dtype for name, value in exported.items()}


@dataclass(slots=True)
class _TransferPass:
    dtypes: frozenset[torch.dtype] | None = None


class KimiHFWeightSource:
    """Streaming HF weight source over a sharded training model.

    Args:
        state_dict: train-side state dict (titan FQNs); values are
            ``torch.Tensor`` or DTensor-like objects exposing ``shape``,
            ``dtype`` and ``full_tensor()``.
        adapter: TorchTitan ``StateDictAdapter`` (duck-typed ``to_hf``).
        transfer_dtype: default wire dtype.
        export_input_dtypes: optional complete HF export dtype map before
            adaptation. The adapter's output metadata determines which
            components retain FP32 on the wire.
        scope: explicit :class:`ExportScope` (trainable/frozen/revision).
        expected_hf_keys: full HF key universe at the pinned revision.
        ulp_sample_size: per-tensor element budget for ULP publish monitoring
            (strictly positive int; ``titaninfra.rl.weights.ulp``). Sampling
            rides on the publish pass and retains only bounded samples.
        collect_ulp_metrics: keep ULP baselines and compute publication
            statistics. The sampled finite check runs in either mode.

    The source is rank-agnostic: it takes no rank argument, so every trainer
    rank (sender and non-senders) runs the same ``iter_full()`` and stays in
    the per-component gathers.
    """

    def __init__(
        self,
        *,
        state_dict: Mapping[str, Any],
        adapter: Any,
        transfer_dtype: torch.dtype,
        scope: ExportScope,
        expected_hf_keys: tuple[str, ...] | list[str],
        ulp_sample_size: int = 1024,
        collect_ulp_metrics: bool = True,
        export_input_dtypes: Mapping[str, torch.dtype] | None = None,
    ) -> None:
        if not isinstance(transfer_dtype, torch.dtype):
            raise ValueError(f"transfer_dtype must be a torch.dtype, got {transfer_dtype!r}")
        if not isinstance(scope, ExportScope):
            raise ValueError(f"scope must be an ExportScope, got {scope!r}")
        self._state_dict = dict(state_dict)
        self._adapter = adapter
        self._transfer_dtype = transfer_dtype
        if export_input_dtypes is not None and (
            set(export_input_dtypes) != self._state_dict.keys()
            or set(export_input_dtypes.values()) - {transfer_dtype, torch.float32}
        ):
            raise ValueError("HF export dtype plan must cover every source key with the wire dtype or FP32")
        self._export_input_dtypes = None if export_input_dtypes is None else dict(export_input_dtypes)
        self.scope = scope
        self._expected = tuple(expected_hf_keys)
        if isinstance(ulp_sample_size, bool) or not isinstance(ulp_sample_size, int):
            raise ValueError(f"ulp_sample_size must be an integer, got {ulp_sample_size!r}")
        if ulp_sample_size <= 0:
            raise ValueError(f"ulp_sample_size must be strictly positive, got {ulp_sample_size!r}")
        # Bounded ULP monitoring of the bf16 publish (see ulp.py). Sampling
        # rides on the per-tensor publish pass; retained state between passes
        # is capped at ulp_sample_size master fp32 + served bf16 elements per
        # exported tensor — never full previous weights.
        self._ulp = UlpPublishMonitor(ulp_sample_size, collect_metrics=collect_ulp_metrics)
        self._replay: bool | None = None
        self._transfer_pass: _TransferPass | None = None

    @property
    def observed_transfer_dtypes(self) -> frozenset[torch.dtype] | None:
        """Final dtypes of nonempty weights owned here in the latest complete traversal.

        Never evidence of another rank's conversion or of NCCL delivery. A new
        traversal invalidates the previous result, including on replica replay.
        """
        if self._replay is not None or self._transfer_pass is None:
            return None
        return self._transfer_pass.dtypes

    @property
    def ulp_sample_size(self) -> int:
        """Per-tensor element budget for ULP publish monitoring."""
        return self._ulp.sample_size

    # -- frozen scope -----------------------------------------------------

    @cached_property
    def frozen_keys(self) -> tuple[str, ...]:
        """Expected HF keys owned by the inference-side loader."""
        return tuple(
            sorted(
                key
                for key in self._expected
                if key.startswith(self.scope.frozen_prefixes)
            )
        )

    # -- conversion plan --------------------------------------------------

    @cached_property
    def _plan(self) -> list[_Component]:
        """Per-component HF conversion of the full model via one meta-device
        ``to_hf`` dry-run per component: exact keys/shapes through the real
        adapter, zero memory, zero collectives."""
        buckets: dict[tuple[str, ...], _Component] = {}
        order: list[tuple[str, ...]] = []
        for key in self._state_dict:
            component_id = _component_id(key)
            component = buckets.get(component_id)
            if component is None:
                component = _Component(component_id, titan_keys=[])
                buckets[component_id] = component
                order.append(component_id)
            component.titan_keys.append(key)

        plan: list[_Component] = []
        produced: dict[str, tuple[str, ...]] = {}
        for component_id in order:
            component = buckets[component_id]
            meta_inputs = {
                key: torch.empty(
                    tuple(self._state_dict[key].shape),
                    dtype=self._transfer_dtype if self._export_input_dtypes is None else self._export_input_dtypes[key],
                    device="meta",

                )
                for key in component.titan_keys
            }
            try:
                converted = self._convert(component_id, meta_inputs)
            finally:
                meta_inputs.clear()

            for hf_key, tensor in converted.items():
                if not isinstance(hf_key, str) or not hf_key:
                    raise ValueError(
                        f"component {component_id}: adapter emitted invalid HF "
                        f"key {hf_key!r}"
                    )
                if hf_key in produced:
                    raise ValueError(
                        f"duplicate HF key {hf_key!r}: produced by both component "
                        f"{produced[hf_key]} and component {component_id}"
                    )
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(
                        f"component {component_id}: adapter emitted a "
                        f"non-tensor value for HF key {hf_key!r}: "
                        f"{type(tensor).__name__}"
                    )
                produced[hf_key] = component_id
                valid_dtypes = (
                    {self._transfer_dtype}
                    if self._export_input_dtypes is None
                    else {self._transfer_dtype, torch.float32}
                )
                if tensor.dtype not in valid_dtypes:
                    raise ValueError(
                        f"HF key {hf_key!r} has dtype {tensor.dtype} after "
                        f"conversion, expected transfer dtype "
                        f"{self._transfer_dtype}"
                    )
                component.hf_keys.append(hf_key)
                component.shapes[hf_key] = tuple(tensor.shape)
                component.dtypes[hf_key] = tensor.dtype
            component.trainable_hf_keys = [
                key for key in component.hf_keys if key.startswith(self.scope.trainable_prefixes)
            ]
            if component.trainable_hf_keys:
                owners: list[int] = []
                for key in component.titan_keys:
                    shard_owners = _owners_of(self._state_dict[key])
                    if shard_owners:
                        if shard_owners[0] != 0:
                            raise ValueError(f"{key!r} owners {shard_owners} do not start at rank 0")
                        for rank in shard_owners:
                            if rank not in owners:
                                owners.append(rank)
                component.owners = tuple(owners) or None

            plan.append(component)
        return plan

    def _convert(
        self, component_id: tuple[str, ...], inputs: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        try:
            converted = self._adapter.to_hf(
                dict(inputs), to_quantized_layout=False
            )
        # The real adapter fail-loud paths are not ValueError-only: unknown
        # map entries raise KeyError, malformed keys/shapes raise
        # AttributeError/IndexError. Unify them into one ValueError that
        # names the component and keeps the original error as __cause__.
        except (ValueError, KeyError, AttributeError, IndexError) as exc:
            raise ValueError(
                f"component {component_id}: HF conversion failed: {exc}"
            ) from exc
        if not isinstance(converted, dict):
            raise TypeError(
                f"component {component_id}: adapter to_hf must return a dict, "
                f"got {type(converted).__name__}"
            )
        return converted

    # -- reports ----------------------------------------------------------

    @cached_property
    def _completeness_report(self) -> ExportReport:
        plan = self._plan
        universe = {key for component in plan for key in component.hf_keys}
        exported = tuple(
            key for component in plan for key in component.trainable_hf_keys
        )
        frozen = self.frozen_keys
        expected = set(self._expected)
        runtime_recomputed = tuple(sorted(key for key in expected if is_runtime_recomputed_hf_key(key)))
        materialized_expected = expected - set(runtime_recomputed)
        unexpected = (universe - expected) | {
            key for key in universe if is_runtime_recomputed_hf_key(key)
        }
        return ExportReport(
            exported=exported,
            frozen=frozen,
            missing=tuple(sorted(materialized_expected - set(exported) - set(frozen))),
            unexpected=tuple(sorted(unexpected)),
            unverified_frozen=tuple(sorted(set(frozen) - universe)),
            runtime_recomputed=runtime_recomputed,
        )

    def completeness(self) -> ExportReport:
        """Scope closure over the expected HF universe; never raises."""
        return self._completeness_report

    # -- vLLM WeightSource protocol ----------------------------------------

    @cached_property
    def metadata(self) -> list[HFWeightMeta]:
        """Every exported parameter: HF name, transfer dtype, full HF shape,
        owners. Identical on every trainer rank; built without gathering."""
        report = self._completeness_report
        if report.missing or report.unexpected:
            details = []
            if report.missing:
                details.append(
                    "missing expected HF key(s) neither exported nor declared "
                    f"frozen: {', '.join(report.missing)}"
                )
            if report.unexpected:
                details.append(
                    "unexpected HF key(s) produced by the adapter but absent "
                    f"from expected_hf_keys: {', '.join(report.unexpected)}"
                )
            raise ValueError(
                "KimiHFWeightSource export scope does not close over the model "
                "(- " + "; ".join(details)
            )
        return [
            HFWeightMeta(
                name=key,
                dtype=component.dtypes[key],
                shape=component.shapes[key],
                owners=component.owners,
            )
            for component in self._plan
            for key in component.trainable_hf_keys
        ]

    @cached_property
    def collective_plan(self) -> tuple:
        """Ordered component inputs, placements and output boundaries, without gathering."""
        def describe(key: str) -> tuple:
            value = self._state_dict[key]
            mesh = getattr(value, "device_mesh", None)
            return (
                key, tuple(value.shape), str(value.dtype), _owners_of(value),
                tuple(str(p) for p in getattr(value, "placements", ())),
                tuple(mesh.mesh.shape) if mesh is not None else None,
                callable(getattr(value, "full_tensor", None)),
            )

        return tuple(
            (c.component_id, tuple(map(describe, c.titan_keys)), tuple(c.trainable_hf_keys))
            for c in self._plan if c.trainable_hf_keys
        )

    def owned_names(self, rank: int) -> list[str]:
        """Names ``rank`` owns, in metadata order (vLLM ``WeightSource``
        default semantics: ``owners=None`` means every rank)."""
        return [
            meta.name
            for meta in self.metadata
            if meta.owners is None or rank in meta.owners
        ]

    def implements_iter_full(self) -> bool:
        """vLLM 0.35 ``WeightSource`` protocol: full-tensor iteration mode.

        Every engine checks at ``trainer_init`` that the source implements the
        mode it needs (``implements_iter_full`` / ``implements_iter_local`` in
        ``vllm/distributed/weight_transfer/base.py``); the dense ``nccl``
        backend consumes ``iter_full()``. Declared duck-typed — no vllm import.
        """
        return True

    def implements_iter_local(self) -> bool:
        """vLLM 0.35 ``WeightSource`` protocol: this source never yields
        rank-local shards (``iter_local`` is for sharded-RDT/M2N layouts)."""
        return False

    @contextmanager
    def publish_transaction(self) -> Iterator[None]:
        """Observe only the first full pass; roll back evidence on send failure."""
        if self._replay is not None:
            raise RuntimeError("overlapping weight publishes")
        # finish_pass replaces baseline and metrics; only the index cache is mutable.
        previous = copy(self._ulp)
        self._replay = False
        self._transfer_pass = None
        try:
            yield
        except BaseException:
            self._transfer_pass = None
            self._ulp.abort_pass()
            self._ulp = previous
            raise
        finally:
            # Detach a suspended iterator so late exhaustion cannot certify this transaction.
            if self._transfer_pass is not None and self._transfer_pass.dtypes is None:
                self._transfer_pass = None
            self._replay = None

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield each exported parameter as a full tensor, in metadata order.

        Each call starts a fresh pass. One component is gathered, converted
        and validated at a time, so full-tensor memory stays bounded by the
        largest component; fully frozen components are skipped without
        gathering. Every yielded tensor is checked against its declared
        metadata (name, shape, dtype) so a diverging adapter fails here -
        naming the key - instead of desyncing the NCCL stream.

        Monitoring: each standalone pass or first transaction pass samples ``ulp_sample_size``
        elements per exported tensor (fixed indices per key/shape) into a
        bounded previous-pass baseline, and diffs it against the previous
        pass. This adds no gathers and never touches the yielded tensors;
        the first unconsumed pass is taken (one-shot) via
        :meth:`consume_last_ulp_metrics`, so same-weight replica replays
        cannot overwrite pending delta evidence. A pass that raises anywhere is
        aborted and leaves no baseline and no metrics. A sampled non-finite
        value or a sampling failure raises here before the offending tensor
        is yielded — a sample-level finite gate, not a full-tensor one.
        """
        self._transfer_pass = transfer = _TransferPass()
        dtypes: set[torch.dtype] = set()
        dist = torch.distributed
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else None
        metas = self.metadata
        meta_index = {meta.name: index for index, meta in enumerate(metas)}
        sent = 0
        observe = not self._replay
        if observe:
            self._ulp.begin_pass()
        try:
            for component in self._plan:
                trainable = component.trainable_hf_keys
                if not trainable:
                    continue  # fully frozen component: not exported, no gather
                owned = component.owners is None or rank in component.owners
                gathered: dict[str, Any] = {}
                try:
                    sharded = {
                        titan_key: self._state_dict[titan_key]
                        for titan_key in component.titan_keys
                    }
                    gathered = _materialize_component(sharded)
                    converted = self._convert(component.component_id, gathered)
                finally:
                    gathered.clear()

                known = set(component.hf_keys)
                for hf_key in converted:
                    if hf_key not in known:
                        raise ValueError(
                            f"iter_full: component {component.component_id} produced "
                            f"unexpected HF key {hf_key!r} that the metadata dry-run "
                            "did not declare; refusing to desync the wire"
                        )
                try:
                    entries = []
                    for hf_key in trainable:
                        if hf_key not in converted:
                            raise ValueError(
                                f"iter_full: component {component.component_id} did "
                                f"not produce declared HF key {hf_key!r}; the worker "
                                "would wait for a tensor that never arrives"
                            )
                        tensor = converted[hf_key]
                        meta = metas[meta_index[hf_key]]
                        if not isinstance(tensor, torch.Tensor):
                            raise ValueError(
                                f"iter_full: HF key {hf_key!r} was produced as a "
                                f"non-tensor value: {type(tensor).__name__}"
                            )
                        if meta_index[hf_key] != sent:
                            raise ValueError(
                                f"iter_full: HF key {hf_key!r} is out of metadata "
                                "order; both channels must enumerate the same "
                                "parameters in the same order"
                            )
                        if tuple(tensor.shape) != meta.shape:
                            raise ValueError(
                                f"iter_full: HF key {hf_key!r} has shape "
                                f"{tuple(tensor.shape)}, metadata declared "
                                f"{meta.shape}"
                            )
                        master = tensor
                        if (
                            self._export_input_dtypes is not None
                            and meta.dtype == torch.float32
                            and tensor.dtype != meta.dtype
                        ):
                            raise ValueError(
                                f"HF key {hf_key!r}: cannot recover FP32 export precision from {tensor.dtype}"
                            )
                        actual_dtype = tensor.dtype
                        if actual_dtype != meta.dtype:
                            tensor = tensor.to(meta.dtype)
                            actual_dtype = tensor.dtype
                            if actual_dtype != meta.dtype or tuple(tensor.shape) != meta.shape:
                                raise ValueError(
                                    f"iter_full: HF key {hf_key!r} after cast has "
                                    f"{tensor.dtype} {tuple(tensor.shape)}, expected {meta.dtype} {meta.shape}"
                                )
                        if owned and 0 not in meta.shape:
                            dtypes.add(actual_dtype)
                        if observe:
                            entries.append((hf_key, meta.shape, master, tensor))
                        else:
                            yield hf_key, tensor
                        sent += 1
                    if observe:
                        self._ulp.observe_component(entries)
                        for hf_key, _, master, tensor in entries:
                            yield hf_key, tensor
                    del master, tensor
                finally:
                    entries.clear()
                    converted.clear()
            if sent != len(metas):
                raise ValueError(
                    f"iter_full: yielded {sent} parameters but metadata declared "
                    f"{len(metas)}"
                )
            if observe:
                self._ulp.finish_pass()
                if self._replay is False:
                    self._replay = True
            if dtypes:
                transfer.dtypes = frozenset(dtypes)
        except BaseException:
            if observe:
                self._ulp.abort_pass()
            raise

    def consume_last_ulp_metrics(self) -> dict[str, Any] | None:
        """Take the first unconsumed ULP pass and clear its pending receipt.

        Transaction replays leave the baseline and pending evidence intact.

        ``None`` until the first full ``iter_full`` pass completes; per-tensor
        and aggregate records are JSON-safe. On the first-ever publish only
        baseline/lag fields are populated and every delta field is ``None``
        with an explicit reason. Not part of the vLLM ``WeightSource``
        protocol — the trainer service pulls it after ``send_weights``.
        """
        return self._ulp.consume()
