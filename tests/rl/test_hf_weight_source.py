"""Tests for ``titaninfra.rl.weights.hf_source.KimiHFWeightSource``.

Executable contract for the FSDP/EP -> canonical HF weight source that feeds
the native vLLM 0.35 ``nccl`` weight-transfer engine
(``WeightTransferTrainerFactory.trainer_init(..., source=...)``). The source
lives in ``titaninfra/rl/weights/hf_source.py``; these tests pin its wire
protocol (metadata cached and gather-free, iteration in metadata order),
component-wise gather/release, frozen-scope accounting, and fail-loud
validation.

Protocol facts pinned here were verified read-only against the installed
vLLM 0.35 build on the dev node (``vllm/distributed/weight_transfer/``):

* ``WeightSource.metadata`` must be a ``functools.cached_property`` and must
  be identical on every trainer rank, ownership included
  (``base.py::__init_subclass__`` raises otherwise).
* TitanInfra supports the single-sender subset of vLLM 0.35. Every
  component input must be replicated or have global rank zero as its first
  owner. Non-senders still run the full gather sequence.
* The sender's ``iter_full()`` output is checked against ``metadata``
  name-by-name, dtype-by-dtype, shape-by-shape, in order
  (``nccl_engine.py::_checked_iter``); the source validates the same way
  before the wire does, so a divergence errors naming the key instead of
  hanging NCCL.
* ``metadata`` is declared without gathering; reading DTensor shapes never
  materializes. ``iter_full()`` gathers lazily, one component at a time, and
  each call starts a fresh pass.

Scope contract pinned here (design doc section 7.3): the first text-RL phase
freezes the vision tower and multimodal projector. The inference side loads
those from the same model revision at startup; the weight update carries only
the trainable LM scope. The source must therefore receive an explicit
``ExportScope`` (trainable prefixes + frozen prefixes + pinned revision) and
an explicit expected-HF-key universe, and it must fail loudly on missing,
duplicate, unknown, shape- or dtype-divergent keys. Frozen keys must be
reported as frozen, never counted as exported.

Non-goal: this CPU suite uses a tiny fake adapter/fake DTensors only. It does
not and must not claim real Kimi-VL-A3B (16B) verification; the real
per-tensor HF parity acceptance is reserved as a remote case at the bottom of
this file.
"""

from __future__ import annotations

import inspect
import json
from functools import cached_property

import pytest
import torch

from titaninfra.rl.weights.hf_source import (
    ExportReport,
    ExportScope,
    HFWeightMeta,
    KimiHFWeightSource,
    hf_export_input_dtypes,
)

# ---------------------------------------------------------------------------
# Tiny fake model: two MoE layers + embed/head/norm + frozen vision/projector
# ---------------------------------------------------------------------------

_HIDDEN = 8
_FFN = 16
_EXPERTS = 4
_LAYERS = 2
_VOCAB = 32
_TRAIN_DTENSOR_OWNERS = (0, 1)  # both trainer ranks shard these parameters
_REVISION = "hf-source-fake-revision-0001"

_SCOPE = ExportScope(
    trainable_prefixes=("model.", "lm_head."),
    frozen_prefixes=("vision_tower.", "mm_projector.", "multi_modal_projector."),
    revision=_REVISION,
)

_DROP = object()  # sabotage sentinel: omit this HF key from the adapter output


class FakeDTensor:
    """Single-process stand-in for a sharded DTensor.

    ``full_tensor()`` simulates the FSDP/EP all-gather collective and records
    the call so tests can pin per-component, lazy gather behavior. ``owners``
    are the global trainer ranks of the simulated device mesh; their order is
    what the single-sender NCCL rule checks.
    """

    def __init__(self, full: torch.Tensor, *, owners: tuple[int, ...]):
        self._full = full
        self.owners = tuple(owners)
        self.shape = full.shape
        self.dtype = full.dtype
        self.full_tensor_calls = 0

    def full_tensor(self) -> torch.Tensor:
        self.full_tensor_calls += 1
        return self._full


def _fill(shape: tuple[int, ...]) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    return torch.arange(numel, dtype=torch.float32).reshape(shape) / 100.0


def _train_state_dict() -> dict[str, object]:
    """Reference sharded train-side state dict (titan FQNs)."""
    state: dict[str, object] = {
        "tok_embeddings.weight": FakeDTensor(
            _fill((_VOCAB, _HIDDEN)), owners=_TRAIN_DTENSOR_OWNERS
        ),
        "norm.weight": _fill((_HIDDEN,)),
        "lm_head.weight": _fill((_VOCAB, _HIDDEN)),
        "vision_encoder.patch_embed.weight": _fill((4, 12)),
        "vision_encoder.projector.linear_1.weight": _fill((10, _HIDDEN)),
    }
    for layer in range(_LAYERS):
        state[f"layers.{layer}.attention_norm.weight"] = _fill((_HIDDEN,))
        state[f"layers.{layer}.feed_forward.w13.weight"] = FakeDTensor(
            _fill((2 * _FFN, _HIDDEN)), owners=_TRAIN_DTENSOR_OWNERS
        )
        state[f"layers.{layer}.feed_forward.routed_experts.w13_EHD"] = FakeDTensor(
            _fill((_EXPERTS, 2 * _FFN, _HIDDEN)), owners=_TRAIN_DTENSOR_OWNERS
        )
        state[f"layers.{layer}.feed_forward.routed_experts.w2_EHD"] = FakeDTensor(
            _fill((_EXPERTS, _HIDDEN, _FFN)), owners=_TRAIN_DTENSOR_OWNERS
        )
        state[f"layers.{layer}.feed_forward.router.gate.weight"] = _fill(
            (_EXPERTS, _HIDDEN)
        )
    return state


def _expected_hf_keys() -> tuple[str, ...]:
    """Full HF key universe of the tiny model at the pinned revision."""
    keys = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "vision_tower.patch_embed.proj.weight",
        "mm_projector.proj.weight",
    ]
    for layer in range(_LAYERS):
        keys.append(f"model.layers.{layer}.input_layernorm.weight")
        keys.append(f"model.layers.{layer}.mlp.gate_proj.weight")
        keys.append(f"model.layers.{layer}.mlp.up_proj.weight")
        keys.append(f"model.layers.{layer}.mlp.gate.weight")
        for expert in range(_EXPERTS):
            keys.append(f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight")
            keys.append(f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight")
            keys.append(f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight")
    return tuple(sorted(keys))


class FakeKimiAdapter:
    """Mimics the torchtitan whole-dict ``StateDictAdapter.to_hf`` contract on
    the tiny model.

    Properties under test, shared with the real ``KimiK25StateDictAdapter`` /
    ``DeepSeekV3StateDictAdapter`` / ``MoEStateDictAdapter``:

    * subset-safe: converts only the keys present in the given dict, so the
      source can convert one component at a time;
    * one-to-many fused dense weights: ``w13`` -> ``gate_proj`` + ``up_proj``;
    * fused grouped experts: ``w13_EHD`` / ``w2_EHD`` -> per-expert 2D HF keys
      with ascending expert order;
    * frozen vision/projector mapping;
    * fail-loud on unmapped keys.

    ``dry_run_hooks`` / ``real_pass_hooks`` let tests sabotage one HF key to
    pin the source's validation behavior. Hooks fire based on whether the
    incoming tensor is a meta-device tensor (metadata dry-run) or a real one
    (iter_full).
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.dry_run_hooks: dict[str, object] = {}
        self.real_pass_hooks: dict[str, object] = {}

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def _is_meta(value: object) -> bool:
        return isinstance(value, torch.Tensor) and value.device.type == "meta"

    def _apply_hooks(self, out: dict[str, torch.Tensor], meta: bool) -> None:
        hooks = self.dry_run_hooks if meta else self.real_pass_hooks
        for hf_key, hook in hooks.items():
            if hf_key not in out:
                # Hooks sabotage one specific HF key; they must only fire in
                # the component that actually produces it, never with None.
                continue
            action = hook(out[hf_key]) if callable(hook) else hook
            if action is _DROP:
                out.pop(hf_key, None)
            elif isinstance(action, dict):
                out.update(action)
            else:
                assert isinstance(action, torch.Tensor)
                out[hf_key] = action

    # -- the contract under test -----------------------------------------

    def to_hf(
        self, state_dict: dict[str, object], *, to_quantized_layout: bool = False
    ) -> dict[str, torch.Tensor]:
        assert isinstance(state_dict, dict)
        self.calls.append(dict(state_dict))
        meta = any(self._is_meta(v) for v in state_dict.values())
        out: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            out.update(self._convert(key, value))
        self._apply_hooks(out, meta)
        return out

    def _convert(self, key: str, value: object) -> dict[str, torch.Tensor]:
        layer = _match_layer(key)
        if key == "tok_embeddings.weight":
            return {"model.embed_tokens.weight": _as_tensor(value)}
        if key == "norm.weight":
            return {"model.norm.weight": _as_tensor(value)}
        if key == "lm_head.weight":
            return {"lm_head.weight": _as_tensor(value)}
        if key == "vision_encoder.patch_embed.weight":
            return {"vision_tower.patch_embed.proj.weight": _as_tensor(value)}
        if key == "vision_encoder.projector.linear_1.weight":
            return {"mm_projector.proj.weight": _as_tensor(value)}
        if layer is not None and key == f"layers.{layer}.attention_norm.weight":
            return {f"model.layers.{layer}.input_layernorm.weight": _as_tensor(value)}
        if layer is not None and key == f"layers.{layer}.feed_forward.w13.weight":
            tensor = _as_tensor(value)
            gate, up = torch.chunk(tensor, 2, dim=0)
            return {
                f"model.layers.{layer}.mlp.gate_proj.weight": gate,
                f"model.layers.{layer}.mlp.up_proj.weight": up,
            }
        if (
            layer is not None
            and key == f"layers.{layer}.feed_forward.routed_experts.w13_EHD"
        ):
            tensor = _as_tensor(value)  # (E, 2F, H): fused gate|up along dim 1
            gate, up = torch.chunk(tensor, 2, dim=1)
            # Projection-major expert order, matching the real
            # DeepSeekV3StateDictAdapter.to_hf (w1_EFD emitted before w3_EFD):
            # all gate_proj experts ascending, then all up_proj experts.
            out = {}
            for expert in range(tensor.shape[0]):
                out[f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"] = gate[
                    expert
                ]
            for expert in range(tensor.shape[0]):
                out[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"] = up[
                    expert
                ]
            return out
        if (
            layer is not None
            and key == f"layers.{layer}.feed_forward.routed_experts.w2_EHD"
        ):
            tensor = _as_tensor(value)  # (E, H, F)
            return {
                f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight": tensor[
                    expert
                ]
                for expert in range(tensor.shape[0])
            }
        if (
            layer is not None
            and key == f"layers.{layer}.feed_forward.router.gate.weight"
        ):
            return {f"model.layers.{layer}.mlp.gate.weight": _as_tensor(value)}
        raise ValueError(f"FakeKimiAdapter: unmapped titan key {key!r}")


def _match_layer(key: str) -> int | None:
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            return int(part)
    return None


def _as_tensor(value: object) -> torch.Tensor:
    # The source must gather DTensors before conversion; the adapter only
    # ever sees plain (full or meta-device) tensors, like the real
    # whole-dict to_hf does.
    assert isinstance(value, torch.Tensor), f"adapter received ungathered {type(value)}"
    return value


def _gathered_titan_keys(state_dict: dict[str, object]) -> list[str]:
    return [k for k, v in state_dict.items() if isinstance(v, FakeDTensor)]


class FakeKimiLMNestedAdapter(FakeKimiAdapter):
    """Fake adapter variant matching the real Kimi HF naming: the LM tower is
    nested under ``language_model.`` (``KimiK25StateDictAdapter.to_hf``
    re-adds the prefix, and released Kimi-VL checkpoints use
    ``language_model.model.*`` / ``language_model.lm_head.weight``), while
    vision/projector keys stay at top level. Guards that the source
    classifies and exports by scope prefixes rather than assuming the base
    fake's bare ``model.*`` layout is the only one."""

    def to_hf(
        self, state_dict: dict[str, object], *, to_quantized_layout: bool = False
    ) -> dict[str, torch.Tensor]:
        out = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        renamed: dict[str, torch.Tensor] = {}
        for key, value in out.items():
            if key.startswith(("vision_tower.", "mm_projector.")):
                renamed[key] = value
            elif key == "lm_head.weight":
                renamed["language_model.lm_head.weight"] = value
            elif key.startswith("model."):
                renamed[f"language_model.{key}"] = value
            else:
                renamed[key] = value
        return renamed


def _nested_expected_hf_keys() -> tuple[str, ...]:
    keys = []
    for key in _expected_hf_keys():
        if key.startswith(("vision_tower.", "mm_projector.")):
            keys.append(key)
        elif key == "lm_head.weight":
            keys.append("language_model.lm_head.weight")
        else:
            keys.append(f"language_model.{key}")
    return tuple(sorted(keys))


def _make_source(
    state_dict: dict[str, object] | None = None,
    adapter: FakeKimiAdapter | None = None,
    scope: ExportScope = _SCOPE,
    expected_hf_keys: tuple[str, ...] | None = None,
    transfer_dtype: torch.dtype = torch.bfloat16,
    ulp_sample_size: int = 1024,
    *,
    collect_ulp_metrics: bool = True,
) -> KimiHFWeightSource:
    return KimiHFWeightSource(
        state_dict=state_dict if state_dict is not None else _train_state_dict(),
        adapter=adapter if adapter is not None else FakeKimiAdapter(),
        transfer_dtype=transfer_dtype,
        scope=scope,
        expected_hf_keys=(
            expected_hf_keys if expected_hf_keys is not None else _expected_hf_keys()
        ),
        ulp_sample_size=ulp_sample_size,
        collect_ulp_metrics=collect_ulp_metrics,
    )


# ---------------------------------------------------------------------------
# Minimal API surface and vLLM WeightSource protocol conformance
# ---------------------------------------------------------------------------


def test_constructor_has_exactly_the_minimal_keyword_surface():
    """Rank-agnostic source: non-sender gather participation is structural,
    not a flag the caller can get wrong."""
    params = inspect.signature(KimiHFWeightSource).parameters
    assert set(params) == {
        "state_dict",
        "adapter",
        "transfer_dtype",
        "scope",
        "expected_hf_keys",
        "ulp_sample_size",
        "collect_ulp_metrics",
        "export_input_dtypes",
    }
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params.values())
    assert params["ulp_sample_size"].default == 1024
    assert params["collect_ulp_metrics"].default is True
    assert params["export_input_dtypes"].default is None


def test_ulp_sample_size_must_be_a_strictly_positive_int():
    for bad in (0, -1, True, 1.5, "64", None):
        with pytest.raises(ValueError, match="ulp_sample_size"):
            _make_source(ulp_sample_size=bad)  # type: ignore[arg-type]
    source = _make_source(ulp_sample_size=1)
    assert source.ulp_sample_size == 1


def test_metadata_is_cached_property_like_vllm_weight_source():
    source = _make_source()
    assert isinstance(
        inspect.getattr_static(type(source), "metadata"), cached_property
    )


def test_declares_iter_full_mode_and_not_iter_local():
    """vLLM 0.35 engines probe ``implements_iter_full()``/``implements_iter_local()``
    at ``trainer_init`` (``base.py``); the dense nccl backend requires
    ``iter_full`` and never touches ``iter_local``. Duck-typed declaration —
    no vllm import anywhere in this module."""
    source = _make_source()
    assert source.implements_iter_full() is True
    assert source.implements_iter_local() is False
    assert not hasattr(source, "iter_local")


def test_metadata_records_are_vllm_parammeta_compatible():
    source = _make_source()
    for meta in source.metadata:
        assert isinstance(meta, HFWeightMeta)
        assert isinstance(meta.name, str)
        assert isinstance(meta.dtype, torch.dtype)
        assert isinstance(meta.shape, tuple)
        assert all(isinstance(dim, int) for dim in meta.shape)
        assert meta.owners is None or (
            isinstance(meta.owners, tuple)
            and len(meta.owners) >= 1
            and meta.owners[0] == 0  # single-sender NCCL rule
        )


def test_owned_names_matches_vllm_default_semantics():
    source = _make_source()
    names = [m.name for m in source.metadata]
    assert source.owned_names(0) == names
    sharded = [m.name for m in source.metadata if m.owners is not None]
    assert sharded, "fake model must exercise explicit owners"
    # vLLM default: owners=None means every rank owns the parameter; an
    # explicit owner list is honored for the ranks it contains.
    rank2 = source.owned_names(2)
    assert sorted(rank2) == sorted(name for name in names if name not in sharded)


def test_metadata_order_is_deterministic_across_instances():
    first = [m.name for m in _make_source().metadata]
    second = [m.name for m in _make_source().metadata]
    assert first == second


def test_transfer_dtype_must_be_a_torch_dtype():
    with pytest.raises((TypeError, ValueError), match="transfer_dtype"):
        _make_source(transfer_dtype="bfloat16")


# ---------------------------------------------------------------------------
# Metadata: complete HF universe, no gather, strict validation
# ---------------------------------------------------------------------------


def test_metadata_lists_full_hf_universe_with_transfer_dtype_and_full_shapes():
    source = _make_source()
    by_name = {m.name: m for m in source.metadata}
    # Metadata covers the trainable scope: the full HF universe minus the
    # explicitly frozen vision/projector keys.
    assert set(by_name) == set(_expected_hf_keys()) - set(source.frozen_keys)
    for meta in source.metadata:
        assert meta.dtype == torch.bfloat16
    # Full HF shapes, not shard shapes: experts are exported as 2D tensors.
    assert by_name["model.embed_tokens.weight"].shape == (_VOCAB, _HIDDEN)
    assert by_name["model.layers.0.mlp.gate_proj.weight"].shape == (_FFN, _HIDDEN)
    assert by_name["model.layers.1.mlp.experts.3.down_proj.weight"].shape == (
        _HIDDEN,
        _FFN,
    )
    # Frozen vision/projector keys are never declared as exportable metadata.
    for name in by_name:
        assert not name.startswith(("vision_tower.", "mm_projector."))


def test_metadata_dry_run_never_gathers():
    state = _train_state_dict()
    source = _make_source(state_dict=state)
    _ = source.metadata
    _ = source.frozen_keys
    _ = source.completeness()
    for tensor in state.values():
        if isinstance(tensor, FakeDTensor):
            assert tensor.full_tensor_calls == 0


def test_missing_trainable_key_fails_loud_naming_the_hf_key():
    state = _train_state_dict()
    del state["layers.0.feed_forward.router.gate.weight"]
    source = _make_source(state_dict=state)
    report = source.completeness()
    assert report.missing == ("model.layers.0.mlp.gate.weight",)
    with pytest.raises(ValueError, match="model.layers.0.mlp.gate.weight"):
        _ = source.metadata


def test_missing_frozen_key_is_reported_unverified_not_exported():
    state = _train_state_dict()
    del state["vision_encoder.projector.linear_1.weight"]
    source = _make_source(state_dict=state)
    report = source.completeness()
    assert report.unverified_frozen == ("mm_projector.proj.weight",)
    assert "mm_projector.proj.weight" not in report.exported
    metadata_names = {m.name for m in source.metadata}  # must not raise
    assert "mm_projector.proj.weight" not in metadata_names


def test_duplicate_hf_key_across_components_fails_loud():
    adapter = FakeKimiAdapter()

    def _duplicate_embed(tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        # Simulates an adapter mapping bug (e.g. MTP shared copies re-emitting
        # the embedding key from a second component). Hooks receive the keyed
        # tensor; clone it so the duplicate is a distinct tensor object.
        return {"model.embed_tokens.weight": tensor.clone()}

    adapter.dry_run_hooks["lm_head.weight"] = _duplicate_embed
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.embed_tokens.weight"):
        _ = source.metadata


def test_unexpected_hf_key_fails_loud():
    adapter = FakeKimiAdapter()
    adapter.dry_run_hooks["model.norm.weight"] = lambda t: {
        "model.unexpected_buffer.weight": t
    }
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.unexpected_buffer.weight"):
        _ = source.metadata


def test_unmapped_titan_key_fails_loud_through_the_adapter():
    state = _train_state_dict()
    state["layers.0.feed_forward.unknown.weight"] = _fill((_HIDDEN,))
    source = _make_source(state_dict=state)
    with pytest.raises(ValueError, match="unknown"):
        _ = source.metadata


def test_adapter_key_error_is_wrapped_with_component_context():
    """The real adapter's fail-loud paths are not ValueError-only: unknown
    map entries raise KeyError (e.g. ``to_hf_map[key]``). The source must
    wrap it as a ValueError naming the component, keeping the KeyError as
    __cause__ - not let a raw KeyError/AttributeError escape."""

    class KeyErrorAdapter(FakeKimiAdapter):
        def to_hf(
            self, state_dict: dict[str, object], *, to_quantized_layout: bool = False
        ) -> dict[str, torch.Tensor]:
            for key in state_dict:
                if key.startswith("layers."):
                    raise KeyError(key)
            return super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)

    source = _make_source(adapter=KeyErrorAdapter())
    with pytest.raises(ValueError) as exc_info:
        _ = source.metadata
    message = str(exc_info.value)
    assert "HF conversion failed" in message
    assert "('stack', 'layers', '0')" in message
    assert "layers.0.attention_norm.weight" in message
    assert isinstance(exc_info.value.__cause__, KeyError)


def test_owners_must_start_at_rank_zero_for_single_sender_nccl():
    state = _train_state_dict()
    state["tok_embeddings.weight"] = FakeDTensor(
        _fill((_VOCAB, _HIDDEN)), owners=(1, 0)  # rank 0 is not the first owner
    )
    source = _make_source(state_dict=state)
    with pytest.raises(ValueError, match="owners"):
        _ = source.metadata


# ---------------------------------------------------------------------------
# Frozen scope declaration
# ---------------------------------------------------------------------------


def test_frozen_keys_are_explicitly_declared_and_disjoint_from_exported():
    source = _make_source()
    report = source.completeness()
    assert source.scope.revision == _REVISION
    assert source.frozen_keys == (
        "mm_projector.proj.weight",
        "vision_tower.patch_embed.proj.weight",
    )
    assert set(report.exported) == {m.name for m in source.metadata}
    assert set(report.exported).isdisjoint(report.frozen)
    assert set(report.exported) | set(report.frozen) == set(_expected_hf_keys())


def test_scope_must_explicitly_classify_every_expected_key():
    scope = ExportScope(
        trainable_prefixes=("model.", "lm_head."),
        frozen_prefixes=(),  # vision keys left unclassified: must not pass
        revision=_REVISION,
    )
    source = _make_source(scope=scope)
    with pytest.raises(ValueError, match="vision_tower"):
        _ = source.metadata


def test_language_model_nested_prefix_scope_classification():
    """Real Kimi checkpoints nest the LM under ``language_model.``; the source
    must classify and export purely by scope prefixes. Guards against the
    base fake's bare ``model.*`` layout becoming a hidden sole assumption."""
    scope = ExportScope(
        trainable_prefixes=("language_model.",),
        frozen_prefixes=("vision_tower.", "mm_projector.", "multi_modal_projector."),
        revision=_REVISION,
    )
    source = _make_source(
        adapter=FakeKimiLMNestedAdapter(),
        scope=scope,
        expected_hf_keys=_nested_expected_hf_keys(),
    )
    metadata_names = [m.name for m in source.metadata]
    assert metadata_names
    assert all(name.startswith("language_model.") for name in metadata_names)
    assert "language_model.model.embed_tokens.weight" in metadata_names
    assert "language_model.model.layers.0.mlp.experts.0.gate_proj.weight" in metadata_names
    assert "language_model.lm_head.weight" in metadata_names
    assert not any(
        name.startswith(("vision_tower.", "mm_projector.")) for name in metadata_names
    )
    report = source.completeness()
    assert report.missing == ()
    assert report.unexpected == ()
    assert set(report.exported) == set(metadata_names)
    assert set(report.exported) | set(report.frozen) == set(_nested_expected_hf_keys())
    assert source.frozen_keys == (
        "mm_projector.proj.weight",
        "vision_tower.patch_embed.proj.weight",
    )
    # The wire carries the nested names, in metadata order.
    assert [name for name, _ in source.iter_full()] == metadata_names


def test_export_report_counts_close_over_expected_keys():
    report = _make_source().completeness()
    assert isinstance(report, ExportReport)
    total = (
        len(report.exported)
        + len(report.frozen)
        + len(report.missing)
        + len(report.unexpected)
    )
    assert total == len(_expected_hf_keys())
    assert report.missing == ()
    assert report.unexpected == ()


def test_runtime_recomputed_inv_freq_is_reported_not_exported_or_missing():
    key = "model.layers.0.self_attn.rotary_emb.inv_freq"
    expected = (*_expected_hf_keys(), key)
    source = _make_source(expected_hf_keys=expected)

    report = source.completeness()
    assert report.runtime_recomputed == (key,)
    assert report.missing == ()
    assert report.unexpected == ()
    assert set(report.exported) | set(report.frozen) | set(report.runtime_recomputed) == set(expected)
    assert key not in {meta.name for meta in source.metadata}


# ---------------------------------------------------------------------------
# iter_full: lazy per-component gather + adapter.to_hf reuse
# ---------------------------------------------------------------------------


def _drain(source: KimiHFWeightSource) -> dict[str, torch.Tensor]:
    return dict(source.iter_full())


def test_iter_full_yields_full_tensors_in_metadata_order_with_transfer_dtype():
    source = _make_source()
    expected_order = [m.name for m in source.metadata]
    yielded = list(source.iter_full())
    assert [name for name, _ in yielded] == expected_order
    for name, tensor in yielded:
        meta = next(m for m in source.metadata if m.name == name)
        assert tensor.dtype == torch.bfloat16 == meta.dtype
        assert tuple(tensor.shape) == meta.shape
        assert not isinstance(tensor, FakeDTensor), "wire carries full tensors"


def test_iter_full_is_lazy_and_gathers_one_component_at_a_time():
    state = _train_state_dict()
    adapter = FakeKimiAdapter()
    source = _make_source(state_dict=state, adapter=adapter)
    iterator = source.iter_full()
    assert inspect.isgenerator(iterator)
    for tensor in state.values():
        if isinstance(tensor, FakeDTensor):
            assert tensor.full_tensor_calls == 0

    first_name, first_tensor = next(iterator)
    assert first_name == "model.embed_tokens.weight"
    gathered = {
        name for name, tensor in state.items() if isinstance(tensor, FakeDTensor)
    }
    assert state["tok_embeddings.weight"].full_tensor_calls == 1
    assert len(gathered) > 1  # sanity: more sharded keys remain ungathered
    assert first_tensor.dtype == torch.bfloat16

    remaining = dict(iterator)
    for name, tensor in state.items():
        if isinstance(tensor, FakeDTensor):
            assert tensor.full_tensor_calls == 1, name
    assert set(remaining) | {first_name} == {m.name for m in source.metadata}
    # The adapter converted exactly one component per call, and never saw
    # two decoder layers in one call: no whole-model materialization point.
    assert adapter.calls, "adapter must be reused for the real conversion"
    for call in adapter.calls:
        layer_indices = {_match_layer(key) for key in call}
        assert len(layer_indices) <= 1, f"call mixes components: {sorted(call)}"


def test_materialize_component_keeps_the_collective_count_equal_across_ranks():
    """Every parameter of a component has to take the same collective path.

    Under FSDP a parameter is a plain tensor on the rank that owns it and a
    shard on the others. Gathering only the sharded ones gives the ranks
    different numbers of collectives, so the sender can enter the broadcast
    while another rank is still gathering, and the publish hangs.
    """
    from titaninfra.rl.weights.hf_source import _materialize_component

    calls: list[str] = []

    class Shard:
        def __init__(self, name):
            self.name = name

        def full_tensor(self):
            calls.append(self.name)
            return torch.zeros(2)

    # A component that holds both a shard and a plain parameter, the way a
    # rank that owns part of the model sees it.
    plain = torch.zeros(2)
    values = {"a": Shard("a"), "b": plain, "c": Shard("c")}
    gathered = _materialize_component(values)

    assert set(gathered) == {"a", "b", "c"}
    # The sharded parameters were gathered; the plain one passed through
    # unchanged, but it still took a slot in the same sequence.
    assert calls == ["a", "c"]
    assert torch.equal(gathered["b"], plain)


def test_materialize_component_gathers_the_same_parameters_on_every_rank():
    """The ranks have to gather the same parameter names.

    One rank can see a parameter as a plain tensor while another sees it as
    a shard. Both have to walk the same parameters in the same order, or
    the collectives do not line up.
    """
    from titaninfra.rl.weights.hf_source import _materialize_component

    class Shard:
        def __init__(self, name):
            self.name = name
            self.shape = (2,)
            self.dtype = torch.float32

        def full_tensor(self):
            return torch.zeros(2)

    # Rank 0 owns "a", so it sees a plain tensor there; rank 1 sees a shard.
    rank0 = {"a": torch.zeros(2), "b": Shard("b")}
    rank1 = {"a": Shard("a"), "b": Shard("b")}

    gathered0 = _materialize_component(rank0)
    gathered1 = _materialize_component(rank1)

    assert list(gathered0) == list(gathered1) == ["a", "b"]
    for name in ("a", "b"):
        assert torch.equal(gathered0[name], gathered1[name])


def test_iter_full_starts_a_fresh_pass_on_each_call():
    state = _train_state_dict()
    source = _make_source(state_dict=state)
    _drain(source)
    _drain(source)
    for name, tensor in state.items():
        if isinstance(tensor, FakeDTensor):
            assert tensor.full_tensor_calls == 2, name


def test_real_pass_shape_divergence_fails_loud_naming_the_key():
    adapter = FakeKimiAdapter()
    adapter.real_pass_hooks["model.norm.weight"] = lambda t: torch.zeros(
        (_HIDDEN + 1,), dtype=t.dtype
    )
    source = _make_source(adapter=adapter)
    _ = source.metadata  # dry-run declares the correct shape
    with pytest.raises(ValueError, match="model.norm.weight"):
        _drain(source)


@pytest.mark.parametrize("wrong_shape", [False, True])
def test_final_cast_must_match_metadata_before_yield(wrong_shape):
    class BrokenCast(torch.Tensor):
        def to(self, dtype):
            return super().to(dtype)[:-1] if wrong_shape else self

    adapter = FakeKimiAdapter()
    adapter.real_pass_hooks["model.norm.weight"] = lambda t: t.as_subclass(BrokenCast)
    source = _make_source(adapter=adapter, collect_ulp_metrics=False)
    with pytest.raises(ValueError, match="model.norm.weight.*after cast"):
        for name, _ in source.iter_full():
            assert name != "model.norm.weight"
    assert source.observed_transfer_dtypes is None


def test_transfer_observation_requires_exhaustion_and_transaction_success():
    source = _make_source(collect_ulp_metrics=False)
    assert source.metadata and source.observed_transfer_dtypes is None
    with source.publish_transaction():
        _drain(source)
        assert source.observed_transfer_dtypes is None
    assert source.observed_transfer_dtypes == frozenset({torch.bfloat16})

    iterator = source.iter_full()
    for _ in source.metadata:
        next(iterator)
    assert source.observed_transfer_dtypes is None
    iterator.close()
    assert source.observed_transfer_dtypes is None

    with pytest.raises(RuntimeError, match="send failed"), source.publish_transaction():
        _drain(source)
        raise RuntimeError("send failed")
    assert source.observed_transfer_dtypes is None
    with source.publish_transaction():
        _drain(source)
        replay = source.iter_full()
        next(replay)
    list(replay)
    assert source.observed_transfer_dtypes is None


@pytest.mark.parametrize("rank", [0, 2])
def test_transfer_observation_only_counts_local_owners(monkeypatch, rank):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", nullcontext)
    source = KimiHFWeightSource(
        state_dict={"tok_embeddings.weight": FakeDTensor(_fill((4, 2)), owners=(0, 1)), "norm.weight": _fill((2,))},
        adapter=FakeKimiAdapter(),
        scope=_SCOPE,
        transfer_dtype=torch.bfloat16,
        expected_hf_keys=("model.embed_tokens.weight", "model.norm.weight"),
        export_input_dtypes={"tok_embeddings.weight": torch.float32, "norm.weight": torch.bfloat16},
    )
    assert {tensor.dtype for tensor in _drain(source).values()} == {torch.bfloat16, torch.float32}
    expected = {torch.bfloat16, torch.float32} if rank == 0 else {torch.bfloat16}
    assert source.observed_transfer_dtypes == expected


@pytest.mark.parametrize("kind", ["empty", "zero_length", "frozen"])
def test_no_transfer_evidence_without_nonempty_owned_payload(kind):
    state, keys = {}, ()
    if kind == "zero_length":
        state, keys = {"norm.weight": torch.empty(0)}, ("model.norm.weight",)
    if kind == "frozen":
        state, keys = {"vision_encoder.patch_embed.weight": _fill((4, 12))}, ("vision_tower.patch_embed.proj.weight",)
    source = _make_source(state_dict=state, expected_hf_keys=keys, collect_ulp_metrics=False)
    if kind == "zero_length":
        # Preserve the BF16 sampler's existing rejection of an empty tensor.
        with pytest.raises(ValueError, match="numel must be positive"):
            _drain(source)
        assert source.observed_transfer_dtypes is None
        source = _make_source(state_dict=state, expected_hf_keys=keys, transfer_dtype=torch.float32)
        assert len(_drain(source)) == 1
    else:
        assert _drain(source) == {}
    assert source.observed_transfer_dtypes is None


def test_real_pass_extra_key_fails_loud_instead_of_desyncing_the_wire():
    adapter = FakeKimiAdapter()
    adapter.real_pass_hooks["model.norm.weight"] = lambda t: {
        "model.norm.weight": t,
        "model.extra.weight": t,
    }
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.extra.weight"):
        _drain(source)


def test_real_pass_missing_key_fails_loud_instead_of_hanging_nccl():
    adapter = FakeKimiAdapter()
    adapter.real_pass_hooks["model.norm.weight"] = _DROP
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.norm.weight"):
        _drain(source)


def test_dry_run_dtype_divergence_fails_loud():
    adapter = FakeKimiAdapter()
    adapter.dry_run_hooks["model.norm.weight"] = lambda t: torch.zeros(
        t.shape, dtype=torch.float32
    )
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.norm.weight"):
        _ = source.metadata


# ---------------------------------------------------------------------------
# Fixed conversion behavior: one-to-many and fused experts
# ---------------------------------------------------------------------------


def test_fused_dense_and_expert_splits_have_fixed_values_and_expert_order():
    source = _make_source()
    full = _drain(source)
    state = _train_state_dict()
    for layer in range(_LAYERS):
        dense = state[f"layers.{layer}.feed_forward.w13.weight"].full_tensor()
        assert torch.equal(
            full[f"model.layers.{layer}.mlp.gate_proj.weight"],
            dense[:_FFN].to(torch.bfloat16),
        )
        assert torch.equal(
            full[f"model.layers.{layer}.mlp.up_proj.weight"],
            dense[_FFN:].to(torch.bfloat16),
        )

        fused = state[f"layers.{layer}.feed_forward.routed_experts.w13_EHD"].full_tensor()
        down = state[f"layers.{layer}.feed_forward.routed_experts.w2_EHD"].full_tensor()
        gate, up = torch.chunk(fused, 2, dim=1)
        expert_names = [
            m.name
            for m in source.metadata
            if f"model.layers.{layer}.mlp.experts." in m.name
        ]
        # The real adapter emits projection-major (all gate_proj ascending,
        # then all up_proj, then all down_proj - see
        # DeepSeekV3StateDictAdapter.to_hf with split_routed_experts), so
        # expert ids are ascending within each projection group, not globally.
        for projection in ("gate_proj", "up_proj", "down_proj"):
            projection_ids = [
                int(name.split(".")[5])
                for name in expert_names
                if f".{projection}." in name
            ]
            assert projection_ids == list(range(_EXPERTS))
        for expert in range(_EXPERTS):
            assert torch.equal(
                full[f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"],
                gate[expert].to(torch.bfloat16),
            )
            assert torch.equal(
                full[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"],
                up[expert].to(torch.bfloat16),
            )
            assert torch.equal(
                full[f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"],
                down[expert].to(torch.bfloat16),
            )


# ---------------------------------------------------------------------------
# Wire mapping: metadata -> NCCLWeightTransferUpdateInfo fields
# ---------------------------------------------------------------------------


def test_metadata_maps_onto_nccl_update_payload_fields():
    """The sender builds NCCLWeightTransferUpdateInfo(names=..., dtype_names=...,
    shapes=...) straight from metadata (nccl_engine.py::send_weights)."""
    source = _make_source()
    meta = source.metadata
    update_info = {
        "names": [m.name for m in meta],
        "dtype_names": [str(m.dtype).split(".")[-1] for m in meta],
        "shapes": [list(m.shape) for m in meta],
    }
    assert len(update_info["names"]) == len(meta)
    assert len(meta) == len(_expected_hf_keys()) - len(source.frozen_keys)
    assert update_info["dtype_names"] == ["bfloat16"] * len(meta)
    assert all(isinstance(shape, list) for shape in update_info["shapes"])


# ---------------------------------------------------------------------------
# ULP publish monitoring: bounded sampling on the existing publish path
# ---------------------------------------------------------------------------


def _trainable_names(source: KimiHFWeightSource) -> list[str]:
    return [meta.name for meta in source.metadata]


def test_first_publish_is_baseline_only_and_consume_is_one_shot():
    """One full iter_full pass == one publish: the first pass only establishes
    the sampled baseline (lag present, every delta field None with a reason)."""
    source = _make_source()
    drained = _drain(source)

    metrics = source.consume_last_ulp_metrics()
    assert metrics is not None
    assert metrics["version"] == 1
    assert metrics["sample_size"] == 1024
    assert metrics["num_tensors"] == len(drained)
    assert metrics["total_sampled_elements"] == sum(t.numel() for t in drained.values())
    assert metrics["delta"]["reason"] == "first_publish_baseline"
    assert metrics["delta"]["capture_ratio"] is None
    assert metrics["lag"]["reason"] is None
    # served = RN(master): the lag is exactly the cast quantization error.
    assert 0.0 <= metrics["lag"]["ulp_mean"] <= 0.5
    assert metrics["lag"]["ulp_max"] <= 0.5

    by_name = {t["key"]: t for t in metrics["tensors"]}
    assert set(by_name) == set(drained)
    for name, tensor in drained.items():
        record = by_name[name]
        assert record["numel"] == tensor.numel()
        assert record["sample_size"] == tensor.numel()  # tiny tensors: full coverage
        assert record["sampled"] is False
        assert record["delta"]["reason"] == "first_publish_baseline"
        assert record["delta"]["capture_ratio"] is None
        assert record["lag"]["reason"] is None
        assert 0.0 <= record["lag"]["ulp_mean"] <= 0.5
    json.dumps(metrics)  # the whole manifest must be JSON-safe

    assert source.consume_last_ulp_metrics() is None  # consume is one-shot


def test_ulp_metrics_track_across_two_publishes():
    """The background production symptom, reproduced on the fake model: every
    fp32 master element moves, but only a small bf16 fraction crosses a
    rounding boundary - stuck_fraction is the gap."""
    state = _train_state_dict()
    source = _make_source(state_dict=state)
    _drain(source)
    assert source.consume_last_ulp_metrics() is not None

    master = state["norm.weight"]
    assert not isinstance(master, FakeDTensor)
    # All elements move in fp32; moves below half the local bf16 ULP stick.
    # In-place: the source holds this tensor object in its state-dict copy.
    master.add_(1e-4)
    master[0] += 0.5  # one element crosses far over the boundary

    _drain(source)
    metrics = source.consume_last_ulp_metrics()

    assert metrics is not None
    assert metrics["version"] == 2
    record = next(t for t in metrics["tensors"] if t["key"] == "model.norm.weight")
    assert record["delta"]["reason"] is None
    assert record["delta"]["fractions"]["master_changed_fraction"] == 1.0
    served_changed = record["delta"]["fractions"]["served_changed_fraction"]
    assert 0.0 < served_changed < 1.0
    assert record["delta"]["fractions"]["stuck_fraction"] == pytest.approx(
        1.0 - served_changed
    )
    assert record["delta"]["capture_ratio"] is not None
    assert 0.0 < record["delta"]["capture_ratio"] < 1.0
    assert record["delta"]["fractions"]["sub_half_ulp_fraction"] > 0.0
    assert record["delta"]["master_delta_over_ulp"]["max"] > 0.0
    json.dumps(metrics)


@pytest.mark.parametrize("collect", [False, True])
def test_ulp_monitoring_never_adds_gathers_or_changes_the_wire(collect):
    """Monitoring samples the already-converted per-tensor tensors on the
    existing publish path: gather counts, key order, shapes and dtypes are
    untouched."""
    state = _train_state_dict()
    source = _make_source(state_dict=state, collect_ulp_metrics=collect)
    drained = _drain(source)
    assert (source.consume_last_ulp_metrics() is not None) is collect
    assert (source._ulp._prev is not None) is collect
    for name, tensor in state.items():
        if isinstance(tensor, FakeDTensor):
            assert tensor.full_tensor_calls == 1, name
    for name, tensor in drained.items():
        assert tensor.dtype == torch.bfloat16
        assert not isinstance(tensor, FakeDTensor)
    expected = _drain(_make_source())
    assert set(drained) == set(expected)
    for name, tensor in drained.items():
        assert torch.equal(tensor, expected[name]), name


def test_ulp_monitor_retains_only_bounded_samples_between_publishes():
    """Never the full previous weights: only ulp_sample_size master fp32 +
    served bf16 elements per exported tensor."""
    sample_size = 8
    state = _train_state_dict()
    source = _make_source(state_dict=state, ulp_sample_size=sample_size)
    trainable = _trainable_names(source)
    _drain(source)
    source.consume_last_ulp_metrics()

    prev = source._ulp._prev  # white-box: bounded retention contract
    assert prev is not None
    assert set(prev) == set(trainable)
    meta_by_name = {meta.name: meta for meta in source.metadata}
    above_budget = 0
    for name, sample in prev.items():
        full_numel = 1
        for dim in meta_by_name[name].shape:
            full_numel *= dim
        assert sample.sample_size == min(full_numel, sample_size)
        assert sample.master.numel() == sample.sample_size
        assert sample.served.numel() == sample.sample_size
        assert sample.master.dtype == torch.float32
        assert sample.served.dtype == torch.bfloat16
        above_budget += int(full_numel > sample_size)
    assert above_budget > 0, "fake model must include tensors above the sampling budget"
    # Second publish works off the same bounded baseline.
    _drain(source)
    metrics = source.consume_last_ulp_metrics()
    assert metrics is not None
    assert metrics["version"] == 2


def test_ulp_sampling_is_deterministic_across_equivalent_sources():
    state_one = _train_state_dict()
    state_two = _train_state_dict()
    source_one = _make_source(state_dict=state_one, ulp_sample_size=16)
    source_two = _make_source(state_dict=state_two, ulp_sample_size=16)

    _drain(source_one)
    _drain(source_two)
    prev_one = source_one._ulp._prev
    prev_two = source_two._ulp._prev
    assert prev_one is not None and prev_two is not None
    for name in prev_one:
        assert torch.equal(prev_one[name].master, prev_two[name].master), name
        assert torch.equal(prev_one[name].served, prev_two[name].served), name

    # Identical in-place mutations produce identical metrics manifests (the
    # sources hold these tensor objects in their state-dict copies).
    for state in (state_one, state_two):
        master = state["norm.weight"]
        assert not isinstance(master, FakeDTensor)
        master.add_(1e-4)
    _drain(source_one)
    _drain(source_two)
    metrics_one = source_one.consume_last_ulp_metrics()
    metrics_two = source_two.consume_last_ulp_metrics()
    assert metrics_one == metrics_two


def test_ulp_metrics_missing_after_failed_pass():
    """A publish that fails mid-pass never becomes a baseline and produces no
    metrics; the wire failure semantics are unchanged."""
    adapter = FakeKimiAdapter()
    adapter.real_pass_hooks["model.norm.weight"] = _DROP
    source = _make_source(adapter=adapter)
    with pytest.raises(ValueError, match="model.norm.weight"):
        _drain(source)
    assert source.consume_last_ulp_metrics() is None

    adapter.real_pass_hooks.clear()
    _drain(source)
    metrics = source.consume_last_ulp_metrics()
    assert metrics is not None
    assert metrics["version"] == 1
    assert metrics["delta"]["reason"] == "first_publish_baseline"


def test_non_finite_exported_tensor_fails_publish_loud_before_yield():
    """Corrupt master weights (inf/nan in the sample) abort the publish at the
    offending tensor: it is never yielded, nothing after it is sent, and the
    pass leaves no metrics. The check is on the bounded sample, not the full
    tensor."""
    state = _train_state_dict()
    source = _make_source(state_dict=state)
    master = state["norm.weight"]
    assert not isinstance(master, FakeDTensor)
    master[3] = float("nan")

    iterator = source.iter_full()
    yielded: list[str] = []
    with pytest.raises(ValueError, match="model.norm.weight"):
        for name, _tensor in iterator:
            yielded.append(name)
    assert "model.norm.weight" not in yielded
    assert source.consume_last_ulp_metrics() is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), torch.finfo(torch.float32).max])
@pytest.mark.parametrize("collect", [False, True])
def test_nonfinite_tail_aborts_before_component_yield(bad, collect):
    adapter = FakeKimiAdapter()
    source = _make_source(adapter=adapter, collect_ulp_metrics=collect)
    names = [m.name for m in source.metadata if m.name.startswith("model.layers.0.")]
    assert len(names) > 1
    adapter.real_pass_hooks[names[-1]] = lambda t: torch.full_like(t, bad)
    yielded = []
    with pytest.raises(ValueError, match=names[-1]):
        for name, _ in source.iter_full():
            yielded.append(name)
    assert set(names).isdisjoint(yielded)
    assert source._ulp._current is None
    assert source.consume_last_ulp_metrics() is None


def test_replay_validates_wire_and_rolls_back_failed_publish():
    state = _train_state_dict()
    adapter = FakeKimiAdapter()
    source = _make_source(state_dict=state, adapter=adapter)
    _drain(source)
    source.consume_last_ulp_metrics()
    state["norm.weight"].add_(1.0)
    with pytest.raises(ValueError, match="model.norm.weight"):
        with source.publish_transaction():
            _drain(source)
            adapter.real_pass_hooks["model.norm.weight"] = lambda t: t[:-1]
            _drain(source)
    assert source.observed_transfer_dtypes is None
    assert source.consume_last_ulp_metrics() is None
    adapter.real_pass_hooks.clear()
    with source.publish_transaction():
        _drain(source)
        _drain(source)
    assert source.observed_transfer_dtypes == {torch.bfloat16}
    assert state["tok_embeddings.weight"].full_tensor_calls == 5
    metrics = source.consume_last_ulp_metrics()
    assert metrics["version"] == 2
    assert metrics["delta"]["counts"]["master_changed"] == _HIDDEN


def test_sampling_failure_fails_publish_loud(monkeypatch):
    """A monitoring/sampling failure is loud, not a silent skip: the pass
    aborts before the yield and no metrics are produced."""

    def _broken(self, *args, **kwargs):
        raise RuntimeError("injected sampler failure")

    monkeypatch.setattr(
        "titaninfra.rl.weights.ulp.UlpPublishMonitor._indices_for", _broken
    )
    source = _make_source()
    with pytest.raises(ValueError, match="injected sampler failure"):
        _drain(source)
    assert source.consume_last_ulp_metrics() is None


def test_ulp_metrics_skip_frozen_tensors_and_use_sampled_flag():
    """Only exported (trainable) tensors are monitored; tensors larger than
    the budget carry sampled=True and never claim full-tensor precision."""
    sample_size = 8
    source = _make_source(ulp_sample_size=sample_size)
    drained = _drain(source)
    metrics = source.consume_last_ulp_metrics()
    assert metrics is not None
    assert metrics["sample_size"] == sample_size
    assert metrics["num_tensors"] == len(drained)
    sampled = 0
    for record in metrics["tensors"]:
        assert record["sample_size"] == min(record["numel"], sample_size)
        assert record["sampled"] == (record["numel"] > sample_size)
        assert not record["key"].startswith(("vision_tower.", "mm_projector."))
        sampled += int(record["sampled"])
    assert sampled > 0, "fake model must include tensors above the sampling budget"
    assert metrics["sampled_tensors"] == sampled
    assert metrics["full_coverage_tensors"] == metrics["num_tensors"] - sampled


# ---------------------------------------------------------------------------
# Reserved remote acceptance: real Kimi-VL-A3B parity (never runs on CPU)
# ---------------------------------------------------------------------------

REMOTE_PARITY_CASE_ID = "P0-WEIGHT-SOURCE-PARITY"


@pytest.mark.skip(
    reason=(
        f"{REMOTE_PARITY_CASE_ID} is reserved for the real dev node "
        "(4-GPU dev node, 2 trainer ranks EP=2+FSDP, native vLLM 0.35.0 on GPU0). "
        "The CPU suite must not pretend to verify the real 16B model."
    )
)
def test_real_kimi_hf_weight_source_parity_remote_case():
    """Remote-only acceptance reservation for KimiHFWeightSource.

    Preconditions (real GPU dev node, run by the external smoke harness in a
    later round): torchrun 2 trainer ranks building the upstream ``kimi_k2_7/Kimi-VL-A3B``
    spec (EP=2, dp_shard=-1), a real native-vLLM 0.35.0 server holding
    ``moonshotai/Kimi-VL-A3B-Instruct`` at the recipe-pinned revision, and the
    HF checkpoint available on disk.

    Assertions, per-tensor against the original HF checkpoint of the same
    revision (design doc P0-WEIGHT / P0-LAYOUT):
    * metadata names/shapes/dtypes equal the checkpoint index (minus
      ``rotary_emb.inv_freq``), with wire dtype = transfer dtype;
    * every trainable LM tensor from iter_full() equals the HF tensor,
      covering MoE gate/up/down, MLA projections, norms, embed and lm_head;
    * vision_tower.* / multi_modal_projector.* are reported frozen, exported
      count matches the LM scope, and the engine receipt lists them as
      ``frozen`` - never as ``sent``;
    * vLLM installs the exported set via the official nccl transfer and the
      /weight_checker compare plus a fixed-prompt logprob probe confirm the
      weights actually switched.
    """
    raise AssertionError("reserved remote case must be implemented and run on the node")


def test_channel_plan_records_input_placements_and_order_without_gather():
    state = _train_state_dict()
    token = state["tok_embeddings.weight"]
    token.placements = ("Shard(0)",)
    source = _make_source(state_dict=state)
    evidence = source.collective_plan
    assert "Shard(0)" in repr(evidence)
    assert "tok_embeddings.weight" in repr(evidence)
    assert "vision_encoder.patch_embed.weight" not in repr(evidence)
    assert token.full_tensor_calls == 0


def test_channel_plan_rejects_nonzero_owner_hidden_within_component():
    state = _train_state_dict()
    state["layers.0.feed_forward.routed_experts.w2_EHD"].owners = (1, 0)
    with pytest.raises(ValueError, match="owners"):
        _ = _make_source(state_dict=state).metadata


def test_channel_plan_replicated_sharded_mesh_keeps_global_order():
    from types import SimpleNamespace

    state = _train_state_dict()
    for value in state.values():
        if isinstance(value, FakeDTensor):
            del value.owners
            value.placements = ("Replicate()", "Shard(0)")
            value.device_mesh = SimpleNamespace(mesh=torch.tensor([[0, 1], [2, 3]]))
    source = _make_source(state_dict=state)
    assert {m.owners for m in source.metadata} == {None, (0, 1, 2, 3)}
    assert "Replicate()" in repr(source.collective_plan)
    assert [name for name, _ in source.iter_full()] == [m.name for m in source.metadata]
    for value in state.values():
        if isinstance(value, FakeDTensor):
            assert value.full_tensor_calls == 1


@pytest.mark.parametrize("match_cold", [False, True])
def test_inkling_wire_fp32_query_and_bias_match_cold_export_only_when_requested(match_cold):
    from torchtitan.components.checkpointer import export_state_dict

    from titaninfra.models import load_model_spec
    from titaninfra.rl.weights.inkling import ServingAdapter

    config = load_model_spec("inkling2_loop", "debugmodel")
    with torch.device("meta"):
        model = config.build()
    originals = model.state_dict()
    train_keys = ("layers.1.attn_query", "layers.1.feed_forward.expert_bias_E", "norm.weight")
    state = {key: torch.full(originals[key].shape, 1.001, dtype=torch.float32) for key in train_keys}
    adapter = ServingAdapter(model.state_dict_adapter_cls(config, None))
    cold = export_state_dict(state, dtype=torch.bfloat16, model_parts=[model])
    cold["layers.1.feed_forward.expert_bias_E"] = state["layers.1.feed_forward.expert_bias_E"]
    cold_wire = adapter.to_hf(cold)
    query = "model.llm.attn_res.attn_queries.0"
    bias = "model.llm.layers.1.mlp.gate.bias"
    norm = "model.llm.norm.weight"
    assert {key: value.dtype for key, value in cold_wire.items()} == {
        query: torch.float32,
        bias: torch.float32,
        norm: torch.bfloat16,
    }
    dtype_plan = hf_export_input_dtypes(state, [model], torch.bfloat16) if match_cold else None
    source = KimiHFWeightSource(
        state_dict=state,
        adapter=adapter,
        transfer_dtype=torch.bfloat16,
        scope=ExportScope(trainable_prefixes=("model.llm.",), frozen_prefixes=("model.vision_tower.",), revision="test"),
        expected_hf_keys=tuple(cold_wire),
        export_input_dtypes=dtype_plan,
    )
    live = dict(source.iter_full())
    assert {item.name: item.dtype for item in source.metadata} == {key: value.dtype for key, value in live.items()}
    for key in (query, bias, norm):
        expected = cold_wire[key] if match_cold else cold_wire[key].bfloat16()
        torch.testing.assert_close(live[key], expected, atol=0, rtol=0)
    assert torch.equal(live[query].float(), cold_wire[query]) is match_cold


def test_mixed_export_dtype_plan_requires_complete_source_coverage():
    with pytest.raises(ValueError, match="must cover every source key"):
        KimiHFWeightSource(
            state_dict=_train_state_dict(),
            adapter=FakeKimiAdapter(),
            transfer_dtype=torch.bfloat16,
            scope=_SCOPE,
            expected_hf_keys=_expected_hf_keys(),
            export_input_dtypes={"norm.weight": torch.float32},
        )
