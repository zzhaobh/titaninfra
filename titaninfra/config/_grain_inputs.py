"""Offline stream identities shared by Grain admission and worker binding."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from titaninfra.data.message_family import THINKING_2506

from ._inkling2 import MODEL_FLAVORS, _Shape

if TYPE_CHECKING:
    from collections.abc import Sequence

    from titaninfra.checkpointing.grain import Selection

    from ._decoder import DistMuonLayout
    from .data import ResolutionPolicy, StreamConfig
    from .model import ModelConfig
    from .train import TrainConfig


class GrainInputs(NamedTuple):
    """A tokenizer identity and its optional native image adapter."""

    family: str
    vision: Literal["loop", "kimi_vl", "qwen3_5"] | None = None
    loop_shape: _Shape | None = None

    def supports_matrices(self, layout: DistMuonLayout) -> bool:
        """Grain must bind the corresponding encoder, stream and frozen parameter scopes."""
        if layout == "v4_hybrid":
            return self.vision is None and self.family == "deepseek_v4"
        if layout in ("matrix", "qkv", "mla_kda"):
            return self.vision is None
        if layout == "loop":
            return self.vision == "loop" and self.loop_shape is not None
        return layout == "kimi_vl" and self.vision == "kimi_vl"

    def validate(self, stream: StreamConfig, *, native_local: bool = False) -> None:
        # The generic reader fills omitted identities. Loop training has
        # always required both explicit identities before opening the source.
        if native_local:
            local = bool(stream.local) and stream.remote is None
            if self.vision == "loop" and not (local and stream.family == stream.tokenizer_name == self.family):
                raise ValueError(
                    "unsupported Inkling-2-Mini Grain stream, expected local native sources "
                    "with explicit family and tokenizer_name='inkling2_loop'"
                )
            if not local:
                raise ValueError(f"Grain requires local native sources for {self.family}")
        thinking = self.vision == "kimi_vl" and stream.family == THINKING_2506
        if stream.family not in (None, self.family) and not thinking:
            raise ValueError(f"Grain family must match {self.family}")
        if stream.tokenizer_name not in (None, self.family):
            raise ValueError(f"Grain tokenizer_name must match {self.family}")
        if stream.resolution_policy is not None and self.vision is None:
            raise ValueError("Grain requires text-only assets")

    def bind(self, stream: StreamConfig) -> StreamConfig:
        """Preserve a Thinking message family while filling in its actual tokenizer."""
        self.validate(stream)
        return stream.model_copy(update={"tokenizer_name": self.family, "family": stream.family or self.family})

    def validate_assets(self, spec, tokenizer, *, path: Path, label_vocab_size: int) -> None:
        """Check the alternate text adapter against both matrices before opening records."""
        from titaninfra.data.sft.alignment_check import validate_hf_alignment
        from titaninfra.data.sft.dispatch import tokenize_sample
        from titaninfra.data.sft.encoders import get_encoder
        from titaninfra.data.sft.encoders.qwen3 import Qwen3Encoder, special_id

        encoder = get_encoder(self.family, tokenizer)
        if (
            self.vision is not None or getattr(spec, "vision_encoder", None) is not None
            or getattr(spec, "mtp_layers", None) or getattr(spec, "num_mtp_layers", 0)
            or (path / "vocab_override.json").exists()
            or type(encoder) is not Qwen3Encoder
        ):
            raise ValueError("Alternate Grain inputs require the native text encoder without vocabulary overrides")
        # A transform can resize either matrix independently of spec.vocab_size.
        rows = getattr(getattr(spec, "tok_embeddings", None), "num_embeddings", None)
        outputs = getattr(getattr(spec, "lm_head", None), "out_features", None)
        if type(rows) is not int or type(outputs) is not int or outputs != label_vocab_size:
            raise ValueError("Alternate Grain inputs require explicit embedding and matching LM head dimensions")
        vocab = tokenizer.get_vocab()
        capacity = min(rows, outputs)
        if not vocab or any(type(i) is not int or not 0 <= i < capacity for i in vocab.values()):
            raise ValueError("Alternate tokenizer IDs must fit both the input embeddings and output vocabulary")
        # ChatML variants share stop IDs. Check the actual role and thinking
        # delimiters and compare a full turn to the local HF template as well.
        stops = encoder.stop_policy().stop_token_ids
        markers = ("<|im_start|>", "<think>", "</think>")
        ids = stops + tuple(special_id(tokenizer, marker) for marker in markers)
        if (
            not tokenizer.chat_template or tokenizer.bos_token_id is not None
            or stops != (tokenizer.eos_token_id, tokenizer.pad_token_id)
            or len(set(ids)) != len(ids)
            or ids != tuple(vocab.get(key) for key in ("<|im_end|>", "<|endoftext|>", *markers))
        ):
            raise ValueError("Alternate Grain inputs require matching special tokens and a chat template")
        # Empty and non-empty reasoning exercise different template branches.
        blocks = [{"type": "thinking", "text": "a greeting"}, {"type": "text", "text": "hi"}]
        for reply in ({"content": "hi"}, {"blocks": blocks}):
            messages = [{"role": "user", "content": "hello"}, {"role": "assistant", **reply}]
            sample = tokenize_sample({"messages": messages}, tokenizer, self.family)
            try:
                validate_hf_alignment(messages, sample.input_ids, tokenizer)
            except AssertionError as exc:
                raise ValueError("Alternate tokenizer chat template disagrees with the native encoder") from exc

    def native_resolution(self) -> ResolutionPolicy:
        from .data import ResolutionPolicy

        if self.vision == "loop":
            return ResolutionPolicy(min_pixels=1, max_pixels=4096**2)
        if self.vision == "kimi_vl":
            return ResolutionPolicy()
        raise ValueError("Grain requires a native image adapter")


def grain_inputs(model: ModelConfig) -> GrainInputs:
    """Select the input adapter independently of optimizer and training eligibility."""
    name = getattr(model, "name", "")
    family = getattr(model, "family", name.partition("/")[0])
    if name == "kimi_k2_7/Kimi-VL-A3B":
        return GrainInputs("kimi_vl", "kimi_vl")
    if family == "inkling2_loop":
        return GrainInputs(family, "loop", MODEL_FLAVORS["Mini"] if name == "inkling2_loop/Mini" else None)
    if family == "qwen3_5":
        from ._execution import declares_multimodal_encoder

        if declares_multimodal_encoder(model):
            return GrainInputs(family, family)
    return GrainInputs(family)


def _alternate_text_inputs(
    model: ModelConfig, train: TrainConfig, streams: Sequence[StreamConfig], *, path: str | Path | None = None,
) -> GrainInputs:
    """Only the verified text decoder passes a checkpoint selection to the alternate adapter."""
    from titaninfra.data.sft.encoders.qwen3 import Qwen3Encoder

    from ._decoder import grain_expert_layout
    from ._execution import validate_grain_aux

    # The parallel dense/routed adapter verifies its own router and does
    # not run the per-document balance loss. Both need the same asset proof.
    layout = grain_expert_layout(model)
    if layout is None or layout.adapter != "parallel_moe":
        validate_grain_aux(model, train)
    if (
        not train.tokenizer_path or train.initial_load_path or train.initial_load_in_hf or train.last_save_in_hf
        or (path is not None and Path(train.tokenizer_path).resolve() != Path(path).resolve())
    ):
        raise ValueError("Alternate Grain inputs require an explicit tokenizer_path for scratch training only")
    name = streams[0].tokenizer_name
    if not name or any(s.tokenizer_name != name for s in streams):
        raise ValueError("Alternate Grain inputs require one explicit tokenizer_name for every stream")
    if name != Qwen3Encoder.name:
        raise ValueError("Alternate Grain inputs require the verified Qwen3 text encoder")
    inputs = GrainInputs(name)
    for stream in streams:
        inputs.validate(stream, native_local=True)
    return inputs


def validate_grain_inputs(
    model: ModelConfig, train: TrainConfig, streams: Sequence[StreamConfig] | None = None
) -> GrainInputs:
    """Check one tokenizer contract across known training and validation streams."""
    native = grain_inputs(model)
    groups = (*(streams or ()), *(train.val_streams or ()))
    if not native.vision and any(s.tokenizer_name not in (None, native.family) for s in groups):
        from ._decoder import grain_expert_layout
        from ._execution import supports_grain_aux

        layout = grain_expert_layout(model)
        if supports_grain_aux(model) or (layout is not None and layout.adapter == "parallel_moe"):
            _alternate_text_inputs(model, train, groups)
            return native
    for stream in groups:
        native.validate(stream)
    return native


def resolve_text_inputs(
    model: ModelConfig,
    train: TrainConfig,
    streams: Sequence[StreamConfig],
    *,
    path: str | Path,
    source: Selection | None = None,
    saved_streams: Sequence[str] | None = None,
    legacy: bool = False,
) -> GrainInputs:
    """Bind one explicit text tokenizer for scratch training or its own full Grain cursor.

    Only the verified decoder path passes its selected checkpoint. Other
    paths retain the original strict model and stream identity checks.
    """
    native = grain_inputs(model)
    if source is None or native.vision:
        return native
    groups = (*streams, *(train.val_streams or ()))
    if all(s.tokenizer_name in (None, native.family) for s in groups):
        return native
    if not streams or source.hf or source.model_only or legacy:
        raise ValueError("Alternate Grain inputs require an explicit tokenizer_path for scratch training only")
    inputs = _alternate_text_inputs(model, train, groups, path=path)
    if source.path is None:
        if (
            source.info is not None or source.data is not None or source.receipt is not None
            or saved_streams is not None or train.resume_from
        ):
            raise ValueError("Alternate Grain inputs cannot attach a cursor to a fresh model")
    else:
        from ._grain_schedule import text_input_binding

        schedule = (source.info or {}).get("schedule")
        if not (
            source.receipt and source.info and type(source.info.get("step")) is int and source.info["step"] > 0
            and source.data and saved_streams and source.data.get("streams") == saved_streams
            and len(saved_streams) == len(streams)
            and isinstance(schedule, dict) and schedule.get("text_input") == text_input_binding(model, inputs.family)
        ):
            raise ValueError("Alternate Grain inputs require the original full Grain checkpoint and stream identities")

    # The loader verifies each saved identity against the current assets,
    # source and encoding options. Never rewrite the model's own family.
    return inputs
