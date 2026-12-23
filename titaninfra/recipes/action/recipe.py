"""Opt in to action post-training by preparing a separate HF model directory."""

from dataclasses import dataclass, field
from pathlib import Path

from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.recipes.action.assets import read_override
from titaninfra.recipes.action.protocol import PROTOCOLS


@dataclass(frozen=True)
class ActionRecipe:
    family: str
    reserved_ids: dict[str, int] = field(default_factory=dict)
    extra_tokens: tuple[str, ...] = ()
    message_mask: MessageMaskConfig = field(default_factory=lambda: MessageMaskConfig(supervise_only=["action"]))

    def __post_init__(self):
        if self.family not in PROTOCOLS:
            raise ValueError(f"unsupported action recipe family: {self.family}")
        if self.message_mask.supervise_only is not None and "action" not in self.message_mask.supervise_only:
            raise ValueError("action recipe cannot exclude action supervision")

    def prepare(self, source, output):
        """Run once outside the distributed job. Existing recipes and source assets are immutable."""
        from .vocabulary import prepare_vocab_override

        folder = prepare_vocab_override(
            source, output, family=self.family, reserved_ids=self.reserved_ids, extra_tokens=self.extra_tokens
        )
        return self.attach(folder)

    def attach(self, path):
        """Open an already prepared model on a worker without mutating the tokenizer."""
        from .portable import encoder_hashes

        plan = read_override(path, self.family)
        if plan and not (Path(path) / "encoding").is_dir():
            raise ValueError("prepared action model is missing its portable encoder")
        expected = (*PROTOCOLS[self.family].special_tokens, *self.extra_tokens)
        if (
            not plan
            or not plan["action"]
            or tuple(plan["ids"]) != expected
            or {name: plan["ids"][name] for name in plan["replaced"]} != self.reserved_ids
            or plan["encoder"] != encoder_hashes(self.family)
        ):
            raise ValueError("the model vocabulary does not match the selected action recipe")
        return PreparedActionModel(Path(path).resolve(), self)


@dataclass(frozen=True)
class PreparedActionModel:
    path: Path
    recipe: ActionRecipe

    @property
    def train_options(self):
        """Pass to TrainConfig for a fresh SFT start. Resume uses the committed checkpoint."""
        return dict(tokenizer_path=str(self.path), initial_load_path=str(self.path), initial_load_in_hf=True)

    @property
    def stream_options(self):
        return dict(
            data_type="messages",
            family=self.recipe.family,
            tokenizer_name=self.recipe.family,
            pack_strategy="full_sample",
            message_mask=self.recipe.message_mask.model_copy(deep=True),
        )

    @property
    def rollout_options(self):
        return dict(message_mask=self.recipe.message_mask.model_copy(deep=True))

    def message_center(self, **kwargs):
        from titaninfra.message_center import MessageCenter

        return MessageCenter.from_pretrained(self.path, family=self.recipe.family, **kwargs)

    def export(self, checkpoint, output, *, model_name, export_dtype="bfloat16"):
        """Export a matching training checkpoint as a standalone HF safetensors directory."""
        from titaninfra.convert import to_hf

        if model_name.split("/", 1)[0] != self.recipe.family:
            raise ValueError("export model family differs from the selected recipe")
        return to_hf(str(checkpoint), str(output), model_name, hf_assets_path=str(self.path), export_dtype=export_dtype)
