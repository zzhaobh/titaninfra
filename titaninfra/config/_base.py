"""Validation shared by TitanInfra configuration models."""

from collections.abc import Mapping
from types import UnionType
from typing import Any, Self, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, ValidationError, ValidationInfo
from pydantic_core import core_schema


def _reject_boolean_number(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{info.field_name} requires a number, got boolean {value!r}")
    return value


class ConfigModel(BaseModel):
    """Keep explicit inputs distinct from resolved defaults when editing a recipe."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        validate_assignment=True,
    )

    @classmethod
    def __get_pydantic_core_schema__(cls, source: type, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        """Guard numeric inputs without attaching a before validator to union tags."""
        schema = handler(source)
        # Model-level validators may surround the model or its fields.
        fields = handler.resolve_ref_schema(schema)
        while fields["type"] in {"model", "function-after", "function-before", "function-wrap"}:
            fields = fields["schema"]
        if fields["type"] != "model-fields":
            raise TypeError(f"Expected fields for {cls.__name__}, got {fields['type']}")
        for name, field in fields["fields"].items():
            annotation = cls.model_fields[name].annotation
            types = get_args(annotation) if get_origin(annotation) in (UnionType, Union) else (annotation,)
            if bool in types or (int not in types and float not in types):
                continue
            # Keep default factories on the outside so their output follows
            # the same validation path as positional aliases and direct input.
            node = field["schema"] if field["schema"]["type"] == "default" else field
            inner = node["schema"]
            if inner["type"] == "function-before" and inner["function"]["function"] is _reject_boolean_number:
                continue
            node["schema"] = core_schema.with_info_before_validator_function(_reject_boolean_number, inner)
        return schema

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in self.model_fields_set}
        # Appending to a default list or editing a default dictionary does not
        # affect model_fields_set. Revalidate these inputs on the next edit
        # without promoting unrelated scalar defaults to explicit choices.
        for name, field in type(self).model_fields.items():
            if name not in values and field.default_factory in (list, dict, set):
                items = getattr(self, name)
                if items:
                    values[name] = items
        for name, value in update.items():
            current = self.__dict__.get(name)
            if isinstance(current, ConfigModel) and isinstance(value, dict):
                field = type(self).model_fields[name]
                tag = field.discriminator
                # A tagged union changes branch only on an explicit new tag.
                # Replacing the branch must not inherit the previous model's fields.
                if isinstance(tag, str) and tag in value and value[tag] != getattr(current, tag):
                    values[name] = value
                    continue
                try:
                    value = current.model_copy(update=value)
                except ValidationError as exc:
                    # A complete replacement can select another union member
                    # (e.g. a different RL objective). Let the owning field's
                    # Pydantic schema check it without merging the old fields.
                    options = get_args(field.annotation)
                    if not isinstance(tag, str) and any(
                        isinstance(option, type) and issubclass(option, ConfigModel) and option is not type(current)
                        for option in options
                    ) and any(
                        len(item["loc"]) == 1 and item["type"] in {"extra_forbidden", "literal_error"}
                        for item in exc.errors()
                    ):
                        values[name] = value
                        continue
                    # Keep the same location prefix a nested constructor would report.
                    errors = [dict(item, loc=(name, *item["loc"])) for item in exc.errors(include_url=False)]
                    raise ValidationError.from_exception_data(type(self).__name__, errors) from exc
            values[name] = value
        return values

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        if not update:
            return super().model_copy(deep=deep)
        validated = type(self).model_validate(self._updated_fields(update))
        return validated.model_copy(deep=True) if deep else validated

    def __setattr__(self, name: str, value: Any) -> None:
        cls = type(self)
        field = cls.model_fields.get(name)
        if field is None or field.frozen or cls.model_config.get("frozen"):
            super().__setattr__(name, value)
            return
        # A failing after-validator can leave Pydantic's in-place assignment
        # partially applied. Commit both values and provenance only on success.
        validated = self.model_copy(update={name: value})
        object.__setattr__(self, "__dict__", validated.__dict__)
        object.__setattr__(self, "__pydantic_fields_set__", validated.model_fields_set)
