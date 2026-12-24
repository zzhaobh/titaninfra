"""Cross-domain contracts for recipe construction and edits."""

import math

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from tests.conftest import make_test_train_config
from titaninfra import config
from titaninfra.config._base import ConfigModel


class _Window(ConfigModel):
    lower: int = Field(default=1, ge=1)
    upper: int = Field(default=3, ge=1)
    weight: float | None = None

    @model_validator(mode="after")
    def _check_order(self):
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        return self


class _Recipe(ConfigModel):
    window: _Window = Field(default_factory=_Window)
    limit: int = 6
    enabled: bool = True

    @model_validator(mode="after")
    def _check_capacity(self):
        if self.window.upper > self.limit:
            raise ValueError("window.upper must not exceed limit")
        return self


def test_all_public_models_apply_common_validation():
    for name in config.__all__:
        model = getattr(config, name)
        if isinstance(model, type) and issubclass(model, BaseModel):
            assert issubclass(model, ConfigModel), name
            for key in ("extra", "validate_default", "validate_assignment", "allow_inf_nan"):
                assert model.model_config[key] == ConfigModel.model_config[key], (name, key)


def test_discriminator_stays_literal_and_numeric_errors_keep_their_locations():
    from typing import Annotated, Literal

    class _Small(ConfigModel):
        kind: Literal["small"]
        width: int
        ratio: float | None = None

    class _Large(ConfigModel):
        kind: Literal["large"]
        enabled: bool

    adapter = TypeAdapter(Annotated[_Small | _Large, Field(discriminator="kind")])
    assert adapter.json_schema()["discriminator"]["propertyName"] == "kind"
    assert adapter.validate_python({"kind": "large", "enabled": True}).enabled is True
    with pytest.raises(ValidationError) as caught:
        adapter.validate_json('{"kind":"small","width":true,"ratio":false}')
    assert [e["loc"] for e in caught.value.errors()] == [("small", "width"), ("small", "ratio")]


def test_numeric_defaults_factories_and_aliases_keep_native_field_locations():
    from pydantic import AliasChoices, AliasPath

    class _Inputs(ConfigModel):
        rows: int = True
        ratio: float | None = Field(default_factory=lambda: False)
        width: int = Field(validation_alias=AliasChoices("width", AliasPath("legacy", 0)))
        height: int = Field(ge=1)
        enabled: bool | int

    with pytest.raises(ValidationError) as caught:
        _Inputs.model_validate({"enabled": True, "height": 0, "legacy": [False]})
    assert [item["loc"] for item in caught.value.errors()] == [("rows",), ("ratio",), ("legacy", 0), ("height",)]
    valid = _Inputs.model_validate({"enabled": True, "height": 1, "legacy": [2], "rows": 3, "ratio": None})
    assert valid.width == 2 and valid.enabled is True


def test_replacing_gpu_placement_reports_errors_on_the_requested_variant():
    class _Pair(ConfigModel):
        resources: config.ColocatedGPUConfig | config.DisjointGPUConfig = Field(discriminator="placement")

    original = _Pair(resources=config.ColocatedGPUConfig())
    invalid = {"resources": {"placement": "disjoint", "generator_gpus": 0, "trainer_gpus": True}}
    for build in (_Pair.model_validate, lambda d: original.model_copy(update=d)):
        with pytest.raises(ValidationError) as caught:
            build(invalid)
        assert [item["loc"] for item in caught.value.errors()] == [
            ("resources", "disjoint", "trainer_gpus"),
            ("resources", "disjoint", "generator_gpus"),
        ]
    assert original.resources.placement == "colocated"


def test_nested_adapters_leave_the_numeric_field_schema_unchanged():
    from copy import deepcopy

    from pydantic import field_validator

    class _Leaf(ConfigModel):
        rows: int = 1

        @model_validator(mode="before")
        @classmethod
        def normalize(cls, value):
            return {} if value == "default" else value

        @field_validator("rows", mode="before")
        @classmethod
        def parse_rows(cls, value):
            return 2 if value == "pair" else value

        @model_validator(mode="after")
        def positive(self):
            if self.rows < 1:
                raise ValueError("rows must be positive")
            return self

    original = deepcopy(TypeAdapter(_Leaf).core_schema)

    class _Pair(ConfigModel):
        left: _Leaf
        right: _Leaf

    adapter = TypeAdapter(tuple[_Pair, _Leaf])
    adapter.json_schema()
    assert TypeAdapter(_Leaf).core_schema == original
    pair = _Pair.model_validate({"left": "default", "right": {"rows": "pair"}})
    assert (pair.left.rows, pair.right.rows) == (1, 2)
    _Leaf.model_rebuild(force=True)
    with pytest.raises(ValidationError, match="rows requires a number"):
        _Leaf(rows=True)
    with pytest.raises(ValidationError, match="rows must be positive"):
        _Leaf(rows=0)


def test_defaults_and_factories_are_validated():
    class _Invalid(ConfigModel):
        lower: int = Field(default=0, ge=1)
        upper: int = Field(default_factory=lambda: 0, ge=1)

    with pytest.raises(ValidationError) as caught:
        _Invalid()
    assert {error["loc"] for error in caught.value.errors()} == {("lower",), ("upper",)}


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("lower", True),
        ("upper", 0),
        ("weight", False),
        ("weight", math.nan),
        ("weight", math.inf),
        ("weight", -math.inf),
        ("weigth", 1.0),
    ],
)
def test_nested_edits_report_constructor_locations(field, invalid):
    original = _Recipe(enabled=False)
    change = {"window": {field: invalid}}
    for build in (_Recipe.model_validate, lambda d: original.model_copy(update=d)):
        with pytest.raises(ValidationError) as caught:
            build(change)
        assert caught.value.errors()[0]["loc"] == ("window", field)
    assert original.model_fields_set == {"enabled"}
    assert original.window.model_fields_set == set()


def test_copy_and_assignment_recheck_both_sides_before_applying_changes():
    original = _Recipe(window=_Window(lower=2, weight=0.0))
    before = original.model_dump()
    with pytest.raises(ValidationError, match="lower.*upper"):
        original.window.lower = 4
    with pytest.raises(ValidationError, match="window.upper.*limit"):
        original.limit = 2
    with pytest.raises(ValidationError, match="window.upper.*limit"):
        original.model_copy(update={"window": {"upper": 7}})
    assert original.model_dump() == before
    assert original.model_fields_set == {"window"}
    assert original.window.model_fields_set == {"lower", "weight"}
    updated = original.model_copy(update={"window": {"upper": 7}, "limit": 7})
    assert updated.window.model_fields_set == {"lower", "weight", "upper"}
    assert updated.window.lower == 2 and updated.window.weight == 0.0
    assert original.window.upper == 3
    assert original.model_copy().window is original.window
    assert original.model_copy(deep=True).window is not original.window
    assert original.model_copy(update={"limit": 4}, deep=True).window is not original.window


def test_assignment_respects_frozen_fields_and_models():
    class _FieldLocked(ConfigModel):
        key: int = Field(default=1, frozen=True)

    class _Locked(_Window):
        model_config = ConfigDict(frozen=True)

    with pytest.raises(ValidationError, match="frozen_field"):
        _FieldLocked().key = 2
    frozen = _Locked()
    with pytest.raises(ValidationError, match="frozen_instance"):
        frozen.upper = 5
    assert frozen.model_copy(update={"upper": 5}).upper == 5
    assert frozen.upper == 3


def test_mutable_default_edits_survive_copy_and_assignment():
    mask = config.MessageMaskConfig()
    mask.type_overrides["thinking"] = 0.0
    copied = mask.model_copy(update={"history_scope": "last_assistant"})
    mask.history_scope = "last_user_turn"
    assert copied.type_overrides == mask.type_overrides == {"thinking": 0.0}
    assert copied.type_overrides is not mask.type_overrides
    assert copied.model_fields_set == {"type_overrides", "history_scope"}
    assert config.MessageMaskConfig().type_overrides == {}
    mask.type_overrides["image"] = 1.0
    with pytest.raises(ValidationError, match="external input"):
        mask.history_scope = "all_assistant"
    assert mask.history_scope == "last_user_turn"


def test_mutable_list_overrides_are_preserved_without_promoting_other_defaults():
    train = make_test_train_config(data_loading="full_preload", steps=10, scheduler={"warmup_steps": 0})
    train.exclude_from_loading.append("optimizer")
    copied = train.model_copy(update={"steps": 11})
    assert copied.exclude_from_loading == ["optimizer"]
    assert "warmup_ratio" not in copied.scheduler.model_fields_set
