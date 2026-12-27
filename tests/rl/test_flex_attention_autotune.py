"""Public RL FlexAttention defaults and the pinned compiler boundary."""

import pytest
from pydantic import ValidationError

from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from titaninfra.config import RLConfig


def _recipe(**overrides):
    return make_kimi_fixed_math_config(
        dump_folder="runs/flex", ckpt_subdir="checkpoints", max_prompt_tokens=384, **overrides,
    )


def test_rl_flex_tuning_is_opt_in_and_survives_profile_round_trip():
    recipe = _recipe(packed_trim_alignment=8192)
    assert recipe.model.attn_backend == "flex"
    assert recipe.flex_attention_autotune is False
    assert recipe.model_dump() == _recipe(packed_trim_alignment=8192, flex_attention_autotune=False).model_dump()
    tuned = _recipe(packed_trim_alignment=8192, flex_attention_autotune=True)
    assert RLConfig.model_validate_json(tuned.model_dump_json()).flex_attention_autotune is True
    assert tuned.model.compile is False
    assert recipe.model_dump(exclude={"flex_attention_autotune"}) == tuned.model_dump(
        exclude={"flex_attention_autotune"}
    )


@pytest.mark.parametrize("bad", [1, "false", None])
def test_flex_tuning_rejects_ambiguous_values(bad):
    with pytest.raises(ValidationError, match="flex_attention_autotune"):
        _recipe(flex_attention_autotune=bad)


def test_varlen_keeps_its_backend_and_rejects_flex_tuning():
    varlen = _recipe().model_copy(update={"model": {"attn_backend": "varlen"}})
    assert varlen.model.attn_backend == "varlen"
    with pytest.raises(ValidationError, match="flex_attention_autotune.*attn_backend"):
        varlen.model_copy(update={"flex_attention_autotune": True})
    with pytest.raises(ValidationError, match="flex_attention_autotune.*deterministic_training"):
        _recipe().model_copy(update={"deterministic_training": True, "flex_attention_autotune": True})


def test_flex_compiler_preserves_shared_settings_and_other_regions(monkeypatch):
    pytest.importorskip("torchtitan")
    from torchtitan.distributed.local_compile import LocalCompileConfig
    from torchtitan.models.common.attention import FlexInnerAttention

    from titaninfra.rl.services.flex_attention import RLFlexCompileConfig

    native = FlexInnerAttention.inductor_configs
    original = dict(native)
    observed = []

    def observe(reference, **kwargs):
        observed.append(kwargs)
        return reference

    monkeypatch.setattr(LocalCompileConfig, "_compile", staticmethod(observe))
    compiler = RLFlexCompileConfig(regions=["loss"])
    compiler._compile(abs, options=native, fullgraph=True, recompile_limit=16)
    other = dict(native)
    compiler._compile(abs, options=other, fullgraph=True)
    compiler._compile(abs, fullgraph=True)
    assert native == original
    assert observed[0] == {
        "options": original | {"max_autotune": False, "coordinate_descent_tuning": False},
        "fullgraph": True,
        "recompile_limit": 16,
    }
    assert observed[1]["options"] is other
    assert observed[2] == {"fullgraph": True}
