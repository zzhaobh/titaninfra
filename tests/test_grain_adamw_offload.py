"""Local AdamW moment placement must leave optimizer ownership and the math intact."""

import pytest
from pydantic import ValidationError

from examples.inkling2_loop import build_config
from tests.conftest import _MUON_DEFAULTS, _OPTIMIZER_DEFAULTS
from titaninfra.config import TrainConfig
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups

_KEY = "adamw_moment_cpu_offload_fraction"


def _recipe(fraction=0.0):
    return build_config("sft", hf_path="mini", data="data", output="out", **{_KEY: fraction})[:2]


@pytest.mark.parametrize("bad", [True, False, -0.1, 1.01, "0.5", None, float("nan"), float("inf")])
def test_fraction_is_a_finite_number_in_the_closed_unit_interval(bad):
    with pytest.raises(ValidationError, match=_KEY):
        _recipe(bad)
    with pytest.raises(ValidationError, match=_KEY):
        _recipe()[1].model_copy(update={"optimizer": {_KEY: bad}})


def test_zero_preserves_the_original_recipe_and_fingerprints():
    train = _recipe()[1]
    original = train.model_dump()
    assert _KEY not in original["optimizer"]
    assert "moment_cpu_offload_fraction" not in _adamw_shared_kwargs(train)
    assert TrainConfig.model_validate(original).model_dump_json() == train.model_dump_json()
    enabled = train.model_copy(update={"optimizer": {_KEY: 0.5}})
    assert enabled.model_dump() == original | {"optimizer": original["optimizer"] | {_KEY: 0.5}}
    assert TrainConfig.model_validate_json(enabled.model_dump_json()).optimizer.adamw_moment_cpu_offload_fraction == 0.5
    assert enabled.model_copy(update={"optimizer": {_KEY: 0}}).model_dump() == original


@pytest.mark.parametrize(
    "update",
    [
        {"data_loading": "full_preload"},
        {"optimizer": {**_OPTIMIZER_DEFAULTS, **_MUON_DEFAULTS, "name": "MuonAdamW", _KEY: 0.5}},
        {"optimizer": {**_OPTIMIZER_DEFAULTS, "name": "DistMuon", _KEY: 0.5}},
        {"optimizer": {"implementation": "foreach"}},
        {"optimizer": {"implementation": "for-loop"}},
        {"use_torchtitan_npu": True},
    ],
)
def test_offload_requires_a_fused_grain_optimizer_even_after_config_copy(update):
    with pytest.raises(ValidationError, match=_KEY):
        _recipe(0.5)[1].model_copy(update=update)


@pytest.mark.parametrize("fraction", [0, 0.5, 1])
@pytest.mark.parametrize("dtype,expected", [("bf16", "bfloat16"), ("fp32", "parameter")])
def test_fused_adamw_uses_the_same_placement_for_loop_and_base_groups(fraction, dtype, expected):
    model, train = _recipe(fraction)
    train = train.model_copy(update={"optimizer": {"state_dtype": dtype}})
    params = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    loop, base = _build_optimizer_config(train, params, model).optimizers
    assert loop.lr == 0.5 * base.lr == 0.5 * train.optimizer.lr
    for group in (loop, base):
        assert group.fused and not group.foreach
        assert group.moment_dtype == expected
        assert group.moment_cpu_offload_fraction == fraction


def test_no_silent_offload_in_rl_or_on_cpu_parameters():
    model, train = _recipe(0.5)
    with pytest.raises(ValueError, match=_KEY):
        _build_optimizer_config(train, [], model, stage="rl")
    with pytest.raises(ValueError, match=_KEY):
        _build_optimizer_config(train, [], model.model_copy(update={"cpu_offload": True}))


def test_torchtitan_05_offload_requires_cuda_not_rocm(monkeypatch):
    import torch

    model, train = _recipe(0.5)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.version, "hip", "simulated")
    with pytest.raises(ValueError, match="CPU-offloaded Adam moments require CUDA"):
        _build_optimizer_config(train, [], model)


@pytest.mark.parametrize("available,hip,fsdp", [(True, "simulated", False), (False, None, False), (True, None, True)])
def test_offload_rejected_before_opening_run_output(monkeypatch, available, hip, fsdp):
    import torch

    from titaninfra.engine import pretrain
    from titaninfra.monitoring import ordinary

    model, train = _recipe(0.5)
    if fsdp:
        model = model.model_copy(update={"cpu_offload": True})
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: pytest.fail("run output opened"))
    with pytest.raises(ValueError, match=r"adamw_moment_cpu_offload_fraction.*CUDA.*model.cpu_offload=False"):
        pretrain.run_train(model, train, [])
