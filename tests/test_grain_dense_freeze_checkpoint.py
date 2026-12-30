"""A frozen alias has one physical owner and never needs a checkpointed Adam moment."""

import pytest
import torch
from torch import nn

from tests.conftest import make_test_train_config
from tests.test_preflight_recovery import _plan, _selection
from titaninfra.checkpointing.grain import contract
from titaninfra.config._grain_schedule import schedule_recipe

RULES = [r"^(embedding|output)\.weight$"]


def test_frozen_tied_aliases_have_one_owner_without_state():
    model = nn.Module()
    model.embedding = nn.Embedding(4, 3)
    model.proj = nn.Linear(3, 3)
    model.output = nn.Linear(3, 4, bias=False)
    model.output.weight = model.embedding.weight
    model.embedding.weight.requires_grad_(False)
    original = model.output.weight.detach().clone()
    opt = torch.optim.AdamW(model.proj.parameters())
    model.output(model.proj(model.embedding(torch.arange(4)))).sum().backward()
    opt.step()
    schedule = {"dense_freeze": RULES, "recipe": schedule_recipe(make_test_train_config())}
    layout, groups = contract(model, [opt], 1, schedule)
    assert layout["output.weight"] == layout["embedding.weight"]
    assert layout["output.weight"][0] == "embedding.weight"
    assert set(groups) == {"proj.weight", "proj.bias"}
    assert model.output.weight.grad is None and model.output.weight not in opt.state
    assert torch.equal(model.output.weight, original)
    for conflict in (
        {}, {"dense_freeze": []}, {"dense_freeze": ["proj"]}, {"dense_freeze": ["output"]},
        {**schedule, "freeze_router": True}, {**schedule, "frozen_vision": {}},
    ):
        with pytest.raises(ValueError):
            contract(model, [opt], 1, {"recipe": schedule["recipe"], **conflict})
    model.embedding.weight.grad = torch.zeros_like(original)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        contract(model, [opt], 1, schedule)


def test_preflight_seals_declarations_and_rejects_reinterpretation():
    checkpoint = _selection()
    checkpoint["info"]["schedule"] = {"dense_freeze": RULES}
    _plan(checkpoint, freeze_params=RULES)
    for rules in (None, ["proj"]):
        with pytest.raises(ValueError, match="dense_freeze"):
            _plan(checkpoint, freeze_params=rules)
    for old in ({}, {"dense_freeze": None}):
        checkpoint["info"]["schedule"] = old
        with pytest.raises(ValueError, match="dense_freeze"):
            _plan(checkpoint, freeze_params=RULES)
