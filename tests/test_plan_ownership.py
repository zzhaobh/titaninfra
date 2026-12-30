"""Check target ownership with real tied weights, forwards and AdamW state."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from titaninfra.planning.ownership import RL_VISION_ROOTS, resolve_ownership_metadata, resolve_parameter_ownership


class _Target(nn.Module):
    """A tied output and two visits to one projection with an existing component freeze."""

    def __init__(self, device="cpu"):
        super().__init__()
        self.scale = nn.Parameter(torch.ones((), device=device), requires_grad=False)
        self.tokens = nn.Embedding(5, 3, device=device)
        self.bridge = nn.Linear(3, 3, bias=False, device=device)
        self.output = nn.Linear(3, 5, bias=False, device=device)
        self.output.weight = self.tokens.weight
        self.second_visit = self.bridge
        with torch.no_grad():
            self.tokens.weight.fill_(0.25)
            self.bridge.weight.fill_(0.5)

    def forward(self):
        x = self.tokens(torch.tensor([1, 2]))
        return self.output(self.second_visit(self.bridge(x))) * self.scale


BRIDGE = (r"^(?:bridge|second_visit)\.weight$",)


def test_meta_and_direct_ownership_bind_to_one_physical_update():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    plan = resolve_parameter_ownership([_Target("meta")], freeze_params=BRIDGE)
    model = _Target()
    assert plan == resolve_parameter_ownership([model], freeze_params=BRIDGE)
    assert plan == resolve_ownership_metadata(
        {"scale": (), "tokens.weight": (5, 3), "bridge.weight": (3, 3)},
        aliases=(("output.weight", "tokens.weight"), ("second_visit.weight", "bridge.weight")),
        frozen=("scale",),
        freeze_params=BRIDGE,
    )
    assert plan.trainable == ("tokens.weight",)
    assert plan.frozen == ("scale", "bridge.weight")
    assert dict(plan.aliases) == {"output.weight": "tokens.weight", "second_visit.weight": "bridge.weight"}
    assert plan.matches == ((BRIDGE[0], ("bridge.weight",)),)
    assert plan.trainable_parameters == 15 and plan.frozen_parameters == 10
    with pytest.raises(ValueError, match="still trainable"):
        plan.verify([model])
    active = plan.apply([model])
    assert len(active) == 1 and active[0] is model.tokens.weight
    bridge = model.bridge.weight
    model.bridge = checkpoint_wrapper(model.bridge)
    optimizer = torch.optim.AdamW(active, lr=0.01)
    tokens_before, frozen_before = model.tokens.weight.detach().clone(), bridge.detach().clone()
    model().sum().backward()
    assert bridge.grad is model.scale.grad is None
    assert model.tokens.weight.grad.abs().sum() > 0
    torch.nn.utils.clip_grad_norm_(active, 1)
    optimizer.step()
    plan.verify([model], optimizer, clipping=active)
    assert list(optimizer.state) == [model.tokens.weight]
    assert optimizer.state[model.tokens.weight]["step"].item() == 1
    assert torch.equal(frozen_before, bridge)
    assert not torch.equal(tokens_before, model.output.weight)


def test_shape_inventory_rejects_duplicate_ambiguous_or_empty_owners():
    owners = {"embedding": (7, 3), "matrix": (3, 3)}
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_ownership_metadata(owners, aliases=(("shared", "embedding"), ("shared", "matrix")))
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_ownership_metadata(owners, aliases=(("matrix", "embedding"),))
    with pytest.raises(ValueError, match="Unknown"):
        resolve_ownership_metadata(owners, aliases=(("head", "embedding"), ("tied", "head")))
    with pytest.raises(ValueError, match="Unknown"):
        resolve_ownership_metadata(owners, frozen={"missing"})
    with pytest.raises(ValueError, match="Invalid global shape"):
        resolve_ownership_metadata({"matrix": (-1, 3)})
    with pytest.raises(ValueError, match="No trainable"):
        resolve_ownership_metadata({"matrix": (0, 3)})


@pytest.mark.parametrize("pattern", ["^tokens", "^output", "^second_visit", "^bridge"])
def test_partial_selection_of_a_shared_owner_fails_without_mutation(pattern):
    model = _Target()
    with pytest.raises(ValueError, match="Conflicting freeze_params for shared"):
        resolve_parameter_ownership([model], freeze_params=[pattern])
    assert model.tokens.weight.requires_grad and model.bridge.weight.requires_grad


def test_explicit_patterns_require_real_matches_and_nonempty_selection():
    model = _Target()
    with pytest.raises(ValueError, match="misspelled"):
        resolve_parameter_ownership([model], freeze_params=[*BRIDGE, "misspelled"])
    with pytest.raises(ValueError, match="No trainable"):
        resolve_parameter_ownership([model], freeze_params=[".*"])
    with pytest.raises(ValueError, match="Duplicate target parameter"):
        resolve_parameter_ownership([model, _Target()])
    with pytest.raises(ValueError, match="no parameters"):
        resolve_parameter_ownership([nn.Identity()], draft_only=True)
    assert model.tokens.weight.requires_grad and model.bridge.weight.requires_grad


def test_only_an_actual_vision_root_can_satisfy_rl_alternatives():
    model = _Target()
    rules = ("vision_encoder", "projector")
    model.language = nn.Module()
    model.language.projector = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="vision_encoder"):
        resolve_parameter_ownership([model], freeze_params=rules, vision_roots=RL_VISION_ROOTS)
    del model.language
    model.vision_encoder = nn.Linear(2, 2)
    plan = resolve_parameter_ownership([model], freeze_params=rules, vision_roots=RL_VISION_ROOTS)
    assert dict(plan.matches) == {"vision_encoder": ("vision_encoder.bias", "vision_encoder.weight"), "projector": ()}
    assert plan.frozen_parameters == 7
    with pytest.raises(ValueError, match="projector"):
        resolve_parameter_ownership([model], freeze_params=rules)


def test_verify_full_inventory_and_gradient_flags_before_mutation():
    plan = resolve_parameter_ownership([_Target("meta")], freeze_params=BRIDGE)
    model = _Target()
    model.output.weight = nn.Parameter(model.tokens.weight.detach().clone())
    with pytest.raises(ValueError, match="aliases changed"):
        plan.apply([model])
    assert model.bridge.weight.requires_grad
    model = _Target()
    model.scale = nn.Parameter(torch.ones(2), requires_grad=False)
    with pytest.raises(ValueError, match="global shapes"):
        plan.apply([model])
    model = _Target()
    model.tokens.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen by its component"):
        plan.apply([model])
    assert not model.tokens.weight.requires_grad and model.bridge.weight.requires_grad
    model = _Target()
    model.bridge.weight.grad = torch.ones_like(model.bridge.weight)
    with pytest.raises(ValueError, match="with a gradient"):
        plan.apply([model])
    assert model.bridge.weight.requires_grad


def test_check_clipping_unique_owner_and_state_outside_optimizer_group():
    model = _Target()
    plan = resolve_parameter_ownership([model])
    active = plan.apply([model])
    first = torch.optim.AdamW([model.tokens.weight])
    second = torch.optim.AdamW([model.bridge.weight])
    plan.verify([model], [first, second], clipping=active)
    with pytest.raises(ValueError, match="clipping"):
        plan.verify([model], clipping=[*active, model.scale])
    with pytest.raises(ValueError, match="clipping"):
        plan.verify([model], clipping=[model.tokens.weight, model.output.weight])
    with pytest.raises(ValueError, match="multiple optimizer owners"):
        plan.verify([model], [first, second, torch.optim.AdamW([model.output.weight])])
    with pytest.raises(ValueError, match="has no optimizer owner"):
        plan.verify([model], first)
    with pytest.raises(ValueError, match="frozen or unrelated"):
        plan.verify([model], torch.optim.AdamW(model.parameters()))
    first.state[model.bridge.weight] = {}
    with pytest.raises(ValueError, match="state for a frozen or unowned"):
        plan.verify([model], [first, second])


def test_bind_checks_cached_clipping_and_optimizer_before_mutating_either():
    model = _Target()
    plan = resolve_parameter_ownership([model])
    active = plan.apply([model])
    cached = list(reversed(list(model.parameters())))
    optim = SimpleNamespace(parameters=cached, optimizers=torch.optim.AdamW(active))
    optim.optimizers.state[model.scale] = {}
    with pytest.raises(ValueError, match="frozen or unowned"):
        plan.bind_optimizer([model], optim)
    assert optim.parameters is cached
    optim.optimizers.state.clear()
    cached.append(model.bridge.weight)
    with pytest.raises(ValueError, match="clipping"):
        plan.bind_optimizer([model], optim)
    assert optim.parameters is cached
    cached.pop()
    plan.bind_optimizer([model], optim)
    assert list(map(id, optim.parameters)) == [id(p) for p in cached if p.requires_grad]


def test_draft_only_freezes_even_tied_weights_and_excludes_every_target_owner():
    model = _Target()
    plan = resolve_parameter_ownership([model], draft_only=True)
    assert plan.frozen_parameters == 25 and not plan.trainable
    assert plan.apply([model]) == ()
    assert not model().requires_grad
    plan.verify([model], clipping=[])
    with pytest.raises(ValueError, match="target optimizer"):
        plan.verify([model], torch.optim.AdamW(model.parameters()))
    with pytest.raises(ValueError, match="zero-LR"):
        resolve_parameter_ownership([model], draft_only=True, legacy_zero_lr=True)


def test_pipeline_selects_local_owners_only_after_global_rule_and_alias_validation():
    owner = resolve_parameter_ownership([_Target()], freeze_params=BRIDGE)
    stages = (["tokens.weight", "scale", "output.weight"], ["bridge.weight", "second_visit.weight"])
    assert owner.for_stage(stages, 0).trainable == ("tokens.weight",)
    assert owner.for_stage(stages, 1).frozen == ("bridge.weight",)
    with pytest.raises(ValueError, match="tied"):
        owner.for_stage([stages[0][:-1], [*stages[1], "output.weight"]], 0)
    for bad in ([stages[0]], [*stages, ["scale"]]):
        with pytest.raises(ValueError, match="partition"):
            owner.for_stage(bad, 0)


def test_legacy_zero_lr_retains_gradients_slots_and_next_step_across_resume():
    def bind(model):
        plan = resolve_parameter_ownership([model], freeze_params=BRIDGE, legacy_zero_lr=True)
        active = plan.apply([model])
        assert plan.trainable_parameters == 24 and plan.frozen == ("scale",)
        optimizer = torch.optim.AdamW([
            {"params": [model.bridge.weight], "lr": 0.0},
            {"params": [model.tokens.weight], "lr": 0.01},
        ])
        plan.verify([model], optimizer, clipping=active)
        return optimizer

    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        model().sum().backward()
        assert model.bridge.weight.grad.abs().sum() > 0
        optimizer.step()

    model = _Target()
    original = model.bridge.weight.detach().clone()
    optimizer = bind(model)
    update(model, optimizer)
    resumed = _Target()
    resumed.load_state_dict(model.state_dict())
    restored = bind(resumed)
    restored.load_state_dict(deepcopy(optimizer.state_dict()))
    update(model, optimizer)
    update(resumed, restored)
    assert torch.equal(original, resumed.bridge.weight)
    assert torch.equal(model.tokens.weight, resumed.tokens.weight)
    slots = restored.state[resumed.bridge.weight]
    assert slots["step"].item() == 2 and slots["exp_avg"].abs().sum() > 0
    assert torch.equal(slots["exp_avg"], optimizer.state[model.bridge.weight]["exp_avg"])
