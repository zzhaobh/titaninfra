"""Measure eager CPU tensors and backward products on one rank.

These are gradient and AdamW tensor bytes, excluding allocator overhead,
temporary buffers, device peaks, collectives and timing.
"""

from collections import Counter, OrderedDict
from copy import deepcopy

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from tests.test_mtp_builtin_lr import _config, _rates
from titaninfra.planning.ownership import resolve_parameter_ownership

_OUTER = r"^(stem|output)\.weight$"


class _BackwardProducts(TorchDispatchMode):
    """The input-gradient and weight-gradient products have distinct dimensions."""

    def __init__(self):
        super().__init__()
        self.products = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.mm.default:
            # A weight gradient may be computed in transposed storage order.
            self.products[tuple(sorted(result.shape))] += 1
        return result


def _saved_during(layer, x):
    """Observe storage already retained by autograd without saving another activation."""
    saved = set()

    def pack(tensor):
        saved.add(tensor.untyped_storage().data_ptr())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        y = layer(x)
    return y, saved


def _storage_bytes(tensors):
    # Count physical storage once even if a view is exposed under two names.
    storages = {}
    for tensor in tensors:
        assert tensor.device.type == "cpu"
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _step(model, inputs, upstream, *, freeze):
    # The zero multiplier is a legitimate schedule on trainable weights.
    # Bind the native AdamW groups only after applying the ownership decision.
    plan = resolve_parameter_ownership([model], freeze_params=[_OUTER] if freeze else [])
    active = plan.apply([model])
    config = _config(None, scales=None if freeze else {_OUTER: 0.0})
    optimizer = config.build(model_parts=[model])
    plan.verify([model], optimizer, clipping=active)
    rates = _rates(model, optimizer)
    edges = (model.stem.weight, model.output.weight)
    assert rates[model.middle.weight] > 0
    for weight in edges:
        assert rates.get(weight) == (None if freeze else 0.0)
    before = deepcopy(model.state_dict())

    stem, stem_saved = _saved_during(model.stem, inputs)
    hidden, middle_saved = _saved_during(model.middle, stem)
    outputs, output_saved = _saved_during(model.output, hidden)
    assert stem.requires_grad is not freeze
    assert hidden.requires_grad and outputs.requires_grad
    assert stem_saved == (set() if freeze else {inputs.data_ptr()})
    # Even a fully frozen prefix supplies an input to the middle weight gradient.
    assert stem.data_ptr() in middle_saved
    required = {model.output.weight.data_ptr()}
    assert output_saved == (required if freeze else required | {hidden.data_ptr()})
    hidden.retain_grad()
    with _BackwardProducts() as trace:
        outputs.backward(upstream)
    reference = upstream @ before["output.weight"]
    torch.testing.assert_close(hidden.grad, reference)
    torch.testing.assert_close(model.middle.weight.grad, reference.T @ stem.detach())
    assert reference.abs().sum() > 0
    # Only dHidden and dMiddleWeight remain when the two outer weights freeze.
    expected = [(3, 5), (5, 7)]
    if not freeze:
        expected += [(5, 13), (3, 7), (7, 11)]
    assert trace.products == Counter(expected)
    for weight in edges:
        if freeze:
            assert not weight.requires_grad and weight.grad is None
        else:
            assert weight.requires_grad and weight.grad.abs().sum() > 0

    # Sample parameter gradients before any clipping, step or zero_grad.
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    grad_bytes = _storage_bytes(gradients)
    assert grad_bytes == plan.trainable_parameters * inputs.element_size()
    torch.nn.utils.clip_grad_norm_(active, 1e6, error_if_nonfinite=True)
    optimizer.step()
    plan.verify([model], optimizer, clipping=active)
    assert not torch.equal(model.middle.weight, before["middle.weight"])
    assert torch.equal(model.stem.weight, before["stem.weight"])
    assert torch.equal(model.output.weight, before["output.weight"])

    slots = {param: state for leaf in optimizer.optimizers for param, state in leaf.state.items()}
    assert slots.keys() == set(active)
    for state in slots.values():
        assert state.keys() == {"step", "exp_avg", "exp_avg_sq"}
        assert state["step"].item() == 1
        assert state["exp_avg"].abs().sum() > 0 and state["exp_avg_sq"].sum() > 0
    state_bytes = _storage_bytes(tensor for state in slots.values() for tensor in state.values())
    assert state_bytes == 2 * grad_bytes + sum(state["step"].nbytes for state in slots.values())
    return grad_bytes, state_bytes


def test_frozen_edges_skip_weight_backward_and_state_but_keep_input_derivative():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(427)
        model = nn.Sequential(
            OrderedDict(
                stem=nn.Linear(11, 7, bias=False, dtype=torch.float32),
                middle=nn.Linear(7, 5, bias=False, dtype=torch.float32),
                output=nn.Linear(5, 13, bias=False, dtype=torch.float32),
            )
        )
        inputs = torch.randn(3, 11, dtype=torch.float32)
        upstream = torch.randn(3, 13, dtype=torch.float32)
    control = deepcopy(model)
    frozen_grad, frozen_state = _step(model, inputs, upstream, freeze=True)
    zero_grad, zero_state = _step(control, inputs, upstream, freeze=False)
    assert (frozen_grad, zero_grad) == (140, 708)
    assert zero_state > frozen_state > 0
    torch.testing.assert_close(model.middle.weight, control.middle.weight, rtol=0, atol=0)
