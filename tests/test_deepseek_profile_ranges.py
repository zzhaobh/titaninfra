"""DeepSeek V4 should construct profiler regions only for a requested Kineto trace."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.conftest import make_test_train_config
from titaninfra.engine._pretrain_helpers import setup_training_hooks


@pytest.mark.parametrize(("enabled", "kineto"), [(False, True), (True, False), (True, True)])
def test_hyper_connection_ranges_obey_effective_kineto_policy(monkeypatch, enabled, kineto):
    from titaninfra.models.deepseek_v4.model import DeepSeekV4Attention, DeepSeekV4Model, DeepSeekV4TransformerBlock

    # Exercise the actual HC wrapper without building the attention and expert weights.
    block = DeepSeekV4TransformerBlock.__new__(DeepSeekV4TransformerBlock)
    torch.nn.Module.__init__(block)
    block._hc_post_impl = lambda x, residual, post, comb: x + residual
    part = DeepSeekV4Model.__new__(DeepSeekV4Model)
    torch.nn.Module.__init__(part)
    part.block = block
    block.attention = DeepSeekV4Attention.__new__(DeepSeekV4Attention)
    torch.nn.Module.__init__(block.attention)
    part.set_kineto_ranges(True)
    trainer = SimpleNamespace(engine=SimpleNamespace(model_parts=[part]))
    train = make_test_train_config(
        logging={"enabled": enabled, "profiling": {"kineto": kineto}}, moe_bias_schedule=None
    )
    entered = []
    monkeypatch.setattr(torch.profiler, "record_function", lambda name: nullcontext(entered.append(name)))
    setup_training_hooks(trainer, train, model_config=SimpleNamespace(family="deepseek_v4"))
    assert all(module._kineto_ranges is (enabled and kineto) for module in part.modules())
    x = torch.ones(2, 3, requires_grad=True)
    y = block.hc_post(x, x, x, x)
    y.sum().backward()
    assert torch.equal(y, 2 * x) and torch.equal(x.grad, torch.full_like(x, 2.0))
    assert entered == (["joyai/hc_post"] if enabled and kineto else [])
