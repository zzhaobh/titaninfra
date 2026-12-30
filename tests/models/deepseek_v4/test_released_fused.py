"""Run separately on the reserved CUDA device, with the real fused region."""

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.activation")

from torchtitan.distributed.local_compile import LocalCompileConfig  # noqa: E402

from titaninfra.models.deepseek_v4 import enable_mtp, model_registry  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Inductor")
def test_released_fused_activation_forward_and_backward():
    limits = [-50, -10.125, -10, -9.875, -1, 0, 9.875, 10, 10.125, 50]
    try:
        LocalCompileConfig(regions=["fused_binary_activation"]).apply()
        for flavor in ("Flash", "Pro"):
            spec = enable_mtp(model_registry(flavor))
            for block in (spec.layers[0], spec.mtp_layers[0]):
                for branch in (block.feed_forward.shared_experts, block.feed_forward.routed_experts):
                    width = branch.w13.out_features
                    values = torch.tensor(limits, device="cuda", dtype=torch.bfloat16)
                    gate = values[:, None].expand(-1, width)
                    up = values.repeat((width + 9) // 10)[:width].expand_as(gate)
                    x = torch.stack((gate, up), dim=1).requires_grad_()
                    gate, up = x.unbind(1)
                    expected = F.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
                    (expected_grad,) = torch.autograd.grad(expected.sum(), x)
                    y = branch.activation_fn.build()(x)
                    (grad,) = torch.autograd.grad(y.sum(), x)
                    torch.testing.assert_close(y, expected)
                    torch.testing.assert_close(grad, expected_grad)
    finally:
        LocalCompileConfig().apply()
