"""The Mini shard shapes must keep the same Muon kernel across actor launchers."""

import pytest
import torch


@pytest.mark.parametrize("batched", [False, True])
def test_newton_schulz_compiles_ninth_shape_with_default_actor_limit(monkeypatch, batched):
    from torch._dynamo.testing import CompileCounter

    from titaninfra.optimizers import muon

    # Use a counting FX backend to check shape dispatch without generating CPU
    # machine code. In particular, the ninth shape must not silently run eager.
    counter = CompileCounter()
    compile_fn = torch.compile

    def count_compile(fn, **options):
        return compile_fn(fn, backend=counter, **options)

    monkeypatch.setattr(torch, "compile", count_compile)
    impl = muon._batched_newton_schulz_impl if batched else muon._newton_schulz_impl
    with torch._dynamo.config.patch(recompile_limit=8):
        kernel = muon._compile_ns(impl)
        for width in (2, 3, 4, 5, 6, 7, 9, 10, 8, 8):
            shape = (2, 16, width) if batched else (16, width)
            x = torch.arange(16 * width * (2 if batched else 1), dtype=torch.float32).view(shape)
            torch.testing.assert_close(kernel(x, steps=1), impl(x, steps=1))
        assert counter.frame_count == 9
        assert torch._dynamo.config.recompile_limit == 8
