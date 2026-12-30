"""Whole-matrix updates and private optimizer ownership on a real tiny decoder."""

import math
from copy import deepcopy

import pytest
import torch

from titaninfra.config.optimizer import DistMuonConfig
from titaninfra.speculative.dspark import Inkling2DSparkDecoder
from titaninfra.optimizers import muon
from titaninfra.optimizers._matrix_update import build_draft_optimizer
from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer
from titaninfra.optimizers.dist_muon_core import LocalMatrixDistMuon


def _decoder() -> Inkling2DSparkDecoder:
    """Use real local/global attention, a full-size threshold and a lookup above it."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(616)
        return Inkling2DSparkDecoder(
            dict(
                hidden_size=64,
                num_hidden_layers=3,
                num_attention_heads=8,
                num_key_value_heads=4,
                head_dim=16,
                intermediate_size=80,
                rms_norm_eps=1e-6,
                rope_theta=1e6,
                local_layer_ids=[0, 2],
                sliding_window_size=4,
                block_size=8,
                max_position_embeddings=64,
                markov_rank=64,
            ),
            dict(vocab_size=96, unpadded_vocab_size=96, rms_norm_eps=1e-6, final_logit_softcapping=30.0),
        )


def _config() -> DistMuonConfig:
    return DistMuonConfig(
        lr=0.002,
        beta1=0.85,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.01,
        state_dtype="fp32",
        implementation="for-loop",
        muon_lr=0.002,
        muon_momentum=0.9,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_weight_decay=0.05,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
        muon_ns_dtype="bf16",
        muon_gather_mode=True,
        muon_include_router=False,
        dist_muon_compile_ns=False,
        dist_muon_ns_backend="titaninfra",
    )


def test_private_matrix_step_matches_complete_projection_and_adam_references(monkeypatch):
    config = _config()
    decoder = _decoder()
    reference = deepcopy(decoder)
    optimizer = build_draft_optimizer(decoder, config)
    assert type(optimizer) is MatrixDistMuonContainer
    matrix, auxiliary = optimizer.optimizers
    assert type(matrix) is LocalMatrixDistMuon
    assert isinstance(auxiliary, torch.optim.AdamW)
    assert [leaf.param_groups[0]["lr"] for leaf in optimizer.optimizers] == [config.lr, config.lr]
    members = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(members) == len(set(members)) == len(list(decoder.parameters()))
    assert set(members) == set(decoder.parameters())

    # This fixture's Linear projections all exceed the threshold. The lookup
    # also exceeds it and must remain on the ordinary AdamW path.
    expected = dict(reference.named_parameters())
    matrices = {f"{path}.weight" for path, module in reference.named_modules() if isinstance(module, torch.nn.Linear)}
    assert set(matrix.param_groups[0]["param_names"]) == matrices
    assert set(auxiliary.param_groups[0]["param_names"]) == expected.keys() - matrices
    adam = torch.optim.AdamW(
        [p for name, p in expected.items() if name not in matrices],
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
        fused=False,
        foreach=False,
    )
    momentum = {name: torch.zeros_like(expected[name]) for name in matrices}
    kernel = muon._newton_schulz_impl
    calls = []

    def observe(value, steps):
        calls.append((value.shape, value.dtype, steps))
        return kernel(value, steps)

    monkeypatch.setattr(muon, "_newton_schulz_impl", observe)
    generator = torch.Generator().manual_seed(781)
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        calls.clear()
        for name, param in decoder.named_parameters():
            assert param.grad is None
            grad = torch.randn(param.shape, generator=generator)
            param.grad = grad.clone()
            if name not in matrices:
                expected[name].grad = grad
                continue
            moment = momentum[name].lerp_(grad, 1 - config.muon_momentum)
            direction = torch.lerp(grad, moment, config.muon_momentum)
            rows, cols = param.shape
            operand = direction.T if rows < cols else direction
            update = kernel(operand.bfloat16(), config.muon_ns_steps).float()
            rate = config.muon_lr * (0.2 * math.sqrt(max(rows, cols)))
            with torch.no_grad():
                expected[name].mul_(1 - config.muon_lr * config.muon_weight_decay)
                expected[name].add_(update.T if rows < cols else update, alpha=-rate)
        adam.step()
        optimizer.step()
        assert len(calls) == len(matrices)
        assert all(dtype == torch.bfloat16 and steps == config.muon_ns_steps for _, dtype, steps in calls)
        assert sorted(shape for shape, _, _ in calls) == sorted(
            tuple(sorted(expected[name].shape, reverse=True)) for name in matrices
        )
        for name, param in decoder.named_parameters():
            torch.testing.assert_close(param, expected[name], rtol=0, atol=0)
            if name in matrices:
                torch.testing.assert_close(matrix.state[param]["momentum_buffer"], momentum[name], rtol=0, atol=0)
            else:
                slots = auxiliary.state[param]
                assert slots["step"].item() == step
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(slots[key], adam.state[expected[name]][key], rtol=0, atol=0)


def test_draft_rejects_shared_storage_and_partial_or_non_fp32_weights():
    decoder = _decoder()
    config = _config()
    with pytest.raises(ValueError, match="target-policy"):
        build_draft_optimizer(decoder, config, shared_weights=[decoder.norm.weight.detach()[1:]])
    decoder.alias = torch.nn.Parameter(decoder.norm.weight.detach())
    with pytest.raises(ValueError, match="alias"):
        build_draft_optimizer(decoder, config)
    del decoder.alias
    with pytest.raises(ValueError, match="FP32"):
        build_draft_optimizer(decoder.bfloat16(), config)
    with pytest.raises(ValueError, match="at least one trainable matrix"):
        build_draft_optimizer(torch.nn.Linear(3, 4), config)


def test_draft_admission_keeps_single_device_separate_from_replicated_training():
    from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan
    from titaninfra.optimizers._matrix_update import matrix_factory

    plan = build_matrix_plan(_decoder())
    with pytest.raises(ValueError, match="gradient group"):
        matrix_factory(plan, None, replicated_group=object())
