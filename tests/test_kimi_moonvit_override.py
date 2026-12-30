"""CPU checks for the local Kimi-VL image tower and its SDPA override."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config


@pytest.fixture
def spec():
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models.kimi_k2_7 import build_model_config

    return build_model_config("Kimi-VL-A3B", parallelism=ParallelismConfig(), seq_len=4096)


@pytest.fixture
def bound(spec):
    from titaninfra.config import KernelConfig, MoonViTSDPA
    from titaninfra.kernels.overrides import apply_kernel_overrides

    model = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B", kernels=KernelConfig(overrides=(MoonViTSDPA(),)))
    return apply_kernel_overrides(model, spec)


def test_default_empty_and_rollback_keep_the_reference(spec, bound):
    import torch
    from torchtitan.models.common.attention import DeterministicVarlenInnerAttention

    from titaninfra.config import KernelConfig
    from titaninfra.kernels.overrides import apply_kernel_overrides
    from titaninfra.models.kimi_k2_7.model import KimiK25Model
    from titaninfra.models.kimi_k2_7.qk_clip import QKClipFlexInnerAttention
    from titaninfra.models.kimi_k2_7.vision_encoder import KimiK25VisionEncoder
    from titaninfra.models.kimi_vl.moonvit_override import MoonViTInnerSDPA, MoonViTSDPAEncoder

    assert type(spec) is type(bound) is KimiK25Model.Config
    assert type(spec.vision_encoder) is KimiK25VisionEncoder.Config
    assert issubclass(MoonViTSDPAEncoder, KimiK25VisionEncoder)
    assert type(bound.vision_encoder) is MoonViTSDPAEncoder.Config
    assert [path for path, *_ in bound.traverse(MoonViTInnerSDPA.Config)] == [
        "vision_encoder.block.attn.inner_attention"
    ]
    assert type(spec.vision_encoder.block.attn.inner_attention) is DeterministicVarlenInnerAttention.Config
    assert (
        bound.vision_encoder.block.attn.inner_attention.sharding_config
        == spec.vision_encoder.block.attn.inner_attention.sharding_config
    )
    for old, new in zip(spec.layers, bound.layers, strict=True):
        assert old is not new
        assert type(new.attention.inner_attention.inner_attention) is QKClipFlexInnerAttention.Config
        assert type(new.feed_forward) is type(old.feed_forward)
        assert new.attention.softmax_scale == old.attention.softmax_scale
    for options in ({}, {"kernels": KernelConfig()}):
        config = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B", **options)
        assert apply_kernel_overrides(config, spec) is spec

    with torch.device("meta"):
        reference, candidate = spec.vision_encoder.build(), bound.vision_encoder.build()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    reference.load_state_dict(candidate.state_dict(), strict=True)
    assert [type(block.attn.inner_attention) for block in reference.layers.values()] == [
        DeterministicVarlenInnerAttention
    ] * 27
    assert [type(block.attn.inner_attention) for block in candidate.layers.values()] == [MoonViTInnerSDPA] * 27


def test_legacy_flex_tower_changes_only_with_explicit_override(spec):
    from torchtitan.config import derive
    from torchtitan.models.common.attention import FlexInnerAttention

    from titaninfra.config import KernelConfig, MoonViTSDPA
    from titaninfra.kernels.overrides import apply_kernel_overrides
    from titaninfra.models.kimi_vl.moonvit_override import MoonViTInnerSDPA

    attention = spec.vision_encoder.block.attn
    legacy = derive(attention.inner_attention, FlexInnerAttention.Config)
    attention.inner_attention = legacy
    config = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")
    assert apply_kernel_overrides(config, spec) is spec
    config.kernels = KernelConfig(overrides=(MoonViTSDPA(),))
    bound = apply_kernel_overrides(config, spec)
    inner = bound.vision_encoder.block.attn.inner_attention
    assert type(inner) is MoonViTInnerSDPA.Config
    assert inner.sharding_config == legacy.sharding_config
    assert attention.inner_attention is legacy
    config.kernels = KernelConfig()
    assert apply_kernel_overrides(config, spec).vision_encoder.block.attn.inner_attention is legacy


@pytest.mark.parametrize(
    "damage",
    ["text", "already_bound", "depth", "heads", "options", "block_size", "other_varlen", "alias", "varlen", "zero"],
)
def test_reject_unverified_or_competing_owners(spec, bound, damage, monkeypatch):
    from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention

    from titaninfra.models.kimi_vl import moonvit_override

    if damage == "text":
        spec.layers[0].attention.inner_attention.inner_attention = FlexInnerAttention.Config()
    if damage == "already_bound":
        spec = bound
    if damage == "depth":
        spec.vision_encoder.num_layers = 26
    if damage == "heads":
        spec.vision_encoder.block.attn.num_heads = 8
    if damage == "options":
        spec.vision_encoder.block.attn.inner_attention = FlexInnerAttention.Config(kernel_options={"BACKEND": "FLASH"})
    if damage == "block_size":
        spec.vision_encoder.block.attn.inner_attention = FlexInnerAttention.Config(block_size=17)
    if damage == "other_varlen":
        spec.vision_encoder.block.attn.inner_attention = VarlenInnerAttention.Config()
    if damage == "alias":
        spec.layers[0].feed_forward = spec.vision_encoder
    if damage == "zero":
        monkeypatch.setattr(moonvit_override, "apply_overrides", lambda *args: [])
    original = spec.vision_encoder
    with pytest.raises(ValueError, match="MoonViTSDPA"):
        moonvit_override.bind_moonvit_sdpa(spec, attn_backend="varlen" if damage == "varlen" else "flex")
    assert spec.vision_encoder is original


def test_packed_sdpa_matches_separate_noncausal_attention_and_gradients(bound):
    import torch

    inner = bound.vision_encoder.block.attn.inner_attention.build()
    generator = torch.Generator().manual_seed(37)
    qkv = [torch.randn(24, 16, 72, generator=generator, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    actual = inner(*qkv, attention_metadata=(0, 4, 12, 24))
    parts = []
    for q, k, v in zip(*(t.split([4, 8, 12]) for t in qkv), strict=True):
        logits = torch.einsum("qhd,khd->hqk", q, k) / (72**0.5)
        parts.append(torch.einsum("hqk,khd->qhd", logits.softmax(-1), v))
    expected = torch.cat(parts)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn(actual.shape, generator=generator, dtype=actual.dtype)
    actual_grads = torch.autograd.grad(actual, qkv, weights)
    expected_grads = torch.autograd.grad(expected, qkv, weights)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    with pytest.raises(ValueError, match="patch coverage"):
        inner(*qkv, attention_metadata=(0, 20))


def _one_block(config):
    # Retain all 16x72 heads, real patch projection, position handling, 2x2
    # merge and both projector linears. Shrink only the depth and MLP widths.
    cfg = replace(deepcopy(config), num_layers=1, init_pos_emb_height=2, init_pos_emb_width=2)
    cfg.block.mlp.fc1.out_features = cfg.block.mlp.fc2.in_features = 32
    cfg.projector.linear_1.out_features = cfg.projector.linear_2.in_features = 32
    return cfg.build()


def test_real_tower_per_image_outputs_projector_gradients_and_strict_reload(spec, bound):
    import torch

    # Initialize the nonpersistent RoPE cache, then use only the original
    # checkpoint weights for both the packed and single-image forwards.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        tower = _one_block(bound.vision_encoder)
        reference = _one_block(spec.vision_encoder)
        reference.init_states()
        tower.init_states()
    tower.load_state_dict(reference.state_dict(), strict=True)
    pixels = torch.randn(12, 3 * 14 * 14, generator=torch.Generator().manual_seed(18), requires_grad=True)
    grids = torch.tensor([[1, 2, 2], [1, 2, 4]])
    packed = tower(pixels, grid_thw=grids)
    individual = torch.cat(
        [tower(x, grid_thw=grid) for x, grid in zip(pixels.split([4, 8]), grids.split(1), strict=True)]
    )
    assert packed.shape == (3, 2048)
    torch.testing.assert_close(packed, individual, atol=3e-5, rtol=1e-4)
    targets = [pixels, tower.projector.linear_1.weight, tower.projector.linear_2.weight]
    joint = torch.autograd.grad(packed.square().sum(), targets)
    separate = torch.autograd.grad(individual.square().sum(), targets)
    for a, b in zip(joint, separate, strict=True):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    tower.requires_grad_(False)
    detached_weights = tower(pixels, grid_thw=grids)
    (grad,) = torch.autograd.grad(detached_weights[0].sum(), pixels)
    assert grad[:4].abs().max() > 0 and grad[4:].count_nonzero() == 0
    assert all(p.grad is None and not p.requires_grad for p in tower.parameters())
    with torch.no_grad():
        assert not tower(pixels, grid_thw=grids).requires_grad
    reference.load_state_dict(tower.state_dict(), strict=True)
    for grid in ([], [[1, 0, 2]], [[1, 3, 4]], [[2, 2, 2]], [[1, 2, 4]], [[1.0, 2.0, 6.0]]):
        with pytest.raises(ValueError, match="MoonViTSDPA"):
            tower(pixels, grid_thw=torch.tensor(grid))


def test_observations_require_real_bindings_and_distinguish_freeze_modes(bound):
    import torch

    from titaninfra.models.kimi_vl.moonvit_override import observe_moonvit_sdpa

    with torch.device("meta"):
        tower = bound.vision_encoder.build()
    # Materialize the full key/shape inventory using tiny broadcasted CPU
    # storage. These tensors are read-only and never used for computation.
    state = {key: torch.zeros((), dtype=t.dtype).expand(t.shape) for key, t in tower.state_dict().items()}
    tower.load_state_dict(state, assign=True, strict=True)
    model = SimpleNamespace(vision_encoder=tower, layers=torch.nn.ModuleDict())
    group = {"params": list(tower.parameters()), "lr": 0.0, "initial_lr": 0.0}
    groups = [group]
    engine = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=bound,
        model_parts=[model],
        optim=SimpleNamespace(optimizers=[SimpleNamespace(param_groups=groups)]),
    )
    receipt = observe_moonvit_sdpa(engine, rank=2)
    assert receipt["vision_freeze"] == "zero_lr"
    assert receipt["observed"] == [
        {
            "path": f"vision_encoder.layers.{i}.attn.inner_attention",
            "implementation": "torch.nn.functional.scaled_dot_product_attention",
            "device": "cpu",
        }
        for i in range(27)
    ]
    group["initial_lr"] = 1e-5
    with pytest.raises(ValueError, match="nonzero"):
        observe_moonvit_sdpa(engine, rank=2)
    group["initial_lr"] = 0.0
    groups.append(group)
    with pytest.raises(ValueError, match="overlapping"):
        observe_moonvit_sdpa(engine, rank=2)
    groups.clear()
    with pytest.raises(ValueError, match="optimizer groups"):
        observe_moonvit_sdpa(engine, rank=2)
    tower.requires_grad_(False)
    assert observe_moonvit_sdpa(engine, rank=2)["vision_freeze"] == "requires_grad_false"
    model.layers["0"] = tower.layers["0"].attn.inner_attention
    with pytest.raises(ValueError, match="text decoder"):
        observe_moonvit_sdpa(engine, rank=2)
    del model.layers["0"]
    tower.layers["1"].attn.inner_attention = tower.layers["0"].attn.inner_attention
    with pytest.raises(ValueError, match="independent"):
        observe_moonvit_sdpa(engine, rank=2)
