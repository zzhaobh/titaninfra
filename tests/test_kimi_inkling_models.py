"""Local Kimi and text Inkling model construction, checkpoint and layout contracts."""

from importlib import import_module

import pytest
import torch

_VARIANTS = {
    "kimi_k2_7": ("debugmodel", "moonlight-16B-A3B", "Kimi-VL-A3B", "Kimi-K2.5"),
    "kimi_k3": ("debugmodel", "debugmodel_mm", "Kimi-K3", "Kimi-K3_mm"),
    "kimi_k3_1": ("debugmodel", "debugmodel_mm", "Kimi-K3.1-Pro", "Kimi-K3.1-Pro_mm"),
    "inkling2": ("debug-small", "debug-mini", "2-small", "2-mini"),
}


@pytest.mark.parametrize("family", _VARIANTS)
def test_local_flavors_share_the_engine_decoder(family):
    from torchtitan.models.common.decoder import Decoder

    from titaninfra.models import load_model_spec

    package = import_module(f"titaninfra.models.{family}")
    assert getattr(package, f"{family}_configs") is package.MODEL_FLAVORS
    assert set(package.MODEL_FLAVORS) == set(_VARIANTS[family])
    owner = "kimi_k3" if family == "kimi_k3_1" else family
    for flavor in _VARIANTS[family]:
        with torch.device("meta"):
            config = load_model_spec(family, flavor, seq_len=128)
        assert isinstance(config, Decoder.Config)
        assert type(config).__module__ == f"titaninfra.models.{owner}.model"
        assert config.max_context_length == 128
        vision = flavor.endswith("_mm") or (family == "kimi_k2_7" and flavor != "moonlight-16B-A3B")
        assert (getattr(config, "vision_encoder", None) is not None) == vision
        if family == "inkling2":
            assert isinstance(config, package.Inkling2Mini.Config) == flavor.endswith("mini")

    debug = _VARIANTS[family][0]
    alias = load_model_spec(family, debug + "_titaninfra", seq_len=128)
    assert type(alias) is type(package.model_registry(debug, seq_len=128))
    with pytest.raises(ValueError, match="seq_len"):
        package.model_registry(debug, seq_len=0)
    with pytest.raises(ValueError, match="seq_len"):
        package.model_registry(debug, seq_len=1_048_577)


@pytest.mark.parametrize(
    ("family", "flavor"),
    [(name, f) for name, flavors in _VARIANTS.items() for f in flavors if f.startswith("debug")],
)
def test_debug_meta_or_explicit_missing_kda_kernel(family, flavor):
    from torchtitan.models.common import attn_gym
    from torchtitan.models.common.decoder import Decoder

    config = import_module(f"titaninfra.models.{family}").model_registry(flavor, seq_len=128)
    with torch.device("meta"):
        if family in {"kimi_k3", "kimi_k3_1"}:
            kernels = (attn_gym.causal_conv1d, attn_gym.chunk_kda, attn_gym.bound_gate, attn_gym.l2norm)
            if any(attn_gym.is_missing_kernel(k) for k in kernels):
                with pytest.raises(ModuleNotFoundError) as missing:
                    attn_gym.require_attn_gym(*kernels)
                with pytest.raises(ModuleNotFoundError) as rejected:
                    config.build()
                assert rejected.value.name == missing.value.name
                return
        model = config.build()
    assert isinstance(model, Decoder)
    assert all(param.is_meta for param in model.parameters())
    assert len(model.layers) == len(config.layers)
    assert (model.lm_head.weight.shape[-1], model.tok_embeddings.weight.shape[-1]) == (config.dim, config.dim)
    assert (getattr(model, "vision_encoder", None) is not None) == (getattr(config, "vision_encoder", None) is not None)


@pytest.mark.parametrize(
    ("family", "flavor", "owner"),
    [
        ("kimi_k2_7", "debugmodel", "KimiK25Model"),
        ("kimi_k3", "debugmodel", "KimiK3Model"),
        ("kimi_k3_1", "debugmodel_mm", "KimiK3MultimodalModel"),
        ("inkling2", "debug-small", "Inkling2"),
        ("inkling2", "debug-mini", "Inkling2Mini"),
    ],
)
def test_debug_head_update_roundtrips_native_adapter(family, flavor, owner):
    package = import_module(f"titaninfra.models.{family}")
    cfg = package.model_registry(flavor, seq_len=128)
    adapter = getattr(package, owner).state_dict_adapter_cls(cfg, hf_assets_path=None)
    head = cfg.lm_head.build()
    generator = torch.Generator().manual_seed(475)
    with torch.no_grad():
        head.weight.normal_(std=0.01, generator=generator)
    original = head.weight.detach().clone()
    x = torch.randn(3, cfg.dim, generator=generator, requires_grad=True)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
    head(x).float().square().mean().backward()
    assert x.grad.isfinite().all() and head.weight.grad.isfinite().all()
    optimizer.step()
    assert not torch.equal(head.weight, original)
    native = {"lm_head.weight": head.weight.detach().clone()}
    hf = adapter.to_hf(native)
    assert set(hf) == {"lm_head.weight" if family == "inkling2" else "language_model.lm_head.weight"}
    restored = adapter.from_hf(hf)
    torch.testing.assert_close(restored["lm_head.weight"], head.weight, atol=0, rtol=0)


def test_k2_keeps_qk_clip_and_vision_attention_separate():
    from torchtitan.models.common.attention import DeterministicVarlenInnerAttention

    from titaninfra.models.kimi_k2_7 import model_registry
    from titaninfra.models.kimi_k2_7.qk_clip import QKClipFlexInnerAttention

    cfg = model_registry("debugmodel")
    assert isinstance(cfg.vision_encoder.block.attn.inner_attention, DeterministicVarlenInnerAttention.Config)
    assert isinstance(cfg.layers[0].attention.inner_attention.inner_attention, QKClipFlexInnerAttention.Config)
    with pytest.raises(ValueError, match="QK clipping"):
        model_registry("debugmodel", attn_backend="varlen")


def test_k3_preserves_text_default_and_admits_full_context():
    from titaninfra.models.kimi_k3 import model_registry

    assert model_registry("Kimi-K3").max_context_length == 262_144
    assert model_registry("Kimi-K3", seq_len=1_048_576).max_context_length == 1_048_576


def test_k3_1_uses_local_sparse_indexer_and_enforces_kernel_limits():
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models import load_model_spec
    from titaninfra.models.deepseek_v4.compressor import InnerIndexer
    from titaninfra.models.kimi_k3.dsa import KimiDSAAttention
    from titaninfra.models.kimi_k3_1 import model_registry

    cfg = load_model_spec("kimi_k3_1", "debugmodel", attn_backend="varlen")
    with pytest.raises(ValueError, match="requires attn_backend='varlen'"):
        load_model_spec("kimi_k3_1", "debugmodel", attn_backend="flex")
    sparse = [i for i, layer in enumerate(cfg.layers) if isinstance(layer.attention, KimiDSAAttention.Config)]
    assert sparse == [3, 7, 11, 15, 16]
    attention = cfg.first_full_attention.inner_attention
    assert isinstance(attention.inner_indexer, InnerIndexer.Config)
    assert attention.inner_indexer.ratio == 1 and attention.inner_indexer.topk == 128
    assert attention.aux_loss.coeff == 0.01
    assert model_registry("debugmodel", indexer_loss_coeff=0).first_full_attention.inner_attention.aux_loss is None
    for coeff in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="indexer_loss_coeff"):
            model_registry("debugmodel", indexer_loss_coeff=coeff)
    with pytest.raises(ValueError, match="must divide"):
        model_registry("debugmodel", parallelism=ParallelismConfig(tensor_parallel_degree=3))
    with pytest.raises(ValueError, match="16 to 128"):
        model_registry("debugmodel", parallelism=ParallelismConfig(tensor_parallel_degree=4))


@pytest.mark.parametrize(
    ("family", "flavor", "supported", "unsupported"),
    [("inkling2", "debug-mini", "flex", "varlen"), ("kimi_k3_1", "debugmodel_mm", "varlen", "flex")],
)
def test_fixed_attention_requirements(family, flavor, supported, unsupported):
    cfg = import_module(f"titaninfra.models.{family}").model_registry(flavor, seq_len=128)
    cfg.validate_training_config(seq_len=128, attn_backend=supported, enable_compile=False)
    with pytest.raises(ValueError, match="attn_backend"):
        cfg.validate_training_config(seq_len=128, attn_backend=unsupported, enable_compile=False)


@pytest.mark.parametrize("legacy_flex", [False, True])
def test_moonvit_preserves_attention_boundaries_between_images(monkeypatch, legacy_flex):
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
    from torchtitan.models.common.attention import FlexInnerAttention, VarlenAttentionMetadata

    from titaninfra.models import _vision_mask
    from titaninfra.models.kimi_k2_7 import model_registry

    cfg = model_registry("debugmodel").vision_encoder
    cfg.num_layers = 1
    if legacy_flex:
        cfg.block.attn.inner_attention = FlexInnerAttention.Config()
    tower = cfg.build()
    observed = []

    def capture(x, *, positions, attention_mask):
        assert positions.shape == (128, 2)
        observed.append(attention_mask)
        return x

    # Exercise the tower's actual metadata builder with the eager mask creator
    # and inspect it at the last boundary before the hardware attention kernel.
    monkeypatch.setattr(_vision_mask, "_compiled_create_block_mask", create_block_mask)
    monkeypatch.setattr(tower.layers["0"], "forward", capture)
    grid = torch.tensor([[1, 8, 6], [1, 8, 10]])
    with torch.no_grad():
        tower.pos_embed.zero_()
        features = tower(torch.zeros(128, tower.patch_embed.in_features), grid_thw=grid)
    assert features.shape == (32, cfg.text_hidden_size)
    (mask,) = observed
    if legacy_flex:
        assert isinstance(mask, BlockMask)
        q = torch.tensor([0, 47, 48, 127])
        k = torch.tensor([47, 48, 47, 48])
        assert mask.mask_mod(torch.tensor(0), torch.tensor(0), q, k).tolist() == [True, False, False, True]
    else:
        assert isinstance(mask, VarlenAttentionMetadata)
        assert mask.cu_seq_q.tolist() == mask.cu_seq_k.tolist() == [0, 48, 128]
        assert mask.max_q == mask.max_k == 80
