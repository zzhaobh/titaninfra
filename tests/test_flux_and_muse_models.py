"""Local source, projection and checkpoint controls for the Flux and Muse imports."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_GLIMMER = ("debugmodel", "30B", "debugmodel_mm", "30B_mm")
_VARIANTS = {
    "flux": ("flux-dev", "flux-schnell", "flux-debug"),
    "muse_glimmer": _GLIMMER,
    "muse_glimmer1_5": _GLIMMER,
    "muse_spark": ("816B-A42B", "816B-A42B_mm", "debugmodel", "debugmodel_mm"),
}


def test_configuration_import_needs_no_installed_family_or_text_encoder():
    # Use a clean interpreter so another test's successful imports cannot hide a fallback.
    probe = """
import sys
from importlib import import_module

for dependency in ("renderers", "transformers", "sentencepiece"):
    sys.modules[dependency] = None
for family in sys.argv[1:]:
    sys.modules[f"torchtitan.models.{family}"] = None

for family in sys.argv[1:]:
    module = import_module(f"titaninfra.models.{family}")
    flavor = "flux-debug" if family == "flux" else "debugmodel_mm"
    module.model_registry(flavor, seq_len=128)
    assert f"titaninfra.models.{family}.renderer" not in sys.modules
    if family == "flux":
        assert "titaninfra.models.muse_spark" not in sys.modules
        assert "titaninfra.models.flux.trainer" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe, *_VARIANTS], check=True)


@pytest.mark.parametrize("family", _VARIANTS)
def test_family_loads_local_factories_and_shared_runtime_types(family):
    from torchtitan.models.base import BaseModel

    from titaninfra.models import load_model_spec

    module = import_module(f"titaninfra.models.{family}")
    assert set(module.MODEL_FLAVORS) == set(_VARIANTS[family])
    assert module.model_registry is module.build_model_config
    assert module.model_registry.__module__ == f"titaninfra.models.{family}.flavors"
    for flavor in _VARIANTS[family]:
        cfg = load_model_spec(family, flavor, seq_len=128)
        assert isinstance(cfg, BaseModel.Config)
        assert cfg.max_context_length == 128
        # Glimmer 1.5 intentionally keeps the Glimmer 1.0 text decoder.
        owner = "muse_glimmer" if family == "muse_glimmer1_5" and not flavor.endswith("_mm") else family
        assert type(cfg).__module__ == f"titaninfra.models.{owner}.model"
        if "debug" in flavor:
            with torch.device("meta"):
                model = cfg.build()
            assert isinstance(model, BaseModel)
            assert type(model).__module__ == type(cfg).__module__
            assert all(p.is_meta for p in model.parameters())
            if family == "flux":
                assert (len(model.double_blocks), len(model.single_blocks)) == (2, 2)
            else:
                assert (getattr(model, "vision_encoder", None) is not None) == flavor.endswith("_mm")
    if family != "flux":
        with pytest.raises(ValueError, match="exceeds max context length"):
            module.model_registry("debugmodel_mm", seq_len=4097)


@pytest.mark.parametrize("family", _VARIANTS)
def test_debug_projection_cpu_update_and_native_hf_roundtrip(family):
    """Exercise a real projection and the family's adapter without downloading encoders."""
    from torchtitan.models.common.linear import Linear

    package = import_module(f"titaninfra.models.{family}")
    cfg = package.model_registry("flux-debug" if family == "flux" else "debugmodel_mm", seq_len=128)
    layer_name = "img_in" if family == "flux" else "lm_head"
    projection = getattr(cfg, layer_name).build()
    assert isinstance(projection, Linear)
    generator = torch.Generator().manual_seed(937)
    with torch.no_grad():
        projection.weight.normal_(std=0.01, generator=generator)
        if projection.bias is not None:
            projection.bias.zero_()
    before = projection.weight.detach().clone()
    optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-3, weight_decay=0.0)
    x = torch.randn(3, projection.in_features, generator=generator, requires_grad=True)
    y = projection(x)
    assert y.shape == (3, projection.out_features)
    y.square().mean().backward()
    assert x.grad.isfinite().all() and projection.weight.grad.isfinite().all()
    optimizer.step()
    assert not torch.equal(before, projection.weight)
    assert optimizer.state[projection.weight]["step"].item() == 1

    with torch.device("meta"):
        model = cfg.build()
    adapter = model.state_dict_adapter_cls(cfg, hf_assets_path=None)
    owner = "muse_glimmer" if family == "muse_glimmer1_5" else family
    assert type(adapter).__module__ == f"titaninfra.models.{owner}.state_dict_adapter"
    native = projection.state_dict(prefix=f"{layer_name}.")
    exported = adapter.to_hf(dict(native))
    assert ("x_embedder.weight" if family == "flux" else "lm_head.weight") in exported
    torch.testing.assert_close(adapter.from_hf(exported), native, atol=0, rtol=0)


def test_flux_assets_and_patch_order_are_independent_of_working_directory(tmp_path, monkeypatch):
    from titaninfra.models.flux.trainer import Inference
    from titaninfra.models.flux.utils import pack_latents, unpack_latents

    monkeypatch.chdir(tmp_path)
    prompts = Path(Inference().prompts_path)
    assert prompts.is_absolute() and prompts.read_text().strip()
    assert prompts.parent.parent.name == "flux"
    latent = torch.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6)
    packed = pack_latents(latent)
    assert packed.shape == (2, 6, 12)
    torch.testing.assert_close(packed[:, 0], latent[:, :, :2, :2].flatten(1))
    torch.testing.assert_close(unpack_latents(packed, 4, 6), latent)


def test_glimmer_video_timestamp_rows_and_gradients_stay_in_frame_order():
    from titaninfra.models.muse_glimmer1_5.model import _pool_merged_video_tokens
    from titaninfra.models.muse_glimmer1_5.video import render_video_placeholders, sample_frame_indices

    assert len(sample_frame_indices(300, 30, temporal_patch_size=2)) == 20
    tokenizer = SimpleNamespace(
        video_start_token="<v>", video_frame_separator_token="|", video_token="X", video_end_token="</v>"
    )
    kwargs = dict(temporal_patch_size=2, spatial_merge_size=2, pool_size=2, tokenizer=tokenizer)
    grid = torch.tensor([2, 4, 4])
    prompt = render_video_placeholders(grid, [0.0, 0.5, 1.0, 1.5], **kwargs)
    assert prompt == "<v>Time: 0.0sX|Time: 1.0sX</v>"
    with pytest.raises(ValueError, match="timestamps"):
        render_video_placeholders(grid, [0.0, 0.5], **kwargs)
    tokens = torch.arange(32.0).reshape(8, 4).requires_grad_()
    bank = _pool_merged_video_tokens(tokens, [grid.tolist()], merge=2, pool=2)
    assert bank.shape == (prompt.count("X"), 4)
    torch.testing.assert_close(bank, tokens.mean(-1).reshape(2, 4))
    bank[1].sum().backward()
    torch.testing.assert_close(tokens.grad[:4], torch.zeros(4, 4))
    torch.testing.assert_close(tokens.grad[4:], torch.full((4, 4), 0.25))
