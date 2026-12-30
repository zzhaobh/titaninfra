import pytest
import torch

pytest.importorskip("torchtitan")


def test_inkling_patch_order_and_cls_positions():
    from titaninfra.models.inkling2_loop.vision_encoder import patch_positions

    expected = torch.tensor(
        [[0, 0], [1, 1], [1, 2], [2, 1], [2, 2], [1, 3], [1, 4], [2, 3], [2, 4], [0, 0], [1, 1], [1, 2], [2, 1], [2, 2]]
    )
    actual = patch_positions([(1, 1, 2), (1, 1, 1)], torch.device("cpu"))
    torch.testing.assert_close(actual, expected)


def test_inkling_vision_grid_validation():
    from titaninfra.models.inkling2_loop.vision_encoder import vision_config

    encoder = vision_config(text_dim=64, debug=True).build()
    encoder.init_states()
    for grid in ([[1, 2, 1]], [[2, 1, 1]], [[1, 1, 0]], [[1, -1, -1]]):
        with pytest.raises(ValueError, match="grid_thw"):
            encoder(torch.zeros(1, 40, 40, 3), grid_thw=torch.tensor(grid))
    with pytest.raises(ValueError, match="pixel_values"):
        encoder(torch.zeros(1, 4800), grid_thw=torch.tensor([[1, 1, 1]]))


def test_mini_deterministic_vision_keeps_flex_bounds_checks_local(monkeypatch):
    from titaninfra.models.inkling2_loop.vision_encoder import vision_config

    config = vision_config(text_dim=64, debug=True)
    options = config.block.attn.inner_attention.kernel_options
    options["BLOCK_M"] = 128
    with torch.device("meta"):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        tower = config.build()
        for layer in tower.layers.values():
            assert layer.attn.inner_attention.kernel_options == {"BLOCK_M": 128, "IS_DIVISIBLE": False}
        assert options == {"BLOCK_M": 128}
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
        assert config.build().layers["0"].attn.inner_attention.kernel_options == {"BLOCK_M": 128}
        options["IS_DIVISIBLE"] = True
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        with pytest.raises(ValueError, match="IS_DIVISIBLE"):
            config.build()


def test_mini_vision_shapes_and_count():
    from titaninfra.models.inkling2_loop.vision_encoder import vision_config

    with torch.device("meta"):
        encoder = vision_config(text_dim=2304).build()
    assert len(encoder.layers) == 23
    assert len(encoder.state_dict()) == 422
    assert sum(t.numel() for t in encoder.parameters()) == 318256128
    assert encoder.patch_embed.weight.shape == (1024, 1200)
    assert encoder.merger.linear_fc2.weight.shape == (2304, 4096)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_inkling_vision_forward_backward_and_isolation():
    from titaninfra.models.inkling2_loop.vision_encoder import vision_config

    torch.manual_seed(42)
    encoder = vision_config(text_dim=64, debug=True).build().cuda()
    encoder.init_states()
    grid = torch.tensor([[1, 2, 3], [1, 1, 2]], device="cuda")
    x = torch.randn(8, 40, 40, 3, device="cuda", requires_grad=True)
    features = encoder(x, grid_thw=grid)
    assert features.shape == (8, 64)
    torch.testing.assert_close(features[6:], encoder(x[6:], grid_thw=grid[1:]), atol=2e-6, rtol=1e-5)
    features[6:].square().sum().backward()
    assert x.grad[:6].count_nonzero() == 0
    assert x.grad[6:].count_nonzero() > 0
    for name, p in encoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_vision_roundtrip_and_flops():
    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "Mini")
    with torch.device("meta"):
        model = cfg.build()
    adapter = model.state_dict_adapter_cls(cfg, None)
    state = model.state_dict()
    hf = adapter.to_hf(state)
    assert len(hf) == len(state) == 1115
    assert hf["model.vision_tower.layers.22.self_attn.q_proj.weight"].shape == (1024, 1024)
    assert hf["model.vision_tower.merger.linear_2.weight"].shape == (2304, 4096)
    assert set(adapter.from_hf(hf)) == set(state)
    estimate = cfg.build_flops_estimator(model, seq_len=4)
    batch = {"positions": torch.arange(4), "padding_mask": torch.zeros(4, dtype=torch.bool)}
    assert estimate(dict(batch, grid_thw=torch.tensor([[1, 1, 2]]), pixel_values=torch.empty(2, 40, 40, 3))) > estimate(
        batch
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_vision_scatter_after_embed_norm():
    from titaninfra.models import load_model_spec

    torch.manual_seed(42)
    model = load_model_spec("inkling2_loop", "debugmodel").build().cuda()
    model.init_states()
    pos = torch.arange(16, device="cuda")
    tokens = pos.clone()
    image_id = model.config.image_token_id
    tokens[1:3] = tokens[8] = image_id
    grid = torch.tensor([[1, 2, 1], [1, 1, 1]], device="cuda")
    images = torch.randn(3, 40, 40, 3, device="cuda", requires_grad=True)
    meta = model._get_attention_metadata(pos)
    starts = []
    model.layers["0"].register_forward_pre_hook(lambda m, args: starts.append(args[0]))
    logits = model(tokens, pos, meta, pixel_values=images, grid_thw=grid)
    assert len(starts) == 1
    expected = model.embed_norm(model.tok_embeddings(tokens))
    expected[tokens == image_id] = model.vision_encoder(images, grid_thw=grid)
    torch.testing.assert_close(starts[0], expected)
    logits[-1].square().mean().backward()
    assert torch.isfinite(images.grad).all() and images.grad.abs().sum() > 0
    assert model.tok_embeddings.weight.grad[image_id].count_nonzero() == 0
    with pytest.raises(ValueError, match="grid_thw"):
        model(tokens, pos, meta, pixel_values=images)
    with pytest.raises(ValueError, match="misalignment"):
        model(tokens, pos, meta, pixel_values=images, grid_thw=grid.flip(0))


def test_missing_image_and_registered_class():
    from titaninfra.models.inkling2_loop import Inkling2Mini, model_registry

    cfg = model_registry("debugmodel")
    model = cfg.build()
    assert cfg._owner is Inkling2Mini
    assert {"message_query", "final_query"}.issubset(cfg.preserve_dtype_params)
    with pytest.raises(ValueError, match="placeholder"):
        model(torch.tensor([1, cfg.image_token_id, 2]))
