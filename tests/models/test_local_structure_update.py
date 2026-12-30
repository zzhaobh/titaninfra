"""Update and cold restore controls for local decoder and perception structures.

CPU Flex backward uses the dense oracle on the actual document and window masks.
The separate CUDA controls use the registry kernels, including NaViT for video.
"""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F
from torchtitan.components.optim import AdamW

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from titaninfra.models import load_model_spec
from titaninfra.optimizers.resume import OptimizersContainer


@pytest.fixture(autouse=True)
def _cpu_eager(request):
    if request.node.get_closest_marker("cuda"):
        yield
        return
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(429)
        yield


def _new(config, *, freeze_vision, device, param_dtype):
    model = config.build()
    if device.type == "cuda":
        model.to_empty(device=device)
    model.init_states(buffer_device=device)
    assert all(p.device.type == device.type for p in model.parameters())
    if param_dtype is not None:
        # These single-device controls use the same parameter override policy
        # as FSDP. In-place WGRAD needs leaf weights and forbids autocast.
        # Never cast materialized buffers (including rotary caches).
        from torchtitan.distributed.fsdp import mixed_precision_policy

        policy = mixed_precision_policy(model, param_dtype=param_dtype, reduce_dtype=torch.float32)
        override = policy.param_dtype_override_fn
        for parameter in model.parameters():
            dtype = override(parameter) if override is not None else None
            parameter.data = parameter.data.to(dtype=dtype or param_dtype)
            assert parameter.is_leaf
        assert model.lm_head.weight.dtype == param_dtype
    model.train()
    if freeze_vision:
        model.vision_encoder.requires_grad_(False)
    adam = AdamW.Config(pattern=".*", lr=0.001, weight_decay=0.0, fused=False, foreach=False)
    optimizer = OptimizersContainer.Config(optimizers=[adam]).build(model_parts=[model])
    return model, optimizer


def _step(model, optimizer, objective, step, probes):
    optimizer.zero_grad()
    parameters = dict(model.named_parameters())
    snapshot = {name: parameters[name].detach().clone() for name in probes}
    loss = objective(model, torch.Generator().manual_seed(490 + step))
    assert loss.ndim == 0 and loss.isfinite()
    loss.backward()
    for name, parameter in parameters.items():
        if parameter.grad is not None:
            assert parameter.requires_grad and parameter.grad.isfinite().all(), name
    for name in probes:
        grad = parameters[name].grad
        assert grad is not None and grad.count_nonzero(), name
    optimizer.step()
    for name, previous in snapshot.items():
        parameter = parameters[name]
        assert not torch.equal(previous, parameter), name
        slots = optimizer.optimizers[0].state[parameter]
        assert slots["step"].item() == step
        assert slots["exp_avg"].count_nonzero() and slots["exp_avg_sq"].count_nonzero()
    return loss.detach()


def _compare_states(expected, actual, *, exact=True):
    tolerance = dict(rtol=0, atol=0) if exact else {}
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert value.isfinite().all(), name
            torch.testing.assert_close(actual[name], value, msg=name, **tolerance)
        else:
            assert actual[name] == value, name


def _restart(
    tmp_path, config, objective, probes, *, freeze_vision=False, second_probes=(), device="cpu", param_dtype=None
):
    """Rebuild both objects, reload their native states and compare a distinct second batch."""
    device = torch.device(device)
    model, optimizer = _new(config, freeze_vision=freeze_vision, device=device, param_dtype=param_dtype)
    _step(model, optimizer, objective, 1, probes)
    path = tmp_path / "native.pt"
    torch.save((model.state_dict(), optimizer.state_dict()), path)
    next_probes = (*probes, *second_probes)
    expected = _step(model, optimizer, objective, 2, next_probes)
    restored, resumed = _new(config, freeze_vision=freeze_vision, device=device, param_dtype=param_dtype)
    weights, moments = torch.load(path, weights_only=True)
    restored.load_state_dict(weights, strict=True)
    resumed.load_state_dict(moments)
    _compare_states(weights, restored.state_dict())
    _compare_states(moments, resumed.state_dict())
    actual = _step(restored, resumed, objective, 2, next_probes)
    exact = device.type == "cpu"
    _compare_states({"loss": expected}, {"loss": actual}, exact=exact)
    _compare_states(model.state_dict(), restored.state_dict(), exact=exact)
    _compare_states(optimizer.state_dict(), resumed.state_dict(), exact=exact)


_LENGTH = 256
_SPLIT = 160  # The first document exceeds the native 128-token sliding window.


def _positions(device="cpu"):
    return torch.cat([torch.arange(_SPLIT, device=device), torch.arange(_LENGTH - _SPLIT, device=device)])


def _check_mask(mask, positions, *, local):
    """Compute the full expected support independently of the generated BlockMask."""
    q, k = torch.meshgrid(
        torch.arange(_LENGTH, device=positions.device, dtype=torch.int32),
        torch.arange(_LENGTH, device=positions.device, dtype=torch.int32),
        indexing="ij",
    )
    expected = (k <= q) & ((q < _SPLIT) == (k < _SPLIT))
    if local:
        expected &= q - k < 128
    zero = torch.zeros_like(q)
    assert torch.equal(mask.mask_mod(zero, zero, q, k), expected)


def _metadata(model, positions):
    metadata = model._get_attention_metadata(positions)
    assert len(metadata) == 2
    for index, layer in enumerate(model.layers.values()):
        _check_mask(metadata[type(layer.attention.inner_attention)], positions, local=index == 0)
    return metadata


def _decoder(family, flavor="debugmodel"):
    config = load_model_spec(family, flavor, seq_len=_LENGTH, attn_backend="flex")
    # Keep one local RoPE and one global NoPE block, with their original initializers.
    local, global_ = config.layers[0], config.layers[3]
    assert local.attention.window_size == 128 and global_.attention.window_size is None
    return replace(config, layers=[local, global_])


def _language_loss(model, generator):
    device = model.lm_head.weight.device
    assert not torch.is_autocast_enabled(device.type)
    sequence = torch.randint(1, 2048, (_LENGTH + 1,), generator=generator).to(device)
    positions = _positions(device)
    metadata = _metadata(model, positions)
    labels = sequence[1:].clone()
    labels[_SPLIT - 1] = -100
    media = {}
    if hasattr(model, "video_pool_size"):
        # Two temporal groups of 4x4 patches, one pooled row per group.
        width = model.vision_encoder.conv1_linear.in_features
        indices = torch.full((_LENGTH,), -1, device=device)
        indices[1], indices[5] = 0, 1
        media = dict(
            pixel_values_videos=torch.randn(32, width, generator=generator).to(device),
            grid_thw_videos=torch.tensor([[2, 4, 4]], device=device),
            video_vision_bank_indices_T=indices,
        )
        labels[[0, 4]] = -100
    logits = model(sequence[:-1], positions, metadata, **media)
    assert logits.shape == (_LENGTH, 2048)
    return F.cross_entropy(logits.float(), labels)


_DECODER_PROBES = (
    "tok_embeddings.embedding.weight",
    "layers.0.attention.wo.weight",
    "layers.1.attention.wo.weight",
    "lm_head.weight",
)


@pytest.mark.parametrize("family", ["muse_glimmer", "muse_glimmer1_5"])
def test_glimmer_text_decoder_update_and_resume(tmp_path, family, cpu_flex_reference):
    # Both registry names intentionally use the same text model.
    _restart(tmp_path, _decoder(family), _language_loss, _DECODER_PROBES)


def test_glimmer15_merged_video_to_decoder_update_and_resume(tmp_path, cpu_flex_reference):
    """Start at NaViT's packed output, then pool two frames and train through the vision bank."""
    from torchtitan.models.common.multimodal import gather_vision_embeds

    from titaninfra.models.muse_glimmer1_5.model import _pool_merged_video_tokens

    config = _decoder("muse_glimmer1_5", "debugmodel_mm")
    assert config.vision_encoder.pos_emb_grid_order == "raster"

    def objective(model, generator):
        merge = model.vision_encoder.downsample_factor
        assert merge == model.video_pool_size == 2
        merged = torch.randn(8, config.vision_encoder.output_dim, generator=generator)
        pooled = _pool_merged_video_tokens(merged, [[2, 4, 4]], merge=merge, pool=model.video_pool_size)
        bank = model._vision_bank(pooled)
        assert bank.shape == (2, config.dim)
        sequence = torch.randint(1, config.vocab_size, (_LENGTH + 1,), generator=generator)
        indices = torch.full((_LENGTH,), -1)
        indices[1], indices[5] = 0, 1
        h = gather_vision_embeds(
            model.tok_embeddings(sequence[:-1]), vision_bank_VD=bank, vision_bank_indices_T=indices
        )
        torch.testing.assert_close(h[[1, 5]], bank)
        positions = _positions()
        logits = model.forward_embeddings(h, positions, _metadata(model, positions))
        labels = sequence[1:].clone()
        labels[[0, 4, _SPLIT - 1]] = -100  # Exclude visual targets and the document seam.
        return F.cross_entropy(logits.float(), labels)

    probes = (*_DECODER_PROBES, "vision_adapter.c_fc.weight", "vision_projection.weight")
    _restart(tmp_path, config, objective, probes, freeze_vision=True)


def test_spark_packed_audio_update_and_resume(tmp_path):
    """Check both segment boundaries in the native two-stage causal encoder."""
    config = load_model_spec("muse_spark", "debugmodel_mm", seq_len=128).audio_encoder

    def objective(encoder, generator):
        lengths = torch.tensor([32, 48])
        samples = torch.randn(80, 1, generator=generator)
        actual = encoder(samples, waveform_padded_lengths_N=lengths)
        assert actual.shape == (20, config.output_size)
        with torch.no_grad():
            separate = [
                encoder(segment, waveform_padded_lengths_N=length[None])
                for segment, length in zip(samples.split(lengths.tolist()), lengths, strict=True)
            ]
            torch.testing.assert_close(actual, torch.cat(separate), atol=2e-5, rtol=2e-5)
        return F.mse_loss(actual, torch.randn(actual.shape, generator=generator))

    _restart(tmp_path, config, objective, ("layers.0.patchifier.linear.weight", "o_proj.weight"))


@pytest.mark.parametrize("layer", [0, 3], ids=["local-rope", "global-temperature"])
def test_spark_attention_update_and_resume(tmp_path, layer, cpu_flex_reference):
    config = load_model_spec("muse_spark", "debugmodel", seq_len=_LENGTH, attn_backend="flex").layers[layer].attention
    assert config.use_rope == (layer == 0)

    def objective(attention, generator):
        positions = _positions()
        metadata = config.inner_attention.build_attention_metadata(positions)
        _check_mask(metadata, positions, local=layer == 0)
        x = torch.randn(_LENGTH, config.wo.out_features, generator=generator)
        output = attention(x, metadata, positions)
        assert output.shape == x.shape
        return F.mse_loss(output, torch.randn(output.shape, generator=generator))

    _restart(tmp_path, config, objective, ("qkv_linear.wqkv.weight", "wo.weight"))


def test_spark_router_update_and_resume(tmp_path):
    """Exercise the real biased top-k and HiMidLo gate even without CPU grouped GEMM."""
    config = load_model_spec("muse_spark", "debugmodel", seq_len=128).layers[0].feed_forward.router

    def objective(router, generator):
        inputs = torch.randn(32, config.gate.in_features, generator=generator)
        bias = torch.linspace(-0.1, 0.1, config.num_experts)
        padding = torch.arange(32) >= 29
        previous = router.tokens_per_expert_E.clone()
        scores, ids, routes = router(inputs, bias, padding_mask_T=padding)
        with torch.no_grad():
            raw = torch.sigmoid(F.linear(inputs, router.gate.weight) * 0.75)
            selected = (raw + bias).topk(2, dim=-1).indices
            assert torch.equal(ids.sort(-1).values, selected.sort(-1).values)
            expected = raw.gather(-1, ids)
            expected = expected / (expected.sum(-1, keepdim=True) + 1e-6) * 1.5
            torch.testing.assert_close(scores, expected)
            assert torch.equal(routes, torch.zeros_like(routes).scatter_(-1, selected, True))
            assert torch.equal(router.tokens_per_expert_E - previous, routes[~padding].sum(0))
        target = torch.rand(raw.shape, generator=generator).gather(-1, ids)
        return F.mse_loss(scores[~padding], target[~padding])

    _restart(tmp_path, config, objective, ("gate.weight",))


def test_spark_decoder_update_and_resume_with_native_grouped_mm(tmp_path, cpu_flex_reference):
    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::_grouped_mm", "CPU"):
        pytest.skip("Muse Spark routed experts need a native CPU aten::_grouped_mm kernel")
    config = _decoder("muse_spark")

    probes = (
        *_DECODER_PROBES,
        "layers.0.feed_forward.router.gate.weight",
        "layers.0.feed_forward.routed_experts.w2.weight",
    )
    _restart(tmp_path, config, _language_loss, probes, param_dtype=torch.bfloat16)


def test_flux_conditioned_output_update_and_resume(tmp_path):
    """Train the final AdaLN and latent head on the debug flow-matching target.

    The prescribed output projection starts at zero. Its first update lets
    gradients reach the conditioning branch on the second batch.
    """
    from titaninfra.models.flux.utils import pack_latents

    config = load_model_spec("flux", "flux-debug", seq_len=128).final_layer_config

    def objective(layer, generator):
        image = torch.randn(2, 16, 4, 4, generator=generator)
        noise = torch.randn(image.shape, generator=generator)
        target = pack_latents(noise - image)
        hidden = torch.randn(2, target.shape[1], config.hidden_size, generator=generator)
        conditioning = torch.randn(2, config.hidden_size, generator=generator)
        output = layer(hidden, conditioning)
        assert output.shape == target.shape
        return F.mse_loss(output, target)

    _restart(tmp_path, config, objective, ("linear.weight",), second_probes=("adaLN_modulation.1.weight",))


@pytest.mark.cuda
@pytest.mark.parametrize("family", ["muse_glimmer", "muse_glimmer1_5", "muse_spark"])
def test_muse_native_cuda_update_and_resume(tmp_path, family):
    """No CPU oracle or kernel substitution. Exercise the video tower and grouped experts on CUDA."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Native Muse updates require a BF16 CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    flavor = "debugmodel_mm" if family == "muse_glimmer1_5" else "debugmodel"
    probes = _DECODER_PROBES
    if family == "muse_glimmer1_5":
        probes += ("vision_encoder.conv1_linear.weight", "vision_projection.weight")
    if family == "muse_spark":
        probes += ("layers.0.feed_forward.router.gate.weight", "layers.0.feed_forward.routed_experts.w2.weight")

    with torch.random.fork_rng(devices=[device.index]):
        torch.random.default_generator.manual_seed(429)
        torch.cuda.manual_seed(429)
        _restart(tmp_path, _decoder(family, flavor), _language_loss, probes, device=device, param_dtype=torch.bfloat16)
