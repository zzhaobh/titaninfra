"""Two packed updates on reduced local Qwen structures and replay of the second.

CPU controls exercise reference kernels. CUDA cases leave the factory's kernels
intact. This is a single-device optimizer/state-dict check, independent of FSDP,
the distributed checkpoint reader and the production optimizer policy.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.optim import AdamW
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.gdn import GDN, InnerGDN
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import BatchWiseLoadBalanceLoss, MoE
from torchtitan.models.common.multimodal import MultimodalModel

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from titaninfra.models import qwen3, qwen3_5, qwen3_8_flash_next, qwen4
from titaninfra.models.qwen3.flavors import _build_qwen3_moe_layers
from titaninfra.models.qwen3_5.model import GatedDeltaKernel
from titaninfra.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from titaninfra.models.qwen3_8_flash_next.model import Qwen38FlashNextModel
from titaninfra.optimizers.resume import OptimizersContainer


@pytest.fixture(autouse=True)
def isolate_aux_loss_metrics(monkeypatch):
    # The uninterrupted and restarted models share TorchTitan's process-wide metrics.
    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    monkeypatch.setattr(AuxLoss, "group_acc", {})


def _components(config: Module.Config) -> dict[str, type]:
    return {path: type(child) for path, child, _, _ in config.traverse(Module.Config, recurse=True)}


def _flash_spec(flavor: str) -> Qwen38FlashNextModel.Config:
    # Qwen4 has no debug flavor. Require the actual released config to share
    # every component of a complete four-layer period before using the same
    # small training control. Never build the 160M-row released embedding here.
    loss = QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss")
    spec = qwen3_8_flash_next.model_registry(flavor, seq_len=64, indexer_loss=loss)
    large_name = "35B-A3B_mm" if isinstance(spec, MultimodalModel.Config) else "35B-A3B"
    released = qwen4.model_registry(large_name, seq_len=64, indexer_loss=loss)
    assert released._owner is spec._owner
    assert released.num_streams == spec.num_streams == 4
    tiny = replace(spec, layers=spec.layers[:4])
    components = _components(tiny)
    assert {"layers.1.ple", "layers.3.attention.indexer", "layers.0.attention.in_proj.gates"} <= components.keys()
    assert _components(replace(released, layers=released.layers[:4])) == components
    return tiny


def _tiny(family: str, flavor: str, device: torch.device) -> Decoder.Config:
    if family == "flash_next_and_qwen4":
        spec = _flash_spec(flavor)
    else:
        package = qwen3 if family == "qwen3" else qwen3_5
        backend = "flex" if device.type == "cpu" else "varlen"
        spec = package.model_registry(flavor, seq_len=64, attn_backend=backend)
        layers = spec.layers[-2:] if family == "qwen3_5" else spec.layers[:1]
        if family == "qwen3" and isinstance(layers[0].feed_forward, MoE.Config):
            # Even one unmodified debug layer has 64 x 768-wide experts.
            layers = _build_qwen3_moe_layers(
                training_init=True,
                n_layers=1,
                dim=spec.dim,
                n_heads=4,
                n_kv_heads=2,
                head_dim=128,
                moe_hidden_dim=128,
                num_experts=4,
                top_k=2,
                attn_backend=backend,
                rope=layers[0].attention.rope,
                enable_sp=False,
                enable_ep=False,
            )
        spec = replace(
            spec,
            layers=layers,
            vocab_size=128,
            tok_embeddings=replace(spec.tok_embeddings, num_embeddings=128),
            lm_head=replace(spec.lm_head, out_features=128),
        )
    if isinstance(spec, MultimodalModel.Config):
        vision = replace(spec.vision_encoder, num_layers=1)
        if device.type == "cpu":
            # CUDA deterministic varlen attention cannot run on host patches.
            attn = replace(vision.block.attn, inner_attention=FlexInnerAttention.Config())
            vision = replace(vision, block=replace(vision.block, attn=attn))
        spec = replace(spec, vision_encoder=vision)
    for layer in spec.layers:
        attn = layer.attention
        if not isinstance(attn, GDN.Config):
            continue
        if device.type == "cpu":
            if isinstance(attn.inner_attention, InnerGDN.Config):
                layer.attention = replace(
                    attn, inner_attention=GatedDeltaKernel.Config(conv_kernel_size=attn.conv_kernel_size)
                )
            assert isinstance(layer.attention.inner_attention, GatedDeltaKernel.Config)
        else:
            assert isinstance(attn.inner_attention, InnerGDN.Config)
    return spec


def _build(spec: Decoder.Config, device: torch.device) -> tuple[Decoder, OptimizersContainer]:
    model = spec.build().to(device)
    model.init_states(buffer_device=device)
    if device.type == "cuda":
        # Preserve FP32 decay/gate parameters and avoid casting rotary buffers.
        keep = {id(param) for _, param in model.named_preserve_dtype_params()}
        for param in model.parameters():
            if id(param) not in keep:
                param.data = param.data.bfloat16()
    assert (model.tok_embeddings.weight is model.lm_head.weight) == spec.enable_weight_tying
    context = SimpleNamespace(cp_enabled=False, ep_enabled=False, tp=1, get_optional_mesh=lambda _: None)
    optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=".*", lr=1e-3, weight_decay=0.0, foreach=False, fused=False)]
    ).build(model_parts=[model], parallelism_context=context)
    # Match TrainingEngine. Batch-wise expert counts affect only the injected
    # backward gradient and are intentionally absent from a step checkpoint.
    model._register_optimizer_hooks(optimizer, [model], context)
    return model.train(), optimizer


def _probes(model: Decoder) -> dict[str, torch.nn.Parameter]:
    first = model.layers["0"]
    attention = first.attention.out_proj if isinstance(first.attention, GDN) else first.attention.wo
    weights = {"head": model.lm_head.weight, "attention": attention.weight}
    if isinstance(first.feed_forward, MoE):
        weights["experts"] = first.feed_forward.routed_experts.w13.weight
        weights["router"] = first.feed_forward.router.gate.weight
    else:
        weights["dense"] = first.feed_forward.w13.weight
    if isinstance(model, MultimodalModel):
        weights["image"] = model.vision_encoder.patch_embed.weight
    if isinstance(model, Qwen38FlashNextModel):
        qsa = model.layers["3"].attention
        weights.update(
            gdn_projection=first.attention.in_proj.projection.weight,
            gdn_gate=first.attention.in_proj.gates.weight,
            qsa_projection=qsa.wq.projection.weight,
            qsa_gate=qsa.wq.gates.weight,
            indexer=qsa.indexer.index_qk_proj.weight,
            table=model.layers["1"].ple.ple_embedding.ngram_embedding.weight,
        )
    elif isinstance(first.attention, GDN):
        weights["gdn"] = first.attention.in_proj.weight
        weights["full"] = model.layers["1"].attention.wq.weight
    return weights


def _update(model: Decoder, optimizer: OptimizersContainer, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    device = model.lm_head.weight.device
    # The first document exceeds the small QSA budget of four complete blocks.
    positions = torch.cat((torch.arange(24, device=device), torch.arange(8, device=device)))
    tokens = (torch.arange(len(positions), device=device) * 7 + step * 11) % 113
    kwargs = dict(
        positions=positions,
        attention_metadata=model._get_attention_metadata(positions),
        aux_loss_denominators=torch.tensor([tokens.numel()], device=device),
    )
    if isinstance(model, MultimodalModel):
        # One actual 2x2 grid merges to one placeholder and has equal t/h/w offsets.
        tokens[2] = 126
        width = model.vision_encoder.patch_embed.in_features
        kwargs.update(
            pixel_values=torch.linspace(-1, 1, 4 * width, device=device).view(4, width),
            grid_thw=torch.tensor([[1, 2, 2]], device=device),
            special_tokens={"image_id": 126},
            positions=positions[:, None].expand(-1, 3).contiguous(),
        )
    if isinstance(model, Qwen38FlashNextModel):
        kwargs.update(document_positions=positions, ple_input_ids=tokens)
    labels = tokens.roll(-1)
    labels[(positions.roll(-1) == 0) | (labels == 126)] = -100
    optimizer.zero_grad(set_to_none=True)
    routers = {
        name: layer.feed_forward.router
        for name, layer in model.layers.items()
        if isinstance(layer.feed_forward, MoE)
        and isinstance(layer.feed_forward.router.aux_loss, BatchWiseLoadBalanceLoss)
    }
    first = model.layers["0"]
    if isinstance(first.attention, GDN) and isinstance(first.feed_forward, MoE):
        assert len(routers) == len(model.layers)
    for name, router in routers.items():
        assert not router.aux_loss._cumulative_expert_counts_E.count_nonzero(), name
    logits = model(tokens, **kwargs)
    assert logits.shape == (len(tokens), model.config.vocab_size)
    loss = F.cross_entropy(logits.float(), labels)
    assert torch.isfinite(loss)
    loss.backward()
    for name, router in routers.items():
        # No padding. The ignored CE targets still route to top_k experts.
        assert router.aux_loss._cumulative_expert_counts_E.sum() == tokens.numel() * router.top_k, name
        assert router.aux_loss.instance_acc > 0, name
    weights = _probes(model)
    before = {name: p.detach().clone() for name, p in weights.items()}
    for name, param in weights.items():
        assert param.grad is not None and torch.count_nonzero(param.grad) > 0, name
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    for name, router in routers.items():
        assert not router.aux_loss._cumulative_expert_counts_E.count_nonzero(), name
        assert router.aux_loss.instance_acc == 0, name
    for name, param in weights.items():
        assert not torch.equal(param, before[name]), name
        assert optimizer.optimizers[0].state[param]["step"].item() == step, name
    return loss.detach(), logits.detach()


def _assert_cpu_gradients(model: Decoder, resumed: Decoder) -> None:
    reference = dict(model.named_parameters(remove_duplicate=False))
    replay = dict(resumed.named_parameters(remove_duplicate=False))
    assert reference.keys() == replay.keys()
    for name, param in reference.items():
        grad = replay[name].grad
        assert (grad is None) == (param.grad is None), name
        if grad is not None:
            torch.testing.assert_close(grad, param.grad, rtol=0, atol=0, msg=lambda msg, key=name: f"{key}.grad: {msg}")


def _replay(spec: Decoder.Config, device: torch.device, path: Path) -> None:
    model, optim = _build(spec, device)
    _update(model, optim, 1)
    torch.save((model.state_dict(), optim.state_dict()), path)
    # A fresh module consumes initialization RNG. Keep it outside the two
    # identical step-2 random streams without altering the training kernels.
    cpu = device.type == "cpu"
    step_rng = torch.random.get_rng_state() if cpu else None
    with torch.random.fork_rng(devices=[] if cpu else [device.index]):
        expected, expected_logits = _update(model, optim, 2)
        resumed, restored = _build(spec, device)
        weights, moments = torch.load(path, weights_only=True)
        resumed.load_state_dict(weights, strict=True)
        restored.load_state_dict(moments)
        torch.testing.assert_close(resumed.state_dict(), weights, rtol=0, atol=0)
        torch.testing.assert_close(restored.state_dict(), moments, rtol=0, atol=0)
    if step_rng is not None:
        assert torch.equal(torch.random.get_rng_state(), step_rng), "CPU RNG changed before replay"
    actual, actual_logits = _update(resumed, restored, 2)
    if cpu:
        torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_cpu_gradients(model, resumed)
        torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(restored.state_dict(), optim.state_dict(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(resumed.state_dict(), model.state_dict())
        torch.testing.assert_close(restored.state_dict(), optim.state_dict())


@pytest.fixture
def serial_cpu_reference() -> Iterator[None]:
    # Preserve the BF16 expert matmuls and top-k gather backward. Even tiny
    # differences in FP32 reduction order can cross a BF16 rounding boundary.
    threads = torch.get_num_threads()
    deterministic = torch.get_deterministic_debug_mode()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with (
            torch.autograd.set_multithreading_enabled(False),
            torch.random.fork_rng(devices=[]),
            torch.compiler.set_stance("force_eager"),
        ):
            torch.random.default_generator.manual_seed(73)
            yield
    finally:
        torch.set_deterministic_debug_mode(deterministic)
        torch.set_num_threads(threads)


@pytest.mark.usefixtures("serial_cpu_reference")
@pytest.mark.parametrize(
    "family, flavor",
    [
        ("qwen3", "debugmodel"),
        ("qwen3", "debugmodel_moe"),
        ("qwen3_5", "debugmodel"),
        ("qwen3_5", "debugmodel_moe-text"),
        ("flash_next_and_qwen4", "debugmodel"),
        ("flash_next_and_qwen4", "debugmodel_mm"),
    ],
)
def test_cpu_reference_update_and_reload(family, flavor, cpu_flex_reference, monkeypatch, tmp_path):
    if family == "flash_next_and_qwen4":
        from torchtitan.models.common.attn_gym import gather_attn, is_missing_kernel, lightning_indexer

        if is_missing_kernel(gather_attn) or is_missing_kernel(lightning_indexer):
            pytest.skip("Flash-Next CPU reference requires Attention Gym sparse operators")
    device = torch.device("cpu")
    spec = _tiny(family, flavor, device)
    if isinstance(spec.layers[0].feed_forward, MoE.Config):
        from tests.models.deepseek_v4.test_released_runtime import _cpu_grouped_mm

        monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
    _replay(spec, device, tmp_path / "step1.pt")


@pytest.mark.cuda
@pytest.mark.parametrize(
    "family, flavor",
    [
        ("qwen3_5", "debugmodel-text"),
        ("qwen3_5", "debugmodel_moe_mm"),
        ("flash_next_and_qwen4", "debugmodel"),
        ("flash_next_and_qwen4", "debugmodel_mm"),
    ],
)
def test_native_cuda_update_and_reload(family, flavor, tmp_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Native GDN requires CUDA with BF16")
    if family == "flash_next_and_qwen4" and torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        pytest.skip("Flash-Next separate-V grouped gather_attn requires SM100 or SM103")
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device.index]):
        torch.random.default_generator.manual_seed(73)
        torch.cuda.manual_seed(73)
        _replay(_tiny(family, flavor, device), device, tmp_path / "step1.pt")
