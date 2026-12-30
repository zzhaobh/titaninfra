"""Reduced Flash/Pro training against equations over independent, unpacked release keys.

The four-layer prefixes include all three hash routers, a learned router, CSA
and HCA. Keep the real head width, rotary width and window. Shrink the hidden,
expert and projection sizes. All 32 compressed keys fit in the CSA top-k, so
the dense oracle needs neither an indexer nor a sparse attention implementation.
This CPU control does not cover quantized arithmetic, MTP or distributed kernels.
"""

from dataclasses import replace
from math import ceil, floor, log, pi
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from torchtitan.components.optim import AdamW

from tests.models.test_local_decoder_update import _assert_state_matches, _grouped_mm
from titaninfra.models.deepseek_v4 import model_registry
from titaninfra.models.deepseek_v4.flavors import _build_v4_layers
from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter
from titaninfra.optimizers.resume import OptimizersContainer

_T, _D, _VOCAB = 128, 128, 256
_HEAD, _ROTARY, _RANK = 512, 64, 64
_EXPERTS, _FF = 8, 64
_EPS = 1e-6


def _tiny(flavor):
    source = model_registry(flavor)
    first = source.layers[0]
    attention = first.attention
    ffn = first.feed_forward
    layers = _build_v4_layers(
        n_layers=4,
        dim=_D,
        n_heads=2,
        n_groups=2,
        head_dim=attention.head_dim,
        rope_head_dim=attention.rope_head_dim,
        q_lora_rank=_RANK,
        o_lora_rank=_RANK,
        compress_ratios=source.compress_ratios[:4],
        window_size=attention.inner_attention.window_size,
        norm_eps=source.norm_eps,
        index_n_heads=2,
        index_head_dim=attention.index_head_dim,
        index_topk=source.layers[2].attention.indexer.inner_indexer.topk,
        moe_inter_dim=_FF,
        num_experts=_EXPERTS,
        num_shared_experts=1,
        top_k=ffn.router.top_k,
        vocab_size=_VOCAB,
        n_hash_layers=ffn.router.n_hash_layers,
        route_norm=ffn.router.route_norm,
        route_scale=ffn.router.route_scale,
        load_balance_coeff=ffn.load_balance_coeff,
        swiglu_limit=ffn.routed_experts.activation_fn.limit,
        rope=replace(attention.rope, max_context_length=_T),
        rope_compress=replace(source.layers[2].attention.rope, max_context_length=_T),
        enable_sp=False,
        enable_ep=False,
    )
    # Compare only the next-token objective. There is no indexer distillation
    # term in the independent causal language model.
    for layer in layers:
        layer.attention.inner_attention.aux_loss = None
    return replace(
        source,
        dim=_D,
        vocab_size=_VOCAB,
        max_context_length=_T,
        layers=layers,
        tok_embeddings=replace(source.tok_embeddings, num_embeddings=_VOCAB, embedding_dim=_D),
        norm=replace(source.norm, normalized_shape=_D),
        lm_head=replace(source.lm_head, in_features=_D, out_features=_VOCAB),
    )


def _checkpoint(ratios):
    """Generate the original release layout without exporting a native model."""
    gen = torch.Generator().manual_seed(1881)

    def sample(*shape, std=0.02):
        return torch.randn(*shape, generator=gen) * std

    def norm(dim):
        return 1 + sample(dim)

    weights = {
        "embed.weight": sample(_VOCAB, _D, std=0.5),
        "head.weight": sample(_VOCAB, _D, std=_D**-0.5),
        "norm.weight": norm(_D),
        "hc_head_fn": sample(4, 4 * _D),
        "hc_head_scale": norm(1),
        "hc_head_base": sample(4),
    }
    for i, ratio in enumerate(ratios):
        block = {
            "attn.attn_sink": sample(2, std=0.4),
            "attn.q_norm.weight": norm(_RANK),
            "attn.kv_norm.weight": norm(_HEAD),
            "attn.wq_a.weight": sample(_RANK, _D),
            "attn.wq_b.weight": sample(2 * _HEAD, _RANK),
            "attn.wkv.weight": sample(_HEAD, _D),
            "attn.wo_a.weight": sample(2 * _RANK, _HEAD),
            "attn.wo_b.weight": sample(_D, 2 * _RANK),
            "ffn.gate.weight": sample(_EXPERTS, _D),
        }
        for name in ("attn", "ffn"):
            block[f"{name}_norm.weight"] = norm(_D)
            block[f"hc_{name}_base"] = sample(24)
            block[f"hc_{name}_fn"] = sample(24, 4 * _D)
            block[f"hc_{name}_scale"] = norm(3)
        if ratio:
            widths = {"attn.compressor": _HEAD}
            if ratio == 4:
                widths["attn.indexer.compressor"] = 128
                block["attn.indexer.wq_b.weight"] = sample(2 * 128, _RANK)
                block["attn.indexer.weights_proj.weight"] = sample(2, _D)
            for prefix, width in widths.items():
                channels = width * (2 if ratio == 4 else 1)
                block[f"{prefix}.ape"] = sample(ratio, channels)
                block[f"{prefix}.norm.weight"] = norm(width)
                block[f"{prefix}.wkv.weight"] = sample(channels, _D)
                block[f"{prefix}.wgate.weight"] = sample(channels, _D)
        if i < 3:
            slots = torch.tensor([3, 7, 0, 6, 2, 5])
            block["ffn.gate.tid2eid"] = (torch.arange(_VOCAB)[:, None] + slots + i) % _EXPERTS
        else:
            # Separate the choices from unbiased gate scores and avoid near ties.
            block["ffn.gate.bias"] = torch.linspace(-2, 2, _EXPERTS)
        for branch in ["shared_experts", *(f"experts.{j}" for j in range(_EXPERTS))]:
            block[f"ffn.{branch}.w1.weight"] = sample(_FF, _D)
            block[f"ffn.{branch}.w2.weight"] = sample(_D, _FF)
            block[f"ffn.{branch}.w3.weight"] = sample(_FF, _D)
        weights.update({f"layers.{i}.{key}": value for key, value in block.items()})
    return weights


def _norm(x, weight):
    return F.rms_norm(x, (x.size(-1),), weight, _EPS)


def _rotate(x, positions, compressed):
    """Rotate adjacent pairs in the tail. Negative positions undo the phase."""
    half = _ROTARY // 2
    theta = 160000 if compressed else 10000
    lane = torch.arange(half).float()
    inv = 1 / (theta ** (lane / half))
    if compressed:
        low = floor(half * log(65536 / (2 * pi * 32)) / log(theta))
        high = ceil(half * log(65536 / (2 * pi)) / log(theta))
        ramp = ((lane - low) / (high - low)).clamp(0, 1)
        inv = inv * (1 - ramp) + inv / 16 * ramp
    phase = positions[:, None] * inv
    if x.ndim == 3:
        phase = phase[:, None]
    pairs = torch.view_as_complex(x[..., -_ROTARY:].reshape(*x.shape[:-1], half, 2))
    rotated = pairs * torch.polar(torch.ones_like(phase), phase)
    return torch.cat([x[..., :-_ROTARY], torch.view_as_real(rotated).flatten(-2)], dim=-1)


def _pool(x, w, ratio):
    values = F.linear(x, w["attn.compressor.wkv.weight"]).reshape(-1, ratio, w["attn.compressor.ape"].size(-1))
    scores = F.linear(x, w["attn.compressor.wgate.weight"]).reshape_as(values) + w["attn.compressor.ape"]
    if ratio == 4:
        # The first half of each group contributes to its successor.
        previous = F.pad(values[:-1, :, :_HEAD], (0, 0, 0, 0, 1, 0))
        logits = F.pad(scores[:-1, :, :_HEAD], (0, 0, 0, 0, 1, 0), value=-torch.inf)
        values = torch.cat([previous, values[:, :, _HEAD:]], dim=1)
        scores = torch.cat([logits, scores[:, :, _HEAD:]], dim=1)
    latent = _norm((scores.softmax(1) * values).sum(1), w["attn.compressor.norm.weight"])
    return _rotate(latent, torch.arange(0, _T, ratio), True)


def _attention(x, w, ratio):
    pos = torch.arange(_T)
    q = _norm(F.linear(x, w["attn.wq_a.weight"]), w["attn.q_norm.weight"])
    q = F.linear(q, w["attn.wq_b.weight"]).view(_T, 2, _HEAD)
    q = _rotate(_norm(q, None), pos, bool(ratio))
    kv = _norm(F.linear(x, w["attn.wkv.weight"]), w["attn.kv_norm.weight"])
    kv = _rotate(kv, pos, bool(ratio))
    valid = pos[:, None] >= pos
    if ratio:
        kv = torch.cat([kv, _pool(x, w, ratio)])
        ends = torch.arange(ratio, _T + 1, ratio)
        valid = torch.cat([valid, pos[:, None] + 1 >= ends], dim=1)
    scores = (q @ kv.T) * (_HEAD**-0.5)
    sink = w["attn.attn_sink"].view(1, 2, 1).expand(_T, 2, 1)
    scores = scores.masked_fill(~valid[:, None], -torch.inf)
    probs = torch.cat([scores, sink], dim=-1).softmax(-1)
    output = _rotate(probs[..., :-1] @ kv, -pos, bool(ratio))
    parts = [F.linear(output[:, i], proj) for i, proj in enumerate(w["attn.wo_a.weight"].chunk(2))]
    return F.linear(torch.cat(parts, dim=1), w["attn.wo_b.weight"])


def _experts(x, w, tokens, scale):
    scores = F.softplus(F.linear(x, w["ffn.gate.weight"])).sqrt()
    if "ffn.gate.tid2eid" in w:
        ids = w["ffn.gate.tid2eid"][tokens]
    else:
        ids = (scores + w["ffn.gate.bias"]).topk(6).indices
    weights = F.normalize(scores.gather(1, ids), p=1, dim=-1) * scale

    def project(branch, routed):
        def linear(rows, name):
            matrix = w[f"ffn.{branch}.{name}.weight"]
            return F.linear(rows, matrix.to(rows.dtype))

        rows = x.bfloat16() if routed else x
        gate = linear(rows, "w1").clamp(max=10)
        up = linear(rows, "w3").clamp(-10, 10)
        return linear(F.silu(gate) * up, "w2").float()

    # Evaluate all experts densely. No dispatch, fused w13 or token permutation.
    dense = torch.stack([project(f"experts.{i}", True) for i in range(_EXPERTS)], dim=1)
    selected = dense[torch.arange(_T)[:, None], ids]
    routed = (selected * weights[..., None]).sum(1)
    return routed + project("shared_experts", False), ids, weights


def _mix(streams, w, branch):
    name = f"hc_{branch}"
    rows = streams.flatten(1)
    scaled = F.linear(rows, w[f"{name}_fn"]) * torch.rsqrt(rows.square().mean(1, keepdim=True) + _EPS)
    scale, base = w[f"{name}_scale"], w[f"{name}_base"]
    pre = (scaled[:, :4] * scale[0] + base[:4]).sigmoid() + _EPS
    folded = (streams * pre[:, :, None]).sum(1)
    if branch == "head":
        return _norm(folded, w["norm.weight"])
    post = 2 * (scaled[:, 4:8] * scale[1] + base[4:8]).sigmoid()
    # Official Sinkhorn kernel: eps follows the first softmax. The last
    # normalization is over columns, without a final row rescaling.
    matrix = (scaled[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
    matrix = matrix.softmax(-1) + _EPS
    for axis in [-2] + [-1, -2] * 19:
        matrix = matrix / (matrix.sum(axis, keepdim=True) + _EPS)
    residual = matrix.transpose(1, 2) @ streams
    return _norm(folded, w[f"{branch}_norm.weight"]), post[..., None], residual


def _reference(weights, tokens, ratios, scale):
    streams = weights["embed.weight"][tokens, None].expand(-1, 4, -1)
    observed = []
    for i, ratio in enumerate(ratios):
        prefix = f"layers.{i}."
        w = {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)}
        x, post, residual = _mix(streams, w, "attn")
        attention = _attention(x, w, ratio)
        streams = post * attention[:, None] + residual
        x, post, residual = _mix(streams, w, "ffn")
        moe, ids, scores = _experts(x, w, tokens, scale)
        streams = post * moe[:, None] + residual
        observed.append((attention, ids, scores, moe, streams))
    logits = F.linear(_mix(streams, weights, "head"), weights["head.weight"])
    return logits, observed


def _native(model, tokens):
    attention, routes, experts, streams, handles = [], [], [], [], []

    def record(bucket):
        def capture(module, args, output):
            bucket.append(output)

        return capture

    for block in model.layers.values():
        for module, bucket in (
            (block.attention, attention),
            (block.feed_forward.router, routes),
            (block.feed_forward, experts),
            (block, streams),
        ):
            handles.append(module.register_forward_hook(record(bucket)))
    try:
        positions = torch.arange(_T)
        logits = model(tokens, positions=positions, attention_metadata=model._get_attention_metadata(positions))
    finally:
        for handle in handles:
            handle.remove()
    return logits, [(a, r[1], r[0], e, s) for a, r, e, s in zip(attention, routes, experts, streams, strict=True)]


def _build(flavor, source):
    config = _tiny(flavor)
    model = config.build()
    model.init_states(buffer_device=torch.device("cpu"))
    adapter = DeepSeekV4StateDictAdapter(config, None)
    model.load_state_dict(adapter.from_hf(source), strict=True)
    torch.testing.assert_close(adapter.to_hf(model.state_dict()), source, atol=0, rtol=0)
    optimizer = OptimizersContainer.Config(
        optimizers=[
            AdamW.Config(pattern=".*", lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=False, foreach=False)
        ]
    ).build(model_parts=[model])
    context = SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda _: None)
    model._register_optimizer_hooks(optimizer, [model], context)
    return model, optimizer, adapter


def _update(model, optimizer, source, step, ratios, scale):
    optimizer.zero_grad(set_to_none=True)
    # All hash tables see each residue equally often. Their non-exported
    # load-balance biases stay zero. The learned layer's bias changes.
    sequence = (torch.arange(_T + 1) * 11 + 19 * step) % _VOCAB
    tokens, labels = sequence[:-1], sequence[1:]
    last = model.layers["3"]
    probes = {
        "head.weight": model.lm_head.weight,
        "layers.0.ffn.gate.weight": model.layers["0"].feed_forward.router.gate.weight,
        "layers.2.attn.compressor.wkv.weight": model.layers["2"].attention.compressor.wkv.weight,
        "layers.3.attn.compressor.wkv.weight": last.attention.compressor_128.wkv.weight,
        "layers.3.ffn.gate.weight": last.feed_forward.router.gate.weight,
        "layers.3.ffn.shared_experts.w2.weight": last.feed_forward.shared_experts.w2.weight,
    }
    expert_key = "layers.3.ffn.experts.6.w1.weight"
    raw = {k: v.detach().clone().requires_grad_(k in probes or k == expert_key) for k, v in source.items()}
    reference, expected = _reference(raw, tokens, ratios, scale)
    F.cross_entropy(reference, labels).backward()
    logits, observed = _native(model, tokens)
    torch.testing.assert_close(logits.log_softmax(-1), reference.log_softmax(-1), rtol=1e-5, atol=5e-5)
    for i, (actual, target) in enumerate(zip(observed, expected, strict=True)):
        attn, ids, scores, moe, streams = actual
        torch.testing.assert_close(ids, target[1], rtol=0, atol=0)
        torch.testing.assert_close(scores, target[2], rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(attn, target[0], rtol=1e-5, atol=5e-5)
        torch.testing.assert_close(moe, target[3], rtol=1e-5, atol=5e-5)
        torch.testing.assert_close(streams, target[4], rtol=1e-5, atol=1e-4)
        counts = torch.bincount(ids.flatten(), minlength=_EXPERTS)
        assert torch.equal(counts, model.layers[str(i)].feed_forward.router.tokens_per_expert_E)

    loss = F.cross_entropy(logits, labels)
    loss.backward()
    routed = last.feed_forward.routed_experts.w13.weight
    assert routed.grad is not None and torch.isfinite(routed.grad).all()
    gradients = {key: parameter.grad for key, parameter in probes.items()}
    gradients[expert_key] = routed.grad[6, 0]
    for key, grad in gradients.items():
        oracle = raw[key].grad
        assert grad is not None and oracle is not None and oracle.norm() > 0, key
        # The dense oracle uses different reduction orders before the routed
        # bfloat16 projections. Check whole-gradient error even for small gates.
        assert (grad - oracle).norm() <= 0.01 * oracle.norm(), key
    counts = torch.bincount(expected[-1][1].flatten(), minlength=_EXPERTS).float()
    delta = (counts.mean() - counts).sign() * 1e-3
    next_bias = source["layers.3.ffn.gate.bias"] + (delta - delta.mean())
    assert delta.count_nonzero()
    optimizer.step()
    assert not torch.equal(routed[6, 0], raw[expert_key])
    torch.testing.assert_close(last.feed_forward.expert_bias_E, next_bias, rtol=0, atol=0)
    for key, parameter in probes.items():
        assert not torch.equal(parameter, raw[key]), key
        assert optimizer.optimizers[0].state[parameter]["step"].item() == step
    return loss.detach(), logits.detach()


@pytest.mark.parametrize(
    "flavor,ratios,scale",
    [
        ("Flash", (0, 0, 4, 128), 1.5),
        ("Pro", (128, 128, 4, 128), 2.5),
    ],
)
def test_loaded_release_update_and_resume(flavor, ratios, scale, tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(9184)
        weights = _checkpoint(ratios)
        model, opt, adapter = _build(flavor, weights)
        _update(model, opt, weights, 1, ratios, scale)
        path = tmp_path / "after-step-1.pt"
        torch.save({"hf": adapter.to_hf(model.state_dict()), "optimizer": opt.state_dict()}, path)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        restored, resumed, _ = _build(flavor, saved["hf"])
        resumed.load_state_dict(saved["optimizer"])
        _assert_state_matches(restored, resumed, model, opt)
        expected = _update(model, opt, saved["hf"], 2, ratios, scale)
        actual = _update(restored, resumed, saved["hf"], 2, ratios, scale)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_state_matches(restored, resumed, model, opt)
