# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from titaninfra.engine.pretrain import _load_model_spec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_debug_forward_backward():
    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build().cuda()
    model.init_states()
    visits = []
    gates = []
    for name, layer in model.layers.items():
        layer.register_forward_pre_hook(lambda m, args, i=int(name): visits.append((i, id(m.mlp_query))))
        if layer.message_gates is not None:
            for key, gate in layer.message_gates.items():
                gate.register_forward_pre_hook(lambda m, args, i=int(name), k=key: gates.append((len(visits), i, k)))
    pos = torch.arange(16, device="cuda") % 8
    metadata = model._get_attention_metadata(pos)
    tokens = torch.arange(16, device="cuda")
    logits = model(tokens, pos, metadata)
    expected = [0, 1] + [2, 3, 4, 5] * 3 + [6, 7]
    assert visits == [(i, id(model.layers[str(i)].mlp_query)) for i in expected]
    assert gates == [(j + 1, expected[j], k) for j in range(6, 14) for k in ("q", "k", "v", "mlp")]
    logits[8:].square().mean().backward()
    assert model.tok_embeddings.weight.grad[:8].eq(0).all()
    assert model.message_query.grad.abs().sum() > 0
    assert model.layers["2"].attention.rel_proj.grad.abs().sum() > 0
    assert model.layers["2"].attention.wsink.weight.grad.abs().sum() > 0
    with torch.no_grad():
        tokens[:8] += 16
        torch.testing.assert_close(model(tokens, pos, metadata)[8:], logits[8:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_remat_matches_eager():
    from types import SimpleNamespace

    from torchtitan.distributed.activation_remat import FullActivationRematConfig

    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    context = SimpleNamespace(get_optional_mesh=lambda name: None, ep_enabled=False)

    def run(remat):
        torch.manual_seed(123)
        model = cfg.build().cuda()
        model.init_states()
        if remat:
            FullActivationRematConfig().apply(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        model._register_optimizer_hooks(opt, [model], context)
        pos = torch.arange(16, device="cuda") % 8
        out = model(pos, pos, model._get_attention_metadata(pos))
        out.square().mean().backward()
        counts = [layer.feed_forward.router.tokens_per_expert_E.clone() for layer in model.layers.values()]
        assert [c.sum().item() for c in counts] == [32, 32, 96, 96, 96, 96, 32, 32]
        grads = {name: p.grad for name, p in model.named_parameters()}
        opt.step()
        return out.detach(), grads, counts, model.state_dict()

    torch.testing.assert_close(run(True), run(False), rtol=2e-4, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_mini_schedule_and_shared_gradients(monkeypatch):
    from copy import deepcopy
    from dataclasses import replace

    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    mini = MODEL_FLAVORS["Mini"]
    debug = MODEL_FLAVORS["debugmodel"]
    monkeypatch.setitem(
        MODEL_FLAVORS,
        "tiny",
        replace(debug, num_layers=mini.num_layers, loop=mini.loop, block_size=mini.block_size, full_attention_every=6),
    )
    model = _load_model_spec("inkling2_loop", "tiny").build().cuda()
    model.init_states()
    pos = torch.arange(16, device="cuda") % 8
    metadata = model._get_attention_metadata(pos)
    visits = []
    snapshots = []
    messages = []
    for i, layer in model.layers.items():
        layer.register_forward_pre_hook(lambda m, args, i=int(i): visits.append(i))
    model.layers["17"].register_forward_hook(lambda m, args, out: snapshots.append((out[-1], out[0])))
    model.layers["6"].register_forward_pre_hook(
        lambda m, args, kw: messages.append(kw["messages_TQD"]), with_kwargs=True
    )
    out = model(pos, pos, metadata)
    assert visits == list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    assert messages[0] is None
    for (snapshot, partial), msg in zip(snapshots[:2], messages[1:], strict=True):
        normalized = partial * torch.rsqrt(partial.square().mean(-1, keepdim=True) + model.eps)
        torch.testing.assert_close(msg, ((snapshot + normalized) / 2)[:, None, :].expand_as(msg))
    out.square().mean().backward()
    layer = model.layers["6"]
    grads = {name: p.grad for name, p in layer.named_parameters()}
    model.zero_grad(set_to_none=True)
    copies = [deepcopy(layer) for _ in range(3)]
    calls = iter(copies)
    monkeypatch.setattr(layer, "forward", lambda *a, **kw: next(calls)(*a, **kw))
    independent = model(pos, pos, metadata)
    torch.testing.assert_close(independent, out)
    independent.square().mean().backward()
    for name, g in grads.items():
        pieces = [copy.get_parameter(name).grad for copy in copies]
        torch.testing.assert_close(g, sum(piece for piece in pieces if piece is not None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
def test_three_pass_hf_decoder_parity():
    pytest.importorskip("transformers", minversion="5.25.0")
    from torchtitan.tools.utils import set_default_dtype
    from transformers import AutoConfig, AutoModelForCausalLM

    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    shape = MODEL_FLAVORS["debugmodel"]
    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    hf = AutoConfig.for_model(
        "inkling2_loop_text",
        hidden_size=shape.dim,
        num_hidden_layers=shape.num_layers,
        n_layers_per_attn_res_block=shape.block_size,
        moe_intermediate_size=shape.expert_hidden_dim,
        n_routed_experts=shape.num_experts,
        num_experts_per_tok=shape.top_k,
        vocab_size=shape.vocab_size,
        unpadded_vocab_size=shape.output_vocab_size,
        eos_token_id=2003,
        layer_types=[
            "hybrid" if (i + 1) % shape.full_attention_every == 0 else "hybrid_sliding" for i in range(shape.num_layers)
        ],
        sliding_window_size=shape.sliding_window,
        d_rel=shape.d_rel,
        rel_extent=shape.rel_extent,
        log_scaling_n_floor=shape.log_scaling_n_floor,
        loop_layer_index_start=shape.loop.start,
        loop_layer_index_end=shape.loop.end,
        loop_gate_rank=shape.message_gate_rank,
        loop_num_passes=shape.loop.passes,
        use_cache=False,
        **{
            prefix + key: value
            for prefix in ("", "swa_")
            for key, value in (
                ("num_attention_heads", shape.num_heads),
                ("num_key_value_heads", shape.num_kv_heads),
                ("head_dim", shape.head_dim),
            )
        },
    )
    torch.manual_seed(42)
    ref = AutoModelForCausalLM.from_config(
        hf, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
    )
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if name.endswith(".query"):
                param.normal_(std=0.07)
    with set_default_dtype(torch.bfloat16):
        native = cfg.build()
    adapter = native.state_dict_adapter_cls(cfg, None)

    def convert(state):
        return adapter.from_hf({k.replace("model.", "model.language_model.", 1): t for k, t in state.items()})

    weights = convert(ref.state_dict())
    assert weights.keys() == {k for k in native.state_dict() if not k.startswith("vision_encoder.")}
    native.load_state_dict({**native.state_dict(), **weights}, strict=True)
    ref.cuda()
    native.cuda()
    pos = torch.arange(13, device="cuda")
    ids = 1 + 23 * pos
    expected = ref(input_ids=ids[None]).logits[0]
    actual = native(ids, pos, native._get_attention_metadata(pos))
    diff = (actual.detach().float() - expected.detach().float()).norm() / expected.detach().float().norm()
    matches = (expected.argmax(-1) == actual.argmax(-1)).sum().item()
    for logits in (actual, expected):
        torch.nn.functional.cross_entropy(logits, ids.roll(-1)).backward()
    gradients = convert({name: p.grad for name, p in ref.named_parameters()})
    errors = {}
    for name, grad in gradients.items():
        norm = grad.float().norm().item()
        delta = (native.get_parameter(name).grad.float() - grad.float()).norm().item()
        if norm == 0:
            assert delta == 0, name
        else:
            errors[name] = delta / norm
    print(
        f"logit L2={diff.item():.6f}, top-1={matches}/13, gradients={len(gradients)}, max L2={max(errors.values()):.6f}"
    )
    assert diff <= 0.016 and matches == 13
    assert all(e <= 0.0625 for e in errors.values()), sorted(errors.items(), key=lambda item: -item[1])[:5]
