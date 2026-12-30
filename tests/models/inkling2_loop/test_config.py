from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig

from tests.conftest import make_test_train_config
from titaninfra.engine.pretrain import _apply_moe_config, _load_model_spec


def test_mini_spec():
    cfg = _load_model_spec("inkling2_loop", "Mini")
    assert (len(cfg.layers), cfg.loop.start, cfg.loop.end, cfg.loop.passes) == (24, 6, 18, 3)
    assert {layer.feed_forward.num_experts for layer in cfg.layers} == {128}
    assert [i for i, layer in enumerate(cfg.layers) if layer.message_gate is not None] == list(range(6, 18))
    assert (cfg.vocab_size, cfg.lm_head.out_features) == (201024, 200058)
    assert cfg.layers[6].feed_forward.router.top_k == 8
    assert cfg.layers[6].message_gate.down_proj.out_features == 64
    assert [i for i, layer in enumerate(cfg.layers) if layer.attention.inner_attention.is_full_attention] == [
        5,
        11,
        17,
        23,
    ]
    with pytest.raises(FrozenInstanceError):
        cfg.loop.start = 7
    with pytest.raises(ValueError, match="loop|core"):
        replace(cfg, loop=replace(cfg.loop, end=25))
    with pytest.raises(ValueError, match="top_k"):
        _apply_moe_config(cfg, None, 4)
    with pytest.raises(KeyError):
        _load_model_spec("inkling2_loop", "Small")
    with pytest.raises(ValueError, match="seq_len"):
        _load_model_spec("inkling2_loop", "Mini", seq_len=1048577)


def test_hsdp_with_standard_ep():
    topology = ParallelismConfig(data_parallel_shard_degree=2, data_parallel_replicate_degree=2, expert_parallel_degree=2)
    cfg = _load_model_spec("inkling2_loop", "Mini", parallelism=topology)
    assert cfg.layers[6].feed_forward.routed_experts.w13.group_size == 128
    with pytest.raises(ValueError, match="EP"):
        _load_model_spec("inkling2_loop", "Mini", parallelism=replace(topology, expert_parallel_degree=4))


def test_native_validation_uses_the_actual_flavor_expert_count():
    topology = ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8)
    with pytest.raises(ValueError, match=r"model\.ep=8.*4 experts"):
        _load_model_spec("inkling2_loop", "debugmodel", parallelism=topology)


@pytest.mark.parametrize("axis", ["tensor", "context", "pipeline"])
def test_unsupported_topology(axis):
    name = axis + "_parallel_degree"
    with pytest.raises(ValueError, match="inkling2_loop requires .*pp=1"):
        _load_model_spec("inkling2_loop", "Mini", parallelism=ParallelismConfig(**{name: 2}))


def test_raw_and_normalized_loop():
    cfg = _load_model_spec("inkling2_loop", "Mini")
    raw = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False)
    normalized = dict(loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, loop_gate_rank=64)
    cfg.validate_text_config(dict(loop_config=raw))
    cfg.validate_text_config(normalized)
    for invalid in [
        dict(loop_config=raw, loop_num_passes=2),
        dict(loop_config=dict(raw, is_varloop=True)),
        dict(normalized, loop_layer_index_end=17),
        {},
    ]:
        with pytest.raises(ValueError):
            cfg.validate_text_config(invalid)


@pytest.mark.parametrize("key", ["rms_norm_eps", "mlp_gate_softcap", "mlp_up_softcap", "final_logit_softcapping"])
def test_checkpoint_stability_settings_must_match_the_decoder(key):
    cfg = _load_model_spec("inkling2_loop", "Mini")
    header = {
        "loop_config": dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False),
        "rms_norm_eps": 1e-6,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0,
    }
    cfg.validate_text_config(header)
    with pytest.raises(ValueError, match=key):
        cfg.validate_text_config({**header, key: header[key] * 2})


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_block_mix_rmsnorm_keeps_fp32_until_output_and_backpropagates(dtype):
    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    norm = cfg.layers[0].attention_norm.build().bfloat16()
    width = norm.weight.numel()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, width))
    x = (torch.linspace(-1, 1, width) * torch.tensor([[1e-4], [1.0], [1000.0]])).to(dtype).requires_grad_()
    actual = norm(x)
    promoted = x.float()
    normalized = promoted * torch.rsqrt(promoted.square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized * norm.weight.float()).to(dtype)
    assert actual.dtype == dtype and torch.equal(actual, expected)
    params = (x, norm.weight)
    grads = torch.autograd.grad(actual.sum(), params)
    reference = torch.autograd.grad(expected.sum(), params)
    for left, right in zip(grads, reference, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_different_message_or_block_norm_epsilon_is_rejected():
    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    block = cfg.layers[cfg.loop.start]
    for name in ("attention_norm", "ffn_norm", "message_gate"):
        layers = list(cfg.layers)
        layers[cfg.loop.start] = replace(block, **{name: replace(getattr(block, name), eps=1e-3)})
        with pytest.raises(ValueError, match="RMS normalization"):
            replace(cfg, layers=layers)


def test_adapter():
    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build()
    model.init_states()
    model.layers["0"].feed_forward.expert_bias_E.fill_(0.5)
    adapter = model.state_dict_adapter_cls(cfg, None)
    sd = model.state_dict()
    hf = adapter.to_hf(sd)
    assert "model.language_model.message_input.query" in hf
    assert "lm_head.weight" in hf
    assert hf["model.language_model.layers.0.mlp.gate.e_score_correction_bias"].eq(0.5).all()
    torch.testing.assert_close(adapter.from_hf(hf), sd)


def test_compile_switch():
    cfg = _load_model_spec("inkling2_loop", "Mini", enable_compile=False)
    assert cfg.local_compile.regions == []
    cfg = _load_model_spec("inkling2_loop", "Mini", enable_compile=True)
    assert "inkling2_block_mix" in cfg.local_compile.regions
    from torchtitan.distributed.local_compile import LocalCompileConfig

    try:
        cfg.local_compile.apply()
    finally:
        LocalCompileConfig().apply()


def test_loss_vocab_and_chunks():
    from types import SimpleNamespace

    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

    from titaninfra.engine._pretrain_helpers import _build_loss_config, _loss_vocab_size

    cfg = _load_model_spec("inkling2_loop", "Mini")
    assert _loss_vocab_size(cfg) == 200058
    assert _loss_vocab_size(SimpleNamespace(vocab_size=99)) == 99
    ce, chunked = [
        _build_loss_config(
            make_test_train_config(chunked_loss=c, loss_num_chunks=2 if c else 1),
            ChunkedLossWrapper,
            CrossEntropyLoss,
            global_vocab_size=_loss_vocab_size(cfg),
        ).build()
        for c in (False, True)
    ]
    assert ce.global_vocab_size == chunked.loss_fn.global_vocab_size == 200058
    labels = torch.tensor([200057, 0, 5, 2])
    head = replace(cfg.lm_head, in_features=4).build()
    head.init_states()
    x = torch.randn(4, 4, requires_grad=True)
    chunked.set_lm_head(head)
    logits = head(x)
    torch.testing.assert_close(logits, torch.cat([head(chunk) for chunk in x.chunk(2)]))
    loss, _ = ce(logits, labels)
    expected = torch.autograd.grad(loss, (x, head.weight))
    observed, _ = chunked(x, labels)
    observed.backward()
    torch.testing.assert_close(observed, loss)
    torch.testing.assert_close((x.grad, head.weight.grad), expected)
    with pytest.raises(IndexError):
        ce(logits, labels + 1)


def test_mini_flops_and_revision():
    cfg = _load_model_spec("inkling2_loop", "Mini")
    with torch.device("meta"):
        model = cfg.build()
    assert cfg.reference_revision == "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
    assert cfg.effective_layers == 48
    total, active = cfg.get_parameter_counts(model)
    assert total == sum(p.numel() for p in model.parameters())
    assert active == total - 24 * (128 - 8) * 3 * 1152 * 2304
    params = active - model.tok_embeddings.weight.numel() + model.message_query.numel()
    params -= sum(p.numel() for p in model.vision_encoder.parameters())
    for i in range(6, 18):
        layer = model.layers[str(i)]
        params += 2 * (sum(p.numel() for p in layer.parameters()) - (128 - 8) * 3 * 1152 * 2304) - sum(
            p.numel() for p in layer.message_gates.parameters()
        )
    estimate = cfg.build_flops_estimator(model, seq_len=4)
    batch = {"positions": torch.arange(4), "padding_mask": torch.tensor([False, False, False, True])}
    assert estimate(batch) == 6 * params * 3 + 48 * 6 * 24 * 256 * 6


@pytest.mark.parametrize("backend", ["standard", "deepep"])
def test_mini_dispatch_uses_the_routed_width_on_every_physical_layer(backend):
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from titaninfra.engine.pretrain import _apply_moe_comm_backend
    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

    topology = ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8)
    original = _load_model_spec("inkling2_loop", "Mini", parallelism=topology)
    cfg = _apply_moe_comm_backend(original, backend, local_batch_size=2, seq_len=128, cp=1, tp=1, ep=8)
    assert len(cfg.layers) == 24 and cfg.effective_layers == 48
    for old, layer in zip(original.layers, cfg.layers, strict=True):
        experts = layer.feed_forward.routed_experts
        dispatcher = experts.token_dispatcher
        assert type(old.feed_forward.routed_experts.token_dispatcher) is AllToAllTokenDispatcher.Config
        assert (dispatcher.num_experts, dispatcher.top_k) == (128, 8)
        assert experts.w13.in_features == experts.w2.out_features == 2304
        assert experts.w13.out_features == experts.w2.in_features == 1152
        if backend == "deepep":
            assert type(dispatcher) is GroupUniformDeepEPTokenDispatcher.Config
            assert (dispatcher.hidden_dim, dispatcher.num_max_tokens_per_rank) == (2304, 256)
        else:
            assert type(dispatcher) is AllToAllTokenDispatcher.Config
        assert experts.w13 is old.feed_forward.routed_experts.w13
        assert layer.feed_forward.router is old.feed_forward.router


def test_mini_debug_width_rejects_deepep_before_buffer_allocation():
    from titaninfra.engine.pretrain import _apply_moe_comm_backend

    cfg = _load_model_spec("inkling2_loop", "debugmodel", parallelism=ParallelismConfig(expert_parallel_degree=2))
    options = dict(local_batch_size=1, seq_len=16, cp=1, tp=1, ep=2)
    with pytest.raises(ValueError, match="ep_backend='deepep'.*multiple of 256.*hidden_dim=64.*'standard'"):
        _apply_moe_comm_backend(cfg, "deepep", **options)
    assert _apply_moe_comm_backend(cfg, "standard", **options).layers[0].feed_forward.num_experts == 4


def test_reject_attention_and_loop_overrides():
    cfg = _load_model_spec("inkling2_loop", "Mini")
    with pytest.raises(ValueError, match="inkling2_loop.*attn_backend='varlen'"):
        _load_model_spec("inkling2_loop", "Mini", attn_backend="varlen")
    with pytest.raises(ValueError, match="requires flex attention"):
        cfg.validate_training_config(seq_len=2048, attn_backend="varlen", enable_compile=False)
    with pytest.raises(ValueError, match="passes"):
        replace(cfg, loop=replace(cfg.loop, passes=2))


@pytest.mark.parametrize("chunked", [True, False])
def test_validate_before_compiled_loss(chunked):
    from types import SimpleNamespace

    from titaninfra.data.multimodal.mm_collate import MMCollator
    from titaninfra.data.token_collators import _CheckedCollator, _FlatTokenCollator

    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"<|image_pad|>": 1, "<|video_pad|>": 2, "<|vision_start|>": 3, "<|vision_end|>": 4}
    )
    kwargs = dict(num_tokens_per_microbatch=4, max_context_length=4, pad_id=0)
    inputs = {"input": torch.tensor([201023, 1, 2])}
    for base in (_FlatTokenCollator(**kwargs), MMCollator(tokenizer, **kwargs)):
        collate = _CheckedCollator(base, 200058)
        output = collate([(inputs, torch.tensor([0, 200057, -100]))])
        assert output.labels.tolist() == [0, 200057, -100, -100]
        for label in [-1, 200058, 201023]:
            with pytest.raises(ValueError, match="200058"):
                collate([(inputs, torch.tensor([0, label, -100]))])


@pytest.mark.parametrize("freeze", [True, False])
def test_zero_balance_coeff(freeze):
    from pydantic import ValidationError

    from titaninfra.config import ModelConfig

    kwargs = dict(
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="none",
        compile=False,
        freeze_expert_bias=freeze,
    )
    with pytest.raises(ValidationError, match="freeze_expert_bias=True"):
        ModelConfig(name="inkling2_loop/Mini", moe_load_balance_coeff=0, **kwargs)
    assert ModelConfig(name="inkling2_loop/Mini", **kwargs).flavor == "Mini"
    assert ModelConfig(name="inkling2_loop/debugmodel", **kwargs).flavor == "debugmodel"
    with pytest.raises(ValidationError, match="moe_load_balance_coeff.*MoE"):
        ModelConfig(name="qwen3/8B", moe_load_balance_coeff=0, **kwargs)


def test_invalid_hf_assets(tmp_path):
    from titaninfra.models.inkling2_loop import Inkling2StateDictAdapter

    cfg = _load_model_spec("inkling2_loop", "Mini")
    (tmp_path / "config.json").write_text('{"text_config":{"loop_config":{"is_varloop":true}}}')
    with pytest.raises(ValueError, match="is_varloop"):
        Inkling2StateDictAdapter(cfg, str(tmp_path))
