"""Qwen2.5 forward and SP-declaration regressions."""

import pytest

pytest.importorskip("torchtitan")


def test_forward_accepts_engine_padding_and_aux_loss_kwargs():
    """The training engine forwards both upstream keyword arguments."""
    import torch

    from titaninfra.models.qwen2_5 import model_registry

    cfg = model_registry("debugmodel")
    model = cfg.build()
    model.init_states(buffer_device=torch.device("cpu"))
    seq_len = 16
    tokens = torch.randint(0, cfg.vocab_size, (seq_len,))
    positions = torch.arange(seq_len)
    inner_attention = cfg.layers[0].attention.inner_attention.build()
    metadata = cfg.layers[0].attention.inner_attention.build_attention_metadata(positions)
    masks = {type(inner_attention): metadata}
    padding_mask = torch.zeros(seq_len, dtype=torch.bool)
    aux_loss_denominators = torch.ones(1)
    with torch.no_grad():
        logits = model(
            tokens,
            positions,
            masks,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
    assert logits.shape == (seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_enable_sp_is_derived_from_real_parallelism():
    """SP declarations must differ when the real topology enables SP."""
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models.qwen2_5 import model_registry

    def norm_tp(enable_sp):
        parallelism = ParallelismConfig(
            tensor_parallel_degree=2,
            data_parallel_shard_degree=2,
            enable_sequence_parallel=enable_sp,
        )
        cfg = model_registry("debugmodel", parallelism=parallelism)
        root = cfg.norm.sharding_config.state_shardings["weight"].local_type
        layer = cfg.layers[0].attention_norm.sharding_config.state_shardings["weight"].local_type
        attention = cfg.layers[0].attention.sharding_config.input_shardings["x_TD"].local_type
        return root, layer, attention

    sp_on = norm_tp(True)
    sp_off = norm_tp(False)
    assert sp_on != sp_off
    for root, layer, _ in (sp_on, sp_off):
        assert root == layer


def test_32b_hf_meta():
    import torch

    from titaninfra.models.qwen2_5 import model_registry
    from titaninfra.models.qwen2_5.state_dict_adapter import Qwen2_5StateDictAdapter

    cfg = model_registry("32B-Instruct")
    with torch.device("meta"):
        model = cfg.build()
    state = model.state_dict()
    adapter = Qwen2_5StateDictAdapter(cfg, hf_assets_path=None)
    hf = adapter.to_hf(dict(state))
    assert len(cfg.layers) == 64
    assert hf["model.embed_tokens.weight"].shape == hf["lm_head.weight"].shape == (152064, 5120)
    for i in range(64):
        prefix = f"model.layers.{i}."
        for key, width in (("q", 5120), ("k", 1024), ("v", 1024)):
            assert hf[prefix + f"self_attn.{key}_proj.weight"].shape == (width, 5120)
            assert hf[prefix + f"self_attn.{key}_proj.bias"].shape == (width,)
        assert hf[prefix + "mlp.gate_proj.weight"].shape == (27648, 5120)
    restored = adapter.from_hf(hf)
    assert {k: v.shape for k, v in restored.items()} == {k: v.shape for k, v in state.items()}


def test_stratos_rope():
    import torch

    from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, TrainConfig
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.models.qwen2_5 import model_registry

    model = ModelConfig(
        name="qwen2_5/32B-Instruct_titaninfra",
        param_dtype="fp32",
        dtype="bf16",
        compile=False,
        ac_mode="full",
        dp_shard=8,
        dp_replicate=1,
        cp=4,
        attn_backend="flex",
        attn_mask_type="block_causal",
    )
    train = TrainConfig(
        seq_len=36864,
        local_batch_size=4,
        global_batch_size=64,
        optimizer=AdamWConfig(
            state_dtype="fp32",
            lr=5e-6,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
        ),
        max_grad_norm=0.1,
        scheduler=CosineSchedulerConfig(
            warmup_ratio=0.1,
            min_lr_ratio=0.1,
        ),
    )
    spec = build_model_spec(model, train)
    assert spec.max_context_length == 36864 and len(spec.layers) == 64
    positions = torch.tensor([0, 32767, 32768, 36863])
    q = torch.ones(4, 40, 128)
    k = torch.ones(4, 8, 128)
    rope = spec.layers[0].attention.rope.build()
    rotated = rope(q, k, positions=positions)
    assert rope.cache.shape == (36864, 256)
    for layer in spec.layers:
        config = layer.attention.rope
        assert config.max_context_length == 36864
        assert config.theta == 1000000.0 and config.scaling is None
    for flavor in ("32B-Instruct", "7B-Instruct"):
        fresh = model_registry(flavor)
        assert fresh.max_context_length == 32768
        assert all(layer.attention.rope.max_context_length == 32768 for layer in fresh.layers)
    base = model_registry("32B-Instruct").layers[0].attention.rope.build()
    low = base(q[:2], k[:2], positions=positions[:2])
    for actual, expected in zip(rotated, low, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual[:2], expected, rtol=0, atol=0)
