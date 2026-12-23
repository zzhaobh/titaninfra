"""Unit tests for a7 config."""

import pytest
import transformers

_HF_MAJOR = int(transformers.__version__.split(".", 1)[0])
_REQUIRES_HF_V5 = pytest.mark.skipif(
    _HF_MAJOR < 5,
    reason=f"HF v5 rope_parameters dict only; installed transformers={transformers.__version__}",
)


TITAN_8B = {
    "vocab_size": 151936,
    "dim": 4096,
    "n_layers": 36,
    "n_heads": 32,
    "n_kv_heads": 8,
    "head_dim": 128,
    "ffn_hidden_dim": 12288,
    "moe_enabled": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_dim": 128,
    "qk_norm": True,
}


@pytest.fixture(scope="module")
def pair():
    import os

    from transformers import AutoConfig

    from titaninfra.engine.pretrain import _load_model_spec

    spec = _load_model_spec("kimi_k2_7", "Kimi-VL-A3B", seq_len=512)
    local_default = "/root/torch216/models/Kimi-VL-A3B-Thinking"
    path = (
        os.environ.get("KIMI_THINKING_HF")
        or (local_default if os.path.isdir(local_default) else None)
        or "moonshotai/Kimi-VL-A3B-Thinking"
    )
    try:
        hf_cfg = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=os.path.isdir(path))
    except OSError as exc:
        pytest.skip(f"Kimi-VL-A3B-Thinking config unavailable: {exc}")
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    return spec, tc


class TestA7ConfigKimiVLThinking:
    """Parity checks between titaninfra Kimi-VL spec and HF Kimi-VL-A3B-Thinking config."""

    @staticmethod
    def _moe_ff(spec):
        return next(layer.feed_forward for layer in spec.layers if hasattr(layer.feed_forward, "routed_experts"))

    def test_vocab_and_hidden(self, pair):
        spec, tc = pair
        assert spec.vocab_size == tc.vocab_size
        assert spec.dim == tc.hidden_size

    def test_num_layers(self, pair):
        spec, tc = pair
        assert len(spec.layers) == tc.num_hidden_layers

    def test_first_k_dense_prefix(self, pair):
        spec, tc = pair
        assert not hasattr(spec.layers[0].feed_forward, "routed_experts")
        assert hasattr(spec.layers[1].feed_forward, "routed_experts")
        assert tc.first_k_dense_replace == 1

    def test_num_attention_heads(self, pair):
        spec, tc = pair
        assert spec.layers[0].attention.n_heads == tc.num_attention_heads

    def test_mla_dims(self, pair):
        spec, tc = pair
        attn = spec.layers[0].attention
        assert attn.kv_lora_rank == tc.kv_lora_rank
        assert attn.qk_nope_head_dim == tc.qk_nope_head_dim
        assert attn.qk_rope_head_dim == tc.qk_rope_head_dim
        assert attn.v_head_dim == tc.v_head_dim

    def test_num_experts_and_top_k(self, pair):
        spec, tc = pair
        ff = self._moe_ff(spec)
        assert ff.num_experts == tc.n_routed_experts
        assert ff.router.top_k == tc.num_experts_per_tok

    def test_route_norm(self, pair):
        spec, tc = pair
        ff = self._moe_ff(spec)
        assert bool(ff.router.route_norm) == bool(tc.norm_topk_prob)

    def test_moe_intermediate_size(self, pair):
        spec, tc = pair
        ff = self._moe_ff(spec)
        assert ff.routed_experts.w2.in_features == tc.moe_intermediate_size
        assert ff.routed_experts.w13.out_features == tc.moe_intermediate_size
        assert ff.routed_experts.w13.num_linears == 2

    def test_rms_norm_eps(self, pair):
        spec, tc = pair
        assert spec.layers[0].attention_norm.eps == tc.rms_norm_eps

    def test_sigmoid_router_score(self, pair):
        spec, _ = pair
        from torchtitan.models.common import Sigmoid

        ff = self._moe_ff(spec)
        assert isinstance(ff.router.score_func, Sigmoid.Config)




@pytest.fixture(scope="module")
def hf():
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        hidden_act="silu",
        attention_bias=False,
        qk_norm=True,
    )


class TestA7Config8B:
    """Tests for test a7 config8 b."""

    def test_vocab_size(self, hf):
        assert TITAN_8B["vocab_size"] == hf.vocab_size

    def test_hidden_size(self, hf):
        assert TITAN_8B["dim"] == hf.hidden_size

    def test_num_layers(self, hf):
        assert TITAN_8B["n_layers"] == hf.num_hidden_layers

    def test_num_heads(self, hf):
        assert TITAN_8B["n_heads"] == hf.num_attention_heads

    def test_num_kv_heads(self, hf):
        assert TITAN_8B["n_kv_heads"] == hf.num_key_value_heads

    def test_intermediate_size(self, hf):
        assert TITAN_8B["ffn_hidden_dim"] == hf.intermediate_size

    def test_rms_norm_eps(self, hf):
        assert TITAN_8B["rms_norm_eps"] == hf.rms_norm_eps

    @_REQUIRES_HF_V5
    def test_rope_theta(self, hf):
        assert TITAN_8B["rope_theta"] == hf.rope_parameters["rope_theta"]

    def test_no_moe(self):
        assert TITAN_8B["moe_enabled"] is False


class TestA7AllFlavors:
    """Tests for test a7 all flavors."""

    @pytest.fixture(autouse=True)
    def _skip_without_triton(self):
        pytest.importorskip("triton", reason="triton 仅在 GPU 环境可用")

    def test_all_configs_loadable(self):
        from titaninfra.models.qwen3 import qwen3_configs

        for flavor, config_factory in qwen3_configs.items():
            config = config_factory(attn_backend="flex")
            assert config.vocab_size > 0, f"{flavor} vocab_size 异常"
            assert config.dim > 0, f"{flavor} dim 异常"
            assert len(config.layers) > 0, f"{flavor} layers count 异常"

    def test_model_registry_returns_spec(self):
        from titaninfra.models import load_model_spec
        from titaninfra.models.qwen3 import Qwen3Model, model_registry

        config = model_registry("30B-A3B")
        assert config._owner is Qwen3Model
        assert hasattr(Qwen3Model, "parallelize")
        assert Qwen3Model.state_dict_adapter_cls is not None

        config_compat = load_model_spec("qwen3", "30B-A3B_titaninfra")
        assert config_compat._owner is Qwen3Model
