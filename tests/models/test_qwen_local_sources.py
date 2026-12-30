"""Exercise the local Qwen flavors against the shared TorchTitan base and common classes."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.attention import DeterministicVarlenInnerAttention, FlexInnerAttention
from torchtitan.models.common.attention.gdn import GDN, InnerGDN
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.multimodal import MultimodalModel

from titaninfra.models import qwen3, qwen3_5
from titaninfra.models.qwen3_5.model import GatedDeltaKernel
from titaninfra.models.qwen3_5.rope import get_mrope_config

FAMILIES = {
    "qwen3": ("qwen3", 10),
    "qwen3_5": ("qwen3_5", 20),
    "qwen3_6": ("qwen3_5", 4),
    "qwen3_8": ("qwen3_5", 4),
    "qwen3_8_flash_next": ("qwen3_8_flash_next", 4),
    "qwen4": ("qwen3_8_flash_next", 2),
}


@pytest.mark.parametrize("family", FAMILIES)
def test_pinned_flavors_use_local_owners_and_one_shared_type_tree(family):
    package = import_module(f"titaninfra.models.{family}")
    flavors = import_module(f"{package.__name__}.flavors")
    owner, count = FAMILIES[family]
    assert package.MODEL_FLAVORS is flavors.MODEL_FLAVORS
    assert len(package.MODEL_FLAVORS) == count
    assert Path(flavors.__file__).resolve().parent == Path(package.__file__).resolve().parent
    for name, (_, capacity) in package.MODEL_FLAVORS.items():
        with torch.device("meta"):
            spec = package.build_model_config(name, seq_len=128)
        assert isinstance(spec, BaseModel.Config)
        assert spec.max_context_length == 128
        assert spec._owner.__module__ == f"titaninfra.models.{owner}.model"
        assert spec._owner.state_dict_adapter_cls.__module__ == f"titaninfra.models.{owner}.state_dict_adapter"
        assert spec.first_full_attention.rope.max_context_length == 128
        for invalid in (0, capacity + 1):
            with pytest.raises(ValueError, match="seq_len"):
                package.build_model_config(name, seq_len=invalid)


def test_qwen3_legacy_initialization_tied_head_and_checkpoint_rope():
    with torch.device("meta"):
        legacy = qwen3.qwen3_configs["debugmodel"](attn_backend="flex", seq_len=128)
        native = qwen3.build_model_config("debugmodel", seq_len=128)
        assert legacy._owner is native._owner is qwen3.Qwen3Model
        left, right = legacy.build(), native.build()
    assert left.lm_head.weight is left.tok_embeddings.weight
    assert right.lm_head.weight is right.tok_embeddings.weight
    assert {k: v.shape for k, v in left.state_dict().items()} == {k: v.shape for k, v in right.state_dict().items()}
    assert get_mrope_config(legacy) is None
    assert qwen3.model_registry("235B-A22B").first_full_attention.rope.theta == 5_000_000
    assert qwen3.build_model_config("235B-A22B").first_full_attention.rope.theta == 1_000_000
    for make, expected_aux in ((qwen3.model_registry, False), (qwen3.build_model_config, True)):
        block = make("debugmodel_moe").layers[0]
        assert isinstance(block.feed_forward, MoE.Config)
        assert (block.feed_forward.router.aux_loss is not None) is expected_aux


def test_qwen35_public_names_preserve_legacy_layout_and_expose_all_upstream_structures():
    mapping = qwen3_5.REGISTRY_FLAVORS
    assert len(mapping) == 30
    assert set(mapping.values()) == set(qwen3_5.MODEL_FLAVORS)
    for name in qwen3_5.qwen3_5_configs:
        assert mapping[name] == mapping[f"{name}_mm"] == f"{name}_mm"
        assert mapping[f"{name}-text"] == name
    old = qwen3_5.model_registry("debugmodel")
    text = qwen3_5.model_registry("debugmodel-text")
    vision = qwen3_5.model_registry("debugmodel_mm")
    assert old._owner is vision._owner is qwen3_5.Qwen35MultimodalModel
    assert text._owner is qwen3_5.Qwen35Model
    assert isinstance(old.vision_encoder.block.attn.inner_attention, FlexInnerAttention.Config)
    assert isinstance(vision.vision_encoder.block.attn.inner_attention, DeterministicVarlenInnerAttention.Config)
    assert isinstance(old.layers[0].attention.inner_attention, GatedDeltaKernel.Config)
    assert old.layers[0].attention.key_head_dim == 64
    assert text.layers[0].attention.key_head_dim == vision.layers[0].attention.key_head_dim == 128
    for spec in (text, vision):
        assert isinstance(spec.layers[0].attention, GDN.Config)
        assert isinstance(spec.layers[0].attention.inner_attention, InnerGDN.Config)
        assert get_mrope_config(spec) is spec.layers[3].attention.rope
        adapter = spec._owner.state_dict_adapter_cls(spec, None)
        assert adapter.hf_language_model_prefix == ("model" if spec is text else "model.language_model")
    old = qwen3_5.model_registry("0.8B")
    assert old.hf_tie_word_embeddings and not old.enable_weight_tying
    assert qwen3_5.enable_mtp(old).enable_weight_tying
    assert qwen3_5.model_registry("0.8B-text").enable_weight_tying
    with pytest.raises(KeyError):
        qwen3_5.model_registry("0.8B-text_mm")


def test_qwen36_and_qwen38_share_real_qwen35_factories():
    from titaninfra.models import qwen3_6, qwen3_8

    for package in (qwen3_6, qwen3_8):
        for name in ("debugmodel", "debugmodel_moe", "27B"):
            assert package.MODEL_FLAVORS[name][0] is qwen3_5.MODEL_FLAVORS[name + "_mm"][0]
            assert isinstance(package.model_registry(name), MultimodalModel.Config)
    assert qwen3_6.model_registry("35B-A3B")._owner is qwen3_5.Qwen35MultimodalModel
    massive = qwen3_8.model_registry("2.4T-A95B")
    assert massive._owner is qwen3_5.Qwen35Model
    assert (len(massive.layers), massive.dim) == (92, 8192)


@pytest.mark.parametrize("legacy", [False, True])
def test_qwen35_decay_and_expert_initialization_follow_the_selected_recipe(legacy):
    spec = qwen3_5.model_registry("debugmodel_moe" if legacy else "debugmodel_moe_mm")
    layer = spec.layers[1]
    decay = torch.nn.Parameter(torch.empty(8))
    projection = torch.empty(2, 2, 8, 4)
    expected = torch.empty_like(projection)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(11)
        layer.attention.param_init["A_log"](decay)
        layer.feed_forward.routed_experts.w13.param_init["weight"](projection)
        torch.random.default_generator.manual_seed(11)
        expected_decay = torch.empty_like(decay).uniform_(1e-6 if legacy else 0.01, 16.0).log_()
        torch.nn.init.trunc_normal_(expected[:, 0], std=0.02)
        torch.nn.init.trunc_normal_(expected[:, 1], std=0.01 if legacy else 0.02)
    assert torch.equal(decay, expected_decay)
    assert torch.equal(projection, expected)


@pytest.mark.parametrize("with_mtp", [False, True])
@pytest.mark.parametrize("previous_tap", [False, True], ids=["recurrent_state", "conv_history"])
def test_legacy_gdn_separates_packed_documents_with_or_without_prediction(with_mtp, previous_tap):
    spec = qwen3_5.model_registry("debugmodel", seq_len=8)
    spec = replace(spec, layers=spec.layers[-2:])
    if with_mtp:
        spec = qwen3_5.enable_mtp(spec)
    with torch.device("meta"):
        model = spec.build()
    kernel = model.layers["0"].attention.inner_attention
    assert isinstance(kernel, GatedDeltaKernel)
    current = torch.zeros(1, 1, kernel.conv_kernel_size)
    current[0, 0, -1] = 1.0
    value_tap = current.roll(-1, -1) if previous_tap else current
    mixed = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], requires_grad=True)

    def run(tokens, positions=None):
        metadata = None
        if positions is not None:
            metadata = model._get_attention_metadata(torch.tensor(positions)).get(type(kernel))
        zero_gate = torch.zeros(len(tokens), 1)
        return kernel(
            tokens,
            zero_gate,
            zero_gate,
            current,
            current,
            value_tap,
            torch.zeros(1),
            torch.zeros(1),
            key_head_dim=1,
            value_head_dim=1,
            attention_metadata=metadata,
        )

    # With a current tap the only signal is recurrent memory. With the previous
    # tap it is the causal convolution. Both signals must stop at position zero.
    continuous = run(mixed, [0, 1])
    assert torch.equal(continuous, run(mixed))
    assert continuous[1].item() > 0
    separate = torch.cat((run(mixed[:1]), run(mixed[1:])))
    packed = run(mixed, [0, 0])
    assert torch.equal(packed, separate)
    assert packed[1].item() == 0
    (grad,) = torch.autograd.grad(packed[1].sum(), mixed)
    assert torch.count_nonzero(grad[0]).item() == 0


def test_flash_next_split_projections_and_ngram_shards_roundtrip():
    from titaninfra.models import qwen3_8_flash_next

    spec = qwen3_8_flash_next.model_registry("debugmodel", seq_len=128)
    adapter = spec._owner.state_dict_adapter_cls(spec, None)
    state = {"lm_head.weight": torch.zeros(spec.vocab_size, spec.dim)}
    for index, field in ((0, "in_proj"), (3, "wq")):
        linear = getattr(spec.layers[index].attention, field)
        for sign, part in ((1, "projection"), (-1, "gates")):
            cfg = getattr(linear, part)
            values = torch.arange(cfg.out_features * cfg.in_features, dtype=torch.float32)
            key = f"layers.{index}.attention.{field}.{part}.weight"
            state[key] = sign * values.view(cfg.out_features, cfg.in_features)
    (index,) = [i for i, layer in enumerate(spec.layers) if layer.ple is not None]
    ple = spec.layers[index].ple.ple_embedding
    table = ple.ngram_embedding
    key = f"layers.{index}.ple.ple_embedding.ngram_embedding"
    values = torch.arange(table.num_embeddings * table.embedding_dim, dtype=torch.float32)
    state[f"{key}.weight"] = values.view(table.num_embeddings, table.embedding_dim)
    hf = adapter.to_hf(state)
    shards = [f"model.{key}.shard_{i}.weight" for i in range(ple.split_ngram_parts)]
    assert torch.equal(torch.cat([hf[shard] for shard in shards]), state[f"{key}.weight"])
    assert "model.layers.0.linear_attn.in_proj_qkv.weight" in hf
    assert "model.layers.3.self_attn.q_proj.weight" in hf
    restored = adapter.from_hf(hf)
    assert restored.keys() == state.keys()
    for name, weight in state.items():
        assert torch.equal(restored[name], weight), name
    del hf[shards[-1]]
    with pytest.raises(ValueError, match="n-gram shards"):
        adapter.from_hf(hf)


@pytest.mark.parametrize(
    "family, name, rows, width, vision",
    [
        ("qwen3_8_flash_next", "125B-A6B", 320_001_536, 160, True),
        ("qwen3_8_flash_next", "125B-A6B-text", 320_001_536, 160, False),
        ("qwen4", "35B-A3B", 160_003_584, 128, False),
        ("qwen4", "35B-A3B_mm", 160_003_584, 128, True),
    ],
)
def test_flash_next_shared_qsa_and_checkpoint_table_geometries(family, name, rows, width, vision):
    from titaninfra.models.qwen3_8_flash_next.attention import QSAAttention, SplitLinear
    from titaninfra.models.qwen3_8_flash_next.gdn import SplitInProjGDN
    from titaninfra.models.qwen3_8_flash_next.state_dict_adapter import Qwen38FlashNextStateDictAdapter

    package = import_module(f"titaninfra.models.{family}")
    spec = package.model_registry(name, seq_len=4096)
    assert isinstance(spec, MultimodalModel.Config) is vision
    assert spec._owner.state_dict_adapter_cls is Qwen38FlashNextStateDictAdapter
    adapter = Qwen38FlashNextStateDictAdapter(spec, None)
    assert len(adapter._split_projection_layouts) == len(spec.layers)
    (ple,) = [layer.ple for layer in spec.layers if layer.ple is not None]
    table = ple.ple_embedding.ngram_embedding
    assert (table.num_embeddings, table.embedding_dim) == (rows, width)
    assert isinstance(spec.layers[0].attention, SplitInProjGDN.Config)
    qsa = spec.layers[3].attention
    assert isinstance(qsa, QSAAttention.Config)
    assert isinstance(qsa.wq, SplitLinear.Config)
    assert get_mrope_config(spec) is qsa.rope
    with pytest.raises(ValueError, match="SplitLinear"):
        replace(qsa, wq=qsa.wq.projection)


@pytest.mark.parametrize(
    "options, match",
    [
        ({"pipeline_parallel_degree": 2}, "pipeline parallelism"),
        ({"context_parallel_degree": 2}, "context parallelism"),
        ({"fsdp_enable_cpu_offloading": True}, "CPU offload"),
        ({"fsdp_defer_gradient_reduction": True}, "deferred FSDP"),
        ({"tensor_parallel_degree": 4}, "KV heads"),
    ],
)
def test_flash_next_rejects_unsupported_layouts_before_meta_build(options, match):
    from titaninfra.models import qwen3_8_flash_next

    with pytest.raises(ValueError, match=match):
        qwen3_8_flash_next.model_registry("debugmodel", parallelism=ParallelismConfig(**options))
