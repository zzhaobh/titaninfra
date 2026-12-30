"""Registry coverage against the pinned Git inventory. No model weights or GPU are needed."""

import json
from hashlib import sha256
from importlib import import_module
from inspect import getfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from titaninfra import models
from titaninfra.config._execution import declares_multimodal_encoder

_MODELS = Path(models.__file__).resolve().parent
_FIXTURE = Path(__file__).parent / "fixtures" / "torchtitan_flavors.json"
_PIN = json.loads(_FIXTURE.read_bytes())
_FAMILIES = _PIN["families"]
_OVERRIDES = _PIN["registry_overrides"]
_VARIANTS = [(family, name) for family, names in _FAMILIES.items() for name in names]
_DEBUG = [(family, name) for family, name in _VARIANTS if "debug" in name]

# Several upstream families are specialized constructors for a shared decoder.
# Ownership concerns the class source. The registry must still call the requested factory.
_SHARED_DECODERS = {
    "kimi_k3_1": "kimi_k3",
    "qwen3_6": "qwen3_5",
    "qwen3_8": "qwen3_5",
    "qwen4": "qwen3_8_flash_next",
}


def _registry_name(family: str, upstream: str) -> str:
    return _OVERRIDES.get(family, {}).get(upstream, upstream)


def _owner(family: str, upstream: str) -> str:
    if family == "muse_glimmer1_5" and not upstream.endswith("_mm"):
        return "muse_glimmer"
    return _SHARED_DECODERS.get(family, family)


def _debug_layout(family: str, upstream: str) -> tuple[int, int, int]:
    """Pinned decoder depth, embedding rows and width, independent of the local constructors."""
    if family == "inkling2":
        return (8 if upstream == "debug-mini" else 4, 2020, 64)
    if family in ("qwen3_5", "qwen3_6", "qwen3_8"):
        return (4 if "_moe" in upstream else 8, 248320, 256)
    depth = {
        "deepseek_v3": 6,
        "deepseek_v4": 4,
        "gpt_oss": 4,
        "kimi_k2_7": 6,
        "kimi_k3": 17,
        "kimi_k3_1": 17,
        "llama3": 6,
        "muse_glimmer": 8,
        "muse_glimmer1_5": 8,
        "muse_spark": 8,
        "qwen3": 8,
        "qwen3_8_flash_next": 8,
    }
    return depth[family], 2048, 256


def _configuration(family: str, upstream: str):
    from torchtitan.config.parallelism import ParallelismConfig

    with torch.device("meta"):
        return models.load_model_spec(
            family,
            _registry_name(family, upstream),
            parallelism=ParallelismConfig(enable_sequence_parallel=False),
            seq_len=128,
        )


def test_registry_covers_pinned_inventory():
    source = json.loads((_MODELS / "torchtitan_sources.json").read_bytes())
    assert _PIN["revision"] == source["revision"] == "429b33b9fac14323c097771dfaa0ab11d246e1b7"
    assert (
        sha256(_FIXTURE.read_bytes()).hexdigest() == "16d22ce359e1ce9cf5b60f7257577eeb5b3f552e6f5779f5d6370f94c351823d"
    )
    factories = {Path(row["source"]).parent.name for row in source["files"] if row["source"].endswith("/flavors.py")}
    assert len(factories) == 18 and set(_FAMILIES) == factories
    assert len(_VARIANTS) == len(set(_VARIANTS)) == 92
    assert len({(family, _registry_name(family, name)) for family, name in _VARIANTS}) == 92
    assert all(models.is_supported(family) for family in factories)
    assert all(models.is_supported(family) for family in ("gemma4", "qwen2_5", "kimi_vl", "inkling2_loop"))
    assert not models.is_supported("base") and not models.is_supported("common")


@pytest.mark.parametrize("part", ["base", "common"])
def test_shared_packages_have_one_import_identity(part):
    canonical = import_module(f"torchtitan.models.{part}")
    with pytest.raises(ImportError):
        import_module(f"titaninfra.models.{part}")
    assert import_module(f"torchtitan.models.{part}") is canonical


@pytest.mark.parametrize("family", _FAMILIES)
def test_all_factories_are_local(family):
    package = models.load_family_module(family)
    flavors = import_module(f"titaninfra.models.{family}.flavors")
    assert Path(package.__file__).resolve() == _MODELS / family / "__init__.py"
    assert Path(flavors.__file__).resolve() == _MODELS / family / "flavors.py"
    assert package.MODEL_FLAVORS is flavors.MODEL_FLAVORS
    assert set(_FAMILIES[family]) <= set(package.MODEL_FLAVORS)
    assert package.model_registry.__module__.split(".")[:3] == ["titaninfra", "models", family]


@pytest.mark.parametrize(("family", "upstream"), _VARIANTS)
def test_upstream_config_uses_local_owner_and_matches_preflight(family, upstream):
    from torchtitan.models.base import BaseModel

    cfg = _configuration(family, upstream)
    owner = cfg._owner
    assert isinstance(cfg, BaseModel.Config) and issubclass(owner, BaseModel)
    assert type(cfg) is owner.Config
    assert Path(getfile(owner)).resolve() == _MODELS / _owner(family, upstream) / "model.py"
    assert cfg.max_context_length >= 128
    requested = SimpleNamespace(family=family, flavor=_registry_name(family, upstream))
    encoders = getattr(owner, "multimodal_encoder_fqns", ())
    assert declares_multimodal_encoder(requested) == bool(encoders)
    if family == "flux":
        assert cfg.img_in.out_features == cfg.hidden_size and cfg.img_in.in_features == cfg.in_channels
        return
    assert len(cfg.layers) > 0 and cfg.dim > 0 and cfg.vocab_size > 0
    if (family, upstream) in _DEBUG:
        assert (len(cfg.layers), cfg.vocab_size, cfg.dim) == _debug_layout(family, upstream)
    embedding = getattr(cfg.tok_embeddings, "embedding", cfg.tok_embeddings)
    assert (embedding.num_embeddings, embedding.embedding_dim) == (cfg.vocab_size, cfg.dim)
    # Inkling uses an asymmetric vocabulary for input and output.
    assert cfg.lm_head.in_features == cfg.dim
    expected_output = 200058 if family == "inkling2" and upstream.startswith("2-") else cfg.vocab_size
    assert cfg.lm_head.out_features == expected_output
    if family == "qwen3_5":
        assert (getattr(cfg, "vision_encoder", None) is not None) == upstream.endswith("_mm")


@pytest.mark.parametrize("name", _OVERRIDES["qwen3_5"])
def test_bare_qwen35_names_keep_the_historical_vision_tower(name):
    with torch.device("meta"):
        cfg = models.load_model_spec("qwen3_5", name, seq_len=128)
    assert cfg.vision_encoder is not None
    assert declares_multimodal_encoder(SimpleNamespace(family="qwen3_5", flavor=name))
    assert models.load_family_module("qwen3_5").REGISTRY_FLAVORS[name] == name + "_mm"


def test_legacy_v4_debug_layout_is_preserved():
    cfg = models.load_model_spec("deepseek_v4", "debugmodel")
    assert (len(cfg.layers), cfg.dim, cfg.vocab_size) == (6, 256, 151936)


def _optional_dependency(cfg, error: ModuleNotFoundError) -> bool:
    """Only recognize missing kernels reported by a component in this exact config."""
    from torchtitan.models.common import attn_gym
    from torchtitan.models.common.attention.gdn import GDN
    from torchtitan.models.common.attention.kda import KDA

    kernels = []
    for layer in getattr(cfg, "layers", ()):
        if isinstance(layer.attention, GDN.Config):
            kernels.extend((attn_gym.causal_conv1d, attn_gym.chunk_gdn, attn_gym.recurrent_gdn, attn_gym.l2norm))
        if isinstance(layer.attention, KDA.Config):
            kernels.extend((attn_gym.causal_conv1d, attn_gym.chunk_kda, attn_gym.bound_gate, attn_gym.l2norm))
    for kernel in kernels:
        if attn_gym.is_missing_kernel(kernel):
            with pytest.raises(ModuleNotFoundError) as missing:
                attn_gym.require_attn_gym(kernel)
            if error.name == missing.value.name and str(error) == str(missing.value):
                return True
    return False


@pytest.mark.parametrize(("family", "upstream"), _DEBUG)
def test_debug_model_on_meta(family, upstream):
    from torchtitan.models.base import BaseModel

    cfg = _configuration(family, upstream)
    with torch.device("meta"):
        try:
            model = cfg.build()
        except ModuleNotFoundError as error:
            if _optional_dependency(cfg, error):
                pytest.skip(f"{family}/{upstream} config passed, Meta build requires optional {error.name}")
            raise
    assert type(model) is cfg._owner and isinstance(model, BaseModel)
    named = dict(model.named_parameters(remove_duplicate=False))
    assert named and all(param.is_meta for param in named.values())
    if family == "flux":
        assert (len(model.double_blocks), len(model.single_blocks)) == (2, 2)
        assert named["img_in.weight"].shape == (1536, 64)
        return
    assert len(model.layers) == len(cfg.layers)
    assert any(key.startswith("layers.0.") for key in named)
    token_weight = (
        "tok_embeddings.embedding.weight" if hasattr(model.tok_embeddings, "embedding") else "tok_embeddings.weight"
    )
    assert named[token_weight].shape == (cfg.vocab_size, cfg.dim)
    assert named["lm_head.weight"].shape == (cfg.lm_head.out_features, cfg.dim)
    assert (named[token_weight] is named["lm_head.weight"]) is cfg.enable_weight_tying
    assert (getattr(model, "vision_encoder", None) is not None) == (getattr(cfg, "vision_encoder", None) is not None)
    if family == "qwen3" and upstream == "debugmodel":
        assert cfg.enable_weight_tying
