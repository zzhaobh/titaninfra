"""CPU coverage for native projections in previously unknown module trees."""

import io
from dataclasses import dataclass
from functools import partial
from hashlib import sha256

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.linear import Linear

from titaninfra.config import LoRAConfig
from titaninfra.lora import apply_lora_transform, audit_lora_parameters
from titaninfra.lora_export import merge_lora_state_dict


@pytest.fixture(autouse=True)
def _deterministic_cpu_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(903)
        yield


def _linear(width: int = 16, out: int = 16, *, slices: int = 1) -> Linear.Config:
    return Linear.Config(
        in_features=width,
        out_features=out,
        num_linears=slices,
        bias=False,
        inplace_wgrad_accum=False,
        param_init={"weight": partial(nn.init.normal_, std=0.1)},
        sharding_config=replicated_state_sharding_config("weight"),
    )


def _initialized(config: Module.Config) -> Module:
    model = config.build()
    with torch.no_grad():
        model.init_states()
    return model


class Aurora(Module):
    """Small attention block with separate, fused or latent projections."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        q: Linear.Config | None = None
        k: Linear.Config | None = None
        v: Linear.Config | None = None
        qkv: Linear.Config | None = None
        down: Linear.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        for name in ("q", "k", "v", "qkv", "down"):
            projection = getattr(config, name)
            setattr(self, name, projection.build() if projection is not None else None)

    def forward(self, x: Tensor) -> Tensor:
        if self.qkv is not None:
            q, k, v = self.qkv(x).unbind(1)
        else:
            latent = x if self.down is None else self.down(x)
            q, k, v = self.q(x), self.k(latent), self.v(latent)
        q, k, v = (t.view(len(x), -1, 8).transpose(0, 1) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k.expand_as(q), v.expand_as(q), is_causal=True)


def _attention_reference(x: Tensor, weights: dict[str, Tensor]) -> Tensor:
    if "qkv" in weights:
        q, k, v = (x @ w.T for w in weights["qkv"].unbind(0))
    else:
        latent = x if "down" not in weights else x @ weights["down"].T
        q, k, v = x @ weights["q"].T, latent @ weights["k"].T, latent @ weights["v"].T
    mask = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
    heads = []
    for i, q_head in enumerate(q.split(8, -1)):
        j = i if k.shape[-1] == q.shape[-1] else 0
        logits = q_head @ k.split(8, -1)[j].T / 8**0.5
        heads.append(logits.masked_fill(mask, -torch.inf).softmax(-1) @ v.split(8, -1)[j])
    return torch.stack(heads)


@pytest.mark.parametrize("layout", ["mha", "gqa", "fused", "latent"])
def test_new_attention_layout_inherits_adapters_and_preserves_slices(layout):
    width = 8 if layout == "gqa" else 16
    latent = 8 if layout == "latent" else 16
    if layout == "fused":
        config = Aurora.Config(qkv=_linear(slices=3))
    else:
        config = Aurora.Config(
            q=_linear(),
            k=_linear(latent, width),
            v=_linear(latent, width),
            down=_linear(out=latent) if layout == "latent" else None,
        )
    request = LoRAConfig(rank=8, alpha=12.0)
    model = _initialized(apply_lora_transform(config, request))
    audit = audit_lora_parameters(model, request)
    paths = {name for name, _ in model.named_children()}
    assert set(audit["resolved_paths"]) == paths
    base = {name: child.weight.detach().clone() for name, child in model.named_children()}
    x = torch.randn(5, 16, generator=torch.Generator().manual_seed(31))
    torch.testing.assert_close(model(x), _attention_reference(x, base))
    factors = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert set(factors) == {f"{path}.lora_{side}.weight" for path in paths for side in ("a", "b")}
    optimizer = torch.optim.SGD(factors.values(), lr=0.01)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        copies = {name: p.detach().clone().requires_grad_() for name, p in factors.items()}
        combined = {
            path: weight + 1.5 * (copies[f"{path}.lora_b.weight"] @ copies[f"{path}.lora_a.weight"])
            for path, weight in base.items()
        }
        actual = model(x)
        expected = _attention_reference(x, combined)
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for name, param in factors.items():
            torch.testing.assert_close(param.grad, copies[name].grad, atol=2e-5, rtol=1e-4)
            if ".lora_a." in name:
                assert bool(param.grad.count_nonzero()) == bool(step)
        optimizer.step()
        for name, child in model.named_children():
            assert child.weight.grad is None and torch.equal(child.weight, base[name])
    merged = merge_lora_state_dict(model.state_dict(), request, expected_targets=paths)
    restored = config.build()
    restored.load_state_dict(merged, strict=True)
    torch.testing.assert_close(restored(x), model(x))
    assert any(not torch.equal(child.weight, base[name]) for name, child in restored.named_children())


class Prism(Module):
    """Text, image, connector and mixer with a shared or independent MTP head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        language: Linear.Config
        vision: Linear.Config
        connector: Linear.Config
        mixer: Module.Config
        predictor: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.language = config.language.build()
        self.vision = config.vision.build()
        self.connector = config.connector.build()
        self.mixer = config.mixer.build()
        self.predictor = self.language if config.predictor is config.language else config.predictor.build()

    def forward(self, text: Tensor, image: Tensor) -> tuple[Tensor, Tensor]:
        hidden = text + self.connector(self.vision(image))
        return self.language(hidden), self.predictor(self.mixer(hidden))


def _prism(*, tied: bool = False) -> Prism.Config:
    language = _linear()
    return Prism.Config(
        language=language,
        predictor=language if tied else _linear(),
        vision=_linear(),
        connector=_linear(),
        mixer=_linear(),
    )


@pytest.mark.parametrize("target", ["language", "vision", "connector", "mixer", "predictor"])
def test_hybrid_ownership_and_independent_mtp_target(target):
    full = "vision" if target == "connector" else "connector"
    request = LoRAConfig(rank=8, target_modules=[target], trainable_modules=[full])
    config = _prism()
    model = _initialized(apply_lora_transform(config, request))
    audit = audit_lora_parameters(model, request)
    assert set(audit["resolved_paths"]) == {target}
    expected = {f"{full}.weight", f"{target}.lora_a.weight", f"{target}.lora_b.weight"}
    assert {name for name, p in model.named_parameters() if p.requires_grad} == expected
    base = {name: child.weight.detach().clone() for name, child in model.named_children()}
    text, image = torch.randn(2, 3, 16)
    main, mtp = model(text, image)
    hidden = text + image @ base["vision"].T @ base["connector"].T
    torch.testing.assert_close(main, hidden @ base["language"].T)
    torch.testing.assert_close(mtp, hidden @ base["mixer"].T @ base["predictor"].T)
    main.sum().backward(retain_graph=True)
    factor = model.get_submodule(target).lora_b.weight
    assert (factor.grad is None) == (target in {"mixer", "predictor"})
    model.zero_grad(set_to_none=True)
    mtp.sum().backward()
    assert (factor.grad is None) == (target == "language")
    assert model.get_submodule(full).weight.grad is not None
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    sum(y.square().sum() for y in model(text, image)).backward()
    optimizer.step()
    assert factor.count_nonzero()
    for name, child in model.named_children():
        assert torch.equal(child.weight, base[name]) == (name != full)
    restored = config.build()
    restored.load_state_dict(merge_lora_state_dict(model.state_dict(), request, expected_targets=[target]))
    torch.testing.assert_close(model(text, image), restored(text, image))


def test_shared_predictor_accumulates_visits_once_and_survives_save_merge():
    request = LoRAConfig(rank=8, target_modules=["language", "predictor"])
    config = _prism(tied=True)
    model = _initialized(apply_lora_transform(config, request))
    assert model.language is model.predictor
    a, b = model.language.lora_a.weight, model.language.lora_b.weight
    assert {p for p in model.parameters() if p.requires_grad} == {a, b}
    x = torch.randn(3, 4, 16)
    base = model.language.weight.detach().clone()
    initial = b.detach().clone()
    # This one physical projection is visited twice by the trunk and once by MTP.
    loss = sum(f(row).sum() for f, row in zip((model.language, model.language, model.predictor), x, strict=True))
    loss.backward()
    expected = 2 * (x.flatten(0, 1) @ a.detach().T).sum(0).expand_as(b)
    torch.testing.assert_close(b.grad, expected)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    optimizer.step()
    torch.testing.assert_close(b, initial - 0.01 * expected)
    assert torch.equal(base, model.language.weight)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    assert state["language.lora_b.weight"].data_ptr() == state["predictor.lora_b.weight"].data_ptr()
    merged = merge_lora_state_dict(state, request, expected_targets=["language", "predictor"])
    assert merged["language.weight"].data_ptr() == merged["predictor.weight"].data_ptr()
    restored = config.build()
    restored.load_state_dict(merged, strict=True)
    assert restored.language is restored.predictor
    torch.testing.assert_close(model(x[0], x[1]), restored(x[0], x[1]))


def test_reject_partially_adapted_alias_and_missing_projection():
    with pytest.raises(ValueError, match="language|predictor"):
        apply_lora_transform(_prism(tied=True), LoRAConfig(rank=8, target_modules=["language"]))
    with pytest.raises(ValueError, match="missing"):
        apply_lora_transform(_prism(), LoRAConfig(rank=8, target_modules=["vision", "missing"]))


def test_serialized_shared_factor_must_agree_before_any_copy(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from titaninfra.lora_export import load_lora_adapter, save_lora_adapter

    request = LoRAConfig(rank=8, target_modules=["language", "predictor"])
    model = _initialized(apply_lora_transform(_prism(tied=True), request))
    base = {k: v.clone() for k, v in model.state_dict().items() if ".lora_" not in k}
    original = tmp_path / "adapter.safetensors"
    save_lora_adapter(original, model, request, base=base)
    with safe_open(original, framework="pt") as stored:
        metadata = stored.metadata()
        factors = {name: stored.get_tensor(name) for name in stored.keys()}
    # Safetensors stores each alias separately. Give the divergent file its own
    # correct digest so only ownership validation can expose the contradiction.
    factors["predictor.lora_b.weight"] = factors["language.lora_b.weight"] + 1
    bad = tmp_path / "divergent.safetensors"
    save_file(factors, bad, metadata=metadata)
    with torch.no_grad():
        model.language.lora_a.weight.add_(2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match="alias"):
        load_lora_adapter(bad, model, request, base=base, expected_sha256=sha256(bad.read_bytes()).hexdigest())
    assert model.language is model.predictor
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name


@pytest.mark.parametrize("base", ["debugmodel", "debugmodel_moe"])
def test_native_hybrid_registry_paths_outside_the_legacy_flavor_table(base):
    from titaninfra.lora import inspect_lora
    from titaninfra.models import load_model_spec
    from titaninfra.models.qwen3_5 import REGISTRY_FLAVORS

    # The bare names construct historical multimodal layouts. Exercise both
    # native layouts instead, including the physical names of the merger.
    variants = {key: value for key, value in REGISTRY_FLAVORS.items() if key != base and value in (base, base + "_mm")}
    assert set(variants.values()) == {base, base + "_mm"}
    for name, canonical in variants.items():
        spec = load_model_spec("qwen3_5", name, seq_len=512)
        report = inspect_lora(spec, LoRAConfig(rank=8))
        paths = set(report["resolved_paths"])
        assert any(path.endswith(".attention.in_proj") for path in paths)
        visual = {path for path in paths if path.startswith("vision_encoder.")}
        if canonical.endswith("_mm"):
            assert {"vision_encoder.merger.linear_fc1", "vision_encoder.merger.linear_fc2"} <= visual
        else:
            assert not visual


def test_existing_absorbed_matrix_is_not_an_ordinary_linear():
    from titaninfra.models.kimi_k3.dsa import AbsorbedKVProjection

    config = _prism()
    config.mixer = AbsorbedKVProjection.Config(kv_lora_rank=8, num_heads=2, qk_nope_head_dim=4, v_head_dim=4)
    # This component returns split weights rather than applying a projection.
    with pytest.raises(ValueError, match="mixer"):
        apply_lora_transform(config, LoRAConfig(rank=8, target_modules=["language", "mixer"]))


@pytest.mark.parametrize("family", ["deepseek_v3", "qwen3_5"])
def test_real_mtp_projection_isolated_from_the_trunk(family):
    from importlib import import_module

    fixture = import_module(f"titaninfra.models.{family}")
    base = fixture.model_registry("debugmodel")
    path = "mtp_layers.0.eh_proj"
    request = LoRAConfig(rank=8, target_modules=[path])
    with pytest.raises(ValueError, match="eh_proj"):
        apply_lora_transform(base, request)
    predictor = fixture.enable_mtp(base, flavor="debugmodel")
    with torch.device("meta"):
        model = apply_lora_transform(predictor, request).build()
    audit = audit_lora_parameters(model, request)
    assert audit["resolved_paths"] == [path]
    assert set(audit["trainable_paths"]) == {f"{path}.lora_a.weight", f"{path}.lora_b.weight"}
    assert audit["trainable_parameters"] == 8 * (2 * base.dim + base.dim)
