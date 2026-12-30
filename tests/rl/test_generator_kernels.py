"""CPU checks for the private generator boundary using actual managed commands."""

import sys

import pytest

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _generator, _make_config, _resources
from titaninfra.config import FusedSwiGLU, KernelConfig, LoRAConfig, VLLMWeightConfig
from titaninfra.rl.backends.vllm.qwen3_swiglu import IMPLEMENTATION, WORKER_CLS
from titaninfra.rl.runtime.monarch import _default_generator_server_spec
from titaninfra.rl.services.generator_kernels import bind_generator_kernels, validate_generator_kernels


def _recipe(**options):
    return _make_config(model=make_test_model_config(name="qwen3/0.6B"), **options)


def _request(config, index=0):
    # Exercise low-level bindings on meshes outside the executable chat recipe.
    from unittest.mock import patch

    with patch("titaninfra.rl.numerics.verify_qwen3_worker"):
        command, _, _ = _default_generator_server_spec(config, "/model", index)
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    return command


@pytest.mark.parametrize("depth", [0, True, -1, 28.0])
def test_invalid_kernel_binding_fails_before_worker_start(depth):
    from titaninfra.config._decoder import decoder_shape
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

    shape = decoder_shape(_recipe().model)
    assert shape is not None
    with pytest.raises(ValueError, match="depth"):
        GeneratorKernelBinding(shape._replace(layers=depth))


def test_decoder_with_same_depth_has_a_different_worker_binding():
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

    small = _recipe()
    large = _make_config(model=make_test_model_config(name="qwen3/1.7B"))
    _request(small)
    _request(large)
    first = GeneratorKernelBinding.from_config(small)
    second = GeneratorKernelBinding.from_config(large)
    assert first.depth == second.depth == 28 and first != second
    with pytest.raises(ValueError, match="geometry"):
        validate_generator_kernels(second, [_receipt()])


def test_no_request_is_identity_even_for_unrelated_launches():
    for model in ("qwen3/8B", "kimi_k2_7/Kimi-VL-A3B"):
        config = _make_config(model=make_test_model_config(name=model))
        command = ("custom", "serve")
        assert bind_generator_kernels(config, command, replica_index=0) is command
        config.model.kernels = KernelConfig(overrides=())
        assert bind_generator_kernels(config, command, replica_index=0) is command
        with pytest.raises(ValueError):
            validate_generator_kernels(config, [_receipt()])


@pytest.mark.parametrize("options", [{}, {"verification_mode": "sampled"}, {"full_checksum_mode": "pinned"}])
def test_bind_managed_replica_preserves_verifier_and_config(monkeypatch, options):
    if "full_checksum_mode" in options:
        pytest.importorskip("starlette")
    config = _recipe(
        resources=_resources(generator_gpus=2),
        weights=VLLMWeightConfig(**options),
        generator=_generator(enable_flashinfer_autotune=False, max_num_batched_tokens=2048),
    )
    native = _request(config, 1)
    before = config.model_dump_json()
    for package in ("torch", "vllm", "torchtitan", "torchtitan_recipes"):
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setattr(
        "titaninfra.config._pipeline.validate_rl_mesh", lambda *_: pytest.fail("trainer mesh in generator")
    )
    command = bind_generator_kernels(config, native, replica_index=1)
    assert command[: len(native)] == native
    assert command[-2:] == ("--worker-cls", WORKER_CLS)
    assert command[command.index("--worker-extension-cls") + 1].endswith(".DigestWorker")
    assert command.count("--middleware") == int(bool(options))
    assert command.count("--enforce-eager") == 1
    for option, value in (
        ("--dtype", "bfloat16"),
        ("--load-format", "safetensors"),
        ("--tensor-parallel-size", "1"),
        ("--pipeline-parallel-size", "1"),
    ):
        assert command.count(option) == 1 and command[command.index(option) + 1] == value
    assert bind_generator_kernels(config, command[:-2], replica_index=1) == command
    assert config.model_dump_json() == before
    for wrong in (0, 2, True):
        with pytest.raises(ValueError):
            bind_generator_kernels(config, native, replica_index=wrong)
    with pytest.raises(ValueError, match=r"model\.kernels"):
        config.generator_for_replica()


@pytest.mark.parametrize(
    "extra",
    [
        ("--worker-cls", "other"),
        ("--worker-extension-cls", "other"),
        ("--dtype", "float16"),
        ("--dtype", "bfloat16", "--dtype", "bfloat16"),
        ("--quantization", "fp8"),
        ("-q", "fp8"),
        ("--compilation-config.mode=3",),
        ("-O3",),
        ("--load-format", "dummy"),
        ("--tp", "2"),
        ("--pipeline-parallel-size", "2"),
        ("--data-parallel-size=2",),
        ("--enable-lora",),
        ("--speculative-config", "{}"),
        ("--no-enforce-eager",),
        ("--middleware", "other"),
        ("--sleep-mode-offload-cudagraph",),
        ("--tensor-parallel-size",),
    ],
)
def test_no_unsupported_or_ambiguous_worker_options(extra):
    config = _recipe()
    command = _request(config)
    with pytest.raises(ValueError):
        bind_generator_kernels(config, command + extra, replica_index=0)


@pytest.mark.parametrize(
    "flag",
    [
        "--enforce-eager",
        "--enable-scale-out",
        "--worker-extension-cls",
        "--weight-transfer-config",
        "--middleware",
        "--logprobs-mode",
    ],
)
def test_missing_or_replaced_mandatory_options(flag):
    config = _recipe(weights=VLLMWeightConfig(verification_mode="sampled"))
    command = list(_request(config))
    index = command.index(flag)
    if flag in ("--enforce-eager", "--enable-scale-out"):
        command.pop(index)
    else:
        command[index + 1] = "unverified"
    with pytest.raises(ValueError):
        bind_generator_kernels(config, tuple(command), replica_index=0)


def test_managed_command_binds_the_worker_without_replacing_the_digest(monkeypatch):
    config = _recipe()
    command = _request(config)
    with pytest.raises(ValueError, match=r"model\.kernels"):
        _default_generator_server_spec(config, "/model")
    # Only exercise the private binding just inside the independent public gate.
    monkeypatch.setattr("titaninfra.config.rl.validate_rl_kernel_overrides", lambda *_: None)
    monkeypatch.setattr("titaninfra.rl.numerics.verify_qwen3_worker", lambda *_: None)
    actual, _, _ = _default_generator_server_spec(config, "/model")
    assert actual == bind_generator_kernels(config, command, replica_index=0)


@pytest.mark.parametrize(
    "section,field,bad",
    [
        ("model", "name", "inkling2_loop/Mini"),
        ("model", "name", "qwen3/30B-A3B"),
        ("model", "dtype", "mxfp8"),
        ("model", "lora", LoRAConfig(rank=8)),
        ("model", "tp", 2),
        ("model", "kernel_impls", ["hc_pre"]),
        ("generator", "enforce_eager", False),
        ("generator", "image_inputs", True),
        ("generator", "inkling2_dspark", "factory"),
        ("weights", "backend", "sparse_nccl"),
        ("weights", "transfer_dtype", "float16"),
    ],
)
def test_stale_command_cannot_override_changed_training_request(section, field, bad):
    config = _recipe()
    command = _request(config)
    object.__setattr__(getattr(config, section), field, bad)
    with pytest.raises(ValueError):
        bind_generator_kernels(config, command, replica_index=0)


def _receipt(refresh=0, calls=0, pid=123, device="cuda:0"):
    return dict(
        role="generator",
        rank=0,
        pid=pid,
        device=device,
        refresh_count=refresh,
        hidden_size=1024,
        intermediate_size=3072,
        tie_word_embeddings=True,
        observed=[
            dict(path=f"model.layers.{i}.mlp.act_fn", device=device, implementation=IMPLEMENTATION, calls=calls)
            for i in range(28)
        ],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"hidden_size": 2048, "intermediate_size": 6144},  # 1.7B is also 28 layers
        {"intermediate_size": 6144},
        {"hidden_size": 1024.0},
        {"tie_word_embeddings": 1},
        {"tie_word_embeddings": False},
        {"tie_word_embeddings": None},
    ],
)
def test_worker_geometry_must_match_on_both_sides_of_refresh(change):
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

    config = _recipe()
    _request(config)
    binding = GeneratorKernelBinding.from_config(config)
    with pytest.raises(ValueError, match="geometry"):
        validate_generator_kernels(config, [_receipt() | change])
    with pytest.raises(ValueError, match="geometry"):
        validate_generator_kernels(binding, [_receipt(1) | change], previous=_receipt(), published=True)
    with pytest.raises(ValueError, match="geometry"):
        validate_generator_kernels(binding, [_receipt(1)], previous=_receipt() | change, published=True)


def test_lifecycle_requires_fresh_calls_and_exactly_one_refresh():
    config = _recipe()
    _request(config)
    raw = _receipt()
    startup = validate_generator_kernels(config, [raw])
    raw["observed"].clear()
    used = validate_generator_kernels(config, [_receipt(calls=4)], previous=startup, require_calls=True)
    refreshed = validate_generator_kernels(config, [_receipt(1)], previous=used, published=True)
    assert validate_generator_kernels(config, [_receipt(1, 1)], previous=refreshed, require_calls=True) == _receipt(
        1, 1
    )
    for current, prior, options in (
        (_receipt(1), None, {}),
        (_receipt(0, 1), None, {}),
        (_receipt(), None, {"published": True}),
        (_receipt(0, 4), used, {"require_calls": True}),
        (_receipt(0, 3), used, {}),
        (_receipt(0, 4), used, {"published": True}),
        (_receipt(2), used, {"published": True}),
        (_receipt(1), used, {}),
        (_receipt(1), refreshed, {"require_calls": True}),
        (_receipt(1, pid=44), used, {"published": True}),
        (dict(_receipt(1), warmup_calls=2), used, {"published": True}),
        (_receipt(0, 1), dict(startup, warmup_calls=4), {"require_calls": True}),
        (_receipt(device="cuda:1"), startup, {}),
    ):
        with pytest.raises(ValueError):
            validate_generator_kernels(config, [current], previous=prior, **options)


def test_collective_rpc_requires_one_complete_worker():
    config = _recipe()
    _request(config)
    partial = _receipt()
    partial["observed"].pop()
    for rows in ([], [_receipt(), _receipt()], [partial], [_receipt() | {"rank": 1}]):
        with pytest.raises(ValueError):
            validate_generator_kernels(config, rows)
