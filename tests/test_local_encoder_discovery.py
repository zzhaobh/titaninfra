"""CPU preflight coverage for the public registry and its historical aliases."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config
from titaninfra.config._decoder import RLWorker, rl_worker
from titaninfra.config._execution import declares_multimodal_encoder, resolve_execution


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("inkling2/2-mini", False),
        ("inkling2_loop/Mini", True),
        ("deepseek_v3/kimi_vl_a3b", False),
        ("kimi_k2_7/Kimi-VL-A3B", True),
        ("kimi_k2_7/moonlight-16B-A3B", False),
        ("kimi_k3/Kimi-K3", False),
        ("kimi_k3/Kimi-K3_mm", True),
        ("kimi_k3_1/Kimi-K3.1-Pro_mm", True),
        ("qwen3_5/debugmodel_moe", True),
        ("qwen3_5/debugmodel_moe_mm", True),
        ("qwen3_5/debugmodel_moe-text", False),
        ("qwen3_6/35B-A3B", True),
        ("qwen3_8/27B", True),
        ("qwen3_8/2.4T-A95B", False),
        ("qwen3_8_flash_next/debugmodel", False),
        ("qwen3_8_flash_next/debugmodel_mm", True),
        ("qwen3_8_flash_next/125B-A6B", True),
        ("qwen3_8_flash_next/125B-A6B-text", False),
        ("qwen4/35B-A3B", False),
        ("qwen4/35B-A3B_mm", True),
        ("muse_glimmer1_5/30B_mm", True),
        ("muse_spark/816B-A42B_mm", True),
        # Neither the separate Kimi vision layout nor Flux's external
        # embedders are declared through multimodal_encoder_fqns.
        ("kimi_vl/A3B", False),
        ("flux/flux-debug", False),
    ],
)
def test_registry_names_and_legacy_suffix(name, expected):
    for suffix in ("", "_titaninfra"):
        model = make_test_model_config(name=name + suffix)
        assert declares_multimodal_encoder(model) is expected


@pytest.mark.parametrize(
    "name", ["qwen3_8/27B", "qwen4/35B-A3B_mm", "kimi_k3_1/debugmodel_mm", "muse_glimmer1_5/30B_mm"]
)
def test_encoder_blocks_capture_and_current_stream_without_enabling_rl(name):
    model = make_test_model_config(name=name)
    assert rl_worker(model) == RLWorker()
    with pytest.raises(ValidationError, match="fsdp_unshard_in_current_stream.*multimodal"):
        model.model_copy(update={"fsdp_unshard_in_current_stream": True})
    # Isolate the encoder guard from Grain's independent dynamic-group check.
    train = SimpleNamespace(accelerator_graph="auto", uses_grain=False, preprocess_microbatch_groups_lazily=False)
    decision = resolve_execution(train, model)
    assert decision.disable_accelerator_graphs and "multimodal_encoder_fqns" in decision.reason
    for mode in ("per_group", "all_groups"):
        train.accelerator_graph = mode
        with pytest.raises(ValueError, match="multimodal_encoder_fqns"):
            resolve_execution(train, model)


def test_runtime_encoder_declaration_wins_even_for_an_unfamiliar_name():
    assert not declares_multimodal_encoder(None)
    model = make_test_model_config(name="renamed/debug")
    assert not declares_multimodal_encoder(model)
    spec = SimpleNamespace(_owner=SimpleNamespace(multimodal_encoder_fqns=("audio_encoder",)))
    train = SimpleNamespace(accelerator_graph="auto", uses_grain=False, preprocess_microbatch_groups_lazily=False)
    decision = resolve_execution(train, model, model_spec=spec)
    assert decision.disable_accelerator_graphs and "multimodal_encoder_fqns" in decision.reason
    train.uses_grain = True
    assert "dynamic microbatch groups" in resolve_execution(train, model, model_spec=spec).reason


def test_discovery_keeps_factory_imports_out_of_preflight():
    inventory = Path(__file__).with_name("fixtures") / "torchtitan_flavors.json"
    script = """
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from titaninfra.config._execution import declares_multimodal_encoder

manifest = json.loads(Path(sys.argv[1]).read_text())
for family, flavors in manifest["families"].items():
    aliases = manifest["registry_overrides"].get(family, {})
    for flavor in [*flavors, *aliases.values()]:
        model = SimpleNamespace(family=family, flavor=flavor)
        result = declares_multimodal_encoder(model)
        model.flavor += "_titaninfra"
        assert declares_multimodal_encoder(model) is result
    assert f"titaninfra.models.{family}" not in sys.modules
assert not {"torch", "torchtitan", "triton"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script, str(inventory)], check=True)
