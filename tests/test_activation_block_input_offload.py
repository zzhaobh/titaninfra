"""Ordinary Grain configuration contract for full-remat block-input offload."""

import pytest
from pydantic import ValidationError
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from titaninfra.config.model import ModelConfig


def _config(**options):
    return ModelConfig(
        **{
            "name": "inkling2_loop/Mini",
            "dtype": "bf16",
            "param_dtype": "fp32",
            "attn_backend": "flex",
            "attn_mask_type": "block_causal",
            "ac_mode": "full",
            "compile": False,
            **options,
        }
    )


@pytest.mark.parametrize(
    "options",
    [
        {"ac_mode": "selective"},
        {"compile": True},
        {"cpu_offload": True},
        {"ac_offload_block_input": "true"},
    ],
)
def test_offload_rejects_unverified_combinations(options):
    with pytest.raises(ValidationError, match="ac_offload_block_input|valid boolean"):
        _config(**{"ac_offload_block_input": True, **options})


@pytest.mark.parametrize("dp_shard", [4, 8])
def test_offload_projection_keeps_existing_full_policy(dp_shard):
    disabled = _config(dp_shard=dp_shard)
    assert "ac_offload_block_input" not in disabled.model_dump(mode="json")
    assert not disabled.to_torchtitan_activation_checkpoint_config().offloads_activations
    enabled = _config(dp_shard=dp_shard, ac_offload_block_input=True)
    with pytest.raises(ValueError, match="ordinary CUDA Grain"):
        enabled.to_torchtitan_activation_checkpoint_config()
    policy = enabled.to_torchtitan_activation_checkpoint_config(allow_block_input_offload=True)
    assert isinstance(policy, FullActivationRematConfig)
    assert policy.offload_block_input and not policy.offload_regions and not hasattr(policy, "quantizes_activations")


def test_rl_rejects_grain_only_offload_before_starting_screening(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.rl.config import RLConfig

    recipe = build_config(tmp_path, saturated=True).model_dump()
    recipe["model"].update(compile=False, ac_offload_block_input=True)
    with pytest.raises(ValidationError, match="ac_offload_block_input requires ordinary Grain training"):
        RLConfig.model_validate(recipe)
