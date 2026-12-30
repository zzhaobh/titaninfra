"""Family dispatch and optimizer-independent legacy versus released V4 layouts."""

import pytest


def test_moe_balance_declared():
    from titaninfra.models.moe_balance import get_moe_balance

    spec = get_moe_balance("deepseek_v4")
    assert spec.bias_gamma == 1e-3
    assert spec.aux_coeff == 0.0
    assert spec.aux_scope == "sequence"


def test_family_registered():
    pytest.importorskip("torchtitan.models.common.attention")
    pytest.importorskip("torchtitan.models.common.moe")
    from titaninfra.models import is_supported, load_model_spec

    assert is_supported("deepseek_v4")
    with pytest.raises(KeyError, match="missing-v4-flavor"):
        load_model_spec("deepseek_v4", "missing-v4-flavor")


@pytest.mark.parametrize(
    "flavor, released, depth, first_moe, hash_layers",
    [
        ("debugmodel", False, 6, 1, 1),
        ("16B", False, 27, 1, 3),
        ("torchtitan_debugmodel", True, 4, 0, 2),
        ("Flash", True, 43, 0, 3),
        ("Pro", True, 61, 0, 3),
    ],
)
def test_spec_loads(flavor, released, depth, first_moe, hash_layers):
    pytest.importorskip("torchtitan.models.common.attention")
    pytest.importorskip("torchtitan.models.common.moe")
    from torchtitan.models.common.moe import MoE

    from titaninfra.models import load_model_spec
    from titaninfra.models.deepseek_v4.model import DeepSeekV4Model
    from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter

    spec = load_model_spec("deepseek_v4", flavor)
    assert isinstance(spec, DeepSeekV4Model.Config)
    assert spec._owner is DeepSeekV4Model and spec._owner.state_dict_adapter_cls is DeepSeekV4StateDictAdapter
    assert spec.released_layout is released and len(spec.layers) == depth
    for index, layer in enumerate(spec.layers):
        ffn = layer.feed_forward
        assert isinstance(ffn, MoE.Config) == (index >= first_moe)
        if index >= first_moe:
            # Legacy IDs start after the dense prefix. Releases start at zero.
            assert ffn.router.layer_id == index - first_moe
            assert ffn.router.n_hash_layers == hash_layers
