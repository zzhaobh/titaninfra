"""Contract tests for the group-uniform DeepEP layout stride."""

from __future__ import annotations

import pytest

from titaninfra.models._tt_compat import make_token_dispatcher_config


def _config(**overrides):
    kwargs = dict(
        num_experts=8,
        top_k=2,
        comm_backend="deepep",
        hidden_dim=256,
        num_max_tokens_per_rank=4096,
    )
    kwargs.update(overrides)
    return make_token_dispatcher_config(**kwargs)


def test_deepep_dispatcher_keeps_the_configured_group_uniform_bound():
    """The dispatcher must keep the configured bound, not a local token count."""
    config = _config()
    assert config.num_max_tokens_per_rank == 4096
    assert config.hidden_dim == 256


def test_deepep_dispatcher_is_the_group_uniform_subclass():
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

    assert issubclass(GroupUniformDeepEPTokenDispatcher, DeepEPTokenDispatcher)


def test_deepep_dispatcher_rejects_a_local_count_above_the_bound():
    """A rank holding more tokens than the bound must fail loudly, not hang."""
    import torch

    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

    config = _config()
    dispatcher = GroupUniformDeepEPTokenDispatcher(config)
    x = torch.zeros((4097, 256))
    with pytest.raises(ValueError, match="exceeds the DeepEP per-rank bound"):
        dispatcher.dispatch(
            x,
            torch.zeros((4097, 2)),
            torch.zeros((4097, 2), dtype=torch.int32),
            torch.zeros((4097, 8), dtype=torch.bool),
        )


def test_hybridep_and_standard_keep_the_upstream_dispatcher_classes():
    from torchtitan.models.common.moe.token_dispatcher import (
        AllToAllTokenDispatcher,
        HybridEPTokenDispatcher,
    )

    standard = make_token_dispatcher_config(
        num_experts=8, top_k=2, comm_backend="standard", hidden_dim=256
    )
    assert isinstance(standard, AllToAllTokenDispatcher.Config)

    hybridep = _config(comm_backend="hybridep")
    assert isinstance(hybridep, HybridEPTokenDispatcher.Config)
    assert hybridep.num_max_tokens_per_rank == 4096
