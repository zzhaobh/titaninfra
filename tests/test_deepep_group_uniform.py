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

    config = _config()
    assert isinstance(config, DeepEPTokenDispatcher.Config)
    assert type(config.build()) is GroupUniformDeepEPTokenDispatcher
    upstream = DeepEPTokenDispatcher.Config(**config.to_dict())
    assert type(upstream.build()) is DeepEPTokenDispatcher


def test_deepep_keeps_the_stride_across_unequal_dispatches(monkeypatch):
    from unittest.mock import Mock

    import torch
    from torchtitan.distributed.deepep import deepep
    from torchtitan.models.common.moe import token_dispatcher

    dispatcher = _config(num_max_tokens_per_rank=8).build()
    group = Mock()
    group.size.return_value = 2
    monkeypatch.setattr(token_dispatcher, "_ep_process_group", lambda: group)
    send = Mock(return_value=(object(), object(), object(), object()))
    monkeypatch.setattr(deepep, "dispatch_tokens", send)
    for tokens in (3, 8, 5):
        x = torch.empty(tokens, 256)
        scores = torch.empty(tokens, 2)
        ids = torch.empty(tokens, 2, dtype=torch.int32)
        result, counts, metadata = dispatcher.dispatch(x, scores, ids, torch.empty(tokens, 8, dtype=torch.bool))
        assert send.call_args.args[0] is x
        assert send.call_args.args[1] is ids
        assert send.call_args.args[2] is scores
        assert send.call_args.args[3:] == (4, 8)
        assert send.call_args.kwargs["num_tokens_per_rank"] == 8
        assert (result, counts, metadata.scores_R, metadata.state) == send.return_value
    assert send.call_count == 3


def test_deepep_dispatcher_rejects_a_local_count_above_the_bound(monkeypatch):
    """A rank holding more tokens than the bound must fail loudly, not hang."""
    import torch
    from torchtitan.models.common.moe import token_dispatcher

    dispatcher = _config().build()
    monkeypatch.setattr(token_dispatcher, "_ep_process_group", lambda: pytest.fail("EP group accessed"))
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
    assert type(standard.build()) is AllToAllTokenDispatcher

    hybridep = _config(comm_backend="hybridep")
    assert isinstance(hybridep, HybridEPTokenDispatcher.Config)
    assert hybridep.num_max_tokens_per_rank == 4096
    assert type(hybridep.build()) is HybridEPTokenDispatcher
