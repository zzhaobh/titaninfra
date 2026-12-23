"""Check exact row preservation and conservative workload selection."""

from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.diagnostics.packing_balance import balance_rows


def _leaf(routing, loss, patches=0):
    # The R3 payload is deliberately opaque to the packing heuristic.
    options = {"routed_experts": object()}
    if patches:
        options.update(grid_thw=torch.tensor([[1, 1, patches]]), pixel_values=object())
    return SimpleNamespace(
        routing_token_counts=torch.tensor([routing]),
        loss_token_counts=torch.tensor([loss]),
        model_kwargs=options,
        behavior_logprobs=object(),
    )


def test_balances_existing_sparse_rows_without_touching_payloads():
    rows = tuple((_leaf(10, 7, 4), _leaf(9, 3, 3), _leaf(0, 0), _leaf(0, 0)) for _ in range(2))
    output, report = balance_rows(rows, dp_shard=2)
    assert report["changed"]
    repeat, repeated_report = balance_rows(rows, dp_shard=2)
    assert report == repeated_report
    assert [[id(leaf) for leaf in row] for row in output] == [[id(leaf) for leaf in row] for row in repeat]
    for source, placed, mapping in zip(rows, output, report["permutations"], strict=True):
        assert {id(leaf) for leaf in source} == {id(leaf) for leaf in placed}
        for destination, index in enumerate(mapping):
            assert placed[destination] is source[index]
            assert destination % 2 == index % 2
    for pressure in ("routing_tokens", "image_patches", "loss_tokens"):
        before, after = report["before"][pressure], report["after"][pressure]
        assert after["replica_total_tail"] < before["replica_total_tail"]
        assert after["rank_microbatch_peak"] == before["rank_microbatch_peak"]
        assert sum(after["rank_totals"]) == sum(before["rank_totals"])
        assert all(
            peak <= old for old, peak in zip(before["row_replica_peaks"], after["row_replica_peaks"], strict=True)
        )


def test_whole_replica_swap_can_improve_tail_where_single_coordinate_cannot():
    rows = tuple((_leaf(9, 9), _leaf(1, 1), _leaf(1, 1), _leaf(9, 9)) for _ in range(2))
    _, report = balance_rows(rows, dp_shard=2)
    assert report["changed"]
    assert report["after"]["routing_tokens"]["rank_totals"] == (10, 10, 10, 10)
    assert report["before"]["routing_tokens"]["row_replica_peaks"] == (10, 10)
    assert report["after"]["routing_tokens"]["row_replica_peaks"] == (10, 10)


def test_does_not_trade_routing_balance_for_vision_peak():
    rows = ((_leaf(10, 1), _leaf(2, 1, 10)), (_leaf(2, 1), _leaf(10, 1, 10)))
    output, report = balance_rows(rows, dp_shard=1)
    assert output == rows
    assert not report["changed"]
    assert report["after"] == report["before"]


def test_equal_load_stays_unchanged_and_unsupervised_real_inputs_are_counted():
    rows = tuple((_leaf(8, 0), _leaf(8, 0), _leaf(8, 0), _leaf(8, 0)) for _ in range(2))
    output, report = balance_rows(rows, dp_shard=2)
    assert output == rows
    assert not report["changed"]
    assert report["before"]["routing_tokens"]["rank_totals"] == (16, 16, 16, 16)
    assert report["before"]["loss_tokens"]["rank_totals"] == (0, 0, 0, 0)


def test_rejects_incomplete_rows_and_malformed_pressure():
    with pytest.raises(ValueError, match="two complete"):
        balance_rows([[_leaf(3, 2)]], dp_shard=2)
    with pytest.raises(ValueError, match="inconsistent"):
        balance_rows([[_leaf(0, 3), _leaf(0, 0)]], dp_shard=1)
    empty, result = balance_rows([], dp_shard=2)
    assert empty == () and not result["changed"]


@pytest.mark.parametrize("shape", [(2,), (1, 1), (0,)])
def test_balancing_rejects_non_policy_count_shapes(shape):
    invalid = _leaf(3, 2)
    invalid.loss_token_counts = torch.zeros(shape, dtype=torch.long)
    with pytest.raises(ValueError, match="unsupported shape"):
        balance_rows([[invalid, _leaf(0, 0)]], dp_shard=1)
