"""Check Grain's native delivery before graph replay without launching an accelerator."""

from dataclasses import replace

import pytest
import torch

from tests.test_grain_finite_text_tail import _source
from tests.test_grain_unified_mix import build
from titaninfra.config._execution import GrainGraph
from titaninfra.data.grain_layout import pipeline_groups
from titaninfra.data.grain_loader import validate_graph_inputs


def _cumulative(tmp_path, length):
    return replace(_source(tmp_path, ["A" * length], choose=1), global_batch_size=3)


def _draw(loader):
    update = loader.prepare_step()
    batches = iter(loader)
    groups = pipeline_groups([next(batches) for _ in range(update.gas)], loader.pipeline_width)
    return update, groups


@pytest.mark.parametrize(("length", "ledger"), [
    # Four whole shifted rows keep a three-row update and a one-row tail.
    (20, ((2, 12, 4, 0), (1, 4, 4, 0))),
    # A partial fifth row balances 19 labels at the closest row boundary.
    (24, ((1, 8, 0, 0), (2, 11, 4, 1))),
])
def test_actual_groups_and_denominator_follow_the_placed_tail(tmp_path, length, ledger):
    with build(_cumulative(tmp_path, length), width=4, rows=2) as loader:
        graph = GrainGraph(
            mode="per_group", groups=None, target=loader.target, local_batch_size=loader.m,
            seq_len=loader.size, dp=loader.dp_size, fsdp_defer_gradient_reduction=False,
        )
        for count, tokens, dummy, padding in ledger:
            saved = loader.state_dict()
            update, groups = _draw(loader)
            graph.validate_update(update, groups, stream_loss=True)
            assert len(groups) == update.gas == count
            assert update.physical_slots == count * 8
            assert (update.dummy_slots, update.in_row_padding) == (dummy, padding)
            assert update.rank_inputs == update.rank_losses == (tokens,)
            assert update.global_loss_tokens == update.global_input_tokens == tokens
            assert sum(int(batch.loss_token_counts) for (batch,) in groups) == tokens
            for (batch,) in groups:
                ids = batch.model_kwargs["loss_kwargs"]["stream_ids"]
                assert torch.equal(ids == -1, batch.padding_mask)
                assert torch.equal(batch.labels == -100, batch.padding_mask)
            with pytest.raises(ValueError, match="group count"):
                graph.validate_update(update, groups + [groups[-1]], stream_loss=True)
            assert loader.state_dict() == saved
            loader.commit(update.step)
        assert loader.prepare_step() is None


def test_graph_rejects_changed_group_metadata_before_replay(tmp_path, monkeypatch):
    with build(_cumulative(tmp_path, 20), width=4, rows=2) as loader:
        saved = loader.state_dict()
        _, groups = _draw(loader)
        last = groups[-1][0]
        strided = torch.zeros(16, dtype=torch.long)[::2]
        changes = (
            {"input": strided},
            {"positions": last.positions.to(device="meta")},
            {"labels": None},
            {"padding_mask": last.padding_mask.to(torch.uint8)},
            {"routing_token_counts": last.routing_token_counts.squeeze(0)},
            {"loss_token_counts": last.loss_token_counts.int()},
            {"model_kwargs": {"loss_kwargs": {"stream_ids": torch.zeros(16, dtype=torch.int32)[::2]}}},
        )

        def unexpected_read(*args, **kwargs):
            pytest.fail("graph layout validation reread tensor values")

        with monkeypatch.context() as patch:
            for method in ("item", "sum", "tolist", "__bool__", "__int__"):
                patch.setattr(torch.Tensor, method, unexpected_read)
            validate_graph_inputs(groups, width=8, stream_loss=True)
            for change in changes:
                altered = [groups[0], [replace(last, **change)]]
                with pytest.raises(ValueError, match="accelerator_graph"):
                    validate_graph_inputs(altered, width=8, stream_loss=True)
        assert loader.state_dict() == saved


@pytest.mark.parametrize("field", ["padding_mask", "labels", "stream_ids"])
def test_draw_rejects_last_group_value_drift_before_replay(tmp_path, field):
    with build(_cumulative(tmp_path, 20), width=4, rows=2) as loader:
        saved = loader.state_dict()
        update = loader.prepare_step()
        assert update.gas == 2
        last = loader.batches[-1]
        tensor = last.model_kwargs["loss_kwargs"][field] if field == "stream_ids" else getattr(last, field)
        # Same layout and counts. A write through NumPy evades Tensor version checks.
        tensor.numpy()[-1] = 0
        with pytest.raises(ValueError, match="prepared batch drift"):
            _draw(loader)
        assert loader.state_dict() == saved
