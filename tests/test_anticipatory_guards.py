"""Reject a stale spike before it can occupy the recovery marker for a FULL snapshot."""

from unittest.mock import patch

import pytest

pytest.importorskip("torchtitan.models.common.moe")

from tests.test_anticipatory_grain import _Rejected, _run, _step, inputs  # noqa: E402, F401


def test_spike_rechecks_drawn_rows_and_stream_ledger_before_publication(tmp_path, inputs):  # noqa: F811
    with _run(tmp_path, inputs, 1) as tx:
        for _ in range(16):
            _step(tx)
        assert tx.save(16)
        _step(tx)
        with pytest.raises(_Rejected) as exc:
            _step(tx, inject=True)
        signal = exc.value.args[0]
        dl = tx.trainer.dataloader
        marker = tx.root / f".grain-spike-{tx._commit_parent.receipt}.json"

        def reject():
            with pytest.raises(ValueError, match="stale Grain spike"):
                tx.publish_pending_spike(signal)
            assert not marker.exists()
            assert tx.pretraining_loss.step == dl.index == tx.trainer.engine.num_completed_steps == 17

        # Mutable tensors can change after the iterator checked the draw.
        # All these edits preserve the number of input and supervised tokens.
        batch = dl.batches[0]
        for tensor in (batch.input, batch.positions, batch.labels):
            original = tensor.clone()
            tensor[tensor.ne(-100)] ^= 1
            assert not tensor.equal(original)
            reject()
            tensor.copy_(original)

        ledger = dl.info.per_stream
        with patch.dict(ledger):
            ledger["other"] = ledger.pop(next(iter(ledger)))
            reject()
        with patch.object(dl, "seals", []):
            reject()
        with patch.object(dl, "poison", True):
            reject()
        with patch.object(dl, "causal_rows", True):
            reject()

        # A failed check leaves the receipt available for the original draw.
        assert tx.publish_pending_spike(signal)
        assert marker.is_file()
