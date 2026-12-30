"""Count flat collation calls and compare the sealed reference on the same draw."""

from contextlib import closing

import pytest
import torch

from tests.test_grain_loader import build, config
from tests.test_grain_plan import stream
from titaninfra.data.grain_loader import _batch_id
from titaninfra.data.grain_packing import flat_tensor_id, tensor_id
from titaninfra.data.token_collators import _CheckedCollator, _FlatTokenCollator


def test_patch_identity_matches_actual_concatenation():
    patches = torch.arange(90, dtype=torch.float32).reshape(5, 3, 6)
    parts = [patches[:2, :, ::2], patches[2:, :, ::2]]
    assert flat_tensor_id(parts) == tensor_id(torch.cat(parts))
    with pytest.raises(ValueError, match="inconsistent"):
        flat_tensor_id([parts[0], parts[1].reshape(3, 9)])


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_flat_collation_calls_and_reference_replay(tmp_path, monkeypatch, m, weighted):
    source = stream(tmp_path, ["abcdef", "abcd", "xyz"], pack_strategy="no_pack")
    cfg = config(source.config, steps=1, weighted=weighted, stream_loss_ids=("a",) if weighted else ())
    native = _FlatTokenCollator.__call__
    calls = []

    def observe(self, rows):
        calls.append(self)
        return native(self, rows)

    monkeypatch.setattr(_FlatTokenCollator, "__call__", observe)
    with closing(build(cfg, m)) as loader:
        start = loader.state_dict()
        info = loader.prepare_step()
        seals = tuple(loader.seals)
        checked = loader.collate
        assert calls == [checked.collate] * info.gas

        # Compare a second collation only in this control.
        loader.load_state_dict(start)

        def compare(rows):
            reference = _batch_id(checked.collate(rows))
            actual = checked(rows)
            assert _batch_id(actual) == reference
            return actual

        loader.collate = compare
        calls.clear()
        assert loader.prepare_step() == info
        assert tuple(loader.seals) == seals
        assert calls == [checked.collate] * (2 * info.gas)


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("fault", ["input_alias", "weight_alias", "label_shape", "routing_dtype", "extra_kwarg"])
def test_flat_collation_rejects_drift_before_draw(tmp_path, monkeypatch, fault, m):
    source = stream(tmp_path, ["abcd", "xyz"] * m, pack_strategy="no_pack")
    cfg = config(source.config, steps=1, weighted=True, stream_loss_ids=("a",))
    native = _CheckedCollator.__call__

    def corrupt(self, rows):
        if fault == "input_alias":
            rows[-1][0]["input"].numpy()[0] ^= 1
        if fault == "weight_alias":
            rows[-1][0]["loss_weights"].numpy()[0] = 0.25
        batch = native(self, rows)
        if fault == "label_shape":
            batch.labels = batch.labels.unsqueeze(0)
        if fault == "routing_dtype":
            batch.routing_token_counts = batch.routing_token_counts.int()
        if fault == "extra_kwarg":
            batch.model_kwargs["loss_kwargs"]["unexpected"] = batch.labels
        return batch

    with closing(build(cfg, m)) as loader:
        start = loader.state_dict()
        with monkeypatch.context() as patch:
            patch.setattr(_CheckedCollator, "__call__", corrupt)
            with pytest.raises(ValueError, match="batch tensor drift"):
                loader.prepare_step()
        assert loader.state_dict() == start
        loader.load_state_dict(start)
        batch = next(iter(loader))
        # The first wave takes the longer rows together, then the shorter ones.
        assert batch.model_kwargs["loss_kwargs"]["stream_ids"].tolist() == [0, 0, 0, -1, -1] * m
