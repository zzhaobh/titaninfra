"""Topology, schedule and built-in predictor checks independent of a GPU process group."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace as NS

import pytest
import torch

from titaninfra.data.grain_layout import Member, columns, loss_by_dp, pipeline_groups


def _members(shape, order):
    coords = list(product(*(range(n) for n in shape)))
    ranks = dict(zip(coords, order, strict=True))
    result = [None] * len(coords)
    for coord in coords:
        axes = []
        for i, size in enumerate(shape):
            axes.append(tuple(ranks[(*coord[:i], x, *coord[i + 1 :])] for x in range(size)))
        result[ranks[coord]] = Member(*axes, cp_name=repr(axes[1]))
    return result


def test_noncontiguous_model_peers_and_conflicting_coordinates():
    order = [9, 8, 5, 6, 11, 4, 12, 7, 14, 3, 10, 15, 0, 13, 1, 2]
    mesh = _members((2, 2, 2, 2), order)
    assert columns(mesh, dp=2, tp=2, pp=2) == (tuple(order[:8]), tuple(order[8:]))
    for axis in ("dp", "cp", "tp", "pp"):
        broken = [replace(mesh[0], **{axis: getattr(mesh[0], axis)[::-1]}), *mesh[1:]]
        with pytest.raises(ValueError, match="mesh"):
            columns(broken, dp=2, tp=2, pp=2)
    with pytest.raises(ValueError, match="CP group identity"):
        columns([replace(mesh[0], cp_name="different"), *mesh[1:]], dp=2, tp=2, pp=2)
    with pytest.raises(ValueError, match="dimensions"):
        columns(mesh, dp=4, tp=2, pp=2)


def test_pipeline_groups_preserve_identity_not_copies_or_resampled_tails():
    batches = [object() for _ in range(6)]
    groups = pipeline_groups(batches, 3)
    assert groups == [batches[:3], batches[3:]]
    for width in (0, True, 4):
        with pytest.raises(ValueError, match="incomplete"):
            pipeline_groups(batches, width)
    with pytest.raises(ValueError):
        pipeline_groups([], 1)


def test_single_model_validator_rejects_partitioned_models_before_opening_data():
    from titaninfra.engine.grain import DenseValidator

    validator = NS(parallelism_context=NS(pp_enabled=True))
    for local in ([object()], [object(), object()]):
        with pytest.raises(ValueError, match="stage-aware"):
            DenseValidator.validate(validator, local, 1)


def test_loss_owners_sum_only_one_copy_of_each_cp_shard():
    parts = [(0.5, 0, 1), (None, 0, 1), (0.25, 0, 1), (0.0, 1, 1), (0.0, 1, 1)]
    assert loss_by_dp(parts, dp=2, cp=2) == [0.75, 0.0]
    for bad in (parts[1:], parts + [parts[0]]):
        with pytest.raises(ValueError, match="contribution count"):
            loss_by_dp(bad, dp=2, cp=2)


@pytest.mark.parametrize("family,depth", [("deepseek_v3", 1), ("deepseek_v4", 2)])
def test_real_meta_predictors_and_dispatcher_checks(family, depth):
    from titaninfra.config import MTPConfig
    from titaninfra.engine.grain import _verify_builtin_mtp
    from titaninfra.models import deepseek_v3, deepseek_v4

    factory = deepseek_v3 if family == "deepseek_v3" else deepseek_v4
    source = factory.model_registry("debugmodel")
    if depth > 1:
        source = replace(source, num_nextn_predict_layers=depth)
    spec = factory.enable_mtp(source, flavor="debugmodel")
    model = NS(tp=1, cp=1, pp=1, ep=1, ep_backend="standard", family=family)
    train = NS(seq_len=128, local_batch_size=1, mtp=MTPConfig())
    _verify_builtin_mtp(model, train, spec)
    with torch.device("meta"):
        decoder = spec.build()
    assert len(decoder.mtp_layers) == depth
    assert all(next(block.parameters()).is_meta for block in decoder.mtp_layers)
    with pytest.raises(ValueError, match="prediction layers"):
        _verify_builtin_mtp(model, train, source)
    for axis in ("tp", "cp", "pp", "ep"):
        unsupported = NS(**{**vars(model), axis: 2})
        with pytest.raises(ValueError, match="TP=CP=PP=EP=1"):
            _verify_builtin_mtp(unsupported, train, spec)
    dispatcher = spec.mtp_layers[-1].feed_forward.routed_experts.token_dispatcher
    dispatcher.num_experts += 1
    with pytest.raises(ValueError, match="token_dispatcher.num_experts"):
        _verify_builtin_mtp(model, train, spec)


@torch.no_grad()
def test_builtin_validation_uses_main_ce_only_with_real_grain_masks(tmp_path):
    from torchtitan.components.loss import CrossEntropyLoss

    from tests.test_grain_loader import build, config
    from tests.test_mtp_loader_targets import _stream
    from titaninfra.engine.grain import eval_loss
    from titaninfra.engine.mtp_objective import BuiltinMTPObjective

    stream = _stream(tmp_path / "samples.parquet", ["abcd", "xyz"], "no_pack")
    val = config(stream, num_mtp_layers=2).for_validation(-1, num_mtp_layers=2)
    first, second = list(build(val))
    assert first.as_input_dict()["loss_kwargs"]["mtp_target_mask"].tolist() == [True] * 3 + [False] * 2
    assert second.as_input_dict()["loss_kwargs"]["mtp_target_mask"].tolist() == [True] * 2 + [False] * 3
    calls = []

    class Decoder:
        def preprocess_inputs(self, batch, **kwargs):
            auxiliary = torch.full_like(batch["labels"], -100)
            return batch["input"], (batch["labels"], auxiliary, auxiliary), {}, batch["loss_kwargs"]

        def __call__(self, inputs):
            calls.append(inputs)
            main = torch.zeros(inputs.numel(), 256)
            other = torch.full_like(main, float("nan"))
            return main, other, other

    ce = CrossEntropyLoss(CrossEntropyLoss.Config())

    def main_ce(logits, labels, denominator, **kwargs):
        assert "mtp_target_mask" not in kwargs and denominator is None
        return ce(logits, labels, denominator, **kwargs)

    objective = BuiltinMTPObjective(main_ce, depths=2, mtp_scale=0.3)
    data = first.as_input_dict()
    loss, count = eval_loss(Decoder(), data, objective, None, None)
    assert count == 3 and len(calls) == 1
    assert "mtp_target_mask" in data["loss_kwargs"]
    assert loss == pytest.approx(3 * torch.log(torch.tensor(256.0)).item())
