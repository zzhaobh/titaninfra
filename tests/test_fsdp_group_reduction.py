"""Exercise the pinned engine's actual accumulation loop without a device or process group."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torchtitan.training_engine import TrainingEngine

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config._execution import resolve_execution


class _Part(torch.nn.Module):
    """Record the synchronization boundaries that the engine requests from each FSDP root."""

    def __init__(self, events, index):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.events = events
        self.index = index

    def set_requires_all_reduce(self, value):
        self.events.append(("replica", self.index, value))

    def set_is_last_backward(self, value):
        self.events.append(("last", value))

    def set_reshard_after_backward(self, value):
        self.events.append(("reshard", value))

    def set_requires_gradient_sync(self, value):
        self.events.append(("sync", value))

    def preprocess_inputs(self, inputs, *, global_routing_token_counts, **kwargs):
        assert global_routing_token_counts.item() == 99
        self.events.append(("prepare", inputs["index"]))
        return torch.tensor(float(inputs["index"])), None, {}, {}

    def forward(self, x):
        self.events.append(("forward", int(x)))
        return self.weight * x


def _loss(pred, labels, *, global_loss_token_counts):
    return pred / global_loss_token_counts, {"prediction": pred}


def _batch(index):
    return SimpleNamespace(
        as_input_dict=lambda: {"index": index},
        to_input_dict=lambda device, non_blocking: {"index": index},
    )


def _engine(parallelism, execution, events):
    # Leave the real eager/lazy setup, preprocessing, accumulation and loss accounting intact.
    engine = TrainingEngine.__new__(TrainingEngine)
    engine.device = torch.device("cpu")
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            num_tokens_per_microbatch_per_dp_rank=1,
            disable_accelerator_graphs=execution.disable_accelerator_graphs,
            preprocess_microbatch_groups_lazily=execution.preprocess_microbatch_groups_lazily,
        ),
        parallelism=parallelism,
        debug=SimpleNamespace(spmd_typechecking=False),
        dist_moe_runtime=None,
        sdc_replayer=None,
    )
    pp = parallelism.pipeline_parallel_degree > 1
    engine.parallelism_context = SimpleNamespace(
        cp=1,
        dp_replicate_enabled=parallelism.data_parallel_replicate_degree > 1,
        pp_enabled=pp,
        activate_spmd=lambda **kwargs: nullcontext(),
    )
    engine.model_parts = [_Part(events, i) for i in range(2 if pp else 1)]
    engine.optim = engine.model_parts[0]
    engine.garbage_collector = SimpleNamespace(run=lambda step: None)
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.max_num_documents = None
    engine.preprocess_inputs_kwargs = {}
    engine.flops_estimator = lambda batch: 3
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine.loss_fn = _loss
    engine.pp_has_first_stage = engine.pp_has_last_stage = True

    def schedule(*, arg_mbs, loss_kwarg_mbs, finalize_gradients, losses, **kwargs):
        events.append(("finalize", finalize_gradients))
        for (x,), options in zip(arg_mbs, loss_kwarg_mbs, strict=True):
            loss, metrics = _loss(
                engine.model_parts[0](x), None, global_loss_token_counts=options["global_loss_token_counts"]
            )
            options["loss_metrics"].update(metrics)
            loss.backward()
            losses.append(loss)

    engine.pp_schedule = SimpleNamespace(step=schedule)
    engine._initialize_forward_backward()
    return engine


@pytest.mark.parametrize("pp", [False, True])
@pytest.mark.parametrize("replica", [False, True])
@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_reduction_at_accumulation_group_boundaries(pp, replica, groups, defer, lazy):
    model = make_test_model_config(
        name="qwen3/0.6B",
        pp=2 if pp else 1,
        num_pp_microbatches=2 if pp else 1,
        dp_shard=2,
        dp_replicate=2 if replica else 1,
        fsdp_defer_gradient_reduction=defer,
    )
    train = make_test_train_config(
        data_loading="full_preload", accelerator_graph="off", preprocess_microbatch_groups_lazily=lazy
    )
    events = []
    parallelism = model.to_torchtitan_parallelism_config()
    engine = _engine(parallelism, resolve_execution(train, model), events)
    width = 2 if pp else 1
    count = groups * width
    indices = [range(i * width + 1, (i + 1) * width + 1) for i in range(groups)]
    expected = [] if lazy else [("prepare", i) for i in range(1, count + 1)]
    for group, batch in enumerate(indices):
        last = group == groups - 1
        if lazy:
            expected.extend(("prepare", i) for i in batch)
        if replica:
            expected.extend(("replica", part, last) for part in range(len(engine.model_parts)))
        if pp:
            expected.append(("finalize", not defer or last))
        elif defer:
            expected.extend([("last", last), ("reshard", last), ("sync", last)])
        expected.extend(("forward", i) for i in batch)

    # A second update must restore the same boundary flags and clear the previous gradient.
    for step in range(2):
        events.clear()
        result = engine.forward_backward(
            microbatch_groups=[[_batch(i) for i in batch] for batch in indices],
            global_loss_token_counts=count,
            global_routing_token_counts=torch.tensor(99),
        )
        assert events == expected
        assert engine.num_accumulation_steps == groups
        assert engine.ntokens_seen == count * (step + 1)
        assert result.num_flops == count * 3
        assert not result.loss.requires_grad
        assert result.loss.item() == pytest.approx(count + 1)
        assert engine.model_parts[0].weight.grad.item() == pytest.approx((count + 1) / 2)
        assert [[m["prediction"].item() for m in row] for row in result.loss_metrics] == [
            [2 * i for i in batch] for batch in indices
        ]
        engine.num_completed_steps += 1
