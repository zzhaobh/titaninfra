"""Exercise the per-group preflight and native Grain update on two CPU ranks, without device capture."""

import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from titaninfra.config._execution import GrainGraph, resolve_execution
from titaninfra.engine import grain
from titaninfra.monitoring.stream_loss import STREAM_SUMS, stream_sums

_WIDTH = 128
# Adjacent sentences never fit in one row. Historical row rounding chose
# one source document per update, including three with a final dummy.
_LENGTHS = ((128, 128), (78, 81, 85), (128, 128), (89, 88, 91), (128, 128), (80, 80, 82))
# With two rows per group the nearest second boundary is 415, not 628.
# The third draw carries the 97-token deficit, the fourth repays the 77-token
# surplus, and the seventh combines the last row with three from the next epoch.
_GROUP_ROWS = (2, 2, 4, 2, 2, 2, 4, 2)


def _sentences(step):
    return [chr(65 + 3 * step + i) * n + "." for i, n in enumerate(_LENGTHS[step])]


def _open(cfg, rank):
    return closing(cfg.build(
        dp_world_size=2, dp_rank=rank, tokenizer=None, vision_processor=None,
        max_context_length=_WIDTH, num_tokens_per_microbatch=_WIDTH,
    ))


def _check_execution(group, cfg, rank):
    """Even an eager or unbound worker must take part in the startup vote."""
    train = recipe(
        accelerator_graph="auto", seq_len=_WIDTH, global_batch_size=cfg.global_batch_size, steps=cfg.steps,
        grain_budget_policy=cfg.budget_policy, grain_end_policy=cfg.mode, shuffle=False,
    )
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")

    def resolve(supported):
        return resolve_execution(train, model, streams=cfg.streams, graphs_supported=supported)

    def vote(execution, *, defer=False, disabled=None, per_group=None):
        training = NS(
            disable_accelerator_graphs=execution.disable_accelerator_graphs if disabled is None else disabled,
            accelerator_graph_per_microbatch_group=(
                execution.accelerator_graph_per_microbatch_group if per_group is None else per_group
            ),
        )
        parallelism = NS(fsdp_defer_gradient_reduction=defer)
        return grain._agree_execution(group, execution, NS(training=training, parallelism=parallelism))

    replay = resolve(True)
    assert replay.mode == "per_group"
    with pytest.raises(ValueError, match="DP disagreement"):
        vote(resolve(rank == 0))
    # The provisional 'off' flags are identical to the bound eager flags.
    with pytest.raises(ValueError, match="rank 1: .*pending"):
        vote(resolve(None if rank == 1 else False))
    with pytest.raises(ValueError, match="rank 1: .*flags"):
        vote(replay, per_group=rank == 0)
    with pytest.raises(ValueError, match="rank 1: .*flags"):
        vote(resolve(False), disabled=rank == 0)
    with pytest.raises(ValueError, match="DP disagreement"):
        vote(resolve(False), defer=rank == 1)
    assert vote(resolve(False), defer=True) == ("off", True)
    assert vote(replay) == ("per_group", False)


def _check_rejected_group(trainer, cfg, rank, expected):
    """Break only the last group on one rank after delivery, leaving the sealed loader intact."""
    before = trainer.dataloader.state_dict()
    with _open(cfg, rank) as restored:
        restored.load_state_dict(before)
        assert restored.prepare_step() == expected and expected.gas == 2
        engine = NS(**vars(trainer.engine))
        engine.forward_backward = Mock(side_effect=AssertionError("entered forward before the rank vote"))
        failed = NS(**vars(trainer))
        failed.engine, failed.dataloader = engine, restored

        def corrupt():
            batches = iter(restored)
            yield next(batches)
            tail = next(batches)
            yield replace(tail, positions=tail.positions.int()) if rank == 1 else tail

        with pytest.raises(ValueError, match="rank 1: .*accelerator_graph"):
            grain.update(failed, grain.dense_step, corrupt())
        engine.forward_backward.assert_not_called()
        assert failed.grain_failed and restored.state_dict() == before
        assert restored.index == engine.num_completed_steps == expected.step
        with pytest.raises(RuntimeError, match="cannot reuse failed attempt"):
            grain.update(failed, grain.dense_step, iter(restored))


def _check_rejected_metrics(trainer, cfg, rank, expected):
    """One missing metric after a successful backward must abort both ranks before clipping."""
    before = trainer.dataloader.state_dict()
    monitored = replace(cfg, stream_loss_ids=(cfg.streams[0].resolve_stream_id(),))
    with _open(monitored, rank) as restored:
        restored.load_state_dict(before)
        assert restored.prepare_step() == expected and expected.gas == 2
        failed = NS(**vars(trainer))
        failed.dataloader = restored
        failed.metrics_processor = NS(
            scalars_enabled=True, should_log=lambda step: False, step_last_log=0, _pending=None,
        )
        with patch.object(failed.engine.optim.gradient_clipper, "clip_grad_norm_") as clip:
            with pytest.raises(ValueError, match=rf"rank 1: .*group 1 missing {STREAM_SUMS}"):
                grain.update(failed, grain.dense_step, iter(restored))
            clip.assert_not_called()
        assert failed.grain_failed and restored.state_dict() == before
        assert restored.index == failed.engine.num_completed_steps == expected.step
        assert not failed._grain_stream_loss._pending.any()
        assert failed._grain_stream_loss.flush() == {}


def _run(loader, cfg, rank, events):
    seed = torch.Generator().manual_seed(31)
    weight = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.float64, generator=seed))
    optimizer = torch.optim.AdamW([weight], lr=0.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    engine = NS(
        num_completed_steps=0, device=weight.device, checkpointer=NS(load_only=True),
        grain_graph=GrainGraph(
            mode="per_group", groups=None, target=loader.target, local_batch_size=1,
            seq_len=_WIDTH, dp=2, fsdp_defer_gradient_reduction=False,
        ),
        optim=NS(
            _is_first_step_call=False, optimizers=optimizer, ema=None, parameters=[weight],
            config=NS(max_norm=2.0), parallelism_context=NS(get_optional_mesh=lambda name: None),
            lr_schedulers=NS(get_metrics=dict, step=scheduler.step),
            gradient_clipper=NS(clip_grad_norm_=lambda p, n, **kw: torch.nn.utils.clip_grad_norm_(p, n)),
        ),
    )
    trainer = NS(
        engine=engine, dataloader=loader, events=events, metrics_processor=NS(scalars_enabled=False),
        output=NS(identity=NS(attempt=1)), transaction=NS(run="variable", selection=NS(info=None), seen={}),
    )
    calls = []

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        # The CPU fixture substitutes only the device runner. Even a dummy group
        # participates in the same sequence of gradient reductions as its peer.
        calls.append((len(microbatch_groups), int(global_loss_token_counts), int(global_routing_token_counts)))
        engine.loss = weight.new_zeros(())
        weight.grad = torch.zeros_like(weight)
        metrics = []
        for (batch,) in microbatch_groups:
            valid = ~batch.padding_mask
            assert torch.equal(valid, batch.labels.ne(-100))
            assert batch.positions[valid].tolist() == list(range(int(valid.sum())))
            assert batch.positions[~valid].eq(-1).all()
            if "loss_kwargs" in batch.model_kwargs:
                ids = batch.model_kwargs["loss_kwargs"]["stream_ids"]
                ce = F.cross_entropy(weight[batch.input], batch.labels, reduction="none")
                metrics.append([{STREAM_SUMS: stream_sums(ids, ce, ce, batch.labels, count=1)}])
                loss = ce.sum() / global_loss_token_counts
            else:
                loss = F.cross_entropy(weight[batch.input], batch.labels, reduction="sum") / global_loss_token_counts
            (grad,) = torch.autograd.grad(loss, weight)
            if not valid.any():
                assert not grad.any() and loss.item() == 0
            dist.all_reduce(grad)
            weight.grad.add_(grad)
            engine.loss.add_(loss.detach())
        # Only the deliberately rejected attempt requests stream metrics.
        if metrics and rank == 1:
            del metrics[-1][0][STREAM_SUMS]
        return NS(loss=engine.loss, loss_metrics=metrics, num_flops=1)

    engine.forward_backward = forward_backward
    grouped = cfg.saved_group_layout is None
    counts = _GROUP_ROWS if grouped else tuple(map(len, _LENGTHS))
    sentences = [s for i in range(len(_LENGTHS)) for s in _sentences(i)]
    consumed = committed = 0
    first_double = counts.index(4 if grouped else 3)
    for step, count in enumerate(counts):
        rows = [sentences[i % len(sentences)] for i in range(consumed, consumed + count)]
        lengths = [len(sentence) - 1 for sentence in rows]
        update = loader.prepare_step()
        loader.group.agree(lambda update=update: update)
        groups = (count + 1) // 2
        n = sum(lengths)
        assert update.gas == groups and update.global_input_tokens == update.global_loss_tokens == n
        assert update.physical_slots == groups * 2 * _WIDTH
        assert update.in_row_padding == len(lengths) * _WIDTH - n
        assert update.dummy_slots == (2 * groups - len(lengths)) * _WIDTH
        observed = loader.group.collect(lambda: [int((~b.padding_mask).sum()) for b in loader.batches])
        assert all(len(row) == groups for row in observed)
        assert tuple(map(sum, observed)) == update.rank_inputs == update.rank_losses
        expected_rows = lengths + [0] * (2 * groups - count)
        assert sorted(observed[0] + observed[1]) == sorted(expected_rows)
        previous = weight.detach().clone()
        if step == first_double:
            _check_rejected_group(trainer, cfg, rank, update)
            _check_rejected_metrics(trainer, cfg, rank, update)
            assert calls[-1] == (groups, n, n) and len(calls) == step + 1
            assert int(optimizer.state[weight]["step"]) == scheduler.last_epoch == step
            assert torch.equal(weight, previous)

        # Independent CE over the source sentences, excluding all physical padding.
        inputs = torch.tensor(list(map(ord, "".join(s[:-1] for s in rows))))
        labels = torch.tensor(list(map(ord, "".join(s[1:] for s in rows))))
        expected = F.cross_entropy(weight[inputs], labels)
        (gradient,) = torch.autograd.grad(expected, weight)
        before = len(calls)
        grain.update(trainer, grain.dense_step, iter(loader))
        assert calls[-1] == (groups, n, n) and len(calls) == before + 1
        dist.all_reduce(engine.loss)
        torch.testing.assert_close(engine.loss, expected)
        torch.testing.assert_close(weight.grad, gradient)
        assert not torch.equal(weight, previous)
        assert loader.index == engine.num_completed_steps == scheduler.last_epoch == step + 1
        assert int(optimizer.state[weight]["step"]) == step + 1
        consumed += count
        committed += n
        assert loader.committed_input_tokens == committed
        planner = json.loads(loader.state_dict()["data_plan"])["planner"]
        assert planner.get("group_layout") == ([2, 1, 1] if grouped else None)
        cursor = planner["cursor"]
        assert cursor["last_row_id"] == consumed - 1
        assert (cursor["epoch"], cursor["offset"] - 1) == divmod(consumed - 1, len(sentences))
    assert loader.prepare_step() is None


def _worker(rank, root, cfg):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90),
    )
    try:
        with _open(cfg, rank) as loader, (root / f"events-{rank}").open("x") as events:
            _check_execution(loader.group, cfg, rank)
            _run(loader, cfg, rank, events)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize(
    "saved,gas,tokens",
    [
        pytest.param((), [1, 2, 1, 2, 1, 2], [256, 244, 256, 268, 256, 242], id="historical-rows"),
        pytest.param(None, [1, 1, 2, 1, 1, 1, 2, 1], [256, 159, 430, 179, 256, 160, 416, 166], id="fresh-groups"),
    ],
)
def test_variable_sentence_groups_and_rank_failure_before_forward(tmp_path, saved, gas, tokens):
    docs = ["".join(_sentences(i)) for i in range(len(_LENGTHS))]
    source = stream(tmp_path, docs, pack_strategy="sentence_boundary", sentence_end_tokens=["."])
    cfg = config(
        source.config, mode="infinite", budget_policy="cumulative",
        global_batch_size=2, steps=len(tokens), lookahead=16, saved_group_layout=saved,
    )
    torch.multiprocessing.spawn(_worker, args=(tmp_path, cfg), nprocs=2)
    events = [json.loads(line) for line in (tmp_path / "events-0").read_text().splitlines()]
    assert [e["step"] for e in events] == list(range(len(tokens)))
    assert [e["gas"] for e in events] == gas
    assert [e["global_loss_tokens"] for e in events] == tokens
    if saved is None:
        assert all(e["dummy_slots"] == 0 for e in events)
        # Logical rows stay ordered across the epoch boundary despite DP cost sorting.
        assert [parts for _, parts in events[6]["coordinates"]["rows"]] == [
            [[0, 5, 5, 162, 245]],
            [[1, 0, 0, 0, 129]],
            [[1, 0, 0, 129, 258]],
            [[1, 1, 1, 0, 79]],
        ]
    assert not (tmp_path / "events-1").read_text()
