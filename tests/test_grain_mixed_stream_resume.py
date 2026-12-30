"""Two-rank CPT + masked SFT with real Grain placement, stream CE, AdamW and DCP."""

import json
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.distributed.spmd_types import set_current_spmd_mesh

from tests.grain_train_support import recipe
from tests.test_grain_resume import setup
from tests.test_grain_unified_mix_monitoring import _Engine, _TokenModel
from tests.test_stream_loss_weighted import _ROOT, _VOCAB, _example
from titaninfra.checkpointing import grain as ck
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.optimizers.resume import LRSchedulersContainer as LR

_IDS = ("sft", "cpt")


def _sources(root):
    # The wire oracle tokenizes literal Qwen3 template fragments without the training encoder.
    tok = grain.Processor(str(_ROOT), True)()
    documents, targets = [], []
    for answer in ("done", "old"):
        sft, wire = _example(root, tok, name="sft", answer=answer, scale=0.25)
        documents.extend([json.loads(Path(sft.local).read_text())] * 2)
        targets.append(wire)
    width = 2 * len(targets[0][0])
    cpt, text = _example(root, tok, name="cpt", answer="", scale=1.0, text_length=width + 1)
    assert len(text[0]) == width == 2 * len(targets[1][0]) and targets[0] != targets[1]
    for stream, records in ((sft, documents), (cpt, [json.loads(Path(cpt.local).read_text())] * 2)):
        Path(stream.local).write_text(
            "".join(json.dumps(dict(row, id=f"{stream.stream_id}-{i}")) + "\n" for i, row in enumerate(records))
        )
    cfg = GrainLoader.Config(
        streams=[sft, cpt],
        stream_loss_ids=_IDS,
        shuffle=False,
        global_batch_size=2,
        steps=2,
        processors=[grain.Processor(str(_ROOT), flag, add_bos_eos=False) for flag in (True, False)],
        asset_files=[(str(_ROOT / "tokenizer.json"),)] * 2,
        label_vocab_size=_VOCAB,
    )
    return cfg, [(sft_row, text) for sft_row in targets]


def _start(stack, root, cfg, mesh, width, attempt):
    train = recipe(steps=2, seq_len=width, global_batch_size=2, optimizer={"implementation": "for-loop"})
    selection = ck.select(train, setup(root))
    if selection.info:
        opts = grain.resume_options(selection.data, train)
        cfg = replace(cfg, saved_target=opts["saved_target"], saved_mix_unit=opts["saved_mix_unit"])
    rank = mesh.get_local_rank()
    loader = cfg.build(
        dp_world_size=2,
        dp_rank=rank,
        tokenizer=None,
        vision_processor=None,
        max_context_length=width,
        num_tokens_per_microbatch=width,
    )
    stack.callback(loader.close)
    model = _TokenModel()
    optim = _build_optimizer_config(train, []).build(model_parts=[model])
    schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    lr = LR(schedule, optimizers=optim.optimizers, training_steps=loader.main_steps)
    engine = _Engine(
        model_parts=[model],
        num_completed_steps=0,
        device=torch.device("cpu"),
        optim=NS(
            optimizers=optim,
            lr_schedulers=lr,
            ema=None,
            _is_first_step_call=False,
            parallelism_context=NS(get_optional_mesh=lambda name: mesh if name == "loss" else None),
            parameters=list(model.parameters()),
            config=NS(max_norm=1.0),
            gradient_clipper=NS(clip_grad_norm_=lambda p, n, **kw: torch.nn.utils.clip_grad_norm_(p, n)),
        ),
    )
    manager = engine.checkpointer = TitanInfraCheckpointManager.Config(
        folder=str(root / "checkpoints"),
        keep_latest_k=0,
        interval=1,
        last_save_model_only=False,
        last_save_in_hf=False,
    ).build(
        model_parts=[model],
        optimizers=optim,
        lr_schedulers=lr,
        ema=None,
        sd_adapter=None,
        extra_states={"train_state": engine, "dataloader": loader},
    )
    stack.callback(manager.close)
    sink = Mock(scalars_enabled=True, data_loading_times=[], _pending=None)
    sink.should_log.return_value = True
    trainer = NS(
        dataloader=loader,
        engine=engine,
        metrics_processor=sink,
        config=NS(training=NS(steps=loader.main_steps), optim=NS(lr_scheduler=schedule)),
        output=NS(identity=NS(run_id="mixed", attempt=attempt)),
        events=stack.enter_context((root / f"events-{rank}-{attempt}").open("w")),
        grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
    )
    tx = trainer.transaction = ck.Transaction(trainer, selection, train)
    tx.validate(tx.load(manager.load))
    assert loader.mix_unit == "input_tokens" and loader.index == engine.num_completed_steps == attempt - 1
    return trainer


def _expected(weight, rows):
    """One long text row and two short SFT rows. Ignore physical order, padding and the Grain ledger."""
    counts, sums, weighted = [], [], []
    for (inputs, labels, scales), copies in zip(rows, (2, 1), strict=True):
        keep = torch.tensor(labels).ne(-100)
        scores = weight[torch.tensor(inputs)[keep] % 31].double()
        targets = torch.tensor(labels)[keep] % 31
        ce = scores.logsumexp(1) - scores.gather(1, targets[:, None]).flatten()
        counts.append(copies * len(ce))
        sums.append(float(ce.detach().mean()))
        weighted.append(copies * (ce * torch.tensor(scales)[keep]).sum())
    n = sum(counts)
    assert 0 < counts[0] < counts[1]
    metrics = {}
    for i, sid in enumerate(_IDS):
        metrics[f"tokens_stream/{sid}"] = counts[i]
        metrics[f"ratio_stream/{sid}"] = counts[i] / n
        metrics[f"input_ratio_stream/{sid}"] = 0.5
        metrics[f"loss_stream/{sid}"] = sums[i]
        metrics[f"loss_contribution_stream/{sid}"] = float(weighted[i].detach()) / n
    return n, sum(weighted) / n, metrics


def _advance(trainer, rows, expected):
    engine, loader, sink = trainer.engine, trainer.dataloader, trainer.metrics_processor
    model = engine.model_parts[0]
    n, reference_loss, metrics, gradient, weights = expected
    unit = loader.prepare_step()
    width = len(rows[1][0])
    assert unit.global_loss_tokens == n and unit.global_input_tokens == 2 * width
    assert unit.gas == 2 and unit.dummy_slots == unit.in_row_padding == width
    assert [unit.per_stream[s].input_tokens for s in _IDS] == [width, width]
    criterion = WeightedCELoss(CrossEntropyLoss.Config().build())
    engine.optim.optimizers.zero_grad()
    model.observations.clear()

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        assert int(global_loss_token_counts) == n and int(global_routing_token_counts) == 2 * width
        value = torch.zeros(())
        for (batch,) in microbatch_groups:
            data = batch.as_input_dict()
            active = ~batch.padding_mask
            loss_kwargs = data["loss_kwargs"]
            owners = loss_kwargs["stream_ids"]
            if active.any():
                index = int(active.sum() == width)
                assert owners[active].eq(index).all()
                x, y, w = rows[index]
                assert batch.input[active].tolist() == x and batch.labels[active].tolist() == y
                assert loss_kwargs["loss_weights"][active].tolist() == w
            assert batch.labels[~active].eq(-100).all() and owners[~active].eq(-1).all()
            x, labels, kwargs, loss = model.preprocess_inputs(data)
            value = value + criterion(model(x, **kwargs), labels, global_loss_token_counts, **loss)[0]
        value.backward()
        dist.all_reduce(model.table.weight.grad)
        engine.loss = value.detach()
        return NS(loss=engine.loss, num_flops=1)

    engine.forward_backward = forward_backward
    sink.step_last_log = engine.num_completed_steps
    resets = sink.reset.call_count
    grain.update(trainer, grain.dense_step, iter(loader))
    assert sink.reset.call_count == resets + 1 and sink.data_loading_times == []
    assert len(model.observations) == unit.gas and loader.index == engine.num_completed_steps
    report = sink.log_async.call_args
    assert report.args[0] == loader.index
    assert float(report.args[1]) == pytest.approx(reference_loss, rel=2e-6)
    for key, value in metrics.items():
        assert report.kwargs["extra_metrics"][key] == pytest.approx(value, rel=2e-6)
    torch.testing.assert_close(model.table.weight.grad, gradient, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(model.table.weight, weights, atol=2e-7, rtol=1e-6)
    return unit


def _worker(rank, root, cfg, steps):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        axes = init_device_mesh("cpu", (2, 1, 1), mesh_dim_names=("dp", "cp", "tp"))
        with set_current_spmd_mesh(axes), ExitStack() as stack:
            torch.manual_seed(73)
            width = len(steps[0][1][0])
            live = _start(stack, root, cfg, axes["dp"], width, 1)
            ref = torch.nn.Parameter(live.engine.model_parts[0].table.weight.detach().clone())
            opt = torch.optim.AdamW([ref], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
            for step, rows in enumerate(steps):
                opt.zero_grad()
                n, loss, stats = _expected(ref, rows)
                loss.backward()
                assert ref.grad.norm() < 1
                opt.step()
                expected = n, float(loss.detach()), stats, ref.grad, ref.detach()
                if step == 0:
                    _advance(live, rows, expected)
                    assert live.transaction.save(1)
                else:
                    restored = _start(stack, root, cfg, axes["dp"], width, 2)
                    assert live.dataloader.state_dict() == restored.dataloader.state_dict()
                    assert (
                        live.engine.optim.lr_schedulers.get_metrics()
                        == restored.engine.optim.lr_schedulers.get_metrics()
                    )
                    assert _advance(live, rows, expected) == _advance(restored, rows, expected)
                    assert live.dataloader.state_dict() == restored.dataloader.state_dict()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_rank_mixed_cpt_sft_updates_and_dcp_resume(tmp_path):
    cfg, steps = _sources(tmp_path)
    torch.multiprocessing.spawn(_worker, args=(tmp_path, cfg, steps), nprocs=2)
