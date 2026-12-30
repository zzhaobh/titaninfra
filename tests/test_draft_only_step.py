"""Native eager Mini steps with no policy optimizer, scheduler, or backward graph."""

import json
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config.parallelism import ParallelismConfig

from tests import test_inkling2_supervised_mtp as mini
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_mtp_training_stages import _batch
from titaninfra.config import DSparkConfig, StreamConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.data.grain_workers import Group
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine import grain
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.speculative.dspark import Inkling2DSparkDecoder

mini_backbone = mini.mini_backbone


@pytest.fixture
def build(mini_backbone, mtp_mesh, monkeypatch, tmp_path):
    """Supply the CPU launch context without constructing a target optimizer, even temporarily."""
    backbone = mini_backbone
    backbone._get_attention_metadata = lambda *args, **kwargs: {}
    backbone.tok_embeddings = nn.Embedding(2, 2304, dtype=torch.bfloat16)
    backbone.embed_norm = nn.LayerNorm(2304, dtype=torch.bfloat16)
    backbone.lm_head = nn.Linear(2304, 2, bias=False, dtype=torch.bfloat16)
    backbone.lm_head.weight = backbone.tok_embeddings.weight
    nn.init.zeros_(backbone.lm_head.weight)
    backbone.requires_grad_(False).eval()

    def make(*, chunked=False, muon=False):
        model = deepcopy(backbone)
        engine = object.__new__(TrainingEngine)
        engine.device = torch.device("cpu")
        engine.num_completed_steps = engine.ntokens_seen = 0
        engine.model_parts = [model]
        engine.optim = None
        engine.grain_group = Group()
        engine.parallelism_context = SimpleNamespace(
            pp_enabled=False,
            tp_enabled=False,
            cp_enabled=False,
            dp_enabled=False,
            ep_enabled=False,
            dp_replicate_enabled=False,
            cp=1,
            tp=1,
            ep=1,
            activate_spmd=lambda **kwargs: nullcontext(),
            spmd_dense_mesh=lambda: mtp_mesh,
            get_optional_mesh=lambda _: None,
        )
        engine.config = SimpleNamespace(
            training=SimpleNamespace(
                num_tokens_per_microbatch_per_dp_rank=8,
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=chunked,
            ),
            parallelism=ParallelismConfig(fsdp_defer_gradient_reduction=False),
            debug=SimpleNamespace(spmd_typechecking=False),
            dist_moe_runtime=None,
            sdc_replayer=None,
        )
        engine.garbage_collector = SimpleNamespace(run=lambda _: None)
        engine.max_num_documents = None
        engine.preprocess_inputs_kwargs = {}
        engine.flops_estimator = lambda _: 0
        engine._accelerator_graph_per_microbatch_group_enabled = False
        engine._initialize_forward_backward()
        model._skip_lm_head = chunked
        if chunked:
            engine.loss_fn = ChunkedLossWrapper.Config(num_chunks=2).build()
            engine.loss_fn.set_lm_head(model.lm_head)
        else:
            engine.loss_fn = CrossEntropyLoss.Config().build()
        decoder = mini._ProjectionDraft if muon else mini._Decoder
        monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *args, **kwargs: decoder()))
        request = DSparkConfig(raw_model_path=str(tmp_path), draft_only=True, anchors_per_microbatch=16, lr=0.01)
        private = resolve_mtp_optimizer(request, mini._target_optimizer(muon, lr=0.02))
        engine.mini_draft = SupervisedDraft(request, optimizer=private, grain=True)
        engine.mini_draft.initialize(engine.device)
        engine.monitor_mini_draft = True
        assert engine.draft_only
        return engine

    return make


def _forward(engine, *, empty=False):
    batches = [_batch("pretrain"), _batch("sft")]
    if empty:
        for batch in batches:
            batch.model_kwargs["loss_kwargs"]["mtp_target_mask"].zero_()
    return engine.forward_backward(
        microbatch_groups=[[batch] for batch in batches],
        global_loss_token_counts=sum(batch.loss_token_counts for batch in batches),
        global_routing_token_counts=sum(batch.routing_token_counts for batch in batches),
    )


def _states(engine):
    return {"train_state": engine, "inkling2_mtp": engine.mini_draft}


@pytest.mark.parametrize("failure", [None, "target", "head", "cleanup"])
def test_draft_only_finishes_target_after_last_chunk_per_microbatch(build, monkeypatch, failure):
    from torchtitan.distributed import fsdp

    engine = build(chunked=True)
    target = engine.model_parts[0]
    decoder = engine.mini_draft.draft.decoder
    before = deepcopy(decoder.state_dict())
    cleanup = fsdp.post_validate_fsdp_for_accelerator_graph
    objective = engine.loss_fn.loss_fn
    events = []

    def record(stage):
        assert not torch.is_grad_enabled()
        events.append(stage)
        if stage == failure and events.count("target") == 2:
            raise RuntimeError(f"{stage} failed")

    def finish(parts):
        assert parts is engine.model_parts
        cleanup(parts)
        record("cleanup")

    def loss(*args, **kwargs):
        result = objective(*args, **kwargs)
        record("ce")
        return result

    monkeypatch.setattr(fsdp, "post_validate_fsdp_for_accelerator_graph", finish)
    monkeypatch.setattr(engine.loss_fn, "loss_fn", loss)
    with (
        target.register_forward_pre_hook(lambda *_: record("target")),
        target.lm_head.register_forward_hook(lambda *_: record("head")),
        pytest.raises(RuntimeError, match=f"{failure} failed") if failure else nullcontext(),
    ):
        _forward(engine)
    full = ["target", "head", "ce", "head", "ce", "cleanup"]
    second = {"target": ["target", "cleanup"], "head": ["target", "head", "cleanup"]}
    assert events == full + second.get(failure, full)
    if failure:
        _assert_equal_state(decoder.state_dict(), before)
        assert engine.num_completed_steps == engine.mini_draft.draft.version == 0
        with pytest.raises(RuntimeError, match="committed"):
            engine.mini_draft.state_dict()
    else:
        engine.optim_step()
        assert engine.num_completed_steps == engine.mini_draft.draft.version == 1


@pytest.mark.parametrize(("chunked", "muon"), [(False, False), (True, True)])
def test_native_draft_only_commits_and_restores_without_advancing_the_target(build, tmp_path, chunked, muon):
    engine = build(chunked=chunked, muon=muon)
    target = engine.model_parts[0]
    draft = engine.mini_draft
    decoder = draft.draft.decoder
    frozen = deepcopy(target.state_dict())
    before = deepcopy(decoder.state_dict())
    modes = []

    def capture(_module, _inputs, output):
        modes.append((torch.is_grad_enabled(), output.requires_grad))

    with target.register_forward_hook(capture):
        result = _forward(engine)
    assert modes == [(False, False), (False, False)]
    assert len(target.trace) == 2 * 48
    assert not result.loss.requires_grad and result.loss.item() == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert engine.mini_draft_metrics["mtp/depth-1/count"] == 6
    assert engine.mini_draft_metrics["mtp/depth-2/count"] == 2
    assert engine.mini_draft_metrics["mtp/updated"] == 1
    assert any(not torch.equal(tensor, before[name]) for name, tensor in decoder.state_dict().items())
    with pytest.raises(RuntimeError, match="committed"):
        draft.state_dict()
    norm = engine.optim_step()
    assert norm.item() == pytest.approx(engine.mini_draft_metrics["mtp/grad_norm"]) and norm.item() > 0
    assert engine.num_completed_steps == 1 and engine.optim is None
    first = deepcopy(draft.state_dict())
    assert first["versions"].tolist() == [0, 1]

    _forward(engine, empty=True)
    assert engine.mini_draft_metrics["mtp/updated"] == 0
    assert engine.optim_step().item() == 0
    assert engine.num_completed_steps == 2
    _assert_equal_state(draft.state_dict(), first)
    path = tmp_path / "state"
    dcp.save(_states(engine), checkpoint_id=path, no_dist=True)
    resumed = build(chunked=chunked, muon=muon)
    dcp.load(_states(resumed), checkpoint_id=path, no_dist=True)
    assert resumed.num_completed_steps == 2
    _assert_equal_state(resumed.mini_draft.state_dict(), first)
    for run in (engine, resumed):
        _forward(run)
        run.optim_step()
        assert run.num_completed_steps == 3 and run.optim is None
        assert run.mini_draft.state_dict()["versions"].tolist() == [0, 2]
        model = run.model_parts[0]
        assert model.lm_head.weight is model.tok_embeddings.weight
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        _assert_equal_state(model.state_dict(), frozen)
    _assert_equal_state(resumed.mini_draft.state_dict(), draft.state_dict())


@pytest.mark.parametrize("violation", ["optimizer", "trainable", "grad", "training", "version"])
def test_reject_incomplete_freeze_before_any_forward(build, violation):
    engine = build()
    target = engine.model_parts[0]
    if violation == "optimizer":
        engine.optim = object()
    elif violation == "trainable":
        target.lm_head.weight.requires_grad_(True)
    elif violation == "grad":
        target.tok_embeddings.weight.grad = torch.ones_like(target.tok_embeddings.weight)
    elif violation == "training":
        target.train()
    else:
        engine.mini_draft.draft.version = 1
    with pytest.raises(ValueError, match="draft_only"):
        _forward(engine)
    assert not target.trace and engine.num_completed_steps == 0
    with pytest.raises(RuntimeError, match="committed"):
        engine.mini_draft.state_dict()


def test_nonfinite_target_loss_aborts_before_private_step(build):
    engine = build()
    decoder = engine.mini_draft.draft.decoder
    before = deepcopy(decoder.state_dict())
    engine.model_parts[0].lm_head.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="draft_only"):
        _forward(engine)
    _assert_equal_state(decoder.state_dict(), before)
    assert engine.num_completed_steps == 0
    with pytest.raises(RuntimeError, match="committed"):
        engine.mini_draft.state_dict()


def test_bad_binding_after_private_update_cannot_commit_or_checkpoint(build):
    engine = build()
    _forward(engine)
    engine.model_parts[0].lm_head.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen target"):
        engine.optim_step()
    assert engine.num_completed_steps == engine.mini_draft.draft.version == 0
    with pytest.raises(RuntimeError, match="committed"):
        engine.mini_draft.state_dict()


class _Digits:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(int, text))


@contextmanager
def _grain_run(root, engine, *, attempt=1, streams=False):
    from tests.test_grain_loader import config
    from tests.test_grain_unified_mix import build as open_loader

    source = root / "digits.jsonl"
    if not source.exists():
        # Each step consumes eight labels. The middle step has eight
        # separate one-label documents and hence no future labels.
        texts = ["010101010", *(["01"] * 8), "101010101"]
        source.write_text("".join(json.dumps({"id": str(i), "text": s}) + "\n" for i, s in enumerate(texts)))
    stream = StreamConfig(
        local=str(source), stream_id="digits", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    cfg = config(
        stream,
        processors=[_Digits],
        label_vocab_size=2,
        num_mtp_layers=1,
        lookahead=16,
        steps=3,
        stream_loss_ids=("digits",) if streams else (),
    )
    calls, reports = [], []

    def log(step, loss, maximum, norm, *, extra_metrics, **kwargs):
        metrics.step_last_log = step
        reports.append((step, loss.item(), norm.item(), extra_metrics))

    metrics = SimpleNamespace(
        scalars_enabled=True,
        step_last_log=0,
        should_log=lambda step: True,
        reset=lambda: None,
        flush=lambda: calls.append("flush"),
        log_async=log,
    )
    engine.optim = engine.mini_draft
    engine.checkpointer = SimpleNamespace(load_only=False, maybe_wait_for_staging=lambda: calls.append("wait"))
    if streams:
        engine.loss_fn = WeightedCELoss(engine.loss_fn)
    with open_loader(cfg, width=8) as dl, (root / f"steps-{attempt}.jsonl").open("w+") as journal:
        engine.grain_group = dl.group
        trainer = SimpleNamespace(
            dataloader=dl,
            engine=engine,
            metrics_processor=metrics,
            config=SimpleNamespace(training=SimpleNamespace(steps=dl.main_steps)),
            grain_target=dl.target,
            grain_key=grain.state(dl)["planner"]["key"],
            transaction=SimpleNamespace(run="offline", selection=SimpleNamespace(info=None), seen={}),
            output=SimpleNamespace(identity=SimpleNamespace(attempt=attempt)),
            events=journal,
        )
        yield trainer, calls, reports


def test_grain_draft_only_real_cursor_empty_step_and_resume(build, tmp_path):
    engine = build(chunked=True, muon=True)
    draft = engine.mini_draft
    target = deepcopy(engine.model_parts[0].state_dict())
    checkpoint = tmp_path / "offline"
    with _grain_run(tmp_path, engine, streams=True) as (trainer, calls, reports):
        dl = trainer.dataloader
        assert grain.check(trainer) == 0
        opt = draft.draft.optimizer
        assert engine.optim is draft and engine.optim.lr_schedulers is None and engine.optim.ema is None
        assert engine.optim.optimizers is opt.optimizers
        with engine.model_parts[0].register_forward_pre_hook(lambda *_: calls.append("target")):
            grain.update(trainer, grain.dense_step, iter(dl))
        assert calls == ["flush", "wait", "target"]
        assert grain.check(trainer) == 1
        first = deepcopy(draft.state_dict())
        assert first["versions"].tolist() == [0, 1]
        grain.update(trainer, grain.dense_step, iter(dl))
        assert grain.check(trainer) == dl.index == 2
        assert trainer.gradient_accumulation_steps == 8
        assert draft.draft.optimizer is opt
        _assert_equal_state(draft.state_dict(), first)
        dcp.save({**_states(engine), "dataloader": dl}, checkpoint_id=checkpoint, no_dist=True)
        grain.update(trainer, grain.dense_step, iter(dl))
        assert grain.check(trainer, finish=True) == 3
        assert draft.state_dict()["versions"].tolist() == [0, 2]
        _assert_equal_state(engine.model_parts[0].state_dict(), target)
        assert all(not p.requires_grad and p.grad is None for p in engine.model_parts[0].parameters())
        assert [extra["mtp/updated"] for _, _, _, extra in reports] == [1, 0, 1]
        for step, loss, norm, extra in reports:
            assert loss == pytest.approx(torch.log(torch.tensor(2.0)).item())
            assert norm == pytest.approx(extra["mtp/grad_norm"])
            assert (norm > 0) == (step != 2)
            assert extra["mtp/optimizer/muon/base_lr"] == pytest.approx(0.01)
            assert extra["grain/window_labels"] == extra["tokens_stream/digits"] == 8
            assert extra["n_tokens_seen"] == step * 8
        trainer.events.seek(0)
        events = [json.loads(line) for line in trainer.events]
        assert [e["lr"] for e in events] == [{}, {}, {}]
        assert [e["input_tokens_total"] for e in events] == [8, 16, 24]
        final = dl.state_dict()

    restored = build(chunked=True, muon=True)
    with _grain_run(tmp_path, restored, attempt=2, streams=True) as (trainer, _, resumed):
        dl = trainer.dataloader
        dcp.load({**_states(restored), "dataloader": dl}, checkpoint_id=checkpoint, no_dist=True)
        assert grain.check(trainer) == 2
        _assert_equal_state(restored.mini_draft.state_dict(), first)
        trainer.metrics_processor.step_last_log = 2
        grain.update(trainer, grain.dense_step, iter(dl))
        assert grain.check(trainer, finish=True) == 3 and dl.state_dict() == final
        assert resumed[0][:3] == reports[-1][:3]
        _assert_equal_state(restored.mini_draft.state_dict(), draft.state_dict())
        _assert_equal_state(restored.model_parts[0].state_dict(), target)
        with pytest.raises(RuntimeError, match="pending"):
            restored.optim_step()
        assert restored.num_completed_steps == dl.index == 3
        with pytest.raises(RuntimeError, match="committed"):
            grain.check(trainer)


@pytest.mark.parametrize("failure", ["staging", "journal"])
def test_grain_draft_only_rejects_partial_attempts(build, tmp_path, failure):
    engine = build()
    decoder = engine.mini_draft.draft.decoder
    before = deepcopy(decoder.state_dict())
    with _grain_run(tmp_path, engine) as (trainer, _, _):
        dl = trainer.dataloader
        if failure == "staging":

            def fail_wait():
                raise RuntimeError("staging failed")

            engine.checkpointer.maybe_wait_for_staging = fail_wait
        else:
            trainer.events.close()
        with pytest.raises((RuntimeError, ValueError), match="staging failed|closed file"):
            grain.update(trainer, grain.dense_step, iter(dl))
        if failure == "staging":
            assert not engine.model_parts[0].trace and dl.index == engine.num_completed_steps == 0
            _assert_equal_state(decoder.state_dict(), before)
        else:
            # Both in-memory cursors moved before the journal failed. They
            # must never provide a restart point for this failed attempt.
            assert dl.index == engine.num_completed_steps == 1
        assert trainer.grain_failed
        with pytest.raises(RuntimeError, match="committed"):
            engine.mini_draft.state_dict()
        with pytest.raises(RuntimeError, match="cannot reuse"):
            grain.update(trainer, grain.dense_step, iter(dl))
