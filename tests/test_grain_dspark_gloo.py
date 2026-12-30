"""Two CPU ranks restore a Grain FULL after a step with no future labels.

The joint Mini DistMuon FULL layout requires eight ranks. Exercise the joint
AdamW path here and inherited private DistMuon on the frozen-target path.
"""

import json
from contextlib import ExitStack
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import Optim
from torchtitan.config.configs import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
from torchtitan.distributed.parallelism_context import ParallelismContext

from tests.grain_train_support import recipe
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _assert_replicas
from tests.test_draft_only_step import _Digits
from tests.test_grain_draft_only_engine import _cpu_runtime
from tests.test_grain_draft_only_native import _Target
from tests.test_grain_loader import config
from tests.test_grain_resume import setup
from tests.test_inkling2_supervised_mtp import _ProjectionDraft
from tests.test_mtp_matrix import _config
from tests.test_mtp_sft_export import _assets
from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.checkpointing import grain as ck
from titaninfra.config import DSparkConfig, StreamConfig
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config, bind_mini_mtp_metrics
from titaninfra.engine.pretrain import _offline_draft_target
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.speculative.dspark import Inkling2DSparkDecoder


class _ShardedMini(_Target):
    def __init__(self):
        super().__init__()
        # The loop fixture's scalar multipliers need a shardable dimension.
        for layer in self.layers.values():
            layer.weight = torch.nn.Parameter(torch.ones(2304, dtype=torch.bfloat16))
        self._skip_lm_head = False

    def parallelize(self, *, parallelism_context, **kwargs):
        fully_shard(self, mesh=parallelism_context.get_mesh("dp"))
        # Grain already normalizes by the global label count. Keep the
        # divisor at one and use SUM since Gloo cannot execute PREMUL_SUM.
        disable_fsdp_gradient_division(self)
        self.set_force_sum_reduction_for_comms(True)
        return self

    def init_weights(self, *, buffer_device):
        # Keep the two projections separate and verify both through DCP.
        self.final_query = torch.zeros(2304)
        self.message_query = torch.zeros(12, 4, 2304)
        for p in self.parameters():
            p.zero_()


def _snapshot(trainer):
    engine = trainer.engine
    (model,) = engine.model_parts

    def local(x):
        if isinstance(x, DTensor):
            x = x.to_local()
        return x.detach().clone() if torch.is_tensor(x) else x

    assert isinstance(model.lm_head.weight, DTensor) and model.lm_head.weight.to_local().shape == (1, 2304)
    result = dict(
        target={name: local(p) for name, p in model.named_parameters()},
        draft=deepcopy(engine.mini_draft.state_dict()),
        cursor=trainer.dataloader.state_dict(),
        step=grain.check(trainer),
    )
    if engine.draft_only:
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert not {"optimizer", "lr_scheduler", "ema"}.intersection(engine.checkpointer.states)
    else:
        (optim,) = engine.optim.optimizers.optimizers
        assert set(optim.state) == set(model.parameters())
        result["moments"] = {
            name: {key: local(value) for key, value in optim.state[p].items()} for name, p in model.named_parameters()
        }
        result["phase"] = ck.phase(trainer, trainer.transaction.schedule)
    return result


def _run(root, source, *, frozen, saved=None):
    restart = saved is not None
    folder = root / ("resume" if restart else "full")
    hf = root / "hf"
    initial = root / "full/checkpoints/step-2" if restart else hf
    train = recipe(
        seq_len=8, steps=3, global_batch_size=2, shuffle=False,
        optimizer=_config() if frozen else {"implementation": "for-loop"},
        speculative=DSparkConfig(raw_model_path=str(root / "draft"), draft_only=frozen, lr=0.01),
        initial_load_path=str(initial), initial_load_in_hf=not restart, initial_load_model_only=not restart,
    )
    selection = ck.select(train, setup(folder, initial, hf=not restart))
    target, pin = _offline_draft_target(selection, hf, None) if frozen else (None, None)
    options = grain.resume_options(selection.data, train)
    optim = Optim.Config(lr_scheduler=LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=3)))
    if not frozen:
        optim.optimizer = _build_optimizer_config(train, [])
    snapshots, reports = {}, {}

    def observe(step, loss, maximum, norm, *, extra_metrics, **kwargs):
        snapshots[step] = _snapshot(trainer)
        draft = engine.mini_draft_metrics
        reports[step] = (float(loss), float(norm), draft["mtp/loss"], extra_metrics["mtp/updated"])

    metrics = NS(
        color=None, gpu_peak_flops=None, loggers=[], step_last_log=0, ntokens_since_last_log=0,
        data_loading_times=[], should_log=lambda step: True, reset=Mock(), flush=Mock(), close=Mock(),
        log_async=observe,
    )
    cfg = NS(
        model=NS(
            build=_ShardedMini, max_context_length=8, local_compile=None, traverse=lambda *_: (),
            get_parameter_counts=lambda model: (sum(p.numel() for p in model.parameters()),) * 2,
            build_flops_estimator=lambda model, *, seq_len: lambda _: 0,
        ),
        dataloader=config(
            source, processors=[_Digits], label_vocab_size=2, num_mtp_layers=1, steps=3, lookahead=16,
            global_batch_size=2, saved_target=options.get("saved_target"), saved_mix_unit=options.get("saved_mix_unit"),
        ),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=8, disable_accelerator_graphs=True),
        precision=PrecisionConfig(dtype="bfloat16"),
        parallelism=ParallelismConfig(data_parallel_shard_degree=2, fsdp_defer_gradient_reduction=False),
        loss=CrossEntropyLoss.Config(), optim=optim,
        checkpointer=TitanInfraCheckpointManager.Config(
            folder="checkpoints", interval=2, keep_latest_k=0, last_save_model_only=False,
            initial_load_path=str(selection.path), initial_load_in_hf=selection.hf,
            initial_load_model_only=selection.model_only,
        ),
        metrics=NS(build=lambda **_: metrics), tokenizer=NS(build=lambda **_: None),
        profiler=NS(maybe_cuda_graph_annotation_config=lambda: None, build=lambda **_: MagicMock()),
        override=NS(imports=[]), maybe_log=Mock(), to_dict=dict, debug=NS(spmd_typechecking=False),
        comm=NS(train_timeout_seconds=90), hf_assets_path=str(hf), dump_folder=str(folder),
        create_seed_checkpoint=False, activation_remat=None, dist_moe_runtime=None, sdc_replayer=None,
        validator=None, vision_processor=None,
    )
    with ExitStack() as stack:
        output = NS(
            stack=stack, identity=NS(run_id="offline", attempt=1 + int(restart)),
            paths=NS(attempt_root=folder), state={}, persist=Mock(),
        )
        trainer = grain.build(cfg, train, output, selection, draft_target=target, draft_target_sha256=pin)
        stack.callback(trainer.close)
        assert bind_mini_mtp_metrics(trainer)
        engine, tx = trainer.engine, trainer.transaction
        load = engine.checkpointer.load

        def verified_load(*args, **kwargs):
            loaded = tx.load(load, *args, **kwargs)
            tx.validate(loaded)
            assert loaded and trainer.dataloader.dp_rank == dist.get_rank()
            if restart:
                assert selection.info["source_mesh"] == dict(dp_shard=2, dp_replicate=1, ep=1)
                _assert_equal_state(_snapshot(trainer), saved)
                assert ck.peek(trainer) == selection.info["next"]
            return loaded

        engine.checkpointer.load = verified_load
        trainer.train()
        assert grain.check(trainer, finish=True) == 3
        assert [report[-1] for report in reports.values()] == ([1] if restart else [1, 0, 1])
        return snapshots, reports[3]


def _worker(rank, root, source, frozen):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )

        def cpu(engine):
            _cpu_runtime(engine)
            engine.parallelism_context = ctx
            engine.garbage_collector = NS(run=lambda _: None)

        with (
            patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
            patch.object(TrainingEngine, "_initialize_distributed_runtime", cpu),
            patch("torchtitan.trainer.dist_utils.set_pg_timeouts"),
            patch.object(Inkling2DSparkDecoder, "from_raw", side_effect=lambda *a, **kw: _ProjectionDraft()),
            torch.compiler.set_stance("force_eager"),
        ):
            ctx.build_mesh()
            live, expected = _run(root, source, frozen=frozen)
            saved, final = live[2], live[3]
            _assert_replicas(saved["draft"])
            assert saved["draft"]["versions"].tolist() == [0 if frozen else 2, 1]
            _assert_equal_state(saved["draft"], {**live[1]["draft"], "versions": saved["draft"]["versions"]})
            if frozen:
                _assert_equal_state(saved["target"], final["target"])
                for name, shard in final["target"].items():
                    assert torch.all(shard == (0 if name == "lm_head.weight" else 1))
                slots = saved["draft"]["dist_muon"]
                assert slots["state.proj.weight.momentum_buffer"].count_nonzero()
                assert slots["state.proj.bias.exp_avg_sq"].count_nonzero()
                assert slots["state.proj.bias.step"].item() == 1
            else:
                assert saved["moments"]["lm_head.weight"]["exp_avg_sq"].count_nonzero()
                assert not torch.equal(saved["target"]["lm_head.weight"], final["target"]["lm_head.weight"])
                assert saved["draft"]["adamw"]["state"]
            assert not torch.equal(saved["draft"]["decoder"]["proj.weight"], final["draft"]["decoder"]["proj.weight"])
            resumed, actual = _run(root, source, frozen=frozen, saved=saved)
            assert actual == expected and resumed[3]["draft"]["versions"].tolist() == [0 if frozen else 3, 2]
            _assert_equal_state(resumed[3], final)
            _assert_replicas(resumed[3]["draft"])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize("frozen", [False, True], ids=["joint_adamw", "draft_only_dist_muon"])
def test_two_rank_grain_restores_both_owners_and_the_next_update(tmp_path, frozen, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    hf = tmp_path / "hf"
    _assets(hf)
    weights = {k: torch.ones_like(t) for k, t in _ShardedMini().state_dict().items()}
    weights["lm_head.weight"].zero_()
    shard = "model-00001-of-00001.safetensors"
    save_file(weights, hf / shard)
    (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))
    # Distinct shifted rows on both ranks, then only one-label documents,
    # then an update with a different global label mix after the checkpoint.
    texts = ["000000000", "100100000", *(["01"] * 16), "111111111", "011101011"]
    path = tmp_path / "digits.jsonl"
    path.write_text("".join(json.dumps({"id": str(i), "text": text}) + "\n" for i, text in enumerate(texts)))
    source = StreamConfig(
        local=str(path), stream_id="digits", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    for name in ("full", "resume"):
        (tmp_path / name).mkdir()
    torch.multiprocessing.spawn(_worker, args=(tmp_path, source, frozen), nprocs=2)
