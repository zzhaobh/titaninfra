"""Run the Grain Trainer from HF, then resume its empty middle step in a new run directory."""

import json
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import Optim
from torchtitan.config.configs import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.state_dict_adapter import StateDictAdapter

from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_draft_taps import _Backbone
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_draft_only_step import _Digits
from tests.test_draft_only_step import mini_backbone as mini_backbone
from tests.test_grain_draft_only_engine import _cpu_runtime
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
from titaninfra.engine._pretrain_helpers import bind_mini_mtp_metrics
from titaninfra.engine.pretrain import _offline_draft_target
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.speculative.checkpoint import hash_target_snapshot
from titaninfra.speculative.dspark import Inkling2DSparkDecoder


class _NativeNames(StateDictAdapter):
    """The tiny HF fixture preserves the local names and both tied aliases."""

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        assert not to_quantized_layout
        return state_dict

    def from_hf(self, state_dict, *, is_quantized_layout=False):
        assert not is_quantized_layout
        return state_dict


class _Target(_Backbone):
    state_dict_adapter_cls = _NativeNames

    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(2, 2304, dtype=torch.bfloat16)
        self.embed_norm = nn.LayerNorm(2304, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(2304, 2, bias=False, dtype=torch.bfloat16)

    def _get_attention_metadata(self, *args, **kwargs):
        return {}

    def parallelize(self, **kwargs):
        return self

    def init_weights(self, *, buffer_device):
        self.lm_head.weight = self.tok_embeddings.weight
        self.final_query = torch.zeros(2304)
        self.message_query = torch.zeros(12, 4, 2304)
        for p in self.parameters():
            p.zero_()


def _run(root, source, hf, pin, weights, *, restart=None):
    root.mkdir()
    initial = hf if restart is None else restart
    train = recipe(
        seq_len=8,
        global_batch_size=1,
        steps=3,
        shuffle=False,
        chunked_loss=True,
        loss_num_chunks=2,
        optimizer=_config(),
        initial_load_path=str(initial),
        initial_load_in_hf=restart is None,
        initial_load_model_only=restart is None,
        speculative=DSparkConfig(raw_model_path=str(hf.parent / "draft"), draft_only=True, lr=0.01),
    )
    choice = ck.select(train, setup(root, initial, hf=restart is None))
    target, saved_pin = _offline_draft_target(choice, hf, None)
    saved = grain.resume_options(choice.data, train)
    reports = []
    metrics = NS(
        color=None,
        gpu_peak_flops=None,
        loggers=[],
        step_last_log=0,
        ntokens_since_last_log=0,
        data_loading_times=[],
        should_log=lambda step: True,
        reset=Mock(),
        flush=Mock(),
        close=Mock(),
        log_async=lambda step, loss, maximum, norm, *, extra_metrics, **kw: reports.append((step, extra_metrics)),
    )
    cfg = NS(
        model=NS(
            build=_Target,
            max_context_length=8,
            local_compile=None,
            traverse=lambda *_: (),
            get_parameter_counts=lambda model: (sum(p.numel() for p in model.parameters()),) * 2,
            build_flops_estimator=lambda model, *, seq_len: lambda _: 0,
        ),
        dataloader=config(
            source,
            processors=[_Digits],
            label_vocab_size=2,
            num_mtp_layers=1,
            steps=3,
            lookahead=16,
            global_batch_size=1,
            saved_target=saved.get("saved_target"),
            saved_mix_unit=saved.get("saved_mix_unit"),
        ),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=8, disable_accelerator_graphs=True),
        precision=PrecisionConfig(dtype="bfloat16"),
        parallelism=ParallelismConfig(fsdp_defer_gradient_reduction=False),
        loss=ChunkedLossWrapper.Config(num_chunks=2),
        optim=Optim.Config(lr_scheduler=LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=3))),
        checkpointer=TitanInfraCheckpointManager.Config(
            folder="checkpoints",
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            initial_load_path=str(choice.path),
            initial_load_in_hf=choice.hf,
            initial_load_model_only=choice.model_only,
        ),
        metrics=NS(build=lambda **_: metrics),
        tokenizer=NS(build=lambda **_: None),
        profiler=NS(maybe_cuda_graph_annotation_config=lambda: None, build=lambda **_: MagicMock()),
        override=NS(imports=[]),
        maybe_log=Mock(),
        to_dict=dict,
        debug=NS(spmd_typechecking=False),
        comm=NS(train_timeout_seconds=60),
        hf_assets_path=str(hf),
        dump_folder=str(root),
        create_seed_checkpoint=False,
        activation_remat=None,
        dist_moe_runtime=None,
        sdc_replayer=None,
        validator=None,
        vision_processor=None,
    )
    with ExitStack() as stack:
        output = NS(
            stack=stack,
            identity=NS(run_id="offline", attempt=1 + int(restart is not None)),
            paths=NS(attempt_root=root),
            state={},
            persist=Mock(),
        )
        trainer = grain.build(cfg, train, output, choice, draft_target=target, draft_target_sha256=saved_pin)
        stack.callback(trainer.close)
        assert bind_mini_mtp_metrics(trainer)
        engine, tx = trainer.engine, trainer.transaction
        assert engine.optim is engine.mini_draft and engine.optim.lr_schedulers is None
        assert output.state["grain"]["warmup_steps"] is None
        assert engine.draft_target_sha256 == pin
        (model,) = engine.model_parts
        assert not torch.equal(model.tok_embeddings.weight, weights["tok_embeddings.weight"])
        load = engine.checkpointer.load

        # Match the ordinary Grain entrypoint. The native train loop calls
        # load once. The real Transaction resolves and verifies both reads.
        def verified_load(*args, **kwargs):
            loaded = tx.load(load, *args, **kwargs)
            tx.validate(loaded)
            assert loaded and grain.check(trainer) == (2 if restart else 0)
            _assert_equal_state(model.state_dict(), weights)
            if restart:
                assert engine.mini_draft.receipt(0)["draft_version"] == 1
                assert ck.peek(trainer) == choice.info["next"]
            return loaded

        engine.checkpointer.load = verified_load
        trainer.train()
        assert grain.check(trainer, finish=True) == 3
        assert model.lm_head.weight is model.tok_embeddings.weight
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        _assert_equal_state(model.state_dict(), weights)
        assert [(step, values["mtp/updated"]) for step, values in reports] == (
            [(3, 1)] if restart else [(1, 1), (2, 0), (3, 1)]
        )
        for _, values in reports:
            assert values["mtp/optimizer/muon/base_lr"] == values["mtp/optimizer/adamw/lr"] == 0.01
        for step, version in [(3, 2)] if restart else [(1, 1), (2, 1), (3, 2)]:
            path = tx.root / f"step-{step}"
            _, info = ck.header(path)
            assert info["schedule"]["draft_target_sha256"] == pin
            assert (info["step"], info["policy_version"], info["draft_version"]) == (step, 0, version)
            assert info["lr"] == {} and not info["params"]
            assert not any(k.startswith(("optimizer.", "lr_scheduler.", "ema.")) for k in ck.extents(path))
        return deepcopy(engine.mini_draft.state_dict()), trainer.dataloader.state_dict()


@pytest.mark.usefixtures("mini_backbone")
def test_native_grain_replays_next_update_after_empty_step(tmp_path, monkeypatch, mtp_mesh):
    def cpu(engine):
        _cpu_runtime(engine)
        engine.parallelism_context.spmd_dense_mesh = lambda: mtp_mesh
        engine.garbage_collector = NS(run=lambda _: None)

    monkeypatch.setattr(TrainingEngine, "_initialize_distributed_runtime", cpu)
    monkeypatch.setattr("torchtitan.trainer.dist_utils.set_pg_timeouts", lambda **_: None)
    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _ProjectionDraft()))
    hf = tmp_path / "hf"
    _assets(hf)
    model = _Target()
    with torch.no_grad():
        model.init_weights(buffer_device=None)
    weights = {name: torch.full_like(t, 0.25) for name, t in model.state_dict().items()}
    shard = "model-00001-of-00001.safetensors"
    save_file(weights, hf / shard)
    (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))
    pin = hash_target_snapshot(hf)
    path = tmp_path / "digits.jsonl"
    texts = ["010101010", *(["01"] * 8), "101010101"]
    path.write_text("".join(json.dumps({"id": str(i), "text": s}) + "\n" for i, s in enumerate(texts)))
    source = StreamConfig(
        local=str(path), stream_id="digits", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    full = tmp_path / "full"
    expected, cursor = _run(full, source, hf, pin, weights)
    actual, resumed = _run(tmp_path / "resume", source, hf, pin, weights, restart=full / "checkpoints" / "step-2")
    assert hash_target_snapshot(hf) == pin and resumed == cursor
    assert actual["versions"].tolist() == [0, 2]
    _assert_equal_state(actual, expected)
