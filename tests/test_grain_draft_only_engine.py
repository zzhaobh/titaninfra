"""Exercise Grain's real Trainer initialization, before any checkpoint is loaded."""

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import ANY, Mock

import pytest
import torch
from torch import nn
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config.configs import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig

from tests import test_grain_loader as loader
from tests.grain_train_support import recipe
from tests.test_inkling2_supervised_mtp import _Decoder
from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.config import DSparkConfig
from titaninfra.engine import grain
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.speculative.dspark import Inkling2DSparkDecoder

stream = loader.stream
_PIN = "a" * 64


class _Target(nn.Module):
    state_dict_adapter_cls = None

    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(256, 4)
        self.lm_head = nn.Linear(4, 256, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight
        self.vision_encoder = nn.Linear(4, 4)

    def parallelize(self, **kwargs):
        return self

    def init_weights(self, *, buffer_device):
        # Module.to_empty() materializes each submodule's parameter separately.
        self.lm_head.weight = self.tok_embeddings.weight
        for parameter in self.parameters():
            parameter.fill_(0.25)


def _cpu_runtime(engine):
    engine.device = torch.device("cpu")
    engine.device_memory_monitor = NS(get_peak_stats=lambda: NS(max_reserved_gib=0, max_reserved_pct=0))
    engine.parallelism_context = NS(
        dp_enabled=False, pp_enabled=False, cp_enabled=False, tp_enabled=False, ep_enabled=False,
        dp_replicate_enabled=False, cp=1, tp=1, ep=1,
        activate_spmd=lambda **kwargs: nullcontext(),
        get_optional_mesh=lambda _: None,
    )


@pytest.fixture
def launch(tmp_path, stream, monkeypatch):
    hf = tmp_path / "hf"
    hf.mkdir()
    digest = Mock(return_value=_PIN)
    hooks = Mock()
    decoder = Mock(side_effect=lambda *args, **kwargs: _Decoder())
    monkeypatch.setattr(TrainingEngine, "_initialize_distributed_runtime", _cpu_runtime)
    monkeypatch.setattr(_Target, "_register_optimizer_hooks", staticmethod(hooks), raising=False)
    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(decoder))
    monkeypatch.setattr("titaninfra.speculative.checkpoint.hash_target_snapshot", digest)
    # Stop at initialization. Exact resume and checkpoint transactions have separate tests.
    transaction = Mock()
    monkeypatch.setattr("titaninfra.checkpointing.grain.Transaction", transaction)
    constructed = []
    for component in (Optim, OptimizersContainer, LRSchedulersContainer):
        build = component.Config.build

        def observe(config, *, _build=build, _component=component, **kwargs):
            constructed.append(_component)
            return _build(config, **kwargs)

        monkeypatch.setattr(component.Config, "build", observe)

    with ExitStack() as stack:
        output = NS(stack=stack, state={}, paths=NS(attempt_root=tmp_path), persist=Mock())

        def start(*, offline=True, target=hf, pin=_PIN):
            train = recipe(
                steps=4, seq_len=5, global_batch_size=1, optimizer={"implementation": "for-loop"},
                speculative=DSparkConfig(raw_model_path=str(tmp_path / "draft"), draft_only=offline, lr=0.01),
            )
            cfg = NS(
                model=NS(
                    build=_Target, max_context_length=5, local_compile=None, traverse=lambda *_: (),
                    get_parameter_counts=lambda model: (sum(p.numel() for p in model.parameters()),) * 2,
                    build_flops_estimator=lambda model, *, seq_len: lambda _: 0,
                ),
                dataloader=loader.config(stream),
                training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=5, disable_accelerator_graphs=True),
                precision=PrecisionConfig(param_dtype="float32"),
                parallelism=ParallelismConfig(fsdp_defer_gradient_reduction=False),
                loss=CrossEntropyLoss.Config(),
                optim=Optim.Config(
                    optimizer=OptimizersContainer.Config(
                        optimizers=[AdamW.Config(pattern=".*", lr=train.optimizer.lr, foreach=False, fused=False)]
                    ),
                    lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=0.1),
                ),
                checkpointer=TitanInfraCheckpointManager.Config(
                    keep_latest_k=0, async_mode="disabled", last_save_in_hf=False
                ),
                metrics=NS(build=lambda **_: NS(color=None, gpu_peak_flops=None, close=Mock())),
                tokenizer=NS(build=lambda **_: None),
                profiler=NS(maybe_cuda_graph_annotation_config=lambda: None),
                override=NS(imports=[]), maybe_log=Mock(), to_dict=dict,
                hf_assets_path=str(hf), dump_folder=str(tmp_path), create_seed_checkpoint=False,
                activation_remat=None, dist_moe_runtime=None, sdc_replayer=None, validator=None, vision_processor=None,
            )
            trainer = grain.build(cfg, train, output, draft_target=target, draft_target_sha256=pin)
            stack.callback(trainer.close)
            return trainer

        yield NS(
            start=start, hf=hf, digest=digest, hooks=hooks, constructed=constructed, decoder=decoder,
            transaction=transaction,
        )


def test_offline_grain_initializes_only_the_private_optimizer(launch):
    trainer = launch.start()
    engine = trainer.engine
    launch.digest.assert_called_once_with(launch.hf, capture=engine.draft_target_inventory)
    assert engine.draft_target_sha256 == _PIN
    assert engine.draft_only and isinstance(engine.mini_draft, SupervisedDraft)
    assert engine.optim is engine.mini_draft
    assert not launch.constructed
    launch.hooks.assert_not_called()
    (target,) = engine.model_parts
    assert target.lm_head.weight is target.tok_embeddings.weight
    assert all(not module.training for module in target.modules())
    assert all(not p.requires_grad and p.grad is None for p in target.parameters())
    draft = engine.mini_draft.draft
    (private,) = engine.optim.optimizers
    assert private is draft.optimizer and isinstance(private, torch.optim.AdamW)
    assert tuple(trainer.metrics_processor.optimizers) == (private,)
    owned = {p for group in private.param_groups for p in group["params"]}
    assert owned == set(draft.decoder.parameters()) and owned.isdisjoint(target.parameters())
    assert engine.mini_draft.receipt(0)["draft_version"] == 0
    manager = engine.checkpointer
    assert isinstance(manager, TitanInfraCheckpointManager)
    assert manager.states["inkling2_mtp"] is engine.mini_draft
    assert manager.states["train_state"] is engine
    assert manager.states["dataloader"] is trainer.dataloader
    assert not {"optimizer", "lr_scheduler", "ema"}.intersection(manager.states)


def test_concurrent_grain_still_builds_the_target_optimizer(launch):
    trainer = launch.start(offline=False, target=None, pin=None)
    engine = trainer.engine
    launch.digest.assert_not_called()
    assert not engine.draft_only and engine.optim is not engine.mini_draft
    assert launch.constructed == [Optim, OptimizersContainer, LRSchedulersContainer]
    launch.hooks.assert_called_once()
    assert engine.model_parts[0].training
    assert any(p.requires_grad for p in engine.model_parts[0].parameters())
    states = engine.checkpointer.states
    assert states["optimizer"] is engine.optim.optimizers
    assert states["lr_scheduler"] is engine.optim.lr_schedulers
    assert states["inkling2_mtp"] is engine.mini_draft


def test_offline_grain_rejects_changed_snapshot_before_building_either_optimizer(launch):
    launch.digest.return_value = "b" * 64
    with pytest.raises(ValueError, match="frozen HF target differs"):
        launch.start()
    launch.digest.assert_called_once_with(launch.hf, capture=ANY)
    launch.decoder.assert_not_called()
    launch.hooks.assert_not_called()
    launch.transaction.assert_not_called()
    assert not launch.constructed


def test_offline_grain_cannot_use_a_pin_as_a_substitute_for_the_target(launch):
    with pytest.raises(ValueError, match="original frozen HF target"):
        launch.start(target=None)
    launch.digest.assert_not_called()
    launch.decoder.assert_not_called()
    assert not launch.constructed


@pytest.mark.parametrize("key", ["optimizer", "lr_scheduler", "ema"])
def test_offline_grain_rejects_unexpected_target_state_instead_of_discarding_it(launch, monkeypatch, key):
    build = TitanInfraCheckpointManager.Config.build

    def with_target_state(config, **kwargs):
        manager = build(config, **kwargs)
        manager.states[key] = object()
        return manager

    monkeypatch.setattr(TitanInfraCheckpointManager.Config, "build", with_target_state)
    with pytest.raises(ValueError, match="cannot checkpoint target optimizer state"):
        launch.start()
    launch.digest.assert_called_once_with(launch.hf, capture=ANY)
    launch.decoder.assert_not_called()
    launch.hooks.assert_not_called()
    launch.transaction.assert_not_called()
    assert not launch.constructed


def test_concurrent_grain_rejects_offline_binding(launch):
    with pytest.raises(ValueError, match="Unexpected frozen draft target"):
        launch.start(offline=False)
    launch.digest.assert_not_called()
    launch.decoder.assert_not_called()
    assert not launch.constructed
