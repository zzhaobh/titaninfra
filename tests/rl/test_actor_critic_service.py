"""Contract tests for the actor-critic (gae) RLTrainerService transaction (R3 Task 3).

Pins the synchronous trainer-service integration of the shared value head:

* Factories: the gae arm selects ``ActorCriticTrainingEngine`` (via
  ``_select_engine_base``), the ``ActorCriticChunkedLossWrapper`` composition
  of the Task 2 ``ActorCriticLossWrapper`` (via ``_default_loss_config``) and
  the ``ActorCriticBatcher`` (via the ``actor_critic`` batcher-factory
  kwarg); the critic-free arms keep the exact legacy classes and kwargs.
* One transaction: ``train_with_metrics`` runs the no-grad
  ``engine.forward_values`` pre-pass over the SAME preprocessed microbatch
  objects, computes per-sample GAE with ``CriticConfig.gae_gamma`` /
  ``gae_lambda`` and ``PPOConfig.normalize_advantage`` /
  ``advantage_epsilon``, writes advantages/returns/old_values back into the
  packed microbatches, then runs the ONE ``forward_backward`` +
  ``optim_step``. Non-finite values (checked AFTER the float32 cast),
  span corruption, empty streams and BEHAVIOR-free samples fail loudly
  BEFORE the version advances.
* Metrics: the step manifest gains ``critic/explained_variance`` computed
  from the real write-back arrays (``None`` when the return variance is
  zero, listed under ``nonfinite_keys``), while ``value_loss/mean`` /
  ``value_loss/clip_frac`` flow through the standard per-microbatch loss
  metric aggregation.
* The default group bridge builds ``ActorCriticTrainingSample`` records for
  the gae arm and rejects groups carrying fabricated scalar advantages;
  the weight source never sees ``value_head.*`` keys.

Fakes record calls only; the batcher and the group bridge are REAL (CPU),
so the packed tensors the assertions read are the production packing.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import BaseModel

from tests.rl.actor_critic_fixtures import (
    _GAMMA,
    _LAM,
    _config,
    _critic,
    _gae_algorithm,
    _model,
    _ppo_algorithm,
    _train,
)
from titaninfra.config import ExpertReplayConfig, LoggingConfig, RLConfig, RLDiagnosticsConfig, RLGeneratorConfig
from titaninfra.rl.algorithms.gae import compute_gae
from titaninfra.rl.services.trainer import (
    RLTrainerService,
    TrainerStateError,
    _build_training_sample_group,
    _default_loss_config,
)
from titaninfra.rl.training import ActorCriticTrainingSample
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    TokenProvenance,
    Turn,
)


def _native_config(**overrides) -> RLConfig:
    """Build a baseline whose synthetic rollouts intentionally lack routing artifacts."""
    algorithm = overrides.pop("algorithm", _gae_algorithm())
    algorithm = algorithm.model_copy(update={"expert_replay": ExpertReplayConfig(enabled=False)})
    return _config(algorithm=algorithm, **overrides)


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def _trainable_group(group_id: str, rewards=(1.0, 0.0), policy_version: int = 0) -> RolloutGroup:
    """A group the real bridge accepts: prompt ids + BEHAVIOR completions.

    Every sample is ``prompt (10, 11) + completion (91, 17)``: 4 tokens,
    loss mask ``[F, F, T, T]``, so each packed span has 3 real rows.
    """
    return RolloutGroup(
        group_id=group_id,
        sample_id="s1",
        rollouts=tuple(
            Rollout(
                sample_id="s1",
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=Completion(
                            token_ids=(91, 17),
                            behavior_logprobs=(-0.2, -0.3),
                            finish_reason="stop",
                            policy_version=policy_version,
                            request_id=f"{group_id}-{index}",
                            message={"role": "assistant", "content": "ok"},
                            provenance=TokenProvenance.BEHAVIOR,
                        ),
                        prompt_token_ids=(10, 11),
                    ),
                ),
                reward=RubricOutput(reward=reward),
            )
            for index, reward in enumerate(rewards)
        ),
    )


# ---------------------------------------------------------------------------
# Fakes: the engine records the transaction; batcher/bridge are REAL
# ---------------------------------------------------------------------------


class _FakeParam:
    def __init__(self, requires_grad: bool):
        self.requires_grad = requires_grad

    def requires_grad_(self, value: bool = True):
        self.requires_grad = value
        return self


class _FakeModelPart:
    def __init__(self, tensors, named_parameters=None):
        self._tensors = dict(tensors)
        self._named = {
            fqn: _FakeParam(requires_grad)
            for fqn, requires_grad in (
                named_parameters
                if named_parameters is not None
                else {
                    "vision_tower.blocks.0.weight": True,
                    "projector.mlp.weight": True,
                    "layers.0.attn.weight": True,
                }
            ).items()
        }

    def state_dict(self):
        return dict(self._tensors)

    def named_parameters(self):
        yield from self._named.items()


class _FakeMesh:
    def __init__(self, size: int, local_rank: int):
        self._size = size
        self._local_rank = local_rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._local_rank


class _FakeParallelismContext:
    def __init__(self, *, dp_size: int = 1, dp_rank: int = 0, pp: int = 1):
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.dp_enabled = True
        self.pp = pp
        self._dp_mesh = _FakeMesh(dp_size, dp_rank)

    def get_optional_mesh(self, name: str):
        if name == "dp":
            return self._dp_mesh
        return None


class _FakeActorCriticEngine:
    """The TrainingEngine surface plus the Task 3 ``forward_values`` seam.

    ``values_fn(microbatch) -> torch.Tensor [T]`` scripts the behavior values
    per microbatch; ``forward_backward`` snapshots the packed
    advantages/returns/old_values at call time so tests prove the write-back
    landed BEFORE the training forward.
    """

    def __init__(
        self,
        *,
        values_fn=None,
        fail_values: Exception | None = None,
        loss_metrics=None,
        with_forward_values: bool = True,
        state_dict_tensors=None,
        drained: dict | None = None,
    ):
        self.num_completed_steps = 0
        self.parallelism_context = _FakeParallelismContext()
        self.optim = SimpleNamespace(optimizers=[])
        self.model_parts = [
            _FakeModelPart(
                state_dict_tensors
                if state_dict_tensors is not None
                else {"layers.0.attn.weight": object()}
            )
        ]
        self.state_dict_adapter = object()
        self.calls: list[tuple] = []
        self._values_fn = values_fn or (lambda microbatch: torch.full((microbatch.input.numel(),), 0.25))
        self._fail_values = fail_values
        self._loss_metrics = (
            [[{"loss/grpo": 1.0, "value_loss/mean": 0.75, "value_loss/clip_frac": 0.5}]]
            if loss_metrics is None
            else loss_metrics
        )
        self._drained = drained
        self.snapshots: list[dict] = []
        self.extra_states = None
        if not with_forward_values:
            # Instance attribute shadows the class method entirely.
            self.forward_values = None

    def drain_expert_replay_metrics(self):
        """Bounded one-snapshot drain, mirroring the real engine seam."""
        drained, self._drained = self._drained, None
        return dict(drained) if drained else {}

    def initialize(self, *, hf_assets_path, extra_states=None, create_seed_checkpoint=False):
        self.calls.append(("initialize", hf_assets_path))
        # Register checkpoint participants. Only load_checkpoint can restore them.
        self.extra_states = dict(extra_states or {})

    def load_checkpoint(self):
        self.calls.append(("load_checkpoint",))

    def forward_values(self, *, microbatch_groups, global_routing_token_counts):
        self.calls.append(
            ("forward_values", microbatch_groups, global_routing_token_counts)
        )
        if self._fail_values is not None:
            raise self._fail_values
        return [
            [self._values_fn(microbatch) for microbatch in group]
            for group in microbatch_groups
        ]

    def forward_backward(
        self, *, microbatch_groups, global_loss_token_counts, global_routing_token_counts
    ):
        self.calls.append(
            ("forward_backward", microbatch_groups, global_loss_token_counts, global_routing_token_counts)
        )
        for group in microbatch_groups:
            for microbatch in group:
                if not hasattr(microbatch, "returns"):
                    continue  # critic-free microbatches carry no value fields
                self.snapshots.append(
                    {
                        "microbatch": microbatch,
                        "advantages": microbatch.advantages.clone(),
                        "returns": microbatch.returns.clone(),
                        "old_values": microbatch.old_values.clone(),
                    }
                )
        return SimpleNamespace(
            loss=torch.tensor(2.5),
            num_flops=0,
            loss_metrics=self._loss_metrics,
        )

    def optim_step(self):
        self.calls.append(("optim_step",))
        self.num_completed_steps += 1
        return torch.tensor(0.5)

    def save_checkpoint(self, *, last_step: bool = False):
        self.calls.append(("save_checkpoint", last_step))
        return True

    def close(self):
        self.calls.append(("close",))


class _RecordingBatcher:
    """Delegating proxy over the REAL ActorCriticBatcher, recording releases."""

    def __init__(self, inner):
        self._inner = inner
        self.released = 0

    def add_training_samples(self, *, training_sample_group):
        return self._inner.add_training_samples(training_sample_group=training_sample_group)

    async def maybe_release_oldest_batch(self):
        self.released += 1
        await self._inner.maybe_release_oldest_batch()


class _FakeWeightSource:
    instances: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        type(self).instances.append(kwargs)

    @property
    def metadata(self):
        return [SimpleNamespace(name="language_model.block.0.weight")]

    def iter_full(self):
        yield from ()

    def completeness(self):
        return SimpleNamespace(exported=("language_model.block.0.weight",), frozen=(), missing=(), unexpected=())


class _FakeTransferEngine:
    def __init__(self):
        self.send_calls = 0
        self.client = None
        self.source = None

    def send_weights(self):
        self.send_calls += 1

    def shutdown(self):
        pass


def _service_module():
    import sys

    return sys.modules["titaninfra.rl.services.trainer"]


def _make_service(
    monkeypatch,
    tmp_path,
    *,
    config: RLConfig | None = None,
    engine: _FakeActorCriticEngine | None = None,
    real_bridge: bool = True,
):
    """A RLTrainerService over the REAL actor-critic batcher/bridge + fake engine."""
    from titaninfra.rl.services.actor_critic.batcher import ActorCriticBatcher

    config = config if config is not None else _native_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    ckpt_dir = tmp_path / "hf-ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    index = {
        "metadata": {},
        "weight_map": {
            "language_model.block.0.weight": "model-00001-of-00002.safetensors",
            "vision_tower.blocks.0.weight": "model-00002-of-00002.safetensors",
        },
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    hf_ckpt_path = str(ckpt_dir)

    engine = engine if engine is not None else _FakeActorCriticEngine()
    batchers: list[_RecordingBatcher] = []
    batcher_factory_calls: list[dict] = []

    def batcher_factory(**kwargs):
        batcher_factory_calls.append(kwargs)
        kwargs = dict(kwargs)
        kwargs.pop("rdma_min_tensor_bytes")
        kwargs.pop("hf_assets_path")
        pad_id = kwargs.pop("pad_id")
        actor_critic = kwargs.pop("actor_critic", None)
        expert_replay = kwargs.pop("expert_replay", None)
        extra = {}
        if actor_critic and expert_replay is not None:
            from titaninfra.rl.services.actor_critic.batcher import (
                ActorCriticExpertReplayBatcher,
            )

            config_cls = ActorCriticExpertReplayBatcher.Config
            extra["expert_replay"] = expert_replay
        elif actor_critic:
            config_cls = ActorCriticBatcher.Config
        else:
            from torchtitan.rl.trainer.batcher import Batcher

            config_cls = Batcher.Config
        inner = config_cls(rdma_min_tensor_bytes=None, **extra).build(
            pad_id=0 if pad_id is None else pad_id,
            **kwargs,
        )
        recording = _RecordingBatcher(inner)
        batchers.append(recording)
        return recording

    def engine_factory(cfg, path):
        return engine

    transfer = _FakeTransferEngine()

    def transfer_factory(*, backend, rank, client, source, generator_config, master_port=None):
        transfer.client = client
        transfer.source = source
        return transfer

    module = _service_module()
    monkeypatch.setattr(module, "KimiHFWeightSource", _FakeWeightSource)
    monkeypatch.setattr("torch.distributed.destroy_process_group", lambda *a, **k: None)

    service_kwargs = {}
    if not real_bridge:
        service_kwargs["group_bridge"] = lambda group, algorithm: group
    service = RLTrainerService(
        config,
        hf_ckpt_path,
        engine_factory=engine_factory,
        batcher_factory=batcher_factory,
        weight_client_factory=lambda generator_config: object(),
        transfer_factory=transfer_factory,
        **service_kwargs,
    )
    return SimpleNamespace(
        service=service,
        config=config,
        engine=engine,
        batchers=batchers,
        batcher_factory_calls=batcher_factory_calls,
        transfer=transfer,
        hf_ckpt_path=hf_ckpt_path,
    )


def _initialize(fakes):
    _run(fakes.service.initialize())
    return fakes


# ---------------------------------------------------------------------------
# Factory selection (gae arm vs critic-free identity)
# ---------------------------------------------------------------------------


def test_gae_loss_config_composes_chunked_actor_critic_loss():
    from titaninfra.rl.services.actor_critic.engine import ActorCriticChunkedLossWrapper
    from titaninfra.rl.services.actor_critic.loss import ActorCriticLossWrapper

    algorithm = _gae_algorithm(critic=_critic(value_coef=0.7, value_clip_eps=0.3))
    config = _default_loss_config(algorithm, global_vocab_size=6)
    assert isinstance(config, ActorCriticChunkedLossWrapper.Config)
    assert config.num_chunks == algorithm.num_loss_chunks == 1
    built = config.build()
    assert isinstance(built, ActorCriticChunkedLossWrapper)
    inner = built.loss_fn
    assert isinstance(inner, ActorCriticLossWrapper)
    assert inner._value_coef == 0.7
    assert inner._value_clip_eps == 0.3

    chunked = _default_loss_config(
        _gae_algorithm(num_loss_chunks=4), global_vocab_size=6
    )
    assert isinstance(chunked, ActorCriticChunkedLossWrapper.Config)
    assert chunked.num_chunks == 4


def test_batch_mean_loss_config_is_the_legacy_grpo_path():
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.rl.trainer.losses.grpo import GRPOLoss

    from titaninfra.rl.services.supervision import MessageGRPOLoss

    plain = _default_loss_config(_ppo_algorithm(), global_vocab_size=6)
    assert type(plain) is MessageGRPOLoss.Config
    assert isinstance(plain, GRPOLoss.Config)
    chunked = _default_loss_config(_ppo_algorithm(num_loss_chunks=2), global_vocab_size=6)
    assert type(chunked) is ChunkedLossWrapper.Config


def test_select_engine_base_returns_the_actor_critic_engine_for_gae():
    from titaninfra.rl.services.actor_critic.engine import ActorCriticTrainingEngine
    from titaninfra.rl.services.trainer import _select_engine_base

    engine_cls, extra_kwargs = _select_engine_base(
        _native_config(), SimpleNamespace(mtp_layers=None)
    )
    assert engine_cls is ActorCriticTrainingEngine
    assert extra_kwargs == {}


def test_select_engine_base_keeps_the_legacy_engine_for_batch_mean():
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.rl.services.trainer import _select_engine_base

    engine_cls, extra_kwargs = _select_engine_base(
        _native_config(algorithm=_ppo_algorithm()), SimpleNamespace(mtp_layers=None)
    )
    assert engine_cls is TrainingEngine
    assert extra_kwargs == {}


def test_select_engine_base_rejects_tensor_parallelism_for_gae():
    """Defense-in-depth behind the root gate: a forged critic config carrying
    tp=2 (bypassing RLConfig validation) fails loudly at the engine seam."""
    from titaninfra.rl.services.trainer import _select_engine_base

    forged = BaseModel.model_copy(
        _native_config(), update={"model": _model().model_copy(update={"tp": 2})}
    )
    with pytest.raises(ValueError, match="tp=1|tensor parallel"):
        _select_engine_base(forged, SimpleNamespace(mtp_layers=None))


def _replay_generator():
    return RLGeneratorConfig(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
        enable_prefix_caching=True,
    )


@pytest.mark.parametrize("explicit_replay", [False, True], ids=["default", "explicit"])
def test_select_engine_base_returns_the_combined_engine_for_gae_with_replay(explicit_replay):
    pytest.importorskip("torchtitan")
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.actor_critic.engine import (
        ActorCriticExpertReplayTrainingEngine,
    )
    from titaninfra.rl.services.trainer import _select_engine_base

    config = (
        _config(
            algorithm=_gae_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
            generator=_replay_generator(),
        )
        if explicit_replay
        else _config()
    )
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True
    engine_cls, extra_kwargs = _select_engine_base(config, model_registry("kimi_vl_a3b"))
    assert engine_cls is ActorCriticExpertReplayTrainingEngine
    assert extra_kwargs["expert_replay_expected_layers"] == tuple(range(1, 27))


def test_select_engine_base_keeps_single_arm_engines_for_gae_and_replay_alone():
    pytest.importorskip("torchtitan")
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine
    from titaninfra.rl.services.actor_critic.engine import ActorCriticTrainingEngine
    from titaninfra.rl.services.trainer import _select_engine_base

    critic_cls, critic_kwargs = _select_engine_base(
        _native_config(), model_registry("kimi_vl_a3b")
    )
    assert critic_cls is ActorCriticTrainingEngine
    assert critic_kwargs == {}

    replay_cls, replay_kwargs = _select_engine_base(
        _config(
            algorithm=_ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
            generator=_replay_generator(),
        ),
        model_registry("kimi_vl_a3b"),
    )
    assert replay_cls is ExpertReplayTrainingEngine
    assert replay_kwargs["expert_replay_expected_layers"] == tuple(range(1, 27))


def _trainable_replay_group(group_id: str, rewards=(1.0, 0.0), policy_version: int = 0) -> RolloutGroup:
    """A gae-trainable group whose completions carry captured routing rows.

    Same token shape as :func:`_trainable_group` (prompt (10, 11) + completion
    (91, 17)), so every sample packs 3 real rows and carries a (3, 27, 6)
    artifact decoded through the real wire decoder.
    """
    import base64
    import io

    from titaninfra.rl.expert_replay import decode_routed_experts

    def artifact() -> object:
        payload = np.zeros((3, 27, 6), dtype=np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, payload)
        return decode_routed_experts(
            base64.b64encode(buffer.getvalue()).decode("ascii"),
            rows=payload.shape[0],
            spec=ExpertReplayConfig(enabled=True),
        )

    return RolloutGroup(
        group_id=group_id,
        sample_id="s1",
        rollouts=tuple(
            Rollout(
                sample_id="s1",
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=Completion(
                            token_ids=(91, 17),
                            behavior_logprobs=(-0.2, -0.3),
                            finish_reason="stop",
                            policy_version=policy_version,
                            request_id=f"{group_id}-{index}",
                            message={"role": "assistant", "content": "ok"},
                            provenance=TokenProvenance.BEHAVIOR,
                            routed_experts=artifact(),
                        ),
                        prompt_token_ids=(10, 11),
                    ),
                ),
                reward=RubricOutput(reward=reward),
            )
            for index, reward in enumerate(rewards)
        ),
    )


def test_gae_with_replay_runs_the_combined_batcher_and_merges_separated_metrics(
    monkeypatch, tmp_path
):
    """The combined arm end to end (real bridge + real combined batcher, fake
    engine): both batcher markers, the pre-pass before the training forward,
    the GAE write-back on the combined microbatches, and the engine's
    separated value/train replay drain merged into the manifest."""
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticExpertReplayBatcher,
    )

    config = _config(
        train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")),
        algorithm=_gae_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_replay_generator(),
    )
    drained = {
        "expert_replay/num_route_rows": 12,
        "expert_replay/num_padding_rows": 0,
        "expert_replay/num_consumed_layers": 52,
        "expert_replay/routes_sha256": "ab" * 32,
        "expert_replay/value_num_route_rows": 12,
        "expert_replay/value_num_padding_rows": 0,
        "expert_replay/value_num_consumed_layers": 52,
        "expert_replay/value_routes_sha256": "ab" * 32,
    }
    engine = _FakeActorCriticEngine(drained=drained)
    fakes = _make_service(monkeypatch, tmp_path, config=config, engine=engine)
    _initialize(fakes)

    (kwargs,) = fakes.batcher_factory_calls
    assert kwargs["actor_critic"] is True
    assert kwargs["expert_replay"] == config.algorithm.expert_replay
    assert type(fakes.batchers[0]._inner) is ActorCriticExpertReplayBatcher

    groups = [_trainable_replay_group("g1"), _trainable_replay_group("g2")]
    result = _run(fakes.service.train_with_metrics(groups, 0))

    assert result.policy_version == 1
    names = [call[0] for call in engine.calls]
    assert names.index("forward_values") < names.index("forward_backward")
    assert names.index("forward_backward") < names.index("optim_step")
    # The GAE write-back landed on the combined microbatches before the
    # training forward (the fake snapshots at call time).
    assert engine.snapshots
    for snapshot in engine.snapshots:
        assert snapshot["returns"].abs().sum() > 0
    # The separated value/train replay observations merge verbatim.
    for key, value in drained.items():
        assert result.metrics[key] == value
    assert "critic/explained_variance" in result.metrics


def test_gae_with_replay_mixed_artifact_presence_fails_before_the_version_advances(
    monkeypatch, tmp_path
):
    """Mixed per-turn artifact presence inside one rollout fails in the real
    bridge (all-or-none); a replay group mixed with a plain group fails in
    the combined batcher. Neither advances the version nor optim-steps."""

    config = _config(
        train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")),
        algorithm=_gae_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_replay_generator(),
    )
    engine = _FakeActorCriticEngine()
    fakes = _make_service(monkeypatch, tmp_path, config=config, engine=engine)
    _initialize(fakes)

    # Bridge-level: one rollout whose second turn lacks the capture.
    mixed_rollout = Rollout(
        sample_id="s1",
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=(
            Turn(
                completion=Completion(
                    token_ids=(91, 17),
                    behavior_logprobs=(-0.2, -0.3),
                    finish_reason="stop",
                    policy_version=0,
                    request_id="g1-0",
                    message={"role": "assistant", "content": "ok"},
                    provenance=TokenProvenance.BEHAVIOR,
                    routed_experts=_trainable_replay_group("g0").rollouts[0].turns[0].completion.routed_experts,
                ),
                prompt_token_ids=(10, 11),
            ),
            Turn(
                completion=Completion(
                    token_ids=(92, 18),
                    behavior_logprobs=(-0.4, -0.5),
                    finish_reason="stop",
                    policy_version=0,
                    request_id="g1-1",
                    message={"role": "assistant", "content": "ok"},
                    provenance=TokenProvenance.BEHAVIOR,
                ),
                prompt_token_ids=(10, 11, 91, 17),
                prompt_prefix_len=4,
                bridge_action="extend",
            ),
        ),
        reward=RubricOutput(reward=1.0),
    )
    mixed_group = RolloutGroup(
        group_id="g1",
        sample_id="s1",
        rollouts=(mixed_rollout, _trainable_group("g1x").rollouts[0]),
    )
    with pytest.raises(ValueError, match="all-or-none"):
        _run(fakes.service.train_with_metrics([mixed_group, _trainable_group("g2")], 0))

    # Packing-level: a replay group pooled with a plain group.
    with pytest.raises(ValueError, match="routed_experts"):
        _run(
            fakes.service.train_with_metrics(
                [_trainable_replay_group("g3"), _trainable_group("g4")], 0
            )
        )

    assert engine.num_completed_steps == 0
    assert all(call[0] != "optim_step" for call in engine.calls)


def test_engine_factory_wires_the_critic_checkpoint_map_and_lr_group():
    """Static pins for the real factory: value head -> DCP NEW, the optional
    lr_multiplier rides the existing param-group mechanism, and the critic
    arm disables accelerator graphs like the other non-eager-unsafe arms."""
    spec = importlib.util.find_spec("titaninfra.rl.services.trainer")
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"), filename="trainer.py")

    def function_node(name):
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
        raise AssertionError(f"{name} not found")

    def names_in(node):
        collected = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
        }
        collected |= {
            keyword.arg
            for keyword in ast.walk(node)
            if isinstance(keyword, ast.keyword) and keyword.arg
        }
        return collected

    factory_names = names_in(function_node("_default_engine_factory"))
    assert "critic_checkpoint_type" in factory_names, (
        "the critic arm must map value_head.* to ParamCheckpointType.NEW via "
        "model_param_checkpoint_type_map"
    )
    assert "_rl_param_groups" in factory_names, (
        "the param groups must be built through the priority-ordered helper"
    )
    param_group_names = names_in(function_node("_rl_param_groups"))
    assert "lr_multiplier" in param_group_names, (
        "the optional value-head lr_multiplier must ride the existing "
        "optimizer param-group mechanism"
    )
    assert "disable_accelerator_graphs" in factory_names
    select_names = names_in(function_node("_select_engine_base"))
    assert "ActorCriticTrainingEngine" in select_names


def test_rl_param_groups_give_the_critic_group_priority_over_layer_overrides():
    """First-match-wins: the critic value-head group precedes the generic
    layer_lr_overrides, so an overlapping layer pattern never silently
    shadows the critic's dedicated lr_multiplier."""
    import re

    from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs
    from titaninfra.rl.services.trainer import _rl_param_groups

    train = _train(optimizer={"layer_lr_overrides": {"layers": 4.0, "embed": 0.5}})
    critic = _critic(lr_multiplier=0.1)
    groups = _rl_param_groups(train, critic, _adamw_shared_kwargs(train))
    # The critic group is FIRST (priority), then the layer overrides in order.
    assert groups[0].pattern == ".*value_head.*"
    assert groups[0].lr == train.optimizer.lr * 0.1
    assert [group.pattern for group in groups[1:]] == ["layers", "embed"]

    def first_match_lr(name):
        for group in groups:
            if re.search(group.pattern, name):
                return group.lr
        return train.optimizer.lr

    # An overlapping broad "layers" override never shadows the value head...
    assert first_match_lr("value_head.proj.weight") == train.optimizer.lr * 0.1
    # ...while other parameters fall through to their layer overrides.
    assert first_match_lr("layers.0.attn.weight") == train.optimizer.lr * 4.0
    assert first_match_lr("embed_tokens.weight") == train.optimizer.lr * 0.5

    # Without lr_multiplier there is no critic group (layer overrides unchanged).
    plain = _rl_param_groups(train, _critic(), _adamw_shared_kwargs(train))
    assert [group.pattern for group in plain] == ["layers", "embed"]


def test_initialize_routes_the_actor_critic_marker_to_the_batcher(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    assert fakes.batcher_factory_calls[0]["actor_critic"] is True


def test_initialize_omits_the_actor_critic_marker_for_batch_mean(monkeypatch, tmp_path):
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=_ppo_algorithm()))
    )
    assert "actor_critic" not in fakes.batcher_factory_calls[0]


# ---------------------------------------------------------------------------
# The GAE transaction: pre-pass -> write-back -> one forward/backward + step
# ---------------------------------------------------------------------------

# Hand-computed oracle (all dyadic): one 4-token sample
# (prompt (10, 11) + BEHAVIOR completion (91, 17)), stream positions 0..3,
# loss mask [F, F, T, T] — position 1 is the SECOND PROMPT token, so only
# positions 2 and 3 are assistant targets. Reward r at position 3, constant
# behavior value v = 0.25 at every packed row, gamma = lam = 0.5, terminated:
#   r = 1.0: gae2 = -0.125 + 0.25*0.75 = 0.0625, gae3 = 0.75
#   r = 0.0: gae2 = -0.125 + 0.25*(-0.25) = -0.1875, gae3 = -0.25
# Packed rows are stream positions 1..3 (the [1:] shift): the masked-out
# position 1 writes 0.0; returns = gae + v and old_values = v on masked
# positions only.
_EXPECTED_ADVANTAGES = {
    1.0: (0.0, 0.0625, 0.75),
    0.0: (0.0, -0.1875, -0.25),
}
_EXPECTED_RETURNS = {
    1.0: (0.0, 0.3125, 1.0),
    0.0: (0.0, 0.0625, 0.0),
}
_EXPECTED_OLD_VALUES = (0.0, 0.25, 0.25)
_VALUE = 0.25


def _expected_gae(reward: float):
    """The same oracle through the Task 1 pure function (cross-check)."""
    rewards = np.array([0.0, 0.0, 0.0, reward])
    values = np.array([0.0, _VALUE, _VALUE, _VALUE])
    mask = np.array([False, False, True, True])
    return compute_gae(
        rewards,
        values,
        response_mask=mask,
        terminated=True,
        gamma=_GAMMA,
        lam=_LAM,
        normalize=False,
        epsilon=1e-6,
    )


def test_gae_writeback_matches_the_hand_computed_oracle(monkeypatch, tmp_path):
    np.testing.assert_allclose(
        _expected_gae(1.0).advantages[1:], _EXPECTED_ADVANTAGES[1.0], rtol=0, atol=0
    )
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    groups = [_trainable_group("g0", rewards=(1.0, 0.0)), _trainable_group("g1", rewards=(1.0, 0.0))]

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.policy_version == 1
    kinds = [call[0] for call in fakes.engine.calls]
    assert kinds.index("forward_values") < kinds.index("forward_backward") < kinds.index("optim_step")
    # The pre-pass consumed the exact microbatch objects training consumed.
    values_call = next(call for call in fakes.engine.calls if call[0] == "forward_values")
    fb_call = next(call for call in fakes.engine.calls if call[0] == "forward_backward")
    assert values_call[1] is fb_call[1]

    # The real batcher pools both groups' samples into ONE packed microbatch
    # (4 samples x 3 real rows); every sample's rows carry the hand-computed
    # GAE write-back in group/sibling order.
    assert len(fakes.engine.snapshots) == 1
    snapshot = fakes.engine.snapshots[0]
    microbatch = snapshot["microbatch"]
    assert len(microbatch.sample_spans) == 4
    for span, reward in zip(
        microbatch.sample_spans, (1.0, 0.0, 1.0, 0.0), strict=True
    ):
        start, rows = span.start, span.num_tokens
        assert rows == 3
        np.testing.assert_allclose(
            snapshot["advantages"][start : start + rows].numpy(),
            _EXPECTED_ADVANTAGES[reward],
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            snapshot["returns"][start : start + rows].numpy(),
            _EXPECTED_RETURNS[reward],
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            snapshot["old_values"][start : start + rows].numpy(),
            _EXPECTED_OLD_VALUES,
            rtol=0,
            atol=0,
        )
    # Padding rows stay zero.
    covered = sum(span.num_tokens for span in microbatch.sample_spans)
    assert bool((snapshot["advantages"][covered:] == 0).all())

    # Metrics: real value-loss keys flow through; explained variance is the
    # numpy formula over the masked write-back positions (the batcher pools
    # both groups into ONE packed microbatch holding two r=1.0 samples and
    # two r=0.0 samples, two masked positions per sample).
    assert result.metrics["value_loss/mean"] == pytest.approx(0.75)
    assert result.metrics["value_loss/clip_frac"] == pytest.approx(0.5)
    masked_returns = np.array(
        [
            *_EXPECTED_RETURNS[1.0][1:],
            *_EXPECTED_RETURNS[0.0][1:],
            *_EXPECTED_RETURNS[1.0][1:],
            *_EXPECTED_RETURNS[0.0][1:],
        ]
    )
    masked_old = np.full(8, _VALUE)
    err = masked_returns - masked_old
    expected_ev = 1.0 - float(err.var() / masked_returns.var())
    assert result.metrics["critic/explained_variance"] == pytest.approx(expected_ev)
    json.dumps(result.metrics)


def test_gae_normalize_and_epsilon_come_from_the_ppo_config(monkeypatch, tmp_path):
    epsilon = 10.0  # far above any gae std: the floor must dominate
    algorithm = _gae_algorithm(normalize_advantage=True, advantage_epsilon=epsilon)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=_native_config(algorithm=algorithm)))
    groups = [_trainable_group("g0", rewards=(1.0, 0.0)), _trainable_group("g1", rewards=(1.0, 0.0))]

    _run(fakes.service.train_with_metrics(groups, expected_version=0))

    for snapshot in fakes.engine.snapshots:
        microbatch = snapshot["microbatch"]
        for span, reward in zip(
            microbatch.sample_spans, (1.0, 0.0, 1.0, 0.0), strict=True
        ):
            # Only the two completion positions are masked in; the prompt row
            # stays exactly zero under normalization too.
            raw = np.array(_EXPECTED_ADVANTAGES[reward][1:])
            mean = raw.mean()
            std = raw.std()
            expected = np.concatenate([[0.0], (raw - mean) / max(std, epsilon)])
            np.testing.assert_allclose(
                snapshot["advantages"][span.start : span.start + span.num_tokens].numpy(),
                expected,
                rtol=1e-6,
                atol=1e-9,
            )


def test_gae_terminated_mapping_bootstraps_truncated_episodes(monkeypatch, tmp_path):
    # A complete turn can exhaust the environment's turn budget. Inspect the
    # nonterminal GAE boundary below admission, without training on the cutoff.
    service = _writeback_service(monkeypatch, tmp_path)
    microbatch = _packed_microbatch(status=RolloutStatus.TRUNCATED_MAX_TURNS)
    values = torch.full((microbatch.input.numel(),), _VALUE)
    service._writeback_microbatch_gae(microbatch, values, {})

    # Truncated r=1.0 stream (v=0.25 everywhere, gamma=lam=0.5): the final
    # position bootstraps from its own visible value, so gae3 = 1 + 0.5*0.25
    # - 0.25 = 0.875 and gae2 = -0.125 + 0.25*0.875 = 0.09375 (vs 0.75 and
    # 0.0625 terminal); the masked-out prompt row stays zero.
    (span,) = microbatch.sample_spans
    assert span.terminated is False
    assert span.num_tokens == 3
    np.testing.assert_allclose(
        microbatch.advantages[span.start : span.start + 3].numpy(),
        (0.0, 0.09375, 0.875),
        rtol=0,
        atol=0,
    )
    np.testing.assert_array_equal(microbatch.returns[span.start : span.start + 3].numpy(), (0.0, 0.34375, 1.125))


def test_gae_excludes_entire_length_cut_before_value_prepass(monkeypatch, tmp_path):
    from dataclasses import replace

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    groups = []
    for index in range(2):
        group = _trainable_group(f"g{index}", rewards=(1.0, 0.0))
        cut, zero = group.rollouts
        (turn,) = cut.turns
        partial = replace(turn, completion=replace(turn.completion, finish_reason="length"))
        if index == 0:
            cut = replace(cut, status=RolloutStatus.TRUNCATED_MAX_LENGTH, turns=(partial,))
        else:
            # An earlier partial generation still excludes a final normal stop.
            final = replace(
                turn,
                prompt_token_ids=(*turn.prompt_token_ids, *partial.completion.token_ids, 12),
                completion=replace(turn.completion, request_id="final"),
            )
            cut = replace(cut, turns=(partial, final))
        mixed = replace(group, rollouts=(cut, zero))
        assert mixed.candidate_indices == (1,)
        (sample,) = _build_training_sample_group(mixed, _gae_algorithm(), index).training_samples
        assert sample.rollout_id.rollout_id == 1
        groups.append(mixed)

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))
    assert result.policy_version == 1
    (snapshot,) = fakes.engine.snapshots
    microbatch = snapshot["microbatch"]
    assert len(microbatch.sample_spans) == 2
    assert int(microbatch.loss_mask.sum()) == 4
    for span in microbatch.sample_spans:
        assert span.terminated is True
        np.testing.assert_array_equal(
            snapshot["advantages"][span.start : span.start + span.num_tokens].numpy(),
            _EXPECTED_ADVANTAGES[0.0],
        )


def test_gae_zero_reward_variance_still_produces_a_committed_update(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    groups = [_trainable_group("g0", rewards=(1.0, 1.0)), _trainable_group("g1", rewards=(1.0, 1.0))]

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.policy_version == 1
    assert any(call[0] == "optim_step" for call in fakes.engine.calls)


def test_gae_nonfinite_values_fail_before_the_version_advances(monkeypatch, tmp_path):
    def nan_values(microbatch):
        values = torch.full((microbatch.input.numel(),), 0.25)
        values[1] = float("nan")
        return values

    engine = _FakeActorCriticEngine(values_fn=nan_values)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, engine=engine))
    groups = [_trainable_group("g0"), _trainable_group("g1")]

    with pytest.raises(ValueError, match="finite"):
        _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert fakes.service._version == 0
    kinds = [call[0] for call in engine.calls]
    assert "forward_backward" not in kinds and "optim_step" not in kinds
    assert fakes.batchers[0].released == 1


def test_gae_values_are_cast_to_float32_before_the_finite_check(monkeypatch, tmp_path):
    """Review input: a float64 value can be finite yet overflow the float32
    packing dtype; the check must run AFTER the cast."""

    def overflowing_values(microbatch):
        values = torch.full((microbatch.input.numel(),), 0.25, dtype=torch.float64)
        values[2] = 1e300  # finite float64, +inf once cast to float32
        return values

    engine = _FakeActorCriticEngine(values_fn=overflowing_values)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, engine=engine))
    groups = [_trainable_group("g0"), _trainable_group("g1")]

    with pytest.raises(ValueError, match="finite"):
        _run(fakes.service.train_with_metrics(groups, expected_version=0))
    assert fakes.service._version == 0


def test_gae_requires_an_engine_exposing_forward_values(monkeypatch, tmp_path):
    engine = _FakeActorCriticEngine(with_forward_values=False)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, engine=engine))
    groups = [_trainable_group("g0"), _trainable_group("g1")]

    with pytest.raises(TrainerStateError, match="forward_values"):
        _run(fakes.service.train_with_metrics(groups, expected_version=0))
    assert fakes.service._version == 0
    assert not any(call[0] == "optim_step" for call in engine.calls)


def test_batch_mean_never_runs_the_value_prepass(monkeypatch, tmp_path):
    engine = _FakeActorCriticEngine()
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=_ppo_algorithm()), engine=engine)
    )
    groups = [_trainable_group("g0"), _trainable_group("g1")]

    # batch_mean PPO consumes controller-attached advantages; attach them.
    from dataclasses import replace

    groups = [replace(group, advantages=(0.5, -0.5)) for group in groups]
    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.policy_version == 1
    assert not any(call[0] == "forward_values" for call in engine.calls)


# ---------------------------------------------------------------------------
# Write-back unit contract: spans, streams, dtypes (hand-built microbatches)
# ---------------------------------------------------------------------------


def _packed_microbatch(*, num_samples: int = 1, reward: float = 1.0, status=RolloutStatus.COMPLETED):
    """One REAL packed actor-critic microbatch with tiny hand-made samples."""
    from dataclasses import replace

    from titaninfra.rl.services.actor_critic.batcher import ActorCriticBatcher
    from titaninfra.rl.training import rollout_to_actor_critic_training_sample

    samples = []
    for index in range(num_samples):
        rollout = _trainable_group(f"g{index}", rewards=(reward,)).rollouts[0]
        samples.append(
            rollout_to_actor_critic_training_sample(replace(rollout, status=status), group_index=0, rollout_index=index)
        )
    batcher = ActorCriticBatcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )
    return batcher._pack_training_samples(samples)


def _writeback_service(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    return fakes.service


def test_writeback_rejects_out_of_bounds_and_overlapping_spans(monkeypatch, tmp_path):
    from titaninfra.rl.services.actor_critic.batcher import ActorCriticSampleSpan

    service = _writeback_service(monkeypatch, tmp_path)
    microbatch = _packed_microbatch()
    values = torch.full((microbatch.input.numel(),), 0.25)

    microbatch.sample_spans = (ActorCriticSampleSpan(start=14, num_tokens=3, terminated=True),)
    with pytest.raises(ValueError, match="span"):
        service._writeback_microbatch_gae(microbatch, values, {})

    microbatch.sample_spans = (
        ActorCriticSampleSpan(start=0, num_tokens=3, terminated=True),
        ActorCriticSampleSpan(start=2, num_tokens=3, terminated=True),
    )
    with pytest.raises(ValueError, match="span"):
        service._writeback_microbatch_gae(microbatch, values, {})


def test_writeback_rejects_an_empty_stream(monkeypatch, tmp_path):
    from titaninfra.rl.services.actor_critic.batcher import ActorCriticSampleSpan

    service = _writeback_service(monkeypatch, tmp_path)
    microbatch = _packed_microbatch()
    values = torch.full((microbatch.input.numel(),), 0.25)
    microbatch.sample_spans = (ActorCriticSampleSpan(start=0, num_tokens=0, terminated=True),)
    with pytest.raises(ValueError, match="empty|at least one"):
        service._writeback_microbatch_gae(microbatch, values, {})


def test_writeback_rejects_a_behavior_free_sample(monkeypatch, tmp_path):
    service = _writeback_service(monkeypatch, tmp_path)
    microbatch = _packed_microbatch()
    microbatch.loss_mask.zero_()  # no BEHAVIOR tokens anywhere
    values = torch.full((microbatch.input.numel(),), 0.25)
    with pytest.raises(ValueError, match="response|assistant"):
        service._writeback_microbatch_gae(microbatch, values, {})


def test_writeback_rejects_a_non_actor_critic_microbatch(monkeypatch, tmp_path):
    service = _writeback_service(monkeypatch, tmp_path)
    with pytest.raises(TypeError, match="ActorCriticTrainingMicrobatch"):
        service._writeback_microbatch_gae(object(), torch.zeros(4), {})


def test_writeback_rejects_misaligned_values(monkeypatch, tmp_path):
    service = _writeback_service(monkeypatch, tmp_path)
    microbatch = _packed_microbatch()
    with pytest.raises(ValueError, match="align|shape"):
        service._writeback_microbatch_gae(microbatch, torch.zeros(3), {})


def test_writeback_rejects_gae_outputs_that_overflow_the_float32_packing(monkeypatch, tmp_path):
    """The GAE recursion runs in float64 but the write-back packs float32:
    finite inputs can still overflow the packing dtype (here two 3e38
    rewards accumulate past the float32 max under gamma=lambda=1). The
    advantages/returns/old_values arrays must be finite-checked AFTER the
    cast, before any tensor is overwritten."""
    algorithm = _gae_algorithm(critic=_critic(gae_gamma=1.0, gae_lambda=1.0))
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=algorithm))
    )
    service = fakes.service
    microbatch = _packed_microbatch()
    # Two masked positions (packed rows 1 and 2 = stream positions 2 and 3)
    # each carrying a 3e38 reward: gae at stream position 2 is 6e38, finite
    # in float64 but +inf once cast to float32.
    microbatch.rewards[1] = 3e38
    microbatch.rewards[2] = 3e38
    values = torch.zeros(microbatch.input.numel())
    advantages_before = microbatch.advantages.clone()
    with pytest.raises(ValueError, match="finite"):
        service._writeback_microbatch_gae(microbatch, values, {})
    assert torch.equal(microbatch.advantages, advantages_before), (
        "a rejected write-back must not partially overwrite the packed tensors"
    )


def test_explained_variance_is_none_when_returns_have_zero_variance(monkeypatch, tmp_path):
    algorithm = _gae_algorithm(critic=_critic(gae_gamma=0.0))
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=algorithm))
    )
    # gamma=0 and zero rewards: every masked return is exactly 0.
    groups = [_trainable_group("g0", rewards=(0.0, 0.0)), _trainable_group("g1", rewards=(0.0, 0.0))]

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.metrics["critic/explained_variance"] is None
    assert "critic/explained_variance" in result.metrics["nonfinite_keys"]


# ---------------------------------------------------------------------------
# Default group bridge for the gae arm
# ---------------------------------------------------------------------------


def test_default_group_bridge_builds_actor_critic_samples_for_gae():
    group = _trainable_group("g0", rewards=(1.0, 0.0))
    converted = _build_training_sample_group(group, _gae_algorithm(), 3)

    assert converted.group_id == 3
    assert len(converted.training_samples) == 2
    for index, sample in enumerate(converted.training_samples):
        assert isinstance(sample, ActorCriticTrainingSample)
        assert sample.rollout_id.group_id == 3
        assert sample.rollout_id.rollout_id == index
        # Reward at the final completion action position only.
        assert sample.rewards.tolist() == [0.0, 0.0, 0.0, float(index == 0)]
        assert sample.terminated is True
        assert sample.returns.tolist() == [0.0, 0.0, 0.0, 0.0]
        assert sample.old_values.tolist() == [0.0, 0.0, 0.0, 0.0]
        # No fabricated scalar advantages: the placeholder stays all-zero.
        assert sample.advantage.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_default_group_bridge_rejects_scalar_advantages_on_the_gae_arm():
    group = _trainable_group("g0", rewards=(1.0, 0.0))
    from dataclasses import replace

    poisoned = replace(group, advantages=(0.5, -0.5))
    with pytest.raises(ValueError, match="advantages"):
        _build_training_sample_group(poisoned, _gae_algorithm(), 0)


def test_default_group_bridge_batch_mean_still_requires_attached_advantages():
    group = _trainable_group("g0", rewards=(1.0, 0.0))
    with pytest.raises(ValueError, match="advantages"):
        _build_training_sample_group(group, _ppo_algorithm(), 0)


# ---------------------------------------------------------------------------
# Weight publish: value_head.* never reaches the HF/NCCL source
# ---------------------------------------------------------------------------


def test_logprob_ulp_wraps_the_inner_loss_of_the_critic_chunked_wrapper(
    monkeypatch, tmp_path
):
    """The critic arm always runs the chunked wrapper (num_loss_chunks=1
    included), so the ULP observer must wrap the INNER loss that sees
    logits — never the wrapper that sees hidden states."""
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
    from titaninfra.rl.services.actor_critic.engine import ActorCriticChunkedLossWrapper

    config = _native_config(
        train=_train(
            ckpt_subdir=str(tmp_path / "rl-ckpt"),
            logging=LoggingConfig(rl=RLDiagnosticsConfig(logprob_ulp=True)),
        ),
    )
    wrapper = _default_loss_config(config.algorithm, global_vocab_size=6).build()
    assert isinstance(wrapper, ActorCriticChunkedLossWrapper)
    inner = wrapper.loss_fn
    engine = _FakeActorCriticEngine()
    engine.loss_fn = wrapper
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config, engine=engine))

    assert engine.loss_fn is wrapper, "the wrapper itself must stay in place"
    assert isinstance(wrapper.loss_fn, LogprobULPObserver)
    assert wrapper.loss_fn is not inner
    assert fakes.service._logprob_observer is wrapper.loss_fn


def test_publish_filters_value_head_keys_out_of_the_weight_source(monkeypatch, tmp_path):
    _FakeWeightSource.instances = []
    engine = _FakeActorCriticEngine(
        state_dict_tensors={
            "layers.0.attn.weight": object(),
            "language_model.block.0.weight": object(),
            "value_head.proj.weight": object(),
            "value_head.proj.bias": object(),
        }
    )
    fakes = _initialize(_make_service(monkeypatch, tmp_path, engine=engine))
    groups = [_trainable_group("g0"), _trainable_group("g1")]
    _run(fakes.service.train_with_metrics(groups, expected_version=0))

    _run(fakes.service.publish_weights(1))

    (kwargs,) = _FakeWeightSource.instances
    state_dict = kwargs["state_dict"]
    assert set(state_dict) == {
        "layers.0.attn.weight",
        "language_model.block.0.weight",
    }, "the value head must never reach the HF/NCCL weight source"


# ---------------------------------------------------------------------------
# Per-update GAE evidence records (review round 3, Important 1)
# ---------------------------------------------------------------------------


def _read_evidence_npz(ckpt_root, version, rank=0):
    from pathlib import Path

    import numpy as np

    path = Path(ckpt_root) / "gae_evidence" / f"step-{version}-rank-{rank}.npz"
    assert path.is_file(), f"missing GAE evidence record {path}"
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def test_gae_step_persists_an_independently_readable_evidence_record(monkeypatch, tmp_path):
    """Every committed actor-critic update persists one compressed npz per
    rank with the pre-update values, the written-back GAE targets and the
    span identities, so the acceptance verifier can recompute GAE for EVERY
    update — diagnostics only: never DCP state, never an algorithm input.
    The heavy npz is opt-in (``train.logging.rl.record_gae_evidence=True``)."""
    import hashlib

    import numpy as np

    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_native_config(
                train=_train(
                    ckpt_subdir=str(tmp_path / "rl-ckpt"),
                    logging=LoggingConfig(rl=RLDiagnosticsConfig(record_gae_evidence=True)),
                ),
            ),
        )
    )
    groups = [_trainable_group("g0", rewards=(1.0, 0.0)), _trainable_group("g1", rewards=(1.0, 0.0))]

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.policy_version == 1
    record = _read_evidence_npz(fakes.service._config.train.ckpt_subdir, 1)
    assert int(record["schema_version"]) == 1
    assert int(record["version"]) == 1
    assert int(record["rank"]) == 0
    num_spans = int(record["num_spans"])
    assert num_spans == 4  # two groups x two siblings, pooled in one microbatch
    offsets = record["span_offsets"]
    assert offsets.shape == (num_spans + 1,)
    assert int(offsets[0]) == 0
    # Stream-aligned arrays: one entry per stream position (rows + 1).
    for index in range(num_spans):
        rows = int(record["span_num_tokens"][index])
        start, end = int(offsets[index]), int(offsets[index + 1])
        assert end - start == rows + 1
        assert bool(record["span_terminated"][index]) is True
        # The token identity is the sha256 of the int64 stream tokens.
        tokens = record["stream_tokens"][start:end]
        digest = hashlib.sha256(tokens.astype(np.int64).tobytes()).hexdigest()
        stored = record["span_token_sha256"][index]
        stored = stored.decode() if isinstance(stored, bytes) else str(stored)
        assert stored == digest
        assert not bool(record["mask"][start]), "stream position 0 is the prompt"
        assert float(record["values"][start]) == 0.0
    # The hand-computed oracle rides through: constant 0.25 behavior values.
    first = slice(int(offsets[0]), int(offsets[1]))
    np.testing.assert_allclose(
        record["values"][first][1:], np.full(3, 0.25, dtype=np.float32), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        record["advantages"][first][1:],
        np.array(_EXPECTED_ADVANTAGES[1.0], dtype=np.float32),
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(
        record["returns"][first][1:],
        np.array(_EXPECTED_RETURNS[1.0], dtype=np.float32),
        rtol=0,
        atol=0,
    )
    assert float(record["span_reward"][0]) == 1.0
    assert float(record["span_reward"][1]) == 0.0


def test_gae_evidence_is_absent_for_the_batch_mean_arm(monkeypatch, tmp_path):
    from dataclasses import replace
    from pathlib import Path

    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=_ppo_algorithm()))
    )
    groups = [
        replace(group, advantages=(0.5, -0.5))
        for group in (_trainable_group("g0"), _trainable_group("g1"))
    ]
    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))
    assert result.policy_version == 1
    evidence_dir = Path(fakes.service._config.train.ckpt_subdir) / "gae_evidence"
    assert not evidence_dir.exists()


def test_gae_evidence_is_opt_in_and_off_by_default(monkeypatch, tmp_path):
    """The default ``record_gae_evidence=False`` writes no npz for the gae arm
    either — only the scalar critic metrics are always-on."""
    from pathlib import Path

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    assert fakes.service._config.train.logging.rl.record_gae_evidence is False
    groups = [_trainable_group("g0", rewards=(1.0, 0.0)), _trainable_group("g1", rewards=(1.0, 0.0))]

    result = _run(fakes.service.train_with_metrics(groups, expected_version=0))

    assert result.policy_version == 1
    # The scalar critic metrics are always computed...
    assert "critic/explained_variance" in result.metrics
    # ...but the heavy npz evidence is not persisted by default.
    evidence_dir = Path(fakes.service._config.train.ckpt_subdir) / "gae_evidence"
    assert not evidence_dir.exists()


def test_gae_evidence_write_failure_is_loud_and_names_the_committed_version(monkeypatch, tmp_path):
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_native_config(
                train=_train(logging=LoggingConfig(rl=RLDiagnosticsConfig(record_gae_evidence=True))),
            ),
        )
    )

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    import numpy as np

    monkeypatch.setattr(np, "savez_compressed", _boom)
    groups = [_trainable_group("g0"), _trainable_group("g1")]
    with pytest.raises(TrainerStateError, match="policy_version 1.*evidence|evidence.*policy_version 1"):
        _run(fakes.service.train_with_metrics(groups, expected_version=0))
    # The optimizer step DID commit; the failure is recorded, never ambiguous.
    assert fakes.service._version == 1


# ---------------------------------------------------------------------------
# RNG continuity through the existing checkpoint channel (Important 2)
# ---------------------------------------------------------------------------


def test_gae_initialize_registers_the_rng_extra_state(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    assert set(fakes.engine.extra_states) == {"resume", "gae_rng"}
    mirror = fakes.engine.extra_states["resume"]
    assert mirror.loaded is None
    committed = _run(fakes.service.resume_state())
    assert mirror.value == committed
    assert committed["step_serial"] == committed["policy_version"] == committed["data_cursor"] == 0


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"committed_step": 0}, "step 0 unexpectedly restored"),
        ({"prompt_filter": {"selected_ids": ["stale"]}}, "prompt_filter"),
    ],
)
def test_gae_zero_step_rejects_a_loaded_mirror(monkeypatch, tmp_path, payload, reason):
    class RestoringEngine(_FakeActorCriticEngine):
        def load_checkpoint(self):
            super().load_checkpoint()
            mirror = self.extra_states["resume"]
            saved = type(mirror)()
            saved.value = payload
            mirror.load_state_dict(saved.state_dict())

    engine = RestoringEngine()
    fakes = _make_service(monkeypatch, tmp_path, engine=engine)
    with pytest.raises(TrainerStateError, match=reason):
        _initialize(fakes)
    assert engine.extra_states["resume"].loaded == payload
    assert engine.num_completed_steps == 0
    assert not fakes.service._initialized
    assert fakes.service._joint_state is None


def test_batch_mean_initialize_keeps_the_legacy_extra_states(monkeypatch, tmp_path):
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_native_config(algorithm=_ppo_algorithm()))
    )
    assert set(fakes.engine.extra_states) == {"resume"}


def test_gae_rng_state_round_trip_restores_the_stream(monkeypatch, tmp_path):
    import torch

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    rng_state = fakes.engine.extra_states["gae_rng"]
    torch.manual_seed(1234)
    saved = rng_state.state_dict()
    expected = torch.rand(4)
    # Simulate post-resume divergence, then restore.
    torch.manual_seed(999)
    torch.rand(7)
    rng_state.load_state_dict(saved)
    torch.testing.assert_close(torch.rand(4), expected)
