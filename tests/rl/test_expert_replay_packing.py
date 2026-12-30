"""Contract tests for the R3 expert-replay sample/container/Batcher (Task 2).

Expected production surface (all under ``titaninfra.rl.expert_replay``):

* ``sample.ExpertReplayTrainingSample`` — the REAL upstream
  ``torchtitan.rl.trainer.training_sample_builder.TrainingSample`` subclass
  carrying ``routed_experts: np.ndarray | None = None``: the decoded Task 1
  artifact rows (``rows = len(token_ids) - 1``, dense layer 0 included). A
  completion without an artifact still yields the plain upstream
  ``TrainingSample`` (disabled path is class-for-class the old behavior).
* ``container.RoutedExpertsReplayInput`` — the non-tensor forward kwarg
  wrapping the packed ``(num_microbatch_tokens, num_route_layers, top_k)``
  int16/int32 tensor (``-1`` = padding, so uint8 routing never widens).
  It implements the upstream ``SpmdAnnotatedInput`` protocol
  (``annotate_spmd_types()``) and ``to(device)`` moves its tensor.
* ``batcher.ExpertReplayBatcher`` — upstream ``Batcher`` subclass whose
  ``_pack_training_samples`` calls ``super()`` first and packs routing rows in
  EXACTLY the upstream token order: per sample ``token_ids[:-1]`` real rows
  (padded with ``-1`` up to ``per_sample_pad_multiple``), then a ``-1`` tail up
  to ``microbatch.input.numel()``; the result is injected as
  ``model_kwargs["routed_experts"]`` via ``dataclasses.replace``. Real IDs are
  preserved verbatim (all-zero IDs are legal routing). Missing routing, row
  misalignment against ``token_ids``, or shapes inconsistent with the
  ``ExpertReplayConfig`` (layers/top_k) raise ``ValueError`` — never zeros.

Local-environment note: the upstream torchtitan import chain (grain /
renderers / torch_remat) is not installed on this CPU host, so tests that
construct the real upstream classes fail here with ``ModuleNotFoundError``;
that is the previously documented missing-local-TorchTitan boundary, not a
code defect — rerun on the GPU dev node. Only the pure-container tests run locally.
"""

import numpy as np
import pytest
import torch

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput

_LAYERS = 27
_TOP_K = 6
_NUM_EXPERTS = 64


def _routing(rows: int, *, layers: int = _LAYERS, top_k: int = _TOP_K, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, _NUM_EXPERTS, size=(rows, layers, top_k), dtype=np.uint8)


def _routed_sample(length: int, routing: np.ndarray, *, group_id: int = 0, rollout_id: int = 0):
    """One ExpertReplayTrainingSample with raw token_ids of ``length``."""
    from torchtitan.rl.rollout.types import RolloutTurnID

    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    return ExpertReplayTrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=group_id, rollout_id=rollout_id, turn_id=0),
        token_ids=np.arange(length, dtype=np.int64),
        loss_mask=np.zeros(length, dtype=bool),
        logprobs=np.zeros(length, dtype=np.float32),
        advantage=np.zeros(length, dtype=np.float32),
        routed_experts=routing,
    )


def _plain_sample(length: int, *, group_id: int = 0, rollout_id: int = 0):
    """One plain upstream TrainingSample (no routed_experts at all)."""
    from torchtitan.rl.rollout.types import RolloutTurnID
    from torchtitan.rl.trainer.training_sample_builder import TrainingSample

    return TrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=group_id, rollout_id=rollout_id, turn_id=0),
        token_ids=np.arange(length, dtype=np.int64),
        loss_mask=np.zeros(length, dtype=bool),
        logprobs=np.zeros(length, dtype=np.float32),
        advantage=np.zeros(length, dtype=np.float32),
    )


def _batcher(spec: ExpertReplayConfig, *, num_tokens: int = 16, per_sample_pad_multiple: int = 1):
    from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher

    return ExpertReplayBatcher.Config(
        rdma_min_tensor_bytes=None,
        per_sample_pad_multiple=per_sample_pad_multiple,
        expert_replay=spec,
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )


def _packed_routes(microbatch) -> torch.Tensor:
    container = microbatch.model_kwargs["routed_experts"]
    assert isinstance(container, RoutedExpertsReplayInput)
    return container.tensor


def test_two_samples_pack_in_upstream_token_order_with_minus_one_tail():
    spec = ExpertReplayConfig(enabled=True)
    routing_a = _routing(4, seed=1)
    routing_b = _routing(3, seed=2)
    samples = [
        _routed_sample(5, routing_a, group_id=0, rollout_id=0),
        _routed_sample(4, routing_b, group_id=0, rollout_id=1),
    ]

    microbatch = _batcher(spec)._pack_training_samples(samples)

    assert microbatch.input.numel() == 16
    packed = _packed_routes(microbatch)
    assert packed.shape == (microbatch.input.numel(), _LAYERS, _TOP_K)
    assert packed.dtype == torch.int16  # uint8 routing (<=256 experts) packs into int16
    # Routing rows follow the packed tokens one-to-one (input_ids = raw[:-1]).
    np.testing.assert_array_equal(microbatch.input[0:4].numpy(), samples[0].token_ids[:-1])
    np.testing.assert_array_equal(microbatch.input[4:7].numpy(), samples[1].token_ids[:-1])
    # Real rows are unchanged, dense layer 0 included.
    np.testing.assert_array_equal(packed[0:4].numpy(), routing_a)
    np.testing.assert_array_equal(packed[4:7].numpy(), routing_b)
    # Everything past the real rows is -1 padding.
    assert (packed[7:] == -1).all()


def test_all_zero_expert_ids_are_legal_routing():
    spec = ExpertReplayConfig(enabled=True)
    routing = np.zeros((4, _LAYERS, _TOP_K), dtype=np.uint8)
    samples = [_routed_sample(5, routing)]

    microbatch = _batcher(spec)._pack_training_samples(samples)

    packed = _packed_routes(microbatch)
    np.testing.assert_array_equal(packed[0:4].numpy(), routing)
    assert (packed[4:] == -1).all()


def test_per_sample_pad_multiple_extends_each_sample_before_the_tail():
    """Sample A has 3 real rows (raw length 4) with multiple=4: the next
    sample must start at offset 4 (advance by PADDED rows). Advancing by real
    rows instead would put sample B at offset 3 -- this layout pins that."""
    spec = ExpertReplayConfig(enabled=True)
    routing_a = _routing(3, seed=3)
    routing_b = _routing(3, seed=4)
    samples = [
        _routed_sample(4, routing_a),
        _routed_sample(4, routing_b, rollout_id=1),
    ]

    microbatch = _batcher(spec, per_sample_pad_multiple=4)._pack_training_samples(samples)

    packed = _packed_routes(microbatch)
    # A: rows 0:3 real, row 3 is its per-sample pad. B starts at offset 4.
    np.testing.assert_array_equal(microbatch.input[0:3].numpy(), samples[0].token_ids[:-1])
    np.testing.assert_array_equal(microbatch.input[4:7].numpy(), samples[1].token_ids[:-1])
    np.testing.assert_array_equal(packed[0:3].numpy(), routing_a)
    assert (packed[3:4] == -1).all()
    np.testing.assert_array_equal(packed[4:7].numpy(), routing_b)
    # B's per-sample pad row and the whole tail are -1.
    assert (packed[7:] == -1).all()


def test_uint16_routing_packs_into_int32_when_num_experts_exceeds_256():
    spec = ExpertReplayConfig(enabled=True, num_experts=300)
    rng = np.random.default_rng(5)
    routing = rng.integers(0, 300, size=(4, _LAYERS, _TOP_K), dtype=np.uint16)
    samples = [_routed_sample(5, routing)]

    microbatch = _batcher(spec)._pack_training_samples(samples)

    packed = _packed_routes(microbatch)
    assert packed.dtype == torch.int32
    np.testing.assert_array_equal(packed[0:4].numpy(), routing)
    assert (packed[4:] == -1).all()


def test_missing_routed_experts_fail_loud():
    spec = ExpertReplayConfig(enabled=True)
    batcher = _batcher(spec)

    with pytest.raises(ValueError, match="routed_experts"):
        batcher._pack_training_samples([_plain_sample(5)])
    with pytest.raises(ValueError, match="routed_experts"):
        batcher._pack_training_samples(
            [_routed_sample(5, _routing(4, seed=6)), _plain_sample(4, rollout_id=1)]
        )


def test_misaligned_routed_row_count_fails_loud():
    spec = ExpertReplayConfig(enabled=True)
    batcher = _batcher(spec)
    # Raw length 5 -> exactly 4 routed rows; 5 rows cannot align with input_ids.
    bad = _routing(5, seed=7)

    with pytest.raises(ValueError, match="rows"):
        batcher._pack_training_samples([_routed_sample(5, bad)])


@pytest.mark.parametrize(
    ("routing", "message"),
    [
        (np.zeros((4, _LAYERS, _TOP_K), dtype=np.int16), "dtype"),
        (np.full((4, _LAYERS, _TOP_K), _NUM_EXPERTS, dtype=np.uint8), "outside"),
    ],
)
def test_invalid_routing_dtype_or_expert_id_fails_before_signed_pack(routing, message):
    batcher = _batcher(ExpertReplayConfig(enabled=True))

    with pytest.raises(ValueError, match=message):
        batcher._pack_training_samples([_routed_sample(5, routing)])


def test_routed_shape_inconsistent_with_spec_fails_loud():
    spec = ExpertReplayConfig(enabled=True)
    batcher = _batcher(spec)
    # 26 hidden layers cannot come from the pinned 27-layer topology.
    bad = _routing(3, layers=26, seed=8)

    with pytest.raises(ValueError, match="shape"):
        batcher._pack_training_samples(
            [_routed_sample(5, _routing(4, seed=9)), _routed_sample(4, bad, rollout_id=1)]
        )


def test_disabled_batcher_keeps_legacy_microbatch_without_routed_experts():
    from torchtitan.rl.trainer.batcher import Batcher

    routing = _routing(4, seed=10)
    samples = [_routed_sample(5, routing)]

    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )
    microbatch = batcher._pack_training_samples(samples)

    assert type(batcher) is Batcher
    assert "routed_experts" not in microbatch.model_kwargs


def test_batcher_config_requires_the_expert_replay_spec():
    from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher

    with pytest.raises(ValueError, match="expert_replay"):
        ExpertReplayBatcher.Config(rdma_min_tensor_bytes=None, expert_replay=object())


def test_real_batcher_factory_selects_subclass_only_when_replay_enabled():
    from torchtitan.rl.trainer.batcher import Batcher

    from titaninfra.rl.services.trainer import _default_batcher_factory

    common = dict(
        # Mirror RLTrainerService._batcher_kwargs.
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        num_pp_microbatches=1,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="unused",
    )

    from titaninfra.rl.services.supervision import MessageBatcher

    disabled = _default_batcher_factory(**common)
    assert type(disabled) is MessageBatcher
    assert isinstance(disabled, Batcher)

    enabled = _default_batcher_factory(
        **{**common, "expert_replay": ExpertReplayConfig(enabled=True)}
    )
    from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher

    assert type(enabled) is ExpertReplayBatcher
    assert enabled._expert_replay == ExpertReplayConfig(enabled=True)


def test_container_moves_its_tensor_to_the_requested_device():
    tensor = torch.arange(4 * _LAYERS * _TOP_K, dtype=torch.int16).reshape(4, _LAYERS, _TOP_K)
    container = RoutedExpertsReplayInput(tensor)

    moved = container.to("cpu")

    assert isinstance(moved, torch.Tensor)
    assert torch.equal(moved, tensor)


def test_container_implements_the_upstream_spmd_annotation_protocol():
    """Real 0.2.5 annotation inside the same mesh context production uses
    (upstream ``annotate_input_spmd_types`` wraps container annotation in
    ``set_current_spmd_mesh``). The mesh is non-singleton on dp/cp: spmd_types
    skips singleton axes ("carry no sharding info"), so an all-1x1x1 mesh
    would store no discriminating type. Readback asserts the token dim keeps
    the decoder's (dp, cp) sharding and the layer/top-k dims are replicated
    (explicit ``None`` entries)."""
    import spmd_types as spmd
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from torchtitan.distributed.spmd_types import SpmdAnnotatedInput, set_current_spmd_mesh

    tensor = torch.full((4, _LAYERS, _TOP_K), -1, dtype=torch.int16)
    container = RoutedExpertsReplayInput(tensor)

    assert isinstance(container, SpmdAnnotatedInput)

    dist.init_process_group(backend="fake", rank=0, world_size=4, store=FakeStore())
    try:
        mesh = init_device_mesh("cpu", (2, 2, 1), mesh_dim_names=("dp", "cp", "tp"))
        with set_current_spmd_mesh(mesh):
            container.annotate_spmd_types()
            expected = spmd.normalize_partition_spec(spmd.PartitionSpec(("dp", "cp"), None, None))
            token_axes = expected[0] if isinstance(expected[0], tuple) else (expected[0],)
            for axis in token_axes:
                assert spmd.get_axis_local_type(container.tensor, axis) is spmd.V
    finally:
        dist.destroy_process_group()

    # The stored spec extends the rank-1 token placement to the tensor rank:
    # dim 0 sharded over (dp, cp); dims 1 and 2 explicitly replicated.
    assert spmd.get_partition_spec(container.tensor) == expected


def test_container_annotate_extends_the_token_spec_with_replicated_dims(monkeypatch):
    """Precise contract on the assert call: the placement's local types pass
    through unchanged and its token partition spec is extended with explicit
    ``None`` entries up to the tensor rank (spmd_types 0.2.5 requires
    ``len(partition_spec) == tensor.ndim`` and forbids a SpmdType alongside a
    separate spec)."""
    import spmd_types as spmd
    from torchtitan.models.common.decoder_sharding import token_id_placement

    captured: dict = {}

    def fake_assert_type(tensor, type, partition_spec=None):  # noqa: A002 - upstream signature
        captured.update(tensor=tensor, type=type, partition_spec=partition_spec)

    monkeypatch.setattr(spmd, "assert_type", fake_assert_type)

    tensor = torch.full((4, _LAYERS, _TOP_K), -1, dtype=torch.int16)
    container = RoutedExpertsReplayInput(tensor)
    container.annotate_spmd_types()

    placement = token_id_placement()
    token_spec = placement.partition_spec
    assert captured["tensor"] is tensor
    assert captured["type"] == placement.local_type
    extended = captured["partition_spec"]
    assert list(extended)[: len(token_spec)] == list(token_spec)
    assert extended[len(token_spec) :] == (None,) * (tensor.ndim - len(token_spec))


def test_container_annotate_fails_loud_below_the_spec_rank():
    from torchtitan.models.common.decoder_sharding import token_id_placement

    container = RoutedExpertsReplayInput(torch.zeros((), dtype=torch.int16))
    assert container.tensor.ndim < len(token_id_placement().partition_spec)

    with pytest.raises(ValueError, match="rank"):
        container.annotate_spmd_types()


def test_routed_experts_survive_the_real_microbatch_input_dict():
    """The container is a top-level model kwarg that upstream device moving
    leaves untouched (it is not a tensor) and the SPMD backend drives through
    the protocol."""
    from torchtitan.rl.trainer.batcher import TrainingMicrobatch

    spec = ExpertReplayConfig(enabled=True)
    samples = [_routed_sample(5, _routing(4, seed=11))]
    microbatch = _batcher(spec)._pack_training_samples(samples)

    input_dict = microbatch.to_input_dict(device="cpu")

    assert isinstance(input_dict["routed_experts"], RoutedExpertsReplayInput)
    assert isinstance(microbatch, TrainingMicrobatch)


def test_response_origins_follow_admitted_request_order_through_trim():
    import io

    from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
    from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
    from titaninfra.rl.services.packed_trim import trim_rank_column
    from titaninfra.rl.training import rollout_to_training_documents
    from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

    def sample(request_id, *, sources=None, record=True):
        routes = _routing(3)
        raw = io.BytesIO()
        np.save(raw, routes, allow_pickle=False)
        completion = Completion(
            token_ids=(5, 6),
            behavior_logprobs=(-0.5, -1.0),
            finish_reason="stop",
            policy_version=0,
            message={"role": "assistant", "content": "answer"},
            request_id=request_id,
            behavior_request_ids=sources,
            routed_experts=RoutedExpertsArtifact(raw.getvalue(), routes.shape, "uint8"),
        )
        rollout = Rollout("sample", 0, RolloutStatus.COMPLETED, (Turn(completion, prompt_token_ids=(1, 2)),))
        (document,) = rollout_to_training_documents(
            rollout, 1.0, group_index=0, rollout_index=0, record_response_origins=record,
        )
        return document

    first, second = sample("request-a"), sample("request-b")
    assert sample("request-a", record=False).response_origin is None
    assert sample("joined", sources=("original", "continuation")).response_origin is None
    batcher = _batcher(ExpertReplayConfig(enabled=True), per_sample_pad_multiple=4)
    # Both completions have identical content and length. Actual pack order
    # determines the positions of their different request IDs.
    leaf = batcher._pack_training_samples([second, first])
    empty = batcher._pack_training_samples([])
    for packed in (leaf, empty):
        assert packed.loss_token_counts.shape == packed.routing_token_counts.shape == (1,)
        assert packed.loss_token_counts.dtype == packed.routing_token_counts.dtype == torch.int64
    assert leaf.loss_token_counts.tolist() == [4]
    assert leaf.routing_token_counts.tolist() == [6]
    groups, _ = trim_rank_column(
        [[(empty, leaf)]], dp_rank=1, dp_degree=2, alignment=4, width=16,
        expect_r3=True, model_family="inkling2_loop",
        global_loss_token_counts=leaf.loss_token_counts + empty.loss_token_counts,
        global_routing_token_counts=leaf.routing_token_counts + empty.routing_token_counts,
    )
    trimmed = groups[0][0].preprocess_images()
    assert trimmed.input.numel() == 8
    assert trimmed.loss_token_counts is leaf.loss_token_counts
    assert trimmed.routing_token_counts is leaf.routing_token_counts
    assert trimmed.response_spans == (
        PackedResponseSpan(1, 3, "request-b", turn_index=0, segment_index=0, behavior_version=0),
        PackedResponseSpan(5, 7, "request-a", turn_index=0, segment_index=0, behavior_version=0),
    )
    from dataclasses import replace

    from titaninfra.rl.expert_replay.sample import ResponseOriginRange

    labeled = batcher._pack_training_samples(
        [
            replace(
                first,
                response_origins=(ResponseOriginRange("request-a", 1, 3, 4, 2, 0),),
            )
        ]
    )
    assert labeled.response_spans == (
        PackedResponseSpan(1, 3, "request-a", turn_index=4, segment_index=2, behavior_version=0),
    )
    assert trimmed.loss_mask.nonzero().flatten().tolist() == [1, 2, 5, 6]
    assert trimmed.labels[6].item() == 6
    assert "response_spans" not in trimmed.as_input_dict()
    assert not hasattr(empty, "response_spans")
