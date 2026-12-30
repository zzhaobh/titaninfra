"""Resume a replicated Mini DistMuon draft at a committed policy-only advance."""

import hashlib
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn

from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_mtp_matrix import _config, _decoder
from titaninfra.config import MTPConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.speculative.draft import DetachedDraft, DraftRows
from titaninfra.speculative.dspark import Inkling2DSparkDecoder

_MATRIX = "layers.0.self_attn.q_proj.weight"
_AUX = "fuse_weight"


def _runtime(root: Path) -> DetachedDraft:
    config = MTPConfig(
        raw_model_path=str(root),
        lr=0.002,
        beta1=0.85,
        beta2=0.95,
        weight_decay=0.01,
        anchors_per_microbatch=8,
        anchor_chunk_size=4,
    )
    resolved = resolve_mtp_optimizer(config, _config())
    draft = DetachedDraft(config, optimizer=resolved, gradient_probes=(_MATRIX, _AUX))
    # Replace only the large factory asset. The decoder, its private groups,
    # optimizer initialization and the checkpoint path are the production ones.
    with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=_decoder()):
        draft.initialize(torch.device("cpu"))
    return draft


def _policy() -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(328)
        return nn.ModuleDict(
            {
                "tok_embeddings": nn.Embedding(96, 64),
                "embed_norm": nn.RMSNorm(64),
                "lm_head": nn.Linear(64, 96, bias=False),
            }
        )


def _row(tokens: list[int], *, seed: int) -> DraftRows:
    labels = torch.tensor(tokens)
    return DraftRows(
        labels=labels,
        action_mask=labels.ge(0),
        document_ids=torch.zeros_like(labels),
        turn_ids=torch.zeros_like(labels),
        positions=torch.arange(len(tokens)),
        taps=torch.randn(len(tokens), 4, 64, generator=torch.Generator().manual_seed(seed)).bfloat16(),
    )


def _advance(draft, model, rows, *, policy_version, draft_version, counts):
    metrics = draft.update_rows(model, lambda: rows, expected_version=policy_version - 1)
    assert metrics["mtp/updated"] == int(any(counts))
    assert [metrics[f"mtp/depth-{d}/count"] for d in range(1, 8)] == counts
    assert metrics["mtp/optimizer/muon/base_lr"] == metrics["mtp/optimizer/adamw/lr"] == draft.config.lr
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in draft.decoder.parameters())
    assert draft.commit(policy_version) == draft_version
    assert draft.receipt(policy_version)["draft_version"] == draft_version
    return metrics


def _assert_replicas(state: dict) -> None:
    peers = [None] * dist.get_world_size()
    dist.all_gather_object(peers, state)
    _assert_equal_state(peers[0], peers[1])


def _worker(rank: int, root: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(root / "gloo").as_uri(), timeout=timedelta(seconds=60)
    )
    try:
        policy = _policy()
        before = deepcopy(policy.state_dict())
        continuous = _runtime(root)
        tokens = [9, 2, 3, 8] if rank == 0 else [6, 11, 4, 5, 7, 17]
        _advance(
            continuous,
            policy,
            [_row(tokens, seed=27 + rank)],
            policy_version=1,
            draft_version=1,
            counts=[8, 6, 4, 2, 1, 0, 0],
        )
        active = deepcopy(continuous.state_dict())
        slots = active["dist_muon"]
        assert torch.count_nonzero(slots[f"state.{_MATRIX}.momentum_buffer"])
        assert torch.count_nonzero(slots[f"state.{_AUX}.exp_avg"])
        assert torch.count_nonzero(slots[f"state.{_AUX}.exp_avg_sq"])
        assert slots[f"state.{_AUX}.step"].item() == 1

        # A real target commit can have no eligible draft successors.
        # Save the distinct policy and optimizer versions, with live moments.
        _advance(
            continuous,
            policy,
            [_row([17], seed=39)],
            policy_version=2,
            draft_version=1,
            counts=[0] * 7,
        )
        saved = deepcopy(continuous.state_dict())
        _assert_equal_state(saved, {**active, "versions": torch.tensor([2, 1])})
        _assert_replicas(saved)
        checkpoint = root / "draft"
        dcp.save({"inkling2_mtp": continuous}, checkpoint_id=checkpoint)

        # Only rank one supplies gradients on the first step after the save.
        def next_step(draft):
            rows = [] if rank == 0 else [_row([2, 19, 31, 7, 11, 3, 5, 17, 9], seed=49)]
            return _advance(
                draft,
                policy,
                rows,
                policy_version=3,
                draft_version=2,
                counts=[8, 7, 6, 5, 4, 3, 2],
            )

        expected_metrics = next_step(continuous)
        for name in (_MATRIX, _AUX):
            prefix = f"mtp/gradient/{name}"
            param = continuous.decoder.get_parameter(name)
            empty = hashlib.sha256(bytes(param.numel() * param.element_size())).hexdigest()
            local = expected_metrics[f"{prefix}/local_sha256"]
            summed = expected_metrics[f"{prefix}/sum_sha256"]
            assert (local == empty) == (rank == 0)
            assert summed != empty
        expected = continuous.state_dict()
        assert expected["dist_muon"][f"state.{_AUX}.step"].item() == 2
        for name in (_MATRIX, _AUX):
            assert not torch.equal(saved["decoder"][name], expected["decoder"][name])

        resumed = _runtime(root)
        dcp.load({"inkling2_mtp": resumed}, checkpoint_id=checkpoint)
        _assert_equal_state(resumed.state_dict(), saved)
        assert next_step(resumed) == expected_metrics
        actual = resumed.state_dict()
        _assert_equal_state(actual, expected)
        _assert_replicas(actual)
        _assert_equal_state(policy.state_dict(), before)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_replicated_matrix_draft_reloads_exact_next_update_with_one_empty_rank(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
