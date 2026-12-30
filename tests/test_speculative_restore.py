"""Keep the original Mini draft identities, DCP layout and first post-migration update."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_train_config
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _policy, _row
from tests.test_mtp_matrix import _config, _decoder
from titaninfra.config import DSparkConfig, MTPConfig
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.speculative.checkpoint import (
    draft_recipe_sha256,
    restore_sft_draft,
    save_sft_draft,
    save_sft_draft_for_hf,
    validate_draft_keys,
)
from titaninfra.speculative.draft import DetachedDraft
from titaninfra.speculative.dspark import Inkling2DSparkDecoder
from titaninfra.utils.checkpoint_hash import tensor_digest

# Pre-migration SHA-256 of schema, serialized training fields and factory
# digests. Schema 2 also included the private optimizer resolved from _config().
# Keep the expected identities independent of both public constructors.
_DEFAULT = {
    1: "2bdebbec399be4159ee18296013b841bae397c49c8fe71b054f4a68293903c0d",
    2: "ea6be2816549b63203e48d0dd1df4a9c622dbeeee85c1b2c6e822fb9ed2e89b3",
}
_TUNED = {
    1: "121f20f9c442b217204ab33a123e573392533b9052793d7e527085df144b8298",
    2: "36334c146509f5d26509f5f7010beec00636455a5272dfe2796f670843db0554",
}
_OPTIONS = dict(mtp_scale=0.375, lr=0.002, beta1=0.85, beta2=0.95, weight_decay=0.01, anchor_chunk_size=2)
_FAMILY = {1: "AdamW", 2: "DistMuon"}


def _initialize(config, optimizer):
    runtime = DetachedDraft(config, optimizer=optimizer)
    # Substitute only the release-sized raw asset. Keep the native three
    # layers, recurrent head, gradient calculation and optimizer leaves.
    with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=_decoder()):
        runtime.initialize(torch.device("cpu"))
    return runtime


def _advance(runtime, policy, tokens):
    step = runtime.policy_version
    draw = runtime.version if runtime.draft_only else step
    rows = [_row(tokens, seed=413 + draw)]
    metrics = runtime.update_rows(policy, lambda: rows, expected_version=step)
    assert metrics["mtp/updated"] == int(len(tokens) > 1)
    assert all(parameter.grad is None for parameter in policy.parameters())
    runtime.commit(0 if runtime.draft_only else step + 1)
    return metrics


def _after_one_update(runtime, schema, pin, *, target_version):
    state = deepcopy(runtime.state_dict())
    slots = {"adamw"} if schema == 1 else {"dist_muon", "optimizer_contract"}
    assert state.keys() == slots | {"decoder", "versions", "identity"}
    assert state["versions"].tolist() == [target_version, 1]
    assert bytes(state["identity"].tolist()).hex() == pin
    if schema == 1:
        adamw = state["adamw"]["state"]
        assert len(adamw) == len(list(runtime.decoder.parameters()))
        assert all(slot["step"].item() == 1 for slot in adamw.values())
        for name in ("exp_avg", "exp_avg_sq"):
            assert any(slot[name].any() for slot in adamw.values())
    else:
        contract = json.loads(state["optimizer_contract"])
        assert (contract["schema_version"], contract["family"], contract["optimizer_step"]) == (2, "DistMuon", 1)
        assert contract["recipe_sha256"] == pin
        assert [g["kind"] for g in contract["groups"]] == ["muon", "adamw"]
        assert all(g["lr"] == runtime.config.lr for g in contract["groups"])
        for name in (".momentum_buffer", ".exp_avg", ".exp_avg_sq"):
            assert any(value.any() for key, value in state["dist_muon"].items() if key.endswith(name))
    return state


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("options,pins", [({}, _DEFAULT), (_OPTIONS, _TUNED)], ids=["defaults", "tuned"])
def test_old_checkpoint_reopens_with_dspark_and_matches_next_native_step(tmp_path, schema, options, pins):
    old = MTPConfig(raw_model_path="/old/release", **options)
    new = DSparkConfig(raw_model_path="/new/mount", **options)
    pin = pins[schema]
    # Older jobs could have a private AdamW even with a DistMuon backbone.
    # Preserve that private optimizer instead of adopting the current default.
    backbone = _config()
    prior = bind_draft_optimizer(old, make_test_train_config().optimizer if schema == 1 else backbone)
    assert prior.recipe_sha256 == pin == draft_recipe_sha256(old, prior.optimizer)
    assert draft_recipe_sha256(new, prior.optimizer) == pin
    if schema == 1:
        assert draft_recipe_sha256(old) == draft_recipe_sha256(new) == pin
    live = _initialize(old, prior.optimizer)
    target = _policy()
    _advance(live, target, [8, 12, 4, 1, 3])
    _advance(live, target, [7])  # A policy commit with no eligible successor.
    saved = _after_one_update(live, schema, pin, target_version=2)
    path = tmp_path / "step-2"
    dcp.save({"inkling2_mtp": saved}, checkpoint_id=path, no_dist=True)
    keys = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    assert validate_draft_keys(keys) == _FAMILY[schema]

    planned = bind_draft_optimizer(new, backbone).optimizer
    restored = bind_draft_optimizer(new, backbone, saved=pin, planned=planned)
    assert restored == prior and restored.optimizer.name == _FAMILY[schema]
    resumed = _initialize(new, restored.optimizer)
    dcp.load({"inkling2_mtp": resumed}, checkpoint_id=path, no_dist=True)
    assert resumed.receipt(2) == live.receipt(2)
    _assert_equal_state(resumed.state_dict(), saved)
    tokens = [4, 7, 16, 23, 9]
    assert _advance(resumed, target, tokens) == _advance(live, target, tokens)
    assert resumed.receipt(3)["draft_version"] == 2
    _assert_equal_state(resumed.state_dict(), live.state_dict())


@pytest.mark.parametrize("schema", [1, 2])
def test_saved_recipe_cannot_change_rates_or_physical_optimizer(schema):
    config = DSparkConfig(raw_model_path="/release")
    pin = _DEFAULT[schema]
    backbone = _config()
    with pytest.raises(ValueError, match="draft recipe"):
        bind_draft_optimizer(config.model_copy(update={"lr": 2e-5}), backbone, saved=pin)
    warm = config.model_copy(update={"warm_start_path": "/seed", "warm_start_manifest_sha256": "a" * 64})
    with pytest.raises(ValueError, match="draft recipe"):
        bind_draft_optimizer(warm, backbone, saved=pin)
    if schema == 2:
        with pytest.raises(ValueError, match="draft recipe"):
            bind_draft_optimizer(config, backbone.model_copy(update={"muon_momentum": 0.8}), saved=pin)
    runtime = _initialize(config, bind_draft_optimizer(config, backbone, saved=pin).optimizer)
    other = bind_draft_optimizer(config, backbone, saved=_DEFAULT[2 if schema == 1 else 1])
    incompatible = _initialize(config, other.optimizer).state_dict()
    # Even a matching identity tensor cannot authorize different DCP slots.
    incompatible["identity"] = runtime.state_dict()["identity"]
    with pytest.raises(ValueError, match="optimizer checkpoint family"):
        runtime.load_state_dict(incompatible)
    with pytest.raises(RuntimeError, match="committed"):
        runtime.receipt(0)


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("draft_only", [False, True], ids=["joint-to-frozen", "frozen-to-joint"])
def test_draft_only_cannot_cross_a_joint_checkpoint(schema, draft_only):
    optimizer = make_test_train_config().optimizer if schema == 1 else _config()
    src = DSparkConfig(raw_model_path="/release", draft_only=draft_only)
    dst = DSparkConfig(raw_model_path="/release", draft_only=not draft_only)
    binding = bind_draft_optimizer(src, optimizer)
    alternate = bind_draft_optimizer(dst, optimizer)
    assert binding.optimizer == alternate.optimizer
    joint, frozen = (alternate, binding) if draft_only else (binding, alternate)
    assert joint.recipe_sha256 == _DEFAULT[schema]
    assert frozen.recipe_sha256 != joint.recipe_sha256
    with pytest.raises(ValueError, match="draft recipe"):
        bind_draft_optimizer(dst, optimizer, saved=binding.recipe_sha256)

    source = _initialize(src, binding.optimizer)
    policy = _policy().requires_grad_(not draft_only)
    target = deepcopy(policy.state_dict())
    _advance(source, policy, [1, 8, 7, 2])
    _assert_equal_state(policy.state_dict(), target)
    saved = deepcopy(source.state_dict())
    assert saved["versions"].tolist() == [0 if draft_only else 1, 1]
    destination = _initialize(dst, alternate.optimizer)
    with pytest.raises(ValueError, match="recipe"):
        destination.load_state_dict(saved)
    with pytest.raises(RuntimeError, match="committed"):
        destination.receipt(0)


def _frozen(schema=1):
    config = DSparkConfig(raw_model_path="/release", draft_only=True)
    optimizer = make_test_train_config().optimizer if schema == 1 else _config()
    return _initialize(config, bind_draft_optimizer(config, optimizer).optimizer)


@pytest.mark.parametrize("schema", [1, 2])
def test_draft_only_skips_empty_steps_and_restores_the_next_private_update(tmp_path, schema):
    live = _frozen(schema)
    target = _policy().requires_grad_(False)
    target.lm_head.weight = target.tok_embeddings.weight
    initial = {name: tensor_digest(tensor) for name, tensor in target.state_dict().items()}
    before = deepcopy(live.state_dict())
    assert before["versions"].tolist() == [0, 0]
    _advance(live, target, [7])
    _assert_equal_state(live.state_dict(), before)
    _advance(live, target, [1, 7, 5, 8])
    saved = _after_one_update(live, schema, live.identity, target_version=0)
    assert any(not torch.equal(value, before["decoder"][name]) for name, value in saved["decoder"].items())
    _advance(live, target, [9])
    _assert_equal_state(live.state_dict(), saved)

    path = tmp_path / "draft"
    dcp.save({"inkling2_mtp": live}, checkpoint_id=path, no_dist=True)
    keys = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    assert validate_draft_keys(keys) == _FAMILY[schema]
    relocated = live.config.model_copy(update={"raw_model_path": "/new/mount"})
    binding = bind_draft_optimizer(relocated, _config(), saved=live.identity)
    resumed = _initialize(relocated, binding.optimizer)
    dcp.load({"inkling2_mtp": resumed}, checkpoint_id=path, no_dist=True)
    _assert_equal_state(resumed.state_dict(), saved)
    assert resumed.receipt(0) == live.receipt(0)
    tokens = [3, 5, 1, 9, 7]
    assert _advance(resumed, target, tokens) == _advance(live, target, tokens)
    assert resumed.receipt(0)["draft_version"] == 2
    assert resumed.state_dict()["versions"].tolist() == [0, 2]
    _assert_equal_state(resumed.state_dict(), live.state_dict())
    assert target.lm_head.weight is target.tok_embeddings.weight
    assert all(not p.requires_grad and p.grad is None for p in target.parameters())
    assert {name: tensor_digest(tensor) for name, tensor in target.state_dict().items()} == initial


def test_draft_only_commits_once_at_the_frozen_target_version():
    runtime = _frozen()
    target = _policy().requires_grad_(False)
    initial = deepcopy(runtime.state_dict())
    runtime.update_rows(target, lambda: [_row([1, 4, 3], seed=10)], expected_version=0)
    with pytest.raises(RuntimeError, match="committed"):
        runtime.state_dict()
    with pytest.raises(RuntimeError, match="uncommitted"):
        runtime.load_state_dict(initial)
    with pytest.raises(RuntimeError, match="committed"):
        runtime.update_rows(target, lambda: [], expected_version=0)
    with pytest.raises(RuntimeError, match="draft_only"):
        runtime.commit(1)
    assert runtime.commit(0) == 1
    with pytest.raises(RuntimeError, match="draft_only"):
        runtime.commit(0)
    with pytest.raises(RuntimeError, match="committed"):
        runtime.receipt(1)
    assert runtime.receipt(0)["draft_version"] == 1


@pytest.mark.parametrize("trainable", [True, False], ids=["trainable-vision", "stale-gradient"])
def test_draft_only_checks_all_target_parameters_before_the_private_step(trainable):
    runtime = _frozen()
    target = _policy().requires_grad_(False)
    target["vision"] = torch.nn.Linear(2, 2).requires_grad_(trainable)
    if not trainable:
        target.vision.weight.grad = torch.ones_like(target.vision.weight)
    with pytest.raises(ValueError, match="fully frozen"):
        runtime.update_rows(target, lambda: pytest.fail("read rows before checking ownership"), expected_version=0)
    assert runtime.failed and runtime.version == runtime.policy_version == 0
    with pytest.raises(RuntimeError, match="committed"):
        runtime.state_dict()


@pytest.mark.parametrize("schema", [1, 2])
def test_draft_only_partial_step_cannot_commit_or_resume_in_place(schema):
    runtime = _frozen(schema)
    target = _policy().requires_grad_(False)
    initial = deepcopy(runtime.state_dict())
    step = runtime.optimizer.step

    def interrupted():
        step()
        raise RuntimeError("interrupted after applying the update")

    with patch.object(runtime.optimizer, "step", side_effect=interrupted):
        with pytest.raises(RuntimeError, match="interrupted after"):
            _advance(runtime, target, [2, 4, 6])
    assert runtime.failed and runtime.version == runtime.policy_version == 0
    assert any(not torch.equal(t, initial["decoder"][k]) for k, t in runtime.decoder.state_dict().items())
    with pytest.raises(RuntimeError, match="draft_only"):
        runtime.commit(0)
    with pytest.raises(RuntimeError, match="committed"):
        runtime.state_dict()
    with pytest.raises(RuntimeError, match="uncommitted"):
        runtime.load_state_dict(initial)


@pytest.mark.parametrize("schema", [1, 2])
def test_draft_only_rejects_a_moving_target_negative_or_unbacked_update_count(schema):
    runtime = _frozen(schema)
    _advance(runtime, _policy().requires_grad_(False), [1, 2, 3])
    state = runtime.state_dict()
    for versions, message in (
        ([1, 1], "fixed policy"),
        ([0, -1], "versions"),
        ([0, 2], "optimizer"),
    ):
        destination = _frozen(schema)
        with pytest.raises(ValueError, match=message):
            destination.load_state_dict(dict(state, versions=torch.tensor(versions)))
        assert destination.failed


@pytest.mark.parametrize("schema", [1, 2])
def test_draft_only_cannot_impersonate_the_legacy_sft_producer(tmp_path, schema):
    runtime = _frozen(schema)
    _advance(runtime, _policy().requires_grad_(False), [8, 3, 2])
    source = {"target_snapshot_sha256": "a" * 64}
    path = tmp_path / "draft"
    with pytest.raises(ValueError, match="draft_only"):
        save_sft_draft(path, runtime, source=source, step=1)
    supervised = SimpleNamespace(draft=runtime, receipt=runtime.receipt)
    with pytest.raises(ValueError, match="draft_only"):
        save_sft_draft_for_hf(path, supervised, hf_path=tmp_path / "hf", step=1)
    with pytest.raises(ValueError, match="draft_only"):
        restore_sft_draft(path, _frozen(schema), source=source, manifest_sha256="b" * 64)
    assert not path.exists()
