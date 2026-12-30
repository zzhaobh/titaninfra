import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from titaninfra.config import MTPConfig
from titaninfra.rl.services.inkling2_mtp import (
    MINI_CONFIG_SHA256,
    MINI_DRAFT_SHA256,
    Inkling2DSparkDecoder,
    OnlineDraft,
)

_CPU = torch.device("cpu")


class _MiniDecoder(nn.Module):
    block_size = 3
    hidden = 2

    def __init__(self):
        super().__init__()
        # Consume the policy's ambient RNG during construction, then model a
        # fixed factory asset by overwriting every randomly initialized weight.
        self.projection = nn.Linear(2, 2)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor([[0.125, 0.25], [-0.5, 0.75]]))
            self.projection.bias.fill_(0.25)

    def forward(self, batch, *, embed_weight, embed_norm_weight, lm_head_weight):
        features = batch.context_taps[:, -1].mean(dim=1)
        features = (features + embed_weight[batch.anchor_ids]) * embed_norm_weight
        scores = self.projection(features) @ lm_head_weight.T
        return scores[:, None].expand(-1, self.block_size - 1, -1)


@pytest.fixture
def mini_decoder(monkeypatch, tmp_path):
    def from_raw(path, *, expected_sha256, expected_config_sha256, device):
        assert path == tmp_path
        assert device == _CPU
        assert expected_sha256 == MINI_DRAFT_SHA256
        assert expected_config_sha256 == MINI_CONFIG_SHA256
        return _MiniDecoder()

    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(from_raw))


@pytest.fixture
def make_draft(mini_decoder, tmp_path):
    def make(*, probe_loss=False, optimizer=None, **config):
        draft = OnlineDraft(
            MTPConfig(raw_model_path=str(tmp_path), **config), optimizer=optimizer, probe_loss=probe_loss
        )
        draft.initialize(_CPU)
        return draft

    return make


def _policy():
    return SimpleNamespace(
        tok_embeddings=SimpleNamespace(weight=nn.Parameter(torch.eye(2))),
        embed_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(2))),
        lm_head=SimpleNamespace(weight=nn.Parameter(torch.eye(2))),
    )


def _draft_inputs(eligible=True):
    labels = torch.tensor([0, 1, 0, 1, -100])
    positions = torch.tensor([0, 1, 2, 0, 0])
    padding = torch.tensor([False, False, False, False, True])
    mask = torch.tensor([eligible, eligible, eligible, True, False])
    batch = SimpleNamespace(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        loss_mask=mask,
        generator_logprobs=torch.full((5,), -0.5),
    )
    taps = [
        SimpleNamespace(
            positions=positions.clone(),
            padding_mask=padding.clone(),
            features=torch.arange(40, dtype=torch.float32).reshape(5, 4, 2) / 40,
        )
    ]
    return batch, taps


def _update(draft, policy, *, expected_version, eligible=True):
    batch, taps = _draft_inputs(eligible)
    metrics = draft.update(policy, [[batch]], taps, expected_version)
    assert not taps
    return metrics


def _assert_equal_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal_state(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_equal_state(actual_item, expected_item)
    else:
        assert actual == expected


def _check_draft_inventory(keys, family, prefix="inkling2_mtp."):
    from titaninfra.speculative.checkpoint import validate_draft_keys

    assert validate_draft_keys(keys, prefix) == family
    with pytest.raises(ValueError, match="RNG"):
        validate_draft_keys(keys, prefix, preload=True)
    cpu = {prefix + "rng.cpu", prefix + "rng_world_size"}
    for rng in (cpu, cpu | {prefix + "rng.cuda"}):
        full = set(keys) | rng
        assert validate_draft_keys(full, prefix, preload=True) == family
        with pytest.raises(ValueError):
            validate_draft_keys(full, prefix)
        for required in cpu:
            with pytest.raises(ValueError, match="RNG"):
                validate_draft_keys(full - {required}, prefix, preload=True)
    other = "dist_muon.state.foo.momentum_buffer" if family == "AdamW" else "adamw.state.0.step"
    with pytest.raises(ValueError, match="mixed"):
        validate_draft_keys(set(keys) | {prefix + other}, prefix)


def test_committed_draft_dcp_restores_adamw_and_exact_next_step(make_draft, tmp_path):
    from tests.test_mtp_matrix import _config
    from titaninfra.speculative.binding import bind_draft_optimizer

    continuous = make_draft(lr=0.02)
    policy = _policy()

    first = _update(continuous, policy, expected_version=0)
    assert first["mtp/updated"] == 1
    assert first["mtp/depth-1/count"] == 2
    assert first["mtp/depth-2/count"] == 1
    with pytest.raises(RuntimeError, match="committed"):
        continuous.state_dict()
    assert continuous.commit(1) == 1

    # A legitimate policy-only step can make the two version counters differ.
    assert _update(continuous, policy, expected_version=1, eligible=False)["mtp/updated"] == 0
    assert continuous.commit(2) == 1
    saved = deepcopy(continuous.state_dict())
    assert all(slot["step"].item() == 1 for slot in saved["adamw"]["state"].values())
    assert any(torch.count_nonzero(slot["exp_avg"]) for slot in saved["adamw"]["state"].values())

    checkpoint = tmp_path / "draft-dcp"
    dcp.save({"draft": continuous}, checkpoint_id=checkpoint)
    keys = dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata
    _check_draft_inventory(keys, "AdamW", "draft.")
    # The original policy could already use DistMuon. Its old decoder still
    # resumes the private AdamW slots under the original schema and recipe.
    assert saved.keys() == {"identity", "versions", "decoder", "adamw"}
    policy_recipe = _config()
    assert bind_draft_optimizer(continuous.config, policy_recipe).optimizer.name == "DistMuon"
    binding = bind_draft_optimizer(continuous.config, policy_recipe, saved=bytes(saved["identity"].tolist()).hex())
    assert binding.optimizer.name == "AdamW"
    resumed = make_draft(lr=0.02, optimizer=binding.optimizer)
    dcp.load({"draft": resumed}, checkpoint_id=checkpoint)

    assert resumed.receipt(2) == continuous.receipt(2)
    assert resumed.receipt(2)["draft_version"] == 1
    _assert_equal_state(resumed.state_dict(), saved)
    assert _update(resumed, policy, expected_version=2) == _update(continuous, policy, expected_version=2)
    assert resumed.commit(3) == continuous.commit(3) == 2
    _assert_equal_state(resumed.state_dict(), continuous.state_dict())


def test_logs_only_actor_keeps_draft_and_publication_across_empty_draw(mini_decoder, monkeypatch, tmp_path):
    from contextlib import nullcontext
    from dataclasses import asdict

    from tests.rl import test_trainer_service as service
    from tests.rl.test_monarch_actors import _call
    from tests.rl.test_renderer_effort_checkpoint import _make_mini_service, _recipe
    from titaninfra.models.inkling2_loop import draft_taps
    from titaninfra.rl.runtime.actors import TrainerActor
    from titaninfra.rl.services import trainer

    recipe = _recipe(tmp_path, effort=0.0)
    config = recipe.model_copy(
        update={
            "train": recipe.train.model_copy(update={"logging": {"save_weights": False}}),
            "mtp": MTPConfig(raw_model_path=str(tmp_path)),
        }
    )
    fakes = _make_mini_service(monkeypatch, tmp_path, config=config)
    monkeypatch.setattr(trainer, "_get_local_device", lambda: _CPU)
    monkeypatch.setattr(trainer, "_expected_hf_keys", lambda path: ("lm_head.weight",))
    actor = TrainerActor(fakes.service)
    run = service._run
    run(_call(actor, "initialize"))
    draft = fakes.engine.extra_states["inkling2_mtp"]

    # Supply the tiny policy projections and aligned hidden features. The
    # service owns the real draft AdamW update, commit and barrier receipt.
    vars(fakes.engine.model_parts[0]).update(vars(_policy()))
    taps = []
    monkeypatch.setattr(draft_taps, "capture_draft_taps", lambda model: nullcontext(taps))
    forward = fakes.engine.forward_backward

    def forward_backward(**kwargs):
        for group in kwargs["microbatch_groups"]:
            for microbatch in group:
                batch, features = _draft_inputs()
                vars(microbatch).update(vars(batch))
                taps.extend(features)
        return forward(**kwargs)

    monkeypatch.setattr(fakes.engine, "forward_backward", forward_backward)
    groups = [service._trainable_group(f"g{i}", rewards=(1.0, 0.0, 0.0, 1.0)) for i in range(2)]
    result = run(_call(actor, "train_with_metrics", groups, expected_version=0))
    assert result.policy_version == result.metrics["mtp/updated"] == result.metrics["mtp/version"] == 1
    snapshot = deepcopy(draft.state_dict())
    assert all(slot["step"].item() == 1 for slot in snapshot["adamw"]["state"].values())
    assert any(torch.count_nonzero(slot["exp_avg"]) for slot in snapshot["adamw"]["state"].values())
    receipt = run(_call(actor, "publish_weights", 1))
    assert fakes.transfer.send_calls == 1
    verification = service._bound_publication()["weight_verification"]
    state = service._barrier_state(1, len(groups), 1)
    state["totals"]["accepted"] = sum(len(group.rollouts) for group in groups)
    issued = dict(state, weight_receipt=asdict(receipt), weight_verification=verification)
    assert run(_call(actor, "save_checkpoint", issued, optimizer_updated=True)) is False
    committed = run(_call(actor, "resume_state"))
    assert committed["inkling2_mtp"] == draft.receipt(1)
    assert committed["weight_receipt"] == asdict(receipt)
    assert committed["weight_verification"] == verification

    path = service._sidecar_path(fakes.ckpt_root, 1)
    assert not path.parent.exists()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"read-only sentinel")
    empty = service._empty_barrier_after(state, config.algorithm)
    changed = dict(empty, weight_verification=dict(verification, changed_keys=("other",)))
    with pytest.raises(trainer.TrainerStateError, match="publication weight_verification"):
        run(_call(actor, "save_checkpoint", changed, optimizer_updated=False))
    assert run(_call(actor, "resume_state")) == committed
    assert run(_call(actor, "save_checkpoint", empty, optimizer_updated=False)) is False
    assert run(_call(actor, "resume_state")) == service._empty_barrier_after(committed, config.algorithm)
    _assert_equal_state(draft.state_dict(), snapshot)
    assert not any(call[0] == "save_checkpoint" for call in fakes.engine.calls)
    assert list(path.parent.iterdir()) == [path] and path.read_bytes() == b"read-only sentinel"


def test_initializing_factory_drafter_preserves_cpu_rng(make_draft):
    before = torch.get_rng_state().clone()

    make_draft()

    assert torch.equal(torch.get_rng_state(), before)


def test_rejects_different_recipe(make_draft):
    source = make_draft(lr=0.02)
    destination = make_draft(lr=0.01)

    with pytest.raises(ValueError, match="recipe"):
        destination.load_state_dict(source.state_dict())


@pytest.mark.parametrize("versions", [[0, 1], [-1, 0], [1, -1]])
def test_rejects_invalid_version_pair(make_draft, versions):
    draft = make_draft()
    invalid = draft.state_dict()
    invalid["versions"] = torch.tensor(versions, dtype=torch.int64)

    with pytest.raises(ValueError, match="versions"):
        draft.load_state_dict(invalid)


@pytest.mark.parametrize("corruption", ["lr", "step", "shape"])
def test_rejects_invalid_adamw_without_exposing_partial_restore(make_draft, corruption):
    source = make_draft(lr=0.02)
    _update(source, _policy(), expected_version=0)
    source.commit(1)
    invalid = deepcopy(source.state_dict())
    if corruption == "lr":
        invalid["adamw"]["param_groups"][0]["lr"] = 0.99
    else:
        slot = next(iter(invalid["adamw"]["state"].values()))
        if corruption == "step":
            slot["step"].fill_(0)
        else:
            slot["exp_avg"] = torch.zeros(3)

    destination = make_draft(lr=0.02)
    previous = deepcopy(destination.state_dict())
    with pytest.raises(ValueError, match="optimizer"):
        destination.load_state_dict(invalid)

    # Prevalidation may preserve the old instance. A failed partial restore
    # must make it unavailable for checkpointing or another update.
    try:
        retained = destination.state_dict()
    except RuntimeError:
        with pytest.raises(RuntimeError):
            destination.receipt(0)
    else:
        _assert_equal_state(retained, previous)


def test_failed_draft_update_cannot_commit_or_save(make_draft):
    draft = make_draft()
    with pytest.raises(ValueError):
        draft.update(_policy(), [[object()]], [], expected_version=0)
    with pytest.raises(RuntimeError):
        draft.commit(1)
    with pytest.raises(RuntimeError):
        draft.state_dict()


def test_draft_adamw_options_reach_optimizer_metrics_and_checkpoint(make_draft):
    from titaninfra.rl.inkling2_draft import draft_recipe_sha256

    baseline = make_draft()
    # Preserve published factory and online receipts from before explicit AdamW tuning.
    assert draft_recipe_sha256(baseline.config) == "2bdebbec399be4159ee18296013b841bae397c49c8fe71b054f4a68293903c0d"
    options = dict(lr=3e-5, beta1=0.85, beta2=0.95, eps=1e-7, weight_decay=0.033)
    draft = make_draft(**options, max_grad_norm=1e-6)
    assert draft.identity != baseline.identity
    metrics = _update(draft, _policy(), expected_version=0)
    draft.commit(1)
    for key, value in options.items():
        assert metrics[f"mtp/optimizer/{key}"] == value
    assert metrics["mtp/grad_norm"] > metrics["mtp/max_grad_norm"] == 1e-6
    assert 0 < metrics["mtp/clip_coefficient"] < 1
    state = draft.state_dict()
    assert state["adamw"]["param_groups"][0]["betas"] == (0.85, 0.95)
    resumed = make_draft(**options, max_grad_norm=1e-6)
    resumed.load_state_dict(state)
    _assert_equal_state(resumed.state_dict(), state)
    with pytest.raises(ValueError, match="recipe"):
        baseline.load_state_dict(state)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("betas", (0.9, 0.95)),
        ("eps", 1e-6),
        ("weight_decay", 0.1),
        ("fused", True),
        ("foreach", True),
        ("maximize", True),
        ("params", [1, 0]),
    ],
)
def test_reject_changed_draft_optimizer_options_before_adamw_may_coerce_them(make_draft, field, value):
    invalid = deepcopy(make_draft().state_dict())
    invalid["adamw"]["param_groups"][0][field] = value
    with pytest.raises(ValueError, match="optimizer"):
        make_draft().load_state_dict(invalid)


@pytest.mark.parametrize("audit", [False, True])
def test_fresh_warm_start_then_dcp_owns_the_next_update(make_draft, tmp_path, monkeypatch, audit):
    from titaninfra.rl import inkling2_draft_export as export
    from titaninfra.rl.inkling2_sft_draft_artifact import WARM_START_READBACK_NAME, save_sft_draft

    source = make_draft(lr=0.02)
    # An offline AdamW step does not commit a policy or draft version.
    source.decoder.projection(torch.ones(1, 2)).sum().backward()
    source.optimizer.step()
    folder = tmp_path / "sft"
    evidence = {
        "target_snapshot_sha256": "a" * 64,
        "target_rank_state_sha256": {str(i): "b" * 64 for i in range(8)},
        "rollouts_sha256": "c" * 64,
        "verified_sft_record_sha256": "d" * 64,
        "request_id": "v0-grain",
    }
    pin = save_sft_draft(folder, source, source=evidence, step=1)["manifest_sha256"]
    monkeypatch.setattr(export, "hash_target_snapshot", lambda path: "a" * 64)
    loader = SimpleNamespace(initial_load_in_hf=True, initial_load_model_only=True, initial_load_path=str(tmp_path))
    engine = SimpleNamespace(num_completed_steps=0, checkpointer=loader)
    worker = tmp_path / "trainer-worker"
    worker.mkdir()
    output = SimpleNamespace(
        directory=worker,
        identity=SimpleNamespace(run_id="test-run", attempt=1, config_digest="e" * 64),
        state={"role": "trainer", "rank": 0},
    )
    args = dict(
        loaded=True,
        hf_path=tmp_path,
        checkpoint_step=0,
        restored_state=None,
        resume_from=None,
        monitoring_output=output,
    )
    fresh = make_draft(warm_start_path=str(folder), warm_start_manifest_sha256=pin, probe_loss=audit)
    for invalid in ({"loaded": False}, {"restored_state": {}}, {"checkpoint_step": 1}, {"resume_from": "elsewhere"}):
        with pytest.raises(ValueError, match="fresh HF policy"):
            fresh.maybe_warm_start(engine, **(args | invalid))
    fresh.maybe_warm_start(engine, **args)
    _assert_equal_state(fresh.decoder.state_dict(), source.decoder.state_dict())
    assert fresh.sft_warm_start_receipt["manifest_sha256"] == pin
    readback_path = worker / WARM_START_READBACK_NAME
    if audit:
        witness = json.loads(readback_path.read_bytes())
        assert witness["manifest_sha256"] == pin and witness["rank"] == 0
        assert witness["optimizer_step"] == witness["policy_version"] == witness["draft_version"] == 0
        assert len(witness["decoder"]) == 2 and len(witness["optimizer"]) == 6
        assert witness["run_id"] == "test-run" and witness["config_digest"] == "e" * 64
    else:
        assert fresh.sft_warm_start_readback is None and not readback_path.exists()
    assert fresh.policy_version == fresh.version == 0
    assert all(slot["step"].item() == 0 for slot in fresh.optimizer.state.values())
    _update(fresh, _policy(), expected_version=0)
    assert fresh.commit(1) == 1
    checkpoint = tmp_path / "rl-1"
    dcp.save({"draft": fresh}, checkpoint_id=checkpoint, no_dist=True)
    resumed = make_draft(warm_start_path="/no-longer-mounted", warm_start_manifest_sha256=pin, probe_loss=audit)
    dcp.load({"draft": resumed}, checkpoint_id=checkpoint, no_dist=True)
    engine.num_completed_steps = 1
    resumed.maybe_warm_start(engine, **(args | {"checkpoint_step": 1, "restored_state": {}}))
    assert resumed.sft_warm_start_receipt is None and resumed.sft_warm_start_readback is None
    if audit:
        assert json.loads(readback_path.read_bytes()) == witness
    _assert_equal_state(resumed.state_dict(), fresh.state_dict())
    assert _update(resumed, _policy(), expected_version=1) == _update(fresh, _policy(), expected_version=1)
    assert resumed.commit(2) == fresh.commit(2) == 2
    _assert_equal_state(resumed.state_dict(), fresh.state_dict())


def test_strict_mtp_digests_bind_each_input_and_effective_loop_visit():
    from titaninfra.rl.services.inkling2_mtp import DRAFT_FORWARD_KEYS, _forward_digests

    batch = SimpleNamespace(
        input=torch.arange(5),
        labels=torch.arange(1, 6),
        positions=torch.arange(5),
        padding_mask=torch.zeros(5, dtype=torch.bool),
        loss_mask=torch.ones(5, dtype=torch.bool),
        advantages=torch.ones(5),
        generator_logprobs=torch.full((5,), -0.25),
    )
    tap = SimpleNamespace(features=torch.arange(40, dtype=torch.bfloat16).reshape(5, 4, 2))
    original = _forward_digests([batch], [tap])
    assert tuple(original) == DRAFT_FORWARD_KEYS
    assert all(len(value) == 64 for value in original.values())
    assert original == _forward_digests([deepcopy(batch)], [deepcopy(tap)])
    batch.advantages[2] = -1
    tap.features[0, 1, 1] *= -1
    actual = _forward_digests([batch], [tap])
    assert [key for key in original if original[key] != actual[key]] == [
        "mtp/input/advantages_sha256",
        "mtp/tap/23_sha256",
    ]
    # The same bytes on either side of a microbatch split are a different layout.
    parts = [SimpleNamespace(**{name: t[i:j] for name, t in vars(batch).items()}) for i, j in ((0, 1), (1, 5))]
    split = _forward_digests(parts, [SimpleNamespace(features=t) for t in tap.features.split([1, 4])])
    assert all(actual[key] != split[key] for key in actual)


@pytest.fixture
def private_draft(tmp_path, monkeypatch):
    """Use the real three-layer draft, including lookup and fusion parameters."""
    from tests.test_mtp_matrix import _config, _decoder
    from titaninfra.config.mtp import resolve_mtp_optimizer

    def from_raw(path, *, expected_sha256, expected_config_sha256, device):
        assert path == tmp_path and device == _CPU
        assert (expected_sha256, expected_config_sha256) == (MINI_DRAFT_SHA256, MINI_CONFIG_SHA256)
        return _decoder()

    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(from_raw))

    def make(*, legacy=False, lr=0.002, main=None, **settings):
        mtp = MTPConfig(raw_model_path=str(tmp_path), lr=lr, anchor_chunk_size=2, **settings)
        policy = _config() if main is None else main
        private = resolve_mtp_optimizer(mtp, None if legacy else policy)
        result = OnlineDraft(mtp, optimizer=private)
        result.initialize(_CPU)
        return result

    return make


def _matrix_update(draft, *, eligible=True):
    decoder = draft.decoder
    width = decoder.hidden
    generator = torch.Generator().manual_seed(1729 + draft.policy_version)

    def projection():
        values = torch.randn((decoder.vocab_size, width), generator=generator) / width**0.5
        return SimpleNamespace(weight=nn.Parameter(values))

    target = SimpleNamespace(
        tok_embeddings=projection(),
        embed_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(width))),
        lm_head=projection(),
    )
    batch, taps = _draft_inputs(eligible=eligible)
    taps[0].features = torch.randn((5, 4, width), generator=generator)
    metrics = draft.update(target, [[batch]], taps, expected_version=draft.policy_version)
    assert not taps
    return metrics


def test_dist_muon_dcp_restores_ordered_groups_momentum_and_exact_next_update(private_draft, tmp_path):
    from tests.test_mtp_matrix import _config
    from titaninfra.speculative.checkpoint import validate_draft_keys

    live = private_draft()
    first = _matrix_update(live)
    assert first["mtp/updated"] == 1
    with pytest.raises(RuntimeError, match="committed"):
        live.state_dict()
    with pytest.raises(RuntimeError, match="exactly one policy"):
        live.commit(2)
    assert live.commit(1) == 1
    first_state = deepcopy(live.state_dict())
    assert _matrix_update(live, eligible=False)["mtp/updated"] == 0
    assert live.commit(2) == 1
    saved = deepcopy(live.state_dict())
    assert saved.keys() == {"decoder", "dist_muon", "identity", "versions", "optimizer_contract"}
    _assert_equal_state(saved, first_state | {"versions": torch.tensor([2, 1])})
    meta = json.loads(saved["optimizer_contract"])
    assert (meta["schema_version"], meta["family"], meta["optimizer_step"]) == (2, "DistMuon", 1)
    assert meta["recipe_sha256"] == live.identity
    matrix, auxiliary = meta["groups"]
    assert (matrix["kind"], auxiliary["kind"]) == ("muon", "adamw")
    assert matrix["lr"] == auxiliary["lr"] == live.config.lr
    assert first["mtp/optimizer/muon/base_lr"] == first["mtp/optimizer/adamw/lr"] == live.config.lr
    params = dict(live.decoder.named_parameters())
    assert sorted(matrix["names"] + auxiliary["names"]) == sorted(params)
    assert "markov_head.markov_w1.weight" in auxiliary["names"]
    assert "fuse_weight" in auxiliary["names"]
    assert "layers.0.self_attn.q_proj.weight" in matrix["names"]
    flat = saved["dist_muon"]
    for name, rate in zip(matrix["names"], matrix["effective_lr"], strict=True):
        assert rate == matrix["lr"] * (0.2 * max(params[name].shape) ** 0.5)
        assert flat[f"state.{name}.momentum_buffer"].shape == params[name].shape
    for name, rate in zip(auxiliary["names"], auxiliary["effective_lr"], strict=True):
        assert rate == auxiliary["lr"]
        assert flat[f"state.{name}.step"].item() == 1
        for key in ("exp_avg", "exp_avg_sq"):
            assert flat[f"state.{name}.{key}"].shape == params[name].shape
    for suffix in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
        assert any(torch.count_nonzero(v) for k, v in flat.items() if k.endswith("." + suffix))

    path = tmp_path / "matrix-dcp"
    dcp.save({"inkling2_mtp": live}, checkpoint_id=path)
    keys = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    _check_draft_inventory(keys, "DistMuon")
    for suffix in (".optimizer_contract", ".momentum_buffer", ".exp_avg_sq", ".lr"):
        missing = next(name for name in keys if name.endswith(suffix))
        with pytest.raises(ValueError):
            validate_draft_keys(set(keys) - {missing})
    changed_main = _config().model_copy(update={"lr": 0.0001, "muon_lr": 0.0004})
    resumed = private_draft(main=changed_main)
    dcp.load({"inkling2_mtp": resumed}, checkpoint_id=path)
    assert resumed.receipt(2) == live.receipt(2)
    _assert_equal_state(resumed.state_dict(), saved)
    assert _matrix_update(resumed) == _matrix_update(live)
    assert resumed.commit(3) == live.commit(3) == 2
    _assert_equal_state(resumed.state_dict(), live.state_dict())


@pytest.mark.parametrize(
    "fault", ["family", "names", "effective_lr", "lr", "step", "version", "momentum", "nan", "negative", "second"]
)
def test_matrix_optimizer_corruption_prevents_commit_restore_and_save(private_draft, fault):
    runtime = private_draft()
    state = deepcopy(runtime.state_dict())
    contract = json.loads(state["optimizer_contract"])
    matrix, auxiliary = contract["groups"]
    m = matrix["names"][0]
    a = auxiliary["names"][0]
    flat = state["dist_muon"]
    if fault in ("family", "names", "effective_lr"):
        if fault == "family":
            contract["family"] = "AdamW"
        elif fault == "names":
            matrix["names"].reverse()
        else:
            matrix["effective_lr"][0] *= 2
        state["optimizer_contract"] = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    elif fault == "lr":
        # The native container supports a main scheduler. Draft rates are independent and fixed.
        for name in matrix["names"]:
            flat[f"param_groups.{name}.lr"] *= 2
    elif fault == "step":
        flat[f"state.{a}.step"].fill_(1)
    elif fault == "version":
        state["versions"].fill_(1)
    elif fault == "momentum":
        flat.pop(f"state.{m}.momentum_buffer")
    elif fault == "nan":
        flat[f"state.{m}.momentum_buffer"].fill_(float("nan"))
    elif fault == "negative":
        flat[f"state.{a}.exp_avg_sq"].fill_(-1.0)
    else:
        flat[f"state.{a}.exp_avg_sq"] = torch.zeros(3)
    with pytest.raises(ValueError):
        runtime.load_state_dict(state)
    with pytest.raises(RuntimeError):
        runtime.commit(1)
    with pytest.raises(RuntimeError):
        runtime.state_dict()
    with pytest.raises(RuntimeError):
        runtime.load_state_dict(state)


def test_draft_optimizer_switch_requires_weight_transfer_not_exact_resume(private_draft, tmp_path):
    from titaninfra.speculative.checkpoint import save_sft_draft, warm_start_sft_draft

    adam, matrix = private_draft(legacy=True), private_draft()
    assert adam.identity != matrix.identity
    for source, target in ((adam, private_draft()), (matrix, private_draft(legacy=True))):
        with pytest.raises(ValueError, match="recipe"):
            target.load_state_dict(source.state_dict())
        with pytest.raises(RuntimeError):
            target.receipt(0)
    with pytest.raises(ValueError, match="recipe"):
        private_draft(lr=0.001).load_state_dict(matrix.state_dict())
    target_hash = "a" * 64
    evidence = {
        "target_snapshot_sha256": target_hash,
        "target_rank_state_sha256": {str(i): "b" * 64 for i in range(8)},
        "rollouts_sha256": "c" * 64,
        "verified_sft_record_sha256": "d" * 64,
        "request_id": "offline",
    }
    path = tmp_path / "sft"
    # Legacy standalone SFT draft artifacts have a private step and no policy commit.
    for param in adam.decoder.parameters():
        param.grad = torch.ones_like(param)
    adam.optimizer.step()
    saved = save_sft_draft(path, adam, source=evidence, step=1)
    warm_start_sft_draft(
        path, matrix, manifest_sha256=saved["manifest_sha256"], target_snapshot_sha256=target_hash, audit_readback=True
    )
    _assert_equal_state(matrix.decoder.state_dict(), adam.decoder.state_dict())
    assert matrix.version == matrix.policy_version == 0
    assert matrix.sft_warm_start_readback["family"] == "DistMuon"
    assert matrix.sft_warm_start_readback["optimizer_step"] == 0
    flat = matrix.state_dict()["dist_muon"]
    assert all(not torch.count_nonzero(v) for k, v in flat.items() if k.startswith("state."))
    assert _matrix_update(matrix)["mtp/updated"] == 1
    assert matrix.commit(1) == 1


@pytest.mark.parametrize("legacy", [False, True], ids=["DistMuon", "AdamW"])
def test_committed_sft_transfer_exports_only_weights_then_runs_fresh_rl(private_draft, tmp_path, monkeypatch, legacy):
    from safetensors.torch import load_file, save_file

    from titaninfra.speculative import checkpoint
    from titaninfra.rl.inkling2_draft_export import hash_target_snapshot

    hf = tmp_path / "hf"
    hf.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (hf / name).write_text("{}")
    (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "model.safetensors"}}))
    save_file({"weight": torch.eye(2)}, hf / "model.safetensors")
    source = {"target_snapshot_sha256": hash_target_snapshot(hf)}
    sft = private_draft(legacy=legacy)
    path = tmp_path / "sft"
    assert _matrix_update(sft)["mtp/updated"] == 1
    with pytest.raises(RuntimeError, match="committed"):
        checkpoint.save_sft_draft(path, sft, source=source, step=1)
    assert sft.commit(1) == 1
    assert _matrix_update(sft, eligible=False)["mtp/updated"] == 0
    assert sft.commit(2) == 1
    with pytest.raises(ValueError, match="target step"):
        checkpoint.save_sft_draft(path, sft, source=source, step=1)
    assert not path.exists()

    def forbidden(*args, **kwargs):
        pytest.fail("decoder export must not inspect optimizer slots or build DCP")

    with monkeypatch.context() as patch:
        patch.setattr(sft, "state_dict", forbidden)
        patch.setattr(sft.optimizer, "state_dict", forbidden)
        patch.setattr(checkpoint, "_matrix_slots", forbidden)
        patch.setattr(dcp, "save", forbidden)
        saved = checkpoint.save_sft_draft(path, sft, source=source, step=2)
    assert {f.name for f in path.iterdir()} == {"manifest.json", "decoder.safetensors"}
    assert saved["schema_version"] == 2 and saved["artifact"] == "decoder_only"
    assert (saved["policy_version"], saved["draft_version"]) == (2, 1)
    assert saved["recipe_sha256"] == sft.identity
    assert saved["source"] == source
    assert "adamw_param_groups" not in saved and "optimizer_step" not in saved
    weights = load_file(path / "decoder.safetensors")
    assert weights.keys() == saved["tensors"].keys()
    assert all(v.dtype == torch.float32 for v in weights.values())
    _assert_equal_state(weights, {f"decoder.{name}": tensor for name, tensor in sft.decoder.state_dict().items()})
    pin = saved["manifest_sha256"]
    with pytest.raises(ValueError, match="inventory"):
        checkpoint.restore_sft_draft(path, private_draft(legacy=True), source=source, manifest_sha256=pin)

    # The target is authenticated by the RL service's fresh HF binding.
    # A different destination recipe must retain its own pristine slots.
    loader = SimpleNamespace(initial_load_in_hf=True, initial_load_model_only=True, initial_load_path=str(hf))
    engine = SimpleNamespace(num_completed_steps=0, checkpointer=loader)
    for adamw in (False, True):
        rl = private_draft(legacy=adamw, lr=0.0003, warm_start_path=str(path), warm_start_manifest_sha256=pin)
        before = deepcopy(rl.state_dict())
        with monkeypatch.context() as patch:
            patch.setattr(rl.optimizer, "load_state_dict", forbidden)
            rl.maybe_warm_start(
                engine, loaded=True, hf_path=hf, checkpoint_step=0, restored_state=None, resume_from=None
            )
        assert rl.sft_warm_start_receipt == saved
        _assert_equal_state(rl.state_dict(), before | {"decoder": sft.decoder.state_dict()})
        assert _matrix_update(rl)["mtp/updated"] == 1
        assert rl.commit(1) == 1


def test_no_supervised_draft_update_cannot_be_exported_as_trained(private_draft, tmp_path):
    from titaninfra.speculative.checkpoint import save_sft_draft

    sft = private_draft()
    assert _matrix_update(sft, eligible=False)["mtp/updated"] == 0
    assert sft.commit(1) == 0
    path = tmp_path / "empty"
    with pytest.raises(ValueError, match="positive draft"):
        save_sft_draft(path, sft, source={"target_snapshot_sha256": "a" * 64}, step=1)
    assert not path.exists()
