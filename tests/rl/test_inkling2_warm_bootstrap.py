import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from titaninfra.rl.backends.vllm.inkling2_draft_update import _inventory_sha256, _request, run_online_draft_update
from titaninfra.rl.inkling2_draft_publication import (
    MINI_DRAFT_SHA256,
    WARM_BOOTSTRAP_ENV,
    DraftBinding,
    warm_target_pair_sha256,
)

_BORN_WEIGHTS = {"weight": "8" * 64}
_BORN_INVENTORY = _inventory_sha256(_BORN_WEIGHTS)


@pytest.fixture
def pair(tmp_path):
    model_sha256 = "1" * 64
    binding = DraftBinding(
        tmp_path, model_sha256, "2" * 64, "3" * 64, warm_target_pair_sha256(model_sha256, _BORN_INVENTORY)
    )
    export = {
        "basename": "policy-0-draft-0",
        "draft_receipt": {
            "policy_version": 0,
            "draft_version": 0,
            "asset_sha256": MINI_DRAFT_SHA256,
            "recipe_sha256": binding.recipe_sha256,
        },
        "manifest_sha256": "4" * 64,
        "model_sha256": binding.model_sha256,
    }
    return binding, export


def test_version_zero_requires_explicit_bootstrap_and_pin(pair, monkeypatch):
    binding, export = pair
    target = _BORN_INVENTORY
    with pytest.raises(ValueError, match="committed policy"):
        binding.request(export, 0, target)
    off = DraftBinding(binding.root, binding.model_sha256, binding.recipe_sha256)
    with pytest.raises(ValueError, match="committed policy"):
        off.request(export, 0, target, bootstrap=True)

    request = binding.request(export, 0, target, bootstrap=True)
    assert _request(request, bootstrap=True) == request
    with pytest.raises(ValueError, match="request fields"):
        _request(request)
    without_pin = {key: value for key, value in request.items() if key != "warm_start_manifest_sha256"}
    with pytest.raises(ValueError, match="versions"):
        _request(without_pin)
    monkeypatch.setenv(WARM_BOOTSTRAP_ENV, "6" * 64)
    with pytest.raises(ValueError, match="not enabled"):
        run_online_draft_update(SimpleNamespace(), json.dumps(request), install=True, bootstrap=True)


def _bootstrap_rows(pair, count):
    binding, export = pair
    request = binding.request(export, 0, _BORN_INVENTORY, bootstrap=True)
    return [
        {
            **request,
            "worker": {"host": "h20", "pid": 100 + index, "gpu_uuid": f"gpu-{index}"},
            "weight_version": "default",
            "verified_tensors": 54,
            "resident_draft_sha256": "6" * 64,
            "draft_sha256": "7" * 64,
            "installed_weights": True,
        }
        for index in range(count)
    ]


def test_bootstrap_waits_for_all_distinct_replicas(pair):
    binding, export = pair
    rows = _bootstrap_rows(pair, 8)
    binding.validate_bootstrap(export, rows, 8)
    with pytest.raises(ValueError, match="missing"):
        binding.validate_bootstrap(export, rows[:-1], 8)
    with pytest.raises(ValueError, match="duplicate"):
        binding.validate_bootstrap(export, [*rows[:-1], rows[0]], 8)
    for key, value in {
        "weight_version": "0",
        "target_inventory_sha256": "8" * 64,
        "warm_start_manifest_sha256": "8" * 64,
        "resident_draft_sha256": "8" * 64,
        "verified_tensors": 53,
        "installed_weights": False,
    }.items():
        stale = deepcopy(rows)
        stale[-1][key] = value
        with pytest.raises(ValueError, match="stale"):
            binding.validate_bootstrap(export, stale, 8)


@pytest.mark.parametrize("mismatch", ["converted_model", "born_inventory"])
def test_consistent_replica_acknowledgements_cannot_replace_calibration(pair, mismatch):
    binding, export = pair
    request = binding.request(export, 0, _BORN_INVENTORY, bootstrap=True)
    inventory = _BORN_INVENTORY
    if mismatch == "converted_model":
        wrong_model = "9" * 64
        binding = replace(binding, model_sha256=wrong_model)
        export = {**export, "model_sha256": wrong_model}
        request["model_sha256"] = wrong_model
    else:
        inventory = "9" * 64
        request["target_inventory_sha256"] = inventory
    rows = [
        {
            **request,
            "worker": {"host": "h20", "pid": 100 + index, "gpu_uuid": f"gpu-{index}"},
            "weight_version": "default",
            "verified_tensors": 54,
            "resident_draft_sha256": "6" * 64,
            "draft_sha256": "7" * 64,
            "installed_weights": True,
        }
        for index in range(8)
    ]
    with pytest.raises(ValueError, match="independently calibrated target pair"):
        binding.request(export, 0, inventory, bootstrap=True)
    with pytest.raises(ValueError, match="independently calibrated target pair"):
        binding.validate_bootstrap(export, rows, 8)


@pytest.mark.parametrize("online, version", [(True, 3), (True, 0), (False, 3)])
def test_start_calls_only_hold_online_recovery(pair, online, version):
    from titaninfra.rl.runtime.monarch import _start_generator_actors

    calls = []

    async def start(**kwargs):
        calls.append(kwargs)

    binding = replace(pair[0], warm_manifest_sha256=None, warm_target_pair_sha256=None)
    actor = SimpleNamespace(start=SimpleNamespace(call=start, call_one=start))
    asyncio.run(_start_generator_actors([actor], version, binding if online else None))
    assert calls == ([{"admission_version": version}] if online and version else [{}])


@pytest.mark.parametrize("outcome", ["ok", "mismatch", "cancel"])
def test_warm_start_pool_holds_fast_actor_until_all_receipts_match(pair, monkeypatch, outcome):
    from titaninfra.rl.runtime.monarch import _start_generator_actors

    original, export = pair
    binding = replace(original, root=original.root / "drafts")
    monkeypatch.setattr(DraftBinding, "bootstrap_export", lambda self: export)
    rows = _bootstrap_rows(pair, 2)
    if outcome == "mismatch":
        rows[1]["resident_draft_sha256"] = "a" * 64
    acknowledgement = original.root / "warm-start-v0.json"

    async def run():
        fast, release = asyncio.Event(), asyncio.Event()
        activated = []

        def actor(index):
            async def start(*, bootstrap_draft):
                assert bootstrap_draft == export
                if index:
                    await release.wait()
                else:
                    fast.set()
                return rows[index]

            async def activate(*args):
                assert json.loads(acknowledgement.read_text())["replicas"] == rows
                assert args == (0, _BORN_INVENTORY, "6" * 64)
                activated.append(index)
                return 0.0

            return SimpleNamespace(
                start=SimpleNamespace(call_one=start), activate_pair=SimpleNamespace(call_one=activate)
            )

        task = asyncio.create_task(_start_generator_actors([actor(0), actor(1)], 0, binding))
        await asyncio.wait_for(fast.wait(), 3)
        assert not activated and not acknowledgement.exists()
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            if outcome == "mismatch":
                with pytest.raises(ValueError, match="mismatched"):
                    await task
            else:
                await task
        assert sorted(activated) == ([0, 1] if outcome == "ok" else [])
        assert acknowledgement.exists() is (outcome == "ok")

    asyncio.run(run())


def test_calibration_has_a_stable_canonical_digest():
    assert warm_target_pair_sha256("1" * 64, "2" * 64) == (
        "6f976915be560bafadc303fb28e4f79392f91f00a701c11651bf56b03590e0c6"
    )


def test_calibration_applies_only_to_v0_bootstrap(pair):
    binding, export = pair
    target = "9" * 64
    later = dict(export, basename="policy-1-draft-0", draft_receipt=dict(export["draft_receipt"], policy_version=1))
    assert binding.request(later, 1, target) == {**later, "target_inventory_sha256": target}
    with pytest.raises(ValueError, match="calibrated target pair"):
        replace(binding, warm_target_pair_sha256=None)
    with pytest.raises(ValueError, match="SHA-256"):
        warm_target_pair_sha256(binding.model_sha256, "not a digest")


@pytest.mark.parametrize("failure", [None, "install", "target"])
@pytest.mark.parametrize("joint", [False, True])
def test_generator_binds_draft_under_pause_before_start(pair, failure, joint):
    from titaninfra.rl.services.generator import GeneratorService, GeneratorStateError

    binding, export = pair
    events = []

    class WeightClient:
        async def current_version(self):
            events.append("label")
            return "default"

        async def checksum(self):
            events.append("checksum")
            return {"weight": "9" * 64} if failure == "target" else _BORN_WEIGHTS

        async def pause(self, mode, *, clear_cache):
            assert (mode, clear_cache) == ("wait", True)
            events.append("pause")

        async def resume(self):
            events.append("resume")

    service = object.__new__(GeneratorService)
    service._closed = service._quarantined = service._started = service._paused = False
    service._dspark_source = {"factory": True}
    service._draft_binding = binding
    service._draft_request = None
    service._weight_client = WeightClient()
    service._config = SimpleNamespace(inkling2_joint_verification=joint, inkling2_single_decode_split=False)

    async def verify_factory(label):
        assert label == "default"
        events.append("factory")

    async def install(request, *, install, joint=False):
        assert joint is service._config.inkling2_joint_verification
        assert install and service._paused and not service._started
        assert request["warm_start_manifest_sha256"] == binding.warm_manifest_sha256
        events.append("install")
        if failure == "install":
            raise ValueError("installed draft differs from the artifact")
        result = {**request, "resident_draft_sha256": "7" * 64, "installed_weights": True, "verified_tensors": 54}
        if joint:
            assert "target_inventory_sha256" not in request
            inventory = {"weight": "9" * 64} if failure == "target" else _BORN_WEIGHTS
            result.update(target_checksums=inventory, target_inventory_sha256=_inventory_sha256(inventory))
        return result

    service._verify_factory_dspark = verify_factory
    service._check_online_draft = install
    if failure is not None:
        match = "independently calibrated target pair" if failure == "target" else "differs"
        with pytest.raises(ValueError, match=match):
            asyncio.run(service.start(bootstrap_draft=export))
        assert service._quarantined and not service._started
        expected = ["label", *([] if joint else ["checksum"]), "factory"]
        if failure == "install" or joint:
            expected += ["pause", "install"]
        assert events == expected
    else:
        receipt = asyncio.run(service.start(bootstrap_draft=export))
        assert service._started and service._version == 0 and service._paused
        assert service._draft_request["manifest_sha256"] == export["manifest_sha256"]
        assert receipt["weight_version"] == "default"
        assert service._committed_checksums == _BORN_WEIGHTS
        assert "target_checksums" not in receipt
        assert events == ["label", *([] if joint else ["checksum"]), "factory", "pause", "install", "label"]
        with pytest.raises(GeneratorStateError, match="pending pool verification"):
            asyncio.run(service.resume())
        assert "resume" not in events
        asyncio.run(service.activate_pair(0, _BORN_INVENTORY, "7" * 64))
        assert not service._paused and events[-2:] == ["resume", "label"]
        with pytest.raises(GeneratorStateError, match="no pending"):
            asyncio.run(service.activate_pair(0, _BORN_INVENTORY, "7" * 64))
        assert events.count("resume") == 1
