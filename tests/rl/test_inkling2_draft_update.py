"""The online DSpark worker installs the complete private draft and fences failures."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from titaninfra.rl import inkling2_draft
from titaninfra.rl.backends.vllm import inkling2_draft_update as update
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.inkling2_dspark import MTP_SHA256


def _wire():
    return {
        "fuse_weight": torch.tensor([[1, 2]], dtype=torch.bfloat16),
        "layers.0.q_proj.weight": torch.tensor([[3, 4], [5, 6]], dtype=torch.bfloat16),
        "layers.0.k_proj.weight": torch.tensor([[7, 8]], dtype=torch.bfloat16),
        "layers.0.v_proj.weight": torch.tensor([[9, 10]], dtype=torch.bfloat16),
    }


class Inkling2LoopForRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(5, 2)
        self.model.embed_norm = nn.LayerNorm(2)
        self.lm_head = nn.Linear(2, 5)

    def get_language_model(self):
        return self


class Inkling2DSparkModel(nn.Module):
    _stacked = update._STACKED

    def __init__(self, target):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].qkv_proj = nn.Linear(2, 4, dtype=torch.bfloat16, bias=False)
        self.model.fuse_weight = nn.Parameter(torch.zeros((1, 2), dtype=torch.bfloat16))
        self.model.embed_tokens = target.model.embed_tokens
        self.model.embed_norm = target.model.embed_norm
        self.lm_head = target.lm_head
        self.loads = 0
        self.refreshes = 0
        self.fail = False

    def load_weights(self, source):
        self.loads += 1
        loaded = set()
        with torch.no_grad():
            for key, value in source:
                if key == "fuse_weight":
                    self.model.fuse_weight.copy_(value)
                    loaded.add("model.fuse_weight")
                    if self.fail:
                        raise RuntimeError("interrupted native copy")
                else:
                    start = {"q": 0, "k": 2, "v": 3}[key.split(".")[2][0]]
                    self.model.layers[0].qkv_proj.weight[start : start + value.shape[0]].copy_(value)
                    loaded.add("model.layers.0.qkv_proj.weight")
        return loaded

    def refresh_derived_weights(self):
        self.refreshes += 1


def _request(policy=2, draft=1):
    return {
        "basename": f"policy-{policy}-draft-{draft}",
        "draft_receipt": {
            "policy_version": policy,
            "draft_version": draft,
            "asset_sha256": MTP_SHA256,
            "recipe_sha256": "c" * 64,
        },
        "model_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "target_inventory_sha256": update._inventory_sha256({"target": "d" * 64}),
    }


def _setup(tmp_path, monkeypatch, *, wire=None, policy=2, draft_version=1):
    from titaninfra.rl import inkling2_draft_export

    wire = _wire() if wire is None else wire
    request = _request(policy, draft_version)
    folder = tmp_path / request["basename"]
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "manifest.json").write_text("{}")
    save_file(wire, folder / "mtp.safetensors")
    monkeypatch.setenv(update.DRAFT_ROOT_ENV, str(tmp_path))

    def verify_export(directory, **kwargs):
        assert directory == folder
        assert kwargs == {
            "expected_receipt": request["draft_receipt"],
            "model_sha256": request["model_sha256"],
            "expected_manifest_sha256": request["manifest_sha256"],
        }
        return {
            "files": {"mtp.safetensors": {"sha256": "1" * 64}},
            "tensors": {key: {"shape": list(tensor.shape), "dtype": "BF16"} for key, tensor in wire.items()},
        }

    # The miniature loader fixture has three projection slices and one fusion weight.
    monkeypatch.setattr(inkling2_draft, "MINI_DRAFT_TENSOR_COUNT", len(_wire()))
    monkeypatch.setattr(inkling2_draft_export, "verify_draft_export", verify_export)
    monkeypatch.setattr(update, "verify_production_worker", lambda *args: None)
    monkeypatch.setattr(update, "_fold_readback", lambda *args: {})
    target = Inkling2LoopForRL()
    draft = Inkling2DSparkModel(target)
    worker = SimpleNamespace(
        _weight_update_active=False,
        _incomplete_weight_updates=set(),
        model_runner=SimpleNamespace(
            get_draft_model=lambda: draft,
            get_model=lambda: target,
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model=str(tmp_path))),
        ),
        parallel_config=SimpleNamespace(world_size=1),
        model_config=SimpleNamespace(enforce_eager=True, model=str(tmp_path)),
        compute_weight_checksums=lambda: {"target": "d" * 64},
        titaninfra_benchmark_dspark=lambda: {"model": str(tmp_path), "pid": 7},
        titaninfra_weight_channel=lambda: {"host": "replica", "pid": 7, "gpu_uuid": "gpu"},
    )
    return worker, target, draft, request


def _install(worker, request):
    return update.run_online_draft_update(worker, json.dumps(request), install=True)


def test_install_full_native_tensors_without_touching_target_and_retry_is_readonly(tmp_path, monkeypatch):
    worker, target, draft, request = _setup(tmp_path, monkeypatch)
    target_before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="has not been installed"):
        update.run_online_draft_update(worker, json.dumps(request), install=False)
    installed = _install(worker, request)
    assert installed["verified_tensors"] == 4
    assert installed["installed_weights"] is True
    assert installed["target_inventory_sha256"] == request["target_inventory_sha256"]
    assert installed["draft_receipt"] == request["draft_receipt"]
    assert (draft.loads, draft.refreshes) == (1, 1)
    assert not worker._incomplete_weight_updates
    assert all(torch.equal(value, target.state_dict()[name]) for name, value in target_before.items())
    repeated = _install(worker, request)
    assert repeated["resident_draft_sha256"] == installed["resident_draft_sha256"]
    assert repeated["installed_weights"] is False
    verified = update.run_online_draft_update(worker, json.dumps(request), install=False)
    assert verified["resident_draft_sha256"] == installed["resident_draft_sha256"]
    assert verified["worker"]["pid"] == 7
    assert not worker._incomplete_weight_updates
    assert (draft.loads, draft.refreshes) == (1, 1)


@pytest.mark.parametrize("error", ["wrong-target", "stale-version", "path", "not-opted-in", "nan", "short-layout"])
def test_reject_before_loading(tmp_path, monkeypatch, error):
    wire = _wire()
    if error == "nan":
        wire["fuse_weight"][0, 0] = float("nan")
    worker, _, draft, request = _setup(tmp_path, monkeypatch, wire=wire)
    if error == "wrong-target":
        worker.compute_weight_checksums = lambda: {"target": "e" * 64}
    if error == "stale-version":
        worker._titaninfra_online_draft = {"request": _request(policy=3), "draft_sha256": "1" * 64}
    if error == "path":
        request["basename"] = "../unsafe"
    if error == "not-opted-in":
        monkeypatch.delenv(update.DRAFT_ROOT_ENV)
    if error == "short-layout":
        monkeypatch.setattr(inkling2_draft, "MINI_DRAFT_TENSOR_COUNT", len(wire) + 1)
    with pytest.raises(ValueError):
        _install(worker, request)
    assert not draft.loads


def test_failing_write_latches_native_incomplete_status(tmp_path, monkeypatch):
    worker, _, draft, request = _setup(tmp_path, monkeypatch)
    draft.fail = True
    with pytest.raises(RuntimeError, match="native copy"):
        _install(worker, request)
    assert worker._incomplete_weight_updates == {True}
    with pytest.raises(ValueError, match="active or incomplete"):
        _install(worker, request)
    assert draft.loads == 1


def test_full_comparison_detects_nonwitness_packed_slice_and_requires_full_layout(tmp_path):
    target = Inkling2LoopForRL()
    draft = Inkling2DSparkModel(target)
    wire = _wire()
    metadata = {key: {"shape": value.shape, "dtype": "BF16"} for key, value in wire.items()}
    layout, _ = update._layout(draft, target, metadata)
    draft.load_weights(wire.items())
    with torch.no_grad():
        draft.model.layers[0].qkv_proj.weight[-1, -1] = -4
    path = tmp_path / "tensors.safetensors"
    save_file(wire, path)
    with safe_open(path, framework="pt", device="cpu") as source:
        with pytest.raises(ValueError, match="v_proj"):
            update._compare_resident(source, layout)
    del metadata["layers.0.k_proj.weight"]
    with pytest.raises(ValueError, match="Incomplete packed"):
        update._layout(draft, target, metadata)


def test_online_client_passes_manifest_as_serialized_rpc_and_checks_version():
    class Client:
        _config = SimpleNamespace(weight_request_timeout_seconds=60)
        _weight_transport = object()
        bad = False

        async def _post(self, path, payload, *, transport):
            assert path == "/collective_rpc"
            assert transport is self._weight_transport
            assert payload["method"] == "titaninfra_install_inkling2_dspark"
            assert isinstance(payload["args"][0], str)
            result = json.loads(payload["args"][0])
            result.update(
                draft_sha256="1" * 64,
                resident_draft_sha256="2" * 64,
                verified_tensors=inkling2_draft.MINI_DRAFT_TENSOR_COUNT,
                worker={"host": "replica", "pid": 7, "gpu_uuid": "gpu"},
            )
            if self.bad:
                result["target_inventory_sha256"] = "f" * 64
            return {"results": [result]}

    client = Client()
    result = asyncio.run(update.install_online_draft(client, _request()))
    assert result["verified_tensors"] == inkling2_draft.MINI_DRAFT_TENSOR_COUNT
    client.bad = True
    with pytest.raises(VLLMResponseError, match="verification receipt"):
        asyncio.run(update.install_online_draft(client, _request()))


def test_joint_worker_scans_all_target_tensors_once_and_rechecks_on_retry(tmp_path, monkeypatch):
    worker, _, draft, request = _setup(tmp_path, monkeypatch)
    raw = {k: v for k, v in request.items() if k != "target_inventory_sha256"}
    calls = []
    inventory = {"target": "d" * 64}

    def scan():
        calls.append("scan")
        return inventory.copy()

    worker.compute_weight_checksums = scan
    row = update.run_online_draft_update(worker, json.dumps(raw), install=True, joint=True)
    assert row["target_checksums"] == inventory
    assert row["target_inventory_sha256"] == request["target_inventory_sha256"]
    assert worker._titaninfra_online_draft["request"] == request
    assert calls == ["scan"] and row["installed_weights"]
    before = {k: v.clone() for k, v in draft.state_dict().items()}
    inventory["target"] = "b" * 64
    with pytest.raises(ValueError, match="conflicting"):
        update.run_online_draft_update(worker, json.dumps(raw), install=True, joint=True)
    assert calls == ["scan", "scan"]
    assert all(torch.equal(v, before[k]) for k, v in draft.state_dict().items())
    with pytest.raises(ValueError, match="request fields"):
        update.run_online_draft_update(worker, json.dumps(request), install=True, joint=True)
    with pytest.raises(ValueError, match="only valid"):
        update.run_online_draft_update(worker, json.dumps(raw), install=False, joint=True)


@pytest.mark.parametrize("corrupt", [None, "missing", "mismatch", "empty"])
def test_joint_receipt_must_bind_returned_digests(corrupt):
    export = _request()
    export.pop("target_inventory_sha256")

    class Client:
        _config = SimpleNamespace(weight_request_timeout_seconds=60)
        _weight_transport = object()

        async def _post(self, path, payload, *, transport):
            assert path == "/collective_rpc"
            assert payload["method"] == "titaninfra_verify_target_and_install_inkling2_dspark"
            assert json.loads(payload["args"][0]) == export
            row = dict(
                _request(),
                draft_sha256="1" * 64,
                resident_draft_sha256="2" * 64,
                verified_tensors=inkling2_draft.MINI_DRAFT_TENSOR_COUNT,
                target_checksums={"target": "d" * 64},
                worker={"host": "replica", "pid": 7, "gpu_uuid": "gpu"},
            )
            if corrupt == "missing":
                del row["target_checksums"]
            elif corrupt == "mismatch":
                row["target_checksums"]["target"] = "f" * 64
            elif corrupt == "empty":
                row["target_checksums"] = {}
            return {"results": [row]}

    if corrupt is None:
        row = asyncio.run(update.verify_target_and_install_draft(Client(), export))
        assert row["target_checksums"] == {"target": "d" * 64}
    else:
        with pytest.raises(VLLMResponseError, match="target inventory"):
            asyncio.run(update.verify_target_and_install_draft(Client(), export))


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize(
    "mode", ["profile", "broken-profile", "pinned", "broken-pinned", "paired", "broken-paired", "invalid"]
)
def test_joint_worker_replaces_stock_scan_and_fails_closed(tmp_path, monkeypatch, bootstrap, mode):
    version = int(not bootstrap)
    worker, _, draft, request = _setup(tmp_path, monkeypatch, policy=version, draft_version=version)
    if bootstrap:
        request["warm_start_manifest_sha256"] = "a" * 64
        monkeypatch.setenv(update.WARM_BOOTSTRAP_ENV, request["warm_start_manifest_sha256"])
        monkeypatch.setenv(
            update.WARM_TARGET_PAIR_ENV,
            update.warm_target_pair_sha256(request["model_sha256"], request["target_inventory_sha256"]),
        )
    from titaninfra.rl.backends.vllm.digest_extension import FULL_CHECKSUM_MODE_ENV

    monkeypatch.setenv(FULL_CHECKSUM_MODE_ENV, mode.removeprefix("broken-"))
    inventory = {"target": "d" * 64}
    scans = []

    def forbidden_stock_scan():
        pytest.fail("joint worker must not perform a stock scan or fall back after failure")

    def configured_scan(request_id):
        assert not draft.loads and not worker._incomplete_weight_updates
        scans.append(request_id)
        if mode.startswith("broken-"):
            raise ValueError("injected checksum failure")
        return inventory.copy()

    worker.compute_weight_checksums = forbidden_stock_scan
    worker.titaninfra_full_checksum = configured_scan
    wire = {key: value for key, value in request.items() if key != "target_inventory_sha256"}

    def install():
        return update.run_online_draft_update(worker, json.dumps(wire), install=True, joint=True, bootstrap=bootstrap)

    if mode in ("profile", "pinned", "paired"):
        result = install()
        assert result["installed_weights"] and result["verified_tensors"] == 4
        assert (draft.loads, draft.refreshes) == (1, 1)
        assert result["target_checksums"] == inventory
        assert result["target_inventory_sha256"] == request["target_inventory_sha256"]
        assert worker._titaninfra_online_draft["request"] == request
    else:
        match = "injected checksum failure" if mode.startswith("broken-") else "Unknown joint"
        with pytest.raises(ValueError, match=match):
            install()
        assert (draft.loads, draft.refreshes) == (0, 0)
        assert not hasattr(worker, "_titaninfra_online_draft")
    assert not worker._incomplete_weight_updates
    assert scans == ([] if mode == "invalid" else [f"joint-{request['basename']}"])


def test_paired_independent_install_and_recheck_still_use_stock(tmp_path, monkeypatch):
    from titaninfra.rl.backends.vllm.digest_extension import FULL_CHECKSUM_MODE_ENV

    worker, _, draft, request = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv(FULL_CHECKSUM_MODE_ENV, "paired")
    worker.titaninfra_full_checksum = lambda *_: pytest.fail("the independent target recheck must remain stock")
    scans = []
    inventory = {"target": "d" * 64}

    def stock():
        scans.append(draft.loads)
        return inventory.copy()

    worker.compute_weight_checksums = stock
    installed = _install(worker, request)
    reread = update.run_online_draft_update(worker, json.dumps(request), install=False)
    assert installed["installed_weights"] and not reread["installed_weights"]
    assert reread["resident_draft_sha256"] == installed["resident_draft_sha256"]
    inventory["target"] = "e" * 64
    with pytest.raises(ValueError, match="target checksum"):
        update.run_online_draft_update(worker, json.dumps(request), install=False)
    assert scans == [0, 1, 1] and (draft.loads, draft.refreshes) == (1, 1)


@pytest.mark.parametrize("mode", ["stock", "paired"])
@pytest.mark.parametrize("valid_pair", [True, False])
def test_joint_warm_bootstrap_scans_once_and_checks_calibration_before_write(tmp_path, monkeypatch, valid_pair, mode):
    from titaninfra.rl.backends.vllm.digest_extension import FULL_CHECKSUM_MODE_ENV

    monkeypatch.setenv(FULL_CHECKSUM_MODE_ENV, mode)
    worker, _, draft, request = _setup(tmp_path, monkeypatch, policy=0, draft_version=0)
    inventory = {"target": "d" * 64}
    scans = []
    monkeypatch.setenv(update.WARM_BOOTSTRAP_ENV, "a" * 64)
    expected = update.warm_target_pair_sha256(request["model_sha256"], request["target_inventory_sha256"])
    monkeypatch.setenv(update.WARM_TARGET_PAIR_ENV, expected if valid_pair else "0" * 64)
    request["warm_start_manifest_sha256"] = "a" * 64
    wire = {key: value for key, value in request.items() if key != "target_inventory_sha256"}

    def scan():
        assert not draft.loads and not worker._incomplete_weight_updates
        scans.append("scan")
        return inventory.copy()

    if mode == "paired":
        worker.compute_weight_checksums = lambda: pytest.fail("unexpected stock scan during paired bootstrap")
        worker.titaninfra_full_checksum = lambda _request_id: scan()
    else:
        worker.compute_weight_checksums = scan
    if valid_pair:
        result = update.run_online_draft_update(worker, json.dumps(wire), install=True, joint=True, bootstrap=True)
        assert result["target_checksums"] == inventory
        assert result["installed_weights"] and result["verified_tensors"] == 4
        assert worker._titaninfra_online_draft["request"] == request
    else:
        with pytest.raises(ValueError, match="independently calibrated target pair"):
            update.run_online_draft_update(worker, json.dumps(wire), install=True, joint=True, bootstrap=True)
        assert not draft.loads and not worker._incomplete_weight_updates
        assert not hasattr(worker, "_titaninfra_online_draft")
    assert scans == ["scan"]
