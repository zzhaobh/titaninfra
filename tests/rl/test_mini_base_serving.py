"""CPU tests for Mini Base image startup. No actor, vLLM process or GPU is started."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from safetensors.torch import save_file

from titaninfra.rl.backends.vllm import inkling_base as backend
from titaninfra.rl.runtime import monarch
from titaninfra.rl.weights import inkling_base as base
from titaninfra.rl.weights import inkling_hf as hf
from titaninfra.rl.weights.inkling_readback import _sha_file


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Use the real model key inventory with tiny CPU values and test-only asset pins."""
    from titaninfra.models.inkling2_loop import Inkling2StateDictAdapter, model_registry

    monkeypatch.delenv(base.PLAN_ENV, raising=False)
    monkeypatch.delenv(base.SHA_ENV, raising=False)
    root = tmp_path / "hf"
    root.mkdir()
    ids = {"eos_token_id": 199999, "pad_token_id": 199998}
    cfg = {
        **ids,
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": ids,
    }
    raw = tmp_path / "raw.json"
    monkeypatch.setattr(base, "RAW_CONFIG", base._write(raw, {**cfg, "quantization_config": {"dtype": "packed"}}))
    monkeypatch.setattr(base, "FLOAT_CONFIG", base._write(root / "config.json", cfg))
    assets = {name: {} for name in base.ASSETS}
    assets["generation_config.json"] = ids
    assets["tokenizer_config.json"] = {
        "message_recipe": base.PROFILE,
        "pad_token": "<|unused|>",
        "eos_token": "<|endoftext|>",
    }
    monkeypatch.setattr(base, "ASSETS", {name: base._write(root / name, data) for name, data in assets.items()})
    (root / "tiktoken").mkdir()
    (root / base.TIKTOKEN).write_bytes(b"test")
    monkeypatch.setattr(base, "TOKENIZER_MODEL", _sha_file(root / base.TIKTOKEN))
    adapter = Inkling2StateDictAdapter(model_registry("Mini"), None)
    weights, entries = {}, {}
    for i, name in enumerate(adapter._to_hf.values()):
        frozen = name.startswith("model.vision_tower.") or name.endswith(".e_score_correction_bias")
        value = torch.tensor([i, i + 1], dtype=torch.float32 if name.endswith("query") else torch.bfloat16)
        weights[name] = value
        entries[name] = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "frozen": frozen,
            "sha256": hf.tensor_digest(value),
            "changed_master": not frozen,
            "changed_export": not frozen,
        }
    assert len(weights) == 1115
    shard = root / "model.safetensors"
    save_file(weights, str(shard))
    base._write(root / base.INDEX, {"weight_map": {k: shard.name for k in weights}})
    files = {str(p.relative_to(root)): _sha_file(p) for p in root.rglob("*") if p.is_file()}
    inventory = {"files": files, "tensors": entries}
    receipt = {
        "student_revision": base.REVISION,
        "format": base.PROFILE,
        "optimizer": "DistMuon",
        "supervision_format": "inkling2-base/geometry3k-shared-v3",
        "approved": True,
        "identity": {"tail_smoke": False},
        "full_epoch": True,
        "examples": 2099,
        "paired_rows": 2099,
        "step": 132,
        "steps": 132,
        "frozen_vision": 422,
        "frozen_biases": 24,
        "shared_gates": 144,
        "serving_assets": base.ASSETS,
        "all_export_values_checked": True,
        "inventory_sha256": base._write(tmp_path / "inventory.json", inventory),
    }
    pin = base._write(tmp_path / "receipt.json", receipt)
    return root, {"receipt_sha256": pin, "directory": tmp_path / "run", "raw_config": raw}


def _live_bundle(bundle):
    root, options = bundle
    path = root.parent / "receipt.json"
    receipt = json.loads(path.read_bytes())
    receipt.update(
        export_kind="live_hf",
        checkpoint_policy="none",
        hf_weights_verified=True,
        all_export_values_checked=False,
        fit_sha256="a" * 64,
        fixed_plan_sha256="b" * 64,
        examples=1392,
        paired_rows=1392,
        step=87,
        steps=87,
    )
    path.unlink()
    options["receipt_sha256"] = base._write(path, receipt)
    return receipt


def test_live_hf_export_is_sufficient_for_rl_without_training_checkpoints(bundle):
    root, options = bundle
    receipt = _live_bundle(bundle)
    assert not {"checkpoints", "resume"} & receipt.keys()
    with base.activate(root, **options):
        plan, inventory = base.verified_export(root)
        assert plan["receipt_sha256"] == options["receipt_sha256"]
        assert plan["inventory_sha256"] == receipt["inventory_sha256"]
        assert plan["input_audit"]["input_tensors"] == len(inventory["tensors"]) == 1115
        assert base.verified_fixed_actions(root) is None


def test_live_and_legacy_export_evidence_cannot_be_mixed_or_downgraded(bundle):
    root, _ = bundle
    path = root.parent / "receipt.json"
    legacy = json.loads(path.read_bytes())
    live = _live_bundle(bundle)

    def reject(receipt):
        path.unlink()
        pin = base._write(path, receipt)
        with pytest.raises(ValueError):
            base._receipt(root, pin)

    for key in (
        "export_kind",
        "checkpoint_policy",
        "hf_weights_verified",
        "all_export_values_checked",
        "fit_sha256",
        "fixed_plan_sha256",
        "inventory_sha256",
    ):
        reject({k: v for k, v in live.items() if k != key})
    for change in (
        {"export_kind": "unknown"},
        {"checkpoint_policy": "full"},
        {"pilot": True},
        {"hf_weights_verified": 1},
        {"all_export_values_checked": True},
        {"fit_sha256": "a" * 63},
        {"fixed_plan_sha256": "z" * 64},
        {"checkpoints": []},
        {"resume": None},
        {"steps": 88},
        {"paired_rows": 1391},
        {"approved": False},
        {"identity": {"tail_smoke": True}},
    ):
        reject(live | change)
    reject(legacy | {"all_export_values_checked": False})
    reject(legacy | {"hf_weights_verified": True})
    reject(legacy | {"export_kind": "live_hf"})


def test_live_hf_receipt_file_list_must_match_the_verified_inventory(bundle):
    root, options = bundle
    receipt = _live_bundle(bundle)
    path = root.parent / "receipt.json"
    files = json.loads((root.parent / "inventory.json").read_bytes())["files"]
    receipt.update(pilot=False, files=files)
    files["model.safetensors"] = "0" * 64
    path.unlink()
    options["receipt_sha256"] = base._write(path, receipt)
    with pytest.raises(ValueError, match="disagree on file digests"):
        base.prepare(root, **options)
    assert not options["directory"].exists()


def test_live_export_still_requires_file_digests_and_tensor_update_evidence(bundle):
    root, _ = bundle
    receipt = _live_bundle(bundle)
    path = root.parent / "inventory.json"
    data = json.loads(path.read_bytes())

    def reject():
        path.unlink()
        receipt["inventory_sha256"] = base._write(path, data)
        with pytest.raises(ValueError):
            base._inventory(root, receipt)

    tensor = data["tensors"][base._QUERY]
    for field in ("changed_master", "changed_export", "sha256", "frozen", "dtype", "shape"):
        original = tensor.pop(field)
        reject()
        tensor[field] = original
    original = data["files"].pop("model.safetensors")
    reject()
    data["files"]["model.safetensors"] = original
    for key, entry in data["tensors"].items():
        if "_message_gate." in key:
            entry.update(changed_master=False, changed_export=False)
    reject()


def test_one_controller_pass_and_bound_worker_stream(bundle, monkeypatch):
    root, options = bundle
    calls = []
    original = base._verify_shard

    def verify(path, *args):
        calls.append(path)
        original(path, *args)

    monkeypatch.setattr(base, "_verify_shard", verify)
    monkeypatch.setenv(base.PLAN_ENV, "outer")
    monkeypatch.setenv(base.SHA_ENV, "previous")
    with base.activate(root, **options) as env:
        assert env == base.environment()
        plan, inventory = base.verified_export(root)
        assert base.verified_receipt_sha256(root) == options["receipt_sha256"]
        assert base.verified_assets(root) == inventory["files"]
        side = Path(plan["sidecar"])
        assert "quantization_config" not in json.loads((side / "config.json").read_bytes())
        assert "quantization_config" in json.loads(options["raw_config"].read_bytes())
        assert not list(side.glob("*.safetensors"))
        monkeypatch.setattr(hf, "tensor_digest", lambda _: pytest.fail("worker rehashed weight bytes"))
        stream = hf.VerifiedShardStream(root, inventory["tensors"])
        audit = hf.InputAudit(stream)
        for name, tensor in stream:
            audit.add(name, tensor)
        assert audit.finish() == plan["input_audit"]
        assert calls == [root / "model.safetensors"]
        stream = hf.VerifiedShardStream(root, inventory["tensors"])
        iterator = iter(stream)
        key, weight = next(iterator)
        with pytest.raises(ValueError, match="stream tensor"):
            hf.InputAudit(stream).add(key, weight.clone())
        iterator.close()
    assert base.environment() == {base.PLAN_ENV: "outer", base.SHA_ENV: "previous"}


@pytest.mark.parametrize(
    "name", ["model.safetensors", "tokenizer_config.json", "config.json", "tiktoken/tokenizer.model"]
)
def test_worker_rejects_asset_replacement_even_with_identical_contents(bundle, name):
    root, options = bundle
    with base.activate(root, **options):
        target = root / name
        temporary = target.with_suffix(".replacement")
        temporary.write_bytes(target.read_bytes())
        temporary.replace(target)
        with pytest.raises(ValueError, match="replaced"):
            base.verified_assets(root)


def test_activated_origin_and_sidecar_are_both_required(bundle):
    root, options = bundle
    with pytest.raises(ValueError, match="activated"):
        base.verified_assets(root)
    with pytest.raises(ValueError, match="receipt"):
        base.prepare(root, **(options | {"receipt_sha256": "0" * 64}))
    with base.activate(root, **options):
        with pytest.raises(ValueError, match="different HF"):
            base.verified_assets(root.parent)
        (options["directory"] / "config" / "generation_config.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="sidecar"):
            base.verified_export()
    assert base.environment() == {}


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("bad", ["packed", "unknown", "pilot", "changed_vision", "precision", "digest", "shard"])
def test_untrusted_or_incomplete_b_never_produces_a_plan(bundle, bad, live):
    root, options = bundle
    if live:
        _live_bundle(bundle)
    receipt_path, inventory_path = root.parent / "receipt.json", root.parent / "inventory.json"
    receipt = json.loads(receipt_path.read_bytes())
    data = json.loads(inventory_path.read_bytes())
    if bad == "packed":
        (root / "hf_quant_config.json").write_text("{}")
    elif bad == "unknown":
        (root / "unindexed.safetensors").write_text("{}")
    elif bad == "pilot":
        receipt["full_epoch"] = False
    elif bad == "changed_vision":
        key = next(k for k in data["tensors"] if k.startswith("model.vision_tower."))
        data["tensors"][key]["changed_master"] = True
    elif bad == "precision":
        data["tensors"][base._QUERY]["dtype"] = "torch.bfloat16"
    elif bad == "digest":
        data["tensors"][base._QUERY]["sha256"] = "a" * 64
    else:
        with (root / "model.safetensors").open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            byte = stream.read(1)
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([byte[0] ^ 1]))
    inventory_path.unlink()
    receipt_path.unlink()
    receipt["inventory_sha256"] = base._write(inventory_path, data)
    options["receipt_sha256"] = base._write(receipt_path, receipt)
    with pytest.raises(ValueError):
        base.prepare(root, **options)
    assert not (options["directory"] / "load-plan.json").exists()


def _image_config(root):
    from recipes.inkling2_mini.grpo import geometry3k_config

    ids = [f"geometry3k:train:{i}" for i in range(8)]
    return geometry3k_config(path="/training", train_ids=ids, output=str(root / "run"))


def test_server_launch_never_uses_action_or_packed_paths(bundle, monkeypatch):
    root, options = bundle
    config = _image_config(root.parent)
    monkeypatch.setattr(monarch, "_inkling2_plugin_pythonpath", lambda: "/plugin")
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "foreign-packed-weights")
    monkeypatch.setenv(hf.SOURCE_ENV, "foreign-action-model")
    with pytest.raises(ValueError, match="activated"):
        monarch._default_generator_server_spec(config, str(root))
    with base.activate(root, **options) as env:
        cmd, _, process_env = monarch._default_generator_server_spec(config, str(root))
        side = str(options["directory"] / "config")
        assert cmd[2] == side and "foreign-packed-weights" not in cmd and "--trust-remote-code" not in cmd
        for option in ("--tokenizer", "--generation-config", "--hf-config-path"):
            assert cmd[cmd.index(option) + 1] == side
        assert cmd[cmd.index("--load-format") + 1] == base.LOADER
        assert cmd[cmd.index("--worker-extension-cls") + 1] == base.WORKER
        assert "--enable-return-routed-experts" in cmd and "--enable-prompt-tokens-details" in cmd
        assert env.items() <= dict(process_env).items()
        assert dict(process_env)[hf.SOURCE_ENV] == ""
        assert dict(process_env)["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        assert dict(process_env)["VLLM_PLUGINS"] == "inkling2_rl," + base.LOADER


@pytest.mark.parametrize(
    "change",
    [
        {"inkling2_dspark": "factory"},
        {"inkling2_single_decode_split": True},
        {"async_scheduling": True},
        {"enforce_eager": False},
        {"stop_token_ids": (200006,)},
        {"inkling2_r3_cache_isolation": False},
        {"sleep_preserve_parameter_names": []},
    ],
)
def test_server_rejects_unsupported_requests_before_launch(tmp_path, change):
    config = _image_config(tmp_path)
    invalid = SimpleNamespace(**(vars(config.generator_for_replica()) | change))
    with pytest.raises(ValueError, match="Mini Base"):
        base.launch_spec(config, invalid, str(tmp_path))


def test_monarch_bootstrap_explicitly_carries_both_pins(monkeypatch):
    actor = SimpleNamespace(
        this_host=lambda: SimpleNamespace(spawn_procs=lambda **kw: kw["bootstrap_command"]),
        default_bootstrap_cmd=lambda: SimpleNamespace(with_env=dict),
    )
    provisioner = SimpleNamespace(
        spawn_cpu_procs=lambda _: pytest.fail("missing explicit CPU bootstrap"),
        PerHostProvisioner=lambda _: SimpleNamespace(allocate=lambda _: {"CUDA_VISIBLE_DEVICES": "1"}),
    )
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    monkeypatch.setitem(sys.modules, "torchtitan.rl.actors.monarch.provisioning", provisioner)
    env = {base.PLAN_ENV: "plan", base.SHA_ENV: "pin"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert env.items() <= monarch._gpu_bootstrap_command(["1"], is_colocated=True).items()
    assert monarch._default_spawn_rollout_mesh(8) == {**env, "CUDA_VISIBLE_DEVICES": ""}


def _report(i, plan):
    visits = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
    runtime = {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "num_visits": 48,
        "passes_override": None,
        "share_cache": False,
        "extra_kv_caches": [2 if 6 <= j < 18 else 0 for j in range(24)],
        "visit_ids": [[k for k, v in enumerate(visits) if v == j] for j in range(24)],
    }
    return {
        "base_url": f"http://127.0.0.1:{8000 + i}",
        "policy_version": 0,
        "weight_version": "default",
        "inventory_sha256": "a" * 64,
        "vision_sha256": "b" * 64,
        "scaled_query_sha256": plan["scaled_query_sha256"],
        "worker": {
            "host": "node",
            "pid": i + 100,
            "gpu_uuid": f"gpu-{i}",
            "model_world_size": 1,
            "dp_index": 0,
            "rank": 0,
        },
        "startup": dict(plan["input_audit"]),
        "plan_sha256": os.environ[base.SHA_ENV],
        "loop": runtime,
        "parameter_count": 896,
        "vision_count": 330,
        "eos": 199999,
        "pad": 199998,
    }


def test_startup_checks_every_worker_before_restore(bundle):
    root, options = bundle
    with base.activate(root, **options):
        plan, _ = base.verified_export()
        reports = [_report(i, plan) for i in range(8)]
        urls = tuple(r["base_url"] for r in reports)
        actors = [SimpleNamespace(start=SimpleNamespace(call_one=AsyncMock(return_value=r))) for r in reports]
        asyncio.run(monarch._start_generator_actors(actors, 2, None, mini_base=(str(root), urls)))
        proof = json.loads((options["directory"] / "mini-base-startup.json").read_bytes())
        assert proof["receipt_sha256"] == options["receipt_sha256"]
        assert proof["replicas"] == reports


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["worker"].update(gpu_uuid="gpu-0"),
        lambda r: r.update(vision_sha256="c" * 64),
        lambda r: r.update(scaled_query_sha256="d" * 64),
        lambda r: r.update(plan_sha256="wrong"),
        lambda r: r["startup"].update(input_tensors=1114),
        lambda r: r["loop"]["visit_ids"][6].reverse(),
        lambda r: r.update(eos=200006),
    ],
)
def test_one_bad_worker_blocks_startup(bundle, change):
    root, options = bundle
    with base.activate(root, **options):
        plan, _ = base.verified_export()
        reports = [_report(i, plan) for i in range(8)]
        change(reports[-1])
        with pytest.raises(ValueError):
            backend.verify_replicas(str(root), reports, tuple(r["base_url"] for r in reports))
        assert not (options["directory"] / "mini-base-startup.json").exists()


def test_base_renderer_uses_the_local_profile_and_preserves_chat(bundle, monkeypatch):
    from titaninfra.data import sft_utils
    from titaninfra.rl.environments import renderer

    root, options = bundle
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return "tokenizer"

    monkeypatch.setattr(sft_utils, "load_tokenizer", load)
    monkeypatch.setattr(renderer, "renderer_for_family", lambda tokenizer, family: (tokenizer, family))
    settings = dict(model_family="inkling2_loop", renderer_family="inkling2_loop")
    with base.activate(root, **options):
        assert monarch._build_renderer(str(root), **settings) == ("tokenizer", "inkling2_loop")
    monarch._build_renderer("chat", **settings)
    assert calls == [
        (str(root), {"local_files_only": True, "trust_remote_code": False}),
        ("chat", {"trust_remote_code": True}),
    ]


def test_resident_names_must_match_the_full_service_inventory(monkeypatch):
    from titaninfra.rl.backends.vllm.http import HttpResponse

    checksums = {f"{backend._PREFIX}visual.{i}": "a" * 64 for i in range(330)}
    checksums.update({f"{backend._PREFIX}model.{i}": "b" * 64 for i in range(565)})
    checksums[backend._PREFIX + backend._QUERY] = "c" * 64
    row = {"resident_names_sha256": hf.compact_digest(sorted(checksums))}
    rpc = AsyncMock(return_value=HttpResponse(200, {}, json.dumps({"results": [row]}).encode()))
    monkeypatch.setattr(backend, "UrllibTransport", lambda *args: SimpleNamespace(request=rpc))
    monkeypatch.setattr(backend.GeneratorService, "start", AsyncMock(return_value=None))
    service = object.__new__(backend.MiniBaseGeneratorService)
    service._config = SimpleNamespace(control_timeout_seconds=30, base_url="http://127.0.0.1:8000")
    service.current_version = AsyncMock(return_value="default")
    service._committed_checksums = checksums
    status = asyncio.run(service.start())
    assert status["inventory_sha256"] == hf.compact_digest(checksums)
    assert (status["vision_count"], status["parameter_count"]) == (330, 896)
    checksums[backend._PREFIX + "visual.changed"] = checksums.pop(backend._PREFIX + "visual.1")
    with pytest.raises(ValueError, match="inventory"):
        asyncio.run(service.start())


def test_full_readbacks_reject_frozen_visual_changes_before_resume(monkeypatch):
    startup = {f"{backend._PREFIX}visual.{i}": "a" * 64 for i in range(330)}
    startup[backend._PREFIX + backend._QUERY] = "b" * 64
    changed = {**startup, backend._PREFIX + backend._QUERY: "c" * 64}
    corrupted = {**changed, backend._PREFIX + "visual.0": "d" * 64}
    rpc = AsyncMock(side_effect=[startup, changed, corrupted])
    monkeypatch.setattr(backend.VLLMWeightClient, "checksum", rpc)
    client = backend._MiniBaseWeightClient(SimpleNamespace(), transport=object())
    assert asyncio.run(client.checksum()) == startup
    assert asyncio.run(client.checksum()) == changed
    with pytest.raises(backend.GeneratorVerificationError, match="frozen"):
        asyncio.run(client.checksum())
    with pytest.raises(backend.GeneratorVerificationError, match="full"):
        asyncio.run(client.checksum(tensor_names=[backend._QUERY]))
    assert rpc.await_count == 3


def test_fixed_v0_actions_are_scoped_to_one_draw_and_the_real_worker_rank(bundle, monkeypatch):
    from recipes.inkling2_mini.grpo import geometry3k_config
    from titaninfra.rl.services.fixed_actions import FixedActions
    from titaninfra.rl.task_pair import _assets

    root, options = bundle
    raw = root.parent / "capture.json"
    fixed = FixedActions(
        path=str(raw), sha256=base._write(raw, {"fixture": True}), receipt_sha256=options["receipt_sha256"]
    )
    cfg = geometry3k_config(
        path="/training", train_ids=[f"geometry3k:train:{i}" for i in range(4)], output=str(root.parent / "outputs")
    )
    renderer, online, replay = object(), object(), object()
    calls = []

    def build(self, config, selected, *, receipt_sha256, worker_index):
        calls.append((self.sha256, config, selected, receipt_sha256, worker_index))
        return replay

    monkeypatch.setattr(FixedActions, "build", build)
    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kw: renderer)
    monkeypatch.setitem(sys.modules, "monarch.actor", SimpleNamespace(current_rank=lambda: SimpleNamespace(rank=2)))
    factory = monarch.RolloutServiceFactory(cfg, str(root), task_binding=SimpleNamespace(verify=lambda *args: None))
    with base.activate(root, **options, fixed_actions=fixed):
        assert base.verified_fixed_actions(root) == fixed
        fixed_assets = _assets(root, mini_base=True)
        pins = {a.name: a.sha256 for a in fixed_assets}
        assert pins["../fixed-actions"] == fixed.sha256
        assert pins["../receipt.json"] == options["receipt_sha256"]
        base.launch_spec(cfg, cfg.generator_for_replica(), str(root))
        service = factory.build(generator=online)
        assert service._generator is replay
        assert calls == [(fixed.sha256, cfg, renderer, options["receipt_sha256"], 2)]
        many = _image_config(root)
        with pytest.raises(ValueError, match="one fresh draw"):
            base.launch_spec(many, many.generator_for_replica(), str(root))
        resume = cfg.model_copy(update={"train": {"resume_from": str(root.parent / "old")}})
        with pytest.raises(ValueError, match="no resume"):
            base.launch_spec(resume, resume.generator_for_replica(), str(root))
        raw.write_bytes(b"changed")
        with pytest.raises(ValueError, match="immutable"):
            factory.build(generator=online)
    with base.activate(root, **(options | {"directory": root.parent / "online"})):
        assert base.verified_fixed_actions(root) is None
        online_assets = _assets(root, cached=fixed_assets, mini_base=True)
        del pins["../fixed-actions"]
        assert {a.name: a.sha256 for a in online_assets} == pins
        assert factory.build(generator=online)._generator is online
        assert len(calls) == 1


def test_wrong_b_cannot_supply_fixed_actions(bundle):
    from titaninfra.rl.services.fixed_actions import FixedActions

    root, options = bundle
    raw = root.parent / "other.json"
    binding = FixedActions(path=str(raw), sha256=base._write(raw, {}), receipt_sha256="0" * 64)
    with pytest.raises(ValueError, match="originate"):
        base.prepare(root, **options, fixed_actions=binding)
    assert not options["directory"].exists()
