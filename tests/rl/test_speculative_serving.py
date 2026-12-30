"""Exercise typed speculation through the Mini server, request and admission paths on CPU."""

import asyncio
import hashlib
import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from examples.rl import inkling2_mini_grpo, kimi_geometry3k
from tests.rl._dspark_test_support import snapshots as snapshots
from tests.rl.inkling2_serving_fixtures import factory_source, factory_worker
from tests.rl.test_inkling2_dspark import _online_receipt, _receipt
from tests.rl.test_inkling2_joint_barrier import _assert_blocked, _ReplicaTransport
from tests.rl.test_inkling2_rl import tokenizer as tokenizer
from tests.rl.test_mini_base_serving import _image_config
from titaninfra.config import ClusterConfig, DSparkConfig, RLConfig, SpeculativeDecodingConfig, preflight
from titaninfra.rl.backends.vllm import inkling2_dspark
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.environments.renderer import build_configured_renderer
from titaninfra.rl.inkling2_draft_publication import DraftBinding
from titaninfra.rl.runtime import monarch
from titaninfra.rl.services.generator import GeneratorService, GeneratorVerificationError
from titaninfra.rl.services.generator_pool import GeneratorPool
from titaninfra.speculative.binding import bind_draft_optimizer


@pytest.fixture
def recipe(tmp_path):
    return inkling2_mini_grpo.build_config(tmp_path, saturated=True, optimizer_name="DistMuon", muon_lr=1e-4)


def _typed(recipe, source, *, training=None, **settings):
    data = recipe.model_dump()
    if training is not None:
        data["speculative"] = training
    data["generator"]["speculative"] = SpeculativeDecodingConfig(method="dspark", source=source, **settings)
    return RLConfig.model_validate(data)


@pytest.fixture
def tiny_factory(snapshots, monkeypatch):
    """Scale down the pinned factory files, retaining the actual header and content checks."""
    raw, converted = snapshots
    config = raw / "config.json"
    config.write_text(json.dumps({"mtp_config": inkling2_dspark._factory_config()}))
    weights = raw / "mtp.safetensors"
    save_file(
        {name: torch.tensor([index], dtype=torch.bfloat16) for index, name in enumerate(inkling2_dspark._WITNESSES)},
        str(weights),
    )
    monkeypatch.setattr(inkling2_dspark, "MINI_CONFIG_SHA256", hashlib.sha256(config.read_bytes()).hexdigest())
    monkeypatch.setattr(inkling2_dspark, "MTP_SIZE", weights.stat().st_size)
    monkeypatch.setattr(inkling2_dspark, "MTP_SHA256", hashlib.sha256(weights.read_bytes()).hexdigest())
    return raw, converted


def _request(config, ids):
    worker = monarch._replica_generator_config(config, 1)
    client = VLLMGenerateClient(worker, expert_replay=config.algorithm.expert_replay)
    return client._build_payload("g1-0-0-1-turn-0", list(ids), None, cache_salt="prompt-1")


@pytest.mark.parametrize(("source", "mode"), [("static", "factory"), ("online", "online")])
def test_new_and_legacy_recipes_launch_the_same_worker_and_request(recipe, tiny_factory, source, mode):
    raw, converted = tiny_factory
    # An independently training draft must never replace a static proposal.
    training = DSparkConfig(raw_model_path=str(raw if source == "online" else raw.parent / "separate"))
    typed = _typed(recipe, source, training=training, verify_cap=3, joint_verification=source == "online")
    legacy = recipe.model_dump()
    legacy["mtp"] = {"raw_model_path": training.raw_model_path}
    legacy["generator"].update(inkling2_dspark=mode, inkling2_dspark_verify_cap=3)
    if source == "online":
        legacy["generator"]["inkling2_joint_verification"] = True
    previous = RLConfig.model_validate(legacy)
    restored = RLConfig.model_validate_json(typed.model_dump_json())
    cluster = ClusterConfig(gpus_per_node=8)
    plan = preflight(rl=previous, cluster=cluster)
    assert plan.recipe_sha256 == preflight(rl=typed, cluster=cluster).recipe_sha256
    description = plan.explain(rl=typed).speculative
    assert description.training == "dspark"
    assert description.generation == "dspark" and description.source == source
    assert description.worker_support.status == "pending"
    assert description == plan.explain(rl=previous).speculative
    launch = monarch._default_generator_server_spec(previous, str(converted), 1)
    ids = [200000, 200004, 52, 200010]
    baseline = _request(recipe, ids)
    for candidate in (typed, restored, previous):
        assert monarch._default_generator_server_spec(candidate, str(converted), 1) == launch
        assert _request(candidate, ids) == baseline
    assert baseline["sampling_params"]["logprobs"] == 1
    assert baseline["sampling_params"]["stop_token_ids"] == [200006]
    assert baseline["cache_salt"] == "prompt-1"
    command, _, _ = launch
    assert command[1:3] == ("serve", str(raw))
    assert "--enable-return-routed-experts" in command
    assert command[command.index("--worker-extension-cls") + 1].endswith(".DSparkDigestWorker")
    assert json.loads(command[command.index("--speculative-config") + 1]) == {
        "method": "dspark",
        "model": str(raw),
        "num_speculative_tokens": 7,
        "kv_cache_dtype": "bfloat16",
        "draft_tensor_parallel_size": 1,
        "draft_sample_method": "greedy",
        "rejection_sample_method": "standard",
        "enable_adaptive_verification": False,
        "num_speculative_tokens_per_batch_size": [[1, 8, 3]],
    }


def test_training_only_keeps_stock_server_and_inference_only_requires_no_training(recipe, tiny_factory):
    raw, converted = tiny_factory
    training = DSparkConfig(raw_model_path=str(raw))
    target = recipe.model_copy(update={"speculative": training})
    command, _, _ = monarch._default_generator_server_spec(target, str(converted))
    assert "--speculative-config" not in command
    static = _typed(recipe, "static")
    assert static.speculative is None
    default = recipe.model_copy(update={"generator": {"speculative": SpeculativeDecodingConfig()}})
    explicit = monarch._default_generator_server_spec(static, str(converted))
    assert "--speculative-config" in explicit[0]
    assert monarch._default_generator_server_spec(default, str(converted)) == explicit


def test_dspark_keeps_the_chat_renderer_and_sampling_settings(recipe, snapshots, tokenizer):
    raw, _ = snapshots
    static = _typed(recipe, "static")
    online = _typed(recipe, "online", training=DSparkConfig(raw_model_path=str(raw)))
    requests = []
    for config in (recipe, static, online):
        renderer = build_configured_renderer(tokenizer, config.renderer)
        ids = renderer.render_prompt([{"role": "user", "content": "2+2?"}])
        worker = monarch._replica_generator_config(config, 1)
        assert monarch._with_renderer_stop_policy(worker, renderer).stop_token_ids == (200006,)
        requests.append(_request(config, ids))
    assert requests[0] == requests[1] == requests[2]


@pytest.mark.parametrize("source", ["static", "online"])
def test_draft_launch_rejects_changed_assets_after_preflight(recipe, tiny_factory, source):
    raw, converted = tiny_factory
    config = _typed(recipe, source, training=DSparkConfig(raw_model_path=str(raw)))
    monarch._default_generator_server_spec(config, str(converted))
    tokenizer_file = converted / "tokenizer.json"
    original = tokenizer_file.read_bytes()
    tokenizer_file.write_text('{"other":1}')
    with pytest.raises(ValueError, match="tokenizer assets differ"):
        monarch._default_generator_server_spec(config, str(converted))
    tokenizer_file.write_bytes(original)
    weights = raw / "mtp.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(data)
    with pytest.raises(ValueError, match="original Inkling Mini DSpark weights"):
        monarch._default_generator_server_spec(config, str(converted))


def test_unsupported_servers_never_inherit_mini_dspark(recipe, tmp_path):
    with pytest.raises(ValueError, match="mtp"):
        recipe.model_copy(update={"generator": {"speculative": SpeculativeDecodingConfig(method="mtp")}})
    with pytest.raises(ValueError, match="inkling2_dspark"):
        _typed(kimi_geometry3k.build_config(), "static")
    with pytest.raises(ValueError, match="Mini Base.*speculative"):
        _typed(_image_config(tmp_path), "static")
    static = _typed(recipe, "static")
    retention = {"sleep_level": 2, "sleep_preserve_parameter_names": ["visual.*", "draft.*"]}
    kept = static.model_copy(update={"resources": retention})
    assert monarch._replica_generator_config(kept, 0).factory_sleep_retention
    with pytest.raises(ValueError, match="sleep_level"):
        static.model_copy(update={"resources": {"sleep_level": 2}})
    with pytest.raises(ValueError, match="inkling2_dspark"):
        static.model_copy(update={"generator": {"async_scheduling": True}})


def test_online_requires_training_full_checks_and_calibrated_warm_start(recipe, tmp_path):
    with pytest.raises(ValueError, match="full target verification"):
        _typed(recipe, "online")
    training = DSparkConfig(raw_model_path=str(tmp_path))
    online = _typed(recipe, "online", training=training)
    with pytest.raises(ValueError, match="full target verification"):
        online.model_copy(update={"weights": {"verification_mode": "sampled"}})
    with pytest.raises(ValueError, match="sleep_level"):
        online.model_copy(
            update={"resources": {"sleep_level": 2, "sleep_preserve_parameter_names": ["visual.*", "draft.*"]}}
        )
    warm = DSparkConfig(
        raw_model_path=str(tmp_path), warm_start_path=str(tmp_path / "warm"), warm_start_manifest_sha256="a" * 64
    )
    with pytest.raises(ValueError, match="warm_target_pair_sha256"):
        _typed(recipe, "online", training=warm)
    with pytest.raises(ValueError, match="warm_target_pair_sha256"):
        _typed(recipe, "online", training=training, warm_target_pair_sha256="c" * 64)
    paired = _typed(recipe, "online", training=warm, warm_target_pair_sha256="c" * 64)
    worker = monarch._replica_generator_config(RLConfig.model_validate_json(paired.model_dump_json()), 1)
    assert worker.inkling2_warm_target_pair_sha256 == "c" * 64


def _replica(config, raw, binding, *, failure=None):
    worker = monarch._replica_generator_config(config, 0)
    source = factory_source()
    wire = _ReplicaTransport(worker, factory_worker(raw, source), failure, staged=False)
    wire.service = GeneratorService(
        worker,
        detokenize=lambda _ids: "probe",
        generate_client=VLLMGenerateClient(worker, transport=wire, expert_replay=config.algorithm.expert_replay),
        weight_client=wire,
        sleep_client=wire,
        expert_replay=config.algorithm.expert_replay,
        weights=config.weights,
        dspark_raw_path=str(raw),
        dspark_source=source,
        draft_binding=binding,
    )
    return wire


def test_static_preserves_factory_readback_even_when_a_separate_draft_trains(recipe, snapshots):
    raw, _ = snapshots
    config = _typed(recipe, "static", training=DSparkConfig(raw_model_path=str(raw.parent / "private")))
    with pytest.raises(ValueError, match="controller's draft binding"):
        _replica(config, raw, DraftBinding(raw, "b" * 64, "c" * 64))

    async def run():
        wire = _replica(config, raw, None)
        await wire.service.start()
        await wire.service.pause(mode="wait")
        wire.label = "1"
        wire.checksums = {"only-target-weight": "new"}
        proof = await wire.service.verify_and_resume(1, _receipt(1))
        assert proof.changed == 1 and "draft_pair" not in asdict(proof)
        assert wire.calls.count("draft") == 2 and wire.scan_count == 0
        await wire.service.pause(mode="wait")
        wire.label = "2"
        wire.worker["pid"] += 1
        with pytest.raises(GeneratorVerificationError, match="worker changed"):
            await wire.service.verify_and_resume(2, _receipt(2))
        assert wire.calls.count("resume") == 1

    asyncio.run(run())


def test_factory_worker_cannot_ignore_the_resolved_verification_cap(recipe, snapshots):
    raw, _ = snapshots
    config = _typed(recipe, "static", verify_cap=3)
    wire = _replica(config, raw, None)
    with pytest.raises(GeneratorVerificationError, match="verification schedule"):
        asyncio.run(wire.service.start())
    assert not wire.requests and "resume" not in wire.calls


@pytest.mark.parametrize("fault", [None, "partial", "stale", "restart_drift"])
def test_online_receipt_binds_publication_and_holds_restart_until_rechecked(recipe, snapshots, fault):
    raw, _ = snapshots
    config = _typed(recipe, "online", training=DSparkConfig(raw_model_path=str(raw)), joint_verification=True)
    private = bind_draft_optimizer(config.speculative, config.train.optimizer)
    binding = DraftBinding(raw.parent / "attempt", "b" * 64, private.recipe_sha256)
    with pytest.raises(ValueError, match="controller's draft binding"):
        _replica(config, raw, None)
    receipt = _online_receipt(binding, 1, 1)
    receipt.num_generators = 1

    def committed(verification):
        return dict(
            policy_version=1,
            inkling2_mtp=receipt.draft_export["draft_receipt"],
            weight_receipt=vars(receipt),
            weight_verification=asdict(verification),
        )

    async def run():
        wire = _replica(config, raw, binding, failure=fault)
        await wire.service.start()
        await wire.service.pause(mode="wait")
        wire.label = "1"
        if fault in ("partial", "stale"):
            with pytest.raises(GeneratorVerificationError, match="Invalid single-worker"):
                await wire.service.verify_and_resume(1, receipt)
            assert wire.scan_count == 1 and "resume" not in wire.calls
            return

        published = await wire.service.verify_and_resume(1, receipt)
        assert wire.scan_count == 1 and wire.calls.count("resume") == 1
        saved = committed(published)
        assert binding.validate_barrier(saved, 1) == published.draft_pair
        if fault == "restart_drift":
            saved["weight_verification"]["draft_resident_sha256"] = "f" * 64

        restarted = RLConfig.model_validate_json(config.model_dump_json())
        rebound = bind_draft_optimizer(restarted.speculative, restarted.train.optimizer, saved=binding.recipe_sha256)
        assert rebound.recipe_sha256 == binding.recipe_sha256
        other = _replica(restarted, raw, binding)
        await other.service.start(admission_version=1)
        await _assert_blocked(other, 0)
        other.label = "1"
        pool = GeneratorPool([other.service])

        def check_pair(proof):
            assert other.service._paused and "resume" not in other.calls
            binding.validate_restored_pair(saved, committed(proof), 1)

        if fault == "restart_drift":
            with pytest.raises(ValueError, match="committed checkpoint"):
                await pool.restore(1, receipt, check_pair=check_pair)
            await _assert_blocked(other, 1)
        else:
            restored = await pool.restore(1, receipt, check_pair=check_pair)
            assert restored.draft_pair == published.draft_pair
            assert other.calls.count("resume") == 1
        assert other.scan_count == 1

    asyncio.run(run())
