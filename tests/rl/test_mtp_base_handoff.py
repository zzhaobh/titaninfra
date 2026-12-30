"""A short SFT decoder can warm the Mini Base GRPO trainer without changing serving."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.rl import test_inkling2_mtp_checkpoint as drafts
from tests.rl import test_mini_base_serving as serving
from titaninfra.rl.weights import inkling_base as base
from titaninfra.speculative import checkpoint
from titaninfra.speculative.binding import bind_draft_optimizer

# Reuse the production service fixtures: real Mini keys with tiny HF tensors,
# and a small three-layer draft with native matrix and AdamW optimizer groups.
bundle = serving.bundle
private_draft = drafts.private_draft


def _prepare(bundle, private_draft, *, wrong_target=False, development=False):
    root, options = bundle
    serving._live_bundle(bundle)
    recipe = serving._image_config(root.parent)
    sft = private_draft()
    assert drafts._matrix_update(sft)["mtp/updated"] == 1
    assert sft.commit(1) == 1
    target = checkpoint.hash_target_snapshot(root)
    folder = root.parent / ("draft" if development else "offline-draft")
    manifest = checkpoint.save_sft_draft(
        folder,
        sft,
        source={"target_snapshot_sha256": "e" * 64 if wrong_target else target},
        step=1,
    )
    assert manifest["artifact"] == "decoder_only"
    online = private_draft(
        main=recipe.train.optimizer,
        lr=7e-6,
        warm_start_path=str(folder),
        warm_start_manifest_sha256=manifest["manifest_sha256"],
    )
    cfg = recipe.model_copy(update={"mtp": online.config})
    binding = bind_draft_optimizer(cfg.mtp, cfg.train.optimizer)
    assert binding.recipe_sha256 == online.receipt(0)["recipe_sha256"]
    assert binding.optimizer.name == cfg.train.optimizer.name == "DistMuon"
    assert cfg.algorithm.expert_replay.enabled and cfg.generator == recipe.generator
    assert cfg.generator.image_inputs and cfg.generator.inkling2_dspark is None
    assert cfg.generator.stop_token_ids == (199999,)
    return cfg, sft, online, manifest


def _development(bundle, private_draft, *, fault=None):
    """Keep real HF and decoder exports. Only the short-run training evidence is synthetic."""
    root, options = bundle
    cfg, sft, online, manifest = _prepare(bundle, private_draft, wrong_target=fault == "pair", development=True)
    folder = options["directory"].parent / "development-pair"
    folder.mkdir()
    if fault != "formal":
        (root.parent / "receipt.json").rename(root.parent / "original.json")
    inventory = json.loads((root.parent / "inventory.json").read_bytes())
    for tensor in inventory["tensors"].values():
        del tensor["changed_export"], tensor["changed_master"]
    gate = next(k for k in inventory["tensors"] if "_message_gate." in k)
    probe = inventory["tensors"][gate]
    if fault == "inventory":
        probe["sha256"] = "e" * 64
    shared = {"scope": "fixture", "steps": 1}
    source = base._write(
        folder / "source.json",
        {
            **shared,
            "format": "mini-base-sft-dev-v1",
            "examples": 2,
            "train": {"optimizer": {"name": "DistMuon"}},
            "draft_optimizer": {"name": "DistMuon"},
            "draft_recipe_sha256": manifest["recipe_sha256"],
            "base_revision": base.REVISION,
        },
    )
    fit = base._write(
        folder / "fit.json",
        {
            **shared,
            "format": "mini-base-sft-dev-return-v1",
            "input_sha256": source,
            "hf_index_sha256": inventory["files"][base.INDEX],
            "draft_manifest_sha256": manifest["manifest_sha256"],
        },
    )
    snapshot = checkpoint.hash_target_snapshot(root)
    audit = base._write(
        folder / "audit.json",
        {
            "format": "mini-base-sft-draft-audit-v1",
            "scope": "short SFT, decoder transfer only",
            "status": "verified",
            "missing": [],
            "invalid": [],
            "input_sha256": source,
            "receipt_sha256": fit,
            "supervision": {"updates": 1, "steps": [{"step": 1, "updated": fault != "skipped", "supervised": 5}]},
            "target": {
                "tensors": 1115,
                "snapshot_sha256": snapshot,
                "message_recipe": base.PROFILE,
                "serving_tokenizer_config_sha256": base.ASSETS["tokenizer_config.json"],
                "changed_probes": 1,
                "probes": {gate: {"changed": 1, "shape": probe["shape"], "export_dtype": probe["dtype"]}},
            },
            "draft": {
                "target_snapshot_sha256": snapshot,
                "manifest_sha256": manifest["manifest_sha256"],
                "recipe_sha256": manifest["recipe_sha256"],
                "policy_version": 1,
                "draft_version": 1,
                "tensors": {k: {"elements": v.numel()} for k, v in sft.decoder.state_dict().items()},
            },
        },
    )
    options["receipt_sha256"] = base._write(
        folder / "receipt.json",
        {
            "export_kind": "development_pair",
            "approved": fault == "approved",
            "full_epoch": False,
            "pilot": True,
            "student_revision": base.REVISION,
            "examples": 2,
            "steps": 1,
            "inventory_sha256": base._write(folder / "inventory.json", inventory),
            "audit_sha256": audit,
        },
    )
    return cfg, sft, online, manifest


def _load(online, root):
    loader = SimpleNamespace(initial_load_in_hf=True, initial_load_model_only=True, initial_load_path=str(root))
    online.maybe_warm_start(
        SimpleNamespace(num_completed_steps=0, checkpointer=loader),
        loaded=True,
        hf_path=root,
        checkpoint_step=0,
        restored_state=None,
        resume_from=None,
        base_image=True,
    )


def test_base_target_only_handoff_uses_verified_files_and_fresh_optimizer(bundle, private_draft, monkeypatch):
    root, options = bundle
    cfg, sft, online, manifest = _prepare(bundle, private_draft)
    before = deepcopy(online.state_dict())
    with base.activate(root, **options):
        # The sidecar belongs to the target service. It is not a source of
        # draft weights or a substitute for the actual loaded HF snapshot.
        side, args, _ = base.launch_spec(cfg, cfg.generator_for_replica(), str(root))
        assert args[args.index("--tokenizer") + 1] == side
        assert args[args.index("--hf-config-path") + 1] == side
        assert "--speculative-config" not in args
        assert side != cfg.mtp.raw_model_path
        original = checkpoint._file_receipt

        def count_files(path, **kwargs):
            if path.parent == root:
                pytest.fail("Base worker reread target shard bytes after controller verification")
            return original(path, **kwargs)

        monkeypatch.setattr(checkpoint, "_file_receipt", count_files)
        _load(online, root)
        assert online.sft_warm_start_receipt == manifest
        assert online.receipt(0)["draft_version"] == 0
        drafts._assert_equal_state(online.state_dict(), before | {"decoder": sft.decoder.state_dict()})
        with pytest.raises(ValueError, match="already applied"):
            _load(online, root)
        metrics = drafts._matrix_update(online)
        assert metrics["mtp/updated"] == 1
        assert metrics["mtp/optimizer/muon/base_lr"] == metrics["mtp/optimizer/adamw/lr"] == cfg.mtp.lr
        assert online.commit(1) == 1


@pytest.mark.parametrize(
    "fault,error",
    [
        ("missing", "activated"),
        ("sidecar", "different HF checkpoint"),
        ("replaced", "replaced"),
        ("inventory", "digest for inventory"),
        ("tokenizer", "replaced"),
        ("target", "target snapshot differs"),
    ],
)
def test_base_handoff_rejects_wrong_binding_before_draft_mutation(bundle, private_draft, fault, error):
    root, options = bundle
    _, _, online, _ = _prepare(bundle, private_draft, wrong_target=fault == "target")
    before = deepcopy(online.state_dict())
    with base.activate(root, **options), pytest.MonkeyPatch.context() as monkeypatch:
        path = root
        if fault == "missing":
            monkeypatch.delenv(base.SHA_ENV)
            monkeypatch.delenv(base.PLAN_ENV)
        elif fault == "sidecar":
            path = options["directory"] / "config"
        elif fault == "replaced":
            # Identical bytes would pass a second content-only hash. Refuse
            # a different physical file after the original controller seal.
            shard = root / "model.safetensors"
            other = root.parent / "copy"
            other.write_bytes(shard.read_bytes())
            other.replace(shard)
        elif fault == "inventory":
            item = root.parent / "inventory.json"
            item.write_bytes(item.read_bytes() + b" ")
        elif fault == "tokenizer":
            # This nested Base asset is outside the historical draft hash.
            (root / base.TIKTOKEN).write_bytes(b"foreign tokenizer")
        with pytest.raises(ValueError, match=error):
            _load(online, path)
    assert online.sft_warm_start_receipt is None
    drafts._assert_equal_state(online.state_dict(), before)


def test_development_pair_pins_both_exports_and_starts_fresh(bundle, private_draft):
    root, options = bundle
    cfg, sft, online, manifest = _development(bundle, private_draft)
    before = deepcopy(online.state_dict())
    with pytest.raises(ValueError, match="full-epoch"):
        base._receipt(root.parent / "development-pair" / "hf", options["receipt_sha256"])
    with base.activate(root, **options):
        plan, inventory = base.verified_export(root)
        assert len(inventory["tensors"]) == 1115
        assert plan["development_pair"]["manifest_sha256"] == manifest["manifest_sha256"]
        assert base.verified_receipt_sha256(root) == options["receipt_sha256"]
        control = serving._image_config(root.parent)
        for recipe in (cfg, control):
            _, args, _ = base.launch_spec(recipe, recipe.generator_for_replica(), str(root))
            assert "--speculative-config" not in args
        other = cfg.mtp.model_copy(update={"warm_start_manifest_sha256": "e" * 64})
        with pytest.raises(ValueError, match="paired SFT draft"):
            base.launch_spec(cfg.model_copy(update={"mtp": other}), cfg.generator_for_replica(), str(root))
        _load(online, root)
        drafts._assert_equal_state(online.state_dict(), before | {"decoder": sft.decoder.state_dict()})
        assert drafts._matrix_update(online)["mtp/updated"] == 1
        assert online.commit(1) == 1
        file = root.parent / "draft" / "decoder.safetensors"
        file.write_bytes(file.read_bytes() + b" ")
        with pytest.raises(ValueError, match="draft changed"):
            base.verified_export(root)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("formal", "digest for receipt"),
        ("approved", "pinned Mini Base development pair"),
        ("pair", "draft does not match"),
        ("skipped", "development training evidence"),
        ("inventory", "tensor digest mismatch"),
        ("draft", "weights SHA-256 differs"),
        ("fit", "digest for fit"),
    ],
)
def test_development_pair_rejects_mixed_or_unverified_inputs(bundle, private_draft, fault, error):
    root, options = bundle
    _development(bundle, private_draft, fault=fault)
    if fault == "draft":
        (root.parent / "draft" / "decoder.safetensors").write_bytes(b"wrong decoder")
    elif fault == "fit":
        (options["directory"].parent / "development-pair" / "fit.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match=error):
        base.prepare(root, **options)
    assert not options["directory"].exists()
    assert not base.environment()


def _formal(bundle, private_draft, monkeypatch, *, fault=None, repeat=None, batch_size=16):
    """Exercise the native reader with tiny tensors and a synthetic full-run audit."""
    epochs = 1 if repeat is None else repeat
    examples = 1392 * epochs
    steps = (examples + batch_size - 1) // batch_size
    original, options = bundle
    _, sft, _, _ = _development(bundle, private_draft)
    parent = original.parent
    pilot = parent / "development-pair"
    old = json.loads((pilot / "audit.json").read_bytes())
    trial, folder = parent / "trial", parent / "formal-pair"
    export = trial / "run/export"
    export.mkdir(parents=True)
    folder.mkdir()
    root = original.rename(export / "hf")
    draft = (parent / "draft").rename(export / "draft")
    # Hash the fixture's actual FP32 payload, decoder witnesses and HF shards
    # through the production reader. Only the step labels and history are synthetic.
    path = draft / "manifest.json"
    manifest = json.loads(path.read_bytes()) | {"policy_version": steps, "draft_version": steps}
    data = checkpoint._canonical_json(manifest)
    path.write_bytes(data)
    pin = hashlib.sha256(data).hexdigest()
    observed = {name.removeprefix("decoder."): t for name, t in manifest["tensors"].items()}
    inventory = json.loads((pilot / "inventory.json").read_bytes())
    tensors = inventory["tensors"]
    layout = {k: [t["dtype"], t["shape"], t["frozen"]] for k, t in tensors.items()}
    frozen = {k: t["sha256"] for k, t in tensors.items() if t["frozen"]}
    monkeypatch.setattr(base, "_LAYOUT", base.compact_digest(layout))
    monkeypatch.setattr(base, "_FROZEN", "0" * 64 if fault == "frozen" else base.compact_digest(frozen))
    ids = [f"train:{i}" for i in range(1392)]
    monkeypatch.setattr(base, "_ORDERED_IDS", base.compact_digest(ids))
    ids *= epochs
    if fault == "later_order":
        ids[1392], ids[1393] = ids[1393], ids[1392]
    profile = dict(
        format=base._JOINT if repeat is None else base._JOINT_V2,
        base_revision=base.REVISION,
        scope="subset1392",
        steps=steps,
        examples=examples,
        ordered_ids_sha256=base.compact_digest(ids),
    )
    if fault == "order":
        ids.reverse()
    batches, rows = [], []
    for i, start in enumerate(range(0, examples, batch_size)):
        members = ids[start : start + batch_size]
        indices = range(start, start + len(members))
        counts = [1953415 // 1392 + (j % 1392 < 1953415 % 1392) for j in indices]
        lengths = [2113826 // 1392 + (j % 1392 < 2113826 % 1392) for j in indices]
        batch = dict(sample_ids=members, supervised=sum(counts), input=sum(lengths))
        if repeat is not None:
            batch.update(step=i + 1, supervised_per_sample=counts, input_per_sample=lengths)
        batches.append(batch)
        rows.append(dict(step=i + 1, supervised=sum(counts), updated=not (i == 73 and fault == "skipped")))
    train = {
        "optimizer": {"name": "DistMuon", "muon_lr": 5e-6, "lr": 5e-6},
        "initial_load_path": "/original",
        "initial_load_in_hf": True,
        "freeze_params": ["vision_encoder"],
        "speculative": {"raw_model_path": "/factory"},
    }
    spec = {
        **profile,
        "base": "/original",
        "draft": "/factory",
        "batches": batches,
        "train": train,
        "draft_optimizer": {"name": "AdamW" if fault == "optimizer" else "DistMuon", "muon_lr": 1e-5, "lr": 1e-5},
        "draft_recipe_sha256": manifest["recipe_sha256"],
    }
    supervision = {"updates": steps, "steps": rows}
    if repeat is not None:
        from tests.test_mtp_matrix import _config
        from titaninfra.config import inkling2_loop_settings

        target = _config().model_copy(
            update={
                "muon_lr": 1e-5,
                "lr": 5e-6,
                "layer_lr_overrides": inkling2_loop_settings("Mini").layer_lr_overrides,
            }
        )
        bound = bind_draft_optimizer(sft.config, target)
        assert bound.recipe_sha256 == manifest["recipe_sha256"]
        train.update(
            initial_load_model_only=True,
            shuffle=False,
            local_batch_size=2,
            global_batch_size=batch_size,
            seq_len=3840,
            optimizer=target.model_dump(mode="json"),
            speculative=sft.config.model_dump(mode="json") | {"raw_model_path": "/factory"},
        )
        spec.update(
            model={"dp_shard": 8, "dp_replicate": 1},
            stream={"repeat": float(epochs), "pack_strategy": "no_pack"},
            draft_optimizer=bound.optimizer.model_dump(mode="json"),
            rates=[
                {
                    "lr/Inkling2DistMuon/0": 1e-5 * k,
                    "lr/Inkling2DistMuon/1": 5e-6 * k,
                    "lr/AdamW/0": 5e-6 * k,
                    "lr/AdamW/1": 2.5e-6 * k,
                }
                for k in (1 - i / steps for i in range(steps))
            ],
        )
        supervision["optimizer"] = {
            "mtp/optimizer/muon/base_lr": sft.config.lr,
            "mtp/optimizer/adamw/lr": sft.config.lr,
        }
        applied = [
            {
                **{k: b[k] for k in ("step", "sample_ids", "input", "supervised")},
                "rates": dict(rates),
                "loss": 1.0,
            }
            for b, rates in zip(batches, spec["rates"], strict=True)
        ]
        if repeat == 4:
            for b, update in zip(batches, applied, strict=True):
                size = len(b["sample_ids"])
                segments = {"thinking": b["supervised"] - 3 * size, "answer": 2 * size, "stop": size}
                b["segment_counts"] = segments
                update["segment_counts"] = dict(segments)
        if fault == "repeat":
            spec["stream"]["repeat"] = 3.5
        elif fault == "batch":
            train["global_batch_size"] *= 2
        elif fault == "layout":
            # Identical source IDs and token totals do not prove packed update membership.
            spec["stream"]["pack_strategy"] = "full_sample"
        elif fault == "segment_swap":
            # Preserve both the total and the number of stops on the first crossing.
            applied[43]["segment_counts"]["thinking"] += 1
            applied[43]["segment_counts"]["answer"] -= 1
        elif fault == "missing_segments":
            del batches[43]["segment_counts"], applied[43]["segment_counts"]
        elif fault == "step_loss":
            applied[130]["loss"] += 1
        elif fault == "later_mask":
            counts = batches[-1]["supervised_per_sample"]
            counts[0] += 1
            counts[1] -= 1
        elif fault == "resume":
            train["initial_load_model_only"] = False
        elif fault == "warm_draft":
            train["speculative"].update(warm_start_path="/previous", warm_start_manifest_sha256="a" * 64)
        elif fault == "target_lr":
            applied[-1]["rates"]["lr/Inkling2DistMuon/1"] *= 2
        elif fault == "target_groups":
            train["optimizer"]["muon_lr"] *= 2
        elif fault == "applied_order":
            applied[43]["sample_ids"] = batches[44]["sample_ids"]
        elif fault == "draft_lr":
            supervision["optimizer"]["mtp/optimizer/adamw/lr"] *= 2
        elif fault == "draft_policy":
            spec["draft_optimizer"]["muon_momentum"] = 0.8
    elif fault == "changed_lr":
        train["optimizer"]["muon_lr"] *= 2
    source = base._write(trial / "input.json", spec)
    exposure = {} if repeat is None else {k: profile[k] for k in ("scope", "examples", "ordered_ids_sha256")}
    if fault == "fit_order":
        exposure["ordered_ids_sha256"] = base._ORDERED_IDS
    fit = base._write(
        trial / "receipt.json",
        {
            **exposure,
            "format": base._JOINT if fault == "mixed_version" else profile["format"],
            "steps": steps,
            "input_sha256": source,
            "hf_index_sha256": inventory["files"][base.INDEX],
            "draft_manifest_sha256": pin,
            "rank_sha256": [f"{i:064x}" for i in range(8)],
        },
    )
    probes = old["target"]["probes"]
    for i, item in enumerate(old["draft"]["tensors"].values()):
        item.update(group="muon" if i < 29 else "adamw", changed=1)
    if fault == "gate":
        next(iter(probes.values()))["changed"] = 0
        probes[base._QUERY] = {"shape": tensors[base._QUERY]["shape"], "changed": 1, "export_dtype": "torch.float32"}
    receipt = {
        **profile,
        "input_sha256": source,
        "fit_sha256": fit,
        "inventory_sha256": base._write(folder / "inventory.json", inventory),
        "input_audit": base._input_audit(inventory),
        "model_sha256": base.compact_digest(inventory["files"]),
        "target_snapshot_sha256": old["target"]["snapshot_sha256"],
        "target_probes": {"probes": probes, "changed_probes": 1},
        "history": {
            "draft": supervision,
            "loss_tokens": 1953415 * epochs,
            "input_tokens": 2113826 * epochs,
            "weighted_loss": 1.0,
        },
        "draft": {
            **old["draft"],
            "manifest_sha256": pin,
            "policy_version": steps,
            "draft_version": steps - 1 if fault == "version" else steps,
            "changed_by_group": {"muon": 29, "adamw": 0 if fault == "draft_group" else 26},
        },
        "draft_reload": {
            "tensors": len(observed),
            "sha256": "a" * 64 if fault == "readback" else base.compact_digest(observed),
        },
    }
    if fault == "pilot":
        receipt["pilot"] = True
    if repeat is not None and fault != "missing_updates":
        receipt["history"]["updates"] = applied
    formal_options = options | {"receipt_sha256": base._write(folder / "pair.json", receipt)}
    return root, formal_options, sft, pin


@pytest.mark.parametrize(("repeat", "batch_size", "steps"), [(None, 16, 87), (4, 32, 174), (1, 32, 44)])
def test_formal_pair_reloads_native_decoder_without_claiming_master_comparisons(
    bundle, private_draft, monkeypatch, repeat, batch_size, steps
):
    root, options, sft, pin = _formal(bundle, private_draft, monkeypatch, repeat=repeat, batch_size=batch_size)
    # The sibling pilot uses the same tiny target. Its receipt still cannot open formal B.
    with pytest.raises(ValueError, match="digest for pair"):
        base.prepare(root, **bundle[1])
    control = serving._image_config(root.parent)
    online = private_draft(
        main=control.train.optimizer, warm_start_path=str(root.parent / "draft"), warm_start_manifest_sha256=pin
    )
    cfg = control.model_copy(update={"speculative": online.config})
    before = deepcopy(online.state_dict())
    with base.activate(root, **options):
        plan, inventory = base.verified_export(root)
        assert "development_pair" not in plan and plan["formal_pair"]["manifest_sha256"] == pin
        assert all("changed_master" not in t for t in inventory["tensors"].values())
        with pytest.raises(ValueError, match="requires the paired SFT draft"):
            base.launch_spec(control, control.generator_for_replica(), str(root))
        _, args, _ = base.launch_spec(cfg, cfg.generator_for_replica(), str(root))
        assert "--speculative-config" not in args
        _load(online, root)
        assert online.sft_warm_start_receipt["draft_version"] == steps
        drafts._assert_equal_state(online.state_dict(), before | {"decoder": sft.decoder.state_dict()})


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("pilot", "pinned formal"),
        ("order", "formal training evidence"),
        ("skipped", "formal training evidence"),
        ("optimizer", "formal training evidence"),
        ("changed_lr", "formal training evidence"),
        ("draft_group", "formal training evidence"),
        ("gate", "formal training evidence"),
        ("frozen", "formal training evidence"),
        ("version", "formal draft does not match"),
        ("readback", "decoder readback differs"),
    ],
)
def test_formal_pair_rejects_incomplete_or_mixed_evidence(bundle, private_draft, monkeypatch, fault, reason):
    root, options, _, _ = _formal(bundle, private_draft, monkeypatch, fault=fault)
    with pytest.raises(ValueError, match=reason):
        base.prepare(root, **options)
    assert not options["directory"].exists()
    assert not base.environment()


@pytest.mark.parametrize(
    "fault",
    [
        "later_order",
        "fit_order",
        "later_mask",
        "repeat",
        "batch",
        "layout",
        "segment_swap",
        "missing_segments",
        "step_loss",
        "resume",
        "warm_draft",
        "target_lr",
        "target_groups",
        "missing_updates",
        "applied_order",
        "draft_lr",
        "draft_policy",
        "mixed_version",
        "skipped",
    ],
)
def test_formal_v2_rejects_resealed_inconsistent_exposures_or_owners(bundle, private_draft, monkeypatch, fault):
    root, options, _, _ = _formal(bundle, private_draft, monkeypatch, repeat=4, batch_size=32, fault=fault)
    with pytest.raises(ValueError, match="formal"):
        base.prepare(root, **options)
    assert not options["directory"].exists()
    assert not base.environment()
