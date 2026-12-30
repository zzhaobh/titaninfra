"""CPU DCP coverage for archived settings that used to have no effect."""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.checkpointing import TitanInfraCheckpointManager
from titaninfra.checkpointing.execution import bind_execution, check_execution
from titaninfra.engine.pretrain import build_model_spec


@dataclass
class _Progress:
    step: int = 0

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, fields):
        self.step = fields["step"]


@contextmanager
def _manager(folder, model, **options):
    params = torch.nn.Linear(2, 1)
    progress = _Progress()
    config = TitanInfraCheckpointManager.Config(
        folder=str(folder), interval=1, keep_latest_k=0, last_save_model_only=False, **options
    )
    manager = config.build(
        model_parts=[params], optimizers=_Progress(), lr_schedulers=_Progress(), ema=None,
        extra_states={"train_state": progress}, sd_adapter=None,
    )
    engine = SimpleNamespace(checkpointer=manager)
    try:
        if model.family in {"qwen2_5", "gemma4"}:
            engine.model_config = build_model_spec(model, make_test_train_config(data_loading="full_preload"))
        if model.moe_aux_loss_coeff:
            from titaninfra.data.loss import WeightedCELoss
            from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

            router = torch.nn.Module()
            router.num_experts = 2
            router.tokens_per_expert_E = torch.zeros(2)
            router.gate = torch.nn.Linear(2, 2)
            router.score_func = torch.sigmoid
            layer = SimpleNamespace(feed_forward=SimpleNamespace(router=router))
            engine._moe_aux_plugin = MoEAuxLossPlugin(
                [SimpleNamespace(layers={"0": layer})], coeff=model.moe_aux_loss_coeff, aux_scope="sequence"
            )
            engine.loss_fn = WeightedCELoss(torch.nn.CrossEntropyLoss())
            engine.loss_fn.set_aux_loss_source(engine._moe_aux_plugin)
        bind_execution(engine, model)
        yield manager, params, progress
    finally:
        if hasattr(engine, "_moe_aux_plugin"):
            engine._moe_aux_plugin.remove_hooks()
        manager.close()


def _save(folder, model, step=1):
    with _manager(folder, model) as (writer, params, progress):
        progress.step = step
        assert writer.save(step, last_step=step == 2)
        return params.weight.detach().clone()


@pytest.mark.parametrize(
    ("family", "field", "legacy", "active", "other"),
    [
        ("qwen2_5", "attn_backend", "flex", "varlen", None),
        ("gemma4", "moe_top_k", 4, 2, 1),
        ("deepseek_v3", "moe_aux_loss_coeff", None, 0.13, 0.15),
        ("deepseek_v4", "moe_aux_loss_coeff", 0.0, 0.13, 0.15),
    ],
)
def test_full_restore_preserves_historical_defaults_and_rejects_both_directions(
    tmp_path, family, field, legacy, active, other
):
    default = make_test_model_config(name=f"{family}/debugmodel", **{field: legacy})
    changed = default.model_copy(update={field: active})
    for step, model, mismatch in [(1, default, changed), (2, changed, default)]:
        expected = _save(tmp_path, model, step)
        selected = tmp_path / f"step-{step}"
        keys = dcp.FileSystemReader(selected).read_metadata().state_dict_metadata
        tags = [key for key in keys if key.startswith("train_state.titaninfra_execution_")]
        assert len(tags) == int(step == 2)
        # An elastic mesh change modifies model_sha256 but preserves the effect.
        elastic = model.model_copy(update={"dp_replicate": 2})
        with _manager(tmp_path, elastic, load_only=True) as (reader, params, progress):
            assert reader.load(step=step)
            assert progress.step == step
            torch.testing.assert_close(params.weight, expected, rtol=0, atol=0)
        with _manager(tmp_path, mismatch) as (reader, params, progress):
            before = params.weight.detach().clone()
            with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
                reader.load(step=step)
            assert progress.step == 0
            torch.testing.assert_close(params.weight, before, rtol=0, atol=0)
    with _manager(tmp_path, default) as (reader, _, progress):
        # Verify the explicitly selected step, never another step from this folder.
        assert reader.load(step=1) and progress.step == 1
        with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
            reader.load()
        assert progress.step == 1
    if other is not None:
        with _manager(tmp_path, changed.model_copy(update={field: other})) as (reader, _, _):
            with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
                reader.load()


def test_only_actual_weight_imports_bypass_a_mismatched_execution(tmp_path):
    original = make_test_model_config(name="qwen2_5/debugmodel")
    changed = original.model_copy(update={"attn_backend": "varlen"})
    root = tmp_path / "source"
    weight = _save(root, original)
    seed = dict(initial_load_path=str(root / "step-1"), initial_load_model_only=True)
    with _manager(tmp_path / "empty", changed, **seed) as (reader, params, progress):
        assert reader.load()
        assert progress.step == 0
        torch.testing.assert_close(params.weight, weight, rtol=0, atol=0)
    for options in (
        seed,  # an existing full folder step wins over an explicit seed
        {"exclude_from_loading": ["train_state"]},
        {"exclude_from_loading": ["train_state", "optimizer", "lr_scheduler"]},
    ):
        with _manager(root, changed, **options) as (reader, _, _):
            with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
                reader.load()


def test_default_snapshot_keeps_original_keys_and_checks_metadata_once(tmp_path, monkeypatch):
    model = make_test_model_config(name="qwen2_5/debugmodel")
    _save(tmp_path, model)
    keys = dcp.FileSystemReader(tmp_path / "step-1").read_metadata().state_dict_metadata
    assert {key for key in keys if key.startswith("train_state.")} == {"train_state.step"}
    reads = []
    original = dcp.FileSystemReader.read_metadata

    def observe(reader, *args, **kwargs):
        reads.append(reader.checkpoint_id)
        return original(reader, *args, **kwargs)

    monkeypatch.setattr(dcp.FileSystemReader, "read_metadata", observe)
    monkeypatch.setattr(dcp.FileSystemReader, "read_data", lambda *args: pytest.fail("read mismatched shards"))
    with _manager(tmp_path, model.model_copy(update={"attn_backend": "varlen"})) as (reader, _, _):
        with pytest.raises(dcp.CheckpointException, match="Checkpoint model execution"):
            reader.load()
    assert list(map(str, reads)) == [str(tmp_path / "step-1")]


def test_invalid_global_metadata_cannot_fall_back_to_another_snapshot(tmp_path, monkeypatch):
    model = make_test_model_config(name="gemma4/debugmodel", moe_top_k=1)
    _save(tmp_path, model)
    step = tmp_path / "step-1"
    (step / "__0.metadata").write_bytes((step / ".metadata").read_bytes())
    (step / ".metadata").write_bytes(b"broken")
    monkeypatch.setattr(dcp.FileSystemReader, "read_data", lambda *args: pytest.fail("read shards"))
    with _manager(tmp_path, model) as (reader, _, progress):
        with pytest.raises(dcp.CheckpointException, match="global metadata read failed"):
            reader.load()
        assert not progress.step


def test_reserved_execution_metadata_must_be_unique_and_typed():
    key = "train_state.titaninfra_execution_a"
    saved = {key: dcp.BytesStorageMetadata()}
    check_execution(saved, "a")
    for invalid in ({key: object()}, {**saved, key + "b": dcp.BytesStorageMetadata()}):
        with pytest.raises(ValueError, match="Checkpoint model execution"):
            check_execution(invalid, "a")


@pytest.mark.parametrize("backend", ["titaninfra", "torchtitan"])
def test_dist_muon_cannot_hide_an_independent_execution_choice(monkeypatch, backend):
    from titaninfra.config import _decoder

    default = make_test_model_config(name="qwen2_5/debugmodel")
    changed = default.model_copy(update={"attn_backend": "varlen"})
    engine = SimpleNamespace(
        checkpointer=SimpleNamespace(_execution_tag=None),
        model_config=build_model_spec(changed, make_test_train_config(data_loading="full_preload")),
    )
    model_tag = bind_execution(engine, changed)
    assert model_tag
    # Simulate a second adapter with both capabilities. Merely declaring
    # matrix support must not change the active model's recovery identity.
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: "mla_kda")
    engine.checkpointer = SimpleNamespace(_execution_tag=None)
    assert bind_execution(engine, changed) == model_tag

    optimizer_tag = f"dist_muon_mla_kda_{backend}_" + "a" * 64
    engine.optim = SimpleNamespace(optimizers=SimpleNamespace(dist_muon_execution_tag=optimizer_tag))
    engine.checkpointer = SimpleNamespace(_execution_tag=None)
    with pytest.raises(ValueError, match="model execution and DistMuon"):
        bind_execution(engine, changed)
    assert engine.checkpointer._execution_tag is None
    engine.model_config = build_model_spec(default, make_test_train_config(data_loading="full_preload"))
    assert bind_execution(engine, default) == optimizer_tag


def test_grain_rejects_an_incompatible_full_header_before_loading_state(tmp_path, monkeypatch):
    from titaninfra.checkpointing import grain

    model = make_test_model_config(name="qwen2_5/debugmodel", attn_backend="varlen")
    _save(tmp_path, model)
    monkeypatch.setattr(dcp, "load", lambda *a, **k: pytest.fail("read state before header admission"))
    with pytest.raises(ValueError, match="Checkpoint model execution"):
        grain.header(tmp_path / "step-1")
