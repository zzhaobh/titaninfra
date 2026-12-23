"""Native Mini single-split worker contract, independent of an installed vLLM."""

import sys
from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.backends.vllm import inkling2_decode_split as split


class Attention:
    def __init__(self, local, *, fail_install=False):
        self.is_local = local
        self.fail_install = fail_install

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "_plan_decode" and self.fail_install:
            raise RuntimeError("planner install failed")

    def _plan_decode(self, native_split, tokens):
        return (1, tokens, native_split) if native_split else (0, 0, 0)


class Mini:
    inkling_bf16 = True

    def __init__(self):
        self.text_config = SimpleNamespace(hidden_size=2304, num_hidden_layers=24, n_routed_experts=128)
        self.layers = [SimpleNamespace(attn=Attention(i % 2 == 0)) for i in range(24)]

    def get_language_model(self):
        return SimpleNamespace(model=SimpleNamespace(layers=self.layers))


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.models.inkling2.nvidia.attention", SimpleNamespace(Inkling2Attention=Attention)
    )
    monkeypatch.setitem(
        sys.modules, "titaninfra.rl.backends.vllm.inkling2_rl.model", SimpleNamespace(Inkling2LoopForRL=Mini)
    )
    monkeypatch.setattr(split, "version", lambda package: "0.35.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    model = Mini()
    return SimpleNamespace(
        model=model,
        model_runner=SimpleNamespace(get_model=lambda: model),
        model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=True),
        parallel_config=SimpleNamespace(world_size=1, tensor_parallel_size=1),
        device=torch.device("cuda:0"),
    )


def test_patch_read_restore_keeps_fallback_and_records_actual_splits(worker):
    assert split.worker_decode_split(worker, True) == 24
    idle = split.read_decode_split(worker)
    assert idle["restored"] is False and all(row["calls"] == 0 for row in idle["layers"])
    for layer in worker.model.layers:
        assert layer.attn._plan_decode(0, 3) == (0, 0, 0)
        assert layer.attn._plan_decode(5, 3) == (1, 3, 1)
        assert layer.attn._plan_decode(1, 3) == (1, 3, 1)

    running = split.read_decode_split(worker)
    split.validate_split_evidence(running, restored=False, require_effective=True)
    assert split.read_decode_split(worker) == running
    for hist in running["effective_splits_by_kind"].values():
        assert hist == {"0": 12, "1": 24}
    for hist in running["native_splits_by_kind"].values():
        assert hist == {"0": 12, "5": 12, "1": 12}

    restored = split.worker_decode_split(worker, False)
    assert restored == {**running, "restored": True}
    split.validate_split_evidence(restored, require_effective=True)
    for layer in worker.model.layers:
        assert "_plan_decode" not in vars(layer.attn)
        assert layer.attn._plan_decode(5, 3) == (1, 3, 5)
    with pytest.raises(ValueError, match="not installed"):
        split.read_decode_split(worker)


@pytest.mark.parametrize("fault", ["vllm", "arch", "dtype", "graph", "tp", "wrong_model", "alias"])
def test_install_rejects_unsupported_worker_before_patching(worker, monkeypatch, fault):
    if fault == "vllm":
        monkeypatch.setattr(split, "version", lambda _package: "0.35.1")
    elif fault == "arch":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    elif fault == "dtype":
        worker.model_config.dtype = torch.float16
    elif fault == "graph":
        worker.model_config.enforce_eager = False
    elif fault == "tp":
        worker.parallel_config.tensor_parallel_size = 2
    elif fault == "wrong_model":
        worker.model.text_config.n_routed_experts = 256
    else:
        worker.model.layers[-1].attn = worker.model.layers[0].attn
    with pytest.raises(ValueError, match="native vLLM|distinct native target"):
        split.install_decode_split(worker)
    assert all("_plan_decode" not in vars(layer.attn) for layer in worker.model.layers)


def test_partial_install_rolls_back_all_owned_changes(worker):
    worker.model.layers[8].attn.fail_install = True
    with pytest.raises(RuntimeError, match="planner install failed"):
        split.install_decode_split(worker)
    assert all("_plan_decode" not in vars(layer.attn) for layer in worker.model.layers)
    with pytest.raises(ValueError, match="not installed"):
        split.read_decode_split(worker)


def test_install_and_restore_never_delete_a_foreign_override(worker):
    attn = worker.model.layers[0].attn

    def foreign(_md, _tokens):
        return 0, 0, 0

    attn._plan_decode = foreign
    with pytest.raises(ValueError, match="existing target planner"):
        split.install_decode_split(worker)
    assert attn._plan_decode is foreign
    del attn._plan_decode
    split.install_decode_split(worker)
    with pytest.raises(ValueError, match="existing target planner"):
        split.install_decode_split(worker)
    attn._plan_decode = foreign
    with pytest.raises(ValueError, match="changed while installed"):
        split.read_decode_split(worker)
    with pytest.raises(ValueError, match="changed while installed"):
        split.restore_decode_split(worker)
    assert attn._plan_decode is foreign
    assert all("_plan_decode" not in vars(layer.attn) for layer in worker.model.layers[1:])


def test_evidence_checks_effective_mapping_and_accepts_legacy_trace(worker):
    split.install_decode_split(worker)
    for layer in worker.model.layers:
        layer.attn._plan_decode(6, 2)
    evidence = split.restore_decode_split(worker)
    evidence["layers"][0]["effective_splits"] = {"0": 1}
    with pytest.raises(ValueError, match="inconsistent effective"):
        split.validate_split_evidence(evidence)
    for row in evidence["layers"]:
        del row["effective_splits"]
    del evidence["effective_splits_by_kind"]
    split.validate_split_evidence(evidence)
    with pytest.raises(ValueError, match="inconsistent effective"):
        split.validate_split_evidence(evidence, require_effective=True)


@pytest.mark.parametrize("native", [None, 0, 1])
def test_live_read_allows_idle_fallback_and_native_single_split(worker, native):
    split.install_decode_split(worker)
    if native is not None:
        for layer in worker.model.layers:
            layer.attn._plan_decode(native, 3)
    evidence = split.read_decode_split(worker)
    split.validate_split_evidence(evidence, restored=False, require_intervention=False)
    with pytest.raises(ValueError, match="planner call evidence|multi-split intervention"):
        split.validate_split_evidence(evidence, restored=False)
    evidence["layers"][0]["effective_splits"]["1"] = 2
    with pytest.raises(ValueError, match="inconsistent effective"):
        split.validate_split_evidence(evidence, restored=False, require_intervention=False)


def test_live_read_requires_both_layer_kinds_even_when_idle(worker):
    split.install_decode_split(worker)
    evidence = split.read_decode_split(worker)
    for row in evidence["layers"]:
        row["kind"] = "local"
    with pytest.raises(ValueError, match="layer kind coverage"):
        split.validate_split_evidence(evidence, restored=False, require_intervention=False)
