"""Run an ordinary detached Mini update and restart without the RL package."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
_BLOCKED = ("titaninfra.rl", "monarch", "vllm")
_HIDDEN, _VOCAB = 2304, 16


def test_supervised_draft_without_rl(tmp_path: Path) -> None:
    """A new interpreter must reach the last assertion, even if imports are optional."""
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), str(tmp_path)],
        cwd=_ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONOPTIMIZE": "", "OMP_NUM_THREADS": "1"},
        check=True,
        timeout=120,
    )
    assert (tmp_path / "completed").read_text() == "2"


def _blocked(name: str) -> bool:
    return any(name == root or name.startswith(root + ".") for root in _BLOCKED)


class _NoRL:
    def __init__(self) -> None:
        self.attempts: list[str] = []

    def find_spec(self, fullname, path=None, target=None):
        if _blocked(fullname):
            self.attempts.append(fullname)
            raise AssertionError(f"ordinary MTP imported {fullname}")


def _write_assets(root: Path) -> dict[str, str]:
    """Keep the true tap width, visit order and Markov head, with narrow inner projections."""
    import torch
    from safetensors.torch import save_file

    from titaninfra.speculative.dspark import Inkling2DSparkDecoder

    text = dict(
        hidden_size=_HIDDEN,
        num_hidden_layers=24,
        vocab_size=_VOCAB,
        unpadded_vocab_size=_VOCAB - 1,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        loop_config=dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False),
    )
    mtp = dict(
        hidden_size=_HIDDEN,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=8,
        max_position_embeddings=64,
        torch_dtype="bfloat16",
        q_bias=False,
        o_bias=False,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        local_layer_ids=[0, 2],
        sliding_window_size=32,
        block_size=8,
        markov_rank=2,
        markov_head_type="rnn_hidden",
        target_layer_ids=[5, 23, 41, 48],
    )
    config = root / "config.json"
    config.write_text(json.dumps(dict(model_type="inkling2_loop", text_config=text, mtp_config=mtp)))
    state = Inkling2DSparkDecoder(mtp, text).bfloat16().state_dict()
    # The wire format stores the Markov fusion row after the three layer rows.
    state["fuse_weight"] = torch.cat((state["fuse_weight"], state.pop("markov_head.fuse_weight")[None]))
    raw = root / "mtp.safetensors"
    save_file(state, raw, metadata={"format": "pt"})
    return {
        "MINI_DRAFT_SHA256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "MINI_CONFIG_SHA256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }


def _missing_grain_state(root: Path, train) -> None:
    """Reach the lazy Grain recipe digest lookup before any checkpoint I/O."""
    import pytest
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer

    from titaninfra.checkpointing.grain import Selection, Transaction
    from titaninfra.config.train import resolve_lr_schedule

    group = SimpleNamespace(agree=lambda call: call(), leader=lambda call: call())
    schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=train.steps))
    owner = SimpleNamespace(
        engine=SimpleNamespace(checkpointer=SimpleNamespace(folder=root, states={})),
        dataloader=SimpleNamespace(group=group, cfg=SimpleNamespace(calibration=0)),
        output=SimpleNamespace(identity=SimpleNamespace(run_id="boundary")),
        config=SimpleNamespace(
            training=SimpleNamespace(steps=train.steps), optim=SimpleNamespace(lr_scheduler=schedule)
        ),
    )
    with pytest.raises(ValueError, match="requires a checkpointed draft"):
        Transaction(owner, Selection(), train)


def _update(target, runtime, version: int) -> None:
    import pytest
    import torch

    positions = torch.tensor([0, 1, 2, 0, 1, -1])
    padding = positions < 0
    target.zero_grad(set_to_none=True)
    with runtime.capture(target, version):
        runtime.record(
            labels=torch.tensor([1, 2, 3, 4, 5, -100]),
            positions=positions,
            padding_mask=padding,
            loss_weights=torch.tensor([1.0, 0.5, 1.0, 1.0, 0.25, 0.0]),
            mtp_target_mask=~padding,
        )
        h = target.tok_embeddings(torch.tensor([0, 1, 2, 0, 4, 0])).bfloat16()
        target.forward_embeddings(h, positions, {}, padding_mask=padding).float().mean().backward()
    grad = target.tok_embeddings.weight.grad.clone()
    shared = dict(
        embed_weight=target.tok_embeddings.weight,
        embed_norm_weight=target.embed_norm.weight,
        lm_head_weight=target.lm_head.weight,
    )
    seen = []

    def observe(module, args, kwargs):
        assert kwargs.keys() == shared.keys()
        assert all(not kwargs[k].requires_grad and torch.equal(kwargs[k], v) for k, v in shared.items())
        seen.append(args[0].anchor_ids.numel())

    with runtime.draft.decoder.register_forward_pre_hook(observe, with_kwargs=True):
        metrics = runtime.update(target, version)
    assert sum(seen) == 3
    assert [metrics[f"mtp/depth-{i}/count"] for i in range(1, 8)] == [3, 1, 0, 0, 0, 0, 0]
    assert metrics["mtp/updated"] == 1 and 0 < metrics["mtp/loss"] < float("inf")
    assert torch.equal(target.tok_embeddings.weight.grad, grad)
    assert target.embed_norm.weight.grad is target.lm_head.weight.grad is None
    with pytest.raises(RuntimeError, match="committed"):
        runtime.state_dict()
    assert runtime.commit(version + 1) == version + 1


def _restart(root: Path, config) -> None:
    import pytest
    import torch
    import torch.distributed.checkpoint as dcp
    from torch import nn

    from tests.rl.test_inkling2_draft_taps import _Backbone
    from titaninfra.checkpointing.grain import _check_draft_header
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.speculative import checkpoint, draft

    def initialize():
        runtime = SupervisedDraft(config, grain=True)
        assert isinstance(runtime.draft, draft.DetachedDraft)
        rng = torch.get_rng_state()
        runtime.initialize(torch.device("cpu"))
        assert torch.equal(torch.get_rng_state(), rng)
        return runtime

    # Reuse the native Mini loop fixture. Only its target blocks are tiny stand-ins.
    target = _Backbone()
    target.tok_embeddings = nn.Embedding(_VOCAB, _HIDDEN)
    target.embed_norm = nn.RMSNorm(_HIDDEN)
    target.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias=False)
    initial = deepcopy(target.state_dict())
    runtime = initialize()
    optimizer = runtime.draft.optimizer
    assert isinstance(optimizer, torch.optim.AdamW)
    owned = {p for group in optimizer.param_groups for p in group["params"]}
    assert owned == set(runtime.draft.decoder.parameters()) and owned.isdisjoint(target.parameters())
    before = runtime.draft.decoder.markov_head.hidden_out.bias.detach().clone()
    _update(target, runtime, 0)
    saved = deepcopy(runtime.state_dict())
    assert set(saved) == {"decoder", "adamw", "identity", "versions"}
    assert saved["versions"].tolist() == [1, 1]
    assert not torch.equal(saved["decoder"]["markov_head.hidden_out.bias"], before)
    assert len(saved["adamw"]["state"]) == len(owned)
    assert all(slot["step"].item() == 1 for slot in saved["adamw"]["state"].values())
    torch.testing.assert_close(target.state_dict(), initial, atol=0, rtol=0)

    info = {"step": 1, "schedule": {"inkling2_mtp": checkpoint.draft_recipe_sha256(config)}}
    _check_draft_header(saved, info)
    with pytest.raises(ValueError, match="version"):
        _check_draft_header(saved, {**info, "step": 2})
    path = root / "step-1"
    dcp.save({"inkling2_mtp": runtime}, checkpoint_id=path, no_dist=True)
    _update(target, runtime, 1)
    restored = initialize()
    dcp.load({"inkling2_mtp": restored}, checkpoint_id=path, no_dist=True)
    torch.testing.assert_close(restored.state_dict(), saved, rtol=0, atol=0)
    _update(target, restored, 1)
    torch.testing.assert_close(restored.state_dict(), runtime.state_dict(), rtol=0, atol=0)
    assert restored.receipt(2)["draft_version"] == 2
    saved["identity"][0] ^= 1
    with pytest.raises(ValueError, match="recipe"):
        initialize().load_state_dict(saved)


def _probe(root: Path) -> None:
    from titaninfra.config import MTPConfig, TrainConfig
    from titaninfra.config.mtp import validate_mtp_assets

    validate_mtp_assets(None)
    validate_mtp_assets(MTPConfig())
    assert "titaninfra.speculative.draft" not in sys.modules
    config = MTPConfig(raw_model_path=str(root), anchors_per_microbatch=4, anchor_chunk_size=4)

    import pytest
    import torch

    from tests.grain_train_support import recipe
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.speculative import checkpoint, draft

    torch.manual_seed(41)
    train = recipe(steps=2, mtp=config)
    assert TrainConfig.model_validate_json(train.model_dump_json()).mtp == config
    with pytest.raises(ValueError, match="mtp.raw_model_path"):
        validate_mtp_assets(config)
    pins = _write_assets(root)
    validate_mtp_assets(config)
    # The tiny fixture must fail the actual release pins. Replace only the two
    # pinned digests in this process, leaving the reader and inventory checks live.
    with pytest.raises(ValueError, match="config SHA-256"):
        SupervisedDraft(config).initialize(torch.device("cpu"))
    with patch.multiple(checkpoint, **pins), patch.multiple(draft, **pins):
        raw = root / "mtp.safetensors"
        payload = raw.read_bytes()
        raw.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            SupervisedDraft(config).initialize(torch.device("cpu"))
        raw.write_bytes(payload)
        _missing_grain_state(root, train)
        _restart(root, config)


if __name__ == "__main__":
    sys.path.insert(0, str(_ROOT))
    assert __debug__ and "titaninfra" not in sys.modules
    assert not any(_blocked(name) for name in sys.modules)
    guard = _NoRL()
    sys.meta_path.insert(0, guard)
    directory = Path(sys.argv[1])
    _probe(directory)
    assert not guard.attempts, guard.attempts
    assert not any(_blocked(name) for name in sys.modules)
    (directory / "completed").write_text("2")
