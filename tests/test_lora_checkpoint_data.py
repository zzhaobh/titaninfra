"""CPU DCP with TorchTitan LoRA views and Grain or historical v2/v4 cursors.

This checks the underlying loader and checkpoint contracts. It does not
bypass training preflight or enable an unqualified production recipe.
"""

import json
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.nn.functional import cross_entropy
from torchtitan.components.checkpointer import BaseCheckpointManager

from tests.test_lora_checkpoint import LORA, Fixture, base_state
from tests.test_stream_loss_data import _IDS, _build, _grain, _streams
from titaninfra.config import StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine._pretrain_helpers import _build_lora_checkpoint_type_map
from titaninfra.lora_export import audit_lora_checkpoint


def _views(model, base, *, model_only=True):
    config = BaseCheckpointManager.Config(
        initial_load_path=str(base),
        initial_load_model_only=model_only,
        model_param_checkpoint_type_map=_build_lora_checkpoint_type_map(SimpleNamespace(lora=LORA)),
    )
    return BaseCheckpointManager._build_model_views([model], config)


def _factory(path, grain, stage):
    if stage != "sft":
        streams = _streams(path, short=not grain)
        if grain:
            cfg = replace(_grain(streams), steps=3)
        else:
            from titaninfra.data.token_dataloader import TokenTextDataLoader

            cfg = TokenTextDataLoader.Config(streams=streams, shuffle_seed=17, stream_loss_ids=_IDS)
        return lambda: _build(cfg)
    from titaninfra.engine.grain import Processor

    tokenizer = Path("tests/fixtures/tokenizers/qwen3")
    if not (tokenizer / "tokenizer.json").is_file():
        pytest.skip("Qwen3 tokenizer fixture unavailable")
    source = path / "messages.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"What is {i}+1?"},
                {"role": "assistant", "content": " yes" * (i % 6 + 1)},
            ]
        }
        for i in range(16)
    ]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stream = StreamConfig(
        local=str(source),
        stream_id="chat",
        data_type="messages",
        family="qwen3",
        tokenizer_name="qwen3",
        pack_strategy="full_sample",
    )
    kw = dict(dp_world_size=1, dp_rank=0, max_context_length=64, num_tokens_per_microbatch=64)
    if grain:
        cfg = GrainLoader.Config(
            streams=[stream],
            processors=[Processor(str(tokenizer), True)],
            asset_files=[(str(tokenizer / "tokenizer.json"),)],
            label_vocab_size=152064,
            steps=3,
            budget_policy="cumulative",
            mode="infinite",
            global_batch_size=1,
            shuffle=False,
        )
        return lambda: closing(cfg.build(tokenizer=None, vision_processor=None, **kw))
    from titaninfra.data.sft_utils import load_hf_tokenizer
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    cfg = TokenTextDataLoader.Config(
        streams=[stream], label_vocab_size=152064, hf_tokenizer_path=str(tokenizer), shuffle=False, repeat=True
    )
    return lambda: closing(TokenTextDataLoader(cfg, tokenizer=load_hf_tokenizer(str(tokenizer)), **kw))


def _optimizer(model):
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.012, foreach=False)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.75)


def _update(model, loader, optimizer, scheduler, *, grain, sft):
    assert isinstance(loader, GrainLoader) is grain
    info = loader.prepare_step() if grain else None
    it = iter(loader)
    batches = [next(it) for _ in range(info.gas if grain else 1)]
    labels = torch.cat([b.labels.reshape(-1) for b in batches])
    inputs = torch.cat([b.input.reshape(-1) for b in batches])
    assert labels.ne(-100).any()
    if sft:
        assert labels.eq(-100).any()
    # Map the two real tokenizer vocabularies into the fixture's tiny head.
    target = torch.where(labels.eq(-100), labels, labels % 16)
    optimizer.zero_grad(set_to_none=True)
    loss = cross_entropy(model(inputs % 16), target.long())
    loss.backward()
    assert model.projection.weight.grad is None and model.embedding.weight.grad is None
    assert model.projection.lora_b.weight.grad.count_nonzero()
    optimizer.step()
    scheduler.step()
    model.offset.add_(0.01)
    if grain:
        loader.commit(info.step)
    trace = [(b.input.tolist(), b.labels.tolist(), b.padding_mask.tolist(), b.positions.tolist()) for b in batches]
    return trace, loss.detach(), scheduler.get_last_lr()


@pytest.mark.parametrize("grain", [True, False], ids=["grain", "full_preload"])
@pytest.mark.parametrize("stage", ["pretrain", "cpt", "sft"])
def test_next_update_after_dcp_restore(tmp_path, grain, stage):
    torch.manual_seed(41)
    build = _factory(tmp_path, grain, stage)
    path, step = tmp_path / "base", tmp_path / "step-1"
    base = base_state(Fixture())
    if stage == "cpt":
        base["embedding.weight"].mul_(0.25)
    dcp.save(base, checkpoint_id=path, no_dist=True)
    model = Fixture()
    saved, frozen, fresh = _views(model, path)
    assert set(saved.state_dict()) == {
        "projection.lora_a.weight",
        "projection.lora_b.weight",
        "head.weight",
        "head.bias",
        "offset",
    }
    assert set(frozen.state_dict()) == {"embedding.weight", "projection.weight", "offset"}
    assert set(fresh.state_dict()) == set(base)
    dcp.load(fresh.state_dict(), checkpoint_id=path, no_dist=True)
    assert torch.equal(model.embedding.weight, base["embedding.weight"])
    kw = dict(grain=grain, sft=stage == "sft")
    opt, sched = _optimizer(model)
    with build() as loader:
        _update(model, loader, opt, sched, **kw)
        cursor = deepcopy(loader.state_dict())
        if grain:
            assert set(cursor) == {"data_plan"}
            assert loader.committed_input_tokens > 0
        else:
            # Replay the original SFT row cursor or token-proportional mixed-text cursor in place.
            assert cursor["token_loader_version"] == (2 if stage == "sft" else 4)
            assert cursor["yielded"][0] == 1
        assert set(opt.state) == {p for p in model.parameters() if p.requires_grad}
        dcp.save(
            {
                **saved.state_dict(),
                "optimizer": opt,
                "lr_scheduler": sched,
                "train_state": {"step": 1},
                "dataloader": loader,
            },
            checkpoint_id=step,
            no_dist=True,
        )
        pin = audit_lora_checkpoint(step, model, LORA, base=base)
        first = deepcopy(model.state_dict())
        expected = _update(model, loader, opt, sched, **kw)
        final_cursor = loader.state_dict()
        assert final_cursor != cursor
    restored = Fixture()
    saved, frozen, _ = _views(restored, path)
    dcp.load(frozen.state_dict(), checkpoint_id=path, no_dist=True)
    assert audit_lora_checkpoint(step, restored, LORA, base=base, expected_sha256=pin) == pin
    with pytest.raises(ValueError, match="changed"):
        audit_lora_checkpoint(
            step, restored, LORA, base={**base, "head.bias": base["head.bias"] + 1}, expected_sha256=pin
        )
    opt2, sched2 = _optimizer(restored)
    # DCP loads into an allocated destination. Initialize Adam's tensor slots
    # before requesting the actual moments and the complete adapter view.
    for group in opt2.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    opt2.step()
    with build() as loader:
        payload = {
            **saved.state_dict(),
            "optimizer": opt2,
            "lr_scheduler": sched2,
            "train_state": {"step": 0},
            "dataloader": loader,
        }
        dcp.load(payload, checkpoint_id=step, no_dist=True)
        assert payload["train_state"]["step"] == 1 and loader.state_dict() == cursor
        for key, value in restored.state_dict().items():
            assert torch.equal(value, first[key]), key
        observed = _update(restored, loader, opt2, sched2, **kw)
        assert observed == expected and loader.state_dict() == final_cursor
    for key, value in restored.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    assert torch.equal(restored.embedding.weight, base["embedding.weight"])
    assert torch.equal(restored.projection.weight, base["projection.weight"])
    shard = next(step.glob("*.distcp"))
    with shard.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        audit_lora_checkpoint(step, restored, LORA, base=base, expected_sha256=pin)


def test_step_rejects_base_optimizer_and_unexpected_base_weights(tmp_path):
    model = Fixture()
    with pytest.raises(ValueError, match="initial_load_model_only"):
        _views(model, tmp_path, model_only=False)
    saved, _, _ = _views(model, tmp_path)
    step = tmp_path / "step-1"
    dcp.save(
        {
            **saved.state_dict(),
            "embedding.weight": model.embedding.weight.detach(),
            "optimizer": {"step": 1},
            "lr_scheduler": {"epoch": 1},
            "train_state": {"step": 1},
            "dataloader": {"cursor": 1},
        },
        checkpoint_id=step,
        no_dist=True,
    )
    with pytest.raises(ValueError, match="frozen base"):
        audit_lora_checkpoint(step, model, LORA, base=base_state(model))
