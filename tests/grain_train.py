"""torchrun --standalone --nproc-per-node=4 tests/grain_train.py SOURCE OUTPUT [text]."""

import os
import sys
from pathlib import Path

from grain_train_support import recipe

from titaninfra.config import ModelConfig, StreamConfig


def main():
    source, out = sys.argv[1:3]
    model = ModelConfig(
        name="qwen3/0.6B",
        dtype="bf16",
        param_dtype="fp32",
        ac_mode="none",
        compile=False,
        attn_backend="flex",
        attn_mask_type="block_causal",
    )

    def messages(split, **kw):
        return StreamConfig(
            local=source,
            split=split,
            data_type="messages",
            family="qwen3",
            tokenizer_name="qwen3",
            stream_id="aime_" + split,
            pack_strategy="full_sample",
            **kw,
        )

    text = sys.argv[3:] == ["text"]
    stream = (
        StreamConfig(local=source, tokenizer_name="qwen3", add_bos_eos=False) if text else messages("train", repeat=4.0)
    )
    options = (
        dict(seq_len=256, global_batch_size=3, steps=2)
        if text
        else dict(val_streams=[messages("eval")], eval_steps=1, eval_freq=2)
    )
    if sys.argv[3:] == ["auto"]:
        options.update(global_batch_size=-1, moe_bias_schedule={"calibration_steps": 1})
    train = recipe(
        **options,
        dump_folder=out,
        tokenizer_path=str(Path("tests/fixtures/tokenizers/qwen3").resolve()),
        log_interval=2,
        ckpt_interval=1,
        resume_from=os.getenv("RESUME_FROM"),
        seed=9176,
    )
    from unittest.mock import patch

    import torch

    from titaninfra import OfflineTrainer
    from titaninfra.data.loss import WeightedCELoss

    original = WeightedCELoss.__call__
    seen = []

    def spy(self, pred, labels, global_loss_token_counts=None, loss_weights=None, **kw):
        if global_loss_token_counts is not None:
            assert int(global_loss_token_counts) == (768 if text else 1588)
            seen.append(
                (
                    int(labels.ne(-100).sum()),
                    float(loss_weights.sum()),
                    bool(((loss_weights > 0) & (loss_weights < 1)).any()),
                )
            )
        return original(self, pred, labels, global_loss_token_counts, loss_weights, **kw)

    from titaninfra.checkpointing.grain import Transaction

    save = Transaction.save

    class Interrupted(Exception):
        pass

    def interrupt(self, curr_step, last_step=False):
        saved = save(self, curr_step, last_step)
        if saved and curr_step == int(os.getenv("STOP_AT", "-1")):
            raise Interrupted
        return saved

    try:
        with patch.object(WeightedCELoss, "__call__", spy), patch.object(Transaction, "save", interrupt):
            result = OfflineTrainer(model, train, [stream]).run()
    except Interrupted:
        print("DURABLE STOP", os.environ["STOP_AT"])
        return
    if not seen:
        assert (Path(out) / "checkpoints/step-4/READY").exists()
        return
    if sys.argv[3:] == ["auto"] and len(seen) == 8:
        import json

        root = Path(out)
        (root / f"spy-{os.environ['RANK']}.json").write_text(json.dumps(seen))
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if os.environ["RANK"] == "0":
            import time

            other = root / "spy-1.json"
            for _ in range(300):
                if other.exists() and other.stat().st_size:
                    break
                time.sleep(0.1)
            peer = json.loads(other.read_text())
            assert len(peer) == len(seen) == 8
            for i in range(0, 8, 2):
                rows = seen[i : i + 2] + peer[i : i + 2]
                assert sum(r[0] for r in rows) == 1588 and sum(r[1] for r in rows) == 816.5
                assert sum(bool(r[2]) for r in rows) == 3 and sum(r[0] == r[1] == 0 for r in rows) == 1
    print("LOSS_SPY", seen)
    assert seen and all(torch.isfinite(torch.tensor(w)) for _, w, _ in seen)
    print(result)
    assert result.steps == (2 if text else 4)


if __name__ == "__main__":
    main()
