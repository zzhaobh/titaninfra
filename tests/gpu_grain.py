"""Run as a module from tests/test_gpu.sh. Only the train command needs torchrun."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.checkpointing import grain
from titaninfra.checkpointing.grain_migration import _compare_block
from titaninfra.config import ModelConfig, StreamConfig, TrainConfig

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RUNS = ("pretrain", "resume", "sft")
WIDTH = 128
MIDPOINT = 5
STEPS = 10


def checkpoint(root: Path, run: str, step: int) -> Path:
    return root / run / "checkpoints" / f"step-{step}"


def recipe(
    root: Path, run: str, name: str, world_size: int, sft_path: Path | None = None
) -> tuple[ModelConfig, TrainConfig, StreamConfig]:
    """Keep the original horizon, including scheduler decay, on the resumed suffix."""
    if run not in RUNS or world_size < 1:
        raise ValueError(f"Invalid smoke run {run!r} or world size {world_size}")
    model = make_test_model_config(name=name, attn_mask_type="block_causal")
    sft = run == "sft"
    if sft:
        source = sft_path or FIXTURES / "datasets/sft_test/basic/train.jsonl"
    else:
        source = FIXTURES / "datasets/aime/pretrain/train/aime.jsonl"
    stream = StreamConfig(
        local=str(source.resolve(strict=True)),
        data_type="messages" if sft else "text",
        tokenizer_name=model.family,
        pack_strategy="full_sample" if sft else "hard_truncate",
    )
    config = make_test_train_config(
        steps=STEPS,
        seq_len=WIDTH,
        local_batch_size=1,
        global_batch_size=world_size,
        seed=42,
        deterministic_training=True,
        scheduler={"warmup_steps": 1},
        grain_budget_policy="cumulative" if sft else "exact",
        grain_end_policy="infinite" if sft else "strict",
        tokenizer_path=str(FIXTURES / "tokenizers" / model.family),
        dump_folder=str(root / run),
        ckpt_subdir="checkpoints",
        ckpt_interval=STEPS if sft else MIDPOINT,
        enable_first_step_checkpoint=False,
        keep_latest_k=2,
        resume_from=str(checkpoint(root, run, MIDPOINT)) if run == "resume" else None,
    )
    return model, config, stream


def train(root: Path, run: str, name: str, sft_path: Path | None) -> None:
    from titaninfra import OfflineTrainer

    model, config, stream = recipe(root, run, name, int(os.environ["WORLD_SIZE"]), sft_path)
    assert config.uses_grain
    # A repeated standalone invocation must not silently resume an old terminal checkpoint.
    selected = grain.latest(Path(config.dump_folder) / config.ckpt_subdir)
    expected = Path(config.resume_from) if config.resume_from else None
    if selected != expected or (selected and grain.verify(selected) != reference_seals(root)["midpoint"]):
        raise ValueError(f"{run} needs a fresh output or its isolated midpoint, found {selected}")
    print(f"{run}: {stream.local}, {config.grain_budget_policy}, {config.grain_end_policy}")
    result = OfflineTrainer(model=model, train=config, streams=[stream]).run()
    assert (result.stage, result.steps) == ("sft" if run == "sft" else "pretrain", STEPS), result
    print(result)


def reference_seals(root: Path) -> dict[str, str]:
    return json.loads((root / "reference.json").read_text())


def isolate(root: Path) -> None:
    # Recovery discovers the latest sibling even for a path ending in step-5.
    # Copy the entire FULL checkpoint. Never move or prune the reference run.
    source = checkpoint(root, "pretrain", MIDPOINT)
    target = checkpoint(root, "resume", MIDPOINT)
    seals = reference_seals(root)
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target)
    assert grain.latest(target.parent) == target
    assert grain.verify(target, full=True) == seals["midpoint"]


def compare_training_state(reference: Path, resumed: Path) -> None:
    """Compare the model, optimizer, scheduler and counters in bounded CPU blocks."""
    import torch.distributed.checkpoint as dcp

    left, right = grain.extents(reference), grain.extents(resumed)
    assert left.keys() == right.keys()
    # The cursor is compared separately and the two snapshots have different lineage.
    keys = left.keys() - {"grain.snapshot", "dataloader.data_plan"}
    block, used = {}, 0
    for key in sorted(keys):
        a, b = left[key], right[key]
        assert type(a) is type(b), key
        size = 0
        if isinstance(a, dcp.TensorStorageMetadata):
            assert a.size == b.size and a.properties.dtype == b.properties.dtype, key
            size = math.prod(a.size) * a.properties.dtype.itemsize
        if block and (used + size > 128 * 1024**2 or len(block) >= 1024):
            # Both Grain counters already measure global tokens, so the multiplier is one.
            _compare_block(reference, resumed, block, source_dp=1)
            block, used = {}, 0
        block[key] = a
        used += size
    if block:
        _compare_block(reference, resumed, block, source_dp=1)


def history(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]


def check_packed_step(row: dict, world_size: int) -> None:
    """The exact token budget alone would also allow extra padded microbatches."""
    assert row["gas"] == 1 and len(row["row_hashes"]) == world_size, row["step"]
    assert row["physical_slots"] == world_size * WIDTH, row["step"]
    assert row["dummy_slots"] == row["in_row_padding"] == 0, row["step"]
    assert tuple(row["rank_inputs"]) == tuple(row["rank_losses"]) == (WIDTH,) * world_size, row["step"]


def check_replay(rows: list[dict], reference: list[dict], midpoint: str) -> None:
    """A copy of the uninterrupted checkpoint must not pass as a resumed suffix."""
    assert len(rows) == len(reference) == STEPS
    for step, (row, expected) in enumerate(zip(rows, reference, strict=True)):
        assert row["step_id"] == expected["step_id"] == step
        if step >= MIDPOINT:
            assert row["start"] == MIDPOINT and row["parent"] == midpoint
        for key in ("logical", "coordinates", "row_hashes", "rank_inputs", "rank_losses", "weight_sum", "lr"):
            assert row[key] == expected[key], (step, key)


def check(root: Path, run: str, world_size: int) -> None:
    end = checkpoint(root, run, STEPS)
    seal = grain.verify(end, full=True)
    data, info = grain.header(end)
    rows = history(end)
    assert grain.latest(end.parent) == end
    assert info["step"] == info["end"] == len(rows) == STEPS
    assert info["cuda"] and info.get("world_size", info["dp"]) == info["dp"] == world_size
    assert data["size"] == WIDTH and data["planner"]["target"] == world_size * WIDTH
    assert info["params"] and info["model"]
    for row in rows:
        assert len(row["rank_inputs"]) == len(row["rank_losses"]) == world_size
        assert math.isfinite(row["weight_sum"]) and row["weight_sum"] > 0
    if run != "resume":
        assert all(row["start"] == 0 and row["parent"] is None for row in rows)
    if run == "sft":
        assert data["weighted"] and data["budget_policy"] == "cumulative" and data["mode"] == "infinite"
        for row in rows:
            assert 0 < row["global_loss_tokens"] < row["global_input_tokens"]
            assert row["global_trajectories"] > 0
        print("SFT supervised tokens:", [row["global_loss_tokens"] for row in rows])
        return

    assert not data["weighted"] and data.get("budget_policy", "exact") == "exact" and data["mode"] == "strict"
    for row in rows:
        check_packed_step(row, world_size)
    mid = checkpoint(root, run, MIDPOINT)
    seals = {"midpoint": grain.verify(mid), "end": seal}
    _, saved = grain.header(mid)
    assert saved["step"] == MIDPOINT and saved["end"] == STEPS
    assert saved["schedule"] == info["schedule"] and saved["dp"] == world_size
    assert saved["run"] == info["run"] and info["parent"] == seals["midpoint"]
    assert rows[:MIDPOINT] == history(mid)
    first = rows[MIDPOINT]
    # Each row seal covers the realized inputs, positions and labels.
    assert first["row_hashes"] and grain.update_digest(SimpleNamespace(**first)) == saved["next"]
    print(f"Step {MIDPOINT + 1} input and label seals: {first['row_hashes']}")
    if run == "pretrain":
        with (root / "reference.json").open("x") as f:
            json.dump(seals, f)
        return

    original = reference_seals(root)
    reference = checkpoint(root, "pretrain", STEPS)
    assert grain.verify(reference) == original["end"]
    assert grain.verify(checkpoint(root, "pretrain", MIDPOINT)) == original["midpoint"] == seals["midpoint"]
    control_data, control = grain.header(reference)
    assert data == control_data
    for key in ("run", "schedule", "phase", "plan", "next", "dp", "contract"):
        assert info[key] == control[key], key
    check_replay(rows, history(reference), seals["midpoint"])
    compare_training_state(reference, end)
    print(f"Matched steps {MIDPOINT + 1}-{STEPS}, terminal cursor and training state")


def main(argv: list[str] | None = None) -> None:
    if not __debug__:
        raise RuntimeError("The GPU smoke checks require Python assertions. Remove -O and PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("isolate", "train", "check"):
        command = commands.add_parser(action)
        command.add_argument("directory", type=Path)
        if action != "isolate":
            command.add_argument("run", choices=RUNS)
        if action == "train":
            command.add_argument("model")
            command.add_argument("sft_path", type=Path, nargs="?")
        if action == "check":
            command.add_argument("world_size", type=int)
    args = parser.parse_args(argv)
    root = args.directory.resolve()
    if args.action == "isolate":
        isolate(root)
    elif args.action == "train":
        train(root, args.run, args.model, args.sft_path)
    else:
        check(root, args.run, args.world_size)


if __name__ == "__main__":
    main()
