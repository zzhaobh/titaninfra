"""Placement shared by the offline planner and the live Grain workers."""

from __future__ import annotations

import math
import os
from pathlib import Path

# The planner can run without the ML stack. A parity test ties this release
# constant to the Mini flavor, and the family factory validates live meshes.
MINI_EXPERTS = 128
DEFAULT_WIDTH = 2048


def resolve_mesh(world: int, local: int, dp_shard: int | None, ep: int | None) -> tuple[int, int]:
    """Return the FSDP shard width and the EP degree inside each shard group."""
    if local < 1 or world < 1 or world % local:
        raise ValueError("Expected homogeneous pods with LOCAL_WORLD_SIZE dividing WORLD_SIZE")
    if dp_shard is None:
        dp_shard = local if ep is None else ep
    if dp_shard < 1 or world % dp_shard:
        raise ValueError(f"dp_shard={dp_shard} must divide WORLD_SIZE={world}")
    if ep is None:
        ep = math.gcd(dp_shard, MINI_EXPERTS)
    if ep < 1 or dp_shard % ep or MINI_EXPERTS % ep:
        raise ValueError(f"ep={ep} must divide dp_shard={dp_shard} and the {MINI_EXPERTS} Mini experts")
    return dp_shard, ep


def plan_layouts(args, nodes: str, local: int) -> list[dict]:
    """Show each possible fresh start. A resumed loader uses its saved budget."""
    first, _, last = nodes.partition(":")
    lower, upper = int(first), int(last or first)
    if not 1 <= lower <= upper:
        raise ValueError("Expected 1 <= minimum pods <= maximum pods")
    plans = []
    for pods in range(lower, upper + 1):
        world = pods * local
        shard, ep = resolve_mesh(world, local, args.dp_shard, args.ep)
        # Mini uses world DP, TP=CP=PP=1 and one local row. EP overlaps DP.
        rows = world if args.global_batch_size == -1 else args.global_batch_size
        target = rows * args.seq_len
        plans.append(
            dict(
                pods=pods,
                world_size=world,
                dp_shard=shard,
                dp_replicate=world // shard,
                ep=ep,
                target_inputs_per_step=target,
                target_inputs_total=target * args.steps,
            )
        )
    return plans


def build_grain(
    *, mode, hf, data, output, ep, dp_shard, global_batch_size, seq_len, trim, resume_step, check, schedule
):
    """Bind the recipe to the current rendezvous and validate its full schedule."""
    from examples.inkling2_loop import build_config
    from titaninfra import TrainConfig
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    if MODEL_FLAVORS["Mini"].num_experts != MINI_EXPERTS:
        raise ValueError("Update the offline recipe planner for this Mini release")
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    dp_shard, ep = resolve_mesh(world, local, dp_shard, ep)
    sft = mode in ("sft", "vision-sft")
    # When a migrated job rejoins, Grain will prefer its own checkpoints.
    # Keep the original seed path in the recipe identity in both cases.
    rejoin = resume_step and (Path(output) / "checkpoints").exists()
    model, train, streams = build_config(
        mode,
        hf_path=str(hf),
        data=str(data),
        output=str(output),
        dp_shard=dp_shard,
        ep=ep,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        grain_budget_policy="cumulative" if sft else "exact",
        grain_trim_alignment=128 if trim else None,
        adamw_moment_cpu_offload_fraction=0.0,
        # Apply the multiplier once per physical layer, across all visits.
        loop_lr_multiplier=0.5,
        freeze_vision_encoder=sft,
        check_data=check,
        resume_step=str(resume_step) if resume_step and not rejoin else None,
    )
    settings = train.model_dump(exclude_unset=True)
    if rejoin:
        settings.update(initial_load_path=str(resume_step), initial_load_in_hf=False, initial_load_model_only=False)
    return model, TrainConfig.model_validate(settings | schedule), streams
