"""Launch with run.sh. Only the explicit train action may start a trainer."""

import argparse
import json
import os
from pathlib import Path

from recipes.inkling2_mini.grain_config import DEFAULT_WIDTH, plan_layouts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, steps in (("pretrain", 20), ("sft", 15), ("vision-sft", 15), ("grpo", 2)):
        sub = stages.add_parser(stage)
        actions = ("check", "train") if stage == "grpo" else ("plan", "check", "train")
        sub.add_argument("action", choices=actions)
        sub.add_argument("--output", type=Path, help="Fresh directory, required for training")
        sub.add_argument("--resume-step", type=Path, help="Complete intermediate DCP step directory")
        sub.add_argument("--ep", type=int, help="Expert parallel degree, inferred from the mesh by default")
        sub.add_argument("--steps", type=int, default=steps, help=f"Total update target (default {steps})")
        if stage == "grpo":
            sub.add_argument("--record-routes", action="store_true", help="Archive routes for offline R3 replay")
            sub.add_argument("--long-context", action="store_true", help="32K window and 16K response cap")
            sub.add_argument("--saturated", action="store_true", help="32 prompts per step from the larger pool")
        else:
            sub.add_argument("--seq-len", type=int, default=DEFAULT_WIDTH, help="Input width in tokens per packed row")
            sub.add_argument("--dp-shard", type=int, help="Shard width, defaults to --ep or local worker count")
            sub.add_argument(
                "--global-batch-size", type=int, default=-1, help="Input rows per update, -1 follows Grain"
            )
            if stage != "pretrain":
                sub.add_argument("--trim", action="store_true", help="Round each wave to 128-token tiles")
    args = parser.parse_args()
    minimum = {"grpo": 1, "pretrain": 6}.get(args.stage, 4)
    if args.steps < minimum:
        parser.error(f"{args.stage} requires at least {minimum} steps including any warmup")
    if args.action == "train" and args.output is None:
        parser.error("train requires --output")
    if args.action != "train" and (args.output or args.resume_step):
        parser.error(f"{args.action} previews a fresh run without --output or --resume-step")
    if args.stage != "grpo":
        if args.global_batch_size != -1 and args.global_batch_size < 1:
            parser.error("--global-batch-size must be positive or -1")
        alignment = 128 if getattr(args, "trim", False) else 8
        if args.seq_len < 1 or args.seq_len % alignment:
            parser.error(f"--seq-len must be a positive multiple of {alignment}")
        # Reject a shard width that fits the current group but fails mid-resize.
        if args.action == "plan" or os.environ.get("RECIPE_NODE_RANGE"):
            nodes = os.environ.get("RECIPE_NODE_RANGE") or os.environ.get("PET_NNODES", "1")
            local = os.environ.get("PET_NPROC_PER_NODE" if args.action == "plan" else "LOCAL_WORLD_SIZE")
            if not local:
                parser.error("Use run.sh and set NPROC_PER_NODE for an offline plan")
            try:
                args.layouts = plan_layouts(args, nodes, int(local))
            except ValueError as exc:
                parser.error(str(exc))
    if args.resume_step:
        args.resume_step = args.resume_step.resolve(strict=True)
        # A checkpoint root can silently select a later update. Require an
        # explicit step here and let the trainer verify its full contents.
        if not (args.resume_step / ".metadata").is_file():
            parser.error("--resume-step requires an explicit DCP step containing .metadata")
        if args.stage == "grpo":
            from titaninfra.rl.checkpoint_integrity import SIDECAR_NAME, bound_resume_location

            _, step = bound_resume_location(args.resume_step)
            if step is None or not (args.resume_step / SIDECAR_NAME).is_file():
                parser.error(f"GRPO requires a committed step-N with {SIDECAR_NAME}")
    args.output = args.output.resolve() if args.output else Path.cwd()
    return args


def asset(name, marker=None):
    if not os.environ.get(name):
        raise ValueError(f"Set {name} to a local path")
    path = Path(os.environ[name]).resolve(strict=True)
    if marker and not (path / marker).is_file():
        raise FileNotFoundError(path / marker)
    return path


def start_run(args, settings):
    """Only the same elastic job may reuse a directory after a worker restart."""
    if int(os.environ.get("RANK", "0")) != 0:
        return
    job = os.environ.get("JOB_ID")
    payload = {"job_id": job, **settings}
    text = json.dumps(payload, indent=2)
    print(text, flush=True)
    if args.action == "check":
        return
    receipt = args.output / "recipe.json"
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # A newly joined pod may become rank zero with a local restart count of zero.
        restarting = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")) > 0
        if not (restarting or os.environ.get("RECIPE_NODE_RANGE")) or args.stage == "grpo":
            raise
        if not job or job != os.environ.get("TORCHELASTIC_RUN_ID") or not receipt.is_file():
            raise
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        current = json.loads(text)
        # Only the replica count may change on an automatic rejoin. Grain
        # selects and verifies the latest local DCP before constructing the loader.
        for config in (previous, current):
            config["model"].pop("dp_replicate", None)
        if previous != current:
            raise ValueError("Elastic restart changed the recipe or job ID") from None
        return
    receipt.write_text(text + "\n", encoding="utf-8")


def grain_training(args, hf):
    import torch.distributed as dist

    from examples.inkling2_loop import check_streams
    from recipes.inkling2_mini.pretrain_config import build_pretrain
    from recipes.inkling2_mini.sft_config import build_sft
    from titaninfra import Trainer

    check = args.action == "check"
    data = asset("PRETRAIN_DATA" if args.stage == "pretrain" else "SFT_DATA")
    options = dict(
        hf=hf,
        data=data,
        output=args.output,
        ep=args.ep,
        seq_len=args.seq_len,
        dp_shard=args.dp_shard,
        global_batch_size=args.global_batch_size,
        resume_step=args.resume_step,
        check=check,
        steps=args.steps,
    )
    if args.stage == "pretrain":
        model, train, streams = build_pretrain(**options)
    else:
        model, train, streams = build_sft(mode=args.stage, trim=args.trim, **options)
    start_run(
        args,
        {
            "mode": args.stage,
            "data": str(data),
            "model": model.model_dump(mode="json"),
            "train": train.model_dump(mode="json"),
            "streams": [s.model_dump(mode="json") for s in streams],
        },
    )
    if check:
        dist.init_process_group("gloo")
        try:
            check_streams(model, train, streams)
        finally:
            dist.destroy_process_group()
        return
    print(Trainer(model=model, train=train, streams=streams))


def grpo(args, hf):
    # The singleton torchrun rendezvous ends at the controller. Workers must
    # discover their own ranks and store through Monarch, including on resume.
    for key in list(os.environ):
        if key.startswith("TORCHELASTIC_") or key in {
            "RANK",
            "LOCAL_RANK",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_NAME",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "GROUP_WORLD_SIZE",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        }:
            del os.environ[key]

    from examples.rl.inkling2_mini_grpo import hard_math
    from recipes.inkling2_mini.grpo_config import build_grpo
    from titaninfra.rl import RLTrainer
    from titaninfra.rl.datasets.openmath import OpenMathDataset

    raw = asset("TITANINFRA_INKLING2_RAW", "hf_quant_config.json")
    os.environ["TITANINFRA_INKLING2_RAW"] = str(raw)
    cfg = build_grpo(
        gpus=int(os.environ["RECIPE_GPUS_PER_NODE"]),
        output=args.output,
        ep=args.ep,
        long_context=args.long_context,
        saturated=args.saturated,
        resume_step=args.resume_step,
        steps=args.steps,
        record_routes=args.record_routes,
    )
    kwargs = cfg.environment.dataset_kwargs
    samples = OpenMathDataset.Config(**kwargs).build() if args.saturated else hard_math(**kwargs)
    required = cfg.train.steps * cfg.algorithm.num_prompts_per_step
    ids = [sample.sample_id for sample in samples]
    if len(set(ids)) != len(ids) or len(ids) < required:
        raise ValueError(f"Need {required} distinct prompts across the full schedule, found {len(set(ids))}")
    start_run(
        args,
        {
            "hf": str(hf),
            "raw": str(raw),
            "pool_size": len(ids),
            "first_ids": ids[:8],
            "config": cfg.model_dump(mode="json"),
        },
    )
    if args.action == "check":
        return
    result = RLTrainer(cfg, hf_ckpt_path=str(hf)).run()
    print(f"Committed {result.steps} updates in this attempt. Inspect {result.manifest_path}")
    if result.steps == 0:
        raise RuntimeError("No optimizer update. Inspect length stops, reward spread and eligible actions.")


def main():
    args = parse_args()
    if args.action == "plan":
        print(
            json.dumps(
                dict(
                    stage=args.stage,
                    steps=args.steps,
                    seq_len=args.seq_len,
                    budget_policy="exact" if args.stage == "pretrain" else "cumulative",
                    fresh_starts=args.layouts,
                ),
                indent=2,
            )
        )
        return
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if args.stage == "grpo" and world != 1:
        raise ValueError("Expected 1 torchrun controller for GRPO")
    if not world or "LOCAL_WORLD_SIZE" not in os.environ:
        raise ValueError("Use run.sh to initialize the distributed worker environment")
    hf = asset("INKLING2_HF", "model.safetensors.index.json")
    if args.stage == "grpo":
        grpo(args, hf)
    else:
        grain_training(args, hf)


if __name__ == "__main__":
    main()
