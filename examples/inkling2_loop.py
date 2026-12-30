"""Train Inkling 2 Mini or run a read-only Grain data check under torchrun."""

import argparse
import json
import os
from pathlib import Path

from titaninfra.config import (
    AdamWConfig,
    CosineSchedulerConfig,
    ModelConfig,
    ResolutionPolicy,
    StreamConfig,
    TrainConfig,
)
from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel
from titaninfra.models.inkling2_loop.training import MINI_CONTEXT_TOKENS, layer_lr_overrides
from titaninfra.planning.inputs import cumulative_budget_matches


def build_config(
    mode: str,
    *,
    hf_path: str,
    data: str,
    output: str,
    seq_len: int | None = None,
    dp_shard: int | None = None,
    ep: int | None = None,
    global_batch_size: int = -1,
    resume_step: str | None = None,
    check_data: bool = False,
    grain_budget_policy: str | None = None,
    grain_trim_alignment: int | None = None,
    adamw_moment_cpu_offload_fraction: float = 0.0,
    loop_lr_multiplier: float | None = 0.5,
    router_lr_multiplier: float | None = None,
    freeze_router: bool = False,
    freeze_vision_encoder: bool = False,
    vision_training: dict | None = None,
) -> tuple[ModelConfig, TrainConfig, list[StreamConfig]]:
    if mode not in ("scratch", "pretrain", "sft", "vision-sft"):
        raise ValueError(f"Unknown Inkling 2 Mini training mode: {mode}")
    if check_data and resume_step is not None:
        raise ValueError("--resume-step is unavailable for --check-data")
    step_path = Path(resume_step) if resume_step is not None else None
    if step_path is not None:
        if not (step_path / ".metadata").is_file():
            raise ValueError(f"Expected a complete DCP step with .metadata: {resume_step}")
        if (Path(output) / "checkpoints").exists():
            raise FileExistsError(f"Use a fresh output directory for --resume-step: {output}")
    world_size = int(os.environ.get("WORLD_SIZE", "4"))
    legacy_resume_without_mesh = step_path is not None
    if step_path is not None and (step_path / "READY").exists():
        from titaninfra.checkpointing.grain import header, verify

        verify(step_path)
        data_plan, info = header(step_path)
        main = data_plan.get("main", data_plan)
        saved_width = main["size"]
        if seq_len is not None and seq_len != saved_width:
            raise ValueError(f"seq_len must match the saved Grain width ({saved_width})")
        seq_len = saved_width
        saved_budget = main.get("budget_policy", "exact")
        if grain_budget_policy is not None and grain_budget_policy != saved_budget:
            raise ValueError("grain_budget_policy conflicts with the sealed data plan")
        grain_budget_policy = saved_budget
        saved_trim = info.get("schedule", {}).get("grain_trim_alignment")
        if grain_trim_alignment is not None and grain_trim_alignment != saved_trim:
            raise ValueError("grain_trim_alignment conflicts with the sealed training schedule")
        grain_trim_alignment = saved_trim
        # The data cursor can be consumed at a different DP size. Only infer
        # the physical placement when the source and launch have equal DP.
        mesh = info.get("source_mesh")
        legacy_resume_without_mesh = mesh is None
        if mesh is not None and info["dp"] == world_size:
            legacy_resume_without_mesh = False
            requested_shard = world_size if dp_shard == -1 else dp_shard
            if dp_shard is None:
                dp_shard = mesh["dp_shard"]
            if ep is None and (requested_shard is None or requested_shard == mesh["dp_shard"]):
                ep = mesh["ep"]
    if seq_len is None:
        seq_len = MINI_CONTEXT_TOKENS
    scratch = mode == "scratch"
    sft = mode in ("sft", "vision-sft")
    if freeze_vision_encoder and not sft:
        raise ValueError("freeze_vision_encoder is only supported for sft and vision-sft")
    if vision_training is not None and mode != "vision-sft":
        raise ValueError("independent vision_training groups require vision-sft")
    if grain_budget_policy is None:
        grain_budget_policy = "exact"
    cumulative = grain_budget_policy == "cumulative"
    if cumulative and not sft:
        raise ValueError("cumulative requires Grain sft or vision-sft")
    if grain_trim_alignment is not None and not sft:
        raise ValueError("grain_trim_alignment requires Grain sft or vision-sft")
    new_eight_rank_mesh = world_size == 8 and not legacy_resume_without_mesh
    if dp_shard is None:
        # Fresh supported 8-rank Mini jobs use one EP8 shard group. Existing
        # metadata-free checkpoints retain their historical recipe topology.
        dp_shard = 8 if new_eight_rank_mesh else (4 if world_size == 8 else world_size)
    shard_degree = world_size if dp_shard == -1 else dp_shard
    if world_size < 1 or shard_degree < 1 or world_size % shard_degree:
        raise ValueError("dp_shard must be -1 or a positive divisor of the torchrun world size")
    if ep is None:
        candidates = (8, 4, 2, 1) if new_eight_rank_mesh else (2, 1) if mode == "pretrain" else (4, 2, 1)
        ep = next(degree for degree in candidates if shard_degree % degree == 0)
    model = ModelConfig(
        name="inkling2_loop/Mini",
        dtype="bf16",
        param_dtype="fp32",
        dp_shard=dp_shard,
        dp_replicate=world_size // shard_degree,
        tp=1,
        cp=1,
        pp=1,
        ep=ep,
        ep_backend="standard",
        freeze_expert_bias=not scratch,
        freeze_router=freeze_router,
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="full",
        compile=False,
    )
    resolve_data_parallel(model, world_size=world_size)
    train = TrainConfig(
        grain_budget_policy=grain_budget_policy,
        grain_trim_alignment=grain_trim_alignment,
        grain_end_policy="infinite" if cumulative else "strict",
        local_batch_size=1,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        steps=15 if sft else 20,
        optimizer=AdamWConfig(
            lr=5e-6 if sft else (1e-4 if scratch else 1e-5),
            layer_lr_overrides=layer_lr_overrides(
                model.flavor,
                loop_lr_multiplier=loop_lr_multiplier,
                router_lr_multiplier=router_lr_multiplier,
                freeze_router=model.freeze_router,
            ),
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            state_dtype="bf16",
            adamw_moment_cpu_offload_fraction=adamw_moment_cpu_offload_fraction,
        ),
        freeze_params=["vision_encoder"] if freeze_vision_encoder else None,
        vision_training=vision_training,
        max_grad_norm=1.0,
        scheduler=CosineSchedulerConfig(
            warmup_steps=3 if sft else 5,
            min_lr_ratio=0.1,
        ),
        chunked_loss=True,
        loss_num_chunks=8,
        seed=42,
        shuffle=True,
        shuffle_seed=42,
        log_interval=1,
        dump_folder=output,
        ckpt_interval=10 if mode == "pretrain" else 100,
        keep_latest_k=2,
        tokenizer_path=hf_path,
        initial_load_path=resume_step or (None if scratch else hf_path),
        initial_load_in_hf=resume_step is None and not scratch,
        initial_load_model_only=False if resume_step else None,
    )
    stream = StreamConfig(
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        data_type="messages" if sft else "text",
        local=data,
        pack_strategy="full_sample" if sft else "hard_truncate",
        add_bos_eos=not sft,
        resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2) if mode == "vision-sft" else None,
    )
    if check_data:
        from titaninfra.engine.grain import bind_bundle

        stream = bind_bundle(stream)
    return model, train, [stream]


def image_counts(batch, start, end):
    kw = batch.model_kwargs
    ids = batch.input
    image = ids == 200054
    grid = kw.get("grid_thw")
    pixels = kw.get("pixel_values")
    count = int(image.sum())
    if grid is None and pixels is None and not count:
        if (ids == start).any():
            raise ValueError("image marker without pixels")
        return 0, 0
    if grid is None or pixels is None or pixels.shape != (count, 40, 40, 3):
        raise ValueError("image pixels disagree with placeholders")
    starts = (ids == start).nonzero().flatten().tolist()
    lengths = grid.prod(-1).tolist()
    if len(starts) != len(lengths) or sum(lengths) != count:
        raise ValueError("image grid mismatch")
    for pos, length in zip(starts, lengths, strict=True):
        stop = pos + 1 + length
        if stop >= len(ids) or ids[stop] != end or not image[pos + 1 : stop].all():
            raise ValueError("invalid image markers")
        # Labels and weights at i supervise input i+1, including the closing marker.
        target = slice(max(0, pos - 1), stop)
        if batch.labels[target].ne(-100).any() or kw["loss_kwargs"]["loss_weights"][target].ne(0).any():
            raise ValueError("supervised image span")
    return len(lengths), count


def preview_config(model, train, streams):
    from titaninfra.config.data import validate_scheduling_combination
    from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
    from titaninfra.engine.grain import data_loaders
    from titaninfra.engine.pretrain import build_model_spec

    validate_scheduling_combination(streams, train)
    spec = build_model_spec(model, train)
    loader, validator = data_loaders(streams, train, model, train.tokenizer_path, spec)
    return build_torchtitan_trainer_config(
        model_spec=spec,
        hf_assets_path=train.tokenizer_path,
        dump_folder=train.dump_folder,
        dataloader_cfg=loader,
        validator_cfg=validator,
        train_config=train,
        model_config=model,
        ckpt_setup=train,
        ckpt_dir=train.ckpt_subdir,
    )


def check_budget(policy, seq_len, target, completed, inputs, *, group_layout=()):
    if policy == "cumulative" and cumulative_budget_matches(
        tokens=inputs, step=completed, target=target, seq_len=seq_len, group_layout=group_layout
    ):
        return
    if policy == "exact" and inputs == completed * target:
        return
    raise ValueError(f"incomplete input budget: {policy=} {completed=} {inputs=} {target=}")


def check_streams(model, train, streams):
    import json
    from contextlib import closing

    import torch.distributed as dist

    from titaninfra.engine.grain import bind_schedule, coordinates

    size, shard = resolve_data_parallel(model, world_size=dist.get_world_size())
    cfg = preview_config(model, train, streams)
    tok = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    vision = streams[0].resolution_policy is not None
    if vision:
        vocab = tok.get_vocab()
        markers = vocab["<|content_image|>"], vocab["<|end_message|>"]
    images = image_tokens = 0
    inputs = labels = 0
    planned_slots = executed_slots = 0
    weight = 0.0
    with closing(
        cfg.dataloader.build(
            dp_world_size=size,
            dp_rank=dist.get_rank(),
            dp_ranks=list(range(size)),
            tokenizer=tok,
            vision_processor=None,
            max_context_length=cfg.model.max_context_length,
            num_tokens_per_microbatch=cfg.training.num_tokens_per_microbatch_per_dp_rank,
        )
    ) as dl:
        bind_schedule(cfg, train, dl)
        it = iter(dl)
        for step in range(cfg.training.steps):
            u = dl.prepare_step()
            if u is None or u.step != step or u.global_input_tokens <= 0:
                raise ValueError("incomplete input budget")
            n = y = 0
            visual_batches = []
            w = 0.0
            groups = [[next(it)] for _ in range(u.gas)]
            if train.grain_trim_alignment is not None:
                from titaninfra.data.grain_trim import trim_microbatch_groups
                from titaninfra.engine.grain import local

                groups, stats = local(
                    dl.group,
                    trim_microbatch_groups,
                    groups,
                    loader=dl,
                    update=u,
                    alignment=train.grain_trim_alignment,
                )
                planned_slots += u.physical_slots
                executed_slots += stats["executed_slots_per_rank"] * size
            for (b,) in groups:
                if vision:
                    visual_batches.append(b)
                n += int((~b.padding_mask).sum())
                y += int(b.loss_token_counts)
                w += (
                    float(b.model_kwargs["loss_kwargs"]["loss_weights"].sum())
                    if dl.weighted
                    else int(b.loss_token_counts)
                )

            def counts(local=(n, y, w), batches=visual_batches):
                sizes = [image_counts(b, *markers) for b in batches]
                return (*local, sum(i for i, _ in sizes), sum(n for _, n in sizes))

            totals = dl.group.collect(counts)
            images += sum(r[3] for r in totals)
            image_tokens += sum(r[4] for r in totals)
            if tuple(r[0] for r in totals) != u.rank_inputs or tuple(r[1] for r in totals) != u.rank_losses:
                raise ValueError("rank accounting mismatch")
            actual = sum(r[0] for r in totals)
            supervised = sum(r[1] for r in totals)
            if actual != u.global_input_tokens or supervised != u.global_loss_tokens:
                raise ValueError("global accounting mismatch")
            inputs += actual
            check_budget(
                dl.cfg.budget_policy, train.seq_len, dl.target, step + 1, inputs, group_layout=dl.planner.group_layout
            )
            labels += supervised
            weight += sum(r[2] for r in totals)
            if dist.get_rank() == 0:
                _, coords, _ = coordinates(dl.planner.refs, u.per_stream)
                print(json.dumps(dict(step=step, inputs=u.rank_inputs, labels=u.rank_losses, coordinates=coords)))
            dl.commit(step)
        if dist.get_rank() == 0:
            print(
                json.dumps(
                    dict(
                        check_data=True,
                        target=dl.target,
                        budget_policy=dl.cfg.budget_policy,
                        end_policy=dl.cfg.mode,
                        dp=size,
                        dp_shard=shard,
                        ep=model.ep,
                        steps=cfg.training.steps,
                        inputs=inputs,
                        labels=labels,
                        weight=weight,
                        **(dict(planned_slots=planned_slots, executed_slots=executed_slots) if planned_slots else {}),
                        **(dict(images=images, image_tokens=image_tokens) if vision else {}),
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scratch", "pretrain", "sft", "vision-sft"))
    parser.add_argument("--hf-path", required=True, help="Floating-point HF directory from convert_inkling2_loop.py")
    parser.add_argument("--data", required=True, help="Local Grain source for training or --check-data")
    parser.add_argument("--output")
    parser.add_argument("--check-data", action="store_true", help="Check local Grain data with the torchrun CPU ranks")
    parser.add_argument("--resume-step", help="Exact DCP step directory; resume the original schedule in a new output")
    parser.add_argument(
        "--seq-len",
        type=int,
        help=(
            f"Sequence length (default: {MINI_CONTEXT_TOKENS}; sealed Grain resume uses the saved length). "
            "For an older 2048-token run without a Grain seal, pass --seq-len 2048."
        ),
    )
    parser.add_argument(
        "--dp-shard",
        type=int,
        help="FSDP shard degree (-1 for full world). A same-size Grain resume inherits the saved mesh by default.",
    )
    parser.add_argument(
        "--ep",
        type=int,
        help="Expert degree within each shard group. Fresh eight-rank jobs use EP8 with full sharding.",
    )
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=-1,
        help="Global batch in rows (-1 uses the initial DP width or the saved Grain input budget on resume)",
    )
    loop = parser.add_mutually_exclusive_group()
    loop.add_argument("--loop-lr-multiplier", type=float, default=0.5, help="Positive shared-layer LR scale")
    loop.add_argument(
        "--legacy-unscaled-loop",
        dest="loop_lr_multiplier",
        action="store_const",
        const=None,
        help="Reproduce an old checkpoint without a separate shared-layer group",
    )
    parser.add_argument("--freeze-router", action="store_true", help="Freeze only MoE router weights")
    parser.add_argument(
        "--vision-training",
        type=json.loads,
        help="JSON controls for vision-sft backbone and connector. Each accepts freeze and a positive lr_multiplier.",
    )
    parser.add_argument(
        "--freeze-vision-encoder",
        action="store_true",
        help="Freeze the complete Mini vision encoder, including its merger, during Grain SFT",
    )
    parser.add_argument("--router-lr-multiplier", type=float, help="Positive router LR scale, composed with loop LR")
    parser.add_argument(
        "--grain-budget-policy",
        choices=("exact", "cumulative"),
        help="Exact by default. Cumulative SFT admits whole rows across epochs under a fixed step horizon.",
    )
    parser.add_argument(
        "--grain-trim-alignment",
        type=int,
        help="Opt into SFT tail trimming, rounded up per wave. Use a multiple of 128 dividing the sequence length.",
    )
    parser.add_argument(
        "--adamw-moment-cpu-offload-fraction",
        type=float,
        default=0.0,
        help="Fraction of local AdamW moment bytes in pinned host memory, from 0 (default) to 1 (all). "
        "For large moments append pinned_max_round_threshold_mb:1 to PYTORCH_ALLOC_CONF before launch.",
    )
    args = parser.parse_args()
    if not args.output and not args.check_data:
        parser.error("training requires --output")
    args.output = args.output or "."
    model, train, streams = build_config(**vars(args))
    if args.check_data:
        import torch.distributed as dist

        dist.init_process_group("gloo")
        try:
            check_streams(model, train, streams)
        finally:
            dist.destroy_process_group()
    else:
        from titaninfra import OfflineTrainer

        print(OfflineTrainer(model=model, train=train, streams=streams).run())
