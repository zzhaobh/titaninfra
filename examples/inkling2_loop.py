"""Four-GPU Inkling 2 Mini training with MDS or a read-only four-rank Grain data check."""

import argparse
from pathlib import Path

from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer
from titaninfra.config.data import ResolutionPolicy


def build_config(
    mode: str,
    *,
    hf_path: str,
    data: str,
    output: str,
    seq_len: int = 2048,
    resume_step: str | None = None,
    check_data: bool = False,
    grain_budget_policy: str = "exact",
) -> tuple[ModelConfig, TrainConfig, list[StreamConfig]]:
    if mode not in ("scratch", "pretrain", "sft", "vision-sft"):
        raise ValueError(f"Unknown Inkling 2 Mini training mode: {mode}")
    if check_data and resume_step is not None:
        raise ValueError("--resume-step is unavailable for --check-data")
    if resume_step is not None:
        if not (Path(resume_step) / ".metadata").is_file():
            raise ValueError(f"Expected a complete DCP step with .metadata: {resume_step}")
        if (Path(output) / "checkpoints").exists():
            raise FileExistsError(f"Use a fresh output directory for --resume-step: {output}")
    scratch = mode == "scratch"
    sft = mode in ("sft", "vision-sft")
    cumulative = grain_budget_policy == "cumulative"
    if cumulative and not (check_data and sft):
        raise ValueError("cumulative requires Grain sft or vision-sft (--check-data in the public recipe)")
    model = ModelConfig(
        name="inkling2_loop/Mini",
        dtype="bf16",
        param_dtype="fp32",
        dp_shard=4,
        dp_replicate=1,
        tp=1,
        cp=1,
        pp=1,
        ep=2 if mode == "pretrain" else 4,
        ep_backend="standard",
        freeze_expert_bias=not scratch,
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="full",
        compile=False,
    )
    train = TrainConfig(
        data_backend="grain",
        grain_budget_policy=grain_budget_policy,
        grain_end_policy="infinite" if cumulative else "strict",
        local_batch_size=1,
        global_batch_size=4,
        seq_len=seq_len,
        steps=15 if sft else 20,
        optimizer_name="AdamW",
        lr=5e-6 if sft else (1e-4 if scratch else 1e-5),
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        optimizer_state_dtype="bf16",
        max_grad_norm=1.0,
        warmup_steps=3 if sft else 5,
        min_lr_ratio=0.1,
        lr_decay_type="cosine",
        chunked_loss=True,
        loss_num_chunks=8,
        seed=42,
        shuffle=True,
        shuffle_seed=42,
        num_workers=1,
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
    from titaninfra.engine.pretrain import _build_quantization_config, build_model_spec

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
        build_quantization_config_fn=_build_quantization_config,
    )


def check_budget(policy, seq_len, target, completed, inputs):
    error = inputs - completed * target
    if policy == "cumulative":
        if -seq_len <= 2 * error < seq_len:
            return
    elif policy == "exact" and error == 0:
        return
    raise ValueError(f"incomplete input budget: {policy=} {completed=} {inputs=} {target=}")


def check_streams(model, train, streams):
    import json
    from contextlib import closing

    import torch.distributed as dist

    from titaninfra.engine.grain import bind_schedule, coordinates

    size = dist.get_world_size()
    if (
        size != model.dp_shard * model.dp_replicate
        or size != 4
        or max(model.tp, model.cp, model.pp) != 1
        or model.ep not in (2, 4)
    ):
        raise ValueError("expected four world DP ranks with EP=2 or EP=4")
    cfg = preview_config(model, train, streams)
    tok = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    vision = streams[0].resolution_policy is not None
    if vision:
        vocab = tok.get_vocab()
        markers = vocab["<|content_image|>"], vocab["<|end_message|>"]
    images = image_tokens = 0
    inputs = labels = 0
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
            for _ in range(u.gas):
                b = next(it)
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
            check_budget(dl.cfg.budget_policy, train.seq_len, dl.target, step + 1, inputs)
            labels += supervised
            weight += sum(r[2] for r in totals)
            if dist.get_rank() == 0:
                _, coords = coordinates(dl.planner.refs, u.per_stream)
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
                        ep=model.ep,
                        steps=cfg.training.steps,
                        inputs=inputs,
                        labels=labels,
                        weight=weight,
                        **(dict(images=images, image_tokens=image_tokens) if vision else {}),
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scratch", "pretrain", "sft", "vision-sft"))
    parser.add_argument("--hf-path", required=True, help="Floating-point HF directory from convert_inkling2_loop.py")
    parser.add_argument("--data", required=True, help="MDS for training, local Grain source for --check-data")
    parser.add_argument("--output")
    parser.add_argument("--check-data", action="store_true", help="Check local Grain data with four CPU ranks")
    parser.add_argument("--resume-step", help="Exact DCP step directory; resume the original schedule in a new output")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grain-budget-policy", choices=("exact", "cumulative"), default="exact")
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
        print(Trainer(model=model, train=train, streams=streams))
