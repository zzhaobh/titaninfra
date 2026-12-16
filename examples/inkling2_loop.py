"""Four-GPU Inkling 2 Mini training with native TitanInfra text or image-message MDS."""

import argparse
from pathlib import Path

from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer
from titaninfra.config.data import ResolutionPolicy


def build_config(
    mode: str, *, hf_path: str, data: str, output: str, seq_len: int = 2048, resume_step: str | None = None
) -> tuple[ModelConfig, TrainConfig, list[StreamConfig]]:
    if mode not in ("scratch", "pretrain", "sft", "vision-sft"):
        raise ValueError(f"Unknown Inkling 2 Mini training mode: {mode}")
    if resume_step is not None:
        if not (Path(resume_step) / ".metadata").is_file():
            raise ValueError(f"Expected a complete DCP step with .metadata: {resume_step}")
        if (Path(output) / "checkpoints").exists():
            raise FileExistsError(f"Use a fresh output directory for --resume-step: {output}")
    scratch = mode == "scratch"
    sft = mode in ("sft", "vision-sft")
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
        epoch_size_margin=2.0,
    )
    return model, train, [stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scratch", "pretrain", "sft", "vision-sft"))
    parser.add_argument("--hf-path", required=True, help="Floating-point HF directory from convert_inkling2_loop.py")
    parser.add_argument("--data", required=True, help="MDS stream prepared with the inkling2_loop tokenizer")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-step", help="Exact DCP step directory; resume the original schedule in a new output")
    parser.add_argument("--seq-len", type=int, default=2048)
    model, train, streams = build_config(**vars(parser.parse_args()))
    print(Trainer(model=model, train=train, streams=streams))
