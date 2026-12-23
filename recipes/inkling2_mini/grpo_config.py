"""Synchronous Mini math GRPO with replayed expert routes and colocated vLLM."""

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.rl import RLConfig


def build_grpo(*, output, gpus, ep, long_context, saturated, resume_step, steps=2, record_routes=False):
    # Set both budgets here. The family factory applies one window to the
    # trainer and the generator and derives the processed sampling settings.
    cfg = build_config(
        root=str(output),
        gpus=gpus,
        ep=ep,
        expert_replay=True,
        context_tokens=32768 if long_context else 8192,
        max_prompt_tokens=1024,
        max_response_tokens=16384 if long_context else 4096,
        reasoning_effort=0.0,
        temperature=0.5,
        loop_lr_multiplier=0.5,
        # Coverage mode keeps short siblings on separate rows. Saturation
        # also switches to the larger prompt pool and 32 groups per step.
        saturated=saturated,
        max_num_documents=None if saturated else 1,
    )
    settings = cfg.model_dump()
    # Keep the learning rates independent of the number of colocated workers.
    settings["train"].update(
        steps=steps,
        optimizer_name="MuonAdamW",
        lr=1e-6,
        muon_lr=1e-4,
        max_grad_norm=1.0,
        ckpt_interval=1 if steps <= 2 else 10,
        keep_latest_k=2,
    )
    if saturated:
        # Size a deterministic stream for the whole horizon plus spare groups
        # for skipped updates. Changing scan_rows reshuffles the candidate pool.
        prompts = cfg.algorithm.num_prompts_per_step * steps
        pool = max(128, prompts + prompts // 4)
        settings["environment"].update(
            dataset="titaninfra.rl.datasets.openmath:OpenMathDataset.Config",
            dataset_kwargs={"seed": 0, "max_samples": pool, "scan_rows": max(1024, 8 * pool)},
        )
    if resume_step:
        settings["train"]["resume_from"] = str(resume_step)
    settings["algorithm"].update(clip_epsilon=0.2, kl_coef=0.0, loss_reduction="token_mean")
    # Live route replay and persisting its large per-token tensors are separate.
    settings["algorithm"]["expert_replay"]["record_artifacts"] = record_routes
    # Save action evidence before tuning packing, cache behavior or concurrency.
    settings["diagnostics"].update(
        record_rollouts=True,
        block_metrics=True,
        logprob_ulp=True,
        parity={"mode": "native"},
        resources={"enabled": True, "training_memory": True, "vllm_scrape": True},
    )
    return RLConfig.model_validate(settings)
