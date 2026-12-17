"""Experimental four-device Inkling Mini GRPO recipe."""

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl import RLConfig
from titaninfra.rl.config import ScheduleMode, SyncConfig


def build_config(root="/outputs/inkling-mini") -> RLConfig:
    data = make_kimi_math_config(dump_folder=str(root), ckpt_subdir=f"{root}/checkpoints").model_dump()
    data["model"].update(name="inkling2_loop/Mini", ep=4, dp_shard=-1, ep_backend="standard", ac_mode="full")
    data["renderer"] = {
        "family": "inkling2_loop", "reasoning_effort": 0.1,
    }
    data["rollout"].update(max_response_tokens=1024)
    data["generator"].update(max_tokens=1024, max_model_len=2048, request_timeout_seconds=120)
    data["environment"].update(timeout_seconds=120)
    data["generator"].update(stop_token_ids=(200006,), enforce_eager=True, enable_sleep_mode=True, sleep_level=1)
    data["algorithm"].update(num_loss_chunks=8, group_size=4, num_prompts_per_step=2)
    data["environment"].update(dataset="examples.rl.inkling2_mini_grpo:hard_math", dataset_kwargs={},
                               dataset_mode="stream")
    data["rubric"]["fn"] = "titaninfra.rl.rubrics.math:boxed_math_reward"
    data["schedule"] = SyncConfig(mode=ScheduleMode.COLOCATED_SLEEP)
    data["resources"].update(trainer_gpus=4, generator_gpus=4, colocate_generators=True,
                             colocated_gpu_memory_utilization=0.40,
                             device_ids=("0", "1", "2", "3"), max_concurrent_rollouts=8)
    data["train"].update(global_batch_size=8, optimizer_name="MuonAdamW", muon_lr=1e-4)
    data["train"].update(steps=2, ckpt_interval=1, keep_latest_k=2)
    return RLConfig(**data)


def hard_math():
    """Use fresh pairs from the first eight seed-0 training prompts scoring 2–6 of 8."""
    from titaninfra.rl.datasets.openmath import OpenMathDataset

    pool = OpenMathDataset.Config(seed=0, max_samples=128).build()
    by_id = {sample.sample_id: sample for sample in pool}
    ids = (
        "openmath-704659d94994", "openmath-d2dfae634bde",
        "openmath-9b494e0d9e06", "openmath-a1d8480bc2fc",
        "openmath-788d041a8d09", "openmath-1e4dd6eb454f",
        "openmath-b5c440ae7b05", "openmath-507c74fc4883",
    )
    return [by_id[key] for key in ids]
