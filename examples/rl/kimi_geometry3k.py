"""Single-node Geometry3K GRPO with two Kimi-VL trainer GPUs and one disjoint generator GPU."""

from __future__ import annotations

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.config import EvaluationConfig, FunctionRubricConfig, MessageEnvironmentConfig, RLConfig

_DATASET = "titaninfra.rl.datasets.geometry3k:tasks"
# After vision token expansion, the longest pinned training and validation prompts had 976 and 659 tokens.
_MAX_PROMPT_TOKENS = 1024


def build_config() -> RLConfig:
    """Construct the full recipe without opening the local snapshot or model."""
    return make_kimi_geometry3k_config(
        path="/datasets/geometry3k",
        dump_folder="/outputs/rl",
        ckpt_subdir="/outputs/rl-checkpoints",
    )


def make_kimi_geometry3k_config(
    *,
    path: str,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    device_ids: tuple[str, ...] | None = None,
    smoke: bool = False,
    context_tokens: int | None = None,
) -> RLConfig:
    """Stream distinct training prompts and evaluate on the 300 fixed validation rows.

    Pass the local snapshot root containing data/*.parquet. The optional development
    smoke reuses one training prompt for a single update and skips evaluation.
    Set context_tokens to share a single window between the expanded input and
    one completion. Omitting it preserves the original checkpoint-bound budgets.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a nonempty local Geometry3K snapshot root")
    if type(smoke) is not bool:
        raise ValueError("smoke must be a boolean")
    # Image-conditioned R3 has not yet been validated for this recipe.
    base = make_kimi_math_config(
        dump_folder=dump_folder, ckpt_subdir=ckpt_subdir, base_url=base_url, expert_replay=False
    )
    # Let RLConfig derive the nominal batch from the new draw, not the text recipe.
    data = base.model_dump(exclude={"train": {"global_batch_size"}})
    prompts, siblings, steps = (1, 2, 1) if smoke else (4, 4, 2)
    data["algorithm"].update(num_prompts_per_step=prompts, group_size=siblings)
    data["train"]["steps"] = steps
    # A single generator processes one group at a time, with its siblings in flight together.
    data["resources"].update(device_ids=device_ids, max_concurrent_rollouts=siblings)

    if context_tokens is None:
        # Preserve the historical 8K recipe and its task-pair identity.
        response = (base.train.seq_len - _MAX_PROMPT_TOKENS) // 2
        input_budget = _MAX_PROMPT_TOKENS + response
    else:
        if type(context_tokens) is not int or context_tokens <= _MAX_PROMPT_TOKENS:
            raise ValueError(f"context_tokens must be an integer greater than {_MAX_PROMPT_TOKENS}")
        data["train"]["seq_len"] = data["generator"]["max_model_len"] = context_tokens
        input_budget = _MAX_PROMPT_TOKENS
        response = context_tokens - input_budget
    data["rollout"].update(max_prompt_tokens=_MAX_PROMPT_TOKENS, max_response_tokens=response)
    data["generator"].update(image_inputs=True, max_tokens=response)
    train_kwargs: dict[str, str | int] = {"path": path, "split": "train"}
    if smoke:
        train_kwargs["max_samples"] = 1
    data["environment"] = MessageEnvironmentConfig(
        dataset=_DATASET,
        dataset_mode="fixed_batch" if smoke else "stream",
        dataset_kwargs=train_kwargs,
        factory="titaninfra.rl.gym:make_image_qa_environment",
        max_turns=1,
        max_context_tokens=input_budget,
        timeout_seconds=None,
    )
    data["rubric"] = FunctionRubricConfig(fn="titaninfra.rl.rubrics.geometry3k:geometry3k_reward")
    if not smoke:
        data["evaluation"] = EvaluationConfig(
            dataset=_DATASET,
            dataset_kwargs={"path": path, "split": "validation"},
            sample_count=300,
            before_training=True,
            interval=steps,
            seed=0,
        )
    return RLConfig(**data)
