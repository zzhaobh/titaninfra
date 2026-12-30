"""Inkling-2-Mini RL debugging on one eight-GPU host, with a four-GPU override."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.config import (
    ColocatedGPUConfig,
    DistMuonConfig,
    LengthPenaltyConfig,
    MTPConfig,
    MuonAdamWConfig,
    RLConfig,
    SyncConfig,
)
from titaninfra.data.inkling2_effort import INKLING_EFFORTS, InklingEffortName
from titaninfra.models.inkling2_loop.training import MINI_CONTEXT_TOKENS, MINI_RESPONSE_TOKENS, layer_lr_overrides
from titaninfra.rl.rubrics.math import boxed_math_reward

DEFAULT_REASONING_EFFORT = float(INKLING_EFFORTS["none"])
LEGACY_REASONING_EFFORT = 0.1
DEFAULT_CONCISE_SYSTEM_PROMPT = "Keep the response brief. Show only the reasoning needed to justify the result."


def _check_concise_prompt(text):
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError("concise_system_prompt must be nonblank text or None")


def apply_concise_prompt(messages: Sequence[Mapping[str, Any]], text: str | None) -> tuple[Mapping[str, Any], ...]:
    """Append a brevity instruction to the system message without changing other roles."""
    _check_concise_prompt(text)
    if (
        not isinstance(messages, Sequence)
        or isinstance(messages, (str, bytes))
        or not messages
        or any(not isinstance(item, Mapping) or not isinstance(item.get("role"), str) for item in messages)
    ):
        raise ValueError("expected an ordered, nonempty sequence of role messages")
    if text is None:
        return tuple(messages)
    system = [index for index, message in enumerate(messages) if message["role"] == "system"]
    if not system:
        return ({"role": "system", "content": text}, *messages)
    if system != [0]:
        raise ValueError("concise prompt requires at most one system message at the start")
    first, *rest = messages
    content = first.get("content")
    if isinstance(content, str):
        content = f"{content}\n\n{text}" if content else text
    elif isinstance(content, (tuple, list)) and all(
        isinstance(block, Mapping) and block.get("type") == "text" and isinstance(block.get("text"), str)
        for block in content
    ):
        content = [*content, {"type": "text", "text": text}]
    else:
        raise ValueError("concise prompt requires text-only system content")
    return ({**first, "content": content}, *rest)


def parse_effort(value: str) -> float | InklingEffortName:
    """Parse a CLI argument. JSON recipes use typed numbers or named levels."""
    if value in INKLING_EFFORTS:
        return value
    number = float(value)
    if not 0 <= number <= 0.99:
        raise ValueError("numeric Inkling effort must be in [0, 0.99]")
    return number


def build_config(
    root="/outputs/inkling-mini",
    *,
    gpus: int = 8,
    ep: int | None = None,
    saturated: bool = False,
    expert_replay: bool = True,
    max_candidate_groups: int | None = None,
    optimizer_name: Literal["MuonAdamW", "DistMuon"] = "MuonAdamW",
    dist_muon_compile_ns: bool | None = None,
    dist_muon_ns_backend: Literal["titaninfra", "torchtitan"] | None = None,
    muon_lr: float | None = None,
    mtp: MTPConfig | None = None,
    max_num_documents: int | None = None,
    deterministic_training: bool = False,
    deterministic_flex_dynamic: bool = False,
    context_tokens: int | None = None,
    max_prompt_tokens: int | None = None,
    max_response_tokens: int | None = None,
    concise_system_prompt: str | None = None,
    reasoning_effort: float | InklingEffortName | None = None,
    legacy_reasoning_effort: bool = False,
    temperature: float | None = None,
    length_penalty: LengthPenaltyConfig | None = None,
    loop_lr_multiplier: float | None = 0.5,
    router_lr_multiplier: float | None = None,
    freeze_router: bool = False,
) -> RLConfig:
    """Build the Mini policy and optional detached draft.

    By default EP spans the trainer shard group (1×8 on eight GPUs and
    1×4 on four GPUs). Use `ep=4` with eight GPUs for the historical 2×4
    HSDP topology and its cross-replica packing balance.
    Route replay is enabled by default for every Mini topology. Pass
    `expert_replay=False` for a non-replay comparison.
    The default total window is 32,768 tokens in training and serving.
    The response cap includes thinking and defaults to the lesser of 16,384
    and the context left after the prompt budget. The standard 1,024 prompt
    cap includes rendered image tokens. For the historical 8K/4K recipe use
    context_tokens=8192 and max_response_tokens=4096. Effort accepts an
    Inkling name or a number in [0, 0.99] and defaults to numeric 0.0.
    Use `legacy_reasoning_effort=True` for the historical renderer-only 0.1
    configuration identity. Temperature must be in [0.01, 2].
    Loop layers use half of their scheduled LR by default. Use None only
    to reproduce the legacy parameter groups. The dataset prompt is preserved
    by default. Pass a nonblank `concise_system_prompt` to append an instruction
    to the dataset system message. The optional router multiplier composes
    with the loop multiplier unless router weights are frozen.
    Set `length_penalty` to opt in to training-only reward shaping. Rubric
    rewards remain unchanged.
    For an unfiltered OpenMath comparison use `saturated=True` on both
    arms. Leave `max_candidate_groups` unset for the fixed 32 prompts.
    A value of 48 allows one refill of up to 16 more prompts, with the
    same global batch and request concurrency. Start each arm fresh.
    This historical comparison defaults to MuonAdamW. For complete
    matrices, set `optimizer_name="DistMuon"` and the base `muon_lr`.
    The optional `dist_muon_compile_ns` only controls compilation.
    DistMuon scales each logical matrix by 0.2 times the square root
    of its larger dimension. The scheduler and layer rules also apply.
    """
    _check_concise_prompt(concise_system_prompt)
    if type(gpus) is not int or gpus not in (4, 8):
        raise ValueError("Inkling debug runs require 4 or 8 GPUs")
    ep = gpus if ep is None else ep
    if type(ep) is not int or ep not in (4, 8) or gpus % ep:
        raise ValueError("Inkling EP must be 4 or 8 and divide the trainer GPU count")
    if type(saturated) is not bool or (saturated and gpus != 8):
        raise ValueError("The saturated Inkling recipe requires eight GPUs")
    if max_candidate_groups is not None and not saturated:
        raise ValueError("max_candidate_groups requires the unfiltered OpenMath stream (saturated=True)")
    if optimizer_name not in ("MuonAdamW", "DistMuon"):
        raise ValueError("optimizer_name must be MuonAdamW or DistMuon")
    if optimizer_name == "DistMuon" and muon_lr is None:
        raise ValueError("Mini DistMuon requires an explicit muon_lr for match_rms_adamw scaling")
    if optimizer_name != "DistMuon" and (dist_muon_compile_ns is not None or dist_muon_ns_backend is not None):
        raise ValueError("dist_muon_compile_ns and dist_muon_ns_backend require optimizer_name='DistMuon'")
    if type(expert_replay) is not bool:
        raise ValueError("expert_replay must be a boolean")
    prompts = 32 if saturated else gpus // 2
    siblings = 4
    slots = prompts * siblings
    base = make_kimi_math_config(dump_folder=str(root), ckpt_subdir=f"{root}/checkpoints")
    data = base.model_dump(exclude={"resources"})
    data["model"].update(
        name="inkling2_loop/Mini",
        ep=ep,
        dp_shard=ep,
        dp_replicate=gpus // ep,
        ep_backend="standard",
        ac_mode="full",
        freeze_router=freeze_router,
    )
    # Do not collapse short siblings into a single DP rank during a coverage check.
    data["max_num_documents"] = max_num_documents if max_num_documents is not None else (None if saturated else 1)
    data["renderer"] = {"family": "inkling2_loop"}
    rollout = data["rollout"]
    if type(legacy_reasoning_effort) is not bool or (legacy_reasoning_effort and reasoning_effort is not None):
        raise ValueError("legacy_reasoning_effort requires the historical renderer-only settings")
    if legacy_reasoning_effort:
        data["renderer"]["reasoning_effort"] = LEGACY_REASONING_EFFORT
    else:
        rollout["effort"] = DEFAULT_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
    if temperature is not None:
        rollout["temperature"] = temperature
    prompt_cap = rollout["max_prompt_tokens"] if max_prompt_tokens is None else max_prompt_tokens
    if type(prompt_cap) is not int or prompt_cap < 1:
        raise ValueError("max_prompt_tokens must be a positive integer")
    window = MINI_CONTEXT_TOKENS if context_tokens is None else context_tokens
    if type(window) is not int or window <= prompt_cap:
        raise ValueError("context_tokens must be an integer larger than rollout.max_prompt_tokens")
    available = window - prompt_cap
    response_cap = min(MINI_RESPONSE_TOKENS, available) if max_response_tokens is None else max_response_tokens
    if type(response_cap) is not int or not 1 <= response_cap <= available:
        raise ValueError(
            "max_response_tokens must be a positive integer fitting context_tokens after max_prompt_tokens"
        )
    rollout.update(max_prompt_tokens=prompt_cap, max_response_tokens=response_cap)
    data["train"]["seq_len"] = window
    # Drop the base Kimi recipe's explicit copies. RLConfig applies the
    # validated rollout values to vLLM and policy scoring together.
    data["generator"].pop("temperature", None)
    data["generator"].pop("max_tokens", None)
    data["generator"].update(max_model_len=window, request_timeout_seconds=None)
    data["environment"].update(timeout_seconds=None)
    data["generator"].update(stop_token_ids=(200006,), enforce_eager=True)
    # RLConfig resolves Mini routing geometry and cache isolation.
    # Discard the Kimi recipe's resolved routing settings.
    data["algorithm"].pop("expert_replay", None)
    data["generator"].pop("enable_prefix_caching", None)
    data["generator"].pop("inkling2_r3_cache_isolation", None)
    if not expert_replay:
        data["algorithm"]["expert_replay"] = {"enabled": False}
        data["generator"].update(enable_prefix_caching=False, inkling2_r3_cache_isolation=False)
    data["algorithm"].update(num_loss_chunks=8, group_size=siblings, num_prompts_per_step=prompts)
    if max_candidate_groups is not None:
        data["algorithm"]["max_candidate_groups"] = max_candidate_groups
    if length_penalty is not None:
        data["algorithm"]["length_penalty"] = length_penalty
    dataset = "openmath_pool" if saturated else "hard_math"
    data["environment"].update(
        dataset=f"examples.rl.inkling2_mini_grpo:{dataset}",
        dataset_kwargs={"concise_system_prompt": concise_system_prompt} if concise_system_prompt is not None else {},
        dataset_mode="stream",
    )
    data["rubric"]["fn"] = boxed_math_reward
    data["schedule"] = SyncConfig()
    data["resources"] = ColocatedGPUConfig(
        gpus=gpus,
        shared_gpu_memory_utilization=0.45,
        sleep_level=1,
        sleep_preserve_parameter_names=ColocatedGPUConfig.serving_preserve_parameter_globs("inkling2_loop"),
        device_ids=tuple(map(str, range(gpus))),
        startup_timeout_seconds=base.resources.startup_timeout_seconds,
        rollout_workers=1 if saturated else prompts,
        global_rollout_pool=saturated,
        max_concurrent_rollout_groups=prompts,
        max_concurrent_rollouts=64 if saturated else slots,
    )
    adam = base.train.optimizer
    overrides = layer_lr_overrides(
        "Mini",
        loop_lr_multiplier=loop_lr_multiplier,
        router_lr_multiplier=router_lr_multiplier,
        freeze_router=freeze_router,
    )
    if optimizer_name == "MuonAdamW":
        optimizer = MuonAdamWConfig(
            lr=adam.lr,
            beta1=adam.beta1,
            beta2=adam.beta2,
            eps=adam.eps,
            weight_decay=adam.weight_decay,
            implementation=adam.implementation,
            state_dtype=adam.state_dtype,
            layer_lr_overrides=overrides,
            muon_lr=1e-4 if muon_lr is None else muon_lr,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_ns_steps=5,
            muon_weight_decay=0.0,
            muon_min_ndim_size=4096,
            muon_scale_factor=1.0,
            muon_ns_dtype="bf16",
            muon_gather_mode=False,
            muon_include_router=False,
        )
    else:
        optimizer = DistMuonConfig(
            lr=adam.lr,
            beta1=adam.beta1,
            beta2=adam.beta2,
            eps=adam.eps,
            weight_decay=adam.weight_decay,
            implementation=adam.implementation,
            state_dtype=adam.state_dtype,
            layer_lr_overrides=overrides,
            muon_lr=1e-4 if muon_lr is None else muon_lr,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_ns_steps=5,
            muon_weight_decay=0.0,
            muon_min_ndim_size=4096,
            muon_scale_factor=0.2,
            muon_ns_dtype="bf16",
            muon_gather_mode=True,
            muon_include_router=False,
            dist_muon_compile_ns=dist_muon_compile_ns,
            dist_muon_ns_backend=dist_muon_ns_backend,
        )
        data["train"]["freeze_params"] = ["vision_encoder"]
    data["train"].update(global_batch_size=slots, optimizer=optimizer)
    data["train"].update(steps=2, ckpt_interval=1, keep_latest_k=2)
    if saturated:
        data["generator"]["max_num_seqs"] = 8
    data["deterministic_training"] = deterministic_training
    data["deterministic_flex_dynamic"] = deterministic_flex_dynamic
    if deterministic_training:
        data["train"]["seed"] = 0
    if mtp is not None:
        data["mtp"] = mtp
    return RLConfig(**data)


def build_mtp_config(
    root="/outputs/inkling-mini-mtp",
    *,
    mtp: MTPConfig,
    ep: int | None = None,
    max_num_documents: int | None = None,
    rollout_draft: Literal["factory", "online"] | None = None,
    sleep_level: Literal[1, 2] = 1,
    dspark_verify_cap: int | None = None,
    single_decode_split: bool = False,
    inkling2_warm_target_pair_sha256: str | None = None,
    deterministic_training: bool = False,
    deterministic_flex_dynamic: bool = False,
    context_tokens: int | None = None,
    max_prompt_tokens: int | None = None,
    max_response_tokens: int | None = None,
    concise_system_prompt: str | None = None,
    reasoning_effort: float | InklingEffortName | None = None,
    legacy_reasoning_effort: bool = False,
    temperature: float | None = None,
    length_penalty: LengthPenaltyConfig | None = None,
    loop_lr_multiplier: float | None = 0.5,
    router_lr_multiplier: float | None = None,
    freeze_router: bool = False,
) -> RLConfig:
    """Eight-GPU R3 training recipe with a detached Mini draft.

    Defaults to 1×8 EP8; explicitly pass `ep=4` for the 2×4 EP4 layout.

    Start with the TorchTitan debug auxiliary scale of 0.3, shared across
    seven Mini prediction positions. The eight policy loss chunks and the
    draft anchor chunk size have separate memory budgets. The original
    draft has three decoder layers and needs the unconverted raw directory.

    Leave rollout_draft unset for target-only serving. Use "factory" for a
    fixed speculative baseline or "online" to require verified replacement
    at each target commit. Optionally bound vLLM verification to 1–7 tokens
    per request with dspark_verify_cap. None retains native scheduling. All
    seven prediction depths stay trainable. For matched SM90 experiments,
    single_decode_split=True forces one positive target split in both
    target-only and speculative arms. It can change the baseline scores.
    When starting from SFT, supply a
    trusted digest of the converted HF and packed vLLM target identities.
    Both must come from a separately verified run on the same release.
    """
    if not isinstance(mtp, MTPConfig):
        raise ValueError("build_mtp_config requires an MTPConfig")
    base = build_config(
        root,
        ep=ep,
        saturated=True,
        optimizer_name="MuonAdamW",
        mtp=mtp,
        max_num_documents=max_num_documents,
        deterministic_training=deterministic_training,
        deterministic_flex_dynamic=deterministic_flex_dynamic,
        context_tokens=context_tokens,
        max_prompt_tokens=max_prompt_tokens,
        max_response_tokens=max_response_tokens,
        concise_system_prompt=concise_system_prompt,
        reasoning_effort=reasoning_effort,
        legacy_reasoning_effort=legacy_reasoning_effort,
        temperature=temperature,
        length_penalty=length_penalty,
        loop_lr_multiplier=loop_lr_multiplier,
        router_lr_multiplier=router_lr_multiplier,
        freeze_router=freeze_router,
    )
    retained = base.resources.sleep_preserve_parameter_names
    if sleep_level == 2:
        if rollout_draft != "factory":
            raise ValueError("level-2 sleep requires the factory rollout draft")
        retained = ["visual.*", "draft.*"]
    resources = base.resources.model_copy(
        update={"sleep_level": sleep_level, "sleep_preserve_parameter_names": retained}
    )
    generator = {"inkling2_dspark": rollout_draft, "inkling2_single_decode_split": single_decode_split}
    if dspark_verify_cap is not None:
        generator["inkling2_dspark_verify_cap"] = dspark_verify_cap
    if inkling2_warm_target_pair_sha256 is not None:
        generator["inkling2_warm_target_pair_sha256"] = inkling2_warm_target_pair_sha256
    return base.model_copy(update={"resources": resources, "generator": base.generator.model_copy(update=generator)})


def openmath_pool(*, concise_system_prompt: str | None = None):
    """Use the full pinned, deduplicated seed-0 pool in source schedule order."""
    from titaninfra.config import OpenMathDatasetConfig

    _check_concise_prompt(concise_system_prompt)
    samples = tuple(OpenMathDatasetConfig(seed=0, max_samples=128).build())
    if len(samples) != 128 or len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError("Expected 128 distinct pinned OpenMath prompts")
    if concise_system_prompt is None:
        return samples
    return tuple(
        replace(sample, messages=apply_concise_prompt(sample.messages, concise_system_prompt)) for sample in samples
    )


def hard_math(*, concise_system_prompt: str | None = None):
    """Draw fresh groups from the first eight seed-0 training prompts scoring 2–6 of 8."""
    pool = openmath_pool(concise_system_prompt=concise_system_prompt)
    by_id = {sample.sample_id: sample for sample in pool}
    ids = (
        "openmath-704659d94994",
        "openmath-d2dfae634bde",
        "openmath-9b494e0d9e06",
        "openmath-a1d8480bc2fc",
        "openmath-788d041a8d09",
        "openmath-1e4dd6eb454f",
        "openmath-b5c440ae7b05",
        "openmath-507c74fc4883",
    )
    return [by_id[key] for key in ids]
