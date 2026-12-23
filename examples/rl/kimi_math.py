"""Real P2 Kimi math recipe: upstream Kimi-VL-A3B + pinned GSM8K train split.

The first production-grade :class:`~titaninfra.rl.config.RLConfig` recipe
(design §4.1): the case57 ``kimi_k2_7/Kimi-VL-A3B`` model configuration (bf16
compute with fp32 master weights and fp32 optimizer state, EP=2 over FSDP with
TP=PP=CP=1, flex attention with block-causal masks, selective activation
checkpointing, no compile) trained with GRPO — 2-sample groups from a single
prompt per update, token-mean loss — on the pinned-revision GSM8K train split
through the trusted examples math functions.

Every algorithm/numeric field is explicit: AdamW numerics with lr=1e-6, local
batch 1, global batch 2 (one prompt x group of 2), seq_len 8192, 2 optimizer
updates, no warmup, and the vision tower + projector frozen by their real FQN
patterns. Sampling is the controlled point (temperature=0.5, top_p=1,
top_k=0, seed=0, processed logprobs) with a 7168-token response budget mirrored
by the generator, which starts at policy_version=0 with the server's ``default``
weight version; weights move over nccl in bfloat16 and the strict-native
consistency thresholds are stated explicitly.

The Monarch topology pins 2 trainer GPUs + 1 generator GPU + 1 rollout worker
on the explicit device ids ``("1", "2", "3")``; the dataset kwargs fix the
GSM8K ``train`` split, seed 0, 4 samples and a 4096-character prompt budget.
The explicit 1800-second startup budget covers a large DCP restore, fresh vLLM
startup and committed-weight replay under one bounded provisioning phase.

For live two-update smoke runs, ``make_kimi_math_config(smoke_sample_id=...)``
keeps every model/train/algorithm field and swaps only the environment to the
trusted :func:`smoke_dataset`: one real pinned-revision GSM8K train sample
(derived-id form ``gsm8k-<sha1(question)[:12]>``), resolved by scanning the
full train split in source order and repeated ``SMOKE_REPEAT`` times; an
unknown id fails loud. The GSM8K ``test`` split is never reachable here — the
trusted dataset config only admits ``train`` / ``validation``.
"""

from __future__ import annotations

from collections.abc import Iterator

from titaninfra.config.model import ModelConfig
from titaninfra.config.train import TrainConfig
from titaninfra.data.sft.encoders.kimi_vl import KIMI_VL_IM_END_TOKEN_ID
from titaninfra.rl import (
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    MonarchConfig,
    RLConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    VLLMConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.backends.vllm.config import DEFAULT_ROLLOUT_TEMPERATURE
from titaninfra.rl.datasets.gsm8k import GSM8KDataset
from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.services.trainer import serving_preserve_parameter_globs
from titaninfra.rl.types import Sample

# Trusted import paths: the pinned-revision GSM8K dataset config and the
# examples math rollout/reward functions.
GSM8K_DATASET_PATH = "titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config"
ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
REWARD_FN_PATH = "examples.rl.math_env:reward"

# Trusted import path of the real smoke dataset below, selected by the recipe
# factory when ``smoke_sample_id`` is given.
SMOKE_DATASET_PATH = "examples.rl.kimi_math:smoke_dataset"

# Fixed GSM8K construction arguments: train split only (the test split must
# never feed training), deterministic seed, 4 samples, 4096-char prompt cap.
DATASET_KWARGS = {
    "split": "train",
    "seed": 0,
    "max_samples": 4,
    "max_prompt_chars": 4096,
}

# Compatibility alias; the family encoder owns the literal token definition.
KIMI_IM_END_TOKEN_ID = KIMI_VL_IM_END_TOKEN_ID

_GROUP_SIZE = 2
_NUM_PROMPTS_PER_STEP = 1
# Kimi-VL-Thinking is a reasoning model: it spends its budget thinking before
# answering, so a short response budget truncates every rollout before the
# answer appears. Length finishes are excluded before GRPO normalization.
# The response budget fills the sequence after 1024 prompt tokens.
_MAX_RESPONSE_TOKENS = 7168
KIMI_STARTUP_TIMEOUT_SECONDS = 1800.0
# A rollout is bounded by its token budget, not by wall-clock time: a
# thinking model can spend thousands of tokens on one request, so a timeout
# would kill the rollout before the answer appears. Both deadlines stay unset
# and ``max_response_tokens`` bounds the generation.
_ROLLOUT_TIMEOUT_SECONDS = None

# Smoke-mode invariants: one real pinned GSM8K train sample, repeated 16
# times (two updates x one prompt per step, with headroom). The id is the
# derived ``gsm8k-<sha1(question)[:12]>`` form of a real pinned-revision train
# row.
SMOKE_SAMPLE_ID = "gsm8k-cf1b0625c043"
SMOKE_REPEAT = 16


def smoke_dataset(
    sample_id: str = SMOKE_SAMPLE_ID,
    repeat: int = SMOKE_REPEAT,
) -> Iterator[Sample]:
    """Real smoke dataset: one pinned GSM8K train sample, repeated in order.

    The sample is looked up by ``sample_id`` in the full fixed pinned-revision
    GSM8K **train** split (source order: no seed shuffle, no subsampling, and
    the trusted dataset config cannot even represent the GSM8K test split),
    then yielded ``repeat`` times as fresh copies in order. An unknown id fails
    loud — the smoke run must come from a real pinned train sample, never from
    a synthetic stand-in or a relaxed source. Only the trusted conversion
    (``gsm8k_sample`` via ``GSM8KDataset.Config.build``) touches the rows, so
    the repeated samples carry the real ``source`` / ``revision`` / ``split``
    provenance in their metadata.
    """
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"smoke sample_id must be a nonempty string, got {sample_id!r}")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"smoke repeat must be an integer >= 1, got {repeat!r}")
    sample = _find_smoke_sample(sample_id)
    for _ in range(repeat):
        yield Sample(
            sample_id=sample.sample_id,
            messages=sample.messages,
            metadata=dict(sample.metadata),
        )


def _find_smoke_sample(sample_id: str) -> Sample:
    """Scan the full fixed GSM8K train split in source order for ``sample_id``."""
    for sample in GSM8KDataset.Config(split="train").build():
        if sample.sample_id == sample_id:
            return sample
    raise ValueError(
        f"smoke sample {sample_id!r} was not found in the fixed GSM8K train "
        "split (openai/gsm8k@740312add88f781978c0658806c59bc2815b9866); the "
        "smoke dataset must resolve a real pinned train sample"
    )


def build_config() -> RLConfig:
    """Build the minimal math recipe with neutral artifact roots and no I/O."""
    return make_kimi_math_config(
        dump_folder="/outputs/rl",
        ckpt_subdir="/outputs/rl-checkpoints",
    )


def make_kimi_math_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    smoke_sample_id: str | None = None,
    expert_replay: bool = True,
) -> RLConfig:
    """Build the real P2 Kimi math RL recipe.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        smoke_sample_id: optional fixed GSM8K train sample id. When given, the
            environment switches from the pinned 4-sample GSM8K train config to
            the trusted :func:`smoke_dataset` over that single real sample
            (repeated ``SMOKE_REPEAT`` times); every model/train/algorithm
            field is untouched. ``None`` keeps the default GSM8K recipe.
        expert_replay: capture and replay the rollout's MoE expert IDs. Set
            explicitly to False only for a target-only comparison.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe.
    """
    if smoke_sample_id is not None and (
        not isinstance(smoke_sample_id, str) or not smoke_sample_id
    ):
        raise ValueError(
            f"smoke_sample_id must be a nonempty string or None, got {smoke_sample_id!r}"
        )
    model = ModelConfig(
        name="kimi_k2_7/Kimi-VL-A3B",
        dtype="bf16",
        param_dtype="fp32",
        attn_backend="flex",
        attn_mask_type="block_causal",
        ac_mode="selective",
        compile=False,
        ep=2,
        tp=1,
        pp=1,
        cp=1,
        dp_shard=-1,
        dp_replicate=1,
    )
    train = TrainConfig(
        optimizer_name="AdamW",
        lr=1e-6,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        optimizer_state_dtype="fp32",
        min_lr_ratio=0.1,
        lr_decay_type="cosine",
        max_grad_norm=1.0,
        local_batch_size=1,
        global_batch_size=_GROUP_SIZE * _NUM_PROMPTS_PER_STEP,
        seq_len=8192,
        steps=2,
        warmup_steps=0,
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        ckpt_interval=1,
        # Text-only math RL keeps the upstream vision tower and projector
        # frozen. The upstream KimiK25Model names its tower vision_encoder;
        # the other patterns preserve compatibility with native KimiVLModel.
        freeze_params=["vision_tower", "vision_encoder", "projector"],
    )
    algorithm = GRPOConfig(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS_PER_STEP,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        expert_replay=ExpertReplayConfig(enabled=expert_replay),
    )
    environment = FunctionEnvConfig(
        dataset=(
            GSM8K_DATASET_PATH if smoke_sample_id is None else SMOKE_DATASET_PATH
        ),
        rollout_fn=ROLLOUT_FN_PATH,
        max_turns=1,
        timeout_seconds=_ROLLOUT_TIMEOUT_SECONDS,
        dataset_kwargs=(
            dict(DATASET_KWARGS)
            if smoke_sample_id is None
            else {"sample_id": smoke_sample_id, "repeat": SMOKE_REPEAT}
        ),
    )
    rollout = RolloutConfig(
        temperature=DEFAULT_ROLLOUT_TEMPERATURE,
        top_p=1,
        top_k=0,
        max_prompt_tokens=1024,
        max_response_tokens=_MAX_RESPONSE_TOKENS,
        logprobs_mode="processed_logprobs",
        seed=0,
    )
    resources = MonarchConfig(
        trainer_gpus=2,
        generator_gpus=1,
        rollout_workers=1,
        max_concurrent_rollouts=_GROUP_SIZE * _NUM_PROMPTS_PER_STEP,
        startup_timeout_seconds=KIMI_STARTUP_TIMEOUT_SECONDS,
        device_ids=("1", "2", "3"),
    )
    generator = VLLMConfig(
        base_url=base_url,
        max_tokens=_MAX_RESPONSE_TOKENS,
        max_model_len=8192,
        # The sampling point is the rollout's; the root config derives these
        # from it, so the server and the trainer cannot drift apart.
        temperature=DEFAULT_ROLLOUT_TEMPERATURE,
        top_p=1,
        top_k=0,
        # Mirrors RolloutConfig(seed=0): the client derives a stable
        # per-request seed from each request id mixed with this seed.
        seed=0,
        stop_token_ids=(KIMI_IM_END_TOKEN_ID,),
        policy_version=0,
        expected_weight_version="default",
        enable_prefix_caching=expert_replay,
        # A progressing response is bounded by tokens, even under contention.
        request_timeout_seconds=_ROLLOUT_TIMEOUT_SECONDS,
        # The trainer trains the language model only, so the vision tower
        # and the multimodal projector stay as they were on the server. vLLM
        # expects every update to resend the parameters the cold start
        # loaded, so it has to be told to keep these.
        sleep_preserve_parameter_names=serving_preserve_parameter_globs("kimi_vl"),
        # A full-model checksum walks every parameter tensor of the 3B MoE
        # model, which takes minutes; the default 30-second request timeout
        # aborts a healthy server mid-checksum.
        weight_request_timeout_seconds=KIMI_STARTUP_TIMEOUT_SECONDS,
    )
    return RLConfig(
        model=model,
        train=train,
        algorithm=algorithm,
        environment=environment,
        rubric=FunctionRubricConfig(fn=REWARD_FN_PATH),
        rollout=rollout,
        resources=resources,
        generator=generator,
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )
