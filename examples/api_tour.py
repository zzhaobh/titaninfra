"""One-file tour of TitanInfra's public data, training, and utility APIs.

Preview the CPT recipe by default. Pass --train to start from local Qwen3-8B
weights with raw inputs or complete RecordV1 bundles.
"""

import argparse
import json
from pathlib import Path

from titaninfra import (
    MoEHealthPlugin,
    TrainResult,
    compare_losses,
    diagnose_hf_checkpoint,
    download_hf_assets,
    from_hf,
    get_template,
    list_templates,
    register_template,
    to_hf,
)
from titaninfra.config import (
    AdamWConfig,
    CosineSchedulerConfig,
    ModelConfig,
    MoEBiasSchedule,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages

HF_CHECKPOINT = "/models/Qwen3-8B"
TEXT_STREAM = "text"
CHAT_STREAM = "messages"

MODEL_DEFAULTS = {
    "dtype": "bf16",
    "param_dtype": "fp32",
    "attn_backend": "flex",
    "attn_mask_type": "block_causal",
    "ac_mode": "none",
    "compile": False,
}
MODEL_NAMES = (
    "qwen3/debugmodel",
    "qwen2_5/debugmodel_titaninfra",
    "llama3/debugmodel",
    "deepseek_v3/debugmodel",
    "deepseek_v4/debugmodel",
    "gpt_oss/debugmodel",
    "gemma4/debugmodel",
    "qwen3_5/debugmodel",
)


def build_model_configs() -> dict[str, ModelConfig]:
    """Build several model families with the same parallel/precision policy."""
    return {name: ModelConfig(name=name, **MODEL_DEFAULTS) for name in MODEL_NAMES}


def build_config(
    text: str = "/data/raw/pretrain.jsonl",
    messages: str = "/data/raw/sft.parquet",
    *,
    model_dir: str = HF_CHECKPOINT,
    output: str = "./outputs",
) -> tuple[ModelConfig, TrainConfig, list[StreamConfig]]:
    """CPT requires a Qwen3 fast tokenizer with EOS and a chat template. BOS is optional."""
    model = ModelConfig(name="qwen3/8B", **MODEL_DEFAULTS)
    train = TrainConfig(
        grain_end_policy="strict",
        tokenizer_path=str(model_dir),
        dump_folder=str(output),
        local_batch_size=1,
        global_batch_size=8,
        seq_len=4096,
        steps=1000,
        optimizer=AdamWConfig(
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            state_dtype="fp32",
        ),
        scheduler=CosineSchedulerConfig(
            min_lr_ratio=0.1,
            warmup_steps=100,
        ),
        max_grad_norm=1.0,
    )
    streams = [
        StreamConfig(
            local=str(text),
            stream_id=None if (Path(text) / "manifest.json").is_file() else TEXT_STREAM,
            data_type="text",
            add_bos_eos=True,
            proportion=0.7,
            pack_strategy=PackStrategy.HARD_TRUNCATE,
        ),
        StreamConfig(
            local=str(messages),
            stream_id=None if (Path(messages) / "manifest.json").is_file() else CHAT_STREAM,
            data_type="messages",
            proportion=0.3,
            pack_strategy=PackStrategy.FULL_SAMPLE,
        ),
    ]
    return model, train, streams


def convert_records(text, messages, output):
    """Optionally export both raw sources into new bundles under an existing directory."""
    from titaninfra.data.grain_records import convert, inspect, read, write

    def verify(dst, baseline):
        report = inspect(dst, baseline=baseline, stream_id=baseline.stream_id)
        if not (report.same_identity and report.same_content):
            raise ValueError(f"{baseline.stream_id} export mismatch: {report}")
        return report

    text_rows = read(text, stream_id=TEXT_STREAM)
    chat_rows = read(messages, stream_id=CHAT_STREAM)
    text_dst = Path(output) / "text.parquet"
    chat_dst = Path(output) / "messages.jsonl"
    write(text_rows, text_dst)
    text_report = verify(text_dst, text_rows)
    convert(messages, chat_dst, stream_id=CHAT_STREAM)
    return text_report, verify(chat_dst, chat_rows)


def encode_messages(tokenizer) -> None:
    """Validate, convert, and natively tokenize a rich message sample."""
    rich = [
        {"role": "user", "blocks": [{"type": "text", "text": "Solve 2+2."}]},
        {
            "role": "assistant",
            "blocks": [
                {"type": "thinking", "text": "Add the numbers."},
                {"type": "text", "text": "4"},
            ],
        },
    ]
    raw = json.dumps({"system": "Be helpful.", "messages": rich})
    decode_sample(raw)
    hf_messages, weights = normalize_to_hf_messages(rich, system="Be helpful.")
    restored = to_ir_messages(hf_messages[1:])
    assert [block["type"] for block in restored[0]["blocks"]] == ["thinking", "text"]
    print(f"HF messages={len(hf_messages)}, weights={weights}, restored={len(restored)}")
    tokenize_sample(json.loads(raw), tokenizer=tokenizer, family="qwen3")


def train(**paths: str) -> TrainResult:
    """Start CPT from the matching Qwen3-8B weights."""
    from titaninfra import OfflineTrainer

    model, train_config, streams = build_config(**paths)
    return OfflineTrainer(
        model=model,
        train=train_config,
        streams=streams,
        hf_ckpt_path=train_config.tokenizer_path,
        task_name="api-tour-cpt",
    ).run()


def convert_checkpoints() -> None:
    """Convert DCP to HF, or import HF weights into DCP."""
    to_hf(
        dcp_path="/outputs/api-tour-cpt/checkpoints/step-1000",
        output_path="/exports/qwen3-8b",
        model_name="qwen3/8B",
        hf_assets_path="/models/Qwen3-8B",
    )
    from_hf(
        hf_path="/models/Qwen3-8B",
        output_path="/outputs/qwen3-8b-dcp",
        model_name="qwen3/8B",
    )


def assets_and_diagnostics() -> None:
    """Download assets, inspect checkpoints, and compare training losses."""
    model_dir = download_hf_assets("Qwen/Qwen3-8B", asset_types="tokenizer")
    diagnose_hf_checkpoint(model_dir, model_name="Qwen3-8B", verbose=True)
    compare_losses(["/outputs/run-a", "/outputs/run-b"], show=False)


def main(**paths: str) -> None:
    """Demonstrate side-effect-free configuration and utility construction."""
    models = build_model_configs()
    model, train_config, streams = build_config(**paths)
    template = get_template("qwen3")
    register_template(template)
    health = MoEHealthPlugin(model_parts=[])
    bias_schedule = MoEBiasSchedule(calibration_steps=100)
    print(f"models={list(models)}, stage=cpt, steps={train_config.steps}")
    print(f"text={streams[0].local}, messages={streams[1].local}")
    print(f"model_dir={train_config.tokenizer_path}, output={train_config.dump_folder}")
    print(f"streams={len(streams)}, templates={list_templates()[:3]}")
    print(f"MoE available={health.has_moe}, calibration={bias_schedule.calibration_steps}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS, allow_abbrev=False)
    parser.add_argument("--text", help="Raw text file or complete RecordV1 bundle (70%% of packed rows)")
    parser.add_argument("--messages", help="Raw messages file or complete RecordV1 bundle (30%% of packed rows)")
    parser.add_argument("--model-dir", help="Local Qwen3-8B weights and tokenizer")
    parser.add_argument("--output", help="Training output directory prefix")
    parser.add_argument("--train", action="store_true", help="Start CPT instead of previewing the recipe")
    args = vars(parser.parse_args())
    if args.pop("train", False):
        print(train(**args))
    else:
        main(**args)
