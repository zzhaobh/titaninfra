# API 参考

[English](../en/api.md) · [README](../../README.zh-CN.md) · [配置参考](config.md) · [按任务查找公共 API](public-api.md)

本例用四张 GPU 对 [Kimi-VL-A3B（16B MoE）](kimi-vl-5d.md) 做继续预训练（CPT）。把从导入到 `OfflineTrainer.run()` 的前五段 Python 依次放入 `train_api.py`。按[训练教程](training.md)准备两个输入文件和可信的完整本地模型快照。启动前单独执行下文的资产与消息检查。RL、转换和检查示例都在训练脚本之外运行。

## 训练脚本的导入

六个配置类型统一从 `titaninfra.config` 导入。训练器和结果类型从 `titaninfra` 导入。其他入口见[按任务查找公共 API](public-api.md)。

```python
from titaninfra import TrainResult
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig
```

## ModelConfig

`name` 选择模型注册项，`hf` 指向包含初始权重和 Moonshot 原生分词器的目录。数据流的编码器另有标识 `kimi_vl`。换模型时要一起核对快照与编码器。

### 必填算法字段

```python
hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Four ranks share one shard group. EP uses the same ranks.
    dp_shard=4,
    dp_replicate=1,
    tp=1,
    pp=1,
    cp=1,
    ep=4,
    ep_backend="standard",
    # Use BF16 for mixed-precision compute.
    dtype="bf16",
    # Keep the master weights updated by AdamW in FP32.
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    # Recompute selected activations to reduce peak memory.
    ac_mode="selective",
    compile=False,
)
```

`dtype` 控制计算精度，`param_dtype` 用 FP32 保留细小的优化器更新。`flex` 配合 `block_causal` 隔离同一打包行内的不同文档。选择性重算用额外计算换取显存。`compile=False` 时，Kimi-VL 沿用[默认局部编译设置](config.md#激活与编译区域)。FlexAttention 仍会单独编译。

五个维度要一起看。DP = `dp_shard × dp_replicate`，进程总数为 DP × TP × CP × PP = 4。EP 在这四个 rank 上切分专家。调整 DP 时，对照[支持的布局](kimi-vl-5d.md)核对 EP 整除关系、启动进程数和梯度累积次数。

## TrainConfig

### 必填字段

用 `train.optimizer.lr` 设置 AdamW 基础学习率，用 `train.max_grad_norm` 设置全局梯度裁剪。在 `train.scheduler` 中显式选择 `warmup_steps` 或 `warmup_ratio`，这里固定预热 100 步。下文按 `proportion` 混合数据，必须指定 `steps`。

```python
train = TrainConfig(
    grain_budget_policy="cumulative",
    tokenizer_path=hf,
    # Accumulate whole rows toward a global input-token target.
    local_batch_size=1,
    global_batch_size=8,
    # Check memory and packed sample lengths when changing this width.
    seq_len=4_096,
    steps=1_000,
    optimizer=AdamWConfig(
        # Store AdamW first and second moments in FP32.
        state_dtype="fp32",
        lr=3e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    ),
    scheduler=CosineSchedulerConfig(
        # Shorten warmup as well when reducing steps for a trial.
        warmup_steps=100,
        min_lr_ratio=0.1,
    ),
    max_grad_norm=1.0,
    seed=42,
    shuffle=False,
    shuffle_seed=42,
    log_interval=10,
    # Use a fresh directory for new data or a different schedule.
    dump_folder="/outputs/kimi-api-cpt",
    ckpt_subdir="checkpoints",
    ckpt_interval=500,
    keep_latest_k=3,
    # Keep optimizer and data loader state for full resume.
    last_save_model_only=False,
)
```

每次更新的目标是 `8 × 4,096 = 32,768` 个非填充输入 token。Grain 按完整行对齐累计进度。每步实际行数、微批数和有效监督量都可能变化。缩短试跑时请同时核对预热、保存间隔和保留份数。新实验换 `dump_folder`，以免从旧检查点自动恢复。

省略 `TrainConfig.data_loading` 即使用 Grain。已有的 `"streaming"` 配方使用同一路径。Grain 启动时根据可用 CPU 和内存自动分配加载进程。训练前请核对[模型与预算要求](training.md#grain-dcp)并验证这组 Kimi-VL AdamW 配置。
[RL](rl.md) 须省略 `train.data_loading`，直接接收 rollout 批次。
用 `environment.dataset` 和 `dataset_kwargs` 选择提示词来源。

## StreamConfig

`/data/raw/pretrain.jsonl` 每行的 `text` 存一个字符串。`add_bos_eos=True` 时加载器添加文档边界，源数据自带标记时要检查是否重复。

```json
{"text":"The Moon reflects sunlight."}
```

在 `/data/raw/sft.parquet` 中存储嵌套的 `messages` 列。下面用 JSON 展示一行。原生编码器添加角色标记并构造助手标签。本例只用纯文本块，去掉思考、工具和媒体块。两个文件都要有足够的记录形成打包输入。

```json
{"messages":[
  {"role":"user","blocks":[{"type":"text","text":"Why does the Moon shine?"}]},
  {"role":"assistant","blocks":[{"type":"text","text":"It reflects sunlight."}]}
]}
```

```python
# If you lower seq_len, recheck that complete conversations still fit.
streams = [
    StreamConfig(
        local="/data/raw/pretrain.jsonl",
        stream_id="text",
        data_type="text",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        proportion=0.7,
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        local="/data/raw/sft.parquet",
        stream_id="messages",
        data_type="messages",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        proportion=0.3,
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
    ),
]
```

同一任务的各条流使用同一种混合方式。新开训练时，两路非填充输入位置的目标比例为 70/30。屏蔽提示词后，监督占比可能不同。使用[有限配额](data.md#混合与调度)时，用 `choose` 或 `repeat` 并省略 `steps`。只保留一条流时设其比例为 1.0。需要过滤历史时在流上设置 `history_policy`，之后重新核对助手标签。

## PackStrategy

| 策略 | 如何选择 |
|---|---|
| `HARD_TRUNCATE` | 连续文本切成窗口。消息流拒绝此策略。 |
| `SENTENCE_BOUNDARY` | 文本优先沿句子边界切分。 |
| `FULL_SAMPLE` | 打包完整对话，编码后超过 `seq_len + 1` 个 token 的对话整条丢弃。 |
| `NO_PACK` | 每行一个样本。SFT 采用相同的长度上限，超长对话整条丢弃。 |

## OfflineTrainer 与 TrainResult

```python
if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    trainer = OfflineTrainer(
        model=model,
        train=train,
        streams=streams,
        hf_ckpt_path=hf,  # Initialize weights from the matching snapshot.
    )
    result: TrainResult = trainer.run()
    print(result.stage, result.steps, result.model_name, result.ckpt_dir)
```

```bash
torchrun --standalone --nproc-per-node=4 train_api.py
```

构造 `OfflineTrainer(...)` 时只记录请求。调用 [`trainer.run()`](../../titaninfra/engine/train_step.py) 才启动训练，并在结束后返回 `TrainResult`。每个实例只能启动一次，再次训练时请新建实例。

临时兼容函数 [`Trainer(...)`](../../titaninfra/trainer.py) 仍会立即执行。迁移旧脚本时，请把整个调用换成 `OfflineTrainer(...).run()`。

纯文本对应 `pretrain`，纯消息对应 `sft`，混合对应 `cpt`。传入非空 `task_name` 会覆盖 `train.task_name` 并改变输出路径。`steps` 表示计划总步数。关闭保存时 `ckpt_dir` 可以为 `None`。导出前请确认目标步目录已完整写入。

## RL API

从 `titaninfra` 导入控制器，从 `titaninfra.rl` 导入结果类型。已有的 `from titaninfra.rl import RLTrainer` 仍然有效。

```python
from titaninfra import RLTrainer
from titaninfra.config import CriticConfig, DAPOConfig, GRPOConfig, PPOConfig, RLConfig
from titaninfra.rl import RLResult
```

`RLConfig` 内嵌上文所述的同一份 `ModelConfig` 与 `TrainConfig`，外加冻结的
算法（`GRPOConfig`（可选 `normalize_advantage=False`）、`DAPOConfig(name="dapo")`
Clip-Higher、critic-free `PPOConfig`，或带共享 value head 与 token
级 GAE 的 actor-critic `PPOConfig(advantage_estimator="gae",
critic=CriticConfig(...))`）、环境（单轮函数环境、同步 GRPO 下可选
`CompactionConfig` / `PartialRolloutConfig` 的有界 N 轮消息环境、RLGym、IF gym、
CPU 环境 actor 或使用专用 GPU 的仿真器适配器）、rubric（函数或组合）、
GRPO/DAPO 与 critic-free PPO 可选解耦 `tis=TISConfig(...)`（支持成对 IcePop
`mask_low` / `mask_high` 双侧掩码）、
调度（`SyncConfig`、带 age-0 DCP-save / age-1 lookahead 重叠的
`PipelinedConfig`，或带 `wait`/`drop`/`correct` 的 `AsyncConfig` 有界 FIFO 异步）、
rollout 预算、[GPU 分配](rl-settings.md#5-资源)
（`ColocatedGPUConfig` 或 `DisjointGPUConfig`）、
vLLM 服务（`RLGeneratorConfig`）、权重传输
（`nccl` 全量 BF16 或 `sparse_nccl` 分片本地 BF16 delta）与稳定性门等 section。`RLTrainer(config, hf_ckpt_path=...)` 在构造时只记录请求。
`run()` 执行配置的调度并返回 `RLResult`（`stage`、`ckpt_dir`、`steps`、
`model_name`、`run_dir`、`manifest_path`、`final_policy_version`）。

启动前，将 `normalize_legacy_placement(config.resources)` 和 `ClusterConfig` 实例
传给 [`resolve_placement`](config.md#检查-rl-的-gpu-归属)，即可查看各角色的 GPU 归属。
返回值的 `resolved.idle` 列出未分配的卡位。

在同步 GRPO 中，把从 `titaninfra.config` 导入的
[`VectorEnvironmentConfig`](rl-settings.md#vectorenvironmentconfig) 传给 `RLConfig.environment`，
即可将仿真请求组批。用 `DisjointGPUConfig.environment_gpus` 为每个 actor 分配一张专用卡。
`workers` 只用于配置 `ActorEnvironmentConfig` 的 CPU 进程数。

`EvaluationConfig.seed` 默认为 `None`（非配对采样），也可显式传入非负整数（严格类型）。
此时须设置 `generator.seed`，各策略版本对同一提示、同组样本索引和轮次共享随机数。

需要恢复 RL 训练时，保留 `train.ckpt_interval >= 1` 和 `train.async_checkpoint="disabled"`。恢复需要完整 DCP 与配套的 sidecar。`logging.save_weights=False` 的纯日志运行不产生这对文件。复用监督训练配方前，请按 [RL 指南](rl.md)核对算法、模型布局和 rollout 参数。

## Checkpoint 转换

在主机内存足以容纳完整模型和转换缓冲区的机器上单进程执行导出。选择包含 `.metadata` 和配套 `.distcp` 文件的完整步目录。改变训练步数时，一起调整来源步和导出目录。两个转换函数都要使用与输入分离的新目录或空目录，目标不能是符号链接。

```python
from titaninfra import to_hf

exported = to_hf(
    dcp_path="/outputs/kimi-api-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-api-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    # Match the original architecture, configuration and HF weight index.
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",
    # Fallback target when the adapter lacks a complete shard mapping.
    max_shard_size="5GB",
)
print(exported)
```

完整的原始分片映射优先。回退分片时，单个大张量仍可能超过目标大小。部分参数和缓冲区保留原生精度。请保留原始快照。标准导出只复制部分配置和分词器文件，未包含 `tiktoken.model`、`tokenization_moonshot.py` 和自定义模型代码。分词器加载路径仍指向原目录。迁移权重前，核对推理环境依赖的自定义代码。

用未量化的 HF 快照初始化新任务时，可单独执行以下导入。它只写入模型权重 DCP。需要恢复优化器、训练计划和数据游标时，请使用原始完整训练 DCP。

```python
from titaninfra import from_hf

seed = from_hf(
    hf_path="/models/Kimi-VL-A3B-Thinking",
    output_path="/exports/kimi-api-seed-dcp",
    model_name="kimi_k2_7/Kimi-VL-A3B",
)
print(seed)
```

## 资产与诊断工具

**先检查本地快照。** `diagnose_hf_checkpoint` 检查通用 HF 布局。`model_name` 只用于显示详细报告。另行核对 Moonshot 文件和索引中列出的每个分片。文件存在仍不能证明张量形状、内容完整性和分词器兼容性。

```python
import json
from pathlib import Path
from titaninfra import diagnose_hf_checkpoint

root = Path("/models/Kimi-VL-A3B-Thinking")
report = diagnose_hf_checkpoint(
    hf_path=str(root),
    model_name="kimi_k2_7/Kimi-VL-A3B",
    verbose=True,
)
if not report.all_pass:
    raise RuntimeError((report.missing_files, report.issues))

required = {"config.json", "tokenizer_config.json", "tiktoken.model", "tokenization_moonshot.py"}
index = root / "model.safetensors.index.json"
if index.is_file():
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not weight_map:
        raise ValueError("Empty weight index")
    required.update(weight_map.values())
else:
    required.add("model.safetensors")
missing = sorted(name for name in required if not (root / name).is_file())
if missing:
    raise FileNotFoundError(missing)
```

**可选的在线资产下载。** 另建目录查看分词器与配置文件。默认分词器匹配规则会漏掉下面两个 Moonshot 文件。此函数没有指定版本的参数，缺文件时也可能返回目录。使用前先审查代码并确认与权重版本一致。下列选择不下载权重。

```python
from titaninfra import download_hf_assets

assets = download_hf_assets(
    repo_id="moonshotai/Kimi-VL-A3B-Thinking",
    local_dir="/scratch/tokenizers",  # The helper appends the repository basename.
    asset_types=["tokenizer", "config"],
    additional_patterns=["tiktoken.model", "tokenization_moonshot.py"],
)
print(assets)
```

**比较损失曲线。** 为每次运行提供一个目录，其中放置含 TensorBoard 事件的 `tb/` 子目录，或一份含 `step` 和 `loss` 列的 CSV。读取器优先检查 `tb/`，回退时只取首份 CSV。它不会遍历嵌套的重启目录，也不读取 `metrics.jsonl` 或 Trackio。两次运行应使用相同步数横轴和损失定义。

```python
from titaninfra import compare_losses

curves = compare_losses(
    log_dirs=["/reports/base", "/reports/trial"],
    labels=["base", "trial"],  # Keep the same order as log_dirs.
    metric="loss",
    show=False,
)
for label, curve in curves.items():
    if not curve["steps"]:
        raise ValueError(f"No loss samples for {label}")
    print(label, curve["steps"][-1], curve["values"][-1])
```

## 模板与监控

`list_templates`、`get_template` 和 `register_template` 操作提示模板注册表。Kimi-VL 使用下文的原生 `kimi_vl` 编码器。`MoEHealthPlugin` 监控专家利用率。`MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` 默认关闭校准阶段，也不指定冻结步。偏置调度会改变路由，比较监控开销时请保持一致。

## Grain CLI and RecordV1 API

无需启动训练即可检查和转换本地记录。CLI 接收 JSONL、Parquet、Lance 和 [RecordV1 包](data.md#recordv1)。在已有父目录下选择新目标。`read` 从零开始按范围预览，`write` 与 `convert` 导出整个输入。对比有序内容和身份时须沿用原始流 ID。

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli read /data/raw/pretrain.jsonl --start 0 --count 1 --preview-chars 80
python -m titaninfra.data.grain_cli write /data/raw/pretrain.jsonl "$out/text.parquet" --dst-format parquet --stream-id text
python -m titaninfra.data.grain_cli convert /data/raw/sft.parquet "$out/messages.jsonl" --dst-format jsonl --stream-id messages
python -m titaninfra.data.grain_cli inspect "$out/messages.jsonl" --stats --baseline /data/raw/sft.parquet --baseline-stream-id messages
```

`inspect --stats` 统计原始记录。文本统计要求本地分词器同时提供 BOS 和 EOS ID。缺少任一个时，将文本流设为 `add_bos_eos=False`，同时只给文本统计命令添加 `--no-bos-eos`。要测量实际 token 长度，请安装 `tiktoken`，使用可信本地资产执行原生编码。`--seq-len` 与 `--sft-mask-mode` 应和训练中的消息流一致。这些数据检查不代表模型已支持 Grain 训练。

```bash
# Text uses BOS/EOS here. Add --no-bos-eos if the text stream disables them.
python -m titaninfra.data.grain_token_stats /data/raw/pretrain.jsonl \
  --stream-id text --data-type text --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code \
  --seq-len 4096

# Messages use the native role markers and supervision policy.
python -m titaninfra.data.grain_token_stats /data/raw/sft.parquet \
  --stream-id messages --data-type messages --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code \
  --seq-len 4096 --sft-mask-mode auto
```

先核对 `accepted`、`excluded`、`pending` 和 `reasons`。对一条通过检查且不含特殊标记的普通文本，分别用默认设置和 `--no-bos-eos` 计数，配套的 Kimi 分词器启用标记后恰好多两个 token。示例对话应满足 `0 < valid_labels < encoded_tokens`。这些都是打包和移位前的文档统计，训练分母应从最终批次的标签计算。

也可以直接调用 Python API。`name` 与 `tokenization` 是可选元数据，标签无法锁定分词器版本。使用数据包时，`local` 指向含清单的完整目录。省略 `stream_id` 和 `split` 即可沿用清单中的值。

```python
from pathlib import Path
from tempfile import mkdtemp
from titaninfra.data.grain_records import read, write, convert, inspect

out = Path(mkdtemp())
text = read("/data/raw/pretrain.jsonl", stream_id="text")
write(text, out / "text.parquet", format="parquet")
source = "/data/raw/sft.parquet"
rows = read(source, stream_id="messages")
convert(
    source, out / "messages.jsonl",
    dst_format="jsonl",
    stream_id="messages",  # Match the baseline identity.
    name="chat",
    tokenization={"name": "kimi_vl"},
)
report = inspect(out / "messages.jsonl", baseline=rows, stats=True)
assert report.same_content and report.same_identity
print(out)
```

## Message 格式转换 API

按顺序运行以下三段 Python。前两段转换消息结构，最后一段检查原生 token 序列和训练标签。各家族支持的块类型见[消息规范](message-system.md)，数据结构见[数据指南](data.md#message-系统-schema)。

### `normalize_to_hf_messages`

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

rich_messages = [
    {"role": "user", "blocks": [{"type": "text", "text": "Why does the Moon shine?"}]},
    {
        "role": "assistant",
        "blocks": [{"type": "text", "text": "It reflects sunlight."}],
        "weight": 1.0,  # Supervise the answer. Use 0.0 to mask an earlier reply.
    },
]
hf_messages, weights = normalize_to_hf_messages(
    messages=rich_messages,
    system="You are a helpful assistant.",  # Omit if a system turn is already present.
)
assert weights == [0.0, 0.0, 1.0]
print(hf_messages)
```

系统提示成为第一条消息。请将返回的权重与 HF `content` 一起保存。它们与消息一一对应，编码时仍要重新应用。

### `to_ir_messages`

```python
from titaninfra.data.sft.message_converter import to_ir_messages

messages = to_ir_messages(hf_messages, family="kimi_vl")
for message, weight in zip(messages, weights, strict=True):
    message["weight"] = weight
sample = {"messages": messages}
```

`to_ir_messages` 重新构造 `blocks`。本例使用二值监督。`auto` 把助手的正权重归为 1，并保留显式零权重。移位后，普通交叉熵忽略标为 `-100` 的位置。

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft_utils import load_tokenizer

decode_sample(json.dumps(sample))  # Validate the schema. The encoder takes the original dict.
tokenizer = load_tokenizer(
    "/models/Kimi-VL-A3B-Thinking",
    trust_remote_code=True,  # Review tokenization_moonshot.py before loading.
    local_files_only=True,
)
encoded = tokenize_sample(
    sample, tokenizer,
    family="kimi_vl",
    sft_mask_mode="auto",  # Match the CPT message stream.
)
# Inspect the untruncated length before packing and shifting.
seq_len = 4096
n = len(encoded.input_ids)
assert n == len(encoded.labels) == len(encoded.positions)
assert n <= seq_len + 1
valid = [i for i, label in enumerate(encoded.labels) if label != -100]
assert valid and len(valid) < n
assert encoded.loss_weights is None  # Binary supervision is represented by the labels.
print(n, len(valid), encoded.positions[:5])
```

`-100` 表示忽略的标签。长度检查失败时，缩短对话或调高 `seq_len`，再核对显存和 token 预算。若所有标签都被忽略，先检查助手文本和权重再打包。

**可选的独立编码检查。** 复用上文的分词器和样本，在副本上观察 `manual` 如何编码分数权重，原训练样本保持二值。编码或 token 统计成功仅能验证数据处理。

```python
from copy import deepcopy

probe = deepcopy(sample)
probe["messages"][-1]["weight"] = 0.5
weighted = tokenize_sample(probe, tokenizer, family="kimi_vl", sft_mask_mode="manual")
assert weighted.input_ids == encoded.input_ids
assert weighted.labels == encoded.labels
assert weighted.loss_weights is not None
assert any(weighted.loss_weights[i] == 0.5 for i in valid)
```
