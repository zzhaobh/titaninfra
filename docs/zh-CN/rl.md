# 原生 RL（GRPO 与 PPO）

[English](../en/rl.md) · [README](../../README.zh-CN.md) · [API 参考](api.md) · [训练指南](training.md) · [RL 参数指南](rl-settings.md)

预训练、SFT 和 CPT 使用 `Trainer`。需要让策略在线生成回答、根据奖励学习时，使用 `RLTrainer`。两条路径共用 `ModelConfig` 和 `TrainConfig`，RL 类型从 `titaninfra.rl` 导入。

## 跟踪一次 Kimi-VL 采样

从 16B Kimi-VL MoE 的[完整 GRPO 示例](../../README.zh-CN.md#grpo)开始。下面摘出 `RLConfig` 中的三部分，说明从哪里取题、谁生成回答，以及如何利用同一题的多份回答。

```python
from titaninfra.rl import FunctionEnvConfig, FunctionRubricConfig, GRPOConfig, ExpertReplayConfig

environment = FunctionEnvConfig(
    dataset="titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config",  # Import the trusted task builder.
    dataset_kwargs={
        "split": "train",  # Keep evaluation questions separate.
        "seed": 0,  # Fix the subset independently of the generator seed.
        "max_samples": 4,  # Increase this for more draws, including empty draws.
        "max_prompt_chars": 4096,  # Filter source text before tokenization.
    },
    dataset_mode="stream",  # Consume the next question on each draw.
    rollout_fn="examples.rl.math_env:rollout",  # Calls ctx.generate(sample.messages).
    max_turns=1,  # Function environments allow one turn.
    timeout_seconds=None,  # The rollout token budget still limits generation.
)
rubric = FunctionRubricConfig(fn="examples.rl.math_env:reward")  # Score the sampled answer.
algorithm = GRPOConfig(
    num_prompts_per_step=1,  # Number of questions per draw.
    group_size=2,  # Sample two replies per question. Set train.global_batch_size to 1 × 2.
    clip_epsilon=0.2, kl_coef=0.0,  # Use the supported zero-KL objective.
    normalize_advantage=True, advantage_epsilon=1e-6,  # Normalize within each group.
    loss_reduction="token_mean",  # Average over eligible action tokens.
    expert_replay=ExpertReplayConfig(enabled=True),  # Preserve the sampled MoE routes.
)
```

1. **读取一道题。** [数据集构造器](../../titaninfra/rl/datasets/gsm8k.py)使用固定种子，从指定版本的 GSM8K 训练集抽取子集。每条 `Sample` 包含消息、唯一 ID 和参考答案等元数据。
2. **生成两份回答。** [采样函数](../../examples/rl/math_env.py)为同一题调用两次 vLLM。每份回答都携带实际采样的 token ID、行为策略的对数概率和策略版本。参考答案留在元数据中供评分使用。
3. **组成训练批次。** 评分函数给每份回答打分，GRPO 在同题组内比较有效奖励。两份完整回答按对错计分，一对一错才有学习信号。如果两份得分相同，本次抽取为空步，数据游标前进，优化器不更新。训练器打包通过筛选的轨迹，屏蔽提示词位置的损失。

RL 配方中省略 `train.data_backend`。`RLConfig` 会在内部统一处理共享训练配置。[控制器](../../titaninfra/rl/trainer.py)通过 `environment.dataset` 指定的可信 `模块:属性` 路径找到任务构造器，构造迭代器时传入 `dataset_kwargs`。例如，`/data/math.jsonl` 应传给读取器的路径参数。

默认的 `"stream"` 模式按顺序消费题目，恢复时跳过已保存游标之前的样本。剩余题目不足以凑齐一次抽取时会报错。`"fixed_batch"` 模式重复使用开头的 `num_prompts_per_step` 道不同题目，每次用当前可用的策略重新生成回答。修改每次题数或每题采样数后，将 `train.global_batch_size` 更新为二者的乘积，并检查采样并发上限。

## RecordV1 RL

这个任务读取器使用 Grain 的文件读取组件。安装相应依赖后，先在 CPU 上检查一条记录。将示例的 `dataset` 和 `dataset_kwargs` 传给上面的 `FunctionEnvConfig`，保留数学评分函数。训练时把临时路径换成持久的本地 JSONL、Parquet、Lance 或完整 [RecordV1](data.md#recordv1) 目录。配方负责选择 `math_reward`，行内 `reward_type` 只支持 `math`（可省略）。原字段作为元数据传递，十进制 `ground_truth` 提供 `expected` 和 `answer`。也可用以 user 结尾的纯文本 `messages`（每项仅含 `role`、`content`）替代 `prompt`。

按原顺序最多读必填的 `max_samples` 条，默认每批 32 条、256 MiB（`batch_size`、`max_bytes`），打开时仍校验源快照。`sample_id`、`task_id` 或 `id` 须一致且唯一；缺失时用来源身份和序号。重复 ID 在读取时失败。确保任务数足够组成完整批次，`fixed_batch` 重用首批。控制器管理策略版本和提交。

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from titaninfra.rl.datasets.records import tasks
from titaninfra.rl.rubrics.math import math_reward

with TemporaryDirectory() as tmp:
    # This one-row source exists only during the local check.
    path = Path(tmp) / "math.jsonl"
    # Keep the reference in metadata so the model sees only the question.
    row = dict(id="q1", prompt="1+1?", ground_truth="2", reward_type="math")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    # The controller imports this function and passes the reader arguments below.
    dataset = "titaninfra.rl.datasets.records:tasks"
    dataset_kwargs = dict(path=str(path), max_samples=1)
    # Score a known answer without starting a model.
    sample = next(tasks(**dataset_kwargs))
    assert sample.sample_id == "q1" and math_reward(sample, "2").reward == 1
```

读取转换后的任务时，将 `path` 指向完整包目录，读者才能按清单解码各行，并在目录改名后保留自动生成的 ID。`dataset_kwargs` 中省略 `stream_id` 和 `split` 时，两者从清单继承；显式传入的值必须与清单一致。

## 快速开始

从仓库根目录运行[完整的 Kimi-VL GRPO](../../README.zh-CN.md#grpo) 或 [PPO](../../README.zh-CN.md#ppo)。先准备可信的本地 HF 模型及分词器、题目数据和独立输出目录，让所有 worker 能导入 `examples.rl`。用 `python` 启动一个控制进程，Monarch 按 `resources` 分配训练卡和推理卡。GRPO 示例用 2 张卡训练、1 张卡生成，PPO 示例用 2 张卡训练、2 张卡生成。卡号和并行度见[五维并行教程](kimi-vl-5d.md)。

| Recipe | 展示内容 |
|---|---|
| [examples/rl/inkling2_mini_grpo.py](../../examples/rl/inkling2_mini_grpo.py) | 默认的 RL 基础设施调试配方。8 张卡运行 OpenMath 同步 GRPO，覆盖循环 Transformer、MoE 和同卡休眠换权。 |
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | 单轮 GSM8K 训练集 GRPO，每题生成两份回答，使用严格原生一致性校验，默认不做预检。 |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | 更宽的单轮 GRPO：更大的 sibling 组与并发 rollout 组、chunked lm_head+loss、preflight 与周期冻结策略评估、可选诊断。 |
| [examples/rl/kimi_math16.py](../../examples/rl/kimi_math16.py) | 每个 prompt 十六个 sibling，两个单卡 vLLM 副本（四卡拓扑）。 |
| [examples/rl/kimi_qa.py](../../examples/rl/kimi_qa.py) | 单轮抽取式 QA：固定 revision 的 SQuAD train 样本，确定性 EM/F1 奖励。 |
| [examples/rl/kimi_tool_math.py](../../examples/rl/kimi_tool_math.py) | 有界两轮消息环境：严格 JSON calculator 工具、逐 sibling 的第二轮、每个 rollout 一条连续训练样本。 |
| [examples/rl/kimi_gsm8k_tool.py](../../examples/rl/kimi_gsm8k_tool.py) | 同样的两轮工具契约，数据为固定 revision 的 GSM8K calculator 标注任务。 |
| [examples/rl/kimi_search_qa.py](../../examples/rl/kimi_search_qa.py) | 两轮本地词法检索，数据为固定 revision 的 SQuAD 可回答样本，确定性 QA 奖励。 |
| [examples/rl/kimi_rl_gym.py](../../examples/rl/kimi_rl_gym.py) | 项目自有确定性任务 gym（arithmetic、local search、decimal arithmetic、leg counting、word sorting），一个类型化配置。 |
| [examples/rl/kimi_ppo.py](../../examples/rl/kimi_ppo.py) | critic-free PPO（`advantage_estimator="batch_mean"`）：只替换算法臂的 tool-math recipe。 |
| [examples/rl/kimi_if.py](../../examples/rl/kimi_if.py) | IF gym 上的指令遵循 PPO：单轮或三轮对话，逐轮累计约束计分。 |

构造 `RLConfig` 可以在 CPU 上检查参数。调用 `RLTrainer(config, hf_ckpt_path=hf).run()` 才会启动运行时。返回的 `RLResult.steps` 统计本次调用提交的优化器更新。检查 `manifest.json` 中每次抽取的计数、失败记录、策略版本和最近的持久检查点。仅记录日志时，`ckpt_dir` 为 `None`。

### 用 Kimi-VL 跑 Geometry3K

使用 [Geometry3K 配方](../../examples/rl/kimi_geometry3k.py)，将[固定版本数据](https://huggingface.co/datasets/hiyouga/geometry3k/tree/fd21e533e1e50d0662a2bf7b223e60511bd5f8b7/data)
放在本地，把包含 `data/*.parquet` 的根目录传给 `path`，并安装 `eval` 扩展中的 Math-Verify。
读取时会校验三个分片，对训练题去重，单独保留验证集。开发模式对一道题采样两次，
完整配方每步取四道题，每题采样四次，固定使用 300 道验证题评估。

运行 Kimi-VL 图像回归时，训练端和生成端统一加载同一份
[Kimi-VL-A3B-Instruct 权重](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/tree/398eede0903cd983a2bfa0cc634e9ac1d843f375)。
Thinking 版本可能在得出答案后反复验算，直到用完生成预算。遇到策略版本长时间不变，
先看停止原因，再检查同一题的完整回答是否有奖励差异。切换权重后请使用新的运行目录。

给 `make_kimi_geometry3k_config` 传入 `context_tokens=16384`，单轮图文输入展开后最多占
1,024 个 token，回答最多可用 15,360 个 token。省略该参数会保留原来的 8,192 上下文和
3,584 个回答 token 上限。多轮任务仍为上一轮回答预留输入空间。

只要任一轮以 `length` 结束，整条轨迹就会在组内排名、优势估计和损失计算前被排除，
诊断记录仍保留原始位置。剩余完整回答不足两条或奖励相同，GRPO 就跳过该组。
评分只看最终回答中最后一个完整的 `\boxed{...}`。长度预算覆盖整段生成，不强制补思考结束标记。

可选的 `rollout.repetition_detection` 接受 `min_pattern_size`、`max_pattern_size`、
`min_count` 和有限负数 `reward`。生成端只接收前三项。只有 vLLM 同时返回
`finish_reason="repetition"` 和 `stop_reason="repetition_detected"` 才会触发这项奖励。
省略整个配置即可关闭检测。请求超时、响应格式错误仍按执行故障处理。

打包后个别 DP 列可能全部是填充。开启 logprob 一致性校验后，每个非空列都要满足
配置的阈值，各列实际校验的 token 总数也要与打包后的损失分母一致，优化器才能更新。
全局有效 token 数为零时校验失败。

## 配置形状

[RL 参数指南](rl-settings.md)列出公开配置项、默认值和联动限制。CISPO、IcePop、DPPO 的比率裁剪和梯度差异见[目标函数对照](rl-settings.md#3-目标函数)。

`RLConfig` 组装训练、采样和评分设置。请检查构造后的字段，例如 `config.algorithm.expert_replay.enabled`，了解模型相关的默认值。

| Section | 作用 |
|---|---|
| `algorithm` | GRPO 比较同一题的回答，PPO 使用批内基线或共享价值头。根据目标配置组大小、裁剪、损失归约和可选的 TIS。 |
| `environment`（类型化 union） | `FunctionEnvConfig`（可信数据集/rollout 导入路径，单轮）、`MessageEnvironmentConfig`（有界 N 轮消息环境）、`RLGymEnvironmentConfig`（项目任务 gym）、`IFEnvironmentConfig`（指令遵循 gym）或 `ActorEnvironmentConfig`（消息环境运行在独立 CPU 环境 actor 上）。 |
| `rubric`（`FunctionRubricConfig` \| `CompositeRubricConfig`） | 可信奖励函数导入路径，或带加权逐 sibling 项与可选组评分器的组合 rubric。 |
| `rollout`（`RolloutConfig`） | 采样点、prompt/response token 预算、logprob 模式、种子。 |
| `resources`（`MonarchConfig`） | trainer/generator GPU 数、rollout worker 数、并发、设备 id、可选同卡部署。 |
| `generator`（`VLLMConfig`） | 原生 vLLM generate server：URL、采样镜像、服务上下文、prefix caching。 |
| `weights`（`VLLMWeightConfig`） | `"nccl"` 默认发送全量 BF16 权重，`"sparse_nccl"` 发送分片本地 BF16 增量。Inkling-2 Mini 的全量 NCCL 发布可设 `match_inkling2_hf_export_dtypes=true`，保留 HF 导出时指定的 FP32 参数和缓冲区。仅接受布尔值，默认 `false`。 |
| `schedule`（`SyncConfig` \| `PipelinedConfig` \| `AsyncConfig`） | 严格同步步、on-policy DCP-save 重叠（age 0）、有界 age-one lookahead，或带 `wait`/`drop`/`correct` 陈旧策略处理的有界 FIFO 异步 rollout。 |
| `stability`（`StabilityConfig`） | 一致性门模式与阈值（recipe 必须显式声明）。 |
| `prompt_filter`（`PromptFilterConfig`） | 可选的训练前筛题，默认关闭。推理和评分单独调度。 |
| `rollout_test` / `evaluation` | 可选冻结策略 preflight 与周期固定样本评估；默认为 `None`。 |
| `diagnostics`（[DiagnosticsConfig](config.md#diagnosticsconfig)） | 可选重产物；标量指标与样本身份始终记录。 |

各配置都满足 `num_prompts_per_step × group_size = train.global_batch_size`。`train.steps` 是跨运行的总更新目标，`RLResult.steps` 只统计本次调用实际提交的更新。

### 在首次 GRPO 更新前筛题

同步 GRPO 使用单轮函数或消息数据流、带种子的生成器和二值奖励函数时，可以将下面的 `prompt_filter` 传给 `RLConfig`，同时保持 `rollout_test` 关闭。示例按每步 4 题、每题 4 个回答、共 2 步设置。

沿用开头的 GSM8K 任务时，把 `dataset_kwargs["max_samples"]` 提高到至少 128，确保过滤后仍能提供 128 道候选题。将 `train.global_batch_size` 调到 4 × 4 = 16。筛题时每题采样 8 次，训练时重新采样 4 次。

```python
from titaninfra.rl import PromptFilterConfig, PromptFilterResourcesConfig

prompt_filter = PromptFilterConfig(
    enabled=True,  # Screen prompts before synchronous GRPO.
    sample_count=128,  # Cover at least steps × num_prompts_per_step candidates.
    prompts_per_batch=64,  # Screen this many questions together.
    samples_per_prompt=8,  # Use a multiple of the training group size.
    min_pass_rate=0.0,  # Exclude all-wrong prompts.
    max_pass_rate=1.0,  # Exclude all-correct prompts.
    min_valid_responses=2,  # Require enough valid replies to compare.
    max_truncation_rate=1.0,  # Allow any truncation rate subject to the valid count.
    seed=1729,  # Fix the screening seed.
    resources=PromptFilterResourcesConfig(  # Tune the screening replicas independently.
        gpu_memory_utilization=0.85,  # Reserve headroom for other GPU allocations.
        max_num_seqs=16,  # Cap simultaneous sequences per replica.
        max_num_batched_tokens=4096,  # Limit scheduled tokens per engine iteration.
    ),
)
```

冻结的 v0 用任务分配的全部 GPU 运行 vLLM，单个 rollout worker 共享请求池并调用评分函数。并发请求数默认等于卡数乘每卡序列数，并发题组数默认等于筛选批宽。可分别用 `prompt_filter.resources` 中的 `max_concurrent_rollouts` 和 `max_concurrent_rollout_groups` 限制。此阶段不启动训练、优化器或 PPO 价值头，启用 DSpark 时使用静态原厂草稿头。

筛题按整批执行，每题采样次数须为训练组大小的整数倍。去掉长度截断后，正确率须严格落在上下界之间。默认保留既有正确又有错误回答的题。评分失败、题量不足或资源释放失败都会阻止训练。训练按原题序重新生成。恢复时读取 checkpoint 中的筛选结果和游标，跳过筛题。用 `manifest.json` 的 `prompt_filter` 核对奖励分布和交接时间，计算有效更新成本时计入筛题耗时，验证集保持原样。

## 算法：GRPO、DAPO、critic-free PPO 与 actor-critic PPO

`GRPOConfig` 和 `PPOConfig` 单独构造时默认 `loss_reduction="sequence_mean"`，接入 `RLConfig` 要显式传入 `loss_reduction="token_mean"`。GRPO 要求 `group_size >= 2`、`kl_coef=0`，按题目分组计算优势。设置 `normalize_advantage=False`
时仅在组内做奖励中心化、不除以组标准差（Dr. GRPO 去标准化消融）。

`DAPOConfig(name="dapo", num_prompts_per_step=1, group_size=2, ratio_clip_low=0.20, ratio_clip_high=0.28)` 是
Clip-Higher 算法臂：复用 GRPO 的逐组优势与 token-mean 归约，底层调用上游
TorchTitan `DAPOLoss` 的非对称 PPO 裁剪区间
（`0 < ratio_clip_low <= ratio_clip_high < 1`），为正优势的低概率 token
留出更大的上行探索空间。它与 GRPO 一样支持 TIS（含双侧掩码）与 R3 组合。

`PPOConfig(..., advantage_estimator="batch_mean")` 是第二个类型化
算法臂，显式 **critic-free**：在整个 pre-DP 训练批上计算一个总体均值/标准差
基线（ddof=0，缩放 `max(std, advantage_epsilon)`），没有 value model、
GAE、value loss 或 KL 参考策略字段。不可训练组在估计前即被排除，基础设施
失败永远不会污染全局基线；组内零方差而全批有方差的批仍然可采纳。loss 与
GRPO 共用同一套上游 ratio + 对称 PPO clip；`PPOConfig` 允许
`group_size >= 1`。

`PPOConfig(..., advantage_estimator="gae", critic=CriticConfig(...))` 是
actor-critic 臂。一个小型共享主干 value head（在策略 loss 消费的同一
decoder hidden states 上做一个带 bias 的线性投影，零初始化）与策略一起
训练：no-grad value pre-pass 在完全相同的训练输入上计算行为价值，token
级 GAE 将其与 episode 奖励转为逐 token 优势/回报
（`CriticConfig.gae_gamma`/`gae_lambda`；归一化开关与 epsilon 仍在
`PPOConfig` 上），随后一次 backward + 一次 optimizer step 在同一个
combined grad-norm clip 下同时更新策略与 value head。value loss 是带掩码、
可选 clip 的 token-mean（`value_coef`、`value_clip_eps`），value head
永远不会发布到推理侧。该臂仅支持同步调度，且要求 TP=1、PP=CP=1、无
MTP；流水线调度、PP/CP/TP > 1 与 MTP 模型配置都是响亮的配置错误。奖励
方差不是准入门禁（token 级 GAE 自带信号），因此全局平坦奖励批也会提交
真实更新。`CriticConfig` 模型无关——不含模型名、层数或架构开关。

`GRPOConfig` 与 critic-free `PPOConfig` 均支持 `tis=TISConfig(...)`，用于在
行为策略 `b`（rollout 采样）与冻结旧策略 `o`（本次更新前的 trainer 权重）
之间做**解耦截断重要性采样（decoupled TIS）**。`@torch.no_grad()` 预前向复用
完全相同的 `ChunkedLossWrapper` `lm_head` + `compute_logprobs` 路径计算 `o`，
再用 `sg[min(exp(o - b), cap)]` 加权优势。默认 `replace_denominator=True` 会用
`o` 替换 PPO ratio 分母；`sequence_mask="geometric"` 或 `"upper_only"` 额外按
轨迹平均 `o - b` 是否落在 `[seq_low, seq_high]` 内过滤轨迹，并通过一次 DP
`SUM` all-reduce 重算全局 loss-token 分母（`sequence_mask="none"` 时零额外
collective）。行为 logprob 非有限的 token 始终同时排除在 loss 与分母之外。
TIS 可与 R3 expert replay 组合：冻结旧策略预前向通过共享的
`replay_microbatch` 上下文重放完全相同的捕获路由，使 `o` 与训练前向经过
相同的专家路径。成对设置 `mask_low` / `mask_high`（如 `mask_low=0.5`、
`mask_high=2.0`，IcePop 双侧掩码）会把未截断比值 `exp(o - b)` 落在
`[mask_low, mask_high]` 之外的 token 权重置零并移出 loss 分母（通过一次
DP `SUM` 重算分母，全局零存活 token 时响亮失败），并上报
`correction/tis_masked_fraction`；两者均为 `None`（默认）时保持仅截断行为。
actor-critic GAE、MTP、TP/PP/CP > 1 与约束训练解码在 TIS 下仍被拒绝；
policy age 超过 1 时必须搭配 `AsyncConfig(stale_policy="correct")`。

### Dr.GRPO 与 GSPO

[Dr.GRPO 配方](../../examples/rl/kimi_dr_grpo.py) 使用 `DrGRPOConfig`，组内奖励只做中心化，不除以标准差，并将 `token_normalizer` 固定为响应预算。`GSPOConfig` 按完整响应裁剪似然比的几何平均值（默认 `clip_epsilon=3e-4`、`loss_reduction="sequence_mean"`），要求 `pp=tp=cp=1`、`num_loss_chunks=1` 且关闭 MTP。两者均要求 `SyncConfig`、零 KL、关闭专家回放、TIS 和离策略修正。

## 环境：函数、消息、gym 与环境 actor

- **函数环境**（`FunctionEnvConfig`）：可信数据集与 rollout 导入路径产生
  单轮 completion，`max_turns` 必须为 `1`。
- **消息环境**（`MessageEnvironmentConfig`）：可信的逐 sibling 环境工厂
  驱动有界 N 轮循环。`max_turns` 是 `[1, 8]` 内的严格整数（默认 2；
  bool/float/字符串/越界值均为校验错误）。后续轮次通过 renderer 的 token
  桥接扩展同一条 rollout：一个 rollout 就是一条连续训练样本，每个
  assistant span 保留原始 token、行为 logprob 与 loss mask，环境/用户增量
  被 mask。已验证的公开 recipe 是固定的两轮 calculator/GSM8K/本地检索
  工具与 IF gym 的一/三轮固定对话；超出这些的任意多轮或工具 agent 工作流
  不在本 release 的验证支持范围内。可选
  `compaction=CompactionConfig(trigger_tokens=..., max_compactions=...)`
  会在渲染提示词超过 `trigger_tokens` 时按完整交互从最老开始裁剪，记录精确的
  `CompactionEvent` token 凭证，并以 `FULL_RENDER` 开启独立训练文档和新 segment，
  同时使用逐 segment 独立的 `cache_salt`，避免复用压缩前的旧前缀 KV。
  压缩目前要求同步 GRPO，且不支持 R3、TIS 或 MTP。
  `partial_rollout=PartialRolloutConfig(mixed_version_policy="reject")`（默认）
  会在打分或训练前拒绝任何已验证逐 token 权重版本区间跨越多个版本的轨迹；
  `"audit"` 仅记录各版本采样 token 计数，混版本批次仍不会进入优化器。
- **RLGym**（`RLGymEnvironmentConfig`）：项目自有确定性任务 gym，五个类型化
  任务配置（`arithmetic`、`search`、`decimal_arithmetic`、`leg_counting`、
  `word_sorting`）。任务由种子程序化生成——无外部注册表、下载或 LLM 评判。
  `gym.size` 必须等于 `algorithm.num_prompts_per_step`。这些不变量跟随固定
  gym dataset/factory 路径作用于每个环境臂（类型化、plain message 或
  actor），手写 payload 无法通过 union 回落绕过。
- **工具沙箱**（`titaninfra.rl.environments.SubprocessToolSandbox`）：把任意
  可 pickle 的工具函数或 `"module:attr"` 路径包装进逐调用 POSIX 子进程，
  提供墙钟超时、`RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_FSIZE`
  限制、超时/取消时进程组回收与幂等 `close()`。`ToolCallError` 仍映射为模型
  `ERROR_PARSE`；超时、资源超限、协议错误或工具内部崩溃抛
  `SandboxExecutionError`（基础设施失败，绝不变成模型负奖励）。它只隔离
  CPU/内存与进程生命周期，不隔离文件系统或网络访问。
- **LLM 裁判 rubric**（`titaninfra.rl.rubrics.llm_judge.LLMJudgeReward`）：
  通过任意 OpenAI 兼容 `/v1/chat/completions` 端点（`LLMJudgeConfig`）为开放
  QA 或 agent 回答评分，可作为加权项组合进 `ComposedRewardFn`。凭据仅从
  `api_key_env` 指定的环境变量读取，禁用 HTTP 重定向。超时、HTTP 错误、
  畸形裁决或越界分数抛 `LLMJudgeError`，绝不伪造零分奖励。
- **IF gym**（`IFEnvironmentConfig`）：确定性指令遵循任务，见下方专节。
- **环境 actor**（`ActorEnvironmentConfig`）：显式 opt-in
  （`workers >= 1`），把消息环境 session 调度到独立的 CPU actor mesh 而非
  内联在 rollout worker 中。环境生命周期、超时、取消与幂等 close 按 session
  管理；不占用 trainer GPU。默认仍是内联、零 env mesh。固定 RLGym 路径在
  actor 臂上被接纳，并受与类型化臂相同的根校验约束（canonical
  `dataset_kwargs`、`gym.size == algorithm.num_prompts_per_step`），gym 的
  `MessageEnv` 因此在环境 actor 后运行、每个 sibling 一个全新环境。与模型
  无关的构造方式（不含任何模型名称）：
  ```python
  from titaninfra.rl import ActorEnvironmentConfig
  from titaninfra.rl.gym import (
      RL_GYM_DATASET_PATH,
      RL_GYM_FACTORY_PATH,
      RLGymConfig,
  )

  gym = RLGymConfig(size=8)  # Match algorithm.num_prompts_per_step.
  environment = ActorEnvironmentConfig(
      dataset=RL_GYM_DATASET_PATH,  # Load the task prompts.
      factory=RL_GYM_FACTORY_PATH,  # Construct a stateful environment.
      dataset_mode="fixed_batch",  # Reuse prompts and resample replies.
      dataset_kwargs=gym.model_dump(mode="json"),  # Pass JSON-compatible settings.
      max_context_tokens=1024,  # Budget for the whole interaction.
      workers=2,  # Run two environment workers.
  )
  ```

  该组合已在真实 GPU 开发节点上验收（2026-12-06）：arithmetic（两回合计算器
  tool）+ word_sorting（单回合 direct）混合 gym 在两个 environment
  worker 上完成两次真实 update——每个 environment session 固定在同一
  worker PID，全部 32 个 session 完整 started/stepped/closed 且两个
  worker 的 teardown 均 remaining=0，generator lease 跨两个副本闭合，
  每个样本在两个 committed version 都带本族证据（tool 循环 / direct
  完成）。仅工程闭环，不声明收敛。

### 长程消息与恢复

[发票计算链](../../examples/rl/kimi_long_horizon_agent.py) 可选三级课程。共享[消息层](message-system.md)校验历史样式。Kimi-VL 支持裁剪与零损失 `system_prefix` 摘要。`compaction.policy.enabled=True` 启用当前策略生成摘要，`train_summary_tokens=True` 额外生成独立辅助文档。部分轨迹的 `mixed_version_policy="latest_only"` 要求末次响应含当前版本行为 token，并显式启用 PPO 裁剪或 TIS；旧 token 仅作上下文。

- 设置 `MessageEnvironmentConfig.factory="titaninfra.rl.environments.openenv_adapter:make_openenv"`，在 rollout worker 提供 `TITANINFRA_OPENENV_URL`。`OpenEnvMessageEnv` 将远程 reset/step/state 映射到消息会话。本地工具另由 `LocalToolEnv(max_parallel_tools=4)` 限制原生并行调用数，结果按调用顺序返回。
- `MessageEnvironmentConfig.turn_ledger` 默认 `None`。指定共享 SQLite 路径后，`TurnLedger` 恢复时核对检查点身份，复用已完成结果。续接已保存边界要求环境支持 `resume_turn`；中断的在途调用被排除，避免重复执行副作用。

### 单轮图文 VLM GRPO

[图像问答配方](../../examples/rl/kimi_vlm_grpo.py) 设置 `generator.image_inputs=True`（默认 `False`），仅用于 Kimi-VL 消息 GRPO，要求 `max_turns=1`、`cp=1`、关闭专家回放。用户 `ImageBlock` 在 vLLM 和训练侧按相同图像网格对齐。冻结视觉编码器和投影层后 GPU 两次更新通过，严格 native 一致性待验。

## 调度：同步、age-0 DCP-save 重叠、age-1 lookahead

- `SyncConfig`（默认）：1.2.0 的严格同步事务——每个已提交 optimizer
  update 都会让 rollout 静止、经 NCCL 发布权重、逐副本验证，并关闭一个 DCP
  checkpoint 屏障。
- `PipelinedConfig(max_policy_age=0, overlap="dcp_save")`：on-policy
  流水线。下一批的 rollout 只与上一 commit 的 DCP checkpoint 保存重叠；
  训练从不与保存重叠，也绝不会在未发布的策略下生成。
- `PipelinedConfig(max_policy_age=1, overlap="train")`：有界 age-one
  调度。一个提交中批次外加恰好一个 lookahead rollout 在当前训练窗口内
  运行；老化批次仅当算法臂显式声明
  `off_policy_correction="ppo_clip"` 时才被接纳——该声明表示已验证的
  PPO ratio/clip 会校正老化批次，绝不是新的 loss 项。逐 rollout 的 age 在
  消费时校验；过期、未来或混合版本的批次会大声失败。

- `AsyncConfig(window_size=..., max_policy_age=..., stale_policy=...)`：在
  trainer/generator 分离 GPU 上的有界 FIFO 异步调度，最适合 rollout 占主导的
  负载（长回答、慢外部环境或较大 batch）；当小 batch 且频繁保存 DCP 使存盘/校验
  占据单步主要耗时时，同步或 age-0 DCP-save 重叠可避免预取/TIS 开销与小批量老化
  漂移。老化 rollout 必须配合截断率监控与 rollout preflight，不能仅凭 token 级
  ESS 判断健康。多批 rollout 与当前
  optimizer step 重叠；进入继承的 pause/publish 换权事务前会排空所有在途
  生成，确保任何请求都不跨越换权。`wait` 采用预测式准入背压
  （`effective_window = min(window_size, max_policy_age + 1)`），`drop` 将超龄
  批次整批排除且不阻塞窗口，`correct` 仅在算法显式声明校正
  （`off_policy_correction` 或 `tis`）时接纳超龄批次。每次提交持久化
  `async_state` 快照（已提交 serial 与在途批次身份）；恢复时，被中断批次
  记入 manifest 并从持久化数据游标重新采样。拒绝同卡 sleep 与 PP > 1；
  不支持部分 rollout 与异步权重传输。

age-0 调度已对 GRPO 与 PPO 完成真机验证；age-1 调度仅对 PPO 完成真机验证
（GRPO age-1 仍只是离线契约）。`AsyncConfig` 当前具备 CPU 契约测试覆盖。
公开示例使用 `SyncConfig`；流水线与异步模式通过类型化 schedule 配置选择。

## Message、token 与 logprob 路径

RL 端到端以 message 为核心。Prompt 是丰富的 TitanInfra message；
`renderer` 记录原生家族模板（`kimi_vl`），与原生 SFT prompt 渲染契约共享。
Completion 的 token ID 与行为 logprob 保持原始生成值：训练样本桥接从不从
解码文本重建它们。多轮 rollout 中后续轮次经 renderer 的 EXTEND 动作桥接，
历史 assistant token 恰好出现一次，每轮携带一个 policy version。token 预算
在训练路径（`train.seq_len` 覆盖 `max_prompt_tokens +
max_response_tokens`）与服务路径（vLLM 服务上下文覆盖同一预算）上都被强制。

GRPO 使用 `top_p=1`、`top_k=0` 和有限的 `rollout.temperature`，范围为
[0.01, 2]，默认 0.5。生成器从 rollout 派生采样参数，显式冲突会在启动前报错。
vLLM 的行为 logprob 和训练端的打分都使用除以同一温度的 logits。
下限用于避免 vLLM 隐式提高温度。此路径不支持贪心或核采样。
系统保留逐 token 的来源。可选的 ULP 观察器报告两端的打分差异
（以 `ulp_reference_floor=1e-3` 为参考幅值下限，避免 `log p = 0` 附近
的 fp32 次正规数爆炸，并与 `abs_diff`、重要性比率尾部分位、k3 KL、Kish ESS
及几何掩码 shadow 比例一同报告）。loss 由训练侧 logits 在原始 token 上计算，行为 logprob、优势与
loss mask 逐 token 对齐。

## 运行时：Monarch、vLLM、NCCL 权重与 DCP 事务

运行时在同一 NCCL world 上有两侧：

- **Trainer 侧。** 模型在 FSDP + 专家并行下训练；支持的拓扑是 TP=PP=CP=1、
  EP=2（两 rank）或 EP=4（四 rank）。每个已提交 optimizer update 关闭一个
  同步事务：rollout 静止，trainer 经 NCCL 把更新后的权重发布到每个 vLLM
  副本（`weights.backend="nccl"`，bfloat16 传输），每个副本验证已发布版本，
  born-fresh probe 对服务中权重做探测后，新 policy version 下的行为 rollout
  才被接纳。使用 `weights.backend="sparse_nccl"` 时，首次发布（fresh 或
  resume）发送全量稀疏 seed 并将本地 BF16 分片快照写入 pinned CPU；稳态每步
  对本地分片做按位 diff（`int16` 视图），只把变化坐标与值 gather 到 rank 0，
  再经 vLLM `sparse_nccl` 引擎应用稀疏分块。
- **Generator 侧。** 每个 generator GPU 一个单卡 vLLM 副本，通过原生
  generate-server 接口提供 rollout。多轮 session 是粘性的：session 首个
  请求获取一个副本，后续轮次复用它。`resources.rollout_workers > 1` 时，
  确定性组路由把每个 rollout 组分配到一个 worker；worker 错误绝不故障转移。
  默认静态调度下 trainer 与 generator GPU 是不相交集合。
- **Checkpoint。** 每次更新在提交前都要发布权重、核对校验和并用新请求探测新版本。
  `train.ckpt_interval >= 1` 按策略版本计，与是否评估无关；`train.async_checkpoint` 必须为 `"disabled"`。
  开启写入后，版本为间隔的整数倍时、启用 `enable_first_step_checkpoint` 时的第 1 步，以及默认配置下的末次提交更新，
  均保存完整 DCP（模型、优化器、调度器、RNG 和联合状态镜像），再原子写入 `step-N/rl_state.json`。
  其余更新仅改变内存状态，不创建目录。空步只推进数据游标与步序号，当前版本已有持久屏障时才改写 sidecar。
  恢复时加载最近完整的 DCP 与 sidecar，恢复计数并在新 rollout 前重新发布权重，
  从持久化游标重放后续更新。不支持优化器从两 rank 到四 rank 的重分片。
- **配对评估。** `EvaluationConfig.seed` 默认为 `None`（非配对）。设为非负整数时，
  `generator.seed` 也必须非空。固定两者可让各版本按提示、同组样本索引和轮次共享随机数（CRN），
  便于复评同一检查点和配对比较。评估 manifest 记录 `seed`、`num_prompts`、
  `siblings_per_prompt` 和 `total_rollouts`（例如 16 × 4 = 64）。

## 指令遵循 gym（兼容 IFEval/MultiIF）

`titaninfra.rl.gym` 提供确定性的项目自有指令遵循任务，以及固定 revision
的公开 IFEval 与 Multi-IF 数据集适配器：

- **25 个可验证指令 ID。** 检查器注册表覆盖官方 IFEval 注册表的全部活跃
  ID（`keywords:*`、`language:*`、`length_constraints:*`、
  `detectable_content:*`、`detectable_format:*`、`combination:*`、
  `startend:*`、`change_case:*`、`punctuation:*`）。kwargs 严格校验；未知
  ID、畸形 kwargs、校验器异常与非有限奖励都会大声失败——绝不会变成对模型
  不利的奖励。`language:response_language` 检查使用轻量的 `langdetect`
  包并固定种子（安装 `data` extra 或 `langdetect>=0.1.9`）。
- **数据来源。** 项目自有的内置 fixture（单轮与三轮）随仓库发布。IFEval
  适配器固定 revision `966cd89545d6b6acfd7638bc708b98261ca58e84`
  （541 行，Apache-2.0）；Multi-IF 适配器固定 revision
  `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa`（4,501 行，
  **CC-BY-NC-2.0**）。外部行只校验、绝不静默过滤；train/held-out 划分按
  归一化内容摘要确定，绝不重叠。Multi-IF 数据**不随源码 vendored**——
  适配器在运行时下载固定 revision，其非商业许可约束你的使用。
- **逐轮累计计分。** 每个 assistant 轮次按该轮自身的累计约束列表评分；
  rollout 标量是已尝试加缺失轮次中满足的约束实例比例，逐轮通过率在
  breakdown 中单独报告。部分 rollout 中未尝试的轮次按失败计；基础设施
  失败永远不得奖励。
- **轮次预算。** `IFGymConfig.source` 选择对话形状：
  `builtin_single`/`ifeval` 为单轮，`builtin_multi`/`multi_if` 在有界消息
  环境下运行三轮对话。

## 支持矩阵

下表是 1.4.0 RL release 的支持范围，不构成对其他组合的许诺：

| 维度 | 本 release 支持 |
|---|---|
| 模型 | `kimi_k2_7/Kimi-VL-A3B`。当前开发分支另用 `inkling2_loop/Mini` 调试纯文本 GRPO，见下文 |
| 并行 | TP=PP=CP=1；FSDP 之上 EP=2 或 EP=4 |
| 拓扑 | 默认 trainer/generator GPU 静态分离；4 trainer + 4 generator 同卡为 **opt-in**（`resources.colocate_generators=True`） |
| 算法 | DAPO、CISPO、IcePop、DPPO、Dr.GRPO；GSPO；GRPO；critic-free PPO（`batch_mean`）；actor-critic PPO（`gae` + `CriticConfig`，共享 value head，token 级 GAE，仅同步）；GRPO 与 critic-free PPO 可选解耦 `tis=TISConfig(...)`（GRPO 同步 fresh + DCP resume 已真机验证） |
| 环境 | 单轮函数环境；有界 N 轮消息环境（`max_turns` 1–8），含固定两轮工具 recipe 与 IF gym 对话；RLGym；IF gym；可选 CPU 环境 actor；可选 `SubprocessToolSandbox`（仅进程/CPU/内存隔离） |
| Rubric | 确定性函数/组合/组评分 rubric；可选 `LLMJudgeReward` 接入 OpenAI 兼容 `/v1/chat/completions` 端点（CPU 契约覆盖） |
| 调度 | `SyncConfig`；`PipelinedConfig` age 0 `dcp_save`；age 1 `train` 需 `off_policy_correction="ppo_clip"`（PPO 已真机验证；GRPO age-1 仅为离线契约）；`AsyncConfig` 有界 FIFO 异步（`wait`/`drop`/`correct`；GRPO + `tis` 的 `correct` 在 `policy_age` 0–1、诚实空批次跳过与 DCP resume 上已真机验证，`wait`/`drop` 为 CPU 契约覆盖，拒绝同卡 sleep 与 PP>1） |
| 权重传输 | `nccl` 全量 BF16 单 gather 扇出（默认，已真机验证）；`sparse_nccl` 分片本地 BF16 delta 与多副本分块扇出（`pp=cp=1`，已真机验证） |
| 优化器 | AdamW，fp32 master 权重与 fp32 optimizer state |
| Loss | `kl_coef=0`，`loss_reduction="token_mean"` |
| 采样 | `top_p=1`、`top_k=0`、`0.01 ≤ temperature ≤ 2`（共享默认 0.5，generator 由 rollout 派生），`generator.structured_outputs` 仅限评估/客户端，RL 训练显式拒绝 |
| 一致性 | 仅 `stability.mode="strict_native"` |
| Checkpoint | `ckpt_interval >= 1`，`async_checkpoint="disabled"`，默认保存末次更新。恢复需要完整的 DCP 和 sidecar。 |

其余一切——prefill/decode（PD）分离、部分 rollout（partial rollout）、
换权与训练重叠、worker 或 generator 故障转移、跨节点路由、
固定 recipe 之外的任意多轮/工具 agent 工作流、其他模型与其他优化器——都在
本 release 的验证支持范围之外。不要从成功构造的配置推断支持。我们也不承诺
任何收敛速度或性能水平；公开 recipe 是用于检验契约的有界配置。

## Expert replay（实验性）

R3 将 vLLM 为每个 token 选中的专家交给训练端，训练前向复用这组路由。
单独创建 `ExpertReplayConfig()` 时 `enabled` 为 `False`。组装 `RLConfig` 时，
若未显式指定 `enabled`，`kimi_k2_7/Kimi-VL-A3B` 和 `inkling2_loop/Mini`
会自动开启 R3，并在未指定时开启生成端前缀缓存。显式关闭缓存会与 R3 冲突。
使用 Kimi 图像 GRPO 或 GSPO 等不接受 R3 的目标时，在算法配置中传入
`expert_replay=ExpertReplayConfig(enabled=False)`。关闭 R3 后仍需满足相应任务的其他限制。

真机验证覆盖单轮同步 GRPO，以及 PPO + R3
在同步多轮消息环境（每一轮的捕获经拼接形成 EXTEND 桥接流上的一条连续路由
数组）下的组合，含 actor-critic 组合臂（value pre-pass 与训练前向重放完全
相同的路由专家，两个阶段的 replay 观测分开上报）；单轮 PPO + R3 与
TIS + R3 路由重放预前向尚未单独真机验证。启用它要求 generator 开启
prefix caching。同步、age-0/age-1 流水线以及异步调度（搭配
`off_policy_correction="ppo_clip"` 或 TIS）均允许 R3；actor-critic 臂仍限
同步调度，且额外要求 TP=1、PP=CP=1 且无 MTP。其他组合属于未验证而非受
支持。不要在其上构建生产工作流。

## Rollout Parquet

构造 `RLConfig` 时传入 `diagnostics=diagnostics`。Parquet 默认关闭；
`record_rollouts` 独立控制 `run_dir/rollouts.jsonl`。

```python
from titaninfra import DiagnosticsConfig

diagnostics = DiagnosticsConfig(
    rollout_parquet=True,  # Export resolved groups for inspection.
    rollout_parquet_prompt_mode="delta",  # Avoid repeating shared prompt prefixes.
    rollout_parquet_queue_size=8,  # Bound outstanding export work.
)
```

默认 `"full"` 将完整提示存入 `prompt_token_ids`，适合独立读取单行。长多轮轨迹可选
`"delta"`，新增 `prompt_format="delta-v1"` 和 `prompt_delta_ids`。首轮和重新渲染的段首保存完整提示。
未压缩的 `EXTEND` 要求 `prompt_prefix_len` 等于上一轮完整提示与采样回复的总长度，且两者拼接的 ID
必须与本轮前缀完全一致。此时仅将新增后缀存入 `prompt_delta_ids`，`prompt_token_ids` 为空。
写入器拒绝压缩后的 `EXTEND`。直接调用时使用 `RolloutParquetWriter(run_dir, capacity=8, prompt_mode="delta")`。

退出后将 `RUN_DIR` 设为包含 `manifest.json` 的 attempt 根目录。
按采样轮次核对 `rollout-delivery-*.json`。有分组记录的空步也占一个编号，策略版本保持不变。若恢复时 `step_serial=40`，随后又处理了 20 轮并记录分组，预期编号为 41 到 60。

```bash
python - "$RUN_DIR" <<'PY'
import sys
from pathlib import Path
from titaninfra.rl.diagnostics.parquet import iter_rollout_records

root = Path(sys.argv[1])
for row in iter_rollout_records(root, expected_steps=range(41, 61)):
    print(row["step"], row["turn_index"], len(row["prompt_token_ids"]), row["finish_reason"])
PY
```

`iter_rollout_records` 先调用 `verified_rollout_parts`，核对 SHA-256、行数及 `step` 列，按步号返回 `rollouts/part-*.parquet` 路径。
缺清单的旧导出、待完成或已中止的交付、跳过或失败的步骤、未登记的分片均会被拒绝。
同一步重复交付即使内容相同也会被拒绝。省略 `expected_steps` 时仅检查已见首尾之间的连续性，
可能漏掉开头或末尾的缺步。回流 SFT 时仍须保留可信原始 rollout。

训练循环提交后无需等待磁盘写入。队列默认容纳 8 个待写步（最小为 1），满时跳过新提交的整步并告警。
后台线程记录写入异常后继续处理。关闭时会排空队列、等待线程退出，若有写入失败则抛出 `RuntimeError`。
查看 `manifest.json` 的 `rollout_parquet` 步数统计（`written`、`skipped`、`failed`）。
仅凭计数无法证明每个预期步骤都恰好出现一次。

每轮一行，以 `step`、`group_id`、`sample_id`、`rollout_index`、`rollout_id`、
`request_id` 和 `turn_index` 定位；零轮轨迹保留一行，`turn_index` 为空。
可查 `status`、`reward`、`provenance`、`policy_version`、`completion_policy_version`、
`weight_version_spans`、`prompt_token_ids`、`completion_token_ids`、`behavior_logprobs`
和 `finish_reason`。

迭代器兼容带交付清单的 full 和 delta 文件，按轮次用上一轮提示、采样回复与新增后缀还原
`prompt_token_ids`，移除两个增量列。`message`、`message_mask`、`reward_breakdown`、
`environment_score` 和 `stop_reason` 五个 JSON 列均已解码。字符串终止原因仍是 Python 字符串。
仅直接用 PyArrow 读取非空原始 JSON 列时才需要 `json.loads`。

配置消息监督时记录的 `token_scales` 尚未应用消息权重和 RL 损失掩码。回流 SFT 时保留可信 rollout
和完整消息，按下文调用 `verified_sft_record`。单条回复和 `image_sha256` 无法还原对话与媒体。

## 诊断边界

训练标量指标与样本身份始终记录，无法关闭。更重的产物通过
`DiagnosticsConfig` 显式 opt-in：

- `record_rollouts` 持久化完整原始 rollout JSONL（全文、token id、行为
  logprob）。默认关闭，不请求则绝不创建该文件。
- 针对服务中权重的 weight ULP 证据按 tensor 有界采样；它是关于传输的证据，
  不是逐位一致证明。
- `logprob_ulp` 在 TIS 改写损失分母前保留 vLLM 行为策略的 logprob，按块对齐现有训练 logits，
  不改变训练计算。分块损失也报告逐序列几何掩码的影子统计。
  `train/kl_k3_mean`、`train/logprob_abs_diff_mean` 比较当前训练策略和行为策略。
  当损失占用 `train/ratio_mean` 时，观察器的概率比均值使用 `train/ulp_ratio_mean`。
  跨卡原始概率比的有效样本占比看 `train/logprob_ess_fraction`。
  `train/ess_mean` 是各卡局部 ESS 的加权平均，不能再除以全局 token 数。
  `train/seq_geometric_reject_fraction` 是影子掩码会拒绝的序列占比。
  策略年龄为 1 时，行为策略在版本 `v-1` 下生成数据，而冻结旧策略是训练端更新前权重
  `theta_pre = v`：`o - b` 衡量的是 `v` 与 `v-1` 的差距（逐 token 受上限截断），
  TIS 与更新前观测器都看不到本次更新即将产生的 `theta_post = v+1`。ULP/KL 指标同时包含
  跨引擎与跨版本差异，应按 `policy_age` 分层解读。仍须监控响应长度和截断率，并保留 rollout 预检。
- `record_gae_evidence`（仅 actor-critic 臂）为每个 committed 更新在
  `{ckpt_root}/gae_evidence/` 下持久化一个压缩 `step-{N}-rank-{R}.npz`，携带
  span 身份、更新前行为价值与写回的 GAE 目标——量级为每 admitted 样本每更新
  O(tokens)，长 run recipe 必须显式预算磁盘增长。默认关闭（普通 actor-critic
  run 不写 `gae_evidence/` 记录；标量 `critic/explained_variance` 与
  `value_loss/*` 指标始终记录）。需要独立重算 GAE 的验收 harness 显式开启。
  critic-free 臂无论开关如何都不产生这些记录。
- chunked lm_head+loss（`num_loss_chunks > 1`）在保持全局 token-mean 归一
  的同时约束激活显存；chunking 不是逐位一致声明。
- 周期冻结策略评估在固定样本快照上报告带 bootstrap 区间的奖励。它是当前
  策略下的 train-fit 证据，不是 held-out 泛化，也绝不推进训练数据游标。

### 训练与采样精度

对齐同一策略版本、温度、采样候选集合与已提交的有效动作。令 d 为训练端 logprob
减去采样时的行为 logprob，r = exp(d)。逐有效动作计算 MAE 与 K3 均值
`mean(expm1(d) - d)`。跨卡按 `sum(r)^2 / (N * sum(r^2))` 计算 ESS/N。
空 rank 不贡献动作，缺失证据不能当成零误差。

用 `train/logprob_over_0_1_fraction`、`train/logprob_abs_diff_max` 和
`train/logprob_abs_diff_p99_max`（各卡 p99 中的最大值）排查异常。
调整阈值前对照同一输入下的损失、梯度和参数更新。`train/tis_shadow_*` 只模拟截断，
`train/tis_clip_fraction` 和 `train/tis_mean_weight` 对应实际修正。
初始概率比越界与裁剪实际改变有符号目标函数要分别统计。

### 优化器更新前的一致性检查

`diagnostics.parity.mode` 默认 `off`。`native` 按秩检查整个打包步选中的 FP32 logprob 有限，默认要求带下限的 ULP 最大值 ≤ 2³⁰、平均绝对差 ≤ 0.05、绝对差超过 0.1 的比例 ≤ 10%。`bitwise` 要求 FP32 逐位一致，含有符号零。任一秩失败即在优化器更新前中止。

### 2026-12 vLLM 0.34 与 PD 评估

隔离生成端对照 0.33.1，贪心 token 128/128 一致，两次 NCCL 单张量发布通过。升级仍需全模型发布与训练验收。两张 GPU、16 个请求（并发 4，预填充 2048 / 解码 64）下，普通副本与 1P+1D 分别输出 105.76 和 91.75 tok/s。PD 慢 13.25%，默认保留非 PD 普通副本。

## 运行时环境

[根目录 Dockerfile](../../Dockerfile) 固定使用 TorchTitan `cfd0d6e12a137fd36175b5fa3a69d240705894da`
和 vLLM `0.35.0`。请为所选配方准备 torchmonarch 和 GPU 依赖，启动前核对实际运行的
推理服务、训练进程和各工作进程的版本。[旧版完整镜像定义](../../docker/titaninfra-full.Dockerfile)
仍包含早期 vLLM 设置，需要单独验证兼容性。

共享 `ModelConfig`/`TrainConfig` 字段见 [API 参考](api.md)，通用
checkpoint/导出流程见[训练指南](training.md)。

## 检查点和权重校验开销

短跑只需要日志时，构建 `TrainConfig` 时传入 `logging=LoggingConfig(save_weights=False)`。
`LoggingConfig` 和 `CheckpointSchedule` 都从 `titaninfra.monitoring.config` 导入。
该设置跳过首步、周期和末步写入，仍会发布权重、校验版本和记录指标。
`async_checkpoint="disabled"` 只指定同步写入方式，不会关闭保存。

若要保留周期存档，可用 `LoggingConfig(checkpoint=CheckpointSchedule(interval=10, save_first=False, save_last=True))`。
训练 12 次更新会保存版本 10 和 12。设为 `save_last=False` 只取消额外的末步保存。
如果正好在版本 10 结束，仍按周期保存。注意避免与[检查点配置](config.md#验证数据加载与-checkpoint)中的兼容字段冲突。

运行结束后，在 `manifest.json` 中分别查看训练进度和恢复位置。

| 字段 | 最近确认的进度 |
|---|---|
| `trained_version` | 训练器确认优化器更新完成的版本。 |
| `published_version` | 所有推理副本已按校验策略确认的版本。 |
| `final_policy_version` | 控制器已提交的版本。 |
| `last_durable_checkpoint` | 已确认能恢复的检查点版本，包含启动时成功恢复的版本。 |

例如，版本 11 已提交，版本 12 已训练但发布失败，最近完整检查点是版本 10。
上表四个值依次为 12、11、11 和 10，应从版本 10 恢复。全新运行未产生检查点时，
`last_durable_checkpoint` 为 `null`。在 `metrics.jsonl` 中，`checkpoint_saved=false`
表示本步跳过写入，字段缺失表示未收到保存回执。失败步可以保留训练指标，但不会新增 `trainer/step` 数据点。

Geometry3K、合成图格、GSM8K 计算器和 SQuAD 检索配方会在本次运行目录写入
`task_pair.json`。请使用固定版本的本地 safetensors 快照。启动时，各个 actor 都会用
控制器的指纹核对数据顺序、配方、软件版本和模型文件哈希。训练器的镜像状态和
`rl_state.json` 会同时保存指纹。后者还记录 DCP 元数据和各分片的大小与 SHA-256。
保存和恢复时各需完整读取一次这些文件。指定检查点根目录时会选择编号最大的一步。
若该步缺少分片、已清理或校验失败，启动会停止。要恢复保留的较早步骤，请将
`train.resume_from` 指向具体的 `step-N` 目录，并使用新的检查点根目录。开启写入时，
控制器会在启动训练进程前复制所选步骤并再次校验。只记录日志时，直接校验并读取源检查点。
恢复需要任务指纹和完整训练状态，
请将 `train.exclude_from_loading` 留空。

空批次会推进输入游标并保留最近的发布回执。恢复时会把回执与 DCP 中的镜像逐项核对。
全量验证会对比各生成副本的校验和清单摘要。开始新一轮采样前，`restored_policy.json`
会记录各新副本的实测结果。若检查点中保存了上一版清单摘要，还会核对并记录该摘要。

使用原生稠密 NCCL 传输时，启动器会核对服务端和 worker 的 vLLM 构建版本，
两种校验模式都会加载 worker 扩展。权重发布后，训练 rank 0 在 `run.json` 中记录
各接收进程的 PID、GPU UUID 和通信组坐标。抽样校验还会加载下文所述的校验中间件。

实测 16B MoE 每次同步 DCP 保存写入约 125 GB，每次全量 CPU SHA-256 校验含设备拷贝约 34 秒。生产长跑可设 `train.ckpt_interval=10`、`train.keep_latest_k=2`（不允许 1）。故障时可能丢失上次保存后的更新。严格恢复验收仍应每步保存。

`weights.verification_mode` 默认为 `"full"`。选择 `"sampled"` 时，TitanInfra 启动器会通过 vLLM 的 `--worker-extension-cls` 与 `--middleware` 自动加载内置扩展（`titaninfra.rl.backends.vllm.digest_extension`），使全量响应声明 `supports_tensor_names: true`，并在 worker 端先按 `tensor_names` 过滤再做 CPU 哈希；未具备该能力的外部服务端会在首次采样时响亮报错。启动、恢复、每隔 `weights.full_verify_interval` 个版本（默认 20）和末步均全量校验。普通步跨副本对比轮换抽取的 16 个张量，可能漏检未采样的差异。在 Kimi-VL-A3B 双训练卡/双推理卡布局上，组合 `ckpt_interval=10` 与采样校验将 12 次更新吞吐从 18.52 提升至 **46.60 updates/hour（2.52×）**，普通步中位耗时降至 32.96 秒，checksum RPC 从约 33 秒降至 0.03–1.73 秒。变化数量以各张量上次观测值为基准。

### Kimi-VL 图文会话

`image_inputs=True` 支持 Kimi-VL-A3B GRPO 的 1–8 轮消息，要求 `cp=1`，关闭专家回放与压缩。每轮按序提交全部图片。EXTEND 核对原始采样前缀和历史图片身份，仅训练助手采样位置。可选异步 `score_session(session_id, policy_version)` 在关闭前返回模型不可见的 `SessionScore`。`require_session_score=True` 时缺失回执会排除轨迹；身份、轮数错配或分数非有限值也会排除轨迹。

## Inkling 2 Mini（实验性）

准备原始推理快照、转换后的训练快照和 OpenMath 数据，选择新输出目录。

```python
import os
from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.rl import RLTrainer

# Point vLLM at the original serving snapshot.
os.environ["TITANINFRA_INKLING2_RAW"] = "/models/Inkling-2-Mini-raw"
config = build_config(root="/outputs/inkling-debug")
if __name__ == "__main__":
    # Give the trainer its converted snapshot and launch only one controller.
    trainer = RLTrainer(config=config, hf_ckpt_path="/models/Inkling-2-Mini-hf")
    result = trainer.run()
```

[示例](../../examples/rl/inkling2_mini_grpo.py) 要求[转换后的浮点权重](../en/training.md#inkling-2-mini)、`inkling2_loop/Mini`、`inkling2_loop` 渲染器、同步 GRPO、`tp=cp=pp=1`、标准 EP、冻结视觉塔与投影层、NCCL。基础配方关闭专家回放，循环层回放单独验证。`<|end_message|>` 分隔内容块，`200006` 结束采样。已验证 nightly 将 `200005` 展开为标记和每格一个 `200054`；训练占位范围只含网格。可选 BF16 插件已通过稠密参数与专家参数的 NCCL 局部换权测试。图像 GRPO 仍未开放。

`StreamConfig.image_budget` 可在 Grain SFT 中启用图像尺寸预算。受控单轮探针可用
`RendererConfig(family="inkling2_loop", image_budget=...)` 配置预算，并调用
`titaninfra.rl.environments.renderer.build_configured_renderer`，传入 tokenizer
及为正数的 prompt、回答和上下文 token 上限。共享构造器取 prompt 上限与
「上下文减预留回答」两者的较小值，渲染时先计入原生文本和包装，再为图像网格分配 token。
回执记录实际尺寸、网格、计数和图像摘要。

公开 `RLConfig` 仍拒绝配置 renderer 预算，也拒绝为 Inkling 启用
`generator.image_inputs`。Kimi-VL 沿用原有图像流程，暂未接入新预算适配器。
启用预算的渲染器拒绝前缀复用，已验证的 RL 转 SFT 回放要求原始图像证据。
直接使用 `MessageCenter` 时也会从生成上下文中预留所请求的回答空间。
Mini 预算的范围见[训练文档](../en/training.md#inkling-2-mini)。

Mini 的维护版 GRPO 和 DSpark 配方默认使用 32,768 token 的训练序列和 vLLM 总上下文，
prompt 上限为 1,024 token，回答上限为 16,384 token（包含思考）。原生筛题沿用这些 rollout
长度限制。可以显式传入 `context_tokens`、`max_prompt_tokens` 或 `max_response_tokens`。
未指定回答上限时，配方使用 `min(16384, context_tokens - max_prompt_tokens)`。
复现历史 8K 总窗口和 4K 回答上限时，显式设置
`context_tokens=8192, max_prompt_tokens=1024, max_response_tokens=4096`。

Mini OpenMath GRPO、DSpark 和原生筛题默认保留数据集的原始提示，包括已有的系统消息
和 boxed 答案要求。传入 `--concise-system-prompt` 可追加标准简洁指令，传入
`--concise-system-prompt "自定义提示"` 可追加指定文本。用
`--no-concise-system-prompt` 可显式选择原始提示。Python 配方通过
`concise_system_prompt` 指定文本。已封存的调试题池沿用凭证绑定的提示。
图文筛题对应的选项是 `--screen-concise-system-prompt [TEXT]` 与
`--no-screen-concise-system-prompt`，默认同样保留原题提示。

可选的 `algorithm.length_penalty` 使用 `LengthPenaltyConfig`，仅对二元 reward 的
GRPO 训练 advantage 生效。默认值为 `free_tokens=256`、`min_delta_tokens=64`、
`ramp_tokens=2048`、`max_penalty=0.2`；长度统计各轮生成 token，包含思考和采样到的终止符。
正确回答的参照长度为 `free_tokens` 与最短正确同组回答长度中的较大值。差距小于
`min_delta_tokens` 时不扣分；达到门槛后，扣分在 `ramp_tokens` 范围内线性增加，最高为
`max_penalty`。错误回答保持 0。全对组只做均值中心化，不除以标准差，因此长度偏好仍受扣分上限约束。
省略该字段（默认）会保留原评分和配置序列化。原始 rubric 分数、筛题与评估均不改变。
rollout 指标提供
`reward/length_penalty/{eligible_groups,eligible_responses,length_only_groups,penalized_responses,raw_reward_mean,training_reward_mean,penalty_mean}`；
`reward/zero_variance_groups` 统计原始 reward 方差，应与 `admission/accepted` 和长度惩罚指标并读。
续训时会校验配置惩罚与已提交 sidecar 一致。

新建 Mini 文本 GRPO、DSpark 和原生筛题默认使用最低数值强度 `0.0`（`none`）。
模型仍可能生成思考 token。Python 可通过 `reasoning_effort` 覆盖，实跑和校准启动器
可传 `--effort`。如需复现旧版仅由 renderer 保存的 `0.1` 配置，Python 使用
`legacy_reasoning_effort=True`，实跑启动器使用 `--legacy-reasoning-effort`。
封存题池继承记录的强度并拒绝与之冲突的覆盖。

下例将八卡 OpenMath 调试的总窗口固定为 12,288 token，显式使用名为 `minimal` 的
`0.1` 强度。按默认 prompt 上限计算，回答和思考合计最多 11,264 token。

```python
from examples.rl.inkling2_mini_grpo import build_config

cfg = build_config(
    gpus=8,  # Select the eight-GPU layout.
    context_tokens=12288,  # Share the window between prompt and completion.
    reasoning_effort="minimal",  # Request effort 0.1 for Mini.
    temperature=0.5,  # Hold this fixed when comparing effort levels.
)
```

`rollout.max_prompt_tokens` 和 `rollout.max_response_tokens` 均为正整数，两者之和必须同时满足训练和推理窗口。Inkling 的 `rollout.effort` 接受 [0, 0.99] 内的有限数值，或以下名称。旧字段 `renderer.reasoning_effort` 同时出现时，数值必须一致。强度通过提示词传递，设为 0 仍可能出现思考段。Kimi-VL 请省略该选项。先排除触及长度上限的整条回答，再统计组内奖励差异。

| 名称 | none | minimal | low | medium | high | xhigh | max |
|---|---|---|---|---|---|---|---|
| 强度 | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 | 0.99 |

将 `TITANINFRA_INKLING2_RAW` 指向原始量化快照。启动器会加载 BF16 插件，只有指定其他 vLLM 可执行文件时才需设置 `TITANINFRA_INKLING2_VLLM`。训练端使用转换后的浮点目录。八卡新任务默认使用一个八路分片组和 EP8，每卡在每个 MoE 层持有 16 个完整专家。八个 TP1 推理副本共享全局请求池。单组训练保持 `balance_packed_rows` 关闭。需要复现历史双副本组 HSDP 布局时，使用 `build_config(gpus=8, ep=4)`。每步并行处理 4 道题的 16 条回答。每个 rank 的每个微批最多放一条样本，避免短回答集中到一张卡。推理使用 45% 显存预算和一级休眠。用 `build_config(gpus=4)` 可选用单组 4 卡，每步 2 道题。训练使用八块损失计算和 `MuonAdamW`（`muon_lr=1e-4`）。换权时交错排列 W13 的 gate 与 up 行以匹配原生 SwiGLU。

对比评测或性能时，固定留出集样本、种子、策略和 token 上限。短窗口调试和固定留出集
结果只覆盖各自记录的设置。新默认值本身无法证明 32K 吞吐、生成质量或训练稳定性。

在早期 1,024 token 筛选实验中，GSM8K 在推理强度 0.1 下答对 64/72 题，所有组内奖励方差均为零。冒烟测试改用固定版本的 OpenMathInstruct-2 `train_1M` 训练集和严格 boxed 评分。以种子 0、温度 1、推理强度 0.1 和 1024 词元回答预算筛选出八道题，每题八次采样答对 2–6 次。每次从流中读取两道新题。三次尝试中有一个空批次，成功提交版本 1 和 2，接受 12 条、排除 12 条、待处理 0 条。两个版本的四个副本校验均一致，视觉权重摘要保持不变。

## Rollout 监督范围

在开头的 Kimi 例子中，先在算法配置中传入 `expert_replay=ExpertReplayConfig(enabled=False)`，再将下方的 `rollout_config` 传给 `RLConfig(rollout=..., ...)`。新的提示和回答上限合计为 2,560 个 token，同时核对训练和推理窗口。

```python
from titaninfra.rl.config import RolloutConfig

rollout_config = RolloutConfig(
    temperature=1.0,  # Keep the original logit scale.
    top_p=1.0,  # Keep the full probability mass.
    top_k=0,  # Disable top-k filtering.
    seed=42,  # Fix the sampling seed.
    max_prompt_tokens=2048,  # Check both caps against the model window.
    max_response_tokens=512,  # Include reasoning in the response budget.
    logprobs_mode="processed_logprobs",  # Use probabilities after sampling transforms.
    message_mask={
        "history_scope": "last_user_turn",  # Select replies after the last user query.
        "type_overrides": {"thinking": 0.25, "text": 1.0, "tool_use": 2.0},  # Scale block losses.
    },
)
print(rollout_config.model_dump_json())  # Inspect the resolved settings.
```

在 GRPO 或 PPO `batch_mean` 配方中设置 `rollout.message_mask`，省略时沿用原行为。`all_assistant`（默认）保留可训练采样动作，`last_assistant` 仅保留最后一条回复，`last_user_turn` 保留最后一次真实用户提问后的所有动作及工具调用。用 user 角色包装工具观察时应设置 `EnvStep(user_query=False)`。初始提示、环境输入与工具返回始终屏蔽。

新查询设 `EnvStep.user_query=True`；工具观察即使使用 `user` 角色也设为 `False`。设为 `None` 时，不含 `tool_result` 块的用户消息会开启新查询。采样时，`Turn.query_start` 记录本次查询首个采样轮的零基索引。`last_user_turn` 使用最后一次采样记录的边界。终止反馈后没有新采样，因而不会追溯改变已有监督。回流行截止于最后一条采样的助手回复。

配置消息监督时，每轮边界须沿用上一轮或从当前轮开始。`apply_message_mask` 拒绝部分缺失的边界及与记录冲突的显式 `user_start`。旧多轮 `last_user_turn` 若全部缺失边界，须在回流前调用该函数施加掩码时提供可信且在范围内的 `user_start`。严格回流无法从角色推断该值。

消息权重乘显式块权重，块未指定时乘对应类型倍率；采样 stop 继承消息权重。零权位置移出分母，正倍率按位置计数，全零批在优化器更新前报错。非默认类型倍率要求解析器完整覆盖实际采样 token；显式块需逐个按顺序对应。配置监督时暂不支持 GAE、专家回放、账本重放及压缩。逐轮记录包含 `message_mask` 与 `token_scales`。

## 严格核验 RL 回流 SFT

保留可信的内存 `rollout` 和完整原始对话（含最终 assistant）。传入训练时实际使用的消息流 `StreamConfig` 和 tokenizer。

对于 `kimi_vl` 文本回流，校验器会拒绝带专家路由的回答。若计划严格回流，请在采样前设置 `algorithm.expert_replay.enabled=False`，保留完整轨迹供校验。

```python
from titaninfra.rl.sft_replay import verified_sft_record

def verify_for_sft(rollout, messages, stream, tokenizer, *, seq_len=8192):
    # Pair the original sampled trajectory with its complete conversation.
    row = {"sample_id": rollout.sample_id, stream.messages_key: messages}
    # Use the target StreamConfig, the original tokenizer and the SFT length limit.
    return verified_sft_record(rollout, row, stream, tokenizer, seq_len=seq_len)
```

JSONL 和 Parquet 轨迹诊断按可用证据记录 `query_start`、`bridge_action` 和 `prompt_prefix_len`。调用 `verified_sft_record` 需保留原始 `Turn.prompt_token_ids` 和行为采样的 `Completion.token_ids`。要求 `finish_reason="stop"`，且唯一的家族终止 ID 位于末尾；若提供 `stop_reason`，必须与该 ID 一致。`length` 截断即使经模板重编码补出终止符也须排除。

返回值可写入 JSONL，读回后用可信 rollout 再次核验。`rl_replay` 逐轮保留采样 ID、身份、版本、来源、终止信息及与回复对齐的 `loss_weights`。正权位置参与监督。Grain 未移位文档的 ID、标签和权重必须逐位置匹配 RL 训练样本。

普通 `kimi_vl` 连续文本多轮使用 `sft_mask_mode="manual"`，RL 和 Grain 流传入相同的 `MessageMaskConfig`。Grain 只应用一次 `all_assistant`、`last_user_turn` 或 `last_assistant`；省略流级 mask 时将范围折算到消息权重。可选首条 system，初始历史须为完整 user/assistant 对，历史助手显式设置 `weight=0`，并与首轮采样 prompt 逐 token 匹配。每轮须有纯文本 user/assistant 对并保留真实 stop，后续轮须以 `EXTEND` 精确延续采样前缀。`verified_sft_record` 核对已有的 `query_start` 证据。回流排除结构化工具块、媒体和压缩。Thinking-2506 仅支持单轮回流。

使用 `last_user_turn` 时，以可信原始 rollout 核对结果。假设三轮回复在范围筛选前各有两个有效目标（含 stop）。`query_start=[0,1,1]` 表示第三轮提示中包含 `user` 角色的观察（`user_query=False`），应保留第 2、3 轮共 4 个目标。相同 token 在 `[0,1,2]` 下对应新查询，仅保留第 3 轮的 2 个目标。查询延续时，`verified_sft_record` 在对应的用户消息上写入 `user_query=False`。标志与可信边界冲突或已保存行缺少该观察标志时，复核会拒绝。用 `verified_sft_record` 复核读回行，逐位置比对 token ID、标签和有效权重。

Qwen3 严格回流：`verified_sft_record` 支持单次用户提问、助手工具调用、配对工具结果、可选的 `Observation:` 环境观察、助手文本回复（可含显式思考）。使用 manual SFT 和相同的 `MessageMaskConfig`，仅允许覆盖 `tool_use` 倍率。LocalToolEnv 五消息形式要求两轮 `query_start=0` 且 EXTEND 提示逐 ID 一致；保存的 user 观察必须带 `user_query=false`，始终屏蔽。Grain 按四条或五条消息重新编码，屏蔽首次 stop 后的换行，去除末尾分隔换行，普通回答省去模板注入的空思考包络。两轮 `rl_replay` 证据须与原消息一起保留。

## 分块监控

在 `RLConfig` 设置 `diagnostics=DiagnosticsConfig(block_metrics=True)`（默认关闭），沿用 JSONL、TensorBoard、W&B 导出频率。`rl/step_serial` 轴上，`tools/calls_per_rollout` 为实际执行次数除以 `tools/observed_rollouts`（已采集的 LocalToolEnv）；`tools/execution_success_rate` 和 `tools/execution_failure_rate` 以 `tools/executions` 为分母，`tools/parse_error_rate` 和 `tools/schema_error_rate` 以 `tools/attempts`（执行加拒绝的尝试）为分母。`agent/task_success_rate` 只统计 `RubricOutput.breakdown["task_success"]` 明确为布尔值的 `agent/scored_rollouts`。分母为零时省略比率。

已提交的 `trainer/step` 轴上，`rl_block_tokens/{text,thinking,tool_use,stop,unclassified}` 按 DP 列去重求和，仅计校正后掩码有效且日志概率有限的采样位置。无法验证的区间计入 unclassified。纯文本协议中以 JSON 表达的调用仍归入 text。
