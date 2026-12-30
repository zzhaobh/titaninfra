# TorchTitan 0.5.0 原生 RL 参数指南

[English](../en/rl-settings.md) · [RL 流程](rl.md) · [训练配置](config.md) · [GRPO 配方](../../README.zh-CN.md#grpo) · [PPO 配方](../../README.zh-CN.md#ppo)

先读 [Kimi-VL 16B MoE 控制器](../assets/kimi_vl/train_grpo.py)。用一个 Python 进程启动。GRPO 示例用两张训练卡和一张 vLLM 卡，PPO 示例各用两张。下表中的配置类从 `titaninfra.config` 导入，控制器 `RLTrainer` 从 `titaninfra` 导入。`!` 表示构造时必填。默认值针对单独构造的对象，组装配方时还会推导参数并检查冲突。

[1. 配方](#1-配方) · [2. 任务](#2-任务) · [3. 目标函数](#3-目标函数) · [4. 采样](#4-采样) · [5. 资源](#5-资源) · [6. 调度](#6-调度) · [7. 核验](#7-核验) · [8. 恢复](#8-恢复)

## 1. 配方

`RLConfig` 是冻结配置。用 `config.model_copy(update=...)` 一次修改相互依赖的各节，
根配置会重新校验完整配方。省略 `train.global_batch_size` 或填 `-1` 时，系统按
`algorithm.num_prompts_per_step × algorithm.group_size` 推导名义采样槽位数。
显式填写的正整数必须与乘积一致。修改旧配方或已解析的完整配置时，可在同一次编辑中把该值重置为 `-1`。

用 `plan.explain(rl=config).rl_batch` 分别查看下列四项。

| 项目 | 如何读取 |
|---|---|
| 采样规模 | `prompt_groups × group_size` 得到 `rollout_slots`。例如每轮 16 题、每题 16 答，共 256 个名义槽位。 |
| 打包容量 | `local_batch_size × seq_len` 得到每个 DP rank 的微批容量 `tokens_per_microbatch_per_dp_rank`。单条轨迹仍受上下文限制，累积次数由打包结果决定。 |
| 更新目标 | `optimizer_steps` 是总更新次数目标。`update_target="fixed_draw"` 每次抽样最多更新一次。`"bounded_refill"` 最多补采一轮，总抽题数受 `max_candidate_groups` 限制。`"eligible_groups"` 等到合格组数达到目标再更新。 |
| 有效 token | `effective_loss_tokens` 在预检时为 `None`。将训练时全局指标 `batch/num_loss_tokens` 填入 `RuntimeReceipt` 后可查看实测值。按 token 求均值的 GRPO 用整次更新的有效 token 数作分母。 |

采样并发、异步缓冲深度和流式 `groups_per_batch` 控制调度。引擎使用
`num_tokens_per_train_step=-1`。空批次只推进入口数据游标，优化器不更新。
恢复时沿用已保存的游标和异步待处理组。

用 `comp = plan.explain(rl=config).compilation` 核对物理形状。
`comp.aligned_widths` 给出每个 DP rank 在 CP/TP 切分前允许的打包宽度。
例如容量 32768、对齐 8192、`comp.loss_chunks=16` 时，每块可能有
512、1024、1536 或 2048 个位置。实际命中哪些宽度由样本决定。
`comp.trainer_graph.reason` 解释训练端的图捕获决定。
`comp.generator_enforce_eager=False` 表示允许 vLLM 自行选择，实际捕获情况需在运行时确认。

将检查代码放到上面脚本构造 `config` 之后。每轮题数决定批量，回答上限即使在批量固定时也会改变显存需求。

```python
# Inspect the validated recipe before creating workers.
assert "data_loading" not in config.model_dump(mode="json")["train"]
assert config.train.receives_rollouts and not config.train.uses_grain
draw = config.algorithm.num_prompts_per_step * config.algorithm.group_size
assert draw == config.train.global_batch_size  # Count replies before filtering.
window = config.rollout.max_prompt_tokens + config.rollout.max_response_tokens
assert window <= config.train.seq_len  # The trainer must score the full trajectory.
assert window <= (config.generator.max_model_len or 2048)  # Match the vLLM context.
print(config.resources.allocated_gpu_count)  # Count physical GPUs after placement.
print(config.algorithm.expert_replay.enabled)  # Inspect the resolved MoE default.
```

### `RLConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `model!` · `train!` | 见[配置指南](config.md)中的 `ModelConfig` 和 `TrainConfig`。保持 TP=1。省略 `train.data_loading`，显式填写该字段都会引发 `ValidationError`。训练器直接接收 rollout 批次，不启动 Grain 加载进程。 |
| `environment!` · `rubric!` · `renderer=RendererConfig()` · `task_pair=None` | 分别负责读题、评分和渲染。使用可信任务模块提供的 `ToolTaskPair`，配对校验数据集、工厂、评分函数、工具和数据种子。 |
| `algorithm!` · `rollout!` · `generator!` | 选择更新规则和每条回复的预算。使用 [`RLGeneratorConfig`](#rlgeneratorconfig) 指定 vLLM 的采样和上下文，保持与训练端重算分布一致。 |
| `resources!` · `schedule!` · `weights!` | 选择[同卡或分卡](#5-资源)、[调度](#6-调度)与权重发布方式。同步训练也须填写这三项。 |
| `stability!` · `rollout_test=None` · `evaluation=None` | 分别配置一致性阈值、启动预检和留出集评测。 |
| `max_num_documents=None` · `packed_trim_alignment=None` · `balance_packed_rows=False` | 分别限制每行文档数、裁剪公共右填充和均衡行分布。行均衡要求使用覆盖全部训练卡的两个显式 HSDP 副本，PP=CP=1，采用 GRPO 并关闭 TIS。见[裁剪条件](#mini-grpo)。 |
| `flex_attention_autotune=False` | 默认保留 FlexAttention 编译，跳过不同打包宽度的内核搜索。长跑中若常用宽度反复出现，可实测后设为 `True`。开启要求 `model.attn_backend="flex"` 且 `deterministic_training=False`。此项独立于 `model.compile` 和 vLLM。使用 `varlen` 时请省略此项和 `packed_trim_alignment`。 |
| `deterministic_training=False` · `deterministic_flex_dynamic=False` · `inkling2_pre_w2=False` · `speculative=None` | Kimi 保持这组 Mini 专用项关闭。启用前请核对 [Mini GRPO 组合条件](#mini-grpo)。 |

把普通训练配方改为 RL 时，请省略 `model.moe_aux_loss_coeff` 和 `train.moe_bias_schedule`。
RL 即使显式设置辅助损失权重为零也会报错。模型家族限制见 [MoE 模型选项](config.md#moe-模型选项)，
续训前请核对[完整 DCP 恢复条件](training-settings.md#完整-dcp-恢复条件)。

全量训练时省略 [`model.lora`](config.md#lora)。在 RL 中使用 `LoRAConfig` 前，
请确认所选路径能发布适配后的实际权重、用新策略生成回复并恢复适配器状态。

用 `RLConfig.evaluation` 配置 RL 评估。从普通训练迁移时，请省略 `train.val_streams`、
`train.eval_freq`、`train.eval_steps`、`train.shuffle` 和 `train.shuffle_seed`。
在环境数据集里设置样本顺序，数据集支持种子时可指定种子。
使用 `train.optimizer=MuonAdamWConfig(...)` 时，请省略 `algorithm.critic.lr_multiplier`。
若需为价值头单独设置学习率，请用 AdamW。`DistMuonConfig` 支持 [Kimi-VL](config.md#kimi-vl-distmuon) 和 [Mini](#mini-distmuon) 训练布局上的 GRPO。K3 DistMuon 不能接收 RL 批次。RL 应省略 `train.data_loading`。

### Mini GRPO

[Mini 脚本](../../recipes/inkling2_mini/grpo.py) 默认设置
`model.ep_backend="standard"`。使用 [DistMuon](#mini-distmuon) 时须保留此设置。
要在 [MuonAdamW 文本配方](../../recipes/inkling2_mini/grpo_muon_adamw.py)上试用 DeepEP v2，可在 `ModelConfig` 中设置 `ep_backend="deepep"`。已有冻结的 `RLConfig` 可用
[`config.model_copy(update=...)`](rl.md#mini-grpo) 更新。保留 `inkling2_loop`
渲染器、同步 GRPO、TP=CP=PP=1 和 `weights.backend="nccl"`。
后端选择控制训练端的专家通信，策略发布和 vLLM 采样有各自的配置。

| 选择 | 需要核对的条件 |
|---|---|
| `model.ep_backend="deepep"` | `model.ep>1`，且要同时整除 128 个专家和解析后的 `model.dp_shard`。`dp_shard=-1` 时，用 `resources.trainer_gpus` 除以 `model.dp_replicate`，只计训练卡。例如 8 张训练卡分成两个副本后，每组 4 卡，可以用 EP4。Mini GRPO 拒绝 `"hybridep"`。 |
| 有序 R3 | DeepEP 要求 `algorithm.expert_replay.enabled=True`。让配方自动解析[回放拓扑](#expertreplayconfig)，省略 `model.moe_top_k` 或设为 `8`。关闭回放做对照时请选择标准 EP，同时关闭已启用的 `generator.inkling2_r3_cache_isolation`。 |
| `RLConfig.deterministic_training=True` | Mini 同步 GRPO 要显式设置 `train.seed` 和 `model.compile=False`。保留 `train.deterministic_training=False`，该嵌套选项用于普通 Grain 训练。 |
| `RLConfig.deterministic_flex_dynamic=False` | 默认由编译器推断动态形状。设为 `True` 后，投影后的 FlexAttention 从首次调用起按动态形状编译。要求启用确定性训练、`model.attn_backend="flex"` 且 `cp=pp=1`。恢复时保持该值不变。 |
| `packed_trim_alignment=128` | 标准 EP 和 Mini DeepEP 都可裁剪公共右填充。使用块因果 FlexAttention、TP=CP=PP=1、`train.local_batch_size=1` 和同步、按 token 取均值的 GRPO。关闭 TIS、MTP 和 Muon QK-Clip。对齐量必须整除 `train.seq_len`，并且是 `algorithm.num_loss_chunks` 的倍数。裁剪保留训练和推理窗口预算。 |
| `speculative=DSparkConfig(raw_model_path=...)` | [独立草稿训练](#mtpconfig) 可以单独选择，保持 `packed_trim_alignment=None`。DeepEP 仍要求有序回放。 |
| `inkling2_pre_w2=True` | 该独立配置依赖标准 all-to-all 的路由元数据交换分数。使用单组 8 卡、标准 EP8、单轮确定性训练、AdamW、BF16 计算和 FP32 参数、全量激活重计算及 FlexAttention。冻结专家偏置，保留路由器训练。关闭 R3、TIS 和 MTP，保存完整检查点状态。 |

以上是配置约束。对比运行前还需要在训练节点上核对 DeepEP v2 安装和设备支持。

训练种子无法固定 vLLM 的请求调度。重新生成的回答可能触及长度上限，
从而改变参与损失计算的样本。排查差异时，记录首批预填充实际包含哪些提示词。
两个同时发出的请求可能分两次前向计算。比较分数时，只统计首次动作分叉前
完全一致的动作前缀。单独核对训练恢复时，请使用保存的同一批动作、
行为策略对数概率、掩码和有序专家路由。还要记录每轮打包后的序列宽度。
新进程首次遇到的宽度不同，编译器可能选择不同的内核。

### Mini DistMuon

[Mini 文本 GRPO 配方](../../recipes/inkling2_mini/grpo.py) 使用 `DistMuonConfig`，设置 `muon_lr=5e-6` 和 `lr=1e-6`。启动前可在仓库根目录检查实际配置。

```python
from recipes.inkling2_mini.grpo import config

assert config.train.optimizer.name == "DistMuon"
assert config.train.optimizer.dist_muon_ns_backend == "titaninfra"
assert config.resources.trainer_gpus == 8
```

保持 `model.ep_backend="standard"` 和 `train.freeze_params=["vision_encoder"]`。参数保留在 GPU 上，关闭 LoRA。文本 GRPO 支持 [1 × 8 的 EP8 或 2 × 4 的 EP4](config.md#mini-distmuon)。实验性 [Base 图文配方](rl.md#mini-base-图文-grpo) 要求 EP8、有序 R3 和筛选后的训练题 ID。

`dist_muon_compile_ns` 省略或设为 `False` 时即时执行。只有 Mini EP4 搭配 `"titaninfra"` 后端时才可设为 `True`。另开文本参照组时，可在 `DistMuonConfig` 中选择 `dist_muon_ns_backend="torchtitan"`，即时执行 BF16。

对于形状为 `m × n` 的完整矩阵，将调度后的 Muon 参数组学习率乘以
`0.2 × √max(m, n)`。当矩阵形状为 `1152 × 2304` 时，缩放系数为 `9.6`。
假设调度倍率为 1，示例的循环层倍率为 `0.5`，则更新系数为
`5e-6 × 0.5 × 9.6 = 2.4e-5`。选择训练学习率前请核对各优化器组实际使用的
学习率和更新范数。仅凭 SFT 的学习率无法判断 GRPO 的稳定性或速度。

比较不同优化器时分别使用独立输出目录。续训时保持优化器配置、布局和后端一致，
保留完整的优化器和调度器状态。`train.exclude_from_loading` 留空，
保持 `train.last_save_model_only=False` 和 `train.last_save_in_hf=False`。

### 训练图捕获

RL 发布权重时，每个训练 rank 都要覆盖全部策略层，因此须保持
`model.pp=1` 和 `model.num_pp_microbatches=1`。`PipelinedConfig`
用于重叠采样与训练，模型层仍保留在每个训练 rank 上。

先检查[训练图捕获条件](config.md#图捕获与预处理)。训练端和 vLLM 的
`enforce_eager` 分开控制。RL 只有在单轮采样且
`num_prompts_per_step × group_size <= DP` 时，`train.accelerator_graph="auto"`
才可能选择 `"all_groups"`。若只有组数变化，可用 `"per_group"` 重放结构一致的微批组。
`varlen` 注意力还要求设置 `max_num_documents` 来固定文档偏移张量的形状。

启用打包宽度裁剪、MTP、`logprob_ulp`、一致性诊断、`num_loss_chunks>1`、
TIS、专家回放、GAE 价值头、`image_inputs` 或 `rollout.message_mask` 时，
训练端须即时执行。自动模式会关闭图捕获，显式要求捕获会报错。

显式设置 `"all_groups"` 或 `"per_group"` 时，默认 RL 运行时会在创建输出目录和
启动工作进程前，检查当前 TorchTitan 版本和设备是否支持图捕获。
设备不支持时，可设置 `"off"` 使用即时执行，或设置 `"auto"` 让引擎选择可用模式。

`preprocess_microbatch_groups_lazily=True` 会在训练前向和反向时逐组准备输入。
价值估计和 TIS 的旧策略前向仍会一次准备全部组。测量显存峰值时也要覆盖这两个阶段。
价值头使用所选的 FSDP 通信设置，没有解码器层之间的预取链。

## 2. 任务

任务读取器提供题目，采样进程向 vLLM 请求回答，评分器根据回答和任务元数据计算奖励。更换读取器会改变题目分布，调整采样参数会改变同一题目的回答分布。只配置可信代码的导入路径。

### 数据集工厂

使用内置 GSM8K 读取器时，设置 `dataset="titaninfra.config:GSM8KDatasetConfig"`。冒号后是配置类名。工作进程解析路径，并将 `dataset_kwargs` 传给构造函数。打开数据集前可在 CPU 上检查参数。

```python
from titaninfra.config import GSM8KDatasetConfig

source = GSM8KDatasetConfig(split="train", seed=0, max_samples=4)
print(source.model_dump(mode="json"))
```

只使用可信的 `module:attribute` 路径。历史实验中的字符串保持原样，读取器仍能识别此前序列化的数据集路径。运行时函数沿用自身的路径，例如 `titaninfra.rl.gym:make_rl_gym_environment`。

| 数据集配置 | 参数与选择方式 |
|---|---|
| `ArithmeticDatasetConfig` | 按 `seed=0`、`max_value=20` 和 `num_steps=2` 生成 `num_samples=16` 道不同的算式。去重后题量不足时可扩大数值范围或增加运算次数。 |
| `GSM8KDatasetConfig` · `SQuADDatasetConfig` | `split!` 取 `train` 或 `validation`。各读取器固定数据版本 `revision`。默认使用 `seed=0`、`max_samples=None` 和 `max_prompt_chars=None`。字符数上限在分词前过滤过长输入。 |
| `GSM8KToolDatasetConfig` | 沿用上面的 GSM8K 设置。`target="final"` 要求标注算式的结果与最终答案一致。选择 `"annotation"` 则以标注结果为准。`require_non_integer=False` 也接受整数结果。 |
| `OpenMathDatasetConfig` | 划分打乱后的候选池时固定 `revision`、`seed=0`、`max_prompt_chars=4096` 和 `scan_rows=1024`。`offset=0` 从首个合格样本开始。过滤后至少应有 `offset + max_samples` 条，默认 `max_samples=64`。 |
| `SQuADSearchDatasetConfig` | 指定 `split!` 并保持相同的 SQuAD `revision`。默认 `seed=0`、`max_samples=None`，按 `max_context_chars=1600` 和 `max_question_chars=512` 分别过滤上下文和问题。 |

两轮工具任务通过 `ToolTaskPair` 绑定 `dataset`、`factory`、`rubric`、`tool`（`calculator` 或 `search`）和 `dataset_seed`。这五项都应与可信任务定义一致。

工具任务的检查点还会校验任务模块的源码。`kimi_gsm8k_tool.py` 和 `kimi_search_qa.py`
调整导入后，源码摘要也随之改变。续训旧任务时请使用原来的代码和环境。
切换到新版配方时，请使用新的输出目录。

### `FunctionEnvConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset=None` · `dataset_kwargs={}` | 配方必须给出 `module:attribute` 形式的构造器。用可序列化参数如 `split`、`seed` 和 `max_samples` 控制数据。 |
| `dataset_mode='stream'` | 流模式每轮取新题，空步也消耗题目。`fixed_batch` 重用首批题目并重新生成回答。 |
| `rollout_fn=None` · `max_turns=1` · `timeout_seconds=None` | 单轮任务传入可导入的协程，如 `math_env.rollout`。时限独立于 token 预算，慢调用可能提前终止。 |

消息环境沿用上面的数据源、读取模式、参数和超时设置。保留 `rollout_fn=None`。Actor、向量环境和 gym 变体继承下列消息参数，差异见各自说明。

### `MessageEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `factory!` · `require_session_score=False` | 每个回答独立创建会话。任务依赖会话评分时要求返回该值。 |
| `max_turns=2` · `max_context_tokens!` | 允许 1–8 轮。上下文上限单轮至少覆盖提示，多轮至少覆盖提示加一轮回答。训练与服务端窗口均须容纳 `max_context_tokens + max_response_tokens`。 |
| `turn_ledger=None` · `partial_rollout=PartialRolloutConfig()` | 使用本次运行专用的共享 SQLite 路径保存轮次记录。`mixed_version_policy` 默认 `reject`，`audit` 记录跨版本情况，`latest_only` 要求校正或 TIS，排除 R3 和 GAE。 |
| `history_policy=None` | 选择[历史策略](message-system.md#rl-提示与文档边界)，在新问题出现时改写上下文。将工具观察标记为 `user_query=False`，并保持 `compaction=None`。 |
| `compaction=None` | 仅在同步 GRPO 关闭 R3、TIS 和 MTP 时启用历史压缩，至少保留三轮预算。 |

`MessageRolloutConfig` 汇总环境限制及采样侧的 `repetition_detection` 和 `message_mask`。使用监督掩码时需要完整轨迹，并关闭轮次账本和历史压缩。

- `BaseCompactionConfig` 要求 `trigger_tokens!` 不超过 `max_context_tokens`。`max_compactions=1`，可改为不大于 `max_turns - 2` 的正整数。
- `CompactionConfig` 增加 `policy=PolicyCompactionConfig()`。默认 `enabled=False`，从最早的完整交互开始删除。启用摘要后，默认采用 `summarizer_policy="current"` 和 `max_summary_tokens=128`。`train_summary_tokens=False` 让摘要不参与训练。`on_invalid_summary="drop_oldest"` 在摘要无效时改用裁剪，设为 `"fail"` 则停止。

### `ActorEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `workers!` | 会话计算挤占采样进程时，设置正整数个独立 CPU actor。 |

### `VectorEnvironmentConfig`

这个实验性配置继承 `MessageEnvironmentConfig`，仅用于 `GRPOConfig`、
`SyncConfig()` 和专用环境卡。参照[配方模板](../../recipes/vector_environment/grpo.py)
和[适配器示例](../../recipes/vector_environment/simulation.py)接入自己的仿真器。
模板按单机四卡规划。默认设备顺序下，0、1 号卡训练，2 号卡生成，3 号卡运行
一个 Monarch actor。同一提示的四条回答分别占用一个独立槽位。

例如，模型读到 `{"x": 2.0, "steps": 0}` 后，可以回答 `[-1]`，向零移动一个单位。
下段沿用模板中的 `train`、`algorithm` 和 `rollout`。总长 2,048 个 token，预留 64 个给回答，
上下文可用 1,984 个 token。`MAX_STEPS` 为 8。

```python
from recipes.vector_environment.simulation import MAX_STEPS, build
from titaninfra.config import DisjointGPUConfig, VectorEnvironmentConfig

environment = VectorEnvironmentConfig(
    factory=build,
    dataset="recipes.vector_environment.simulation:scenes",
    dataset_mode="stream",
    num_envs_per_worker=4,
    max_turns=MAX_STEPS,
    max_context_tokens=train.seq_len - rollout.max_response_tokens,
    timeout_seconds=120.0,
    require_session_score=True,
)
resources = DisjointGPUConfig(
    trainer_gpus=2,
    generator_gpus=1,
    environment_gpus=1,
    max_concurrent_rollouts=algorithm.num_prompts_per_step * algorithm.group_size,
    startup_timeout_seconds=1800.0,
    sleep_preserve_parameter_names=DisjointGPUConfig.serving_preserve_parameter_globs("kimi_vl"),
)
```

| 参数与默认值 | 如何选择 |
|---|---|
| `factory!` | 传入可导入的同步函数 `build(device: str, capacity: int)` 或其可信路径。actor 绑定 GPU 后按顺序传入两个位置参数，即本地设备 `cuda:0` 和槽位数。请在工厂内初始化仿真器。 |
| `num_envs_per_worker!` | 必填正整数。总槽位数为 `environment_gpus × num_envs_per_worker`，限制同时活跃的会话数。GRPO 批大小和 rollout 并发上限单独设置。省略 `workers`。 |
| `batch_wait_seconds=0.002` | 等待时间须有限且非负，设为零时不等待。队列满或首个请求到期时，将兼容的请求组批。 |
| `require_session_score=True` | 必须保持开启。`RLConfig.rubric` 仍需传入 `FunctionRubricConfig`。奖励取自校验通过的会话分数。评分缺失或无效按基础设施错误处理。 |

**适配器约定。** 实现 [`VectorEnv`](../../titaninfra/rl/environments/vector.py)，
设置 `supports_partial_steps=True`，按请求中的槽位顺序返回结果。
未列出的槽位须保持原状，包括时钟和随机数状态。

- `reset(ResetBatch)` 按 `sample.sample_id` 和 `sample.metadata` 中的非负整数
  `scene_seed`（默认 0）独立初始化各槽位。用 `ObservationBatch` 分别返回非空白的文本观察和私有状态摘要。
  每个摘要须为 64 位小写十六进制字符串。
- `step(ActionBatch)` 每条回答执行一个动作。提示模型只输出由有限数值组成的非空一维 JSON 数组。
  适配器接收的形状为 `[batch, 1, action_dim]`。用 `TransitionBatch` 返回各槽位的执行步数 1、
  观察、摘要、有限的单步奖励及独立的 `terminated` 和 `truncated` 标记。
  仿真器累计分数包含最后执行的一步。若发生截断，整条轨迹不参与奖励统计和训练。
  观察只作为上下文。
  固定动作维度的适配器请声明正整数 `action_dim`。格式错误或维度不匹配时，
  服务在投递前结束会话，整组不参与训练。仿真器内部故障按基础设施错误处理。
- `close()` 等待在途工作结束后释放资源，重复调用须安全。

`max_turns` 限 1–8 轮，默认 2 轮。保持 `generator.image_inputs=False`
和 `partial_rollout.mixed_version_policy="reject"`。省略 `compaction`、
`turn_ledger`、`task_pair`、`rollout.repetition_detection` 和 `algorithm.length_penalty`。
GPU 实机执行、策略更新与发布、
从已提交组边界恢复均未验证。请勿依赖检查点还原进行中的仿真会话。

### `RLGymEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset='titaninfra.rl.gym:rl_gym_dataset'` · `factory='titaninfra.rl.gym:make_rl_gym_environment'` · `dataset_mode='fixed_batch'` · `gym=RLGymConfig()` | 路径均位于 `titaninfra.rl.gym`。由 gym 生成 `dataset_kwargs`，令 `gym.size` 等于 `num_prompts_per_step`。 |

### `RLGymConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `seed=0` · `size=2` · `arithmetic=ArithmeticConfig()` · `search=SearchConfig()` | 固定题集。初始启用算术和搜索。 |
| `decimal_arithmetic=None` · `leg_counting=None` · `word_sorting=None` · `curriculum=None` | 可选小数算术、数腿、单词排序和分级难度。改变混合比例后分任务核对得分。 |

在 `RLGymConfig` 中选择任务类型。每种启用的任务都会影响提示词分布。

| 任务配置 | 难度控制 |
|---|---|
| `ArithmeticConfig` | `expressions` 提供计算器输入，默认 `("15/60",)`。 |
| `SearchConfig` · `SearchTaskConfig` | `tasks` 提供题目，`few_shot` 提供示范。每题包含 `question`、`context` 和认可的答案 `references`。当 `query=None` 时，示范使用问题本身检索。 |
| `DecimalArithmeticConfig` | `min_num_decimal_places=3` 与 `max_num_decimal_places=3` 固定小数位数。`min_terms=2` 与 `max_terms=6` 限制项数。运算精度 `precision=12` 至少要比最多小数位数大 2。 |
| `LegCountingConfig` | 每题从 37 种动物中选取 `min_animals=3` 到 `max_animals=10` 种，每种包含 `min_instances=1` 到 `max_instances=15` 只。 |
| `WordSortingConfig` | 从 `vocabulary` 选取 `min_words=3` 到 `max_words=10` 个词，词长由 `min_word_length=3` 与 `max_word_length=12` 限制。`transformation="original"` 保留大小写，也支持 `lowercase`、`uppercase`、`randomcase`。 |
| `CurriculumConfig` | 发票任务循环使用 `levels=(1, 2, 3)`。`process_weight=0.5` 控制中间动作奖励的占比，须严格介于 0 和 1 之间。 |

### `IFEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset='titaninfra.rl.gym:if_gym_dataset'` · `factory='titaninfra.rl.gym:make_if_environment'` · `dataset_mode='fixed_batch'` · `gym=IFGymConfig()` | 同样要求题数匹配并自动序列化。数据源决定 `max_turns` 为 1 或 3。 |

### `IFGymConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `source='builtin_single'` · `split='train'` · `size=4` · `seed=0` | 可选 `builtin_single`、`builtin_multi`、`ifeval` 或 `multi_if`。保留 `heldout` 用于评测。 |

用 `RLGymConfig.enabled_tasks()` 查看启用的任务，用 `IFGymConfig.max_turns` 查看推导轮数。先确定批量再固定题集种子，保证每组恰好一题。

### `FunctionRubricConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `fn!` | 传入可信且可导入的函数，如 `math_env.reward`。工作进程从记录中读取 `examples.rl.math_env:reward`。 |

在 Python 配方中用 `from examples.rl import math_env` 导入[示例函数](../../examples/rl/math_env.py)。`rollout_fn`、`FunctionRubricConfig.fn`、`RewardTermConfig.fn` 和 `GroupTermConfig.fn` 可接收模块级函数或静态方法。函数须能接收两个位置参数。单条评分接收样本和回答，组评分接收样本和按原顺序排列的有效候选元组。请勿传入 lambda、闭包、绑定方法或启动脚本 `__main__` 中的函数。

配置校验只检查已加载的定义，不调用函数。保存和分发时使用 `module:qualname`。已有的可信路径也可直接使用，由工作进程导入。确保各节点能导入同一版本的模块。`dataset` 和普通消息环境的 `factory` 仍使用可信路径。[向量环境工厂](#vectorenvironmentconfig)也可直接传入可导入的函数。

### `LLMJudgeConfig`

在可信的奖励函数中构造评分器。`RLConfig.rubric` 仍使用函数或组合评分配置。把示例地址和模型换成获准使用的服务。调用 `judge(sample, completion)` 会将对话、参考答案和模型回答发给该服务。

```python
from titaninfra.config import LLMJudgeConfig
from titaninfra.rl.rubrics.llm_judge import LLMJudgeReward

settings = LLMJudgeConfig("https://judge.example/v1", "grader", api_key_env="JUDGE_API_KEY")
judge = LLMJudgeReward(settings)
```

| 字段与默认值 | 设置方法 |
|---|---|
| `base_url!`、`model!`、`api_key_env=None` | 必填 HTTP(S) 根地址和模型名。根地址可含 `/v1`，禁止内嵌凭据。鉴权时只填写环境变量名。 |
| `timeout_seconds=15.0`、`max_retries=0` | 每次请求的超时须为有限正数，重试次数为 0 到 3 的整数。最终失败时抛出 `LLMJudgeError`。 |
| `max_tokens=512`、`max_response_bytes=1048576`、`max_prompt_chars=32768` | 分别限制生成 token 数、响应字节数和提示字符数，均须为正整数。 |
| `rubric_prompt=None` | 自定义非空评分标准时，JSON 输出格式保持固定。 |

### `CompositeRubricConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `terms=()` · `group=None` · `normalize!` | 显式选择 `normalize="weight_sum"`。至少设置一个回答评分项或一个组评分器，函数路径不可重复。 |

### `RewardTermConfig` · `GroupTermConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `fn!` · `weight!` | 前者逐条评分，后者比较同组回答。权重为有限正数，按权重和归一化。 |

采样服务按原顺序将筛选后的同组候选传给 `GroupTermConfig.fn`。
即使剩余数量小于 `group_size`，也只按实际输入逐条返回分数。没有候选时不调用。

## 3. 目标函数

一题两答时，合格回答得分不同才给 GRPO 提供学习信号。想增加题目多样性就调大 `num_prompts_per_step`，想让同题多答就调大 `group_size`。所有目标函数都需要这两个参数。除 PPO 允许每组一个回答外，其余至少两个。

### `GRPOConfig` · `PPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `clip_epsilon!` · `kl_coef!` | 对称重要性比率裁剪幅度取正数，如 0.2。KL 系数必须显式设成 0。 |
| `normalize_advantage!` · `advantage_epsilon!` · `loss_reduction='sequence_mean'` | 组装 `RLConfig` 时显式选择 `token_mean`。标准化时用正的 epsilon 给分母设下限。 |
| `num_loss_chunks=1` | 分块执行输出投影和损失，降低 logits 显存峰值。块数必须整除 `train.seq_len`，GSPO 固定为 1。请实测额外调用开销。保持 `train.chunked_loss=False` 和 `train.loss_num_chunks=1`。只有归档读取器会重置旧版未生效的训练字段，保留算法实际使用的块数。 |
| `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | TIS 重算旧策略分数，R3 复用专家选择，`ppo_clip` 声明对滞后样本使用比率裁剪校正。 |

### `GRPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='grpo'` · `length_penalty=None` | 按题目做组内中心化。可选长度惩罚只改变训练优势。 |
| `max_candidate_groups=None` | 默认只抽一轮。需要补采时，填大于 `num_prompts_per_step` 且不超过其两倍的整数，最多再抽一轮。 |

在现有 GRPO 配方上，使用 `SyncConfig`、单轮 `FunctionEnvConfig`、`dataset_mode="stream"`
和 `FunctionRubricConfig`，保持 `length_penalty=None`，再一起修改目标组数与补采上限。

```python
config = config.model_copy(update={
    "algorithm": {"num_prompts_per_step": 4, "max_candidate_groups": 6},
    "train": {"global_batch_size": -1},  # 清除旧配方的显式批量。
})
```

先按原始顺序读四题。三组有效就补一题，两组或更少有效就最多补两题。
两轮使用同一策略版本，训练批量和并发上限保持不变。流尾不足时按剩余题数补采，
遇到基础设施错误则停止该步。恢复时保持采样配置一致，游标包含已拒绝的组。
在相同条件下比较每步记录的 `candidate_groups`、`refill_groups` 和每 GPU 秒参与损失计算的
token 数，再决定是否值得增加生成开销。

例如，只有一个采样工作进程，每题生成四份回答。第 5 题可能在第 1 轮补采时读到，
也可能在固定采样的第 2 轮读到。第一份回答的[请求 ID](../../titaninfra/rl/services/rollout.py)
分别为 `g1-4-0-17` 和 `g2-0-0-17`。配方种子同为 0 时，
[vLLM 客户端](../../titaninfra/rl/backends/vllm/client.py)据此算出的种子分别为
1077701758 和 836532373。两轮之间策略也可能更新。验证恢复时，分别与同一配置的
连续运行对照，核对请求 ID、种子和策略权重。即使这些都一致，回答仍可能不同。
请逐请求比对生成的 token ID、有序专家路由、奖励和损失掩码，补采请求也要核对。
再单独检查哪些组参与了更新，并比对有效 token 数和发布权重摘要。

比较成本时，按相同题数或相同墙钟时间计算，把空轮、被丢弃的回答、
发布和保存的开销都计入有效更新成本。

[Mini 配方](../../examples/rl/inkling2_mini_grpo.py) 在 `saturated=True` 时每轮先取 32 题。
对照两组都保留该开关，读取未经筛选的 OpenMath 数据。分别从头运行默认配方和
`max_candidate_groups=48` 的配方。

### `LengthPenaltyConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `free_tokens=256` · `min_delta_tokens=64` · `ramp_tokens=2048` · `max_penalty=0.2` | 正确回答以免费额度和最短正确回答长度的较大者为基准，超出最小差值后线性扣分并封顶。保持 `min_delta_tokens <= ramp_tokens`。 |

### `PPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='ppo'` · `advantage_estimator='batch_mean'` · `critic=None` | `batch_mean` 使用准入批次作为基线。切到 `gae` 时同时提供 `CriticConfig`。 |

### `CriticConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `gae_gamma!` · `gae_lambda!` | Gamma 对未来奖励折扣，Lambda 控制价值残差传播距离。要求同步、TP=PP=CP=1，关闭 TIS 和 MTP。 |
| `value_coef!` · `value_clip_eps=None` · `value_loss_reduction='token_mean'` · `value_head_init='zeros'` · `lr_multiplier=None` | 共享一次反向传播，用系数调节价值损失占比。可相对预前向结果裁剪价值变化。零初始化的价值头可以单独缩放学习率。 |

### `DAPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name!` · `group_size!` · `num_prompts_per_step!` · `ratio_clip_low=0.2` · `ratio_clip_high=0.28` | 填 `name="dapo"`。上界较宽让低概率、高优势动作有更大上调空间。要求 0 < 下界 ≤ 上界 < 1。 |
| `num_loss_chunks=1` · `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='token_mean'` · `kl_coef=0.0` · `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | 沿用 GRPO 组内基线，固定按 token 取均值，支持相同的校正和路由设置。 |

下面五种目标都用同步调度，公共字段合并列出。Kimi 需在各算法中显式传入 `expert_replay=ExpertReplayConfig(enabled=False)`。TorchTitan 0.5.0 下，后三种算法用官方 token 评分器和 [TitanInfra 损失实现](../../titaninfra/rl/backends/policy_gradient.py)，反向传播时对重要性权重停止梯度。

### `DrGRPOConfig` · `GSPOConfig` · `CISPOConfig` · `IcePopConfig` · `DPPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `kl_coef=0.0` · `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` · `num_loss_chunks=1` | 保持 KL 为零，校正和 TIS 为空，禁用回放。GSPO 只允许一块损失。 |

### `DrGRPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='dr_grpo'` · `token_normalizer!` · `clip_epsilon=0.2` · `normalize_advantage=False` · `loss_reduction='constant'` | 奖励仅中心化。固定分母为全局回答槽位数乘 `token_normalizer`，做长度对照时保持该值不变。 |

### `GSPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='gspo'` · `clip_epsilon=0.0003` · `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='sequence_mean'` | 对每条完整回答裁剪一个几何平均比率。要求 TP=PP=CP=1 且无 MTP。改为 `token_mean` 会增加长回答权重。 |

### `CISPOConfig` · `IcePopConfig` · `DPPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='token_mean'` | 按题目中心化，可做标准化，在合格 token 上取均值。重要性权重为零的合格 token 仍计入分母。 |

### `CISPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='cispo'` · `max_ratio=2.0` | 限制当前策略与行为策略的概率比，同时保留梯度。 |

### `IcePopConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='icepop'` · `ratio_mask_low=0.5` · `ratio_mask_high=5.0` | 区间外梯度置零。闭区间必须包含 1。 |

### `DPPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='dppo'` · `divergence_threshold=0.2` · `max_ratio=5.0` | 概率沿优势方向变化过大时丢弃该 token，其余 token 使用有上限的概率比。 |

### `TISConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `cap=2.0` · `replace_denominator=True` | 限制冻结旧策略与行为策略的比率，可用冻结旧策略分数替换 PPO 分母。要求 TP=CP=PP=1，禁用 GAE 和 MTP。 |
| `sequence_mask='none'` · `seq_low=0.5` · `seq_high=2.0` · `mask_low=None` · `mask_high=None` | 序列级 `geometric` 检查双侧，`upper_only` 只查上界。token 级必须同时给出低于 1 和高于 1 的边界。 |

### `ExpertReplayConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `enabled=False` · `record_artifacts=False` | 左列是独立对象的默认值。组装 `RLConfig` 时省略 `enabled`，Kimi-VL-A3B 和 Mini 会自动开启 R3。Kimi 图像输入须显式关闭 R3。`record_artifacts` 只控制是否保留完整路由数据。 |
| `num_hidden_layers=27` · `top_k=6` · `num_experts=64` · `loop_start=None` · `loop_end=None` · `loop_passes=None` | Kimi 包含首个稠密层。Mini 请省略拓扑字段。第 6 到 17 层（从 0 编号）循环 3 次，24 个物理层共访问 48 次，每次保留 128 个专家中按序选中的 8 个 ID。 |

`ExpertReplayConfig.resolve_policy(model)` 补全省略的路由设置。`from_model_config()` 接收含逐层定义的已解析模型结构。`num_route_layers` 统计实际访问次数，含重复访问。

`decode_routed_experts(value, *, rows, spec)` 校验 base64 编码的 `.npy`。单轮 `rows` 等于提示长度加采样长度减一。返回的 `RoutedExpertsArtifact` 保存不可变的 `data`、`shape`、`dtype`。`to_numpy()` 每次产生新的只读数组。Kimi 应为 `(rows, 27, 6)`，Mini 应为 `(rows, 48, 8)`。保留访问顺序及每次访问的 top-k 顺序。非法响应抛出 `VLLMResponseError`。

## 4. 采样

### `RendererConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `family='kimi_vl'` · `reasoning_effort=None` · `system_instruction=None` · `image_budget=None` | `kimi_vl` 要配套使用对应分词器。系统指令会改变提示内容。推理强度限 Mini。`image_budget` 和 `image_prompt_limit()` 仅供受控渲染探针使用，RL 训练拒绝图像预算。 |

### 内置预测头的单轮文本渲染

在 `RendererConfig` 中指定与模型完全一致的家族。例如 DeepSeek V3 设置
`renderer=RendererConfig(family="deepseek_v3")`。关闭 `RLConfig.speculative` 的对照组
也用同一渲染器。省略 `generator.stop_token_ids` 时使用已核对的分词器停止规则，
显式指定时须与下表的顺序和值一致。

| 模型 | `renderer.family` | 停止 ID |
|---|---|---|
| DeepSeek V3 | `"deepseek_v3"` | `(1,)` |
| DeepSeek V4 | `"deepseek_v4"` | `(1,)` |
| Qwen3.5 稠密和 MoE | `"qwen3_5"` | `(248046, 248044)` |

使用单轮 `FunctionEnvConfig`。每条样本可有一条系统消息，随后必须有一条用户消息，
内容均为非空文本。系统消息写在样本中，省略其他渲染选项，不使用图片、工具、
历史对话或消息掩码。

Qwen3.5 纯文本 RL 不发布视觉权重。省略 `train.freeze_params` 时，会在规划和构建
优化器之前将它设为 `["vision_encoder"]`。显式设置时必须完全一致，关闭 MTP 的
对照组也适用。DeepSeek V3 和 V4 没有视觉编码器，请省略视觉冻结规则。

### Qwen3 对话 GRPO

使用 **对话版** `Qwen/Qwen3-0.6B` 的原始分词器、模板、生成配置和单个 BF16
`model.safetensors` 文件。Base 版使用不同的停止规则。设置
`model.name="qwen3/0.6B"` 和 `renderer=RendererConfig(family="qwen3")`，
省略其余渲染选项。

- 使用同步纯文本 GRPO，训练和生成各占一张 GPU。并行度都设为 1。关闭专家路由回放、MTP 和流式训练。
- `generator.base_url` 仅接受 `http://127.0.0.1:PORT` 或 `http://localhost:PORT`。请将 `PORT` 换成可用端口，例如 `18090`。托管服务监听 `127.0.0.1`。
- 用 AdamW 训练全部参数，采用 BF16 计算、FP32 参数、`attn_backend="varlen"`、`attn_mask_type="block_causal"` 和 `compile=False`。关闭 LoRA 和 CPU 卸载。
- 生成端设置 `generator.stop_token_ids=(151645, 151643)`、`enforce_eager=True`、`enable_prefix_caching=False` 和 `async_scheduling=False`。`rollout` 使用 `processed_logprobs`、`top_p=1.0` 和 `top_k=0`。通过 NCCL 发布 BF16 权重，设置 `verification_mode="full"` 和 `full_checksum_mode="stock"`。

使用原有组件时，两端的替换记录都为空。下例只检查融合 SwiGLU，请将 [`model.kernels`](config.md#kernelconfig)
设为 `KernelConfig(overrides=(FusedSwiGLU(),))`。先确认预检计划、训练端 `run.json`
和生成端日志来自同一次运行的同一次尝试。传入完整的 `generator_kernel_request`
事件 JSON 和本次运行的预期策略版本。单条 `generator_kernel_verified` 快照缺少前后对照。

```python
from titaninfra.planning.resolution import RuntimeReceipt

def inspect_pair(plan, config, trainer_run, event, expected_version):
    observed = RuntimeReceipt(
        rank=0, recipe_sha256=plan.recipe_sha256,
        kernel_overrides=trainer_run["kernel_overrides"],
        generator_replica=0, generator_policy_version=expected_version,
        generator_kernel_overrides=event,
    )
    comp = plan.explain(rl=config, observed=observed).compilation
    return comp.kernel_overrides[0], comp.generator_kernel_overrides[0]
```

训练 rank 0（`cuda:0`）和生成副本 0 分别判定，缺少证据的一端保持 `pending`。
训练端核对绑定。生成端在每个版本首次完成请求时检查全部 28 层的调用增量。
请用 `request_id` 区分探测请求。并发请求可能共用一次读回，`calls` 统计该区间的增量。
恢复后请使用恢复版本对应的新事件。

### `RolloutConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `max_prompt_tokens!` · `max_response_tokens!` · `logprobs_mode!` · `seed!` | 设置正整数上限和 `processed_logprobs`。Kimi Instruct 示例为 1,024 + 7,168 = 8,192。采样种子与数据种子分别固定。 |
| `temperature=0.5` · `top_p=1.0` · `top_k=0` · `effort=None` | 温度取 0.01–2。保持完整采样支持集（`top_p=1`、`top_k=0`）。Kimi 省略推理强度。 |
| `repetition_detection=None` · `message_mask=None` | `RepetitionDetectionConfig` 指定 `min_pattern_size`（0 表示一个 token）、`max_pattern_size`、至少为 2 的 `min_count` 和负的 `reward`。只将检测参数发送给 vLLM。通过 `history_scope`、`type_overrides`、`supervise_only` 选择监督范围，见[监督范围](rl.md#rollout-监督范围)。 |

缩短回答时只需修改 `rollout.max_response_tokens`。其余采样设置保持不变，
`generator.max_tokens` 会随之重新推导。如果同一次更新还显式传入了冲突的
`generator.max_tokens`，会引发 `ValidationError`。

```python
# Continue with the single-turn GRPO config from the Kimi-VL script.
trial = config.model_copy(update={"rollout": {"max_response_tokens": 4096}})
assert trial.generator.max_tokens == trial.rollout.max_response_tokens == 4096
assert trial.rollout.max_prompt_tokens == config.rollout.max_prompt_tokens
```

`RolloutConfig.apply_to_generator()` 将采样项复制到新的服务配置。根配方会先校验显式提供的对应值。缩短上限可能提高截断率，改变准入组。除了生成速度，还应比较准入回答数和每小时更新次数。

### `RLGeneratorConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `base_url!` · `request_timeout_seconds=30.0` · `weight_request_timeout_seconds=None` | 设置可访问的 HTTP 根地址。为每个副本分配一个连续的 HTTP 端口。HTTP 和 NCCL 端口范围不能重叠，末端都不能超过 65535。HTTP 时限不能短于环境时限，`None` 关闭生成时限。全模型读回校验单独设超时。 |
| `max_model_len=None` · `max_tokens=256` · `temperature=0.5` · `top_p=1.0` · `top_k=0` · `seed=None` · `repetition_detection=None` | 未指定上下文时按 2,048 处理，此处显式设为 8,192。其余采样参数省略时继承 `rollout`，显式冲突会报错。 |
| `policy_version=0` · `expected_weight_version=None` · `stop_token_ids=()` | 起始版本为 0，显式设置服务端标签 `"default"`。停止 ID 必须匹配分词器，链接的 Instruct 示例为 `(163586,)`。 |
| `max_num_seqs=None` · `max_num_batched_tokens=None` | 预留 KV 缓存空间。调度 token 总数至少覆盖每个有效序列一个 token。提高并发时同时观察缓存压力和吞吐量。 |
| `enforce_eager=True` · `async_scheduling=False` · `enable_prefix_caching=False` · `cache_salt=None` | 开启 R3 时省略前缀缓存开关会自动启用缓存，显式设置为 `False` 会冲突。共享 `cache_salt` 与 Mini R3 缓存隔离互斥。分别调整即时执行和 vLLM 调度。 |
| `enable_flashinfer_autotune=None` | 省略时沿用 vLLM 的优化级别。设为 `False` 可在托管服务启动时跳过 FlashInfer 内核调优，设为 `True` 可在支持的硬件上启用。修改配方前，分别比较启动耗时、稳态生成吞吐和动作 token 的对数概率。 |
| `image_inputs=False` · `structured_outputs=None` | 图文 GRPO 要求 CP=1 且关闭压缩。Kimi 关闭 R3，实验性 [Mini Base 配方](rl.md#mini-base-图文-grpo) 要求有序 R3 和 DistMuon。训练不接受受限解码。 |
| [`speculative=None`](#选择推理时使用的草稿) | 默认只用目标模型。已支持的 Mini 生成服务可单独选择固定或在线草稿。 |
| `inkling2_dspark=None` · `inkling2_dspark_verify_cap=None` · `inkling2_joint_verification=False` · `inkling2_warm_target_pair_sha256=None` | 旧写法。`factory` 对应 `source="static"`，`online` 对应 `source="online"`。不要和 `speculative` 同时填写。 |
| `inkling2_single_decode_split=False` · `inkling2_r3_cache_isolation=False` | 单轮 Mini 自动推导出 R3 时，若省略隔离开关且 `cache_salt=None`，配方会开启缓存隔离。显式传入 `enabled=True` 时如需隔离，请同时显式启用隔离。隔离要求单轮 Mini 回放且关闭压缩。 |

排查超时时查看 `control_timeout_seconds` 和 `abort_timeout_seconds`。控制请求依次取请求超时、权重超时，最后回退到 30 秒。生成未设时限时，中止最多等待 30 秒。

### `VLLMConfig`

独立使用 vLLM 时选择 `VLLMConfig`。在上述设置之外，它还接受
`gpu_memory_utilization=0.85`、`enable_sleep_mode=False`、`sleep_level=1`、
`sleep_preserve_parameter_names=[]` 和 `sleep_mode_offload_cudagraph=False`。
RL 配方把适用的显存预算和保留规则放在[资源配置](#5-资源)。
用 `config.generator_for_replica(index=0)` 查看完整的 `VLLMConfig`，
包括推导出的休眠开关和 `factory_sleep_retention`。它保留原始 `base_url`，
启动器为每个副本分配实际地址。

### `StructuredOutputConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `json_schema=None` · `regex=None` · `choice=None` · `grammar=None` | 独立客户端只能设置一种约束。用 `to_sampling_param()` 查看请求。 |
| `disable_any_whitespace=False` · `disable_additional_properties=False` | 限制 JSON 空格和附加属性。语法约束会改变采样支持集，训练时保留 `generator.structured_outputs=None`。 |

## 5. 资源

为 `RLConfig.resources` 选择一种布局。每张生成卡运行一个 TP1 副本。
前 `trainer_gpus` 张卡组成[训练网格](kimi-vl-5d.md#rl-分卡算例)。
rollout worker 和并发请求槽位不额外占卡。显存占比必须严格介于 0 和 1 之间。

| 8 卡布局 | 训练卡号 | 生成卡号 | 各 vLLM 副本的显存占比 |
|---|---|---|---|
| `ColocatedGPUConfig(gpus=8)` | 0–7 | 0–7 | 全部 0.40 |
| `ColocatedGPUConfig(gpus=8, trainer_gpus=4)` | 0–3 | 0–7 | 0–3 号卡 0.40，4–7 号卡 0.85 |
| `DisjointGPUConfig(trainer_gpus=4, generator_gpus=4)` | 0–3 | 4–7 | 全部 0.85 |
| `DisjointGPUConfig(trainer_gpus=2, generator_gpus=6)` | 0–1 | 2–7 | 全部 0.85 |

在[双训练卡 GRPO 脚本](../assets/kimi_vl/train_grpo.py)构造 `config` 后插入以下代码，
可改为部分同卡，训练网格保持 EP2。用 `shared` 启动前，核对 HTTP 和 NCCL
是否各有 4 个连续可用端口，并检查显存余量。

```python
from titaninfra.config import ColocatedGPUConfig, RLConfig, SyncConfig

resources = ColocatedGPUConfig(
    gpus=4,
    trainer_gpus=2,
    device_ids=("0", "1", "2", "3"),
    sleep_preserve_parameter_names=config.resources.sleep_preserve_parameter_names,
    max_concurrent_rollouts=config.resources.max_concurrent_rollouts,
    startup_timeout_seconds=config.resources.startup_timeout_seconds,
)
shared = config.model_copy(update={"resources": resources, "schedule": SyncConfig()})
assert shared.resources.allocated_gpu_count == 4
assert shared.resources.generator_gpus == 4
assert shared.generator_for_replica(0).gpu_memory_utilization == 0.40
assert shared.generator_for_replica(2).gpu_memory_utilization == 0.85
assert shared.generator_for_replica(2).enable_sleep_mode
restored = RLConfig.model_validate_json(shared.model_dump_json())
assert restored.resources.trainer_gpus == 2 and restored.resources.is_colocated
```

### `ColocatedGPUConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `placement="colocated"` · `gpus=8` · `trainer_gpus` | 生成使用全部 `gpus` 张卡。省略训练卡数时，修改和重载后仍随 `gpus` 变化。显式设置会固定训练卡数，取值为 1 至 `gpus`。 |
| `shared_gpu_memory_utilization=0.40` · `dedicated_gpu_memory_utilization` | 前几张训练卡使用共享显存占比。其余生成专用卡默认 0.85。全部同卡时省略专用卡预算，显式传入无效预算会报错。vLLM 占比不能限制训练显存峰值。 |
| `sleep_level=1` · `sleep_mode_offload_cudagraph=False` | 训练前所有副本一起休眠，包括余下的生成专用卡。发布权重时一起唤醒。卸载 CUDA 图要求 `generator.enforce_eager=False`。二级休眠要求 Mini factory DSpark、全量校验，且保留参数列表必须为 `["visual.*", "draft.*"]`。 |
| `release_trainer_cache_before_generator_start=False` | 可在加载 vLLM 前释放训练端暂时不用的缓存块。仍在使用的张量继续占用显存。 |

### `DisjointGPUConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `placement="disjoint"` · `trainer_gpus=4` · `generator_gpus=4` | 两个数量都必须是正整数。训练卡之后的设备分给生成端。生成副本常驻，省略休眠级别和图卸载参数。 |
| `environment_gpus=0` | 使用 [`VectorEnvironmentConfig`](#vectorenvironmentconfig) 时须设为正整数。生成卡之后的专用环境卡各运行一个 actor。指定 `device_ids` 时须包含三类设备。其他环境须为零，导出时省略该字段。 |
| `dedicated_gpu_memory_utilization=0.85` · `trainer_post_step_cache_release_free_fraction=None` | 所有副本使用专用卡预算。输入策略版本大于零时，更新后可按可用显存阈值释放未使用的缓存块，再发布权重。 |

### 两种布局共用的参数和检查

[Kimi 数学示例](../../examples/rl/kimi_math.py)和[数格子示例](../../examples/rl/kimi_vlm_grpo.py)
用逻辑卡 1、2 训练，卡 3 生成。编号从 0 开始，选到卡 3 需要四张卡可见。
如果只分配到三张卡，在规划和启动前用
`config = config.model_copy(update={"resources": {"device_ids": None}})`
改为按分配顺序选卡。此时卡 0、1 训练，卡 2 生成。

| 参数与默认值 | 如何选择 |
|---|---|
| `device_ids=None` | 默认按分配顺序选卡。手动提供时，必须恰好包含 `allocated_gpu_count` 个互不重复的数字字符串。启动时在作业获配的设备内解析逻辑编号，保留指定顺序。共享卡只计一次。 |
| `sleep_preserve_parameter_names=[]` | 发布策略时保留推理端的冻结参数，分卡时同样需要。Kimi-VL 使用 `["vision_tower.*", "multi_modal_projector.*"]`，常规 Mini 使用 `["visual.*"]`。 |
| `rollout_workers=1` · `max_concurrent_rollouts=8` · `max_concurrent_rollout_groups=1` · `global_rollout_pool=False` | 两组并发、每组 4 条回复，需要 8 个独立请求槽位。若有两个生成副本，每个副本分得 4 个槽位。全局请求池要求一个 worker，每副本的 `max_num_seqs` 至少等于请求上限除以副本数后向上取整。 |
| `trainer_cache_release_free_fraction=None` · `trainer_tail_cache_release_free_fraction=None` | 输入策略版本大于零时，在更新前或多个微批中的最后一个微批前检查可用显存，后者限同步 GRPO、PP=1。所有可用显存阈值必须严格介于 0 和 1 之间。释放缓存可能让对应 rank 同步等待。 |
| `startup_timeout_seconds=600.0` · `shutdown_timeout_seconds=120.0` | 为加载模型和关闭进程预留时间。 |
| `checkpoint_hash_workers=4` · `checkpoint_prefetch_depth=0` | 在绑定任务对、启用 MTP 或使用 DistMuon 时，可设置 1–16 个校验线程。预取深度为 0–4 的整数。深度为 0 时在每个分片内顺序读取。正值启用每个活动分片的 8 MiB 块预取。其他 RL 配方须保留这两项的默认值。 |

启动前查看 `resources.is_colocated`、`resources.allocated_gpu_count` 和
`resources.gpu_memory_for_replica(index)`。副本下标从 0 开始。
启动后核对实际分卡顺序、训练进程数和各副本预算，检查休眠及唤醒事件，
再确认下一轮采样使用刚发布的策略版本。

切换布局时传入新的配置对象。序列化的资源映射必须保留 `placement`。
只对已核验的历史配置使用 `RLConfig.from_manifest`，保留原始摘要。
旧任务若曾在同卡上同时常驻训练和生成模型，就无法切到休眠布局续训。
请明确选择布局并开始新任务。

### 调整请求顺序前检查采样容量

从 `titaninfra.config` 导入 `preflight`，用拟申请的 `ClusterConfig` 实例 `cluster` 查看
`preflight(rl=config, cluster=cluster).require_valid().inputs.rollout_capacity`。
分别核对生成副本数 `serving_replicas` 和采样进程数 `rollout_workers`。
单次训练采样中，最多同时启动的组数 `ready_groups` 为
`min(num_prompts_per_step, max_concurrent_rollout_groups)`，请求上限 `request_limit`
取自 `resources.max_concurrent_rollouts`。

每个托管的 vLLM 副本用解析后的 `max_num_seqs` 限制 HTTP 生成线程数。
线程按需启动，更新权重后继续复用。取消和控制请求走独立通道。
单独调高线程上限不会增加获准采样的请求数或服务端的 token 预算。

使用全局请求池时，若 `ready_groups * group_size > global_credits`，
`credit_backlog_possible` 就为真。例如，两组各生成 4 条回复，共有 6 个请求槽位，
两个副本各分得 3 个（`credits_per_replica`），可能有 2 个请求等待。
若有 8 个槽位，全部请求都能同时获准启动。只有实际观察到请求等待槽位时，才值得尝试调整顺序。
使用独立请求池时，`global_credits`、`credits_per_replica` 和 `credit_backlog_possible` 均为 `None`。

这项估算假定所有请求都开启新会话且同时就绪，未计入会话绑定副本、工具调用、异步重叠、
实际显存占用和服务端排队。还要核对每个引擎的 `max_num_seqs`、
`max_num_batched_tokens`（`None` 沿用服务端默认值）和 `max_model_len`，
以及采样的 `max_prompt_tokens` 和 `max_response_tokens`。

在托管运行中，如果同步 GRPO 使用单轮函数环境并设置了采样种子，每个采样
worker 会根据批次序号、输入位置和组内序号确定逻辑请求 ID。比较采样种子或
断点恢复时，请固定 `rollout_workers`。同一逻辑请求可以由不同推理副本完成。
取消后，只有本地任务都已退出，控制器才允许按原顺序重试相同输入。如果仍有
远端调用可能在执行，请在关闭作业后从最后一个已提交的检查点恢复。

### `VLLMWeightConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `backend='nccl'` · `transfer_dtype='bfloat16'` · `nccl_base_port=29500` · `sparse_cpu_offload=True` | 稠密 NCCL 传输 BF16 张量。每个副本预留一个连续端口。`sparse_nccl` 要求 PP=CP=1，稀疏快照可占用主机锁页内存。 |
| `verification_mode='full'` · `full_verify_interval=20` | 间隔取正整数。`full` 每次完整读回。`sampled` 在启动、恢复、周期边界和最后一次更新完整校验，其余更新轮换抽样。每次更新仍发布权重。 |
| `full_checksum_mode='stock'` | `stock` 使用 vLLM 原生校验。`profile` 对阻塞读回计时。`pinned` 让 GPU 到主机的复制和哈希计算重叠。`paired` 还允许每个 worker 多用一个 CPU 线程，并行计算两个不同权重键的摘要。后三种模式均要求 `verification_mode="full"`。 |
| `full_checksum_buffer_mib=None` | 仅 `pinned` 和 `paired` 可设置**单块**缓冲区大小，单位为 MiB，取 1–64 的整数。两种模式下每个 worker 使用一条 CUDA 复制流和两块主机锁页缓冲区，每块默认 16 MiB，合计 32 MiB。 |
| `match_inkling2_hf_export_dtypes=False` | 混合导出精度仅适用 Mini 稠密传输。 |

如需启用 `paired`，在启动控制器前修改现有配方。使用抽样校验时保留 `stock`。

```python
weights = config.weights.model_copy(update={
    "verification_mode": "full",
    "full_checksum_mode": "paired",
    "full_checksum_buffer_mib": 16,
})
config = config.model_copy(update={"weights": weights})
```

全量校验按原始字节顺序为目标模型的每个权重键计算 SHA-256。`paired` 串行处理未配对的片段。
两种缓冲模式遇到 CPU 张量、空张量、非连续张量或其他不满足条件的张量时，逐个阻塞读回。
扫描失败会报错，不会改用 `stock` 重试。可在 `full_checksum_worker` 日志中查看
`paired_batches` 和 `paired_bytes`，确认实际配对的批次数和字节数。

## 6. 调度

先分卡，再选择调度。`config.physical_schedule` 返回资源布局决定的控制器执行方式，
取值为 `ScheduleMode.COLOCATED_SLEEP` 或 `ScheduleMode.STATIC_DISJOINT`。
RL 中采样和训练的重叠方式与模型流水线并行度 `model.pp` 独立。
建议从 `SyncConfig()` 开始。Mini 只支持同步 GRPO 和稠密 NCCL，
其他模型和目标也需分别满足相应约束。

| 调度 | 全部或部分同卡 | 分卡 | 可以重叠的工作 |
|---|---|---|---|
| `SyncConfig()` | 可以 | 可以 | 采样和训练交替进行 |
| `PipelinedConfig(max_policy_age=0, overlap="dcp_save")` | 可以 | 可以 | 采样仅与上一次检查点写入重叠 |
| `PipelinedConfig(max_policy_age=1, overlap="train")` | 拒绝 | 可以 | 训练时提前采样一批 |
| `AsyncConfig()` | 拒绝 | 可以 | 有界 FIFO 采样，同步发布前等待进行中的请求结束 |

### GRPO 调度与打包

常规单轮 GRPO 先用配方的题数、每题回答数和上下文长度，选择
`SyncConfig()`，保持 `max_candidate_groups=None`。在这种配置下，
**每轮采样结束后，有训练信号就更新一次，最后一行没装满也能训练。**

例如，每轮 4 题、每题 4 答，共 16 个采样槽位。假设前三题的回答在各自组内
奖励都相同，第四题有一条截断，另外三条的奖励为 1、0、1。关闭长度惩罚时，
先排除截断回答，再计算组内优势。这轮只用第四题的三条回答更新。
`token_mean` 的分母是三条回答中实际参与损失计算的动作 token 总数。
提示和图像占用输入容量，填充和空行不贡献损失。

| 观察到的现象 | 优先检查 |
|---|---|
| 有效回答很少 | 按来源看抽题数、有效组数、截断率和奖励分布。单轮函数环境满足[补采条件](#grpoconfig)时，可对照一次有上限的补采，把额外生成时间计入成本。 |
| 回答短，填充多 | 在支持的块因果 FlexAttention 配方中，`max_num_documents=None` 允许多条轨迹共用一行，`1` 限制为一条。固定同一批动作，分别测试合并打包和[裁剪右侧填充](#mini-grpo)。`packed_trim_alignment` 默认是 `None`，兼容时可试 `128`。裁剪会关闭固定训练图。 |
| 少数慢题拖住训练 | 兼容的分卡文本配方可比较[异步分组](#asyncconfig)与[流式反传](#streamtrainingconfig)。前者限制慢组能被后续组超越的范围，后者允许就绪组提前累积梯度。检查策略版本差和丢弃量。 |

当前 Geometry3K 图像消息配方不支持上述补采、异步分组或流式反传。
优先保持题序、采样预算和每次更新的轨迹不变，分别比较打包布局和采样并发。
在线吞吐用已提交的有效动作 token 总数除以包含生成、空轮、拒收和发布的
实际耗时，同时比较每次有效更新的 GPU 秒数和同一验证集的正确率。

启动前用 `plan.explain(rl=config)` 核对配置。`rl_batch.update_target`
说明何时更新，`rl_execution.denominator` 说明损失如何归一化，
`compilation.aligned_widths` 列出允许的执行宽度。实际宽度和有效 token 数
要从运行记录读取。

### `SyncConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | 出现零方差警告时检查评分与截断。限制连续无更新的采样次数。 |

使用流式数据时，已提交的空轮仍会消耗题目，推进 `step_serial` 和 `data_cursor`，
策略版本保持不变。如果该版本已有检查点，后续空轮可能使 `rl_state.json`
中的游标领先于模型检查点内的游标。恢复时请同时保留这两份记录。
同步训练恢复时，系统核对两份记录，用 `step_serial` 的差值还原上次更新后的连续空轮数。
关闭补采时同样适用。重启会保留计数。例如，上限为 8 时，第 9 个连续空轮会停止训练。
一旦成功更新，计数就归零。

例如，关闭补采，每轮抽取 4 道题。第 1 轮在游标 4 保存策略 v1。
若第 2 至 4 轮均为空轮，最新提交的游标为 16，连续空轮数为 3。
恢复后第 5 轮从第 17 道题开始，仍使用 v1。清单中的 `index=4`，
首个组的 ID 为 `g5-0`。查找记录时用抽次索引，用 `policy_version`
核对生成回答的权重版本。

调高连续空轮上限前，先检查采样状态统计。若多次出现 `error_infra`，请查看生成服务日志。
生成器在处理请求时一旦确认自己管理的 vLLM 进程已退出，即使退出码为 0，
也会在提交该轮之前中止。仅凭一次连接错误无法判定进程已经退出。

### `PipelinedConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode=ScheduleMode.PIPELINED` · `max_policy_age=0` · `overlap='dcp_save'` | 版本差 0 配 `dcp_save`。版本差 1 配 `train`，要求 `off_policy_correction="ppo_clip"`、分卡并关闭固定评测。 |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | 做调度对照时保持空步和警告阈值与同步基线一致。 |

### `AsyncConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `window_size=2` · `max_policy_age=1` · `stale_policy='wait'` · `max_consecutive_empty_steps=8` | 使用分卡和 PP=1。`wait` 将 `effective_window` 限于设定窗口和版本差加一中的较小值。`drop` 丢弃过期工作，`correct` 要求显式校正或 TIS。统计未用于训练的生成量。 |

设置 `group_mode=True`（默认 `False`），按符合条件的 GRPO 组数凑齐一次更新。
此时要求 `stale_policy="drop"`，且 `max_policy_age` 为 0 或 1。
即使把选中的组整批送入训练，也要满足[流式训练](#streamtrainingconfig)对模型、数据和算法的限制。

| 分组模式参数 | 作用 |
|---|---|
| `windowed_fifo_batches=1` | 从最早的待处理组起算，在一个提示批次内选择就绪组。调大这个正整数可扩大范围，设为 `None` 可选择缓冲区内任意就绪组。 |
| `max_lookahead_groups=None` | 发布前默认可以用满缓冲区。设为非负整数，限制一次更新之外可提前启动的组数，减少可能过期的采样。拒收组立即释放名额。 |
| `checkpoint_prefetch_groups=0` | 启用权重保存后，在非末次保存时最多为下一次更新预留这些提示。权重发布并验证后，采样可与保存并行。训练仍须等到检查点保存完成。 |

例如，每次更新需要 16 个提示，`window_size=2` 时缓冲区可容纳 32 组。
若设 `max_lookahead_groups=4`，常规采样最多同时占用 20 个组名额。
检查点预取的上限单独计算，取一次更新的组数和缓冲区剩余容量中的较小值，本例为 16 组。

### `StreamTrainingConfig`

设置 `RLConfig.stream_training` 后，训练器会在同一个冻结策略版本下，
按已准入的采样组累积梯度。省略此项时一次训练整批。流式训练对所有
参与组使用同一个全局 loss token 分母，并在步末执行一次优化器更新。

| 参数与默认值 | 如何选择 |
|---|---|
| `dispatch="serial"` | 选组结束后，按 `groups_per_batch` 依次训练。 |
| `dispatch="early"` | 选组尚未结束时，提前处理已凑齐的固定大小批次。 |
| `dispatch="adaptive"` | 就绪组达到门槛且训练器空闲时，依据当前到达进度和已观察到的训练耗时决定开始反传还是继续等待。 |
| `groups_per_batch=1` | 控制 `serial` 和 `early` 的批次大小。对 `adaptive`，它是考虑提前反传所需的最少就绪组数。取正整数且不能超过 `algorithm.num_prompts_per_step`。 |
| `ready_window=None` | 同步的 `early` 或 `adaptive` 可指定窗口。省略时严格按题目顺序处理。设为正整数后，从首道未完成题起算，窗口内已完成的组可提前处理。窗口大小不能超过每步题数。 |

使用分离的训练和生成 GPU、文本输入、token-mean GRPO 与 TP=PP=CP=1。
支持单轮函数环境以及无上下文压缩的多轮消息环境。关闭 TIS、MTP、
消息掩码和候选补采。启用流式训练时，还须在 RL 诊断配置中将
`train.logging.rl.parity.mode` 设为 `"off"`，并关闭 `logprob_ulp`、
`block_metrics`。

在符合这些条件的同步配方中，为现有配置添加流式训练设置。

```python
from titaninfra.config import StreamTrainingConfig

config = config.model_copy(
    update={"stream_training": StreamTrainingConfig(dispatch="adaptive", groups_per_batch=2)}
)
```

[Kimi 固定题集配方](../../examples/rl/kimi_fixed_math.py) 接收
`dispatch="adaptive"`、`groups_per_batch=2` 和可选的 `ready_window`。
它采用同步 `fixed_batch`，每步对同一批题重新采样。使用
[异步分组模式](#asyncconfig)时，设 `dataset_mode="stream"`，
省略定期评测并保持 `ready_window=None`。允许旧行为策略时，设置
`algorithm.off_policy_correction="ppo_clip"`。同步调度按已结算的题数
计算进度，异步组调度按通过 FIFO 选组与策略年龄检查后选中的组数计算。

Kimi 基准的固定题集 profile 设 `"dispatch": "adaptive"`，异步 profile 设
`"mode": "async-adaptive"`。两者都接收 `groups_per_batch`，只有固定题集
profile 可设置 `ready_window`。

自适应调度只用已成功提交的流式更新学习训练成本。它取最慢 rank 的
前后向耗时，并以 RPC 额外耗时和打包的填充比例估算拆批成本，再按
当前这一步的进度估算剩余等待。本步不足两次进度观测时，可沿用上一次
流式提交的平均组间隔（`stream/progress_interval_s`）。
在两项估计都可用前，如果还有题组需要
等待，就按 `groups_per_batch` 启动一批就绪组。估计可用后，预计能
重叠的时间超过拆批成本时，一次发送当前可提前处理的全部就绪组。
有新组到达或正在运行的反传结束时，会重新判断。

每次有效更新可查看 `stream/adaptive_decisions`。

| 决策 | 实际行为 |
|---|---|
| `cold_start` | 按固定组数门槛发出一批。 |
| `dispatch` | 根据成本估计发出当前可提前处理的就绪组。 |
| `wait` | 暂存就绪组，等下次判断。 |
| `flush` | 已启动提前反传，选组完成后发送剩余组。 |
| `whole` | 选组完成前未启动提前反传，最终一次训练整批。 |

流式更新还可用 `stream/early_group_ids`、`stream/early_backward_intervals`
和每个 rank 的 `stream/dispatches` 核对最终参与训练的组。在同负载的
对照里，比较实际重叠、已提交 loss tokens/s 和每次有效更新的 GPU 秒。
预计节省时间是调度用的估计值。

## 7. 核验

### `StabilityConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode='strict_native'` · `max_abs_logprob_diff!` · `max_k3_kl!` | 为最大绝对对数概率差和 K3 KL 提供有限非负阈值。`RLTrainer` 只接受 `strict_native`。独立[漂移检查器](../../titaninfra/rl/diagnostics/stability.py)需要实测值，配置阈值本身不产生读数。 |

### `RolloutTestConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `sample_count=16` · `max_accuracy=0.99` · `max_truncation_rate=None` | 可选冻结策略预检。准确率或截断率达到设定阈值即拒绝。题数须为每批题数的倍数，`fixed_batch` 必须正好一批。 |

RL 采样预检和在线评估时，任一轮以 `finish_reason="length"` 结束，或轨迹状态为
`truncated_max_length`、`truncated_max_turns`、`truncated_prompt_too_long`
之一，都要排除整条轨迹。首轮提示过长（`first_prompt_too_long`）属于单独的拒绝情形。
准确率以成败已知的有效回答数为分母，截断率以尝试次数为分母。不能仅凭奖励值推断成败。
若全部轨迹都被截断，准确率和平均奖励均不可用。
预检窗口全部截断时，训练会在首次更新前停止。`EvaluationConfig` 固定题目，每次重新生成 RL 轨迹。
即使分数不可用，记录仍保留全部题目 ID。独立基准评测的计分分母始终包含全部题目。

### `EvaluationConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset!` · `dataset_kwargs={}` · `seed=None` · `sample_count=16` | 固定独立题集。配对采样同时指定生成端种子。不使用全局池时以整批题目评测。 |
| `interval=8` · `before_training=True` · `bootstrap_samples=10000` | 按需评测初始策略，在已提交版本的周期边界和最终版本评测。增加自助重采样次数可减少模拟噪声，但会增加 CPU 开销。 |

### `RLDiagnosticsConfig`

在 `TrainConfig.logging` 使用 `LoggingConfig(rl=RLDiagnosticsConfig(...))`。设 `LoggingConfig(enabled=False)` 可关闭以下可选监控，保留步骤和样本记录、稳定性检查和权重校验。RL 默认每次提交更新都上报标量，可通过 `metrics` 调整。

| 参数与默认值 | 如何选择 |
|---|---|
| `block_metrics=False` · `metric_queue=None` | 在 RL 配方启用分块计数。配置 `MetricQueueConfig` 可将标量导出移出控制线程，本地日志仍同步写入。每个目标默认 `max_items=64`、`max_bytes=1048576`、`timeout_seconds=10.0`。 |
| `record_rollouts=False` · `rollout_parquet=False` · `rollout_parquet_prompt_mode='full'` · `rollout_parquet_queue_size=8` | 原始 JSONL 与 Parquet 独立开关。`delta` 记录提示差量。限制等待写入的批次，并在关闭后核对交付。提示和回答按敏感数据处理。 |
| `rollout_lance=False` · `rollout_lance_queue_size=8` | 独立记录采样轮次、图像和实际训练掩码，不依赖 JSONL 或 Parquet。启用专家回放（R3）时拒绝开启。队列至少容纳一轮。队列满时记录缺口，训练继续。 |
| `spec_decode_metrics=False` | 为每条记录的 DSpark 生成请求采集草稿接受计数。开启日志时，须设置 `generator.speculative` 启用 DSpark，并启用 `record_rollouts` 或 `rollout_parquet`。 |
| `parity=RolloutParityConfig()` · `logprob_ulp=False` · `weight_ulp_sample_size=1024` · `record_gae_evidence=False` | 区分阻断更新的 token 一致性检查、对数概率诊断和服务权重抽样。GAE 证据只在 critic 路径逐 rank 写入价值目标。 |
| `packed_extent_shadow=False` | GRPO 关闭 TIS、TP=CP=PP=1 后可估算填充开销。仅观察时不会缩短训练行。 |
| `inkling2_forward_probe=False` · `inkling2_router_probe=False` · `inkling2_mix_probe=False` | 限确定性 Mini MTP 和 R3。按前向、路由、混合顺序启用。设备复制和同步会干扰计时。 |
| `inkling2_mtp_loss_probe=False` · `inkling2_muon_runtime_probe=False` · `inkling2_muon_expert_probe=False` | Mini 验收探针。MTP 独立重算交叉熵。运行时探针要求 DP8/EP8 且 `muon_ns_inductor_deterministic=False`。专家探针依赖前向探针。 |

Lance 将原始输入和图片保存在当次运行的 `rollout-lance/` 下，请限制访问权限。
训练提交后仍可能写入失败。退出后检查 `manifest.json` 中 `rollout_lance` 的
`complete`、`lost_steps` 和 `errors`，只回放交付完整的记录。

任一原始轨迹导出开启时 `needs_rollout_groups` 为真。`logging.diagnostics.resources` 下 `enabled=False` 默认不采样。开启后先保留 `interval_seconds=5.0`、`queue_capacity=32`、`training_memory=False` 和 `vllm_scrape=False`。抓取服务指标时用 `scrape_timeout_seconds=0.5` 和 `scrape_max_bytes=262144` 设置上限。

设置 `resources.global_rollout_pool=True` 后，开启任一轨迹导出或 `vllm_scrape`，
工作进程会用同一单调时钟记录请求到达资源池、获准执行和返回的时间。
池内等待不包括环境初始化或组调度。设置 `train.logging.enabled=False` 可关闭
这些事件和会话日志，并保留并发上限与会话路由。

RL 使用 `ResourceMonitorConfig` 观测资源，`RLConfig.resources` 单独分配 GPU。MoE 负载、奇异值、权重范数、Grain 分块指标及 [ProfilingConfig](config.md#profilingconfig) 中的性能采集仅适用于普通训练。

如果保存耗时较长，先[核对检查点各阶段用时](training-settings.md#排查-rl-检查点保存耗时)，
再决定是否调整 `resources.checkpoint_hash_workers`、`resources.checkpoint_prefetch_depth` 或保存间隔。

### `RolloutParityConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode='off'` · `max_ulp=1073741824.0` · `max_mean_abs_diff=0.05` | `native` 在优化器更新前检查最大 ULP 距离和平均绝对差。`bitwise` 拒绝任何不一致。先做同策略版本比较。 选用 `report` 时记录上述阈值的检查结果，仍拒绝错误掩码、计数和非有限值。 |
| `abs_tolerance=0.1` · `max_exceed_fraction=0.1` | 原生模式还限制绝对差超过容差的 token 占比。将观测 token 数与打包后的损失分母核对。 |

### `MTPConfig`

RL 的辅助训练只设置顶层 `RLConfig.speculative`。省略或设为 `None` 时关闭辅助训练。
嵌套的 `TrainConfig.speculative` 和旧字段 `TrainConfig.mtp` 都留空。
[生成端的草稿](#选择推理时使用的草稿)单独设置。旧配方仍可用 `RLConfig.mtp`，
`MTPConfig(raw_model_path=...)` 仍指独立草稿。恢复时保留原写法。
同一对象不能同时填写 `mtp` 和 `speculative`，即使其中一项为 `None`。

试用[内置预测头](config.md#多-token-预测)时，设置 `speculative=MTPConfig()`，
并显式设置 `algorithm.expert_replay=ExpertReplayConfig(enabled=False)`。
辅助损失和策略损失一起反传，由主优化器更新。
选择[与模型匹配的文本渲染器](#内置预测头的单轮文本渲染)。
内置头的损失缩放系数默认 `mtp_scale=0.3`，须为有限正数。检查点摘要绑定该值、
模型、渲染器、本地快照文件和函数配方。计算摘要时不会遍历输入流，恢复时请保持
数据集和函数实现不变。
生成服务和权重传输仍需单独验证。

两条路径都要求同步单轮、按 token 取均值的 GRPO、TP=CP=PP=1 和
`model.compile=False`。关闭 TIS、消息加权和打包裁剪。

训练 Inkling-2-Mini 独立草稿时，设置 `speculative=DSparkConfig(raw_model_path="/models/mini")`。
`raw_model_path` 必须是绝对路径，每个训练进程都要能读取原始 `config.json` 和 `mtp.safetensors`。
草稿使用已分离梯度的目标模型特征，草稿损失只更新草稿。策略仍正常训练，
RL 保留 `draft_only=False`。只有离线 Grain 训练可用 `draft_only=True` 冻结整个目标模型。
使用 BF16、`train.local_batch_size=1`、`train.async_checkpoint="disabled"`，
可选标准 EP 或开启有序 R3 的 DeepEP。下表适用于 Mini。

独立草稿沿用主模型的优化器类型。使用 DistMuon 时，草稿各副本只同步一次梯度，
然后在本地更新完整矩阵，辅助参数由 AdamW 更新。两组都以 `speculative.lr` 为基础，
再应用原生缩放。全局无监督时草稿步数保持不变。续训保留原优化器，
包括历史 AdamW 草稿。切换优化器时从已验证的解码器权重热启动，重新创建状态。
详见[训练设置](config.md#多-token-预测)。

Mini Base 图像 GRPO 的训练端可以使用独立草稿，生成端只用目标模型。
保留 `generator.speculative=None` 和 `packed_trim_alignment=None`。
原始 Base 快照不含草稿，需单独指定核验过的草稿目录。
策略端保留 Base 权重、图像输入和 EOS 199999。
图像路径已通过 CPU 样例，真实训练与在线服务仍待验证。

| 参数与默认值 | 如何选择 |
|---|---|
| `raw_model_path` · `draft_only=False` · `warm_start_path=None` · `warm_start_manifest_sha256=None` | `DSparkConfig` 必须提供原始草稿目录。热启动时同时指定 `export/draft` 的绝对路径和可信的 64 位小写十六进制清单摘要。 |
| `mtp_scale=0.3` · `lr=1e-05` · `beta1=0.9` · `beta2=0.999` · `eps=1e-08` · `weight_decay=0.0` · `max_grad_norm=1.0` | 缩放系数作用于草稿目标。这里的优化器和梯度裁剪只作用于草稿。 |
| `anchors_per_microbatch=4` · `anchors_per_document=None` · `anchor_chunk_size=1` | 限制采样位置和分块显存。每文档上限和块大小均不得超过微批上限。联动核对 `max_num_documents`。 |

#### 选择推理时使用的草稿

从 `titaninfra.config` 导入 `SpeculativeDecodingConfig`，将请求传给 `generator.speculative`。
是否训练草稿与生成时是否使用草稿分别设置。

- **只用目标模型**。省略请求或设置 `generator.speculative=None`。Mini Base 图像 GRPO 必须保留此项默认值。
- **固定草稿**。`SpeculativeDecodingConfig(method="dspark", source="static")` 使用已核验的原始 BF16 草稿。可以不训练草稿。即使另行训练，生成服务也始终使用原始草稿。
- **在线草稿**。`SpeculativeDecodingConfig(method="dspark", source="online")` 要求顶层 `RLConfig.speculative` 使用 `DSparkConfig`，并设置 `weights.verification_mode="full"`。每次提交后随目标模型一起发布更新后的草稿。

`SpeculativeDecodingConfig()` 默认开启固定草稿。省略 `method` 只会选择已验证的 Mini DSpark。
生成端拒绝 `method="mtp"`。`verify_cap=None` 保留每个请求最多验证 7 个候选 token 的原始设置。
可将 `verify_cap` 设为 1 到 7，训练的 7 个深度和目标模型的标准拒绝采样均保持不变。

两种模式都要求 Mini、TP=1、同步 GRPO、有序专家回放（R3）、共卡休眠和 NCCL 权重传输。
设置 `generator.enforce_eager=True`、`generator.async_scheduling=False`、
`generator.enable_prefix_caching=True` 和 `resources.sleep_level=1`。框架为各副本开启休眠。
仅固定草稿还能用 `resources.sleep_level=2`，此时必须完整校验，
并设置 `resources.sleep_preserve_parameter_names=["visual.*", "draft.*"]`。

在线草稿从 SFT 热启动时，另将 `generator.speculative.warm_target_pair_sha256`
设为配套目标模型的摘要，用于核对转换后的 HF 快照与启动时服务进程的完整权重清单。
训练端的 `warm_start_manifest_sha256` 核对草稿清单。冷启动和固定草稿都省略目标配对摘要。

旧配方可继续用 `inkling2_dspark` 选择 `factory` 或 `online`。
其余三个旧字段依次对应 `verify_cap`、`joint_verification` 和 `warm_target_pair_sha256`。
不要把四个旧字段中的任何一个与 `generator.speculative` 同时填写，即使值相同或为 `None`。

在线 DSpark 的常规目标模型全量扫描使用 [`weights.full_checksum_mode`](#vllmweightconfig)。
默认情况下，即使选择了 `paired`，安装或复查草稿时仍会用 `stock` 单独复核目标模型。
若显式设置 `generator.speculative.joint_verification=True`，从 SFT 热启动或在线发布时，
每个暂停的 worker 会在安装草稿前按所选模式扫描一次目标模型。扫描失败就停止写入草稿。
两条路径都会校验已加载的草稿权重和每个副本的回执。

测量逐请求接受率时，设置 `train.logging.rl.spec_decode_metrics=True` 并启用
[轨迹记录](training-settings.md#rl-记录与比对)。两种 DSpark 模式都支持该选项，
并遵循 `train.logging.enabled`。

测量副本级接受率时，保持日志开启，将 `train.logging.diagnostics.resources` 设为
`ResourceMonitorConfig(enabled=True, vllm_scrape=True)`。在同一策略版本内，
对同一副本和引擎取两次有效采样，排除预热和发布探针。计数器重置时丢弃跨越重置点的区间。

- 按 `series` 里的 `position` 分组。用 `spec_decode_num_accepted_tokens_per_pos_total`
  的增量除以 `spec_decode_num_verified_tokens_per_pos_total` 的增量，得到该位置的接受率。
  跨副本统计时先汇总分子和分母再相除。分母为零表示没有观测。
- 用 `spec_decode_num_accepted_tokens_total` 的增量除以 `spec_decode_num_drafts_total`
  的增量，得到每份草稿平均被接受的 token 数，不含目标模型额外生成的 token。
- 衡量训练效率时只统计进入损失的动作，耗时包含空采样轮次。用 v0 回答训练出的新草稿，
  要等 v1 发布后的普通请求才能看到它对生成的影响。

## 8. 恢复

控制器调用一次 `RLTrainer(config, hf_ckpt_path=hf).run()`。测试可用关键字参数 `runtime_factory` 注入接收 `(config, hf_ckpt_path)` 的运行时。成功时 `RLResult` 包含 `stage="rl"`、`model_name`、`run_dir`、`manifest_path`、`ckpt_dir`（`train.logging.save_weights=False` 时为 `None`）。`steps` 是本次实际提交次数，`final_policy_version` 是累计已提交版本。

绑定任务对、启用 MTP 或使用 DistMuon 时，若将 `train.resume_from` 指向
`step-2`，即使同目录下有 `step-10`，也会读取第 2 步。留空 `train.logging.run_id`
和 `train.wandb_run_id` 可沿用所选断点的运行标识。未指定路径时，这些配方会在配置的
检查点根目录查找最新一步。要从头训练，请使用空目录。

例如从版本 10 恢复，设置 `train.steps=12`。即使需要三轮采样，提交两次就会结束，应看到 `steps=2`、`final_policy_version=12`。继续训练时，将 `train.resume_from` 指向完整 `step-N` 目录，保留 `train.async_checkpoint="disabled"`，使用新的输出根目录。解读续训分数前核对恢复的题目游标、调度状态和任务绑定。

| 现象 | 优先检查 |
|---|---|
| 优化器未更新 | 查 `admission/accepted`、截断率、奖励方差，确认数据流还够构成整组。 |
| 生成超时 | 比较环境时限、HTTP 超时和长尾回复长度。校验和超时有独立预算。 |
| 权重发布失败 | 对比 `manifest.json` 中的 `trained_version`、`published_version` 和 `final_policy_version`。以 `last_durable_checkpoint` 确认可恢复进度。 |
| 缺少样本或诊断 | 区分采样序号和策略步。检查 Parquet 交付回执与队列错误，缺失证据不能按零处理。 |

事务细节见 [RL 流程](rl.md)。日志、优化器和检查点调度见[配置指南](config.md)。
