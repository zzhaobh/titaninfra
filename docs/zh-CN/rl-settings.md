# TorchTitan 0.5.0 原生 RL 参数指南

[English](../en/rl-settings.md) · [RL 流程](rl.md) · [训练配置](config.md) · [GRPO 配方](../../README.zh-CN.md#grpo) · [PPO 配方](../../README.zh-CN.md#ppo)

先读 [Kimi-VL 16B MoE 控制器](../assets/kimi_vl/train_grpo.py)。用一个 Python 进程启动。GRPO 示例用两张训练卡和一张 vLLM 卡，PPO 示例各用两张。下表覆盖 `titaninfra.rl` 公开接口，`!` 表示构造时必填。默认值针对单独构造的对象，组装配方时还会推导参数并检查冲突。

[1. 配方](#1-配方) · [2. 任务](#2-任务) · [3. 目标函数](#3-目标函数) · [4. 采样](#4-采样) · [5. 资源](#5-资源) · [6. 调度](#6-调度) · [7. 核验](#7-核验) · [8. 恢复](#8-恢复)

## 1. 配方

将检查代码放到上面脚本构造 `config` 之后。每轮题数决定批量，回答上限即使在批量固定时也会改变显存需求。

```python
# Inspect the validated recipe before creating workers.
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
| `model!` · `train!` | 见[配置指南](config.md)中的 `ModelConfig` 和 `TrainConfig`。保持 TP=1。省略 `train.data_backend`，RL 会把共享配置归一化为 `in_memory`，直接交付生成的轨迹。 |
| `environment!` · `rubric!` · `renderer=RendererConfig()` · `task_pair=None` | 分别负责读题、评分和渲染。使用可信任务模块提供的 `ToolTaskPair`，配对校验数据集、工厂、评分函数、工具和数据种子。 |
| `algorithm!` · `rollout!` · `generator!` | 选择更新规则和每条回复的预算。vLLM 的采样分布须与训练重算分布一致。 |
| `resources!` · `schedule!` · `weights!` | 分配进程、安排更新顺序、发布策略。同步训练也须填写这三项。 |
| `stability!` · `rollout_test=None` · `prompt_filter=None` · `evaluation=None` · `diagnostics=DiagnosticsConfig()` | 分别配置一致性阈值、启动预检、候选题筛选、留出集评测和证据采集。 |
| `max_num_documents=None` · `packed_trim_alignment=None` · `balance_packed_rows=False` | 限制每行文档数。裁剪要求块因果 FlexAttention、标准 EP、TP=CP=PP=1、每卡一行以及同步 token 均值 GRPO，禁用 TIS、MTP 和 Muon QK-Clip。对齐量要整除 `seq_len` 且为 `num_loss_chunks` 的倍数。行均衡限双副本 HSDP、PP=CP=1 且关闭 TIS 的 GRPO。 |
| `deterministic_training=False` · `deterministic_flex_dynamic=False` · `inkling2_pre_w2=False` · `mtp=None` | Kimi 保持这组 Mini 专用项关闭。确定性路径要求同步 Mini GRPO、显式 `train.seed`、标准 EP 且关闭模型编译。动态 Flex 还需 CP=PP=1。Pre-W2 限特定 EP8 实验。 |

## 2. 任务

任务读取器提供题目，采样进程向 vLLM 请求回答，评分器根据回答和任务元数据计算奖励。更换读取器会改变题目分布，调整采样参数会改变同一题目的回答分布。只配置可信代码的导入路径。

### `FunctionEnvConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset=None` · `dataset_kwargs={}` | 配方必须给出 `module:attribute` 形式的构造器。用可序列化参数如 `split`、`seed` 和 `max_samples` 控制数据。 |
| `dataset_mode='stream'` | 流模式每轮取新题，空步也消耗题目。`fixed_batch` 重用首批题目并重新生成回答。 |
| `rollout_fn=None` · `max_turns=1` · `timeout_seconds=None` | 单轮任务需给出协程，如 `examples.rl.math_env:rollout`。时限独立于 token 预算，慢调用可能提前终止。 |

消息环境沿用上面的数据源、读取模式、参数和超时设置。保留 `rollout_fn=None`。Actor 和 gym 变体继承下列全部消息参数，另列出的字段会覆盖继承值。

### `MessageEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `factory!` · `require_session_score=False` | 每个回答独立创建会话。任务依赖会话评分时要求返回该值。 |
| `max_turns=2` · `max_context_tokens!` | 允许 1–8 轮。上下文上限单轮至少覆盖提示，多轮至少覆盖提示加一轮回答。训练与服务端窗口均须容纳 `max_context_tokens + max_response_tokens`。 |
| `turn_ledger=None` · `partial_rollout=PartialRolloutConfig()` | 使用本次运行专用的共享 SQLite 路径保存轮次记录。`mixed_version_policy` 默认 `reject`，`audit` 记录跨版本情况，`latest_only` 要求校正或 TIS，排除 R3 和 GAE。 |
| `compaction=None` | 同步 GRPO 关闭 R3、TIS、MTP 后可压缩历史。`trigger_tokens` 不得超出上下文，`max_compactions` 默认 1 且最多为轮数减二。策略摘要默认关闭，限 128 个 token，不训练摘要，使用当前策略，失败时删除最早历史。 |

### `ActorEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `workers!` | 会话计算挤占采样进程时，设置正整数个独立 CPU actor。 |

### `RLGymEnvironmentConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset='titaninfra.rl.gym:rl_gym_dataset'` · `factory='titaninfra.rl.gym:make_rl_gym_environment'` · `dataset_mode='fixed_batch'` · `gym=RLGymConfig()` | 路径均位于 `titaninfra.rl.gym`。由 gym 生成 `dataset_kwargs`，令 `gym.size` 等于 `num_prompts_per_step`。 |

### `RLGymConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `seed=0` · `size=2` · `arithmetic=ArithmeticConfig()` · `search=SearchConfig()` | 固定题集。初始启用算术和搜索。 |
| `decimal_arithmetic=None` · `leg_counting=None` · `word_sorting=None` · `curriculum=None` | 可选小数算术、数腿、单词排序和分级难度。改变混合比例后分任务核对得分。 |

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
| `fn!` | 可信评分路径，如 `examples.rl.math_env:reward`。 |

### `CompositeRubricConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `terms=()` · `group=None` · `normalize!` | 显式选择 `normalize="weight_sum"`。至少设置一个回答评分项或一个组评分器，函数路径不可重复。 |

### `RewardTermConfig` · `GroupTermConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `fn!` · `weight!` | 前者逐条评分，后者比较同组回答。权重为有限正数，按权重和归一化。 |

## 3. 目标函数

一题两答时，合格回答得分不同才给 GRPO 提供学习信号。想增加题目多样性就调大 `num_prompts_per_step`，想让同题多答就调大 `group_size`。修改任一项后重算 `train.global_batch_size`。所有目标函数都需要这两个参数。除 PPO 允许每组一个回答外，其余至少两个。

### `GRPOConfig` · `PPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `clip_epsilon!` · `kl_coef!` | 对称重要性比率裁剪幅度取正数，如 0.2。KL 系数必须显式设成 0。 |
| `normalize_advantage!` · `advantage_epsilon!` · `loss_reduction='sequence_mean'` | 组装 `RLConfig` 时显式选择 `token_mean`。标准化时用正的 epsilon 给分母设下限。 |
| `num_loss_chunks=1` | 分块执行输出投影和损失，降低 logits 显存峰值。块数必须整除 `train.seq_len`，需实测额外调用开销。 |
| `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | TIS 重算旧策略分数，R3 复用专家选择，`ppo_clip` 声明对滞后样本使用比率裁剪校正。 |

### `GRPOConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `name='grpo'` · `length_penalty=None` | 按题目做组内中心化。可选长度惩罚只改变训练优势。 |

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

下面五种目标都用同步调度，公共字段合并列出。Kimi 需在各算法中显式传入 `expert_replay=ExpertReplayConfig(enabled=False)`。TorchTitan 0.5.0 下，后三种算法用官方 token 评分器和 [TitanInfra 损失实现](../../titaninfra/rl/algorithms/policy_gradient.py)，反向传播时对重要性权重停止梯度。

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
| `enabled=False` · `record_artifacts=False` | 组装 `RLConfig` 时省略 `enabled` 会让 Kimi 和 Mini 自动开启 R3，要求前缀缓存。Kimi 图像输入须显式关闭。仅在需要时持久化原始路由。 |
| `num_hidden_layers=27` · `top_k=6` · `num_experts=64` · `loop_start=None` · `loop_end=None` · `loop_passes=None` | Kimi 传输格式包含首个稠密层，保留这三个拓扑值并留空循环字段。Mini 单独解析重复层。 |

`ExpertReplayConfig.resolve_policy(model)` 补全省略的路由设置。`from_model_config()` 接收含逐层定义的已解析模型结构。`num_route_layers` 统计实际访问次数，含重复访问。

`decode_routed_experts(value, *, rows, spec)` 校验 base64 编码的 `.npy`。单轮 `rows` 等于提示长度加采样长度减一。返回的 `RoutedExpertsArtifact` 保存不可变 `data`、`shape`、`dtype`。`to_numpy()` 每次产生新的只读数组。Kimi 应为 `(rows, 27, 6)`，专家编号小于 64。非法响应抛出 `VLLMResponseError`。

## 4. 采样

### `RendererConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `family='kimi_vl'` · `reasoning_effort=None` · `system_instruction=None` · `image_budget=None` | `kimi_vl` 要配套使用对应分词器。系统指令会改变提示内容。推理强度限 Mini。`image_budget` 和 `image_prompt_limit()` 仅供受控渲染探针使用，RL 训练拒绝图像预算。 |

### `RolloutConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `max_prompt_tokens!` · `max_response_tokens!` · `logprobs_mode!` · `seed!` | 设置正整数上限和 `processed_logprobs`。Kimi Instruct 示例为 1,024 + 7,168 = 8,192。采样种子与数据种子分别固定。 |
| `temperature=0.5` · `top_p=1.0` · `top_k=0` · `effort=None` | 温度取 0.01–2。保持完整采样支持集（`top_p=1`、`top_k=0`）。Kimi 省略推理强度。 |
| `repetition_detection=None` · `message_mask=None` | 重复检测指定 `min_pattern_size`、`max_pattern_size`、`min_count` 和负的 `reward`。通过 `history_scope`、`type_overrides`、`supervise_only` 选择监督范围，见[监督范围](rl.md#rollout-监督范围)。 |

已验证的配方只需改一次 `rollout` 即可调整回答预算。对该字段调用 `model_copy(update=...)` 会重建生成端对应值。切换调度等其他改动请显式重建 `RLConfig`，通用 Pydantic 复制可能跳过校验。

```python
# Continue with the single-turn GRPO config from the Kimi-VL script.
sampling = config.rollout.model_dump()  # Keep the prompt cap and seed fixed.
sampling["max_response_tokens"] = 4096  # Shorten the generation budget.
trial = config.model_copy(update={"rollout": sampling})  # Revalidate the paired settings.
assert trial.generator.max_tokens == trial.rollout.sampling_params()["max_tokens"]
print(trial.generator.control_timeout_seconds)  # Check the management RPC deadline.
```

`RolloutConfig.apply_to_generator()` 将采样项复制到新的服务配置。根配方会先校验显式提供的对应值。缩短上限可能提高截断率，改变准入组。除了生成速度，还应比较准入回答数和每小时更新次数。

### `VLLMConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `base_url!` · `request_timeout_seconds=30.0` · `weight_request_timeout_seconds=None` | 设置可访问的 HTTP 根地址并预留端口。HTTP 时限不能短于环境时限，`None` 关闭生成时限。全模型读回校验单独设超时。 |
| `max_model_len=None` · `max_tokens=256` · `temperature=0.5` · `top_p=1.0` · `top_k=0` · `seed=None` · `repetition_detection=None` | 未指定上下文时按 2,048 处理，此处显式设为 8,192。其余采样参数省略时继承 `rollout`，显式冲突会报错。 |
| `policy_version=0` · `expected_weight_version=None` · `stop_token_ids=()` | 起始版本为 0，显式设置服务端标签 `"default"`。停止 ID 必须匹配分词器，链接的 Instruct 示例为 `(163586,)`。 |
| `gpu_memory_utilization=0.85` · `max_num_seqs=None` · `max_num_batched_tokens=None` | 预留 KV 缓存空间。调度 token 总数至少覆盖每个有效序列一个 token。提高并发时同时观察缓存压力和吞吐量。 |
| `enforce_eager=True` · `async_scheduling=False` · `enable_prefix_caching=False` · `cache_salt=None` | 分别测量即时执行、图捕获和 vLLM 异步调度。R3 自动启用前缀缓存，显式关闭会冲突。盐值隔离前缀复用。 |
| `enable_sleep_mode=False` · `sleep_level=1` · `sleep_preserve_parameter_names=[]` · `sleep_mode_offload_cudagraph=False` | Kimi 同卡部署使用一级休眠，按脚本保留冻结视觉参数。分别测量唤醒和图卸载成本。 |
| `image_inputs=False` · `structured_outputs=None` | 图像训练要求 Kimi 消息 GRPO、CP=1，关闭压缩和 R3。训练不接受受限解码。 |
| `inkling2_dspark=None` · `inkling2_dspark_verify_cap=None` · `inkling2_joint_verification=False` · `inkling2_warm_target_pair_sha256=None` | Mini 专用草稿设置。`factory` 使用固定草稿，`online` 要求 MTP 和完整校验。联合校验和热启动目标配对限在线模式。 |
| `inkling2_single_decode_split=False` · `inkling2_r3_cache_isolation=False` | Mini 专用解码和缓存控制。单轮 Mini 配方可自动开启 R3 缓存隔离。 |

排查超时时查看 `control_timeout_seconds` 和 `abort_timeout_seconds`。控制请求依次取请求超时、权重超时，最后回退到 30 秒。生成未设时限时，中止最多等待 30 秒。`factory_sleep_retention` 仅识别保留 `["visual.*", "draft.*"]` 的二级休眠 Mini factory DSpark。

### `StructuredOutputConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `json_schema=None` · `regex=None` · `choice=None` · `grammar=None` | 独立客户端只能设置一种约束。用 `to_sampling_param()` 查看请求。 |
| `disable_any_whitespace=False` · `disable_additional_properties=False` | 限制 JSON 空格和附加属性。语法约束会改变采样支持集，训练时保留 `generator.structured_outputs=None`。 |

## 5. 资源

例如同时处理两题，每题四答，需要八个请求槽位。两个生成副本时，每副本推导出四个并发序列。吞吐停滞时先核对活跃请求和 KV 缓存占用，再增加进程。即使平均解码很快，每组最后一个回答也可能决定整轮耗时。

### `MonarchConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `trainer_gpus!` · `generator_gpus!` · `device_ids=None` | 卡号用不重复的数字字符串，先训练后生成。留空时自动选卡。`allocated_gpu_count` 在分卡时为两者之和，同卡时为两者最大值。 |
| `rollout_workers!` · `max_concurrent_rollouts!` · `max_concurrent_rollout_groups=1` · `global_rollout_pool=False` | 独立并发组要预留每组回答数乘并发组数个槽位。全局池要求一个 worker，每副本 `max_num_seqs` 至少为请求上限除以副本数后向上取整。 |
| `colocate_generators=False` · `colocated_gpu_memory_utilization=0.40` · `release_trainer_cache_before_generator_start=False` | 同卡时 vLLM 使用独立显存比例，生成卡数必须覆盖全部训练卡。加载前可释放训练端空闲缓存。 |
| `trainer_cache_release_free_fraction=None` · `trainer_tail_cache_release_free_fraction=None` · `trainer_post_step_cache_release_free_fraction=None` | 可选剩余显存阈值取 (0,1)，从非零版本开始，分别在更新前、多微批中最后一批前（同步 GRPO、PP=1）和更新后（仅分卡）触发。释放缓存可能引入同步。 |
| `startup_timeout_seconds=600.0` · `shutdown_timeout_seconds=120.0` · `checkpoint_hash_workers=4` | 给模型加载和退出留足时间。仅在绑定任务对或独立 MTP 下调整哈希并发。 |

### `VLLMWeightConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `backend='nccl'` · `transfer_dtype='bfloat16'` · `nccl_base_port=29500` · `sparse_cpu_offload=True` | 稠密 NCCL 传输 BF16 张量。每个副本预留一个连续端口。`sparse_nccl` 要求 PP=CP=1，稀疏快照可占用主机锁页内存。 |
| `verification_mode='full'` · `full_verify_interval=20` | `full` 每次完整读回。`sampled` 在启动、恢复、周期边界和最后一次更新完整校验，其余更新轮换抽样。每次更新仍发布权重。 |
| `full_checksum_mode='stock'` · `full_checksum_buffer_mib=None` · `match_inkling2_hf_export_dtypes=False` | `profile` 对阻塞读回计时。`pinned` 用两个缓冲区重叠复制与哈希，每个 worker 每块默认 16 MiB，可选 1–64 MiB。两种模式都要求完整校验。混合导出精度仅适用 Mini 稠密传输。 |

## 6. 调度

先同步运行。若瓶颈是检查点 I/O，先尝试重叠存盘。能够处理滞后样本后再重叠采样与训练。`ScheduleMode` 包含 `STATIC_DISJOINT`、`COLOCATED_SLEEP`、`PIPELINED`。以配置类型选择调度，用 `config.physical_schedule` 核对更新时生成器是否休眠。

### `SyncConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode=ScheduleMode.STATIC_DISJOINT` | 默认分卡。Kimi 同卡需联动设置 `mode="colocated_sleep"`、`colocate_generators=True`、`enable_sleep_mode=True` 和 `sleep_level=1`。 |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | 出现零方差警告时检查评分与截断。限制连续无更新的采样次数。 |

### `PipelinedConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode=ScheduleMode.PIPELINED` · `max_policy_age=0` · `overlap='dcp_save'` | 版本差 0 配 `dcp_save`。版本差 1 配 `train`，要求 `off_policy_correction="ppo_clip"`、分卡并关闭固定评测。 |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | 做调度对照时保持空步和警告阈值与同步基线一致。 |

### `AsyncConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `window_size=2` · `max_policy_age=1` · `stale_policy='wait'` · `max_consecutive_empty_steps=8` | 使用分卡和 PP=1。`wait` 将 `effective_window` 限于设定窗口和版本差加一中的较小值。`drop` 丢弃过期工作，`correct` 要求显式校正或 TIS。统计未用于训练的生成量。 |

## 7. 核验

### `StabilityConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode='strict_native'` · `max_abs_logprob_diff!` · `max_k3_kl!` | 为最大绝对对数概率差和 K3 KL 提供有限非负阈值。`RLTrainer` 只接受 `strict_native`。独立[漂移检查器](../../titaninfra/rl/diagnostics/stability.py)需要实测值，配置阈值本身不产生读数。 |

### `RolloutTestConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `sample_count=16` · `max_accuracy=0.99` · `max_truncation_rate=None` | 可选冻结策略预检。准确率或截断率达到设定阈值即拒绝。题数须为每批题数的倍数，`fixed_batch` 必须正好一批。 |

### `PromptFilterConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `enabled=False` · `sample_count=None` · `resources=PromptFilterResourcesConfig()` · `seed=1729` | 与预检互斥。要求同步单轮流式 GRPO、二元函数评分和生成种子。候选数至少为 `steps × num_prompts_per_step`，还要留出淘汰余量。 |
| `prompts_per_batch=None` · `samples_per_prompt=None` · `streaming=False` · `streaming_window_batches=1` | 自动批宽以四轮并发请求为基准。每题采样数默认等于组大小，必须是其倍数。窗口大于一要求开启流式筛题。 |
| `min_pass_rate=0.0` · `max_pass_rate=1.0` · `min_valid_responses=2` · `max_truncation_rate=1.0` | 先排除长度截断回答，再计算通过率。通过率必须严格处于开区间内。截断率超过上限或有效回答不足都会淘汰。 |

### `PromptFilterResourcesConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `gpu_memory_utilization=0.85` · `max_num_seqs=16` · `max_num_batched_tokens=4096` · `max_concurrent_rollouts=None` · `max_concurrent_rollout_groups=None` | 筛题使用已分配 GPU 的并集。token 容量须覆盖序列容量。请求上限默认是 GPU 数乘序列数，组并发默认等于筛题批宽。训练阶段单独限流。 |

用 `resolve_max_concurrent_rollouts()` 按授权卡数求请求上限，`resolve_prompts_per_batch()` 结合上限和训练组大小推导筛题批宽，`resolve_max_concurrent_rollout_groups()` 依据此宽度检查组并发。

### `EvaluationConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `dataset!` · `dataset_kwargs={}` · `seed=None` · `sample_count=16` | 固定独立题集。配对采样同时指定生成端种子。不使用全局池时以整批题目评测。 |
| `interval=8` · `before_training=True` · `bootstrap_samples=10000` | 按需评测初始策略，在已提交版本的周期边界和最终版本评测。增加自助重采样次数可减少模拟噪声，但会增加 CPU 开销。 |

### `DiagnosticsConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `block_metrics=False` · `resources=ResourceMonitorConfig()` · `metric_queue=None` | 在 RL 配方启用分块计数。资源监控默认关闭。启用队列可将标量导出移出控制线程，本地日志仍同步写入。每个目标默认 `max_items=64`、`max_bytes=1048576`、`timeout_seconds=10.0`。 |
| `record_rollouts=False` · `rollout_parquet=False` · `rollout_parquet_prompt_mode='full'` · `rollout_parquet_queue_size=8` | 原始 JSONL 与 Parquet 独立开关。`delta` 记录提示差量。限制等待写入的批次，并在关闭后核对交付。提示和回答按敏感数据处理。 |
| `parity=RolloutParityConfig()` · `logprob_ulp=False` · `weight_ulp_sample_size=1024` · `record_gae_evidence=False` | 区分阻断更新的 token 一致性检查、对数概率诊断和服务权重抽样。GAE 证据只在 critic 路径逐 rank 写入价值目标。 |
| `packed_extent_shadow=False` | GRPO 关闭 TIS、TP=CP=PP=1 后可估算填充开销。仅观察时不会缩短训练行。 |
| `inkling2_forward_probe=False` · `inkling2_router_probe=False` · `inkling2_mix_probe=False` | 限确定性 Mini MTP 和 R3。按前向、路由、混合顺序启用。设备复制和同步会干扰计时。 |
| `inkling2_mtp_loss_probe=False` · `inkling2_muon_runtime_probe=False` · `inkling2_muon_expert_probe=False` | Mini 验收探针。MTP 独立重算交叉熵。运行时探针要求 DP8/EP8 且 `muon_ns_inductor_deterministic=False`。专家探针依赖前向探针。 |
| `enable_sv_entropy_monitor=False` · `sv_entropy_interval=100` · `sv_entropy_max_layers=4` · `enable_moe_health_monitor=False` · `moe_health_ep_reduce_interval=0` | 该类共享的普通训练监控参数。RL 中偏离默认值会触发校验错误。 |
| `enable_profiling=False` · `profile_freq=100` · `profile_active=2` · `profile_warmup=3` · `profile_skip_first=5` · `profile_export_dir='profile_traces'` · `profile_memory=False` · `profile_with_stack=False` · `profile_with_flops=True` | 同样限普通训练。RL 中所有这些分析字段都要保持默认。 |

任一原始轨迹导出开启时 `needs_rollout_groups` 为真。`diagnostics.resources` 下 `enabled=False` 默认不采样。开启后先保留 `interval_seconds=5.0`、`queue_capacity=32`、`training_memory=False` 和 `vllm_scrape=False`。抓取服务指标时用 `scrape_timeout_seconds=0.5` 和 `scrape_max_bytes=262144` 设置上限。

### `RolloutParityConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `mode='off'` · `max_ulp=1073741824.0` · `max_mean_abs_diff=0.05` | `native` 在优化器更新前检查最大 ULP 距离和平均绝对差。`bitwise` 拒绝任何不一致。先做同策略版本比较。 |
| `abs_tolerance=0.1` · `max_exceed_fraction=0.1` | 原生模式还限制绝对差超过容差的 token 占比。将观测 token 数与打包后的损失分母核对。 |

Kimi 保留 `mtp=None`。下面是可选的独立 Mini 草稿训练参数，要求 BF16、标准 EP、每卡一行、TP=CP=PP=1、同步单轮 token 均值 GRPO 和同步存盘。关闭编译、内置 MTP、TIS、消息加权和裁剪。

### `Inkling2MTPConfig`

| 参数与默认值 | 如何选择 |
|---|---|
| `raw_model_path!` · `warm_start_path=None` · `warm_start_manifest_sha256=None` | 指定原始快照。热启动时同时设置路径和清单摘要并验证。 |
| `mtp_scale=0.3` · `lr=1e-05` · `beta1=0.9` · `beta2=0.999` · `eps=1e-08` · `weight_decay=0.0` · `max_grad_norm=1.0` | 缩放系数作用于草稿目标。这里的优化器和梯度裁剪只作用于草稿。 |
| `anchors_per_microbatch=4` · `anchors_per_document=None` · `anchor_chunk_size=1` | 限制采样位置和分块显存。每文档上限和块大小均不得超过微批上限。联动核对 `max_num_documents`。 |

## 8. 恢复

控制器调用一次 `RLTrainer(config, hf_ckpt_path=hf).run()`。测试可用关键字参数 `runtime_factory` 注入接收 `(config, hf_ckpt_path)` 的运行时。成功时 `RLResult` 包含 `stage="rl"`、`model_name`、`run_dir`、`manifest_path`、`ckpt_dir`（`train.logging.save_weights=False` 时为 `None`）。`steps` 是本次实际提交次数，`final_policy_version` 是累计已提交版本。

例如从版本 10 恢复，设置 `train.steps=12`。即使需要三轮采样，提交两次就会结束，应看到 `steps=2`、`final_policy_version=12`。继续训练时，将 `train.resume_from` 指向完整 `step-N` 目录，保留 `train.async_checkpoint="disabled"`，使用新的输出根目录。解读续训分数前核对恢复的题目游标、调度状态和任务绑定。

| 现象 | 优先检查 |
|---|---|
| 优化器未更新 | 查 `admission/accepted`、截断率、奖励方差，确认数据流还够构成整组。 |
| 生成超时 | 比较环境时限、HTTP 超时和长尾回复长度。校验和超时有独立预算。 |
| 权重发布失败 | 对比 `manifest.json` 中的 `trained_version`、`published_version` 和 `final_policy_version`。以 `last_durable_checkpoint` 确认可恢复进度。 |
| 缺少样本或诊断 | 区分采样序号和策略步。检查 Parquet 交付回执与队列错误，缺失证据不能按零处理。 |

事务细节见 [RL 流程](rl.md)。日志、优化器和检查点调度见[配置指南](config.md)。
