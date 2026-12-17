# 原生 RL（GRPO 与 PPO）

[English](../en/rl.md) · [README](../../README.zh-CN.md) · [API 参考](api.md) · [训练指南](training.md)

**1.4.0 新增。** RL 模块新增 actor-critic PPO（共享 value head + token 级
GAE）与同步多轮 expert replay，以及二者的组合——见下文算法与 expert
replay 章节。

**1.3.0 新增。** `titaninfra.rl` 下的原生 RL 模块从 1.2.0 的严格同步单轮
GRPO trainer 扩展为一套以 message 为核心的 RL 栈：有界多轮环境、
critic-free PPO、on-policy 与重叠流水线调度、指令遵循 gym、项目自有的任务
gym，以及可选的独立 CPU 环境 actor。它仍是独立的公开 API：复用与
Pretrain/SFT/CPT 相同的 `ModelConfig` 与 `TrainConfig`，根包
`titaninfra` 不 re-export RL 名称，也没有单独的 pip extra。

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig
```

本 release 的支持范围刻意保持较窄。专门的校验器会拒绝非法组合，但成功构造
配置并不等于未文档化的特性受支持——经过验证的矩阵在下文明确列出。

## 快速开始

仓库中提供完整 recipe。它们都可安全导入：导入 recipe 模块或调用其工厂不
做任何 I/O、不启动服务、不触碰 GPU，只构造并校验冻结的 `RLConfig`。这是
CPU 上唯一支持的路径——真实训练需要 GPU（见支持矩阵与运行时环境）。

| Recipe | 展示内容 |
|---|---|
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | 最小单轮 GRPO：GSM8K 风格数学 prompt 的小组采样、冻结策略 preflight、完整 strict-native 一致性配置。 |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | 更宽的单轮 GRPO：更大的 sibling 组与并发 rollout 组、chunked lm_head+loss、preflight 与周期冻结策略评估、可选诊断。 |
| [examples/rl/kimi_math16.py](../../examples/rl/kimi_math16.py) | 每个 prompt 十六个 sibling，两个单卡 vLLM 副本（四卡拓扑）。 |
| [examples/rl/kimi_qa.py](../../examples/rl/kimi_qa.py) | 单轮抽取式 QA：固定 revision 的 SQuAD train 样本，确定性 EM/F1 奖励。 |
| [examples/rl/kimi_tool_math.py](../../examples/rl/kimi_tool_math.py) | 有界两轮消息环境：严格 JSON calculator 工具、逐 sibling 的第二轮、每个 rollout 一条连续训练样本。 |
| [examples/rl/kimi_gsm8k_tool.py](../../examples/rl/kimi_gsm8k_tool.py) | 同样的两轮工具契约，数据为固定 revision 的 GSM8K calculator 标注任务。 |
| [examples/rl/kimi_search_qa.py](../../examples/rl/kimi_search_qa.py) | 两轮本地词法检索，数据为固定 revision 的 SQuAD 可回答样本，确定性 QA 奖励。 |
| [examples/rl/kimi_rl_gym.py](../../examples/rl/kimi_rl_gym.py) | 项目自有确定性任务 gym（arithmetic、local search、decimal arithmetic、leg counting、word sorting），一个类型化配置。 |
| [examples/rl/kimi_ppo.py](../../examples/rl/kimi_ppo.py) | critic-free PPO（`advantage_estimator="batch_mean"`）：只替换算法臂的 tool-math recipe。 |
| [examples/rl/kimi_if.py](../../examples/rl/kimi_if.py) | IF gym 上的指令遵循 PPO：单轮或三轮对话，逐轮累计约束计分。 |

```python
from examples.rl.kimi_math import build_config
from titaninfra.rl import RLTrainer

config = build_config()  # 或 make_kimi_*_config(dump_folder=..., ckpt_subdir=...)
trainer = RLTrainer(config=config, hf_ckpt_path="/models/Kimi-VL-A3B")
result = trainer.run()
```

构造 `RLTrainer` 无副作用；`run()` 校验 recipe、provision Monarch 运行时、
执行配置的调度，并返回 `RLResult`（`stage="rl"`、checkpoint/run 目录、
manifest 路径、已提交 optimizer update 数和最终 policy version）。每次运行
还会在 run 目录写入 resolved-config 记录和带逐步
accepted/excluded/pending 闭包与失败计数的 manifest。

## 配置形状

`RLConfig` 是唯一的根 recipe。`RLConfig.model` 与 `RLConfig.train` 就是
Pretrain、SFT、CPT 使用的同一组 `ModelConfig`/`TrainConfig` 类——没有
RL 专用副本，也没有字段翻译。其余 section 是冻结的小型 Pydantic 模型
（`extra="forbid"`），拼错或不支持的字段在构造时即失败：

| Section | 作用 |
|---|---|
| `algorithm`（`GRPOConfig` \| `PPOConfig`） | 类型化 union：组相对 GRPO 或 critic-free batch-mean PPO。组大小、每次更新 prompt 数、clip、`kl_coef`、优势归一化、loss reduction，以及可选解耦 `tis=TISConfig(...)`。 |
| `environment`（类型化 union） | `FunctionEnvConfig`（可信数据集/rollout 导入路径，单轮）、`MessageEnvironmentConfig`（有界 N 轮消息环境）、`RLGymEnvironmentConfig`（项目任务 gym）、`IFEnvironmentConfig`（指令遵循 gym）或 `ActorEnvironmentConfig`（消息环境运行在独立 CPU 环境 actor 上）。 |
| `rubric`（`FunctionRubricConfig` \| `CompositeRubricConfig`） | 可信奖励函数导入路径，或带加权逐 sibling 项与可选组评分器的组合 rubric。 |
| `rollout`（`RolloutConfig`） | 采样点、prompt/response token 预算、logprob 模式、种子。 |
| `resources`（`MonarchConfig`） | trainer/generator GPU 数、rollout worker 数、并发、设备 id、可选同卡部署。 |
| `generator`（`VLLMConfig`） | 原生 vLLM generate server：URL、采样镜像、服务上下文、prefix caching。 |
| `weights`（`VLLMWeightConfig`） | trainer 与 generator 之间的权重传输后端（`"nccl"` 全量 BF16 或 `"sparse_nccl"` 分片本地 BF16 delta）与 dtype。 |
| `schedule`（`SyncConfig` \| `PipelinedConfig` \| `AsyncConfig`） | 严格同步步、on-policy DCP-save 重叠（age 0）、有界 age-one lookahead，或带 `wait`/`drop`/`correct` 陈旧策略处理的有界 FIFO 异步 rollout。 |
| `stability`（`StabilityConfig`） | 一致性门模式与阈值（recipe 必须显式声明）。 |
| `rollout_test` / `evaluation` | 可选冻结策略 preflight 与周期固定样本评估；默认为 `None`。 |
| `diagnostics`（`DiagnosticsConfig`） | 可选重产物；标量指标与样本身份始终记录。 |

每个 recipe 都满足 `num_prompts_per_step × group_size =
train.global_batch_size`。`train.steps` 是跨运行的总 optimizer update
目标；`RLResult.steps` 统计本次调用提交的 update 数。

## 算法：GRPO、DAPO、critic-free PPO 与 actor-critic PPO

`GRPOConfig` 保持 1.2.0 语义：组相对优势、`group_size >= 2`、
`kl_coef=0`、`loss_reduction="token_mean"`。设置 `normalize_advantage=False`
时仅在组内做奖励中心化、不除以组标准差（Dr. GRPO 去标准化消融）。

`DAPOConfig(name="dapo", ratio_clip_low=0.20, ratio_clip_high=0.28)` 是
Clip-Higher 算法臂：复用 GRPO 的逐组优势与 token-mean 归约，底层调用上游
TorchTitan `DAPOLoss` 的非对称 PPO 裁剪区间
（`0 < ratio_clip_low <= ratio_clip_high < 1`），为正优势的低概率 token
留出更大的上行探索空间。它与 GRPO 一样支持 TIS（含双侧掩码）与 R3 组合。

`PPOConfig(name="ppo", advantage_estimator="batch_mean")` 是第二个类型化
算法臂，显式 **critic-free**：在整个 pre-DP 训练批上计算一个总体均值/标准差
基线（ddof=0，缩放 `max(std, advantage_epsilon)`），没有 value model、
GAE、value loss 或 KL 参考策略字段。不可训练组在估计前即被排除，基础设施
失败永远不会污染全局基线；组内零方差而全批有方差的批仍然可采纳。loss 与
GRPO 共用同一套上游 ratio + 对称 PPO clip；`PPOConfig` 允许
`group_size >= 1`。

`PPOConfig(advantage_estimator="gae", critic=CriticConfig(...))` 是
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

  gym = RLGymConfig(size=8)  # size 必须等于 algorithm.num_prompts_per_step
  environment = ActorEnvironmentConfig(
      dataset=RL_GYM_DATASET_PATH,
      factory=RL_GYM_FACTORY_PATH,
      dataset_mode="fixed_batch",  # 每个 update 复用固定 gym 样本
      dataset_kwargs=gym.model_dump(mode="json"),
      max_context_tokens=1024,
      workers=2,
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

唯一支持的采样点是 `temperature=1, top_p=1, top_k=0` 加处理后 logprob，
在 rollout 配置与 vLLM server 配置上一致强制。token 来源显式保留；处理后
行为 logprob 不被假设与 trainer 重算值逐位一致，可选的 ULP observer 度量
该差异（以 `ulp_reference_floor=1e-3` 为参考幅值下限，避免 `log p = 0` 附近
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
  版本为间隔的整数倍、启用 `enable_first_step_checkpoint` 时的第 1 步以及末次提交更新，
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
| 模型 | `kimi_k2_7/Kimi-VL-A3B`（固定上游配置；Kimi recipe 只是示例——核心 API 模型无关，但其他模型没有已验证的 renderer/weight adapter） |
| 并行 | TP=PP=CP=1；FSDP 之上 EP=2 或 EP=4 |
| 拓扑 | 默认 trainer/generator GPU 静态分离；4 trainer + 4 generator 同卡为 **opt-in**（`resources.colocate_generators=True`） |
| 算法 | Dr.GRPO；GSPO；GRPO；critic-free PPO（`batch_mean`）；actor-critic PPO（`gae` + `CriticConfig`，共享 value head，token 级 GAE，仅同步）；GRPO 与 critic-free PPO 可选解耦 `tis=TISConfig(...)`（GRPO 同步 fresh + DCP resume 已真机验证） |
| 环境 | 单轮函数环境；有界 N 轮消息环境（`max_turns` 1–8），含固定两轮工具 recipe 与 IF gym 对话；RLGym；IF gym；可选 CPU 环境 actor；可选 `SubprocessToolSandbox`（仅进程/CPU/内存隔离） |
| Rubric | 确定性函数/组合/组评分 rubric；可选 `LLMJudgeReward` 接入 OpenAI 兼容 `/v1/chat/completions` 端点（CPU 契约覆盖） |
| 调度 | `SyncConfig`；`PipelinedConfig` age 0 `dcp_save`；age 1 `train` 需 `off_policy_correction="ppo_clip"`（PPO 已真机验证；GRPO age-1 仅为离线契约）；`AsyncConfig` 有界 FIFO 异步（`wait`/`drop`/`correct`；GRPO + `tis` 的 `correct` 在 `policy_age` 0–1、诚实空批次跳过与 DCP resume 上已真机验证，`wait`/`drop` 为 CPU 契约覆盖，拒绝同卡 sleep 与 PP>1） |
| 权重传输 | `nccl` 全量 BF16 单 gather 扇出（默认，已真机验证）；`sparse_nccl` 分片本地 BF16 delta 与多副本分块扇出（`pp=cp=1`，已真机验证） |
| 优化器 | AdamW，fp32 master 权重与 fp32 optimizer state |
| Loss | `kl_coef=0`，`loss_reduction="token_mean"` |
| 采样 | `temperature=1`、`top_p=1`、`top_k=0`；`generator.structured_outputs` 仅限评估/客户端，RL 训练显式拒绝 |
| 一致性 | 仅 `stability.mode="strict_native"` |
| Checkpoint | `ckpt_interval >= 1`，`async_checkpoint="disabled"`，末次提交强制保存，从最近完整 DCP 与 sidecar 恢复 |

其余一切——prefill/decode（PD）分离、部分 rollout（partial rollout）、
换权与训练重叠、worker 或 generator 故障转移、跨节点路由、
固定 recipe 之外的任意多轮/工具 agent 工作流、其他模型与其他优化器——都在
本 release 的验证支持范围之外。不要从成功构造的配置推断支持。我们也不承诺
任何收敛速度或性能水平；公开 recipe 是用于检验契约的有界配置。

## Expert replay（实验性）

`GRPOConfig.expert_replay`（`PPOConfig` 同名字段）捕获并可重放 vLLM 返回的
MoE 路由专家决策，固定于 `kimi_k2_7/Kimi-VL-A3B` 架构。核心配置
`ExpertReplayConfig.enabled` 默认为 `False`，而 Kimi MoE 配方工厂
（`make_kimi_openmath16_config`、`make_kimi_math16_config`、
`make_kimi_tool_math_config`）通过 `expert_replay=True` 默认开启（显式传
`expert_replay=False` 可关闭）。真机验证覆盖单轮同步 GRPO，以及 PPO + R3
在同步多轮消息环境（每一轮的捕获经拼接形成 EXTEND 桥接流上的一条连续路由
数组）下的组合，含 actor-critic 组合臂（value pre-pass 与训练前向重放完全
相同的路由专家，两个阶段的 replay 观测分开上报）；单轮 PPO + R3 与
TIS + R3 路由重放预前向尚未单独真机验证。启用它要求 generator 开启
prefix caching。同步、age-0/age-1 流水线以及异步调度（搭配
`off_policy_correction="ppo_clip"` 或 TIS）均允许 R3；actor-critic 臂仍限
同步调度，且额外要求 TP=1、PP=CP=1 且无 MTP。其他组合属于未验证而非受
支持。不要在其上构建生产工作流。

## 诊断边界

训练标量指标与样本身份始终记录，无法关闭。更重的产物通过
`DiagnosticsConfig` 显式 opt-in：

- `record_rollouts` 持久化完整原始 rollout JSONL（全文、token id、行为
  logprob）。默认关闭，不请求则绝不创建该文件。
- 针对服务中权重的 weight ULP 证据按 tensor 有界采样；它是关于传输的证据，
  不是逐位一致证明。
- `logprob_ulp` 在 TIS 改写损失分母前保留 vLLM 行为策略的 logprob，按块对齐现有训练 logits，
  不改变训练计算。分块损失也报告逐序列几何掩码的影子统计。
  `train/kl_k3_mean`、`train/logprob_abs_diff_mean` 和 `train/ratio_mean` 比较当前训练策略与行为策略；
  `train/ess_mean / train/ulp_tokens` 是按 token 加权的有效样本量占比，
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

### 优化器更新前的一致性检查

`diagnostics.parity.mode` 默认 `off`。`native` 按秩检查整个打包步选中的 FP32 logprob 有限，默认要求带下限的 ULP 最大值 ≤ 2³⁰、平均绝对差 ≤ 0.05、绝对差超过 0.1 的比例 ≤ 10%。`bitwise` 要求 FP32 逐位一致，含有符号零。任一秩失败即在优化器更新前中止。

### 2026-12 vLLM 0.34 与 PD 评估

隔离生成端对照 0.33.1，贪心 token 128/128 一致，两次 NCCL 单张量发布通过。升级仍需全模型发布与训练验收。两张 GPU、16 个请求（并发 4，预填充 2048 / 解码 64）下，普通副本与 1P+1D 分别输出 105.76 和 91.75 tok/s。PD 慢 13.25%，默认保留非 PD 普通副本。

## 运行时环境

RL 运行需要完整 GPU 依赖栈：

- 公开 [Dockerfile](../../Dockerfile) 提供已验证的基础运行时：CUDA 13.2 +
  cuDNN（Ubuntu 24.04）、Python 3.12，以及固定 TorchTitan revision
  `3f967b109edc0c3653fd5a7c82152636a0cb6cdd`（已验证包含上游
  `torchtitan.rl` 包与原生 LoRA checkpoint 类型映射）。
- [docker/titaninfra-full.Dockerfile](../../docker/titaninfra-full.Dockerfile)
  在此基础上定义完整上游 GPU 环境：PyTorch 2.15、vLLM 0.33.x、
  torchmonarch 0.7.0、DeepEP、FlashMLA 与 MosaicML Streaming。该镜像只是
  构建定义；构建并在你自己的 GPU 上验证是运维方的责任——本仓库不发布预
  构建或预验证镜像。
- 没有 RL pip extra。不要安装额外 extras；使用与 Pretrain/SFT/CPT 相同的
  `pip install --no-deps -e ".[data]"` 流程，并按完整 Dockerfile 定义准备
  vLLM 与 torchmonarch。

共享 `ModelConfig`/`TrainConfig` 字段见 [API 参考](api.md)，通用
checkpoint/导出流程见[训练指南](training.md)。

## 检查点和权重校验开销

实测 16B MoE 每次同步 DCP 保存写入约 125 GB，每次全量 CPU SHA-256 校验含设备拷贝约 34 秒。生产长跑可设 `train.ckpt_interval=10`、`train.keep_latest_k=2`（不允许 1）。故障时可能丢失上次保存后的更新；末步强制保存。严格恢复验收仍应每步保存。

`weights.verification_mode` 默认为 `"full"`。选择 `"sampled"` 时，TitanInfra 启动器会通过 vLLM 的 `--worker-extension-cls` 与 `--middleware` 自动加载内置扩展（`titaninfra.rl.backends.vllm.digest_extension`），使全量响应声明 `supports_tensor_names: true`，并在 worker 端先按 `tensor_names` 过滤再做 CPU 哈希；未具备该能力的外部服务端会在首次采样时响亮报错。启动、恢复、每隔 `weights.full_verify_interval` 个版本（默认 20）和末步均全量校验。普通步跨副本对比轮换抽取的 16 个张量，可能漏检未采样的差异。在 Kimi-VL-A3B 双训练卡/双推理卡布局上，组合 `ckpt_interval=10` 与采样校验将 12 次更新吞吐从 18.52 提升至 **46.60 updates/hour（2.52×）**，普通步中位耗时降至 32.96 秒，checksum RPC 从约 33 秒降至 0.03–1.73 秒。变化数量以各张量上次观测值为基准。

### Kimi-VL 图文会话

`image_inputs=True` 支持 Kimi-VL-A3B GRPO 的 1–8 轮消息，要求 `cp=1`，关闭专家回放与压缩。每轮按序提交全部图片。EXTEND 核对原始采样前缀和历史图片身份，仅训练助手采样位置。可选异步 `score_session(session_id, policy_version)` 在关闭前返回模型不可见的 `SessionScore`。`require_session_score=True` 时缺失回执会排除轨迹；身份、轮数错配或分数非有限值也会排除轨迹。

## Inkling 2 Mini（实验性）

[示例](../../examples/rl/inkling2_mini_grpo.py) 要求[转换后的浮点权重](../en/training.md#inkling-2-mini)、`inkling2_loop/Mini`、`inkling2_loop` 渲染器、同步 GRPO、`tp=cp=pp=1`、标准 EP、冻结视觉塔与投影层、NCCL，且关闭专家回放。`<|end_message|>` 分隔内容块，`200006` 结束采样。已验证 nightly 将 `200005` 展开为标记和每格一个 `200054`；训练占位范围只含网格。可选 BF16 插件已通过稠密参数与专家参数的 NCCL 局部换权测试。图像 GRPO 仍未开放。

将 `TITANINFRA_INKLING2_RAW` 指向原始量化快照，`TITANINFRA_INKLING2_VLLM` 指向已安装 BF16 插件的独立 vLLM 可执行文件。训练端使用转换后的浮点目录。四个 TP1 推理副本与 EP4 训练进程同卡部署，使用一级休眠、0.40 推理显存比例、八块损失计算和 `MuonAdamW`（`muon_lr=1e-4`）。换权时交错排列 W13 的 gate 与 up 行以匹配原生 SwiGLU。

GSM8K 在推理强度 0.1 下答对 64/72 题，所有组内奖励方差均为零。冒烟测试改用固定版本的 OpenMathInstruct-2 `train_1M` 训练集和严格 boxed 评分。以种子 0、温度 1、推理强度 0.1 和 1024 词元回答预算筛选出八道题，每题八次采样答对 2–6 次。每次从流中读取两道新题。三次尝试中有一个空批次，成功提交版本 1 和 2，接受 12 条、排除 12 条、待处理 0 条。两个版本的四个副本校验均一致，视觉权重摘要保持不变。
