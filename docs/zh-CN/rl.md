# 原生 RL（GRPO）

[English](../en/rl.md) · [README](../../README.zh-CN.md) · [API 参考](api.md) · [训练指南](training.md)

**1.2.0 新增。** TitanInfra 发布首个原生 RL 模块：以 message 为核心、严格同步的
GRPO 训练器。它是 `titaninfra.rl` 下的独立公开 API——复用与 Pretrain/SFT/CPT
相同的 `ModelConfig` 和 `TrainConfig`，但拥有独立的 trainer facade 和独立的
rollout/update 运行时。根包 `titaninfra` 不会 re-export RL 名称，RL 也没有单独的
pip extra：它与主包一同发布。

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig
```

本 release 刻意保持窄支持面。它用一套原生、全类型化的 recipe 接口取代了 legacy
externally backed RL engine，并在下文明确定义支持矩阵。专门的门禁会拒绝非法组合，
但配置能够成功构造并不代表未记录的特性也受到支持。

## Quick Start

仓库中提供两个完整 recipe：

| Recipe | 说明 |
|---|---|
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | 最小 GRPO 运行：来自 GSM8K 风格数学 prompt 的小规模 group、frozen-policy 预检，以及完整的 strict-native 一致性配置。 |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | 更宽的 recipe：更大的 sibling group 与并发 rollout group、分块 lm_head+loss、预检与周期性 frozen-policy 评估，以及可选诊断。 |

两者都提供无参 `build_config()` 工厂。导入任一示例或调用 `build_config()`
不会执行任何 I/O、不会启动服务，也不会触碰 GPU；它只会构造并校验冻结的
`RLConfig`。这就是 CPU 环境下支持的全部能力：**在仅 CPU 的机器上，
你只能构造和校验配置。** 真实训练需要 GPU（见下文的运行时环境）。

```python
from examples.rl.kimi_math import build_config

config = build_config()  # recipe 参数：dump folder、server URL 等
trainer = RLTrainer(config=config, hf_ckpt_path="/models/Kimi-VL-A3B")
result = trainer.run()
```

构造 `RLTrainer` 没有任何副作用；`run()` 会校验 recipe、装配 Monarch 运行时、
执行严格同步的 step 循环，并返回 `stage="rl"` 的 `RLResult`，其中包含
checkpoint/run 目录、manifest 路径、已提交的 optimizer 更新数和最终 policy
version。每次运行还会把 resolved-config 记录和 manifest（逐步的
accepted/excluded/pending 闭包与失败统计）写入运行目录。

## 配置结构

`RLConfig` 是唯一的根 recipe。`RLConfig.model` 与 `RLConfig.train` 正是
Pretrain、SFT、CPT 使用的那两个 `ModelConfig`/`TrainConfig` 类——不存在
RL 专属副本，也不做字段翻译。其余 section 都是小型冻结 Pydantic 模型
（`extra="forbid"`），拼错或不支持的字段会在构造时直接报错：

| Section | 作用 |
|---|---|
| `algorithm`（`GRPOConfig`） | group size、每次更新 prompt 数、clip、`kl_coef`、advantage 归一化、loss 归约方式。 |
| `environment`（`FunctionEnvConfig`） | prompt 数据集与 rollout 函数的可信 import 路径，以及轮次/token 预算。 |
| `rubric`（`FunctionRubricConfig`） | reward 函数的可信 import 路径。 |
| `rollout`（`RolloutConfig`） | 采样点、prompt/response token 预算、logprob 模式、seed。 |
| `resources`（`MonarchConfig`） | trainer/generator GPU 数量、rollout worker、并发、device id、可选共置。 |
| `generator`（`VLLMConfig`） | 原生 vLLM generate server：URL、采样镜像、server 上下文、prefix caching。 |
| `weights`（`VLLMWeightConfig`） | trainer 与 generator 之间的权重传输后端与 dtype。 |
| `schedule`（`SyncConfig`） | 严格同步调度标记与空步预算。 |
| `stability`（`StabilityConfig`） | 一致性门模式与阈值（recipe 必须显式写出）。 |
| `rollout_test` / `evaluation` | 可选的 frozen-policy 预检与周期性固定样本评估；默认 `None`。 |
| `diagnostics`（`DiagnosticsConfig`） | 可选的重诊断产物；标量指标与样本身份始终记录。 |

## 函数式环境与 rubric

环境是函数式的，而不是基于类：可信数据集 import 路径产出 `Sample` 记录
（messages 加 metadata），可信 rollout 函数把每个样本变成单轮 completion。
rubric 是可信 reward 函数 import 路径，为每个 rollout 打分。两者都是符合严格
模式的 `module:attribute` import 路径，因此 recipe 会显式指名其代码，resolved
config 也会如实记录。

`environment.max_turns` 必须为 `1`：本 release 的环境严格单轮。多轮循环、
tool-use agent 轨迹和环境状态都不在支持范围内。

`environment.dataset_mode` 默认是 `stream`：每次更新消费新 prompt，resume 按
唯一样本游标跳过已消费数据。显式 `fixed_batch` 则让同一批
`num_prompts_per_step` 个唯一样本在每次更新时重新 rollout，resume 不再跳过
固定题集。`num_prompts_per_step × group_size = train.global_batch_size`。
重复 prompt 但重新生成 completion 不等于对旧 completion 做 off-policy 回放。
fixed-batch 是 train-fit/过拟合诊断模式，其 preflight 必须使用完全相同的
batch size。OpenMath 的 `build_config()` 固定 16 题，每题生成 16 个回答；
独立的 held-out 评估必须使用不相交的 problem ID 集合。

## Message、token 与 logprob 路径

RL 全链路以 message 为核心。Prompt 是 TitanInfra rich messages；`renderer`
记录原生 family 模板（`kimi_vl`），并与 SFT 共享原生 prompt 渲染契约。
Completion token ID 与 behavior logprob 始终保持生成时的原值，训练样本桥接层
绝不会从解码文本重建它们。Token 预算同时约束训练路径（`train.seq_len` 覆盖
`max_prompt_tokens + max_response_tokens`）和服务路径（vLLM server 上下文必须
覆盖同一预算）。

唯一支持的采样点是 `temperature=1, top_p=1, top_k=0` 加 processed logprobs，
rollout 配置与 vLLM server 配置必须一致。Token provenance 会被显式保留，
processed behavior logprob 不被假定为与训练侧重算值逐位一致，可选 ULP observer
负责测量这种差异。GRPO loss 基于原始 token 在训练侧 logits 上计算，behavior
logprob、advantage 与 loss mask 按 token 对齐。

## 运行时：Monarch、vLLM、NCCL 权重与 DCP 事务

运行时在同一 NCCL world 上分为两侧：

- **Trainer 侧。** 模型在 FSDP 下训练并使用 expert parallelism；支持拓扑为
  TP=PP=CP=1，EP=2（两卡）或 EP=4（四卡）。每次提交的 optimizer 更新都会
  闭合一个同步事务：rollout 静默化（quiesce），trainer 通过 NCCL 把更新后的
  权重发布给每个 vLLM replica（`weights.backend="nccl"`，bfloat16 传输），
  每个 replica 校验已发布版本，并在新版本准入任何行为 rollout 之前，用
  born-fresh probe 对服务中的权重做一次探测 rollout。
- **Generator 侧。** 每个 generator GPU 上一个单卡 vLLM replica，通过原生
  generate-server 接口服务 rollout。默认静态调度下，trainer 与 generator
  GPU 是不相交的集合。
- **Checkpoint。** 每次提交更新同时写入 DCP checkpoint。恢复按已提交屏障
  （committed barrier）设计：`train.ckpt_interval` 必须为 `1`，
  `train.async_checkpoint` 必须为 `"disabled"`。Resume 兼容性仍是验证边界，
  不支持两 rank 到四 rank 的 optimizer reshard。

## 支持矩阵

下表是 1.2.0 RL release 的支持范围，不表示其他组合可用：

| 维度 | 本 release 支持 |
|---|---|
| 模型 | `kimi_k2_7/Kimi-VL-A3B`（固定的上游配置） |
| 并行 | TP=PP=CP=1；FSDP 之上 EP=2 或 EP=4 |
| 拓扑 | 默认 trainer/generator GPU 静态不相交；4 trainer + 4 generator 共置为 **opt-in**（`resources.colocate_generators=True`） |
| 算法 | 同步、单轮 GRPO |
| 优化器 | AdamW，fp32 master weights 与 fp32 optimizer state |
| Loss | `kl_coef=0`，`loss_reduction="token_mean"` |
| 采样 | `temperature=1`、`top_p=1`、`top_k=0` |
| 一致性 | 仅 `stability.mode="strict_native"` |
| Checkpoint | `ckpt_interval=1`，`async_checkpoint="disabled"` |

其他一切——多轮或 agentic 训练、prefill/decode（PD）分离、异步 RL 调度、
其他模型与其他优化器——**都不在本 release 已验证的支持范围内**。不要把配置
成功构造视为支持证据。我们也不承诺该模块的任何收敛速度或性能水平；公开
recipe 是用于验证契约的有界配置。

## Expert replay（experimental，默认关闭）

`GRPOConfig.expert_replay` 可以捕获并重放 vLLM 返回的 MoE routed-expert
决策，且固定绑定 `kimi_k2_7/Kimi-VL-A3B` 架构。它严格属于 experimental，
默认关闭，并要求 generator 开启 prefix caching。请勿在其上构建生产工作流。

## 诊断边界

训练标量指标与样本身份始终记录且无法关闭。其余重诊断都通过
`DiagnosticsConfig` 可选开启：

- `record_rollouts` 持久化完整原始 rollout JSONL（全文、token id、behavior
  logprobs）。默认关闭；不请求就绝不会创建该文件。
- 针对服务权重的 weight ULP 证据按 tensor 有界采样；它是关于权重传输的
  证据，不是逐位一致的证明。
- `logprob_ulp` 基于已有训练 logits 重算逐 token logprobs 用于 ULP 诊断；
  它不改变训练数学。
- 分块 lm_head+loss（`num_loss_chunks > 1`）用于控制激活内存，同时保持全局
  token-mean 归一化；分块不是逐位一致的声明。
- 周期性 frozen-policy 评估在固定样本快照上报告带 bootstrap 区间的 reward。
  它是当前 policy 下的 train-fit 证据，不是留出集泛化能力，也绝不会推进
  训练数据游标。

## 运行时环境

RL 运行需要完整 GPU 依赖栈：

- 公开 [Dockerfile](../../Dockerfile) 提供已验证的基础运行时：Ubuntu 24.04
  上的 CUDA 13.2 + cuDNN、Python 3.12，以及固定的 TorchTitan revision
  `3f967b109edc0c3653fd5a7c82152636a0cb6cdd`（已核实包含本模块依赖的上游
  `torchtitan.rl` 包和原生 LoRA checkpoint 类型映射）。
- [docker/titaninfra-full.Dockerfile](../../docker/titaninfra-full.Dockerfile)
  在此基础上定义完整上游 GPU 环境：PyTorch 2.15、vLLM 0.33.x、
  torchmonarch 0.7.0、DeepEP、FlashMLA 与 MosaicML Streaming。该镜像只是
  构建定义；在你的 GPU 上构建并验证它是使用者的责任——仓库不发布预构建或
  预先验证过的镜像。
- RL 没有 pip extra。请勿安装额外 extras；与 Pretrain/SFT/CPT 使用相同的
  `pip install --no-deps -e ".[data]"` 流程，vLLM 与 torchmonarch 按完整
  Dockerfile 中的定义安装。

共享的 `ModelConfig`/`TrainConfig` 字段见 [API 参考](api.md)，通用
checkpoint/export 工作流见[训练指南](training.md)。
