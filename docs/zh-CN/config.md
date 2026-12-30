# 配置参考

[English](../en/config.md) · [README](../../README.zh-CN.md) · [API 参考](api.md)

## 查看全部配置字段

所有配置类型都从 `titaninfra.config` 导入。可先浏览 [README 的配置索引](../../README.zh-CN.md)，
也可以在 IDE 里输入 `from titaninfra.config import`，通过自动补全跳转到定义。

| 公开名称 | 用来调整什么 |
|---|---|
| [`ClusterConfig` 和 `preflight`](#在-cpu-上检查-gpu-分配) | 节点数、每节点 GPU 数，以及在 CPU 上检查候选分配的函数 |
| [`CompileCacheConfig`](#compilecacheconfig) | 重启时复用本地编译缓存或导入经过校验的缓存种子 |
| [`KernelConfig`、`FusedSwiGLU`、`MoonViTSDPA`](#kernelconfig) | 按需替换稠密 Qwen3 的激活函数或冻结的 MoonViT 注意力 |
| [`ModelConfig`](#modelconfig) | 模型系列与规格、精度、注意力、[MoE 路由与损失](#moe-模型选项)、激活重计算和并行策略 |
| [`LoRAConfig`](#lora) | 用 `model.lora` 指定适配器秩、缩放系数、目标投影和全量训练模块 |
| [`StreamConfig`](#streamconfig) | 数据源、分词、打包、历史策略与混流 |
| [`TrainConfig`](#trainconfig) | [数据加载](#选择训练数据加载方式)、优化器、学习率、批量、步数、[图捕获与预处理](#图捕获与预处理)、验证 |
| [`AdamWConfig`、`MuonAdamWConfig`、`DistMuonConfig`](#优化器与-lr-调度) | `train.optimizer` 的参数分组、基础学习率、矩状态和矩阵更新 |
| [`CosineSchedulerConfig`、`LinearSchedulerConfig`、`SqrtSchedulerConfig`、`ConstantSchedulerConfig`](#优化器与-lr-调度) | `train.scheduler` 的预热和衰减曲线 |
| [`LoggingConfig`](training-settings.md) | 标量上报、探针、[性能分析](#profilingconfig)、RL 记录和检查点写入 |
| [`MTPConfig`、`DSparkConfig`](#多-token-预测) | 预训练、CPT 和 SFT 的内置预测头或独立草稿 |
| [`SpeculativeDecodingConfig`](rl-settings.md#选择推理时使用的草稿) | 为支持的生成服务单独开启推测解码 |
| [`RLConfig`](rl-settings.md#1-配方) | 任务、采样、算法、调度和策略发布 |
| [`StreamTrainingConfig`](rl-settings.md#streamtrainingconfig) | 串行、提前和自适应梯度累积的时机与组数 |
| [`GPUSet`、`PlacementConfig`、`resolve_placement`](#检查-rl-的-gpu-归属) | 在 CPU 上检查各角色使用的 GPU 卡位 |
| [`ColocatedGPUConfig` 或 `DisjointGPUConfig`](rl-settings.md#5-资源) | 训练卡分配、生成副本、每卡显存预算和休眠 |
| [`VectorEnvironmentConfig`](rl-settings.md#vectorenvironmentconfig) | 同步 GRPO 的仿真器工厂、每卡并发会话数和组批等待时间 |
| [`RLGeneratorConfig`](rl-settings.md#rlgeneratorconfig) | 生成服务、上下文、前缀缓存和超时 |

在 CPU 上运行下面的代码，可以列出 `titaninfra.config` 的 118 个公开名称。
示例会显示 `preflight`、`normalize_legacy_placement`、`resolve_placement` 和
[`inkling2_loop_settings`](training.md#inkling-2-mini) 的调用签名。
每个 Pydantic 字段依次显示类型、必填标记或默认值、约束元数据。
`PackStrategy` 和 `ScheduleMode` 会列出所有可选值。
示例只读取定义，不调用默认值工厂，不打开数据集、加载权重或启动训练进程。

```python
from dataclasses import is_dataclass
from enum import Enum
from inspect import signature

import titaninfra.config as config


def describe(cls):
    if not isinstance(cls, type):
        print(cls.__name__, signature(cls))
        return
    if issubclass(cls, Enum):
        print(cls.__name__, [member.value for member in cls])
        return
    if is_dataclass(cls):
        print(cls.__name__, signature(cls))
        return
    for name, field in cls.model_fields.items():
        if field.is_required():
            default = "<required>"
        elif field.default_factory is not None:
            default = "<factory>"
        else:
            default = repr(field.default)
        print(f"{cls.__name__}.{name}", field.annotation, default, field.metadata)


for name, cls in sorted(vars(config).items()):
    if name in config.__all__:
        describe(cls)
```

[`EvalConfig`](public-api.md#evalconfig)、[`LLMJudgeConfig`](rl-settings.md#llmjudgeconfig)
和 [`TemplateConfig`、`RoleTag`、`BlockTag`](public-api.md#templateconfig) 是冻结的 dataclass。
用 `inspect.signature(config.EvalConfig)` 查看参数顺序和默认值，未给出默认值的参数必填。
这些类允许位置参数，可用 `dataclasses.replace(obj, ...)` 创建修改后的副本。
它们没有 `model_fields` 或 `model_validate()`。

只看一个配置类时，把最后的循环替换为 `describe(config.TrainConfig)`。
`<required>` 表示必填，例如 `ModelConfig.param_dtype` 和 `RLConfig.schedule`。
`<factory>` 表示构造对象时才生成默认值。直接显示 `None` 则表示默认值就是 `None`。
有声明默认值的字段也可能要求显式选择。例如 `CosineSchedulerConfig.warmup_steps`
显示为 `200`，构造时仍须[指定一种预热方式](#优化器与-lr-调度)。
[MuonAdamW](#muonadamw) 还须显式填写十项矩阵参数。实际取值以校验后的配方为准。

**启动前还要校验完整配方。** 字段元数据会显示数值范围，例如
`TrainConfig.steps` 默认为 `100`，`ge=1` 表示填写的步数至少为 1。
部分规则由校验器执行。例如 `CheckpointSchedule(interval=10, keep_latest_k=2)`
表示每更新十步保存一次，保留最近两个检查点。
设为 `keep_latest_k=0` 可保留全部检查点，填 `1` 会校验失败。

从 `titaninfra` 导入 `OfflineTrainer`、`RLTrainer` 和 `TrainResult`，从 `titaninfra.rl` 导入 `RLResult`。
两种训练器都在调用 `.run()` 时启动。配方中保存的可信数据集工厂路径见 [RL 参数指南](rl-settings.md#2-任务)。

用 `MoEBiasSchedule` 设置专家偏置更新，消息结构见[数据格式](data.md)。
恢复训练时沿用当前配方的配置，从检查点加载权重和训练状态。改动注意力、路由或训练目标前，请核对[完整 DCP 恢复条件](training-settings.md#完整-dcp-恢复条件)。

**哪些设置需要一起改？** 先按下文确定设备布局和批量，再参考
[Kimi-VL 训练教程](training.md)运行完整脚本。重启前请核对
[检查点选择、日志和诊断开销](training-settings.md)。
TitanInfra 把下列对象转换为 TorchTitan v0.5.0 的训练器配置。
[训练依赖组](../../README.zh-CN.md#elastic-grain) `.[train]` 固定使用
`torchtitan==0.5.0+titaninfra.grain019` 和 `grain==0.2.19`。数据流预算、实验归档和诊断调度由 TitanInfra 管理。

## 启动前校验

对于 Pydantic 配方，可以直接构造配置，也可以把字典传给 `model_validate()`。两种方式都会校验默认值，
拒绝未知字段，包括拼错的嵌套键。无效值或不兼容的组合会直接引发
`pydantic.ValidationError`。用 `exc.errors()` 查看字段路径（`loc`）和原因（`msg`）。
数值须有限，批量和学习率请直接填写数字。比如 `global_batch_size=0`、`lr=True`
和 `muon_lr="0.02"` 都会报错。

赋值和复制见[修改配方](training-settings.md#修改配方)。读取旧模型与训练配置时，
只有显式调用 [`from_manifest`](training-settings.md#读取旧清单) 才能接受已移除开关的
历史值 `False` 和旧激活预算 `0.5`。

## CompileCacheConfig

`OfflineTrainer` 和 `RLTrainer` 的默认运行时通过这项启动策略控制编译缓存。
策略不会改变 `TrainConfig`、`RLConfig`、检查点身份或模型的[编译设置](#激活与编译区域)。

| 字段 | 默认值 | 用途 |
|---|---|---|
| `mode` | `"auto"` | 为当前作业选择 `auto`、`cold`、`warm` 或 `off`。 |
| `directory` | `None` | 可信的节点本地缓存根目录。省略时由部署环境选择。 |
| `shared_directory` | `None` | 可信的只读目录，其中包含缓存种子清单 `manifest.json`。 |
| `seed_sha256` | `None` | 从独立可信渠道获取的 `manifest.json` 的 SHA-256 摘要，使用 64 位小写十六进制字符。 |

两个目录须使用互不重叠的绝对路径，不得包含空白字符、符号链接或 `..` 路径分量。
本地根目录应归运行作业的账号所有，权限设为 `0700`。

使用共享种子时，启动器通过 `shared_directory` 定位 `manifest.json`，
再按清单中记录的绝对路径读取源文件。请等可信构建停止写入后，在最终路径封存，
并在各消费节点将该路径挂载为只读。把文件和清单一起移到新路径不会更新清单。
当原路径不可用时，`auto` 在本地未命中后会从新目录开始，`warm` 则会在启动前报错。

即使配方使用默认内核，运行时也会核对已安装的 TorchTitan 版本。
种子清单中的 `torchtitan` 字段缺失或版本不同，都视为不兼容。
使用 `warm` 前，请在目标软件环境中重新构建这类种子。

[Qwen3 对话 GRPO](rl-settings.md#qwen3-对话-grpo) 的缓存标识包含共享权重导出检查。
启用融合 SwiGLU 后，训练和生成两端会一起切换到独立的工作区。
只修改这些 Qwen3 专用检查和绑定时，默认 Kimi RL 的缓存标识保持不变。修改训练端或生成端的共用代码则会切换到新目录。
升级后若源码摘要发生变化，请重新准备 `warm` 种子。
各缓存项能否使用仍由编译器原生检查决定。

在 PyTorch 2.16.0 上，如果两次作业都已设置 `TORCH_COMPILE_ON_ONE_RANK=1`，
共享种子还可携带 CUDA FlexAttention 的原生算法选择表。启动器会保留该开关的原值。
封存时会跳过空表和混有其他算子的表。`cache_receipt.json` 中
`by_cache.inductor_selector` 的计数只表示工作进程拿到了私有副本。
实际复用情况要检查调优调用记录。

启动时，`CompileCacheConfig.from_env()` 从 `TITANINFRA_COMPILE_CACHE` 读取 JSON。
未设置该变量时，启动器会保留已识别的外部缓存路径（如 `VLLM_CACHE_ROOT`）。
若也没有这类路径，默认采用 `auto`。
跨作业复用时，用 `directory` 或 `LOCAL_CACHE_ROOT` 指向持久的节点本地存储。
二者都未设置时，启动器优先检查 `/dev/shm`。若目录不可用、空间已满或挂载了
`noexec`，则依次检查系统临时目录和 `/tmp`。大作业启动前请确认实际路径和剩余容量。
临时缓存可能在作业间被清理。并发作业请用独立进程启动。
编译器频繁写入小文件，建议把可写缓存放在节点本地 SSD 或容量充足的本地 tmpfs 上，
共享存储用于只读种子和作业输出。未设置 `TITANINFRA_COMPILE_CACHE` 时，
若 `TRITON_CACHE_DIR` 与启动器默认值 `$LOCAL_CACHE_ROOT/triton` 不同，
启动器会跳过缓存托管。只修改 `LOCAL_CACHE_ROOT` 会继续使用原来的自定义路径。
[vLLM 0.35](https://docs.vllm.ai/en/v0.35.0/design/torch_compile/)
会保留显式指定的 Triton 目录。自行管理路径时，冷启动对照的每次运行都要使用
全新的 `TRITON_CACHE_DIR`、vLLM 和 Inductor 目录。使用启动器托管时，选择
下方的 `cold` 即可，保留原有缓存。
若启动脚本设置了 `PYTORCH_KERNEL_CACHE_PATH`，请在启动工作进程前创建目录并确认
工作进程有写入权限。若 PyTorch 提示已禁用这项缓存，请单独检查该路径，即使
Inductor 和 Triton 的目录都能正常使用。

- `auto` 优先检查本地缓存。提供两个种子字段后，本地未命中时会尝试从共享目录导入。种子校验失败时改用新目录。
- `cold` 从全新的私有目录开始，同一作业内可以复用缓存。
- `warm` 要求同时提供两个种子字段。清单摘要、工作负载兼容性或缓存文件校验失败时会中止启动。私有副本通过校验也不保证运行时命中。
- `off` 为当前作业隔离缓存目录，在后端支持的范围内关闭持久缓存复用。原生工具仍可能写入私有临时文件。

`cold` 和 `off` 都要省略两个种子字段。下面的示例为一次冷启动准备环境变量，
不会修改父进程。用 `subprocess.run` 启动作业时传入 `env=job_env`，
确保子进程在导入编译后端前收到设置。

```python
import os

from titaninfra.config import CompileCacheConfig

policy = CompileCacheConfig(mode="cold")
job_env = {**os.environ, **policy.to_env()}
assert CompileCacheConfig.from_env(job_env) == policy
```

**测量重启成本时**，用 `auto` 在两个独立进程中依次执行同一配方。
等第一个进程成功退出，再启动第二个。两次共用同一个私有缓存根目录，
输出分别写入不同目录。按启动回执核对每次实际使用的缓存来源。
如果已在 CPU 上预构建，两次都可能显示 `local`。

**比较两种配方时**，先确认它们都兼容同一份已验证的种子，再用 `warm` 为两组准备独立副本。
两组保持 `train.seed`、数据顺序和采样种子一致。比较吞吐前，再核对实际动作
和参与 loss 计算的 token 数。种子相同仍可能产生不同的训练量。

**启动前**，用原配方和本次策略查看
`plan.explain(model=model, train=train, compile_cache=policy).compilation.compile_cache`。
RL 用 `rl=rl` 替换 `model` 和 `train`。此处省略策略时始终按 `auto` 分析，不读取环境变量。
`eligible_regions` 列出可跨作业复用的候选区域。`pending_facts` 列出仍需工作进程确认的事实，
包括兼容性、实际接收的缓存文件、命中、未命中、重新编译和原生构建。

**短实验**可逐个区域判断是否回本。从 `titaninfra.planning.resolution` 导入
`CompileCostReceipt` 和 `RuntimeReceipt`，将
`RuntimeReceipt(rank=rank, compile_cost=cost)` 作为 `observed` 传给
`plan.explain`。构造测量记录 `cost` 时，`region` 应为计划内的区域，或工作进程通过
`local_compile_regions` 回报的区域。只有形状、软件、设备布局、数值设置和初始缓存
都可比时才设置 `comparable=True`。计入无法被其他工作覆盖的准备和收尾时间。

仅当 `expected_calls * measured_savings_per_call_s > exposed_setup_s` 时，
报告中的 `compilation.compile_cache.break_even` 才为真。打平返回 `False`，
缺少测量或条件不可比时返回 `None`。冷启动同样可以做这项判断。
结果不会改变编译设置，也不能证明缓存命中。

**启用托管缓存时**，在启动日志的 `Compiler cache` 条目中查找 `receipt=` 指向的 `launch-*.json`。
其中 `environment` 记录当前 rank 或 RL 控制器实际使用的后端路径，
多次启动可能复用同一路径，请用 `TITANINFRA_COMPILE_CACHE_LAUNCH_ID` 核对工作进程的记录。
`effective_options` 记录启动器的编译选项，包括 `PYTHONHASHSEED` 和
`TORCHINDUCTOR_FX_GRAPH_CACHE`。未设置的变量记作 `null`，与 `""` 和 `"0"` 分开。
旧记录缺少这个字段时，无法确认工作进程继承了哪些选项。
`source` 标明来源（`local`、`seed` 或 `fresh`），`reason` 说明回退原因。
`source=local` 表示重新打开了兼容的工作区。实际命中次数要另查工作进程的计数。

若 `reason` 包含 `local ready marker truncated`，说明私有的 `ready` 文件为空，
或只保留了合法构建目录名的开头。`auto` 会保留原目录，优先尝试已配置的种子，
没有可用种子时从新目录开始。作业成功后才能发布新标记，无需手动清理。

对托管的训练 rank、RL 控制器以及训练和生成 actor，在 `run.json` 的
`compile_cache.environment` 中核对环境。进程结束后，`compile_cache.events`
记录本进程的 FX 和 AOT 计数增量。CPU 采样工作进程可能没有这一节。
缺失的计数表示未知。

当 Dynamo 历史记录完整覆盖观测区间时，`dynamo_guarded_compiles` 统计成功生成守卫的前向编译，
`dynamo_recompiles` 统计其中的重编译。即使 FX 命中，后者也可能增加。
历史记录缺失或覆盖不足时，两项均为未知。`inductor` 下的
`select_algorithm_autotune` 统计算法选择器调用基准测试的次数。
在 PyTorch 2.16 中，`async_compile_cache_miss` 统计 Triton 请求，
其中也包含会增加 `async_compile_cache_hit` 的调用。实际构建次数需要单独核实。

[多机启动器](../../scripts/tools/launch_multinode.sh) 默认设置
`TORCHINDUCTOR_FX_GRAPH_CACHE=0`，Triton 仍可复用编译好的内核。
对比 FX 开关对重启的影响时，请给两组作业分配独立目录，放入相同的初始调优数据。
两组的 `TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE` 设置要一致，
并逐个核对工作进程实际使用的选项。即使 FX 命中，归约内核的选择仍可能变化。
先核对实际使用的内核、梯度、损失和 MoE 路由，再比较作业总耗时。
分别测量冷启动、新进程按相同序列长度恢复和换用新长度的耗时。
新形状仍可能触发调优，因此即使恢复后的首步更快，作业总耗时也可能持平。
比较时要计入检查点加载、保存和进程退出的时间。

TorchTitan 为训练 rank 设置随机种子时，可能会改写 `PYTHONHASHSEED`。
核实这一变化后，`compile_cache.environment` 保留启动值，
`compile_cache.events.torchtitan_pythonhashseed` 记录新子进程可继承的值。
当前解释器的哈希行为保持不变。请查看各子进程自己的记录，确认其设置和缓存命中。
若退出时托管路径、启动标识、模式或跟踪的选项有无法解释的变化，
`environment_changed` 表示本段计数无效。

对 vLLM，可在生成器原生日志中查找 `vllm_compiler_cache`。
它记录工作进程在通信组初始化前首次检查权重通道时的累计计数。
vLLM 可能在此之前修改编译选项，请单独核对它的实际环境。
每个生成器只有一个工作进程时，`inductor_layout` 可以标出 `VLLM_CACHE_ROOT`
下当前模型的 `rank` 或 `aot` 目录。它记录写入位置，命中次数需另行核对。
跳过检查或过滤了这条日志时，无法从中判断命中情况。

在 FlashInfer 0.7.8 中，`Preloaded 21/21` 表示工作进程把 21 条调优记录读入内存。
对同一算子和执行器，带有 `source=managed cache` 的 `Config cache hit` 日志
只打印一次。一行日志能确认至少一次命中，各形状的命中率仍未知。
比较两次启动时，可以单独查看引擎初始化中的调优耗时，计算作业总耗时时只计一次。

**可选的 RL 预构建。** 分配资源前，可在部署主机上调用
`titaninfra.compile_cache.launch` 中的 `prepare_rl_cache(rl)`。
配方、缓存策略、缓存根目录和软件环境须与控制器一致。
如果启动脚本设置了 `LOCAL_CACHE_ROOT`、`PYTHONHASHSEED` 或
`TORCHINDUCTOR_FX_GRAPH_CACHE`，预构建时也要设置相同的值。
例如，`launch_multinode.sh` 默认将 FX 设为 `0`。预构建时若没有设置该变量，
缓存标识就会不同。直接用 Python 启动也可能在 `/dev/shm` 下选择不同的子目录。
仅 `auto` 模式下的 `kimi_k2_7/Kimi-VL-A3B` 支持在兼容主机上用 CPU
预构建部分 FlashInfer 工具。当前仅支持[已验证的 SM90a GPU](../../titaninfra/compile_cache/flashinfer.py)
及配套的 `flashinfer-python` 和 `flashinfer-cubin`。
[仓库镜像](../../Dockerfile)使用 `0.7.8`，已有的 `0.7.6.post1` 部署使用独立目录。
两个包的版本都必须与工作目录的回执一致。跳过本地构建前会检查所需的动态库和 Ninja 依赖。
只有生成器确实使用 FlashInfer 采样时，
才需要调用 `prepare_rl_cache(rl, include_sampling=True)`。
无法预构建时，作业仍可按需编译。请将准备时间和 GPU 占用时间分开记录。

预构建子进程使用 `umask 0077`，调用方的文件权限设置保持不变。
训练日志出现 `Untrusted local cache entry` 时，请检查所报路径的属主和权限。
如果目录或文件允许同组用户写入，缓存就无法复用。下次启动时请使用私有目录，
限制新文件的写权限，并保留完整性检查。

**预构建后启动仍然很慢时**，先对照预构建回执核实实际加载的动态库和 Ninja 构建日志，
再按算子和 token 数检查生成器的 FlashInfer 调优日志及已保存的结果。
CPU 预构建只准备工具库。某个形状的候选算法如果全部失败，GPU 仍可能逐层重复调优。
统计总耗时时，引擎初始化已经包含其中的调优时间，只计一次。

## KernelConfig

Kimi-VL-A3B 做 SFT 时，`KernelConfig(overrides=(MoonViTSDPA(),))` 可为冻结的视觉编码器
指定逐图 SDPA。使用 CUDA、BF16、语言侧 Flex 注意力、TP=CP=PP=1 及
`train.freeze_params=["vision_encoder"]`。省略 LoRA、MTP、视觉训练及视觉层学习率覆盖项。

省略 `model.kernels` 或传入 `KernelConfig(overrides=())` 都会保留模型原有组件。
唯一字段 `overrides` 接受元组，最多指定一个组件。下例仅在 CPU 上比较两份稠密 Qwen3 模型配置。
Grain 上请使用 CUDA、FlexAttention 和 `tp=pp=cp=ep=1`，保留原生投影层，省略 LoRA 与 MXFP8。
使用下列类型化配置，省略 `train.torchtitan_overrides` 中的工厂导入。

```python
from titaninfra.config import FusedSwiGLU, KernelConfig, ModelConfig

baseline = ModelConfig(
    name="qwen3/0.6B",
    dtype="bf16",
    param_dtype="fp32",
    ac_mode="none",
    compile=False,
    attn_backend="flex",
    attn_mask_type="block_causal",
)
choice = KernelConfig(overrides=(FusedSwiGLU(),))
candidate = baseline.model_copy(update={"kernels": choice})
assert baseline.kernels.overrides == ()
assert candidate.kernels == choice
restored = candidate.model_copy(update={"kernels": KernelConfig()})
assert restored.model_dump() == baseline.model_dump()
```

`FusedSwiGLU()` 会替换适用前馈层的 SwiGLU 激活函数。注意力、参数名称和配方中的
编译设置保持原样。请保留 `model.cpu_offload=False` 和 `model.kernel_impls=[]`，
并将 `train.torchtitan_overrides` 留空。融合实现会绕过 `fused_binary_activation`，
因此不能在 `model.local_compile_regions` 中显式指定该区域。
稠密 Qwen3、Qwen2.5 和 Llama 3 的旧配方如果通过 `train.torchtitan_overrides`
加载 `torchtitan_recipes.overrides.fused_swiglu.fused_swiglu`，也有同样的冲突。

Mini 的 `SiTUGLU` 带有两个软上限，替换成普通 SwiGLU 会改变计算结果。
NPU 也不支持此 CUDA 实现。

RL 仅支持在 [Qwen3-0.6B 对话 GRPO](rl-settings.md#qwen3-对话-grpo) 中使用此替换。
只设置一次 `model.kernels`，训练和生成两端同时生效。请省略 `train.data_loading`。
上例使用普通训练的 FlexAttention。RL 须改用 `attn_backend="varlen"`。

使用 `plan = preflight(model=candidate, train=train, cluster=cluster)` 检查兼容性。
预检通过后，再查看 `plan.explain(model=candidate, train=train).compilation.kernel_overrides`。
模型构建后，在负责这些层的各个工作进程的 `run.json` 中核对 `kernel_overrides`。
在历史 `model.pp > 1` 的任务中，即使单个 rank 的记录列出了全部层，状态也会保持 `pending`。
请按当前并行布局逐阶段核对各层归属。组件绑定成功后仍需验证数值一致性和训练效率。

## 在 CPU 上检查 GPU 分配

申请 GPU 前，先用 `ClusterConfig` 描述准备申请的资源。预训练和 SFT
把配方中的 `model` 和 `train` 传给函数 `preflight`。检查过程不启动训练进程，
也不读取训练数据或加载权重。

Grain 预检和加载器共用模型与注意力后端校验。受支持的 Qwen3、Qwen2.5
和 GPT-OSS 配方使用 `attn_backend="flex"`。Qwen3.5 须单独核实具体布局和[内置预测头](#多-token-预测)的限制。
Mini Grain 消息 SFT 可省略 `freeze_params`，也可设为 `["vision_encoder"]`，不能传空列表。
启动时加载器还会核对实际数据流和模型布局。

对每个候选规模，预检先按训练卡数解析 `dp_shard=-1`，再核对批量、优化器和数据结束策略。
例如，`qwen3/30B-A3B_titaninfra` 的 DP2 文本配方使用 MuonAdamW 和
`grain_end_policy="infinite"`。增加到四卡后，即使模型能分片，该配方也无法按 DP4 运行。
启用 CP 时，计算分片数还要除以 `cp`。预检不会改写原配方。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `nodes` | `1` | 省略 `node_counts` 时检查的节点数 |
| `gpus_per_node` | 必填 | 每个节点分给这次作业的 GPU 数 |
| `gpu_memory_gb` | `None` | 可选的单卡显存容量，按十进制 GB 计算（1 GB = 10⁹ 字节） |

### 检查 RL 的 GPU 归属

用 `resolve_placement` 在 CPU 上检查分配方案。下例用两张卡训练、一张卡生成，留出 3 号卡。

```python
from titaninfra.config import ClusterConfig, GPUSet, PlacementConfig, resolve_placement

cluster = ClusterConfig(gpus_per_node=4)
request = PlacementConfig(
    trainer_only=GPUSet(nodes=(0,), gpus=(0, 1)),
    generator_only=GPUSet(nodes=(0,), gpus=(2,)),
)
result = resolve_placement(request, cluster)
assert result.resolved.trainer == ((0, 0), (0, 1))
assert result.resolved.generator == ((0, 2),)
assert result.resolved.idle == ((0, 3),)
```

`GPUSet` 按指定顺序列出节点编号 `nodes` 和节点内的卡位 `gpus`，两者均从 0 开始。
省略 `gpus` 时，使用所列节点上分给本作业的全部卡位。每个卡位只能在
`PlacementConfig` 中出现一次。训练和生成共用的卡放入 `shared`，仿真器专用卡放入
`environment_only`。训练和生成各自至少要有一张可用卡。

返回的 `PlacementResolution` 保留原始请求 `requested` 和解析结果 `resolved`。
在 `ResolvedPlacement` 中，训练卡按 `trainer_only`、`shared` 排列，生成卡按
`shared`、`generator_only` 排列。`idle` 用（节点编号，节点内卡位）列出未分配的卡。

实际启动配方仍须配置 [`RLConfig.resources`](rl-settings.md#5-资源)。
当前单机启动器要求可选的 `RLConfig.placement` 与
`normalize_legacy_placement(resources)` 的结果一致。
仅解析多节点布局无法验证跨机启动或恢复。

### Mini 的两个数据并行副本

下面的完整示例可以直接在 CPU 上运行。传入 `node_counts` 时，只逐个检查指定的候选值。
这里枚举 1 到 8 个节点，配方中的 `dp_shard=-1` 保持不变，每种规模都独立推导分片大小。

```python
from titaninfra.config import AdamWConfig, ClusterConfig, CosineSchedulerConfig, ModelConfig, TrainConfig, preflight

cluster = ClusterConfig(nodes=2, gpus_per_node=8, gpu_memory_gb=96)
model = ModelConfig(
    name="inkling2_loop/Mini",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    freeze_expert_bias=True,
    dp_replicate=2,
    dp_shard=-1,
    tp=1,
    cp=1,
    pp=1,
    ep=8,
    ep_backend="standard",
)
train = TrainConfig(
    local_batch_size=1,
    global_batch_size=192,
    seq_len=2048,
    steps=100,
    optimizer=AdamWConfig(
        state_dtype="bf16",
        lr=1e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    ),
    chunked_loss=True,
    loss_num_chunks=8,
    scheduler=CosineSchedulerConfig(
        warmup_steps=5,
        min_lr_ratio=0.1,
    ),
    max_grad_norm=1.0,
    seed=42,
)

report = preflight(cluster=cluster, model=model, train=train, node_counts=range(1, 9))
print(report.summary())
print(report.valid_node_counts)
print(report.invalid_node_counts)
candidate = report.require_valid(nodes=2)
plan_json = report.to_json()
```

**选择两个节点。** 每节点 8 卡，数据并行副本数为 2，每个副本的分片大小为
`8 × 节点数 / 2`。EP8 要在同一副本内每 8 个 rank 组成一组。Mini 的 128 个路由专家
可以平均分给 8 个 rank，每个 rank 负责 16 个专家。还要检查每个副本的 rank 能否恰好分组。

| 节点数 | 每个副本的 rank 数 | EP8 检查结果 |
|---|---|---|
| 2、4、6、8 | 8、16、24、32 | 每个副本都能分成完整的 EP8 组 |
| 1、3、5、7 | 4、12、20、28 | 每个副本都剩 4 个 rank |

例如，3 个节点共有 24 卡，每个副本分到 12 个 rank，第二个 EP8 组还差 4 个 rank。
调用 `report.require_valid(nodes=3)` 会抛出 `ValueError`。选中可行规模时，
该方法返回对应的候选计划。省略 `nodes` 则选取 `cluster.nodes`，前提是已检查过这个节点数。

用 `report.summary()` 查看检查结果，用 `report.to_json()`
[保存计划并交给启动脚本](training.md#用保存的计划启动)。两者都省略本地路径和敏感值。
标记为 `pending` 的检查仍需验证。Grain 的实际打包和可用样本取决于数据，
显存峰值和通信耗时需要上机测量，调整节点数前还要单独核对检查点的恢复条件。

继续检查 `report.explain(model=model, train=train, nodes=2)`。
本例 `dp_shard` 从 `-1` 解析为 `8`，DP 为 `16`，EP 为 `8`。
`global_batch_size` 请求 `192` 行，Grain 解析为 `192 × 2048 = 393216` 个输入 token。
Grain 在启动时为每个加载池自动分配进程。
可按[核对计划与实际运行值](training-settings.md#核对计划与实际运行值)比对实测结果和参数组学习率。

#### 启动前检查显存与恢复条件

在上例的 `preflight(...)` 中加上 `analyze_shapes=True`，可以查看参数分片和各阶段显存估算。
`candidate.shapes.local_parameters` 给出每个分片的参数量，
`candidate.costs.assumptions` 列出估算假设，`candidate.pending` 列出待验证项。
只有已知的显存下界超过设备容量时，规划器才会因容量不足排除该分配。
用相同配置预热后，记录同一步各卡已分配显存的峰值，按逻辑设备编号组成字典 `measured`，单位为字节。
调用 `candidate.costs.compare_peaks("step", measured)`，相对误差为负表示低估。

Mini 每个微批次计入 48 次隐藏状态输入。循环核心的后两轮共访问 24 次，每次额外输入四路 FP32 消息。
每个 rank 处理 512 个 token 时，仅消息的逻辑输入量就有 432 MiB。
开启 `ac_offload_block_input=True` 后，预检还会计入逐层传递的 112 次 FP32 快照输入。
四路消息仍留在 GPU 上。每个符合卸载条件且至少为 1 MiB 的存储区，都需要一个容量向上取整到
2 的幂的锁页缓冲区。训练阶段的 `host_offload_bytes` 包含这部分缓冲池容量。
取整前的单向拷贝量可在 `candidate.costs.assumptions` 中查看。

例如，每个 rank 处理 32,768 个 token 且隐藏状态为 BF16 时，预计每个 rank
单向拷贝 38.25 GiB，锁页缓冲池需要 68 GiB。同机八个 rank 合计要为缓冲池预留 544 GiB，
还要另算优化器卸载和其他主机内存。请在训练进程中核对实际打包宽度、存储共享和重新加载时机。
估算规则更新后，请重新生成已保存的计划。

共卡 RL 要为所有推理副本预留主机内存，包括生成专用卡上的副本。首次一级休眠后，
vLLM 会在唤醒后继续复用 CPU 权重备份。每个稳态阶段的 `host_offload_bytes`
都为每个副本计入一份 BF16 策略权重。核算时只汇总同一阶段各 rank 的用量。
二级休眠保留的张量可能与其他权重共用分配块，主机用量合计显示为 `None`。
请核对分配器日志中的 CPU 备份量，并在保存检查点时采样主机可用内存。
预检估算未包含保存用的临时缓冲区和文件缓存。

Grain 使用 `global_batch_size=-1` 时，多种节点规模共用同一个 token 目标。
优先采用 `cluster.nodes` 对应的预算，若该规模不可行，则取可行的最小规模。
恢复时，将解码后的 Grain 数据计划传给 `checkpoint=`，也可以传入同一检查点的
`data` 和 `info`。能取得同一规划器的下一步时，再传入
`next_step=dataclasses.asdict(step_plan)` 检查行分配。若只掌握已保存的 token 目标，
单独传入 `saved_target=`。加载器仍需核对游标、数据和权重。

恢复预检时请保留原始的 `info.schedule`。预检会对照已保存的优化器参数、
分层学习率规则顺序、学习率计划、确定性训练种子和裁剪对齐值。按比例预热时只计算主训练步数，
不含校准阶段。若元数据不完整，请查看 `candidate.recovery.pending` 中的待核项。
不要改写检查点头部来消除冲突。启动时加载器还会核对完整计划和检查点状态。

恢复 `exact` 下的 `infinite` 硬截断文本时，要求每行填满 `seq_len`，且每个 token 都参与监督。
例如 `seq_len=8` 时，16 个 token 可以分成两行各 8 个，不能拆成 8、5、3 三行。
有限累计预算按保存的总量和最长行推导步数。Kimi-VL DistMuon 需要保留原有的 2 × 2 布局和 EP2。
Mini DistMuon 还要沿用原优化器设置和
专家布局。EP4 使用两个各含 4 个分片的副本，EP8 使用一个含 8 个分片的副本。
只有最早的 EP4 检查点可以省略 `source_mesh`。

### 单机 RL

以 [GRPO 配方](../assets/kimi_vl/train_grpo.py)为例，在构造 `config` 之后、
调用 `RLTrainer.run()` 之前运行下列代码。除集群配置外，只需传入 `rl=config`。
`RLConfig` 已包含模型、训练、设备分配和调度设置，不能再重复传入 `model` 或 `train`。

```python
from titaninfra.config import ClusterConfig, preflight

cluster = ClusterConfig(gpus_per_node=3)
report = preflight(cluster=cluster, rl=config)
print(report.summary())
candidate = report.require_valid()
precision = report.explain(rl=config).rl_numerics
print(precision.trainer_master_dtype.resolved, precision.trainer_compute_dtype.resolved)
print(precision.settings.transfer_dtype, precision.generator_dtype.status)
```

训练网格按两张训练卡计算，第三张卡运行一个 vLLM 副本。
[共享布局](rl-settings.md#5-资源)中，重叠的卡只计一次。RL 控制器当前仅支持单机。
换用[向量环境模板](rl-settings.md#vectorenvironmentconfig)时，设 `gpus_per_node=4`，
把一张专用环境卡计入申请量。训练网格仍然只用两张训练卡。规划通过后，仍需另行验证仿真器及其显存占用。

**分角色核对精度。** 主权重、前向计算、梯度归约和权重导出可以使用不同的 dtype。
`precision.settings` 也列出采样的基础设置。即使权重按 BF16 传输，
只要生成端的计算精度由 vLLM 启动时决定，预检状态就会保留为 `pending`。

运行后，先确认记录来自同一配方的同一次运行尝试。构造 `RuntimeReceipt`，
传给 `report.explain(rl=config, observed=receipt)`。填写 `recipe_sha256`、
训练端的 `rank`，并从该 rank 的 `run.json` 复制 `trainer_performance`。
托管启动时，把 `vllm_compiler_cache` 中可选的 `numerics` 对象填入
`generator_numerics`，并填写对应的副本编号 `generator_replica`。
缺少任一项时请同时省略这两个生成端字段，只填一项会导致校验失败。
报告核对后端设置，部分参数仍可能保留 FP32，个别激活也可能单独转换精度。

开启日志后，训练端 `run.json` 的 `trainer_numerics` 记录本地观测结果。
`loss` 对应更新前的训练版本，需要开启 [logprob 观测](rl.md#训练与采样精度)。
`export` 对应发布版本，只报告本 rank 在完整遍历权重时负责导出的张量类型。
还需单独核实接收端的校验结果。

<a id="选择数据后端"></a>

## 选择训练数据加载方式

新配方省略 `TrainConfig.data_loading`。

- 预训练、CPT、SFT 及其验证流默认使用 Grain，按窗口读取索引记录。已有的 `data_loading="streaming"` 配方沿用这个默认值。
  Grain 为负责准备输入的 rank 自动分配加载进程。
- Kimi-VL AdamW 的 [SFT 示例](../assets/kimi_vl/train_sft.py)使用累计预算。[DistMuon SFT](#kimi-vl-distmuon) 有单独的适用条件。
- [混合 CPT 示例](../assets/kimi_vl/train_cpt.py)为每条流设置正数 `proportion`，显式指定步数。
  累计预算同时计入 `hard_truncate` 文本和 `full_sample` 消息。
- [RL](rl.md) 禁止显式设置 `train.data_loading`，包括 `"streaming"`。训练器直接接收 rollout 批次，
  不启动 Grain 加载器及其工作进程。用 `environment.dataset` 和 `dataset_kwargs` 设置提示词来源。

**接续旧训练。** 对于 `full_preload`、`in_memory` 和 `torchtitan` 的历史运行，
保留原版本、数据源、分词器、清单和完整检查点。[读取旧清单](training-settings.md#读取旧清单)
可以还原配置。只改 `data_loading` 无法重建 Grain 已提交的游标。

[离线核验工具](../../titaninfra/checkpointing/grain_migration.py)将支持的存档与单卡 Grain 独立回放结果对照，
保留原始检查点。核对下一批数据和优化器更新，再保存一次 Grain 训练并重新恢复。
无法验证的存档请在原版本续训，或另开实验并使用新游标。Grain 预检失败时不会自动切换加载器。

核验 v5 有限配额时，请提供原 `full_preload` AdamW 运行记录、单条无过滤的本地流、配额回执和完整交付轨迹。

- **带掩码的 SFT。** 单卡顺序回放一条 `messages` 流，每个微批一行，须占满行宽。
  纯文本 `no_pack` 和 `full_sample` 回放时显式设置 `grain_budget_policy="exact"`。
  每步可累积多个微批，须在全程保留实际执行顺序、累积次数和每步有效标签总数。
  如果 Grain 按注意力开销改变了打包行的执行顺序，请在原版本续训。
  保留原分词器、模板及完整文档的顺序。
  打包时各文档的注意力相互隔离，位置在文档边界重置。每行须同时包含有效与忽略的标签。
  二值损失权重须与移位后的有效标签逐位置匹配，不能让前一篇文档监督下一篇的首个 token。
- **Kimi-VL 图文 SFT。** 沿用上述掩码核验，仅支持 `full_sample`、手动掩码、原生图像处理和块因果 FlexAttention。
  每步只回放一行。保留原图、图像分块、网格、媒体标记和 AdamW 参数归属。
  核验器检查视觉参数是否参与训练，
  或核对原存档中整个 `vision_encoder`（含投影层）的冻结标识。仅凭缺少优化器状态无法证明参数已冻结。
  Grain 按 `cumulative` 和 `strict` 回放。核验器拒绝多卡图文归档和带填充的 SFT 行。
  即使监督损失一致，填充区的位置编号也可能改变 QK-Clip 的裁剪结果。
- **纯文本预训练。** 可将单卡或纯 DP 两卡的存档回放到单卡 Grain。保留原种子、打乱设置和全局批量。
  真实行须满宽、全监督。`no_pack` 每条记录恰好占满一行。本地批量为 1 时，
  顺序读取的 `full_sample` 也支持一行打包多篇完整文档。行内跨遍次时，须按文档片段顺序逐一提供遍次编号。
  同一遍内的行只需一个遍次编号。无补尾的归档沿用原本地批量。
- **末步补尾。** 仅上述 `no_pack` 纯文本预训练允许在至少一次完整更新后，用整行占位补齐末步尾部。
  末步至少保留一个真实行，配额回执中的 `padding_rows` 须等于末步未占用的行数。
  原归档须保留数据并行度、本地批量与梯度累积次数（GAS）。按微批顺序、同一微批内按 rank 顺序记录全部交付，
  包括整批都是占位行的情况。单卡 Grain 按 `cumulative` 和 `strict` 回放，每次全局更新用一个本地批次交付。
  核验器按原布局拆分对照，检查填充掩码和真实 token 计数。占位行不计入损失或路由 token 数。

若 `choose` 或不足一遍的 `repeat` 只选中首遍的部分记录，
离线核验工具按窗口补读剩余记录，核对原始准入摘要。
仅核对样本总数无法确认恢复后的下一次更新。

v3 Kimi-VL 图文 SFT 归档沿用上述图像和掩码核验要求，原训练须允许视觉编码器更新。
保留原先显式指定的步数，按原顺序完整回放单一数据源一遍。v3 游标记录了图像网格规则，
但缺少配额摘要，因此须提供整遍有序的源记录片段和实际交付批次。
已开启打乱的 v3 图文训练请在原版本续训。即使种子相同且首行一致，两种采样器从下一行起也可能选出不同的图片。

对于 v4 多流打包归档，离线工具支持单进程、每个微批一行、顺序读取的 `full_sample` 纯文本。
核验需要原运行的引擎源码及独立记录的摘要、每流文档数和完整的有序抽样记录。归档记录的
计量单位必须与游标一致。继承历史 `loss_tokens` 时省略 `train.mix_unit`。来源缺失、
有记录被排除、打乱顺序或耗尽后回绕的归档均无法按此方式迁移。

**训练数据混合。** 新开训练时，若有多条训练流且每条都显式设置了
`proportion`，省略 `train.mix_unit` 默认采用 `"input_tokens"`。Grain 按非填充输入位置配比，
适用于预训练、CPT、纯文本和多模态 SFT。
单流或所有流均无配额时默认沿用 `"row"`。显式选用 `"input_tokens"` 时，各流都须指定比例。
监督占比单独统计。验证顺序不变。
要跨遍次维持目标占比，显式设置 `steps` 和 `grain_end_policy="infinite"`。
某一路读完时，当次抽样从该流下一遍续读，其他流的位置和累计输入量均保留。
恢复旧游标时沿用原有循环规则。

从头复现旧配方的按行抽样顺序时，请显式设置 `mix_unit="row"`。导出配置时会保留该设置。
恢复训练时省略该字段会继承已保存的单位，旧游标没有该字段时沿用 `"row"`。
只有恢复历史实验时才能继承 `"loss_tokens"`，配方和覆盖参数中均不能显式指定该值。
更换单位需启用新游标。
示例见[混合与调度](data.md#混合与调度)。

**新开训练。** 所有训练流统一使用一种模式，有限配额在筛选后、打包前全局应用一次。

| 模式 | 如何设置 `steps` | 每条流的选取规则 |
|---|---|---|
| `proportion` 或无配额 | 显式指定正整数 | 按 `train.mix_unit` 控制相对占比。所有流均省略三项配置时等概率抽取各流的打包行。 |
| `choose` | 省略 | 不放回地选取 K 条有效记录，容量不足会在训练前报错。 |
| `repeat` | 省略 | 从 N 条有效记录中选取 `ceil(N × repeat)` 条次，先取完整遍数。 |

**旧预加载检查点。** 按保存的采样器版本解释配额。部分旧版本把 `choose` 当作打包行的抽样权重，
用 `repeat` 确定打包行预算。新实验如需相同的目标行占比，使用 [`proportion` 和 `mix_unit="row"`](data.md#混合与调度)
并明确设置步数。这会开启新的抽样序列。
恢复 v1/v2 打包行游标时请保留原始采样状态和有序数据。Grain 会核验打包行和下一次抽样。
多流归档目前支持单卡、每微批一行、未打乱的满宽全监督文本，且无需回绕。

**流式加载（Grain）。** 同组内各流的 `stream_id` 须唯一。
`proportion` 或无配额时显式给出 `steps`。使用有限配额时，所有流统一设置 `choose`
或统一设置 `repeat`，省略 `steps`，由 Grain 按打包结果推导更新步数。
新训练使用上述有限配额，且所有流均采用 `messages`、`full_sample` 和默认的 `strict` 耗尽策略时，
省略 `grain_budget_policy` 会自动采用[累计预算](data.md#为自己的数据选择预算)。
其他新训练默认 `exact`。显式选择的策略保持不变，完整恢复时须使用已保存的策略。

新训练的所有流都采用有限配额和 `full_sample`，并使用 `strict` 和 `cumulative` 时，Grain 保留推导出的总步数。
若总步数和每组行数都大于 1，每个非末步至少能分到一组且末步至少留有 1 个真实行，
则自动[按整组取数](data.md#为自己的数据选择预算)。每步共同训练的样本可能改变。

使用 `drop_last` 丢弃尾批，或用 [`infinite`](data.md#逐流循环文本) 跨遍次续读。
更改布局前请查看[预算](data.md#elastic-grain输入预算)、
[恢复](training.md#grain-dcp)和 [CP 限制](training.md#grain-cp-sft)。

**有限配额的 `no_pack` 纯文本。** 单条无权重纯文本流设置 `choose` 或 `repeat` 后，省略 `steps`，
显式设置 `grain_budget_policy="cumulative"`，保留默认的 `grain_end_policy="strict"`，
即可保留[不足一批的末步](data.md#为自己的数据选择预算)。每条入选记录须独占一个满宽行，
编码后恰好有 `seq_len + 1` 个 token，移位后有 `seq_len` 个有效标签。
输入预算须容纳整数行。允许打乱顺序，不支持媒体、MTP 或校准。
末步空位用无监督的占位行补齐。省略预算策略时仍使用 `exact`，每步都要恰好达到输入目标。

**有限配额的 `no_pack` 消息。** 单个 `messages` 流使用 `choose` 或 `repeat`。
设置 `grain_budget_policy="cumulative"`、`grain_end_policy="strict"` 和 `shuffle=False`，
使用 PP=1，关闭校准并省略 `steps`。`global_batch_size` 须为 `DP × local_batch_size` 的正整数倍，
倍数就是每个 rank 每步累积的微批数。[所有遍次的入选记录条次](data.md#为自己的数据选择预算)
须能被 `global_batch_size` 整除。

**固定步数的 `no_pack`。** 在支持的布局上使用单条纯文本或无图消息流，省略所有配额，
显式设置 `steps`、`grain_budget_policy="cumulative"` 和 `grain_end_policy="infinite"`。
使用 PP=1，`global_batch_size` 为 `local_batch_size × DP` 的正整数倍。
倍数就是每个 rank 在一次更新内累积的微批数。
关闭 MTP 和校准。
Grain 保留纯文本编码后的前 `seq_len + 1` 个 token，不足两个 token 时跳过该条记录。
超长对话仍整条跳过。已有 `exact` 游标的规则不变。

用 `model_dump()` 或 `model_dump_json()` 保存当前配方，用 `model_validate()` 或
`model_validate_json()` 重载。未指定的调度选项仍保持隐式。显式 `steps=100` 表示指定 100 步。
RL 请导出整个 `RLConfig`，以保持 `train.data_loading` 缺省。
新配方拒绝 `data_backend` 和新旧键混用。旧清单先核验身份，再通过
[历史读取入口](training-settings.md#读取旧清单)加载，保留原检查点标识和数据游标。

## ModelConfig

训练和权重转换通过[本地注册表](../../titaninfra/models/__init__.py)解析同一个
`family/flavor`。兼容后缀 `_titaninfra` 仍指向原变体。Qwen3.5 的无后缀名称
保留原视觉塔，`-text` 指纯文本变体，`_mm` 指上游多模态变体。续训时请保留原名。

`deepseek_v4/Flash` 和 `deepseek_v4/Pro` 分别采用发布权重对应的 43 层和
61 层全 MoE 结构。前三层需要 token 到专家的映射表。路由专家和共享专家都将
gate 输入的上界设为 10，将 up 输入限制在 [-10, 10]。这些行为由权重结构决定。
原有 `debugmodel` 和 `16B` 的结构不同，不能通过给断点改名切换结构。

### 核心字段

| 字段 | 默认值 | 含义 |
|---|---|---|
| `name` | 必填 | 填写已注册的 `family/flavor`，两部分均非空且无首尾空格。此处用 `kimi_k2_7/Kimi-VL-A3B`。 |
| `dtype` | 必填 | 计算精度。此配方用 `bf16`。配置还接受 `fp16`、`fp32` 和 `mxfp8`，取决于设备与模型支持。 |
| `param_dtype` | 必填 | 参数持久存储精度可选 `fp32` 或 `bf16`。使用 `fp32` 可保留小幅更新。计算精度为 `dtype="fp32"` 时，必须设置 `param_dtype="fp32"`。FSDP 梯度归约精度由 `reduce_dtype` 单独控制。 |
| `attn_backend` | 必填 | Kimi-VL、Gemma4 和 DeepSeek V4 要求使用 `flex`。Qwen2.5 在 `cp=1` 时也可选 `varlen`。旧版 Qwen2.5 即使指定了 `varlen` 也会构建 FlexAttention。恢复前请[核对实际运行记录](training-settings.md#读取旧清单)。 |
| `attn_mask_type` | 模型配方提供 | 调整数据、批量或上下文长度时沿用配方的掩码。直接构造 `ModelConfig` 时需要指定。多篇文档共用一行时用 `block_causal` 隔离各篇。仅在支持的布局（如 Qwen3 每行一篇）中选用 `causal`。Grain 会校验显式覆盖。 |
| `ac_mode` | 必填 | `none` 保留激活，`selective` 使用模型策略或[指定区域](#激活与编译区域)，`full` 在反向时重算完整的块。 |
| `compile` | 必填 | 设为 `True` 后，可为支持的模型指定[局部编译区域](#激活与编译区域)。FlexAttention 的编译独立于此设置。 |

在 TorchTitan 0.5.0 上需要重算时，请选 `selective` 或 `full`。
当前后端无法按显存预算划分重算区域。即使设为 `compile=True`，
`ac_mode="memory_budget"` 也会在构造 `ModelConfig` 时引发 `ValidationError`。

先看微调脚本的模型部分。后面的训练配置沿用这里的导入和 `hf` 路径。
请将 `hf` 指向可信的完整权重目录，其中需包含 Kimi 分词器代码、词表和权重索引。

```python
from titaninfra.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, ModelConfig,
    PackStrategy, StreamConfig, TrainConfig,
)

hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_replicate=1,  # One copy of the sharded group.
    dp_shard=4,  # Shard dense parameters across trainer ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep=4,  # Distribute routed experts over the same ranks.
    ep_backend="standard",  # 64 routed experts / 4 ranks = 16 per rank.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
```

**精度选择。** `dtype="bf16"` 控制混合精度计算。`param_dtype="fp32"`
让优化器更新的主权重保持 FP32，减少微小更新被舍入的风险。AdamW 设置
`optimizer.state_dtype="fp32"` 时一阶矩和二阶矩跟随参数精度，因此要保留
FP32 矩状态也应保留 FP32 主权重。选择 BF16 矩状态会启用融合版 AdamW，
并要求 FP32 主权重。梯度归约精度由 `reduce_dtype` 独立设置。

在支持的模型上，`dtype="mxfp8"` 将符合条件的线性层转换为 MXFP8，基础计算仍用 BF16。
当前固定版本要求 CUDA 计算能力至少为 10.0（SM100 或更新架构），
并安装提供 32×32 swizzled cast 内核的兼容 `torchao`。
融合 QKV 的头维度须能被权重分块大小整除。缺少所需内核时初始化会失败。
Hopper GPU 请沿用 `dtype="bf16"`。

### 并行与显存

| 字段 | 默认值 | 含义 |
|---|---|---|
| `dp_shard` | `-1` | FSDP 分片数取正整数，或用 `-1` 从设备网格推导。 |
| `dp_replicate` | `1` | HSDP/DDP 副本数取正整数。`dp_replicate × dp_shard` 为 DP 总大小。 |
| `tp` | `1` | 张量并行度。RL 保持为 1。Grain 的 TP 路径受下文稠密 AdamW 条件约束。 |
| `pp` | `1` | 流水线阶段按层拆分。Kimi 本配方和定期全模型探针保持为一。 |
| `cp` | `1` | 长序列 Context Parallel 度。 |
| `ep` | `1` | 专家并行度取正整数。稠密模型要求 `ep=1`。 |
| `ep_backend` | `"standard"` | `ep=1` 或使用 GPT-OSS、Gemma4 时只允许 `"standard"`（NCCL all-to-all）。`deepep` 和 `hybridep` 要求 `ep>1`，还需匹配硬件、库和张量形状。 |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard 策略；`always` 偏显存，`never` 偏通信。 |
| `fsdp_defer_gradient_reduction` | `False` | 将 FSDP 归约延至最后一个累积组，可减少集合通信次数，但完整梯度会驻留更久。与 `accelerator_graph="per_group"` 冲突。 |
| `fsdp_symm_mem_scope` | `None` | 默认使用常规集合通信。`"all"` 为所有 FSDP 单元启用对称内存。`"dense"` 跳过直接包含 TorchTitan MoE 子模块的整个单元，包括其中的注意力层。单独封装的专家仍可能启用对称内存。Gemma4 自行实现 MoE，只接受 `None` 或 `"all"`。需要兼容的 CUDA 通信环境，NVIDIA GPU 须为 SM90 或更新架构。每个进程检查实际分配的 GPU。如果只看得到一张卡，即使 `LOCAL_RANK` 非零，逻辑设备编号也为 0。 |
| `fsdp_unshard_in_current_stream` | `False` | 按解码器的预取顺序在计算流执行 FSDP all-gather。多模态编码器和 MTP 不支持，Kimi-VL 保持关闭。请检查通信与计算的重叠及显存峰值。 |
| `reduce_dtype` | `"fp32"` | FSDP 梯度归约精度。`"bf16"` 减少传输量，也会增大舍入误差。切换前先核对梯度和损失。 |
| `enable_sequence_parallel` | `True` | 启用 TP 时，沿序列维切分支持的激活。位置数整除条件见下文。 |
| `num_pp_microbatches` | `1` | 一次流水线调度包含的微批数，取正整数。增加微批数可减少流水线空闲，也会增大最小批量。 |
| `pipeline_parallel_schedule` | `"1F1B"` | 选择流水线分层方式和前反向顺序，约束见下表。 |
| `pipeline_parallel_layers_per_stage` | `None` | 按解码器深度和调度方式推导分层，也可指定正整数作为调整首尾阶段前的层数。 |
| `pipeline_parallel_first_stage_less_layers`、`pipeline_parallel_last_stage_less_layers` | 各 `1` | 为输入嵌入和输出头预留容量，分别指定首尾阶段少分配的层数，取非负整数。 |
| `context_parallel_load_balancer` | `"ptrr"` | `cp>1` 时，`ptrr` 分配 FlexAttention 工作量，`headtail` 配对首尾位置，`None` 关闭均衡。回放时保持不变。 |
| `ac_offload_block_input` | `False` | 把保留的块输入卸载到主机锁页内存。仅限 Mini 的 CUDA Grain 训练，要求 `ac_mode="full"` 和 `compile=False`。 |
| `cpu_offload` | `False` | 将 FSDP 参数、梯度和优化器状态卸载到主机。CPU 初始化要求 `tp=cp=1`，按流水线阶段与 DP 分片确定随机种子。 |
| [`kernels`](#kernelconfig) | `KernelConfig()` | 默认保留原有组件，也可替换一个兼容组件。 |
| `kernel_impls` | `[]` | 默认保留原生算子。普通 CUDA 训练可按名称替换，每个名称只填一次，首尾不留空格。DeepSeek V4 支持 `hc_pre`、`hc_post` 和 `hc_head`（SM80 及以上）。`kimi_vl` 支持 `moonvit_patch_merge`（SM70 及以上）和 `moonvit_rope`（需要 Helion 和 SM90 及以上）。 |

设置 `cpu_offload=True` 时，保持 `ac_offload_block_input=False` 和
`adamw_moment_cpu_offload_fraction=0.0`。K3 DistMuon 还需设置
`max_nccl_ctas_for_comms=0`。Kimi-VL 和 [Mini DistMuon](#mini-distmuon) 即使不限制通信，
也必须保持 `cpu_offload=False`。
任何卸载方案都要预留主机内存和传输时间。

块输入卸载依赖 `torch_remat.current_saved_tensor_info`。无需梯度的输入仍驻留设备，
与流水线阶段输入共享存储的张量也会保留。RL 拒绝启用块输入卸载或 AdamW 矩状态卸载。

RL、NPU 训练和其他模型家族（包括 `kimi_k2_7` 与 K3）请保持 `kernel_impls=[]`。
DeepSeek V4 通过模型规格选择 `csa_gather`。显式指定的算子缺少依赖、设备能力
或实际执行位置时，训练会报错。旧归档中的请求值不能证明当时实际运行了哪个实现。

**读懂[五维并行](kimi-vl-5d.md)。** 稠密层使用 4 个 rank，EP 复用这 4 个 rank。
每层 MoE 的 64 个路由专家分到每个 rank 上各 16 个。本例保持 TP、PP 和 CP 为 1。

```text
dp_world_size = dp_replicate × dp_shard
world_size = dp_world_size × cp × tp × pp
rows_per_group = local_batch_size × dp_world_size × num_pp_microbatches
input_token_target = global_batch_size × seq_len
```

`world_size` 只计算分配给训练的进程。RL 使用 `resources.trainer_gpus`，与控制进程、生成卡和环境卡数量无关。
设为 `dp_shard=-1` 时，训练进程数除以 `dp_replicate × cp × tp × pp` 的结果必须是正整数。
显式填写 `dp_shard` 时必须等于这个商。有路由专家时，`ep` 必须同时整除
`dp_shard × cp × tp` 和路由专家数。例如 8 张训练卡、2 个副本且 CP=TP=PP=1 时，
每个副本有 4 个分片，可以用 EP4。EP8 需要跨副本取卡，无法使用。
改为 [4 张训练卡加 4 张独立生成卡](kimi-vl-5d.md#rl-分卡算例)，
保留 2 个副本时，每个副本只剩 2 个分片。

上面的输入 token 公式适用于按 token 打包且 `global_batch_size` 为正数的 Grain 配方。
按记录计数的 `no_pack` 直接指定每次更新的样本数。例如 8 个 DP rank 每卡 2 条，
每次更新 32 条需要累积 2 组，改变行宽不会改变样本数。
按 token 预算训练时，
4 个 DP rank、每卡 1 行时，8 个完整行对应 2 组。累计预算下请核对实际组数。
`global_batch_size=-1` 请求自动推导，恢复时可能继承原预算。RL 单独按采样槽位计数。

**核对每个微批的物理位置数。** `local_batch_size × seq_len` 包含填充位置。
普通稠密模型开启序列并行时，位置数须能被 `cp × tp` 整除，关闭后须能被 `cp` 整除。
例如，旧稠密模型布局中，设置 `cp=2`、`tp=4` 和
`context_parallel_load_balancer=None` 时，16 个位置可通过两种检查，
18 个位置仅在关闭序列并行时通过。
标准 TorchTitan MoE 在 `ep>1` 时仍沿 TP 切分路由的 token，即使设为
`enable_sequence_parallel=False`，位置数也须能被 `cp × tp` 整除。Gemma4 和 GPT-OSS 请保持 `tp=1`。

**增大 `cp` 前先核对解码器。** 标准 CP 路径请设 `attn_backend="flex"`。
TitanInfra 当前的 CP 适配器不支持全局或滑窗 `varlen` 注意力，也不支持 MLA 内嵌的 `varlen`。
`cp>1` 时，`kimi_k3`、`qwen3_6` 和 `qwen3_8` 的线性注意力层不支持
`"ptrr"`，请设 `context_parallel_load_balancer="headtail"` 或显式传入 `None`。
使用 `"headtail"` 时，微批位置数还须能被 `2 × cp` 整除。以 `cp=2` 为例，
单行 18 个位置无法通过此项检查，两行各 18 个位置则可以。

`qwen3_5`（本地 GDN 内核）、`qwen3_8_flash_next` 和 `kimi_k3_1` 请保持
`cp=1`。DeepSeek V4 使用 CSA/HCA 压缩注意力的版本也要求 `cp=1`，
包括 `16B-csa`、`debugmodel-p3` 及其 `-32k` 和 `-gather` 变体，
加上 `_titaninfra` 后缀时同样适用。`deepseek_v4/16B` 等纯滑窗版本可用 Flex CP 转换。
切换均衡器无法为未适配的内核启用 CP。`reduce_dtype` 独立控制 FSDP 梯度归约精度，
不改变 CP 的适用范围。自定义解码器可有独立的 CP 约束。

**切分模型层前先核对输入路径。** Grain 的 TP 或 PP 训练使用已适配的稠密 Qwen3 或 Qwen2.5、
AdamW、FlexAttention 和 `cp=ep=1`，省略 LoRA、MTP、校准、NPU 和运行时覆盖项。
`pp>1` 时仅用无权重的纯文本流，省略验证流和训练结束时的直接 HF 导出。
启动前检查阶段之间是否有共享权重。RL 保持 `pp=1`。下表也用于核对历史布局。
核对分层和 `M = num_pp_microbatches`。
当 `tp>1` 且开启序列并行时，Kimi K3 的首个阶段必须包含第 0 层。

| 调度方式 | 布局和约束 |
|---|---|
| `1F1B`、`GPipe` | 每个流水线 rank 一个阶段。`1F1B` 要求 `M >= pp`。 |
| `Interleaved1F1B`、`InterleavedZeroBubble`、`LoopedBFS` | 每个 rank 多个阶段。前两种交错调度要求 `M` 能被 `max(1, M // pp)` 整除。 |
| `ZBVZeroBubble`、`DualPipeV` | 每个 rank 两个阶段。Kimi K3 不支持这两种调度。`DualPipeV` 还要求 `M >= 2 × pp`、`ep>1` 和 `ac_mode="none"`。 |

仅在 `pp>1` 且**每个 rank 有多个阶段**时调整下列参数。

| 字段 | 默认值 | 取舍 |
|---|---|---|
| `pipeline_parallel_max_outstanding_sends` | `None` | 默认不限制在途发送数。设为正整数可限制每个 rank 的发送队列，过小可能使流水线停顿。 |
| `pp_max_unsharded_active_stages` | `None` | 默认允许所有本地阶段同时驻留完整参数。设为正整数可限制驻留阶段数，降低参数显存，代价可能是多次 all-gather。`DualPipeV` 要求两个阶段同时驻留。 |
| `pp_num_unshard_lookahead_factor` | `"auto"` | 控制提前发起 all-gather 的范围。流水线 rank `r` 从 0 开始，本地驻留上限为 `L` 时，`"auto"` 取 `min(r + 2, L)`，`"full"` 取 `L`。也可用元组为每个流水线 rank 指定一个不超过 `L` 的正整数。 |

### 激活与编译区域

下面四项都属于 `ModelConfig`，默认 `None`，沿用模型策略。如需覆盖，传入非空元组，
使用不重复的精确名称。例如 `ac_save_regions=("attention.inner_attention",)`
让支持该区域的模型保存注意力结果。Kimi-VL 请保留默认值。

| 字段 | 效果和限制 |
|---|---|
| `ac_save_regions` | 要求 `ac_mode="selective"`。在可调区域中只保存列出的区域。保存越多，显存开销越大，重算越少。 |
| `ac_recompute_regions` | 要求 `ac_mode="selective"`。从默认保存名单中移除指定区域，改为反向时重算。与 `ac_save_regions` 二选一。 |
| `ac_offload_regions` | 将 `"selective"` 保存且符合条件的激活卸载到主机锁页内存。仅支持稠密 `qwen3` 或 `qwen2_5` 的普通 CUDA Grain 训练，依赖 `torch_remat.current_saved_tensor_info`。共享存储可能保留在设备上。 |
| `local_compile_regions` | 要求 `compile=True`。从下表选择至少一个区域，替换模型的可选编译区域列表。传入空列表会报错。 |

| 模型 | 激活区域 | 局部编译区域 |
|---|---|---|
| 稠密 `qwen3`、`qwen2_5`、`llama3` | `attention.inner_attention`、`attention.wo.linear`、`attention.qkv_linear.wqkv.linear`、`feed_forward.w13.linear`、`feed_forward.w2.linear` | `rope`、`fused_binary_activation` |
| `inkling2_loop/Mini` | `attention.inner_attention`、`attention.wo.linear` | `inkling2_block_mix`、`fused_binary_activation` |

省略 `local_compile_regions` 时，只有 `inkling2_loop/Mini` 会在 `compile=False` 时
清空可选区域列表，其他模型沿用各自的默认值。FlexAttention 等始终编译的函数
独立于这两项设置。请分开测量启动时间与稳定运行耗时。

用 `plan.explain(model=model, train=train).compilation` 查看预检结果。
`local_compile_regions.resolved` 为 `None` 时，模型工厂在构建时决定默认区域。
空元组表示可选区域已清空。可把模型构建后读出的
`tuple(model_spec.local_compile.regions)` 传给 `RuntimeReceipt.local_compile_regions`。
显式选择与实测不符时会报错。缺少静态依据时，实测列表显示在 `observed`，
状态仍为 `pending`。绑定了区域并不能证明每层都调用过它。

Grain 不支持在 Mini 和 `llama3` 上显式指定区域。
Mini 的 Grain 配方要求 `ac_mode="full"` 和 `compile=False`，请省略这四项。
各区域名须与执行转换后的模型匹配。调优收益尚未验证，采用前请在目标硬件上实测损失、显存峰值与吞吐。

### MoE 模型选项

**选择专家通信后端。** [Mini 配方](recipes.md) 默认使用 `ep_backend="standard"`。
[DistMuon GRPO](rl-settings.md#mini-distmuon) 须保持此设置。
用默认优化器试用 DeepEP v2 时，在 `ModelConfig` 中将这一项改成 `ep_backend="deepep"`。
`ep` 必须大于 1，并且同时整除本地分片组大小和 128 个专家。各训练进程需要
SM90 或更新的 GPU、兼容的 CUDA、DeepEP v2 和 NCCL GIN。Mini 跨卡传输
2,304 维特征，满足 256 对齐要求。1,152 维中间结果只在专家内部使用。

GRPO 需要保持有序专家回放。DeepEP 已在专家输出投影前应用路由分数，
请保留 `inkling2_pre_w2=False`。独立的 pre-W2 开关依赖标准 all-to-all
的路由元数据。两种后端的舍入位置不同，切换前请用自己的数据核对损失、
梯度和同后端断点恢复。
开启监控输出时，检查每个训练进程的 `deepep_execution` 记录，
确认分发器为 `GroupUniformDeepEPTokenDispatcher`。
比较速度时，保持 GPU、EP 并行度、输入批次和检查点保存频率相同。
剔除初始化和编译时间后，统计每张 GPU 每秒处理的有效监督 token 数和显存峰值。

普通训练选择 `ep_backend="hybridep"` 时，需要单独的
[HybridEP 构建版本](https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep)，
其中 `HybridEPBuffer` 要支持 `enable_custom_allgather`，并提供 `indices_to_map` 内核。
如果训练进程只有 `ElasticBuffer`，请选 `"deepep"` 或 `"standard"`。
Mini GRPO 不支持 HybridEP。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `freeze_router` | `False` | 仅 Inkling-2。冻结路由器参数，专家偏置是否更新另行控制。 |
| `freeze_expert_bias` | `False` | 路由时保留专家选择偏置并停止更新。Qwen3、Qwen3.5、GPT-OSS 和 Gemma4 没有该偏置，不允许设置为 `True`。 |
| `moe_load_balance_coeff` | `None` | 设置专家选择偏置的更新步长，取正数。 |
| `moe_aux_loss_coeff` | `None` | 用正权重启用 DeepSeek V3/V4 的逐文档负载均衡损失。修改前请核对[完整 DCP 恢复条件](training-settings.md#完整-dcp-恢复条件)。 |
| `moe_top_k` | `None` | 每个 token 选择的专家数，取正整数且不能超过该层的专家总数。Gemma4 同时更新路由器和分发器。旧版会忽略此设置。恢复前请[核对原有路由行为](training-settings.md#读取旧清单)。 |

稠密模型拒绝覆盖专家数、均衡系数和辅助损失系数，也不允许 `freeze_expert_bias=True`。
省略任一系数或将其设为 `None`，即可沿用模型自身的行为。显式填写 `0` 也算覆盖。
迁移 Qwen3 MoE 等旧配方时，请删除模型不支持的系数，否则 `ModelConfig` 校验会报错。

| 内置模型家族 | 专家偏置更新步长 | 辅助损失权重 |
|---|---|---|
| `deepseek_v3`、`deepseek_v4` | 正数，默认 `1e-3`。 | 逐文档辅助损失默认关闭，使用前请核对下文的路由器限制。 |
| `inkling2_loop` | 正数，默认 `1e-3`。 | 省略。 |
| 其他 MoE 家族，包括 Qwen3、Qwen3.5、GPT-OSS、Gemma4 和 Kimi | 省略。 | 省略。 |

使用 DeepSeek 或 Inkling-2 时，如需保留加载的偏置并停止更新，请省略
`moe_load_balance_coeff`，设置 `freeze_expert_bias=True`。模型创建偏置缓冲区时要求步长为正数，
因此即使旧配方已冻结偏置，也需要删除 `moe_load_balance_coeff=0`。
Kimi-VL 继承了 DeepSeek 解码器的专家选择偏置。可将两个系数都留空，单独冻结偏置。

旧版 DeepSeek 配方即使记录了正权重，也可能没有把辅助损失计入梯度。
要保留原训练目标，请省略 `moe_aux_loss_coeff`。预训练和 SFT 也可显式设为零。
RL 请省略该字段或保持 `None`。填写任何数值都会报错，包括零。

Grain 使用此项损失时，每层 MoE 需要独立路由器。请用按文档隔离的 FlexAttention、
`pp=tp=cp=ep=1` 和 AdamW，设置 `compile=False`，省略 MTP、LoRA、参数冻结、
校准和运行时覆盖项。此 AdamW 检查点路径不支持哈希路由表。

历史 `full_preload` 配方若设置正数 `moe_aux_loss_coeff`，须采用 `pp=tp=cp=1` 并关闭 MTP。
路由器已自带辅助损失时，重复启用会报错。
辅助损失先在每个微批内对文档和路由层取平均，
再对梯度累积组和数据并行进程取平均。填充位置不参与计算。跨行文档的每一段单独计入，
因此即使 token 总数相同，改变打包方式也可能改变辅助损失。

训练器会保留门控层输出的 logits 和选中的专家编号，在激活重计算之外计算路由概率。
这些中间结果会增加显存占用。按文档分组可能触发主机与设备同步。请设置 `accelerator_graph="off"` 或 `"auto"`，
后者在此路径下选择即时执行。显式开启图捕获会报错。

### LoRA

内置在线 RL 运行时会在分配进程前拒绝 LoRA。分布式发布端仍需验证合并后的策略权重。

与 Kimi 教程一样，全量训练时省略 `ModelConfig.lora` 或传入 `None`。
如需低秩适配，从 `titaninfra.config` 导入 `LoRAConfig`，构造 `ModelConfig` 时传入
`lora=LoRAConfig(rank=8)`。按默认 alpha 计算，适配器更新量会乘以 2。
各训练阶段共用这一配置。实际支持范围取决于投影结构、并行布局、优化器和训练路径。

| `LoRAConfig` 字段 | 默认值 | 如何选择 |
|---|---|---|
| `rank` | 必填 | 正整数。若目标 GroupedLinear 投影要求按 8 对齐，请用 8 的倍数。 |
| `alpha` | `16.0` | 有限正数，缩放系数为 `alpha / rank`。 |
| `target_modules` | `None` | 默认自动选择所有支持的投影。也可列出一个或多个模块全名的后缀，每项都应匹配到支持的投影。 |
| `trainable_modules` | `[]` | 这些模块保留全量训练，不要为相同权重再指定适配器。 |
| `expert_adapter_layout` | `"per_expert"` | 默认每个专家独享一对因子。兼容的分组专家可用 `"shared_outer"` 共享 W13 的 A 和 W2 的 B。 |

两个列表中的路径均须非空，各自不得重复或使用通配符。首次加载已核验的基础权重时，
设置 `initial_load_model_only=True`。按步保存的适配器检查点不包含冻结的基础权重。
续训时保持原基础权重、秩、缩放系数、目标投影、全量训练模块和布局不变。
关闭 `last_save_model_only` 和 `last_save_in_hf`。合并导出时，
使用完整的未分片张量单独调用 [`save_merged_hf`](../../titaninfra/lora_export.py)。
训练末步的 HF 导出器会拒绝尚未合并的适配器因子。

迁移 Python 配方时，将旧的扁平字段（如 `lora_rank=8, lora_alpha=32`）改成
`lora=LoRAConfig(rank=8, alpha=32)`，不要混用。回放历史实验时，先用运行收据核验原清单，
再将模型段传给 `ModelConfig.from_manifest`。保留原始文件不变。

## TrainConfig

### 必填字段

| 字段 | 默认值 | 如何选择 |
|---|---|---|
| `local_batch_size` | 必填 | 每个 DP rank 每个微批可容纳的行数。在 RL 中与 `seq_len` 相乘得到每个 rank 的物理打包容量，单位为 token。 |
| `global_batch_size` | `-1` | Grain 按记录训练时直接计样本数，按 token 打包时将正整数值乘以 `seq_len` 得到[全局输入目标](#并行与显存)。支持自动推导时可用 `-1`，恢复时可继承已存预算。RL 可省略此项，由[采样设置](rl-settings.md#1-配方)推导名义槽位数。 |
| `seq_len` | 必填 | 移位后每行的输入上限。改变行宽会影响打包的 token 预算，按记录计数时每步样本数不变。构建模型时还会检查上下文上限。GPT-OSS 最多 131,072 个 token，Kimi K3 的 `debugmodel` 最多 16,384 个，`Kimi-K3` 最多 262,144 个。 |
| `optimizer` | 必填 | 选择一个[优化器](#优化器与-lr-调度)。它同时保存 AdamW 参数组的配置。 |
| `scheduler` | 必填 | 选择一个[学习率调度器](#优化器与-lr-调度)，显式指定预热方式。 |
| `max_grad_norm` | 必填 | 更新前裁剪全局梯度范数。设为 `0` 会把非零梯度裁到零。 |
| `optimizer.lr` | 必填 | AdamW 分组缩放与调度之前的峰值学习率，须为有限正数。 |
| `optimizer.beta1` | 必填 | 一阶矩衰减系数取 `[0, 1)`，增大后保留更长梯度历史。 |
| `optimizer.beta2` | 必填 | 二阶矩衰减系数取 `[0, 1)`，越大越慢适应梯度尺度变化。 |
| `optimizer.eps` | 必填 | 正数，用于二阶矩较小时稳定分母。 |
| `optimizer.weight_decay` | 必填 | AdamW 解耦权重衰减取非负值。Muon 的衰减单独配置。 |

还须显式指定 `optimizer.state_dtype`、`scheduler.min_lr_ratio` 和一种预热方式。
`scheduler.warmup_steps=0` 关闭预热。若按比例预热，填写 `scheduler.warmup_ratio`，
并省略 `warmup_steps`。缩短训练时也要检查预热长度。

下面摘自 [train_sft.py](../assets/kimi_vl/train_sft.py)，
使用单个 `proportion=1.0` 的消息流。流定义和启动命令见[训练指南](training.md)。

```python
from titaninfra.config import (
    AdamWConfig, CheckpointSchedule, CosineSchedulerConfig, LoggingConfig, MetricsConfig, TrainConfig,
)

hf = "/models/Kimi-VL-A3B-Thinking"
logging = LoggingConfig(
    # Log scalars frequently and keep the three most recent checkpoints.
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(
        interval=500,
        keep_latest_k=3,
        save_last=True,
    ),
)
train = TrainConfig(
    tokenizer_path=hf,
    grain_budget_policy="cumulative",  # Stay close to the token budget without splitting messages.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Target four full rows of input tokens. Keep the last conversation intact.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=1e-5,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
        # AdamW matches parameter names in order. Unmatched weights keep the base LR.
        layer_lr_overrides={
            r"^layers\.[0-3]\.": 0.5,  # Blocks 0 to 3 peak at 5e-6.
            r"^tok_embeddings\.": 0.1,  # Token embeddings peak at 1e-6.
        },
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=100,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-sft",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)
```

### 图捕获与预处理

`TrainConfig.accelerator_graph` 控制前反向图捕获，与 `ModelConfig.compile` 独立。
图捕获会占用显存并增加启动耗时，可减少重复启动内核的开销。先用默认值，
再查看实际模式和选择原因。

| 模式 | 使用条件 |
|---|---|
| `"auto"` | 默认值。符合条件的固定整步使用 `"all_groups"`，仅组数变化时使用 `"per_group"`，其余即时执行。 |
| `"off"` | 即时执行，适合建立基线或处理变化的输入形状。 |
| `"all_groups"` | 一次捕获全部微批组。组数和张量形状都要固定。 |
| `"per_group"` | 各组重放同一张图，组数可变。各组结构、张量元数据和接收梯度的参数须一致。保持 `fsdp_defer_gradient_reduction=False`。逐组归约可能改变 HSDP 通信耗时和舍入误差。 |

**Grain 捕获**要求设备支持、稠密文本模型、AdamW、Flex、`block_causal`
和 `tp=pp=cp=ep=1`。提前准备和按需构建的训练行共用同一套检查。

- 精确预算下，`hard_truncate` 文本循环时组数固定。使用 `grain_end_policy="infinite"`。
  单条严格结束的 `no_pack` 文本流默认即时执行。显式捕获须指定 `steps` 和正的
  `global_batch_size`，标签移位后每条真实行须满宽且全部位置有监督。
- 累计预算支持逐组重放。无限循环的 `sentence_boundary` 文本须显式指定步数，
  严格结束的有限配额 `hard_truncate` 文本按数据推导步数。每组物理形状固定，
  按当步实际行数、填充和全局分母校验。此模式不支持延迟梯度归约。

两种模式都可[按流统计交叉熵](training-settings.md#比较各数据流的损失)。
权重范数和奇异值熵在更新提交后于图外采样。带验证、加权输入、
裁剪、分块指标、MoE 健康度、冻结参数或 LoRA 时使用即时执行。
续训时 `"auto"` 沿用存档模式，包括历史即时执行。须保留原 DP 布局、每卡批量和
梯度归约设置。比较捕获和即时执行时，两边要用相同的归约方式。

普通训练显式要求捕获时，会在加载加速器插件后、打开运行目录前检查设备支持。
设备不支持、`ep>1`、模型带多模态编码器、普通训练采用 `varlen` 注意力，
或 [`moe_aux_loss_coeff`](#moe-模型选项) 为正数时，显式要求捕获会报错。
Kimi-VL 即使处理纯文本也会检查图像占位符，因此 `"auto"` 对它使用即时执行。
RL 另有[训练图限制](rl-settings.md#训练图捕获)。
如需逐组搬运输入和构造掩码，设置 `preprocess_microbatch_groups_lazily=True`
（默认 `False`），并使用 `"off"` 或 `"auto"`。主机端打包和图像解码方式保持不变。

**比较两个微批组的预处理时机。** [四卡 CPT 配方](../assets/kimi_vl/train_cpt.py)
使用 EP=4，两次运行都保持 `accelerator_graph="off"`。

1. 在脚本中填好模型和数据路径，选择全新的 `dump_folder`。保留 `preprocess_microbatch_groups_lazily=False`，让训练器提前准备好两个微批组。在仓库根目录运行下方命令。
2. 在同一份 `TrainConfig` 中，只把 `preprocess_microbatch_groups_lazily` 改为 `True`，并将 `dump_folder` 换成新目录，例如 `"/outputs/kimi-cpt-lazy"`。再次运行同一命令。

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_cpt.py
```

固定输入顺序、掩码、设备网格和更新次数。先核对损失、梯度和恢复结果，
再比较启动后的有效 token 吞吐、峰值显存和单步耗时。实际加速效果仍需在目标设备上验证。

### TorchTitan 运行时与组件替换

环境准备、版本要求和可运行的双卡示例见[昇腾 NPU 平台部署指南](ascend.md)。

`use_torchtitan_npu` 默认为 `False`，开启后在训练前加载兼容的 TorchTitan-NPU 插件。
`torchtitan_overrides` 独立于该开关，默认是空列表，接受已注册的 TorchTitan
组件替换函数路径，格式为 `module.function`。请只填写可信模块的路径。

这两个选项作用于预训练和 SFT 使用的 TorchTitan Trainer。RL 直接构建训练引擎，
请保留 `use_torchtitan_npu=False` 和 `torchtitan_overrides=[]`。
启用插件或传入非空替换列表时，`RLConfig` 会报错，从清单恢复时也会执行这一检查。

使用独立的昇腾 NPU 平台 Kimi 调试配方时，可以在配方的 `TrainConfig` 中传入以下参数。

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan 会导入列表中的模块，并对匹配的组件应用替换函数。仅开启插件不会自动选择 RoPE 实现。

### 优化器与 LR 调度

`train.optimizer` 提供三种正式选项。通用训练可选 `AdamWConfig`，默认使用融合实现（`implementation="fused"`）。
`MuonAdamWConfig` 适合按张量大小选择 Muon 参数的混合配方。新建分布式 Muon 任务时，
在支持的 [Kimi-VL](#kimi-vl-distmuon) 和 [Inkling 2 Mini](#mini-distmuon) 布局上使用 **`DistMuonConfig`**。TorchTitan FlexShard 按完整逻辑矩阵分配计算，负责动量、重分布和回写。TitanInfra 对每个矩阵独立执行五次多项式 Newton–Schulz 迭代，包括每个专家的各个投影。模型适配器核对矩阵边界和参数归属。

`lr` 设置 AdamW 基础学习率，`muon_lr` 设置矩阵组基础学习率。训练时要核对调度后各组的实际学习率。完整续训须沿用保存时的优化器、布局、后端、精度和编译设置。切换优化器或后端时，只加载模型权重，在新目录中重新初始化优化器和调度器。

从 `titaninfra.config` 导入以下具体类型。`TrainConfig` 要求各选一个优化器和调度器，
普通训练与 RL 使用相同的入口。Python 构造器自动填入 `name`。传字典给 `model_validate` 时，
`optimizer` 与 `scheduler` 的字典各自必须包含 `name`。完整对象的例子见[必填字段](#必填字段)。

| 类型 | `name` | 适用场景和限制 |
|---|---|---|
| `AdamWConfig` | `"AdamW"` | 所有可训练参数都走 AdamW。若要把部分矩状态移到主机，使用此类型。省略所有 Muon 字段。 |
| `MuonAdamWConfig` | `"MuonAdamW"` | 对符合条件的矩阵使用 Muon，其他参数用原生 AdamW。显式设置[十项矩阵参数](#muonadamw)和 `state_dtype="fp32"`。 |
| `DistMuonConfig` | `"DistMuon"` | 新任务默认使用 TitanInfra 后端即时执行 Newton–Schulz。模型和并行布局决定哪些矩阵可以使用它。 |
| `CosineSchedulerConfig` | `"cosine"` | 预热后按余弦曲线衰减。 |
| `LinearSchedulerConfig` | `"linear"` | 衰减阶段按线性曲线降低学习率。 |
| `SqrtSchedulerConfig` | `"sqrt"` | 衰减阶段按平方根曲线降低学习率。 |
| `ConstantSchedulerConfig` | `"constant"` | 预热后保持组基础学习率。仍须填写 `min_lr_ratio`，实际下限比例是 `1.0`。 |

下表的路径从 `train` 开始。`steps`、`max_grad_norm`、数据加载和损失选项直接由
`TrainConfig` 管理。`train.scheduler` 控制所有参数组的学习率变化，
`train.logging.checkpoint` 单独控制保存时间。
[修改配方和读取旧清单](training-settings.md#修改配方)时，保留参数组顺序。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `steps` | `100` | 使用 `proportion` 或无配额时显式指定。使用 `choose` 或 `repeat` 时省略，根据打包结果推导步数。 |
| `mix_unit` | `None` | [混合单位](data.md#混合与调度)。省略时新开训练采用默认值，恢复时继承已保存的单位。显式选项为 `"input_tokens"` 和 `"row"`。使用 `choose`、`repeat` 或 RL 时省略。 |
| `optimizer.implementation` | `"fused"` | `fused` 兼容两种矩状态精度。`foreach` 和 `for-loop` 要求 `optimizer.state_dtype="fp32"`，`fused_opt_states_bf16` 要求 `"bf16"`。 |
| `optimizer.state_dtype` | 必填 | 设为 `"fp32"` 时，AdamW 的一阶矩和二阶矩跟随参数精度。若要保留 FP32 主权重并用 BF16 存储矩状态，请给 TorchTitan AdamW 或 DistMuon 中的 AdamW 参数组设置 `"bf16"` 和 `param_dtype="fp32"`。`MuonAdamW` 只支持 `"fp32"`。`muon_ns_dtype` 单独控制 Newton–Schulz 的计算精度。 |
| `optimizer.adamw_moment_cpu_offload_fraction` | `0.0` | 放入主机锁页内存的本地矩状态字节比例（0–1），按完整参数向上取整。正值要求 Grain、`AdamWConfig`、`model.cpu_offload=False`、融合实现及连续存储的 CUDA 参数。先用能满足显存预算的最小比例。 |
| `optimizer.layer_lr_overrides` | `None` | [参数组](#参数组)按正则表达式的声明顺序取第一个匹配的非负倍率。`0` 表示零学习率。 |
| `scheduler.warmup_steps` | 显式填写 | 非负整数。字段声明为 `200`，省略时仍须提供 `warmup_ratio`。两种方式同时填写或都省略均会报错。 |
| `scheduler.warmup_ratio` | `None` | 预热比例取 `(0, 1]`。指定比例时省略 `warmup_steps`。 |
| `scheduler.min_lr_ratio` | 必填 | 衰减下限相对基础学习率的比例，取值为 `[0, 1]`。恒定调度保持 `1.0`。 |
| `scheduler.decay_ratio` | `None` | 在 `[0, 1]` 内选择衰减阶段占总步数的比例。省略时预热后就开始衰减，`0.2` 表示仅在最后 20% 步数内衰减。 |
| `chunked_loss` | `False` | [稠密 Qwen3 Flex 纯 DP 配方](training.md#grain-chunked-ce)可选分块交叉熵，Mini Grain 必须开启。 |
| `loss_num_chunks` | `1` | 块数大于 1 时必须启用 `chunked_loss=True`。启用后即使只分一块也走分块包装器。Grain 要求块数整除 `local_batch_size * seq_len`，恢复时保持一致。 |
| `neftune_noise_alpha` | `None` | 普通训练的 NEFTune 嵌入噪声强度，SFT 常用 5–15。RL 必须保持 `None`。 |

RL 保持 `train.chunked_loss=False` 和 `train.loss_num_chunks=1`，
通过 [`algorithm.num_loss_chunks`](rl-settings.md#3-目标函数) 设置策略损失的分块数。

NEFTune 使用 `Embedding(input) + Uniform(-1, 1) × α / √(L × d)`，其中 `L`
是序列长度，`d` 是 hidden size。

### MuonAdamW

使用 `AdamWConfig` 时，请省略全部 Muon 参数，即使手动填写默认值也会报错。
改用 `MuonAdamWConfig` 时，需显式填写下表从 `muon_lr` 到 `muon_gather_mode` 的十个字段。
旧版 AdamW 记录若包含未生效的 Muon 设置，请按[读取旧清单](training-settings.md#读取旧清单)恢复。

MuonAdamW 跳过冻结参数。可训练张量的元素总数达到 `muon_min_ndim_size` 后，
再根据形状和参数名判断是否交给 Muon。

- **二维**参数名不能包含 `tok_embeddings`、`embed_tokens`、`output` 或 `lm_head`，
  默认也排除含 `gate` 的参数名。
- **三维**参数名须包含 `experts.w1`、`experts.w2` 或 `experts.w3`。
- **四维**合并权重 W13 的形状须为 `[专家数, 2, m, n]`，参数名须以
  `routed_experts.w13.weight` 结尾。

其余可训练参数由 AdamW 更新。Muon 对本地专家矩阵批量执行 Newton–Schulz，
每个专家的 W13 门控投影和上投影分别计算。`muon_gather_mode=True` 只聚合二维矩阵。
三维和四维专家张量可以沿专家轴分片。若沿末两维中的任一维实际拆分了单个矩阵的行或列，
Muon 构造器会在此模式下拒绝该布局。

下表字段均属于 `train.optimizer`。MuonAdamW 须显式填写前十项。Kimi-VL 和 Mini 的 DistMuon 须显式填写其中八项，`muon_gather_mode` 和 `muon_include_router` 可省略，分别自动取固定值 `True` 和 `False`。请设置 `muon_min_ndim_size=4096`、`muon_scale_factor=0.2`。K3 按名称选矩阵，规则见下文。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `muon_lr` | `0.02` | Muon 矩阵参数组的学习率，须为有限正数。 |
| `muon_momentum` | `0.95` | 动量 EMA 系数，取值为 `[0, 1)`。 |
| `muon_nesterov` | `True` | 在 Newton–Schulz 正交化前使用 Nesterov 动量。 |
| `muon_ns_steps` | `5` | Newton–Schulz 迭代次数，范围 1–20。 |
| `muon_weight_decay` | `0.0` | Muon 解耦权重衰减。 |
| `muon_min_ndim_size` | `4096` | MuonAdamW 按整个二维、三维或四维张量的元素总数判断是否达到阈值。 |
| `muon_include_router` | MuonAdamW 为 `False`，DistMuon 为 `True` | MuonAdamW 设为 `True` 时仅取消对二维参数名中 `gate` 的排除，元素数阈值仍然有效。K3 用 Muon 更新路由器。Kimi-VL 和 Mini 自动取 `False`，可训练路由器交给 AdamW。 |
| `muon_ns_dtype` | `"bf16"` | Newton–Schulz 计算精度。Kimi K3 和 Kimi-VL DistMuon 固定为 BF16。Mini 支持 FP32 的布局见下表。 |
| `muon_scale_factor` | MuonAdamW 为 `1.0`，DistMuon 为 `0.2` | 除下文 V4 混合迭代外，DistMuon 使用 `match_rms_adamw`。每个形状为 `m × n` 的逻辑矩阵，其调度后的 Muon 学习率乘一次 `0.2 × √max(m, n)`。 |
| `muon_gather_mode` | `False` | MuonAdamW 设为 `False` 时对二维权重的各个分片做 BlockMuon 近似计算，全量恢复 Grain 检查点时须保持 DP 总度数和每个副本的分片数不变。设为 `True` 时聚合完整二维矩阵执行 Newton–Schulz，其余检查通过后可扩缩容。Kimi-VL 和 Mini DistMuon 自动取 `True`。K3 省略此项。 |
| `dist_muon_compile_ns` | `None` | 省略或设为 `False` 时即时执行 Newton–Schulz。仅 Mini EP4 的 `"titaninfra"` 后端支持 `True`。此项与 `model.compile` 独立。 |
| `dist_muon_ns_backend` | `None` | 新配方默认解析为 `"titaninfra"`，精简导出也会记录实际后端。K3 和 Mini 可选 `"torchtitan"` 做即时 BF16 参照。恢复时保持原后端。 |
| `max_nccl_ctas_for_comms` | `None` | 仅 DistMuon 可限制矩阵传输的 NCCL 线程块数。省略时 Kimi K3 保持 8，Kimi-VL 和 Mini 不设上限。`0` 取消限制。正整数最大为 `2147483647`，要求 CUDA/NCCL 且参数驻留 GPU。减小上限可能为计算留出更多资源。 |
| `muon_ns_inductor_deterministic` | `None` | MuonAdamW 或编译版 Mini EP4 DistMuon 可显式开关 Inductor 确定性。即时执行时省略。恢复时保持一致。 |
| `muon_qk_clip_tau` | `None` | 仅限 MuonAdamW。设为有限正数可启用每次优化器更新后执行的额外 [QK-Clip 钩子](../en/research.md#qk-clip-thresholds)（英文）。 |

钩子将每个注意力头的 Q、K 权重的 Frobenius 范数相乘，除以 `sqrt(头宽)`，
再与 `train.optimizer.muon_qk_clip_tau` 比较。钩子使用这个代理值，不测量实际注意力 logit。
MLA 仅用 NoPE 分量和对应的宽度计算。GQA 多个查询头共享 K 时只缩放 Q。
钩子不改动门控行、V 和冻结权重。

`deepseek_v4` 采用当前钩子不支持的共享 `wkv`，`kimi_k2_7` 原生 FlexAttention
已按固定阈值 100 执行 QK-Clip。两者都必须保留 `None`，仅停用额外钩子，原生裁剪仍生效。
流水线并行时，至少一个阶段须持有受支持的可训练配对。只有输出头或归一化层的阶段会跳过钩子。
整个模型没有可用配对、仅冻结 Q 或 K 一侧、优化器未持有配对中的任一权重，
或融合 QKV 布局无法识别时，注册钩子前会报错。分布式权重可使用普通行分片、
列分片或复制，暂不支持部分归约和交错分片。

**Grain 文本训练的逐头 DistMuon。** 对支持的文本解码器，选用
`DistMuonConfig` 后，优化器会先用分片前的融合 QKV 权重总元素数与
`muon_min_ndim_size` 比较。达到阈值时，`qkv` 布局按注意力头分别
更新查询、键和值。共享的键头或值头只更新一次，动量仍按原参数形状
保存。沿用现有 Grain、精度和并行配置即可，无需新开关。

将选定的 FULL 断点交给预检后，可用 `plan.explain` 查看实际布局。
恢复 `matrix` 断点时沿用整块投影更新。切换布局时仅加载权重，重新
初始化优化器和调度器。这项调整不改变视觉模型和 RL 配方。

**DeepSeek V4 DistMuon** 在发布版结构上使用 8+2 次 Newton–Schulz 迭代。
选择 `DistMuonConfig`，省略 `muon_min_ndim_size`、`muon_ns_steps` 和
`muon_scale_factor`。矩阵组默认沿用基础学习率和权重衰减，也可分别指定。
每个逻辑矩阵只缩放一次，系数为 `0.18 × √max(m, n)`。嵌入层、输出头、
RMSNorm 和 mHC 静态系数由 AdamW 更新。

小规模集成检查可选 `deepseek_v4/torchtitan_debugmodel`。当前路径要求 Grain
单流纯文本、`grain_end_policy="infinite"`、DP2、标准 EP1 或 EP2，TP、PP、CP
均为 1。使用 BF16 计算、FP32 主权重和优化器状态，关闭 MTP，设
`compile=False`。小模型只检查更新布局。Flash 和 Pro 的整模显存需求和训练
效果仍需单独验证。恢复旧断点时保留原优化器。

**Kimi K3 DistMuon。** Grain 使用具名矩阵，MLA 和 KDA 按逻辑块分别更新，路由器归 Muon。
省略 `muon_gather_mode` 和 `muon_min_ndim_size`。使用单个本地文本流、原生分词器、
`hard_truncate` 和 `add_bos_eos=True`，显式指定 `steps`，保留默认 `exact` 预算和 `strict` 耗尽策略。
选择 `attn_backend="varlen"`、`attn_mask_type="block_causal"`、`tp=pp=cp=1`，
使用可整除 `dp_shard` 的标准 EP 和原生路由器。FP32 主权重与状态常驻设备，使用 BF16 计算，
Newton–Schulz 使用即时执行的 BF16 实现，缩放系数为 0.2。
省略自定义参数组、冻结、LoRA、MTP、验证流、校准和运行时覆盖项。
`accelerator_graph` 使用 `"auto"` 或 `"off"`。续训须保留已保存的后端，旧加载器的游标仍需
单独证明连续性。以下仅演示优化器配置。

```python
from titaninfra.config import DistMuonConfig

optimizer = DistMuonConfig(
    lr=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    state_dtype="fp32", muon_lr=1e-4,
)
assert optimizer.model_dump(exclude_defaults=True)["dist_muon_ns_backend"] == "titaninfra"
```

恢复旧 K3 任务时，把保存的训练配置交给 `TrainConfig.from_manifest`。如果旧 K3 清单没有后端字段，读取时会保留 `"torchtitan"`，也能处理旧版导出记录的通用 Muon 默认值。精确恢复时保持原后端。

`MuonAdamW` 可使用独立学习率（`muon_lr=0.02`、`muon_scale_factor=1.0`）
或共享学习率（`muon_lr == lr`、`muon_scale_factor=0.2`）。模型没有特殊精度要求时，
建议从 `optimizer.state_dtype="fp32"` 和 `param_dtype="fp32"` 开始。

### Kimi-VL DistMuon

以下 Instruct 候选配方均用 4 个训练进程（`dp_replicate=2`、`dp_shard=2`、`ep=2`）、
标准 EP 和块因果 FlexAttention。使用 BF16 计算、FP32 主权重和优化器状态，
该布局仅支持 `"titaninfra"` 后端即时执行 BF16 Newton–Schulz，可省略 `dist_muon_ns_backend` 和 `dist_muon_compile_ns`。
冻结包含投影层的 `vision_encoder`，保留原生 QK-Clip，省略 `muon_qk_clip_tau`。
矩阵组的初值为 `muon_lr=5e-6`，含可训练路由器的 AdamW 组初值为 `lr=1e-6`。
端到端 GPU 验证尚未完成。

- [图文 SFT](../../recipes/kimi_vl/sft_dist_muon.py) 用 4 张卡。指定 Instruct HF 路径和一份
  本地 Parquet，用户消息含 PNG 图像和文本块，随后是助手的文本回复。
  `family` 和 `tokenizer_name` 均填 `"kimi_vl"`，设置 `sft_mask_mode="manual"`
  和 `resolution_policy=ResolutionPolicy()`。
  Grain 按完整对话打包（`full_sample`，不额外加 BOS/EOS），训练时全量重计算并冻结专家偏置。
  设置 `repeat=1`、`cumulative` 和 `strict`，省略 `steps`。每次更新以 8 × 2,048 个输入
  token 为目标，Grain 据此推导通过筛选的对话训练一遍所需的步数。
- [Geometry3K GRPO](../../examples/rl/kimi_geometry3k_dist_muon.py) **另需 4 张卡**运行 4 个
  vLLM 副本。只启动一个控制器，每轮抽 4 题，每题生成 4 个回答，通过 NCCL 同步发布权重。
  省略 `train.data_loading`，这些单轮图像请求关闭专家路由回放。

### Mini DistMuon

三个候选配方均按单机 8 个训练进程和 EP8 配置，端到端 GPU 验证尚未完成。
保持视觉编码器冻结和 `model.cpu_offload=False`。矩阵组学习率 `muon_lr` 和
AdamW 组学习率 `lr` 分别设置，初值可以相同。配方对共享循环层使用 0.5 倍率，
请核对调度后各参数组的实际学习率。

| 入口 | 数据与调度 | `muon_lr` / `lr` 初值 |
|---|---|---|
| [文本预训练或 CPT](../../recipes/inkling2_mini/pretrain.py) | 单条 JSONL 流，exact/strict，20 步。默认加载 HF 权重。设 `initial_weights=None` 时只用 HF 分词器，冻结的视觉模块未经训练。 | `1e-5` / `1e-5` |
| [图文 SFT](../../recipes/inkling2_mini/sft.py) | 单条 Parquet 消息流，cumulative/infinite，15 步。使用已预训练的视觉权重。 | `5e-6` / `5e-6` |
| [文本 GRPO](../../recipes/inkling2_mini/grpo.py) | 一个控制器，训练和生成共用 8 张卡，计划 2 步。实验性 [Base 图文配方](rl.md#mini-base-图文-grpo) 有单独的筛题和回放要求。 | `5e-6` / `1e-6` |

已有任务保留 [AdamW 预训练](../../recipes/inkling2_mini/pretrain_adamw.py)、
[AdamW SFT](../../recipes/inkling2_mini/sft_adamw.py) 或
[MuonAdamW GRPO](../../recipes/inkling2_mini/grpo_muon_adamw.py) 的原始设置。

Mini 对 W13 的门控投影和上投影分开计算，共享循环层的每个物理参数只更新一次。按 [SFT 示例](training.md#纯文本-sft-的-distmuon-配置)显式填写八项 Muon 参数。设置 `freeze_params=["vision_encoder"]`，省略 `muon_qk_clip_tau` 和 `vision_training`。

- **Mini Grain** 要求 BF16 计算、FP32 主权重、`state_dtype="bf16"` 和
  `chunked_loss=True`。使用 DistMuon 时设 `freeze_expert_bias=True`。
  根据模型上下文上限和显存预算选择 `seq_len`，确保
  `local_batch_size × seq_len` 能被 `loss_num_chunks` 整除。
- **图文 SFT** 使用原生图像分辨率策略、`full_sample` 和块因果 FlexAttention。
  配方使用 2,048 个位置，每个 rank 两行，损失分八块计算。更长的行也能打包多条对话。
  有限配额使用 cumulative/strict 并省略 `steps`。若按顺序交付 `no_pack` 消息，
  还须设 `shuffle=False`，将 `global_batch_size` 设为 `DP × local_batch_size` 的正整数倍，
  并确保配额能分成完整的全局批次。
- **输入顺序和执行方式** 可分别设置。SFT 配方保留原始顺序、固定种子和确定性训练。
  若需打乱 `full_sample` 样本，
  设 `shuffle=True` 并在恢复时沿用原 `shuffle_seed`。模型编译使用 Mini 默认区域，
  与 Newton–Schulz 编译独立。联合训练独立 DSpark 草稿时须设 `model.compile=False`。
- **[文本 GRPO](rl-settings.md#mini-distmuon)** 直接接收 rollout 批次。
  省略 `train.data_loading`，设置 `ep_backend="standard"`、`train.chunked_loss=False`
  和 `train.loss_num_chunks=1`。示例使用 FP32 状态和 `algorithm.num_loss_chunks=8`。

Mini DistMuon 使用 8 张训练卡，设置 `tp=cp=pp=1`。省略 `dist_muon_compile_ns` 即可即时执行。断点恢复时，保持并行布局和 Newton–Schulz 设置不变。

| `ep` | `dp_replicate × dp_shard` | Newton–Schulz 执行方式 |
|---|---|---|
| 8 | 1 × 8 | 两种后端均要求即时执行，设置 `muon_ns_dtype="bf16"` 并省略 `muon_ns_inductor_deterministic`。 |
| 4 | 2 × 4 | `"titaninfra"` 可即时或编译执行 BF16 和 FP32。只有 `dist_muon_compile_ns=True` 时才能设 `muon_ns_inductor_deterministic`。`"torchtitan"` 仅支持即时 BF16。 |

### 参数组

**Kimi-VL AdamW 示例。** 优化器按声明顺序对注册参数名
做正则匹配。每个参数归入首个命中的组。开头的 `^` 要求从参数名起始位置匹配，
因此文本层规则会跳过 `vision_encoder.layers.*`。

| 参数 | 倍率 | 峰值学习率 | `min_lr_ratio=0.1` 时的余弦衰减下限 |
|---|---:|---:|---:|
| 文本层 0–3 | 0.5 | `5e-6` | `5e-7` |
| 词嵌入 | 0.1 | `1e-6` | `1e-7` |
| 其余可训练参数 | 1 | `1e-5` | `1e-6` |

调节 `lr` 会同时缩放三组学习率。只想调整某一组时，修改该组倍率即可。
梯度累积结束后，先按 `max_grad_norm=1.0` 限制全局梯度范数，再由 AdamW
用各组学习率更新。每组在每个模型分段中都必须分到可训练参数。
本例保持 `pp=1`，换模型时请重新检查参数名。

**冻结参数。** 在支持的 Grain 布局上，`freeze_params` 在创建优化器前关闭命中参数的梯度。
冻结参数保留权重，不占用优化器状态，也不参与梯度裁剪。只对可训练参数设置
`layer_lr_overrides`。倍率设为 `0` 时，参数仍归优化器管理，梯度仍计入裁剪范数。
[Inkling 2 Mini](training.md#inkling-2-mini)
有独立的分组规则。只有 Inkling 2 Mini 支持同时使用 `layer_lr_overrides` 和 `MuonAdamW`。

Qwen3、Qwen2.5 和 Llama 3 的稠密解码器在单阶段 Grain 训练中采用 AdamW 和
`tp=pp=cp=ep=1`，且未启用 LoRA、MTP 和 TorchTitan 覆盖时，可用正则表达式选择冻结参数。
例如 `freeze_params=[r"^layers\.0\."]` 冻结第一层。绑权参数须覆盖全部别名，保留至少一个
可训练参数。无论是否冻结，均可用 `optimizer.layer_lr_overrides={"attention_norm": 0.5}`
将仍可训练的注意力归一化参数的学习率减半。完整续训会核对原表达式和实际参数归属。修改冻结范围时，
请只加载权重并在新目录启动。

对受支持的纯文本 MoE 解码器，Grain AdamW 可同时冻结嵌入层并调整可训练门控参数的学习率。
Moonlight SFT 对照在训练配置中设 `freeze_params=["tok_embeddings"]`，在优化器中设
`layer_lr_overrides={"gate": 0.1}`。要求 `tp=pp=cp=1`，使用 Flex 和 `block_causal`，
关闭编译和路由辅助损失，且不单独冻结路由器。该单阶段路径不支持视觉训练、LoRA、MTP 或
TorchTitan 覆盖。CPU 已核对参数分组和小模型更新、恢复，所选专家布局还需实机验证。

**恢复历史 `full_preload` 训练**时，保持原有冻结规则和参数分组。使用冻结规则保存的完整断点
会记录冻结方式和参数归属。旧断点若没有该标识，沿用原冻结规则时须完整恢复训练状态，
并核验原有的零学习率组。这些组仍计算梯度并参与裁剪。仅凭零学习率无法区分旧冻结规则
和零倍率。对无标识的旧断点省略冻结规则时，仍按原有方式覆盖学习率。
如需更改冻结规则，请在新的运行目录中仅加载模型权重。

旧 `full_preload` 模型只要有参数关闭了梯度，TorchTitan 就会拒绝
`last_save_in_hf=True`。如需保留可续训的末步 DCP，请同时关闭
`last_save_model_only` 和 `last_save_in_hf`。对支持转换的完整模型，
可在训练后[用 `to_hf` 转换已保存的断点](api.md#checkpoint-转换)。

历史 `full_preload` AdamW 配方和 RL 使用 Python 正则表达式搜索参数名。例如，
`freeze_params=["attention_norm|ffn_norm"]` 会匹配包含任一子串的名称。
只匹配顶层输出权重时用 `r"^output\.weight$"`。每条原有规则都须命中参数。
冻结共享权重时须覆盖所有别名，并至少保留一个可训练参数。
RL 在创建优化器前逐项检查规则并冻结命中参数。
不同模型家族的内置视觉模块名可互为备选。旧版 RL 配方若用了 `|`，
恢复优化器状态前请核对实际冻结的参数。

Qwen3 MoE 和 GPT-OSS 纯文本解码器使用 Grain 时，省略 `freeze_params` 和 `layer_lr_overrides`。

Kimi-VL 使用 AdamW 和[对应的 Grain 布局](training.md)时，支持
`freeze_params=["vision_encoder"]`。冻结时须省略验证流和分层学习率。纯文本训练冻结视觉塔时，
另行核对模型的 EP 和输入限制。Grain 会在创建优化器前冻结整个模块，并将其排除在优化器
参数组之外。FULL 断点保留其权重，恢复时须使用相同的冻结布局。请核对
[模型与并行布局限制](training.md#grain-dcp)。Mini 消息 SFT 遵循
[独立的分组规则](training.md#inkling-2-mini)。

| 字段 | 默认值 | 如何选择 |
|---|---|---|
| `layer_lr_overrides` | `None` | 正则按顺序匹配，取首个命中的组，倍率为有限非负数。 |
| `freeze_params` | `None` | 冻结语义见上文，模块更名后重新检查分组。 |
| `vision_training` | `None` | 普通训练用于 Mini 消息 SFT，使用 Grain 和 AdamW。请先清空 `freeze_params`。 |

`VisionTrainingConfig` 的 `backbone`（不含连接器的视觉塔）和 `connector`
（合并层或投影层）默认均为 `None`，沿用当前阶段设置，至少指定一组。
每个 `VisionGroupTrainingConfig` 至少填写 `freeze` 和 `lr_multiplier` 之一，
两者默认均为 `None`。`freeze=True` 使整组退出更新。可训练组的有限正倍率
乘到调度后的基础学习率上。冻结组没有学习率。

旧预加载配方和 Qwen3 等文本解码器请省略此字段。
要更新视觉组，消息数据流必须启用图像。RL 省略 `data_loading`，
受支持的视觉模型只接受显式冻结（`freeze=True`），且要求 `pp=1`。

### MoE bias 调度

| 字段 | 默认值 | 含义 |
|---|---|---|
| `moe_bias_schedule` | `None` | `MoEBiasSchedule(calibration_steps=..., calibration_multiplier=..., freeze_after=...)`。 |

[Mini 配方](training.md#inkling-2-mini) 使用家族默认步长 `bias_gamma=0.001`，未配置调度或辅助均衡损失。Mini 的 `moe_load_balance_coeff=None` 表示继承默认值，也可用正数覆盖。零值会被拒绝；要停止更新，请设 `freeze_expert_bias=True`。

`MoEBiasSchedule` 默认继承家族的偏置基础步长，显式设置 `ModelConfig.moe_load_balance_coeff` 可覆盖该值。引擎在前向与反向计算前按 `num_completed_steps + 1` 确定从 1 开始的步号。完成第 20 步后恢复，下一步按第 21 步调度。

- `calibration_steps=N`（默认 `0`）增加 N 个参数学习率为零的校准步。第 1 至第 N 步的偏置步长为基础步长乘以 `calibration_multiplier`（默认 `50.0`），之后使用基础步长。
- `freeze_after=K`（默认 `None`）从第 K+1 步起将偏置步长设为零，即使仍处于校准期也生效。
- 设置 `freeze_expert_bias=True` 后，仍可单独设置 `calibration_steps` 进行零学习率校准。此时请省略 `freeze_after`，并保持 `calibration_multiplier` 的默认值。只有 `calibration_steps` 为正且偏置参与更新时，才可以调整倍率。

RL 要求 `train.moe_bias_schedule=None`。普通训练中，如果模型没有专家偏置，
需要零学习率阶段时只设置 `calibration_steps`。这时没有可加速或冻结的偏置更新，
默认倍数也不会改变校准过程。

### 多 token 预测

预训练、CPT 和 SFT 在 `TrainConfig.speculative` 选择辅助训练方式。
RL 只设置顶层 [`RLConfig.speculative`](rl-settings.md#mtpconfig)，省略嵌套的训练字段。
省略或设为 `None` 时关闭辅助训练。训练不会自动开启推测解码。
生成服务通过 [`generator.speculative`](rl-settings.md#选择推理时使用的草稿) 单独配置。

从 `titaninfra.config` 导入 `MTPConfig` 或 `DSparkConfig`。模型决定预测深度。
辅助损失缩放系数须为有限正数，默认 `mtp_scale=0.3`。

- **内置预测头**。DeepSeek V3 671B、DeepSeek V4 Flash、Pro 以及 Qwen3.5 的稠密和 MoE 型号用
  `speculative=MTPConfig()`。在 Grain 上使用 Flex、AdamW、`tp=pp=cp=ep=1` 和
  `model.compile=False`。保持
  `fsdp_unshard_in_current_stream=False`，省略 `moe_aux_loss_coeff`。
  V3 注册表中的 16B、236B、Kimi-VL 和 Moonlight 衍生模型没有可训练预测头。
  DeepSeek 的实验性 Grain 路径支持文本和无图消息，省略 LoRA、分层学习率覆盖和裁剪。续训时保持
  `mtp_scale` 不变。各预测深度按各自有效标签计算损失，验证报告主模型损失。
  历史 `full_preload` 检查点应按原输入路径恢复。
  Qwen3.5 的 Grain 实验路径支持纯文本或无图消息，使用
  `attn_mask_type="block_causal"` 和 `freeze_params=["vision_encoder"]`。
  省略验证流和 `resolution_policy`。递归层和注意力层都必须在文档边界重置。
  历史 Qwen3.5 预加载配方启用 MTP 时，训练流和验证流均限纯文本。
  省略 `speculative.lr` 保留原生组学习率。在已支持的 AdamW 路径上，
  `MTPConfig(lr=1e-5)` 只给预测头专属参数设置独立基础学习率。
  共享嵌入和输出权重保留原分组，联合反传后只更新一次。
  其他内置头优化器布局目前会拒绝显式设置该学习率。
- **Mini 独立草稿**。用 `speculative=DSparkConfig(raw_model_path="/models/mini")`。
  `raw_model_path` 必须是每个训练进程都能读取的绝对目录，包含原始 `config.json`
  和 `mtp.safetensors`。主目标更新目标模型，草稿从分离梯度后的特征学习，
  草稿损失只更新独立解码器。这是默认行为（`draft_only=False`）。
  如需离线单训草稿，在 `train.speculative` 的 `DSparkConfig` 中设置
  `draft_only=True`。使用单阶段 Grain、原始 HF 目标权重、
  `freeze_expert_bias=True` 以及 AdamW 或 DistMuon。省略 LoRA、视觉训练、
  专家偏置调度、NEFTune 和验证流。目标模型以评估模式运行，不计算梯度，
  不创建目标优化器和学习率调度器。没有草稿监督的批次只推进数据游标。
  精确续训需要同一份目标快照。最终 HF 导出只写草稿，引用原目标权重。
  RL 必须保留 `draft_only=False`。
  使用 BF16 和同步检查点，关闭 Grain 裁剪。预训练和 SFT 已支持的
  DistMuon Grain 布局也可使用 `local_batch_size=2`。其他路径保持
  `local_batch_size=1`。精确续训需要完整状态。
  Grain 上设置 `anchors_per_document` 时须使用 `no_pack`，并满足
  `local_batch_size * anchors_per_document <= anchors_per_microbatch`。
  省略时仍按微批选锚点。锚点数量会影响各预测深度的监督量，
  `anchor_chunk_size` 只决定每次处理多少个已选锚点。
  草稿沿用主模型的优化器类型，单独管理裁剪、状态和步数。
  草稿基础学习率取 `speculative.lr`（默认 `1e-5`），独立于主模型的学习率调度。
  使用 DistMuon 时，符合条件的完整矩阵按原生 Muon 规则缩放，
  小型融合权重、归一化、偏置和嵌入走 AdamW。
  恢复历史实验时，即使主模型使用 DistMuon，也保留原草稿的 AdamW 状态。

旧配方可继续用 `TrainConfig.mtp` 或顶层 `RLConfig.mtp`。原有的
`MTPConfig(raw_model_path=...)` 仍表示独立草稿。保留原写法恢复历史运行。
同一配置对象不能同时填写 `mtp` 和 `speculative`，即使其中一项为 `None`。

两条路径都要求 `model.compile=False`、TP=CP=PP=1。自动模式会关闭图捕获。
这组配置仍在试验中，各模型、各阶段的端到端训练和恢复尚待验证。

### 验证、数据加载与 checkpoint

Grain [自动分配加载进程](data.md#训练行的准备方式)。各供数 rank 按待处理任务、
分配的 CPU 核心和可用主机内存确定分词池和图像解码池的规模。
`prefetch_depth` 限制单步内同时处理的窗口数，默认为 2。
每个窗口单独限制字节数和像素数，调高前请核对主机内存。

启动后将所有 rank 的进程池回执传给 `plan.explain(..., observed=receipt)`，
通过 `grain_pools` 核对所选 rank 各池的实际进程数、CPU 编号和分配原因。
没有回执时，进程数仍待核验。重启时 Grain 重新核对当前资源，保留已提交的输入游标。

RL 直接接收 rollout 批次，请省略加载器预取设置。旧 `full_preload` 配方同样没有加载进程池。
`grain_max_bytes`、`grain_max_pixels`、`grain_device_memory_budget` 和
`grain_checkpoint_hash_workers` 仅供 Grain 使用。RL 绑定任务对、启用 MTP
或使用 DistMuon 时，
`resources.checkpoint_hash_workers` 控制检查点分片校验并发数，
`resources.checkpoint_prefetch_depth` 控制分片内的预取深度（默认 0，范围 0–4）。
详见 [RL 检查点计时和内存](training-settings.md#排查-rl-检查点保存耗时)。

请从 Python 配方中删除 `persistent_workers`、`pin_memory`、`image_decode_workers`、
`image_decode_prefetch`、`skip_corrupted_samples` 和 `max_consecutive_errors`。
这些字段没有控制实际数据加载。读取已校验的旧清单时使用
`TrainConfig.from_manifest` 或 `RLConfig.from_manifest`。Grain 清单读取器保留合法的历史规划窗口，
将旧预取设置映射到 `prefetch_depth`，遇到冲突时拒绝加载。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `speculative` | `None` | 预训练、CPT 和 SFT 的[多 token 预测](#多-token-预测)。RL 省略此项。 |
| `mtp` | `None` | 兼容旧训练配方，不能和 `speculative` 同时设置。 |
| `data_loading` | `"streaming"` | 预训练、CPT、SFT 和配套验证默认用 Grain，已有的 `"streaming"` 写法仍有效。RL 必须省略。恢复时保持原输入方式。 |
| `grain_budget_policy` | 绑定训练流前为 `"exact"` | 新训练的所有消息流使用 `full_sample` 和同类有限配额、保留 `strict` 且省略 `steps` 时，省略该字段自动采用 `cumulative`。`exact` 逐步满足预算。新训练采用 `cumulative` 和 `infinite` 时，若支持的打包布局中每组有多行且预算能容纳一个满组，则自动[按整组取数](data.md#为自己的数据选择预算)。符合条件的 `strict` 和 `full_sample` 有限配额训练也按整组取数，保留推导出的总步数。恢复时沿用保存的规则。单个 `no_pack` 流可固定每步记录数。有限配额的 `no_pack` 采用累计预算时，无权重纯文本可保留不足一批的满宽行，消息流须完整分批并使用 `strict` 和 `shuffle=False`。固定步数的 `no_pack` 无图文本或对话流使用 `infinite`，省略混合权重和配额。句子切分、混合 CPT 和有限文本配额的条件见[输入预算](data.md#elastic-grain输入预算)。校准在规划器外单独执行，见[双阶段 Qwen3 SFT](training.md#双阶段-grain-sftcp1)。要求 `exact` 的布局仍保留该限制。 |
| `grain_end_policy` | `"strict"` | `strict` 在 `exact` 下要求严格对齐，在有限配额的 `cumulative` 下完成计划内全部记录。`drop_last` 丢弃不足的尾批。固定步数的[多流按比例混合](data.md#混合与调度)选 `infinite`，各流独立循环。 |
| `grain_trim_alignment` | `None` | 仅 Mini SFT。把 DP 最长行向上对齐后裁掉公共右侧填充。取 128 的倍数，需整除 `seq_len` 且能被 `loss_num_chunks` 整除。要求本地批量为一、AdamW、分块交叉熵与块因果 Flex。形状变化可能影响舍入。 |
| `grain_max_bytes` | `None` | 每个窗口的原始输入上限。`None` 或零自动选择纯文本 1 GiB、多模态 32 GiB。窗口并发增加仍可能提高内存占用。 |
| `grain_max_pixels` | `None` | 每个窗口解码像素上限。`None` 或零自动选择纯文本 64 Mi 像素、含媒体 1 Gi 像素。 |
| `grain_device_memory_budget` | `268435456` | 每个 rank 设备输入张量（含视觉图块）预算 256 MiB。模型与激活显存另计。 |
| `val_streams` | `None` | 与训练相同的 `StreamConfig` 验证流。 |
| `eval_freq` | `500` | 验证间隔（optimizer steps）。 |
| `eval_steps` | `-1` | 每次验证运行的步数。`-1` 表示不限步数，指定 `val_streams` 时须填写正整数。验证间隔由 `eval_freq` 控制。 |
| `tokenizer_path` | `None` | tokenizer 路径，通常与模型资产目录一致。 |
| `prefetch_depth` | `2` | 限制每个供数 rank 在单步内同时处理的窗口数，取值 1–64。跨步预取独立处理。规划窗口大小由 Grain 内部决定。 |
| `shuffle` | `False` | 在打包前打乱各流内部的记录顺序。 |
| `shuffle_seed` | `9176` | `"row"` 模式下即使 `shuffle=False` 也控制选流顺序，与模型的 `seed` 分开。 |
| `logging.save_weights` | `True` | 只保留日志时设为 `False`，跳过所有检查点写入，包括末步。此时须关闭 `last_save_model_only` 和 `last_save_in_hf`。 |
| `logging.checkpoint` | `None` | 可用 `CheckpointSchedule` 指定 `enabled`、`interval`、`save_first`、`save_last` 和 `keep_latest_k`。同一选项只需设置一次，与兼容字段冲突时会报错。 |
| `ckpt_subdir` | `"checkpoints"` | 运行输出下的检查点目录。新阶段请使用空目标目录。 |
| `grain_checkpoint_hash_workers` | `4` | 用 1–8 个线程校验 Grain 分片，线程数不超过分片数。共享存储上其他任务读取受阻时可调低，仍会校验所有分片。 |
| `initial_load_path` | `None` | 从 HF 目录、DCP 根目录或指定步目录初始化，优先于训练器的 HF 参数。目标目录已有的完整训练步优先于初始化设置，新阶段请使用空目标目录。 |
| `initial_load_in_hf` | `False` | 显式指定 HF safetensors 目录时设为 `True`，使用 DCP 时保持关闭。 |
| `initial_load_model_only` | `None` | HF 默认仅加载权重，常规训练 DCP 默认恢复完整状态。加载 LoRA 基础权重，或在支持的跨阶段迁移中重新初始化优化器、学习率调度器和数据游标时，设为 `True`。 |
| `ckpt_interval` | `500` | 按优化器更新次数计算的检查点保存间隔。[RL](rl.md#检查点和权重校验开销) 的空批次不计入间隔。 |
| `keep_latest_k` | `3` | 保留最近 k 个 checkpoint；`0` 全保留，不支持 `1`。 |
| `resume_from` | `None` | Grain 选择源目录最新完成的一步。即使指定 `step-N`，也会在其父目录中查找。目标目录若有完整检查点，须与源检查点相同或由它续训得到，并优先用于恢复。 |
| `exclude_from_loading` | `[]` | Grain 必须留空。支持排除加载项的路径可跳过 `optimizer`、`lr_scheduler`、`dataloader` 或 `train_state`。跳过 `optimizer` 时须同时跳过 `lr_scheduler`。仍需满足[完整 DCP 恢复条件](training-settings.md#完整-dcp-恢复条件)。 |
| `async_checkpoint` | `"disabled"` | Grain 要求同步保存。 |
| `last_save_model_only` | `False` | 关闭 HF 导出时，末步只把模型权重写入 `<ckpt_subdir>/exports/step-N`。自动续训仍选最近的完整断点。 |
| `last_save_in_hf` | `False` | Grain 同时开启两个末步保存选项后，末步仅导出 HF safetensors，跳过末步训练检查点。 |
| `export_dtype` | `"float32"` | 纯权重 DCP 和 HF 导出可用 `float16`、`bfloat16` 或 `float32`。 |
| `enable_first_step_checkpoint` | `False` | step 1 保存一次，提前验证 checkpoint 存储。 |

**Grain 短训只在结束时导出一次。** 使用全新的本地 `dump_folder`、原始 HF 资产、
固定训练组和 `pp=1`。设置 `logging.save_weights=True`、
`logging.checkpoint.save_first=False`、`logging.checkpoint.save_last=True`，
将保存间隔设得比总步数长，并打开上表两个末步保存选项。
Grain 确认游标已完成后发布 `export/hf`。启用独立草稿时同步发布 `export/draft`。
导出物不含优化器和数据游标。长训需要精确续训时，请保留周期性完整检查点。

用这对权重启动下一阶段时，将 `export/hf` 作为初始 HF 模型。
保留原始草稿资产，将 `speculative.warm_start_path` 设为 `export/draft` 的绝对路径，
将 `speculative.warm_start_manifest_sha256` 设为可信的清单摘要。Grain 先核对主模型快照，
再从第零步加载独立的 FP32 草稿权重。从完整检查点恢复时沿用已提交状态，跳过这次导入。

### 日志

`TrainConfig.logging` 通过 `LoggingConfig` 统一管理预训练、CPT、SFT 和 RL 监控。`Schedule` 汇总生效的 `metrics`、`diagnostics`、`profiling`、`rl`、`tensorboard`、`wandb`、`trackio` 和 `checkpoint` 设置。`due(step, final=False)` 使用从 1 开始的优化器更新编号。`RLConfig.schedule` 单独决定采样、训练和权重发布的顺序。

`LoggingConfig(enabled=False)` 关闭可选监控，保留检查点和必要运行记录。默认值、单项开关、归档路径和恢复方法见[训练系统设置](training-settings.md)。

**分别设置采集周期。** 给上面的微调示例增加诊断时，在构造 `TrainConfig`
之前替换原来的 `logging = LoggingConfig(...)` 代码块，保留之前的导入并补充下列类型。

```python
from titaninfra.config import MoEHealthConfig, PeriodicDiagnosticsConfig

logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),  # Report training scalars every 10 updates.
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,  # Default interval for enabled probes.
        moe_health=MoEHealthConfig(
            enabled=True,
            ep_reduce_interval=200,  # Reduce expert counts less often than local sampling.
        ),
    ),
    checkpoint=CheckpointSchedule(
        interval=500,  # Checkpoint writes follow their own schedule.
        keep_latest_k=3,
        save_last=True,
    ),
)
```

第 50 步采集本地路由统计，第 200 步还会请求 EP 归约。第 500 步首次按周期保存。
想减少通信可延长归约周期，设为零则只看本地数据。按计划采集 MoE、奇异值和
权重范数指标要求 `pp=1`。每个周期只设置一次，避免再用旧字段重复配置。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `deterministic_training` | `False` | 必须指定 `seed`。Grain 用每个训练进程实际生效的 Torch 种子初始化 Python 随机数生成器，并用低 32 位初始化 NumPy。完整恢复时沿用检查点保存的随机状态。比较回放结果时请保持设备布局、数据顺序和内核选择一致。 |
| `seed` | `None` | 可选全局训练随机种子。 |
| `log_interval` | `10` | 指标/日志间隔。 |
| `logging.metrics.stream_loss` | `None` | [按数据流比较训练和验证的主交叉熵](training-settings.md#比较各数据流的损失)。 |
| `dump_folder` | `./outputs` | 输出根目录。 |
| `task_name` | `None` | 输出和 checkpoint 目录的可选后缀。 |
| `comm_init_timeout_seconds` | `3600` | 进程组初始化超时。 |
| `comm_train_timeout_seconds` | `3600` | 训练集合通信超时。 |
| `enable_wandb` | `False` | 启用 Weights & Biases。 |
| `wandb_project`, `wandb_entity`, `wandb_run_name`, `wandb_run_id` | `None` | WandB 项目、团队、显示名和恢复 ID。 |
| `wandb_tags`, `wandb_notes` | `None` | 可选逗号分隔标签和备注。 |
| `wandb_mode` | `"offline"` | `offline`、`dryrun` 或 `online`。 |

## ProfilingConfig

在 `TrainConfig.logging` 中按用途设置监控。以下两个示例独立使用，分别用于 Grain 训练和 RL。将选定的对象传给 `TrainConfig` 的 `logging` 参数。

```python
from titaninfra.config import (
    BlockMetricsConfig, LoggingConfig, PeriodicDiagnosticsConfig,
    ProfilingConfig, ResourceMonitorConfig, RLDiagnosticsConfig,
)

grain_logging = LoggingConfig(
    diagnostics=PeriodicDiagnosticsConfig(
        resources=ResourceMonitorConfig(enabled=True),
        block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
    ),
    profiling=ProfilingConfig(kineto=True, profile_freq=100),
)
rl_logging = LoggingConfig(
    rl=RLDiagnosticsConfig(block_metrics=True, rollout_parquet=True),
)
```

- **资源占用**由 `logging.diagnostics.resources` 控制，默认关闭。启用后每 5 秒采样一次。`training_memory` 和 `vllm_scrape` 都要求先开启采样。RL 的 GPU 分配由 `RLConfig.resources` 控制。
- **Grain 分块指标**可启用损失或 token 计数，至少选择一项。支持范围见[分块指标](training.md#grain-分块指标)。
- **RL 记录**由 `logging.rl` 控制。`block_metrics` 是布尔值。`record_rollouts`、`rollout_parquet`、`logprob_ulp`、`record_gae_evidence` 等选项可能增加同步和写盘成本，详见 [RL 诊断边界](rl.md#诊断边界)。
- **Lance 轨迹**。在 `logging.rl` 中设置 `rollout_lance=True`，可独立保存带图像和训练掩码的本地轨迹。默认 `rollout_lance=False`。`rollout_lance_queue_size=8` 限制待写入的采样轮数。开启专家回放（R3）时不能启用 Lance。详见 [RL 记录与交付检查](rl-settings.md#rldiagnosticsconfig)。
- **训推一致性**可用 `train.logging.rl.logprob_ulp=True` 观测。在同一策略版本下[跨卡汇总有效动作](rl.md#训练与采样精度)。仅观测时保持 `parity.mode="off"`，需要时再启用[优化器更新前的一致性检查](rl.md#优化器更新前的一致性检查)。
- **DSpark 逐请求指标**由 `train.logging.rl.spec_decode_metrics` 控制，默认 `False`。保持日志开启，选择 [DSpark 模式](rl-settings.md#选择推理时使用的草稿)，并启用 JSONL 或 Parquet 轨迹导出。
- **性能分析**由 `logging.profiling` 控制。普通训练的 Kineto 和 Nsight Systems 要分开采集。`profile_freq` 至少覆盖预热和采集的更新次数之和。关闭 `logging.enabled` 也会停用启动器请求的采集。生产训练请保持默认关闭。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `kineto` | `False` | 用 torch.profiler 记录执行轨迹。 |
| `profile_freq` | `100` | trace cycle 频率。 |
| `profile_active` | `2` | 每 cycle 活跃采集步数。 |
| `profile_warmup` | `3` | 正式采集前 warmup 步数。 |
| `profile_skip_first` | `5` | 首轮前跳过的步数。 |
| `profile_export_dir` | `"profile_traces"` | 兜底 trace 输出目录；受管理的训练运行会统一写入 run 的 `profiles/traces` 目录。 |
| `memory_snapshot` | `False` | OOM 诊断时启用 memory snapshot。 |
| `profile_with_stack` | `False` | 记录 Python 调用栈，开销较大。 |
| `profile_with_flops` | `True` | 采集 FLOPs 估算用于 MFU 分析。 |
| `nsys_range` | `None` | Grain 的采集区间，例如 `"20:24"` 包含第 20 至 24 次更新。使用从 1 开始的绝对步数，恢复后继续计数。 |
| `nsys_moe` | `False` | 在 Grain 的 Nsight Systems 采集窗口中增加 MoE 标记。 |

## StreamConfig

### 数据源与 tokenization

| 字段 | 默认值 | 含义 |
|---|---|---|
| `local` | 必填 | 填写文件系统路径。使用 `remote` 时，指向独立的可写缓存目录。 |
| `remote` | `None` | Parquet 或 Lance 数据源，路径不得含凭据、查询参数、片段或 `..`。JSONL 只填 `local`。 |
| `split` | `None` | 数据源目录下的单个子目录名，不含路径分隔符。 |
| `cache_limit` | `None` | 仅适用于 `remote`。传入表示正整数字节数的字符串，或 `"1 GiB"` 等容量。每条远程流默认 1 GiB，不含输出目录中的元数据。 |
| `tokenizer_name` | `None` | Kimi-VL 使用 `kimi_vl`，从 `TrainConfig.tokenizer_path` 加载分词器资产。 |
| `data_type` | `"text"` | `text` 或 `messages`。 |
| `text_key` | `"text"` | `text` 模式读取的原始文本字段。 |
| `messages_key` | `"messages"` | `messages` 模式读取的原始对话字段。 |
| `family` | `None` | Kimi 消息流使用 `kimi_vl`。Grain 从模型解析编码器家族。 |
| `image_budget` | `None` | Inkling 2 Mini 和 Kimi-VL 的 `messages` 流可与 `resolution_policy` 一起设置。使用 `full_sample` 或受支持的有限配额 `no_pack` 训练流。保持 `validate_template_alignment=False`。 |
| `resolution_policy` | `None` | 默认采用 `FULL_SAMPLE` 打包。多模态数据使用 Parquet 或 Lance 二进制媒体列（`images` 或 `media.media_bytes`）。原始 JSONL 仅支持纯文本。训练中使用 `NO_PACK` 的限制见下文。 |
| `add_bos_eos` | `True` | 仅文本流插入 BOS/EOS；消息流不要显式设为 `True`。 |
| `validate_template_alignment` | `False` | 诊断用：将前若干样本与 HF tokenize 结果比较。 |

文本流和消息流共享转换、调度、packing 与恢复机制。Message tokenization
使用原生 family encoder，不回退到 Jinja 训练渲染。文档边界来自
`positions == 0`，不是 BOS/EOS。

Grain 在共享的主机内存预算内自动[复用已编码记录](data.md#已编码记录的缓存)，
无需为数据流指定缓存策略。`cache_limit` 仅限制远程文件占用的本地磁盘空间。

### Packing、混合与 history

| 字段 | 默认值 | 含义 |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | 文本默认 `HARD_TRUNCATE`，选择 `SENTENCE_BOUNDARY` 前请核对读取器是否支持。消息可用 `FULL_SAMPLE`（默认）或 `NO_PACK`。带图的 `NO_PACK` 仅支持[单条有限配额训练流](data.md#为自己的数据选择预算)，使用 `choose` 或 `repeat`、`cumulative`、`strict`、`shuffle=False` 和 PP=1。将 `global_batch_size` 设为 `DP × local_batch_size` 的正整数倍，倍数即每次更新中每个 rank 累积的微批数。图像验证必须使用 `FULL_SAMPLE`。 |
| `sentence_end_tokens` | `[]` | 仅用于文本流的 `SENTENCE_BOUNDARY` 模式。该模式至少要有一个结束符，每项均不能为空字符串。 |
| `proportion` | `None` | 相对权重取 `[0, 1]`，计量单位由 [`train.mix_unit`](data.md#混合与调度) 指定。须显式设置 `steps`，至少有一条流的权重大于零。 |
| `repeat` | `None` | 正数，省略 `steps`。Grain 在打包前逐流选取 `ceil(有效记录数 × repeat)` 条次。 |
| `choose` | `None` | 正整数。Grain 逐流不放回地选取指定数量的有效记录，不足时报错。省略 `steps`。 |
| `stream_id` | `None` | 组内唯一；显式指定时须匹配数据包 ID。 |
| `message_mask` | `None` | 消息流启用手动监督，省略 `thinking_scale` 和显式 `sft_mask_mode="auto"`。 |
| `sft_mask_mode` | `"auto"` | 默认对 assistant 目标做二值监督，保留显式零权重。`manual` 沿用消息权重。 |
| `thinking_scale` | `None` | 流级思考内容损失缩放系数，取 `[0, 1]`，覆盖样本级设置。 |
| `thinking_mode` | `None` | 流级 `on`/`off`，覆盖 thinking 分支。 |
| `max_turns` | `None` | 保留系统消息和最近 N 次用户提问，每轮包含相关工具调用、观察和回答。`user_query=False` 不开启新一轮。 |
| `history_policy` | `None` | 用 `keep_last_n` 配合逐类 `keep` 或 `drop`。编码器支持整段摘要时可改用 `insert_summary=True`。 |

同一训练中的所有流须使用相同混合模式。每条流的 `proportion`、`repeat`
和 `choose` 最多填写一项。文本流中的消息专用设置应保留默认值，
包括 `messages_key`、`sft_mask_mode`、`thinking_scale`、`max_turns` 和 `history_policy`。

使用 `insert_summary=True` 时，提供 `HistorySummaryBlock`，省略 `keep_last_n` 和
`per_type`。其他历史策略要求 `keep_last_n ≥ 1` 和非空的 `per_type` 映射。
当前轮的内容保持不变。

如需沿用编码器的默认行为，直接省略 `history_policy`。传入空字典会报错。
按窗口保留历史时，完整导出会包含 `insert_summary=False`。改用已有摘要时，
完整导出会包含 `keep_last_n=None` 和 `per_type={}`。
参见[历史策略示例与编码器限制](message-system.md#6-history-policy)和
[RecordV1 导入导出](api.md#grain-cli-and-recordv1-api)。

### 嵌套数据流选项

- `MessageMaskConfig.history_scope` 默认 `all_assistant`，可缩小到 `last_user_turn` 或 `last_assistant`。`type_overrides` 默认 `{}`，按块类型设置非负倍率。外部图像、工具结果与摘要权重必须为零。`supervise_only` 默认 `None`，非空白名单从 `action`、`text`、`thinking` 和 `tool_use` 中选取。白名单与 action 权重覆盖仅支持 Inkling 或 Qwen3 消息。Kimi 训练保持二值掩码。
- 例如，`history_policy={"keep_last_n": 1, "per_type": {"thinking": {"action": "drop"}}}` 会删除更早轮次的推理块，未列出的块类型默认保留。配置层接受 `summarize`，也允许省略 `summary_template`，填写时不能只含空白字符。当前内置编码器均不支持逐块摘要。要插入事先提供的摘要，可在 DeepSeek V4 或 Kimi-VL 上设置 `insert_summary=True`。
- `ResolutionPolicy.min_pixels` 与 `max_pixels` 默认分别为 65,536 和 16,777,216。下限应为正且不超过上限。[Kimi-VL 图像流](data.md#kimi-vl-图像预处理)使用这组默认值时采用 Kimi-VL 的图像块网格，显式填写相同数值也一样。改动任一数值则沿用原来的按面积缩放规则。Mini 采用补齐的 40 像素网格。
- 为 `kimi_vl` 或 `kimi_vl_thinking_2506` 启用 `image_budget` 时，填写 `ImageBudgetConfig` 的四项限制，使用 `sft_mask_mode="manual"` 和 `ResolutionPolicy()`。自定义像素限制会切换到非原生网格，不能与 `image_budget` 同用。Kimi 纯文本教程省略两项图像设置。
- Mini 的 `Inkling2ImageBudgetConfig` 默认使用 `min_side=40`、`max_side=4096`、`max_tokens_per_image=1024` 和 `max_tokens_total=2048`。边长需满足 `40 ≤ min_side ≤ max_side ≤ 4096` 像素。两项 token 上限都要能容纳最小网格。
