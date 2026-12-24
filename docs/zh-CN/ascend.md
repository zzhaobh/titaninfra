# 昇腾 NPU 平台部署指南（实验性）

> 这是独立的 Ascend 历史验证环境，所用引擎和补丁只用于复现该次测试。当前通用训练基线为 [TorchTitan v0.5.0](../../README.zh-CN.md#elastic-grain)，尚未在这里验证。

本指南使用一台 Linux x86_64 主机上的两张昇腾 NPU 卡，以 BF16 和 FSDP 训练
`kimi_k2_7/debugmodel` 两步。[示例](../assets/ascend/smoke.py)在本地生成分词器和
64 条合成文本，用随机初始化的 36,651,776 个参数进行训练，无需下载模型权重。
数据侧通过 Grain 直接读取本地 JSONL。尚未从空环境完整复装，也未验证完整 Kimi-VL-A3B、图像输入、跨机训练或性能。

**先确认版本。** 本次验证使用以下组合。两个上游源码补丁都需要应用。
TorchTitan-NPU 的[官方安装指南](https://github.com/cann-framework/torchtitan-npu/blob/2d82a1d7e5aca82f7b1bedbf835f685e3913bc7a/docs/user-guides/installation.md)
面向 TorchTitan v0.4.0。直接安装其整套依赖会替换 TitanInfra 使用的 TorchTitan 版本。

| 组件 | 双卡验证环境 |
|---|---|
| 硬件与运行时 | 2 张昇腾 NPU 卡，CANN 9.0.0，Python 3.12 |
| Python 包 | torch 2.15.0+cpu，torch-npu 2.15.0rc1，torchvision 0.29.2+cpu |
| TorchTitan | `3f967b10` 加 [HCCL 指标归约补丁](../assets/ascend/torchtitan.patch) |
| TorchTitan-NPU | `2d82a1d7` 加 [接口兼容补丁](../assets/ascend/torchtitan-npu.patch) |

冒烟测试设置 `data_loading="streaming"` 和 `num_workers=0`。Grain 在训练进程内读取 `data.jsonl`，使用本地 2048 词的 WordLevel 分词器。仅此双卡 Kimi 调试布局允许该 RoPE override。CPU/Gloo 已验证两步输入提交和 TorchTitan 配置构造，Grain 的 NPU 训练与断点生成仍待硬件验收。

纯文本 FULL 断点保留模型声明且已整体冻结的 `vision_encoder` 权重，优化器参数组必须排除这些参数。Grain 纯文本 AdamW 在 PP=TP=CP=EP=1 时可用 `freeze_params=["vision_encoder"]` 在构造优化器前冻结已声明的模块。CPU 测试覆盖此优化器接点。

## 1. 准备隔离环境

在已安装驱动和 CANN 的主机上，按本机安装路径加载 CANN 环境，
例如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。
从含有[新配置字段](config.md)的 TitanInfra 仓库根目录开始，在同一 Bash 会话执行以下命令。
确认两张卡空闲，并使用独立的作业环境，避免与其他 Streaming 任务共享 `/dev/shm`。
启动时本地 rank 0 会清理其中符合 Streaming 命名规则的共享内存文件。
记录打印的工作目录，虚拟环境、依赖源码和检查点都将写入该目录。

```bash
set -e -o pipefail
npu-smi info
export TI_ROOT="$PWD"
export ASCEND_WORK="$(mktemp -d)"
echo "$ASCEND_WORK"
python3.12 -m venv "$ASCEND_WORK/venv"
source "$ASCEND_WORK/venv/bin/activate"

python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu torchvision==0.29.2+cpu
python -m pip install --no-deps --index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ \
    torch-npu==2.15.0rc1
python -m pip install -r requirements.txt 'torch==2.15.0+cpu' 'numpy<2.5' \
    'pyarrow<26' 'datasets>=5.2.0' grain==0.2.18 spmd-types==0.3.1 \
    renderers==0.1.12 httpx==0.28.1 tensorboard wandb safetensors einops \
    xxhash zstandard zstd lz4 brotli python-snappy boto3 paramiko catalogue \
    matplotlib google-cloud-storage azure-storage-file-datalake azure-identity oci \
    tiktoken==0.14.0 cryptography==50.0.2 tyro==1.0.17 torchao==0.17.0 ninja pybind11 setuptools
```

## 2. 固定源码并应用补丁

以下命令只修改工作目录下的源码副本。第一个补丁将 FLOPs 计数器在 NPU 上的归约改为 FP32。
第二个补丁处理 attention-gym、图接口、MoE 和日志接口的版本差异。两份补丁只针对表中的提交。

```bash
fetch_source() {
    mkdir "$ASCEND_WORK/$3"
    curl -fsSL --retry 2 "https://codeload.github.com/$1/tar.gz/$2" |
        tar xz --strip-components=1 -C "$ASCEND_WORK/$3"
}
fetch_source pytorch/torchtitan 3f967b109edc0c3653fd5a7c82152636a0cb6cdd tt
fetch_source cann-framework/torchtitan-npu 2d82a1d7e5aca82f7b1bedbf835f685e3913bc7a npu
fetch_source meta-pytorch/attention-gym 755691f3fe5da772a6e4023ea08bbb4db8173b49 gym
fetch_source meta-pytorch/remat 6c05e8d8d6895a60dcc02674af0774b28155b5af remat
fetch_source meta-pytorch/torch_checkpointing 5c45dc320441d62feb319ed752cdab982bef843c ckpt

git -C "$ASCEND_WORK/tt" apply "$TI_ROOT/docs/assets/ascend/torchtitan.patch"
git -C "$ASCEND_WORK/npu" apply "$TI_ROOT/docs/assets/ascend/torchtitan-npu.patch"
```

## 3. 验证运行时

将 `0,1` 换成作业分配的两张空闲卡。检查输出中的设备名称和两个模块路径，
确认实际加载了上一步的源码。PyTorch 包名中的 `+cpu` 表示所选基础包，NPU 后端由 `torch_npu` 注册。
重新打开终端后，先加载 CANN，恢复 `TI_ROOT` 和 `ASCEND_WORK`，进入仓库根目录，再从本节开始。

```bash
source "$ASCEND_WORK/venv/bin/activate"
export PYTHONPATH="$TI_ROOT:$ASCEND_WORK/tt:$ASCEND_WORK/npu:$ASCEND_WORK/gym:$ASCEND_WORK/remat:$ASCEND_WORK/ckpt${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
python - <<'PY'
import torch, torch_npu, torchtitan, torchtitan_npu
from titaninfra.config import TrainConfig
assert {"use_torchtitan_npu", "torchtitan_overrides"} <= TrainConfig.model_fields.keys()
assert torch.npu.is_available() and torch.npu.device_count() >= 2
print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
print(torchtitan.__file__, torchtitan_npu.__file__)
PY
```

## 4. 运行两步预训练

在[配方](../assets/ascend/smoke.py)中，`use_torchtitan_npu=True` 加载插件，
`torchtitan_overrides` 显式选择 `torchtitan_npu.override.common.rope.workaround`。
使用 `attn_backend="flex"`、eager 模式和 AdamW 的 `for-loop` 实现，序列长度为 64。
先单进程生成数据，再由两个训练进程读取同一目录。

```bash
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
SMOKE="$TI_ROOT/docs/assets/ascend/smoke.py"
export RUN_DIR="$(mktemp -d "$ASCEND_WORK/run-XXXXXX")"
echo "$RUN_DIR"
python "$SMOKE" --prepare
python -m torch.distributed.run --standalone --nproc-per-node=2 "$SMOKE"
test -s "$RUN_DIR/out_kimi-smoke/checkpoints/step-2/.metadata" && echo "Checkpoint OK"
```

日志应显示 RoPE override 匹配了 6 层，两步的 loss 和 grad_norm 均为有限值，最后打印
`TrainResult`（`steps=2`）和 `Checkpoint OK`。最后一条命令只检查元数据文件，未验证断点续训。
每次重跑请创建新的 `RUN_DIR`。

## 常见问题

| 现象 | 检查项 |
|---|---|
| `TensorBoardLogger.Config`、`cuda_graph`、`_packed_gather_attn` 或 MoE 分片报错 | 核对第 3 步的模块路径、源码提交和插件补丁，排除混用其他环境的包。 |
| `HCCL allreduce: Unsupported data type at::kDouble` | 若栈指向 `mean_num_flops`，检查 TorchTitan 的指标归约补丁。 |
| `DT_COMPLEX64` 索引报错 | 核对配方中的 RoPE 路径和日志中的匹配层数。加载插件不会自动选择该替换。 |
| `no scheduling registered for device npu` | 启动前设置 `TORCH_COMPILE_DISABLE=1`，保持模型 `compile=False`。 |
| 找不到 `loss` mesh | Kimi 的 QK Clip 需要该进程组。确认启动了两个进程，且没有禁用 FSDP 分片。 |
