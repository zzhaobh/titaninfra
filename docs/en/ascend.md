# Deployment on the Ascend NPU platform (experimental)

> This page reproduces a separate historical Ascend smoke environment. Its engine and patch apply only to that run. The current [TorchTitan v0.5.0 training baseline](../../README.md#elastic-grain) has not been validated here.

Run two steps of BF16 pretraining with FSDP on two Ascend NPUs on a single Linux x86_64 host.
The [example](../assets/ascend/smoke.py) initializes `kimi_k2_7/debugmodel` with
36,651,776 random parameters and generates a tokenizer and 64 text records locally.
It requires no model downloads and reads a local JSONL stream through Grain. A clean installation, full Kimi-VL-A3B, image inputs, multi-node
training and performance remain unverified.

**Check the versions first.** The tested combination needs both source patches below.
The [TorchTitan-NPU installation guide](https://github.com/cann-framework/torchtitan-npu/blob/2d82a1d7e5aca82f7b1bedbf835f685e3913bc7a/docs/user-guides/installation.md)
targets TorchTitan v0.4.0. Installing its full dependency set would replace the
TorchTitan revision used by TitanInfra.

| Component | Tested environment |
|---|---|
| Hardware and runtime | 2 Ascend NPUs, CANN 9.0.0, Python 3.12 |
| Python packages | torch 2.15.0+cpu, torch-npu 2.15.0rc1, torchvision 0.29.2+cpu |
| TorchTitan | `3f967b10` with the [HCCL metrics patch](../assets/ascend/torchtitan.patch) |
| TorchTitan-NPU | `2d82a1d7` with the [compatibility patch](../assets/ascend/torchtitan-npu.patch) |

The smoke test sets `data_loading="streaming"` and `num_workers=0`. Grain reads `data.jsonl` in the training process with the local 2048-token WordLevel tokenizer. Only this two-rank Kimi debug layout accepts the RoPE override. CPU/Gloo tests cover two input updates and TorchTitan configuration; NPU execution and checkpoint creation with Grain still need hardware validation.

For text-only FULL checkpoints, a model-declared, fully frozen `vision_encoder` stays in model state and must be excluded from optimizer groups. For Grain text-only AdamW with PP=TP=CP=EP=1, `freeze_params=["vision_encoder"]` freezes the declared module before optimizer construction. CPU tests cover this optimizer boundary.

## 1. Prepare an isolated environment

Start on a host with the driver and CANN installed. Load CANN using the path
for your installation, for example `source /usr/local/Ascend/ascend-toolkit/set_env.sh`.
Run the commands in one Bash session from a TitanInfra checkout that includes
the [NPU configuration fields](config.md). Verify that both devices are idle.
Use a job with its own `/dev/shm` because local rank 0 cleans up shared memory
files matching Streaming's naming scheme at startup.

Save the printed directory name. It holds the virtual environment, dependency
sources and checkpoints.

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

## 2. Pin the sources and apply the patches

These commands modify only the downloaded copies. The first patch uses FP32
for the FLOP counter reduction on NPU. The second adapts the plugin to the
attention-gym, graph, MoE and logging APIs in these revisions.
Apply the patches only to the commits listed above.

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

## 3. Check the runtime

Replace `0,1` with your two allocated device IDs. Check the device name and
both module paths to confirm that Python found the patched sources. The
`+cpu` suffix identifies the base PyTorch wheel. The `torch_npu` package
registers the NPU backend. In a new shell, load CANN, restore `TI_ROOT` and
`ASCEND_WORK`, and return to the checkout root before repeating this section.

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

## 4. Run two pretraining steps

The [recipe](../assets/ascend/smoke.py) loads the plugin with `use_torchtitan_npu=True`
and selects `torchtitan_npu.override.common.rope.workaround` explicitly in
`torchtitan_overrides`. It uses `attn_backend="flex"`, eager execution, AdamW
with the `for-loop` implementation and a sequence length of 64. Prepare the
data once so both ranks read the same directory.

```bash
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
SMOKE="$TI_ROOT/docs/assets/ascend/smoke.py"
export RUN_DIR="$(mktemp -d "$ASCEND_WORK/run-XXXXXX")"
echo "$RUN_DIR"
python "$SMOKE" --prepare
python -m torch.distributed.run --standalone --nproc-per-node=2 "$SMOKE"
test -s "$RUN_DIR/out_kimi-smoke/checkpoints/step-2/.metadata" && echo "Checkpoint OK"
```

Look for six RoPE matches, finite loss and grad_norm on both steps,
`TrainResult` with `steps=2` and `Checkpoint OK`. The last command checks
only the metadata file. Checkpoint resume remains untested. Create a fresh
`RUN_DIR` for each run.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Errors involving `TensorBoardLogger.Config`, `cuda_graph`, `_packed_gather_attn` or MoE sharding | Check the paths from step 3, the source revisions and the plugin patch. Look for packages from other environments. |
| `HCCL allreduce: Unsupported data type at::kDouble` | If the traceback points to `mean_num_flops`, verify the TorchTitan metrics patch. |
| `DT_COMPLEX64` indexing failure | Check the RoPE path in the recipe and the match count in the logs. The plugin alone does not select this override. |
| `no scheduling registered for device npu` | Set `TORCH_COMPILE_DISABLE=1` before launch and keep `compile=False` in the model config. |
| Missing `loss` mesh | Kimi QK Clip needs this process group. Launch two processes with FSDP sharding enabled. |
