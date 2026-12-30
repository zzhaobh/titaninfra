# DeepSeek V4

TitanInfra merges the model implementation from TorchTitan revision
`429b33b9fac14323c097771dfaa0ab11d246e1b7` with the local mHC blocks and
legacy checkpoints. Use `titaninfra.models.deepseek_v4.model_registry` for
`Flash`, `Pro`, `deepseek_v4_flash`, `deepseek_v4_pro` and
`torchtitan_debugmodel`. The original TitanInfra `debugmodel` and `16B`
retain their dense prefixes. The TorchTitan API `build_model_config`
preserves its four-layer `debugmodel`.

The V4 storage reader checks original DeepSeek tensor names, block sizes
and scale types before handing DCP logical weights. It uses the pinned
PyTorch MXFP4 and block FP8 decoders on bounded slices. The target model
still needs its own storage. HF export writes unquantized tensors. The
metadata tests use complete shard headers, while load tests use synthetic
small shards and do not establish full-checkpoint runtime compatibility.

## Upstream reference

The commands and validation history below describe the pinned TorchTitan
repository. TitanInfra validation is tracked separately.

This folder contains the TorchTitan implementation of DeepSeek V4.

The model entry point is `torchtitan.models.deepseek_v4.build_model_config`. Debug
training configurations used by CI live in
`torchtitan_recipes.tests.models.deepseek_v4`:

- `deepseek_v4_debugmodel`
- `deepseek_v4_mtp_debugmodel`

The `deepseek_v4_flash` and `deepseek_v4_pro` architecture flavors remain
available through `build_model_config`; no unverified full training recipes are
shipped for them.

## Components

- `model.py`: decoder model and transformer block definitions.
- `attention.py`: DeepSeek V4 sparse attention variants, including sliding
  window attention, heavily compressed attention, and compressed sparse
  attention.
- `compressor.py`: KV compression and sparse-index selection helpers.
- `mhc.py`: multi-token/head-coupled branch mixing modules.
- `moe.py`: DeepSeek V4 MoE router and expert wrapper.
- `sharding.py`: declarative sharding config for TP, SP, EP, FSDP, DTensor, and
  `spmd_types`.
- `state_dict_adapter.py`: checkpoint key mapping for DeepSeek V4.

## Smoke Test

Run the DistMuon + AdamW debug model on 4 GPUs with FSDP4 and EP4:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 CONFIG=deepseek_v4_debugmodel_fsdp4_ep4 \
  ./run_train.sh
```

## Status

The AdamW debug model has been smoke-tested with 4 GPUs using FSDP2, TP2, EP2,
and the `spmd_types` backend. CI trains it on 8 GPUs with FSDP2, TP2, EP2, and
Interleaved1F1B PP2. Pipeline parallelism requires a real process group and
does not support MTP layers. The optional MTP path is available through
`deepseek_v4_mtp_debugmodel`. Checkpoint compatibility and larger-scale
convergence validation should be completed before adding production recipes.
