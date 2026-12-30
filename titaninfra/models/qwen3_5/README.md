# Qwen3.5: Multimodal Model with Hybrid Attention

## Architecture

Qwen3.5 combines:

- **Hybrid decoder:** GatedDeltaNet linear-attention layers interleaved with full-attention layers, output gating, and partial RoPE.
- **Vision encoder:** a Vision Transformer with 2D RoPE and bilinear-interpolated learned position embeddings.
- **Patch merger:** groups `merge_size²` spatial patches into one vision token.
- **MRoPE:** combines temporal, height, and width position IDs in decoder layers.
- **MoE variants:** routed experts plus a shared expert with sigmoid gating.

Text and vision features use a flat packed token stream. Vision features are
scattered into media-placeholder positions after projection. Message streams
use the native Qwen3.5 family encoder rather than a Jinja training fallback.

## Vision Scatter

- `tok_embeddings` produces text token embeddings of shape `B×S`.
- `vision_encoder` produces visual token embeddings of shape `N×L`.
- Valid visual tokens (excluding padding) are scattered into the placeholder positions in the text sequence, as illustrated below (credit: [@lkhphuc](https://github.com/lkhphuc)).

<img width="1398" height="840" alt="VLM Architecture" src="https://github.com/user-attachments/assets/63fcbbc1-c587-4a63-8246-411cb72f5789" />

Note: the diagram shows each patch mapping to one vision token. In practice, the Patch Merger groups `merge_size²` patches into one token (e.g., `merge_size=2` → 4 patches per token), reducing the vision sequence length by `merge_size²`.

## Model names and image dependencies

The historical TitanInfra name, such as `qwen3_5/4B`, selects the vision
tower, reference GDN kernel and Flex vision masks. It preserves the native
head layout of existing checkpoints. Use `4B-text` or `4B_mm` to select the
pinned text or multimodal structure explicitly. The latter uses the native
GDN kernel and deterministic variable-length vision attention.
`REGISTRY_FLAVORS` maps these names to the factories in `flavors.py`,
where a bare name follows TorchTitan and selects the text structure.

Install the packages in [requirements.txt](requirements.txt) for image
and video processing. Only the optional image-reference renderer imports
the renderer package. The training message encoder is unchanged.

## Model variants

### Dense

| Variant | LLM dim | Layers | Heads | KV heads | Head dim | ViT dim | ViT layers |
|---|---:|---:|---:|---:|---:|---:|---:|
| debugmodel | 256 | 8 | 4 | 2 | 64 | 256 | 4 |
| 0.8B | 1024 | 24 | 8 | 2 | 256 | 768 | 12 |
| 2B | 2048 | 24 | 8 | 2 | 256 | 1024 | 24 |
| 4B | 2560 | 32 | 16 | 4 | 256 | 1024 | 24 |
| 9B | 4096 | 32 | 16 | 4 | 256 | 1152 | 27 |
| 27B | 5120 | 64 | 24 | 4 | 256 | 1152 | 27 |

### MoE

| Variant | LLM dim | Layers | Experts | Top-k | Shared expert |
|---|---:|---:|---:|---:|---|
| debugmodel_moe | 256 | 4 | 8 | 2 | Yes |
| 35B-A3B | 2048 | 40 | 256 | 8 | Yes |
| 122B-A10B | 3072 | 48 | 256 | 8 | Yes |
| 397B-A17B | 4096 | 60 | 512 | 10 | Yes |

## Supported Parallelisms

The pinned TorchTitan source declares the following layouts. Its reported
numerical results refer to its own training recipes and tests.

| Feature | Notes |
|---------|-------|
| FSDP / HSDP | Decoder sharded per-layer; vision encoder sharded as a single unit (one AllGather) |
| Tensor Parallelism (TP) | With Sequence Parallel; head-sharded TP on GatedDeltaNet projections |
| Expert Parallelism (EP) | For MoE variants |
| Pipeline Parallel (PP) | Vision encoder assigned to first stage; 1F1B and Interleaved1F1B schedules |
| Context Parallelism (CP) | Attention Gym native CP for GatedDeltaNet; full attention supports K/V all-gather with contiguous, head-tail, or PTRR partitions and Ulysses with contiguous partitions. See `UlyssesInnerAttention` for the Ulysses head count rules. |
| Sample Packing | Opt-in via `MMSamplePackingConfig` |

## Numerical Parity

End-to-end KL divergence against HuggingFace Transformers (4B, multimodal inputs): **~3e-7** average, with **100% top-1 and top-5 match**.

Parallelism correctness: bit-identical logits (max diff `0.0`) across no-parallel, FSDP, FSDP+EP, and FSDP+EP+TP configs.

Test scripts:
- `scripts/checkpoint_conversion/numerical_tests_qwen3_5.py` — HF vs TT comparison
- `scripts/checkpoint_conversion/numerical_tests_qwen3_5_shard.py` — parallelism correctness

## TODO

- Add video dataset training configs

## Current TitanInfra training scope

- FSDP/HSDP sharding for decoder layers and the vision encoder.
- Tensor/Sequence Parallel declarations for supported projections.
- Expert Parallel declarations for MoE variants.
- Grain text/message streams with document-aware packing and multimodal collation.

Pipeline Parallelism is outside the current supported public scope. Video data
pipelines and CP+VLM combinations are not presented as verified features.

## Usage

Select a registered flavor and specify precision, attention and activation checkpointing.

```python
from titaninfra.config import ModelConfig

model = ModelConfig(
    name="qwen3_5/debugmodel",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="selective",
    compile=False,
)
```

Use the repository-level [API reference](../../../docs/en/api.md) and
[training guide](../../../docs/en/training.md) for complete configuration and
recipes. For structural and CPU-feasible validation, run the retained tests under
`tests/models/qwen3_5/`.
