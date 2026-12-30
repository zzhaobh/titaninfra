"""Real NVIDIA V4 SWA insert and readback, with deterministic synthetic Q and KV.

Tested on one SM90 accelerator with torch 2.16.0+cu132, vLLM 0.35.0 with its CUDA
extension, Transformers 5.25.1 and the wheel's CUDA dependencies (including
nvidia-cutlass-dsl[cu13] 4.8.0 and quack-kernels 0.6.5 for CuTeDSL gather).
This tests the FlashMLA cache format. It does not run attention, a worker,
compressed attention, generation or expert replay.
"""

from importlib import import_module
from importlib.metadata import version

import pytest
import torch

_BLOCK = 256
_PAGES = (3, 1)
_TOKENS = 258
_EPS = 1e-6
_DATA_BYTES = 576  # 448 E4M3 bytes followed by 64 BF16 values
_SCALE_BYTES = 8  # seven UE8M0 groups and one padding byte per token
_PAGE_BYTES = _BLOCK * (_DATA_BYTES + _SCALE_BYTES)
_STRIDE = ((_PAGE_BYTES + _DATA_BYTES - 1) // _DATA_BYTES) * _DATA_BYTES


def _inputs(heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # One extra row has slot -1 and must leave the entire cache unchanged.
    position = torch.arange(_TOKENS + 1, device="cuda", dtype=torch.int64)
    frequencies = 10000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
    angles = position[:, None] * frequencies
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    # Vary the RMS separately by row and head. Different pairs of signs
    # distinguish GPT-J interleaving from a half-split rotation.
    head = torch.arange(heads, device="cuda")
    magnitude = 1 + (position[:, None] + head) % 4
    signs = torch.tensor([1, 1, -1, 1, 1, -1, -1, -1], device="cuda").repeat(64)
    lane = torch.arange(512, device="cuda") % 7
    polarity = 1 - 2 * ((head[:, None] >> lane) & 1)
    q = magnitude.bfloat16().unsqueeze(-1) * (polarity * signs).bfloat16()

    # Each NoPE group has an exactly representable, non-boundary absmax.
    # Non-representable entries within each group exercise E4M3 rounding.
    group = torch.arange(7, device="cuda")
    scales = torch.exp2(((position[:, None] + group) % 7 - 6).float())
    values = ((position[:, None] * 13 + torch.arange(64, device="cuda")) % 251 - 125).float()
    values[:, 0] = 160
    nope = (scales[:, :, None] * values[:, None, :]).flatten(1)
    # Rotate a nonzero even or odd component in each pair. With only one
    # nonzero component the BF16 reference is independent of FMA contraction.
    rope = torch.zeros(len(position), 32, 2, device="cuda")
    rope[:, 0::2, 0] = values[:, :16] / 64
    rope[:, 1::2, 1] = values[:, 16:32] / 64
    return q, torch.cat((nope, rope.flatten(1)), dim=-1).bfloat16(), position, cos_sin


def _rotate(tail: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    cos, sin = cos_sin.chunk(2, dim=-1)
    even, odd = tail[..., ::2], tail[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def _check_payload(storage: torch.Tensor, slots: torch.Tensor, kv: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """Read the physical rows independently of vLLM's gather and decode the expected KV."""
    page, row = slots // _BLOCK, slots % _BLOCK
    scale_start = _BLOCK * _DATA_BYTES
    data = storage[:, :scale_start].view(-1, _BLOCK, _DATA_BYTES)[page, row]
    scales = storage[:, scale_start:_PAGE_BYTES].view(-1, _BLOCK, _SCALE_BYTES)[page, row, :7]

    groups = kv[:, :448].float().reshape(-1, 7, 64)
    exponent = torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(1e-4) / 448))
    scale = torch.exp2(exponent).unsqueeze(-1)
    quantized = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(scales, (exponent + 127).byte(), rtol=0, atol=0)
    torch.testing.assert_close(data[:, :448], quantized.flatten(1).view(torch.uint8), rtol=0, atol=0)
    tail = _rotate(kv[:, 448:].float(), cos_sin).bfloat16()
    torch.testing.assert_close(data[:, 448:].view(torch.bfloat16), tail, rtol=0, atol=0)
    return torch.cat(((quantized.float() * scale).flatten(1).bfloat16(), tail), dim=-1)


def _check_gather(cache: torch.Tensor, pages: torch.Tensor, expected: torch.Tensor, length: int) -> None:
    from vllm.models.deepseek_v4.common.ops.cache_utils import dequantize_and_gather_k_cache

    # FlashMLA prefill gathers the SWA tail into a workspace after a prefix.
    # Sentinel values guard both ends against offset or length errors.
    offset = 16
    out = torch.full((1, offset + length + 1, 512), -1024, dtype=torch.bfloat16, device="cuda")
    dequantize_and_gather_k_cache(
        out,
        cache,
        seq_lens=torch.tensor([len(expected)], dtype=torch.int32, device="cuda"),
        gather_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        block_table=pages,
        block_size=_BLOCK,
        offset=offset,
    )
    torch.testing.assert_close(out[0, offset:-1], expected[-length:], rtol=0, atol=0)
    assert (out[0, :offset] == -1024).all() and (out[0, -1] == -1024).all()


@pytest.mark.cuda
@pytest.mark.xdist_group("dsv4_cuda_kernels")
@pytest.mark.parametrize("heads", [64, 128], ids=["flash", "pro"])
@torch.no_grad()
def test_v4_swa_fused_insert_and_paged_readback(heads: int) -> None:
    assert torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
    assert torch.cuda.get_device_capability() >= (9, 0), "requires SM90 or newer"
    assert version("vllm").split("+")[0] == "0.35.0"
    import_module("vllm._custom_ops")  # load the installed extension before looking up the operator
    insert = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert

    q, kv, positions, cos_sin = _inputs(heads)
    pages = torch.tensor([_PAGES], dtype=torch.int32, device="cuda")
    slots = pages[0, positions // _BLOCK].long() * _BLOCK + positions % _BLOCK
    slots[-1] = -1
    # Separate pages 0 and 2 are canaries. The row view deliberately keeps
    # the 576-byte page alignment gap in stride(0), as the worker does.
    storage = torch.full((4, _STRIDE), 0xA5, dtype=torch.uint8, device="cuda")
    split = storage.clone()
    snapshot = storage.clone()
    cache = storage[:, :_PAGE_BYTES].view(4, _BLOCK, _DATA_BYTES + _SCALE_BYTES)
    chunked = split[:, :_PAGE_BYTES].view_as(cache)
    actual_q = insert(q.clone(), kv.clone(), cache.view(4, -1), slots, positions, cos_sin, heads, _EPS, _BLOCK)
    assert actual_q.shape == q.shape and actual_q.dtype == torch.bfloat16
    live_q = q[:_TOKENS].float()
    normalized = live_q * torch.rsqrt(live_q.square().mean(dim=-1, keepdim=True) + _EPS)
    torch.testing.assert_close(actual_q[:_TOKENS, :, :448], normalized[..., :448].bfloat16(), rtol=0, atol=0)
    rotated = _rotate(normalized[..., 448:], cos_sin[:_TOKENS, None, :])
    # Fused multiply-add and the rsqrt reduction can differ at a BF16 rounding boundary.
    torch.testing.assert_close(actual_q[:_TOKENS, :, 448:].float(), rotated, rtol=2**-7, atol=1e-6)
    expected = _check_payload(storage, slots[:-1], kv[:-1], cos_sin[:-1])
    _check_gather(cache, pages, expected, _TOKENS)

    start = 0
    for stop in (127, 128, 129, 255, 256, 257, _TOKENS, _TOKENS + 1):
        span = slice(start, stop)
        query = insert(
            q[span], kv[span], chunked.view(4, -1), slots[span], positions[span], cos_sin, heads, _EPS, _BLOCK
        )
        if start < _TOKENS:
            torch.testing.assert_close(query, actual_q[span], rtol=0, atol=0)
            # Only this chunk's physical data and scale rows may change.
            page, row = slots[span] // _BLOCK, slots[span] % _BLOCK
            for offset, width in ((0, _DATA_BYTES), (_BLOCK * _DATA_BYTES, _SCALE_BYTES)):
                column = offset + row[:, None] * width + torch.arange(width, device="cuda")
                snapshot[page[:, None], column] = storage[page[:, None], column]
            _check_gather(chunked, pages, expected[:stop], min(128, stop))
        torch.testing.assert_close(split, snapshot, rtol=0, atol=0)
        start = stop
    torch.testing.assert_close(split, storage, rtol=0, atol=0)
