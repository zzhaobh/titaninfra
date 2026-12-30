from dataclasses import dataclass
from functools import partial

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torchtitan.distributed.spmd_types import disable_dense_sp
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import ColumnParallelLinear, Linear, RowParallelLinear
from torchtitan.models.common.nn_modules import GELU, LayerNorm
from torchtitan.models.common.rope import ComplexVisionRoPE
from torchtitan.models.common.vision_encoder import (
    VisionAttention,
    VisionMLP,
    VisionTransformerBlock,
    get_packed_vision_grids,
)
from torchtitan.models.common.vision_encoder_sharding import (
    invariant_norm_sharding_config,
    vision_attention_sharding_config,
    vision_colwise_sharding_config,
    vision_inner_attention_sharding_config,
    vision_invariant_linear_sharding_config,
    vision_rope_sharding_config,
    vision_rowwise_sharding_config,
)

from titaninfra.models._vision_mask import create_vision_block_mask as create_block_diagonal_mask


def _block_order(tensor):
    h, w, d = tensor.shape
    return tensor.view(h // 2, 2, w // 2, 2, d).transpose(1, 2).reshape(-1, d)


def patch_positions(grids, device):
    positions = []
    for _, h, w in grids:
        y = torch.arange(1, h * 2 + 1, device=device)
        x = torch.arange(1, w * 2 + 1, device=device)
        coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)
        positions.append(F.pad(_block_order(coords), (0, 0, 1, 0)))
    return torch.cat(positions)


class InklingVisionBlock(VisionTransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(VisionTransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        inner = self.attn.inner_attention
        if torch.are_deterministic_algorithms_enabled() and type(inner) is FlexInnerAttention:
            # A cold static trace can skip bounds checks for an aligned image batch.
            # The same batch after a shape change uses the guarded kernel and can
            # round differently. Keep the latter path across checkpoint restarts.
            if inner.kernel_options.get("IS_DIVISIBLE", False) is not False:
                raise ValueError("Deterministic vision FlexAttention requires IS_DIVISIBLE=False")
            inner.kernel_options = {**inner.kernel_options, "IS_DIVISIBLE": False}
        self.lambda_1 = nn.Parameter(torch.empty(config.attn.dim))
        self.lambda_2 = nn.Parameter(torch.empty(config.attn.dim))

    @disable_dense_sp()
    def forward(self, x, *, positions, attention_mask):
        attn = self.attn(self.norm1(x), positions=positions, attention_mask=attention_mask)
        remat.recompute_needs_tensor(attn)
        x = x + self.lambda_1 * attn
        mlp = self.mlp(self.norm2(x))
        remat.recompute_needs_tensor(mlp)
        return x + self.lambda_2 * mlp


class InklingVisionEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_layers: int
        grid_size: int
        patch_embed: Linear.Config
        pre_layernorm: LayerNorm.Config
        block: InklingVisionBlock.Config
        merger: VisionMLP.Config

        def build_flops_estimator(self, encoder):
            patch_flops = active_parameter_flops_per_token(encoder.patch_embed)
            token_flops = active_parameter_flops_per_token(encoder.layers) + active_parameter_flops_per_token(
                encoder.pre_layernorm
            )
            output_flops = active_parameter_flops_per_token(encoder.merger)
            pair_flops = self.num_layers * self.block.attn.flops_per_query_key_pair()

            def estimate(batch):
                total = 0
                for _, h, w in get_packed_vision_grids(batch):
                    tokens = h * w * 4 + 1
                    total += (
                        (tokens - 1) * patch_flops + tokens * (token_flops + tokens * pair_flops) + h * w * output_flops
                    )
                return total

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        dim = config.block.attn.dim
        self.grid_size = config.grid_size
        self.patch_embed = config.patch_embed.build()
        self.class_embedding = nn.Parameter(torch.empty(dim))
        self.cls_position_embedding = nn.Parameter(torch.empty(dim))
        self.position_embedding = nn.Parameter(torch.empty(config.grid_size**2, dim))
        self.pre_layernorm = config.pre_layernorm.build()
        self.layers = ModuleDict({str(i): config.block.build() for i in range(config.num_layers)})
        self.merger = config.merger.build()

    def _position_embeddings(self, grids):
        table = self.position_embedding.float().reshape(self.grid_size, self.grid_size, -1).permute(2, 0, 1)
        pieces = []
        for _, h, w in grids:
            resized = F.interpolate(table[None], size=(2 * h, 2 * w), mode="bilinear", align_corners=False)
            pieces.append(_block_order(resized[0].permute(1, 2, 0)))
        return torch.cat(pieces)

    @disable_dense_sp()
    def forward(self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (40, 40, 3):
            raise ValueError(f"Expected pixel_values [N, 40, 40, 3], got {tuple(pixel_values.shape)}")
        if grid_thw.ndim != 2 or grid_thw.size(1) != 3 or not grid_thw.size(0):
            raise ValueError("grid_thw must be nonempty [num_images, 3]")
        grids = grid_thw.tolist()
        if any(t != 1 or h < 1 or w < 1 for t, h, w in grids) or sum(h * w for _, h, w in grids) != len(pixel_values):
            raise ValueError("grid_thw must describe one frame per image and match the number of visual tokens")

        # Each language token contains four native 20x20 RGB patches in 2x2 block order.
        patches = pixel_values.reshape(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1, 1200)
        x = self.patch_embed(patches.to(self.patch_embed.weight.dtype))
        x = x + self._position_embeddings(grids).to(x.dtype)
        positions = patch_positions(grids, x.device)
        lengths = grid_thw[:, 1] * grid_thw[:, 2] * 4 + 1
        patch_indices = torch.arange(len(x), device=x.device) + torch.repeat_interleave(
            torch.arange(1, len(grids) + 1, device=x.device), lengths - 1, output_size=len(x)
        )
        cls = (self.class_embedding + self.cls_position_embedding).to(x.dtype)
        x = cls.expand(len(positions), -1).index_copy(0, patch_indices, x)
        x = self.pre_layernorm(x)
        attention_mask = create_block_diagonal_mask(lengths, len(positions), x.device)
        for layer in self.layers.values():
            x = layer(x, positions=positions, attention_mask=attention_mask)
        return self.merger(x[patch_indices].reshape(len(pixel_values), -1))


def vision_config(*, text_dim: int, debug: bool = False) -> InklingVisionEncoder.Config:
    dim, heads, depth = (64, 4, 2) if debug else (1024, 16, 23)
    normal = partial(nn.init.normal_, std=0.02)
    scale = partial(nn.init.constant_, val=0.1)
    state = spmd.SpmdType({"dp": spmd.R, "cp": spmd.I, "tp": spmd.I})
    norm = LayerNorm.Config(normalized_shape=dim, eps=1e-5, sharding_config=invariant_norm_sharding_config())

    def linear(cls, in_dim, out_dim, sharding, *, bias=True):
        return cls.Config(
            in_features=in_dim,
            out_features=out_dim,
            bias=bias,
            param_init={"weight": normal, "bias": nn.init.zeros_},
            sharding_config=sharding,
        )

    def mlp(output, *, merge=False):
        return VisionMLP.Config(
            fc1=linear(
                ColumnParallelLinear,
                4 * dim if merge else dim,
                4 * dim,
                vision_colwise_sharding_config(),
                bias=not merge,
            ),
            fc2=linear(RowParallelLinear, 4 * dim, output, vision_rowwise_sharding_config(), bias=not merge),
            act_fn=GELU.Config(approximate="none"),
        )

    qkv = linear(Linear, dim, dim, vision_colwise_sharding_config(input_tp=spmd.R))
    attn = VisionAttention.Config(
        dim=dim,
        num_heads=heads,
        wq=qkv,
        wk=qkv,
        wv=qkv,
        proj=linear(RowParallelLinear, dim, dim, vision_rowwise_sharding_config()),
        rope=ComplexVisionRoPE.Config(
            dim=dim // heads,
            max_context_length=4096,
            pair_layout="concatenated",
            sharding_config=vision_rope_sharding_config(),
        ),
        inner_attention=FlexInnerAttention.Config(sharding_config=vision_inner_attention_sharding_config()),
        sharding_config=vision_attention_sharding_config(positions_dp=spmd.V),
    )
    init = dict.fromkeys(("class_embedding", "cls_position_embedding", "position_embedding"), normal)
    return InklingVisionEncoder.Config(
        num_layers=depth,
        grid_size=32,
        patch_embed=linear(Linear, 1200, dim, vision_invariant_linear_sharding_config(), bias=False),
        pre_layernorm=norm,
        block=InklingVisionBlock.Config(
            norm1=norm,
            norm2=norm,
            attn=attn,
            mlp=mlp(dim),
            param_init={"lambda_1": scale, "lambda_2": scale},
            sharding_config=ShardingConfig(state_shardings={"lambda_1": state, "lambda_2": state}),
        ),
        merger=mlp(text_dim, merge=True),
        param_init=init,
        sharding_config=ShardingConfig(
            state_shardings=dict.fromkeys(init, state),
            output_shardings=spmd.SpmdType({"dp": spmd.V, "cp": spmd.I, "tp": spmd.I}),
        ),
    )
