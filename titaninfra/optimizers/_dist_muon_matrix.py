"""Complete expert matrices shared by DistMuon adapters."""

import torch
from torch.distributed.tensor import Shard
from torchtitan.distributed.flex_shard import ComputeLayout
from torchtitan.distributed.parallelism_context import MeshAxisName


def ep_edp_expert_layout() -> ComputeLayout:
    """Partition experts by EP first, then by EDP within each EP shard.

    Only dim 0 enumerates experts. All trailing dimensions stay local,
    including the separate gate/up matrices of a packed W13. Callers with
    only one compute axis must declare their own layout.
    """
    ep = MeshAxisName.EP.value
    edp = MeshAxisName.EDP_SHARD.value
    return ComputeLayout(
        shardings_by_mesh_axis={edp: Shard(0), ep: Shard(0)},
        shard_order_by_tensor_dim={0: (ep, edp)},
        compute_dtype=torch.bfloat16,
    )
