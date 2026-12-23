"""Read-only DistMuon inventory for the eight-rank Mini text layouts."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import torch
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.models.inkling2_loop.flavors import model_registry
from titaninfra.optimizers.mixed_optimizer import _muon_exclude_patterns, _uses_muon

_NATIVE_DENSE = "dist_muon_dense_candidate"
_NATIVE_EP8_UNEVEN_DENSE = "dist_muon_ep8_uneven_dense_owned_candidate"
_NATIVE_EXPERT = "dist_muon_routed_expert_candidate"
_DEFERRED_QUERY = "adamw_pending_small_matrix_storage_validation"
_DEFERRED_EP8_STORAGE = "legacy_pending_ep8_uneven_dense_storage_validation"
_VISION = "adamw_vision_inactive_for_text_only"
_ADAMW = "adamw_existing"

_MESH = {
    "data_parallel_replicate_degree": 2,
    "data_parallel_shard_degree": 4,
    "expert_parallel_degree": 4,
    "tensor_parallel_degree": 1,
    "context_parallel_degree": 1,
    "pipeline_parallel_degree": 1,
}

# Layout proposals only. The meta graph has not passed through the runtime
# sharder, and these records are deliberately not optimizer configurations.
_DENSE_PLAN = {
    "storage": {"dp_replicate": "Replicate()", "dp_shard": "Shard(0)"},
    "compute": {"dp_replicate": "Replicate()", "dp_shard": "Owned()"},
    "compute_dtype": "torch.bfloat16",
}
_EXPERT_PLAN = {
    "storage": {"dp_replicate": "Replicate()", "edp_shard": "Shard(0)", "ep": "Shard(0)"},
    "compute": {"dp_replicate": "Replicate()", "edp_shard": "Shard(0)", "ep": "Shard(0)"},
    "shard_order_dim_0": ["ep", "edp_shard"],
    "mesh_degrees": {"dp_replicate": 2, "edp_shard": 1, "ep": 4},
    "compute_dtype": "torch.bfloat16",
}
_EP8_MESH = {
    **_MESH,
    "data_parallel_replicate_degree": 1,
    "data_parallel_shard_degree": 8,
    "expert_parallel_degree": 8,
}
_EP8_DENSE_PLAN = {
    **_DENSE_PLAN,
    "storage": {"dp_shard": "Shard(0)"},
    "compute": {"dp_shard": "Owned()"},
}
_EP8_UNEVEN_DENSE_PLAN = {
    "storage": {"dp_shard": "Shard(0)"},
    "compute": {"dp_shard": "Owned()"},
    "compute_dtype": "torch.bfloat16",
    "global_matrix_shape": [4, 1024],
    "owned_compute": {
        "owner_policy": "one rank selected by the runtime Owned() plan receives the complete matrix",
        "whole_matrix_shape": [4, 1024],
        "newton_schulz_scope": "whole matrix on the unique owner; never per storage shard",
        "w183_isolated_probe_owner_rank": 0,
    },
    "local_storage_by_ep_rank": {
        "ranks_0_to_3": {"shape": [1, 1024], "offsets": [[0, 0], [1, 0], [2, 0], [3, 0]]},
        "ranks_4_to_7": {"shape": [0, 1024], "offset": [4, 0]},
    },
    "evidence": {
        "w183_probe_mode": "dense-ep8-uneven",
        "w183_probe_fqns": ["layers.5.attention.k_conv_weight", "layers.5.attention.v_conv_weight"],
        "w183_scope": "isolated K/V convolution probes; does not validate all eight model parameters",
    },
}
_EP8_EXPERT_PLAN = {
    **_EXPERT_PLAN,
    "storage": {"edp_shard": "_StridedShard(0, split_factor=8)", "ep": "Shard(0)"},
    "compute": {"edp_shard": "Replicate()", "ep": "Shard(0)"},
    "shard_order_dim_0": ["ep"],
    "mesh_degrees": {"edp_shard": 1, "ep": 8},
}


def _language_inventory():
    """Expected FQNs, global shapes and first-stage roles for this one Mini revision."""
    expected = {
        "tok_embeddings.weight": ((201024, 2304), _ADAMW),
        "lm_head.weight": ((200058, 2304), _ADAMW),
        "embed_norm.weight": ((2304,), _ADAMW),
        "norm.weight": ((2304,), _ADAMW),
        "final_query": ((2304,), _ADAMW),
        "message_query": ((12, 4, 2304), _ADAMW),
    }
    for layer in range(24):
        full = (layer + 1) % 6 == 0
        table = {
            "attention.wq.weight": ((3072, 2304), _NATIVE_DENSE),
            "attention.wk.weight": ((1024, 2304), _NATIVE_DENSE),
            "attention.wv.weight": ((1024, 2304), _NATIVE_DENSE),
            "attention.wo.weight": ((2304, 3072), _NATIVE_DENSE),
            "attention.wr.weight": ((384, 2304), _NATIVE_DENSE),
            "attention.wsink.weight": ((24, 2304), _NATIVE_DENSE),
            "attention.wgate.weight": ((3072, 2304), _ADAMW),
            "attention.q_scale": ((24, 128), _ADAMW),
            "attention.rel_scale": ((24, 16), _ADAMW),
            "attention.rel_proj": ((16, 1024), _NATIVE_DENSE),
            "attention_norm.weight": ((2304,), _ADAMW),
            "ffn_norm.weight": ((2304,), _ADAMW),
            "mlp_query": ((2304,), _ADAMW),
            "attention_conv": ((2304, 1, 4), _ADAMW),
            "ffn_conv": ((2304, 1, 4), _ADAMW),
            "feed_forward.router.gate.weight": ((128, 2304), _ADAMW),
            "feed_forward.routed_experts.w13.weight": ((128, 2, 1152, 2304), _NATIVE_EXPERT),
            "feed_forward.routed_experts.w2.weight": ((128, 2304, 1152), _NATIVE_EXPERT),
        }
        for kind in ("k", "v"):
            table[f"attention.{kind}_conv_weight"] = ((4, 1024), _NATIVE_DENSE) if full else ((1024, 1, 4), _ADAMW)
        if full:
            for kind in ("k", "v"):
                table[f"attention.w{kind}_taps.weight"] = ((32, 2304), _NATIVE_DENSE)
                table[f"{kind}_norm.weight"] = ((2304,), _ADAMW)
        if layer:
            # Three rows across a four-rank shard mesh need a real empty-shard
            # validation before changing this parameter's optimizer.
            table["attn_query"] = ((3, 2304), _DEFERRED_QUERY) if full else ((2304,), _ADAMW)
        if 6 <= layer < 18:
            for branch in ("q", "k", "v", "mlp"):
                prefix = f"message_gates.{branch}"
                table[f"{prefix}.down_proj.weight"] = ((64, 4608), _ADAMW)
                table[f"{prefix}.forget_gate_proj.weight"] = ((2304, 64), _ADAMW)
                table[f"{prefix}.message_gate_proj.weight"] = ((2304, 64), _ADAMW)
        expected.update({f"layers.{layer}.{name}": record for name, record in table.items()})
    return expected


def _inventory(model, overrides, *, ep=4):
    expected = _language_inventory()
    vision_names = {name for name, _ in model.vision_encoder.named_parameters()}
    if not vision_names or len(model.vision_encoder.layers) != 23:
        raise ValueError("unexpected Mini vision topology")
    scaled_layers = set()
    rows = []
    names, parameters = set(), set()
    regexes = {re.compile(pattern): scale for pattern, scale in overrides.items()}
    for raw_name, param in model.named_parameters(remove_duplicate=False):
        name = canonical_fqn(raw_name)
        if name in names or id(param) in parameters:
            raise ValueError(f"duplicate physical parameter or FQN in Mini inventory: {name}")
        if not param.is_meta or not param.requires_grad:
            raise ValueError(f"Mini inventory requires an unsharded trainable meta parameter: {name}")
        names.add(name)
        parameters.add(id(param))
        actual_shape = tuple(param.shape)
        if name.startswith("vision_encoder.") and name.removeprefix("vision_encoder.") in vision_names:
            role = _VISION
        else:
            expected_row = expected.pop(name, None)
            if expected_row is None or actual_shape != expected_row[0]:
                raise ValueError(f"unrecognized Mini parameter or shape: {name} {actual_shape}")
            _, role = expected_row

        matches = [scale for pattern, scale in regexes.items() if pattern.search(name)]
        layer_match = re.match(r"^layers\.([0-9]+)\.", name)
        layer = int(layer_match[1]) if layer_match else None
        if matches != ([0.5] if layer is not None and 6 <= layer < 18 else []):
            raise ValueError(f"unexpected physical-layer LR assignment for {name}: {matches}")
        if matches:
            scaled_layers.add(layer)

        legacy = _uses_muon(name, param, 4096, _muon_exclude_patterns(False))
        if ep == 8 and role == _NATIVE_DENSE and actual_shape == (4, 1024):
            # W183 proves the uneven storage and whole-matrix Owned() callback
            # for isolated K and V probes. Keep it separately labeled because
            # not every physical Mini K/V convolution has been probed yet.
            role = _NATIVE_EP8_UNEVEN_DENSE
        elif ep == 8 and role == _NATIVE_DENSE and actual_shape[0] % ep:
            role = _DEFERRED_EP8_STORAGE
        native = role in (_NATIVE_DENSE, _NATIVE_EP8_UNEVEN_DENSE, _NATIVE_EXPERT)
        if native and not legacy:
            raise ValueError(f"native candidate would change legacy optimizer ownership for {name}")
        layout = None
        if native:
            if actual_shape[0] % ep and role != _NATIVE_EP8_UNEVEN_DENSE:
                raise ValueError(f"unverified uneven Mini candidate storage: {name} {actual_shape}")
            if role == _NATIVE_EP8_UNEVEN_DENSE:
                matrix_plan = _EP8_UNEVEN_DENSE_PLAN
            else:
                matrix_plan = _EXPERT_PLAN if role == _NATIVE_EXPERT else _DENSE_PLAN
                if ep == 8:
                    matrix_plan = _EP8_EXPERT_PLAN if role == _NATIVE_EXPERT else _EP8_DENSE_PLAN
            layout = {
                **matrix_plan,
                **(
                    {}
                    if role == _NATIVE_EP8_UNEVEN_DENSE
                    else {"expected_local_storage_shape": [actual_shape[0] // ep, *actual_shape[1:]]}
                ),
                "matrix_shape": list(actual_shape[-2:]),
            }

        rows.append(
            {
                "fqn": name,
                "shape": list(actual_shape),
                "meta_dtype": str(param.dtype),
                "role": role,
                "legacy_optimizer": "Muon" if legacy else "AdamW",
                "layer_lr_multiplier": matches[0] if matches else 1.0,
                "candidate_layout": layout,
            }
        )

    if expected or scaled_layers != set(range(6, 18)):
        raise ValueError(f"incomplete Mini inventory: missing text parameters {sorted(expected)}")
    return rows


def build_inkling2_dist_muon_inventory(*, ep: int = 4):
    """Enumerate actual Mini meta FQNs without provisioning devices or an optimizer."""
    from titaninfra.models.inkling2_loop.training import layer_lr_overrides

    if type(ep) is not int or ep not in (4, 8):
        raise ValueError("Mini DistMuon inventory supports only EP4 and EP8")
    mesh = _MESH if ep == 4 else _EP8_MESH
    config = model_registry("Mini", parallelism=ParallelismConfig(**mesh))
    with torch.device("meta"):
        model = config.build()
    rows = _inventory(model, layer_lr_overrides("Mini"), ep=ep)
    return {
        "model": "inkling2_loop/Mini",
        "scope": "text_only_meta_inventory",
        "parallelism": mesh,
        "storage_layout_verified": False,
        "native_optimizer_verified": False,
        "optimizer_switch_enabled": False,
        "physical_loop_layers": list(range(6, 18)),
        "parameter_counts_by_role": dict(Counter(row["role"] for row in rows)),
        "parameters": rows,
        "isolated_runtime_evidence": {
            "ep8_expert": {
                "source": "W145",
                "mode": "expert-ep8",
                "status": "passed",
                "parameters": 2,
                "scope": "isolated routed w13/w2 cases; not a full-model optimizer validation",
            },
            "ep8_uneven_dense": {
                "source": "W183",
                "mode": "dense-ep8-uneven",
                "status": "passed",
                "tested_fqns": [
                    "layers.5.attention.k_conv_weight",
                    "layers.5.attention.v_conv_weight",
                ],
                "global_shape": [4, 1024],
                "owner_policy": "unique runtime Owned() owner receives the full matrix; "
                "isolated probe owner was rank 0",
                "storage_by_rank": "ranks 0-3 each store one row; ranks 4-7 store empty [0,1024] at offset [4,0]",
                "continuous_restore_mismatches": 0,
                "scope": "two isolated K/V probes; six other Mini K/V convolution parameters "
                "not individually exercised",
            },
        },
        "requires_runtime_validation": [
            "Measure DTensor storage placements and gradients for all model parameters on all eight ranks.",
            "Exercise the six physical Mini K/V convolution parameters not covered by the isolated W183 probe.",
            "Compare model updates from matched initial weights, with new optimizer state.",
            "Verify same-recipe native checkpoint restore before enabling any optimizer switch.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, choices=(4, 8), default=4)
    print(json.dumps(build_inkling2_dist_muon_inventory(ep=parser.parse_args().ep), indent=2))
