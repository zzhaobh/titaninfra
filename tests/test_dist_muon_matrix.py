"""Whole-matrix boundaries and the native DistMuon update on fixed CPU inputs."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.distributed.flex_shard import BlockShard, ComputeLayout, DistMuon, Owned
from torchtitan.distributed.flex_shard import dist_muon as native
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _TensorRegion
from torchtitan.models.common.linear import GroupedLinear, Linear

from tests.test_dist_muon_config import _k3_config_and_spec
from titaninfra.models.gpt_oss.moe import GptOssGroupedLinear
from titaninfra.optimizers import dist_muon as k3
from titaninfra.optimizers import inkling2_dist_muon as mini
from titaninfra.optimizers import inkling2_dist_muon_kernel as kernel
from titaninfra.optimizers._dist_muon_matrix import MatrixSpec, build_matrix_plan, ep_edp_expert_layout


class _TextDecoder(torch.nn.Module):
    def __init__(self, projection=torch.nn.Linear):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(12, 3)
        self.lm_head = projection(3, 12, bias=False)
        self.enable_weight_tying = True
        self.lm_head.weight = self.tok_embeddings.weight
        self.norm = torch.nn.LayerNorm(3)
        self.norm.bias.requires_grad_(False)
        # An internal projection containing both legacy exclusion substrings.
        self.output_gate = projection(3, 4, bias=False)
        self.recurrent = self.output_gate
        self.dense = torch.nn.Module()
        self.dense.w13 = Linear.Config(in_features=3, out_features=5, num_linears=2).build()
        self.dense.w2 = projection(5, 3, bias=False)
        self.router = torch.nn.Module()
        self.router.num_experts = 2
        self.router.gate = projection(3, 2)
        self.routed_experts = torch.nn.Module()
        self.routed_experts.w13 = GptOssGroupedLinear.Config(
            group_size=2, in_features=3, out_features=7, num_linears=2
        ).build()
        self.routed_experts.w2 = GroupedLinear.Config(group_size=2, in_features=7, out_features=3).build()


def test_equivalent_renamed_projections_preserve_one_owner_per_parameter():
    class RenamedProjection(torch.nn.Linear):
        pass

    class EquivalentDecoder(_TextDecoder):
        pass

    rates = {r"^(output_gate|recurrent)\.": 0.5, r"^router\.": 0.25}
    signatures = []
    for decoder, projection, device in (
        (_TextDecoder, torch.nn.Linear, "meta"),
        (EquivalentDecoder, RenamedProjection, "cpu"),
    ):
        with torch.device(device):
            model = decoder(projection)
        plan = build_matrix_plan(model, rates, muon_min_ndim_size=1)
        assert plan.frozen == ("norm.bias",)
        assert plan.aliases == {"lm_head.weight": "tok_embeddings.weight", "recurrent.weight": "output_gate.weight"}
        assert plan.matrices == {
            "output_gate.weight": MatrixSpec((4, 3), (4, 3)),
            "dense.w13.weight": MatrixSpec((2, 5, 3), (5, 3), gate_up=True),
            "dense.w2.weight": MatrixSpec((3, 5), (3, 5)),
            "routed_experts.w13.weight": MatrixSpec((2, 2, 7, 3), (7, 3), expert=True, gate_up=True),
            "routed_experts.w2.weight": MatrixSpec((2, 3, 7), (3, 7), expert=True),
        }
        assert {key: [name for name, _ in entries] for key, entries in plan.groups.items()} == {
            ("muon", 0.5): ["output_gate.weight"],
            ("muon", 1.0): [
                "dense.w13.weight",
                "dense.w2.weight",
                "routed_experts.w13.weight",
                "routed_experts.w2.weight",
            ],
            ("adamw", 0.25): ["router.gate.bias", "router.gate.weight"],
            ("adamw", 1.0): ["norm.weight", "routed_experts.w13.bias", "tok_embeddings.weight"],
        }
        assigned = [id(p) for entries in plan.groups.values() for _, p in entries]
        assert sorted(assigned) == sorted(id(p) for p in model.parameters() if p.requires_grad)
        signatures.append(plan.signature())
    assert signatures[0] == signatures[1]


def test_matrix_signature_distinguishes_ties_freeze_rates_and_global_shapes():
    model = _TextDecoder()

    def signature(**rates):
        return build_matrix_plan(model, rates, muon_min_ndim_size=1).signature()

    expected = signature()
    assert signature(router=0.5) != expected
    model.recurrent = torch.nn.Linear(3, 4, bias=False)
    assert signature() != expected
    model.recurrent = model.output_gate
    assert signature() == expected
    model.norm.bias = torch.nn.Parameter(torch.empty(6), requires_grad=False)
    assert signature() != expected
    model.norm.bias = torch.nn.Parameter(torch.empty(3))
    assert signature() != expected
    model.norm.bias.requires_grad_(False)
    assert signature() == expected
    model.dense.w2 = torch.nn.Linear(6, 3)
    with pytest.raises(ValueError, match="projection axes disagree"):
        signature()


@pytest.mark.parametrize("scope", ["dense", "routed_experts"])
def test_flattening_gate_up_before_binding_is_rejected_even_below_threshold(scope):
    model = _TextDecoder()
    up = getattr(model, scope).w13
    up.weight = torch.nn.Parameter(up.weight.flatten(-3, -2))
    with pytest.raises(ValueError, match=rf"matrix split.*{scope}\.w13"):
        build_matrix_plan(model)


def test_global_threshold_preserves_expert_and_gate_up_axes():
    model = _TextDecoder()
    plan = build_matrix_plan(model, muon_min_ndim_size=42)
    assert set(plan.matrices) == {"routed_experts.w13.weight", "routed_experts.w2.weight"}
    assert plan.matrices["routed_experts.w2.weight"].matrix_shape == (3, 7)
    assert not build_matrix_plan(model, muon_min_ndim_size=85).matrices


def test_legacy_selector_and_preflight_keep_the_original_gate_up_ownership():
    from titaninfra.optimizers import _muon_selector, inkling2_dist_muon_preflight, mixed_optimizer

    assert mixed_optimizer._uses_muon is inkling2_dist_muon_preflight._uses_muon is _muon_selector._uses_muon
    model = _TextDecoder()
    legacy, _ = mixed_optimizer._classify_params(model, min_ndim_size=1)
    legacy_ids = {id(parameter) for parameter in legacy}
    assert id(model.dense.w13.weight) not in legacy_ids
    assert id(model.output_gate.weight) not in legacy_ids
    assert id(model.routed_experts.w13.weight) in legacy_ids
    assert id(model.router.gate.weight) not in legacy_ids
    current = build_matrix_plan(model, muon_min_ndim_size=1)
    assert {"dense.w13.weight", "output_gate.weight", "routed_experts.w13.weight"} <= current.matrices.keys()
    assert "router.gate.weight" not in current.matrices


def test_ambiguous_duplicate_and_missing_ownership_are_rejected():
    model = _TextDecoder()
    with pytest.raises(ValueError, match="Conflicting DistMuon LR for shared parameter"):
        build_matrix_plan(model, {"recurrent": 0.5})
    with pytest.raises(ValueError, match="matched no trainable"):
        build_matrix_plan(model, {r"norm\.bias": 0.5})
    model.linear = torch.nn.Linear(3, 12, bias=False)
    model.linear.weight = model.lm_head.weight
    with pytest.raises(ValueError, match="Conflicting DistMuon ownership"):
        build_matrix_plan(model)
    del model.linear
    model._checkpoint_wrapped_module = torch.nn.Module()
    model._checkpoint_wrapped_module.norm = torch.nn.LayerNorm(3)
    with pytest.raises(ValueError, match="Duplicate DistMuon parameter FQN"):
        build_matrix_plan(model)
    del model._checkpoint_wrapped_module
    model.unclaimed = torch.nn.Parameter(torch.empty(3, 3))
    with pytest.raises(ValueError, match="Missing DistMuon ownership.*unclaimed"):
        build_matrix_plan(model)
    model.unclaimed.requires_grad_(False)
    assert "unclaimed" in build_matrix_plan(model).frozen


def test_text_plan_rejects_changed_tie_or_router_and_specialized_attention():
    model = _TextDecoder()
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    with pytest.raises(ValueError, match="tied"):
        build_matrix_plan(model)
    model.lm_head.weight = model.tok_embeddings.weight
    model.router.num_experts = 3
    with pytest.raises(ValueError, match="router"):
        build_matrix_plan(model)
    _, spec = _k3_config_and_spec()
    with torch.device("meta"):
        for index in (0, 3):
            attention = spec.layers[index].attention.build()
            with pytest.raises(ValueError, match="MLA/KDA"):
                build_matrix_plan(attention)


def test_tap_fusion_and_lookup_are_not_matrix_updates_even_without_a_size_cutoff():
    from tests.test_mtp_matrix import _decoder

    model = _decoder()
    plan = build_matrix_plan(model, muon_min_ndim_size=1)
    expected = {
        "markov_head.rnn_proj.weight": (192, 256),
        "markov_head.hidden_out.weight": (64, 64),
    }
    for index in range(3):
        for field, shape in (
            ("self_attn.q_proj", (128, 64)),
            ("self_attn.o_proj", (64, 128)),
            ("self_attn.k_proj", (64, 64)),
            ("self_attn.v_proj", (64, 64)),
            ("self_attn.k_proj_ctx", (64, 64)),
            ("self_attn.v_proj_ctx", (64, 64)),
            ("mlp.gate_proj", (80, 64)),
            ("mlp.up_proj", (80, 64)),
            ("mlp.down_proj", (64, 80)),
        ):
            expected[f"layers.{index}.{field}.weight"] = shape
    assert plan.matrices == {name: MatrixSpec(shape, shape) for name, shape in expected.items()}
    auxiliary = dict(plan.groups["adamw", 1.0])
    assert auxiliary.keys() == dict(model.named_parameters()).keys() - expected.keys()
    assert auxiliary["fuse_weight"] is model.fuse_weight
    assert auxiliary["markov_head.markov_w1.weight"] is model.markov_head.markov_w1.weight
    assert auxiliary["markov_head.rnn_proj.bias"] is model.markov_head.rnn_proj.bias
    assert auxiliary["norm.weight"] is model.norm.weight


@pytest.mark.parametrize("broken", ["rnn_proj", "hidden_out", "lookup", "fusion"])
def test_tap_fusion_rejects_inconsistent_recurrent_roles_before_threshold(broken):
    from tests.test_mtp_matrix import _decoder

    model = _decoder()
    if broken == "rnn_proj":
        model.markov_head.rnn_proj = torch.nn.Linear(256, 128)
    elif broken == "hidden_out":
        model.markov_head.hidden_out = torch.nn.Linear(63, 64)
    elif broken == "lookup":
        model.markov_head.markov_w1 = torch.nn.Embedding(96, 32)
    else:
        model.fuse_weight = torch.nn.Parameter(torch.zeros(4, 3))
    with pytest.raises(ValueError, match=broken):
        build_matrix_plan(model, muon_min_ndim_size=10**7)


def test_unrelated_fuse_weight_is_still_unclassified():
    model = torch.nn.Module()
    model.fuse_weight = torch.nn.Parameter(torch.ones(3, 4))
    with pytest.raises(ValueError, match="Missing DistMuon ownership.*fuse_weight"):
        build_matrix_plan(model)


def test_expert_partition_order_and_model_specific_axes():
    shared = ep_edp_expert_layout()
    assert shared == ComputeLayout(
        shardings_by_mesh_axis={"edp_shard": Shard(0), "ep": Shard(0)},
        shard_order_by_tensor_dim={0: ("ep", "edp_shard")},
        compute_dtype=torch.bfloat16,
    )
    for ep in (4, 8):
        assert k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=ep)) == shared
    dp_only = k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=1))
    assert dict(dp_only.shardings_by_mesh_axis) == {"dp_shard": Shard(0), "dp_shard_cp": Shard(0)}
    with pytest.raises(ValueError, match="positive"):
        k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=0))

    for kind in ("w2", "w13"):
        fqn = f"layers.6.feed_forward.routed_experts.{kind}.weight"
        entry = mini._language_inventory()[fqn]
        four = mini._make_contract(fqn, *entry, ep=4)
        eight = mini._make_contract(fqn, *entry, ep=8)
        assert four.upstream_layout == shared
        assert dict(four.kernel_layout.shardings_by_mesh_axis) == {
            "dp_replicate": Replicate(),
            "edp_shard": Shard(0),
            "ep": Shard(0),
        }
        assert four.kernel_layout.shard_order_by_tensor_dim == shared.shard_order_by_tensor_dim
        assert eight.upstream_layout == ComputeLayout(
            shardings_by_mesh_axis={"ep": Shard(0)}, compute_dtype=torch.bfloat16
        )
        assert dict(eight.kernel_layout.shardings_by_mesh_axis) == {"edp_shard": Replicate(), "ep": Shard(0)}
        assert not eight.kernel_layout.shard_order_by_tensor_dim
        for contract in (four, eight):
            assert contract.storage_shape == (entry[0][0] // contract.ep, *entry[0][1:])


def test_k3_rejects_missing_or_inconsistent_attention_boundaries(monkeypatch):
    _, spec = _k3_config_and_spec()
    parallel = SimpleNamespace(expert_parallel_degree=4)
    for index in (0, 3):
        subset = SimpleNamespace(layers=[spec.layers[index]])
        with pytest.raises(ValueError, match="both MLA and KDA"):
            k3.build_kimi_k3_dist_muon_layout(subset, parallel)
    with pytest.raises(ValueError, match="MLA or KDA"):
        k3.build_kimi_k3_dist_muon_layout(SimpleNamespace(layers=[SimpleNamespace(attention=None)]), parallel)
    with monkeypatch.context() as edit:
        edit.setattr(spec.layers[1].attention, "head_dim", spec.layers[0].attention.head_dim * 2)
        with pytest.raises(ValueError, match=r"KDA head widths at layers\.1"):
            k3.build_kimi_k3_dist_muon_layout(spec, parallel)


def test_k3_expert_buckets_do_not_absorb_kda_or_mla_blocks():
    _, spec = _k3_config_and_spec()
    _, layouts, buckets = k3.build_kimi_k3_dist_muon_layout(spec, SimpleNamespace(expert_parallel_degree=4))
    experts = [name for name in layouts if ".routed_experts." in name]
    assert experts and all(layouts[name] == ep_edp_expert_layout() for name in experts)
    assert [name for b in buckets if b.name.endswith(".routed-experts") for name in b.patterns] == experts

    # The debug K3 model starts with KDA and switches to MLA in layer 3.
    blocks = {
        **{f"0.attention.{name}": (128,) for name in ("q_proj", "k_proj", "v_proj", "forget_b", "output_gate")},
        "3.attention.wq_b": (128, 64),
        "3.attention.wkv_a": (512, 64),
        "3.attention.inner_attention.wkv_b": (128, 128),
        "3.attention.gate": (128,),
    }
    for name, sizes in blocks.items():
        layout = layouts[f"layers.{name}.weight"]
        block = BlockShard(dim=0, block_sizes=sizes)
        assert dict(layout.shardings_by_mesh_axis) == {"dp_shard": block, "dp_shard_cp": block}
        period = sum(sizes)
        with pytest.raises(ValueError, match="divisible"):
            block.num_blocks(period - 1)
        packed = torch.arange(2 * period * 3).reshape(2 * period, 3)
        views = native._matrix_batch_views_from_shape(
            packed.shape, matrix_row_sizes=block.block_sizes, logical_row_start=0
        )
        pieces = packed.reshape(2, period, 3).split(sizes, dim=1)
        for view, piece in zip(views, pieces, strict=True):
            assert torch.equal(view.view_as_matrix_batch(packed), piece)
    for name in ("0.attention.forget_a", "0.attention.output_proj", "3.attention.wq_a", "3.attention.wo"):
        assert layouts[f"layers.{name}.weight"].shardings_by_mesh_axis["dp_shard"] == Owned()


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_packed_w13_rejects_gate_row_or_column_shards(dim):
    storage = SimpleNamespace(device_mesh=SimpleNamespace(shape=(4,)), placements=(Shard(dim),), ndim=4)
    with pytest.raises(ValueError, match="tensor dimension 0"):
        native._validate_matrix_batch_storage_placements("layers.6.feed_forward.routed_experts.w13.weight", storage)


@pytest.fixture(scope="module")
def ep_mesh():
    # Exercise rank-local DTensor callbacks. No transport or real distributed run.
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    try:
        yield DeviceMesh("cpu", list(range(4)), mesh_dim_names=("ep",))
    finally:
        dist.destroy_process_group()


def test_replicated_admission_cannot_bypass_the_storage_mesh(ep_mesh):
    from titaninfra.optimizers._matrix_update import matrix_factory

    model = torch.nn.Linear(64, 64)
    plan = build_matrix_plan(model)
    with pytest.raises(ValueError, match="DP shard mesh"):
        matrix_factory(plan, None)
    with pytest.raises(ValueError, match="gradient group"):
        matrix_factory(plan, SimpleNamespace(ep=1), replicated_group=dist.group.WORLD)
    model.weight = torch.nn.Parameter(DTensor.from_local(torch.randn(16, 64), ep_mesh, [Shard(0)]))
    with pytest.raises(ValueError, match="complete dense FP32"):
        matrix_factory(build_matrix_plan(model), None, replicated_group=dist.group.WORLD)


@pytest.mark.parametrize(("kind", "shape"), [("w2", (2, 7, 3)), ("w13", (2, 2, 5, 7))])
@pytest.mark.parametrize("nesterov", [True, False])
@torch.no_grad()
def test_native_full_matrix_writeback(ep_mesh, kind, shape, nesterov, monkeypatch):
    """Only the Mini torchtitan backend has the same rounding contract as K3."""
    fqn = f"layers.6.feed_forward.routed_experts.{kind}.weight"
    global_shape = (4 * shape[0], *shape[1:])
    entry = (global_shape, mini._NATIVE_EXPERT)
    contract = mini._make_contract(fqn, *entry, ep=4)
    monkeypatch.setattr(kernel, "_matrix_inventory", lambda: {fqn: entry})
    steps, momentum, lr, decay = 3, 0.75, 0.0625, 0.25
    coeffs = (3.4445, -4.7750, 2.0315)
    seed = torch.arange(math.prod(shape)).reshape(shape).float()
    initial, grad, history = [fn(seed).bfloat16() for fn in (torch.sin, torch.cos, torch.tanh)]
    expected_buffer = history.lerp(grad, 1 - momentum)
    prepared = grad.lerp(expected_buffer, momentum) if nesterov else expected_buffer
    direction = native._zeropower_via_newtonschulz(prepared, ns_coefficients=coeffs, ns_steps=steps, eps=1e-7)
    adjusted_lr = lr * (0.2 * math.sqrt(max(shape[-2:])))
    # Native NS returns a transposed view for tall matrices. Both adapters write
    # the direction into the compute buffer before the BF16 parameter add.
    writeback = torch.empty_like(initial).copy_(direction)
    expected = initial.clone().mul_(1 - lr * decay).add_(writeback, alpha=-adjusted_lr)

    def shard(value):
        return DTensor.from_local(value.clone(), ep_mesh, [Shard(0)])

    for cls in (DistMuon, mini.Inkling2DistMuon):
        param = shard(initial).requires_grad_()
        param.grad = shard(grad)
        buffer = shard(history)
        item = SimpleNamespace(
            fqn=fqn, param=param, group_index=0, storage_is_compute_ready=True, lr_reference_shape=shape[-2:]
        )
        opt = object.__new__(cls)
        opt.state = {param: {"momentum_buffer": buffer}}
        opt.param_groups = [
            dict(
                momentum=momentum,
                nesterov=nesterov,
                lr=lr,
                weight_decay=decay,
                ns_steps=steps,
                ns_coefficients=coeffs,
                eps=1e-7,
                adjust_lr_fn="match_rms_adamw",
            )
        ]
        opt._direction_row_scale_by_fqn = {}
        opt._ns_device = None
        opt._matrix_views_by_fqn = {
            fqn: native._matrix_batch_views_for_regions(Shard(0), (_TensorRegion((0,) * len(shape), shape),))
        }
        if cls is mini.Inkling2DistMuon:
            opt._contracts = {fqn: contract}
            opt._owns_dense_matrix = {}
            opt._ns_backend = "torchtitan"
            opt._ns_dtype = torch.bfloat16
            opt._compile_ns = False
            opt._ns_inductor_deterministic = None

        versions = (param._version, buffer._version)
        compute = torch.empty_like(initial)
        opt._prepare_local(item, compute)
        assert torch.equal(buffer.to_local(), expected_buffer)
        assert torch.equal(compute, prepared)
        opt._compute_update(item, compute)
        assert torch.equal(compute, direction)
        assert compute.stride() == writeback.stride()
        assert torch.equal(param.to_local(), initial)
        opt._apply_update(item, compute)
        assert torch.equal(param.to_local(), expected)
        assert torch.equal(param.grad.to_local(), grad)
        assert (param._version, buffer._version) == (versions[0] + 1, versions[1] + 1)
