"""CPU stage bindings and Grain FULL contracts. No live collective or publication claims."""

from contextlib import closing
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import make_test_train_config
from tests.test_preflight_grain import _MATRIX_GRAIN, _matrix_grain
from titaninfra.checkpointing import grain as checkpoint
from titaninfra.config import ClusterConfig, DistMuonConfig, ResolutionPolicy, RLConfig, StreamConfig, preflight
from titaninfra.config._grain_schedule import schedule_recipe
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.optimizers._dist_muon_matrix import canonical_parameters, group_parameters
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer
from titaninfra.optimizers.kimi_vl_dist_muon import KimiVLDistMuon, kimi_vl_parameter_groups
from titaninfra.optimizers.kimi_vl_dist_muon_container import KimiVLDistMuonContainer
from titaninfra.optimizers.resume import current_learning_rates


def _kimi_sft(tmp_path):
    from examples.rl.kimi_geometry3k_dist_muon import config

    model = config.model.model_copy(update={"ac_mode": "full", "freeze_expert_bias": True})
    train = make_test_train_config(
        data_loading="streaming",
        grain_budget_policy="cumulative",
        grain_end_policy="strict",
        local_batch_size=1,
        global_batch_size=8,
        seq_len=2048,
        chunked_loss=True,
        loss_num_chunks=8,
        shuffle=False,
        seed=42,
        deterministic_training=True,
        freeze_params=["vision_encoder"],
        optimizer=config.train.optimizer,
        scheduler={"warmup_steps": 0},
        tokenizer_path=str(tmp_path),
        initial_load_path=str(tmp_path),
        initial_load_in_hf=True,
    )
    stream = StreamConfig(
        local=str(tmp_path / "images.parquet"),
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        data_type="messages",
        sft_mask_mode="manual",
        pack_strategy="full_sample",
        add_bos_eos=False,
        resolution_policy=ResolutionPolicy(),
        choose=16,
    )
    return model, train, [stream]


def test_kimi_image_stream_reaches_collator_with_finite_tail(tmp_path, monkeypatch):
    """Bind the four-rank recipe and inspect its input pipeline on one local CPU reader."""
    from tests import test_grain_kimi_pipeline as fixture

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    model, train, (stream,) = _kimi_sft(tmp_path)
    _, media = fixture.images(tmp_path)
    rows = [fixture.chat_row(media, ["a.png", "b.png"], answer) for answer in ("A", "B", "C")]
    parquet = next(fixture.chain(tmp_path, *rows))
    stream = stream.model_copy(update={"local": str(parquet), "choose": 3, "stream_id": "kimi"})
    spec = build_model_spec(model, train)
    loader, validator = grain.loaders([stream], train, model, spec, fixture.ROOT)
    assert validator is None and loader.streams[0].family == "kimi_vl"
    assert loader.steps is None and loader.budget_policy == "cumulative"
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    with closing(
        loader.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=fixture.native(),
            vision_processor=None,
            max_context_length=train.seq_len,
            num_tokens_per_microbatch=train.seq_len,
        )
    ) as dl:
        update = dl.prepare_step()
        assert dl.main_steps == update.gas == 1
        assert update.step == dl.index == 0
        assert update.global_trajectories == 3 and update.global_input_tokens < train.seq_len
        batch = next(iter(dl))
        assert batch.model_kwargs["grid_thw"].tolist() == [[1, 2, 4], [1, 6, 2]] * 3
        fixture.check_rgb(batch, ([[255, 0, 0]] * 8 + [[0, 0, 255]] * 12) * 3)
        labels = batch.labels[batch.labels != -100].tolist()
        expected = [token for answer in ("A", "B", "C") for token in fixture.encode(answer + "<|im_end|>")]
        assert labels == expected and update.global_loss_tokens == len(expected)
        dl.commit(update.step)
        assert dl.index == dl.main_steps == 1
        assert dl.prepare_step() is None


def _check_groups(inner, train):
    requested = train.optimizer
    assert isinstance(requested, DistMuonConfig)
    assert isinstance(inner, DistMuonContainer.Config)
    assert not inner.optimizers and inner.adamw.pattern == ".*"
    assert inner.adamw.lr == requested.lr != requested.muon_lr == inner.muon_lr
    assert inner.muon_weight_decay == requested.muon_weight_decay
    assert inner.adamw.weight_decay == requested.weight_decay
    assert inner.muon_momentum == requested.muon_momentum
    assert inner.muon_ns_steps == requested.muon_ns_steps
    assert inner.muon_nesterov is requested.muon_nesterov
    assert inner.layer_lr_overrides == requested.layer_lr_overrides


def test_renamed_linear_inherits_grouping_without_model_dispatch():
    class RenamedProjection(torch.nn.Linear):
        pass

    def role(_name, param):
        return "muon" if param.ndim == 2 else "adamw"

    for projection in (torch.nn.Linear, RenamedProjection):
        model = projection(4, 3)
        label = projection.__name__
        named = canonical_parameters(model, label=label)
        groups, frozen = group_parameters(named, {"^weight$": 0.25}, role, label=label)
        assert not frozen
        assert {key: [name for name, _ in members] for key, members in groups.items()} == {
            ("muon", 0.25): ["weight"],
            ("adamw", 1.0): ["bias"],
        }
        with pytest.raises(ValueError, match="ownership"):
            group_parameters(named, None, lambda *_: None, label=label)
        model.bias.requires_grad_(False)
        with pytest.raises(ValueError, match="ownership"):
            group_parameters(named, None, role, label=label)


@pytest.mark.parametrize("stage", ["kimi_sft", "kimi_pretrain", "mini_sft", "mini_pretrain"])
def test_grain_stage_reaches_full_matrix_optimizer(stage, tmp_path, monkeypatch):
    kimi = stage.startswith("kimi_")
    world = 4 if kimi else 8
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world))
    if kimi:
        model, train, streams = _kimi_sft(tmp_path)
        if stage == "kimi_pretrain":
            train = train.model_copy(update={"steps": 3, "grain_budget_policy": "exact"})
            streams = [
                StreamConfig(
                    local=str(tmp_path / "text.jsonl"),
                    family="kimi_vl",
                    tokenizer_name="kimi_vl",
                    data_type="text",
                    pack_strategy="hard_truncate",
                    add_bos_eos=True,
                )
            ]
    else:
        from recipes.inkling2_mini import pretrain, sft

        recipe = pretrain if stage == "mini_pretrain" else sft
        model, streams = recipe.model, recipe.streams
        # Use distinct rates so that accidentally swapping the groups is observable.
        train = recipe.train.model_copy(update={"optimizer": {"muon_lr": 7e-6}})
        assert (train.seq_len, train.local_batch_size, train.global_batch_size) == (2048, 2, 16)
    assert (streams[0].resolution_policy is not None) == stage.endswith("_sft")
    validate_scheduling_combination(streams, train)
    mesh = preflight(model=model, train=train, cluster=ClusterConfig(nodes=1, gpus_per_node=world)).require_valid().mesh
    assert (mesh.dp_replicate, mesh.dp_shard, mesh.ep) == ((2, 2, 2) if kimi else (1, 8, 8))
    spec = build_model_spec(model, train)
    # Stop at the first dataset I/O. Keep the native stream/spec and optimizer checks.
    loader = Mock(return_value=(object(), None))
    monkeypatch.setattr(grain, "data_loaders", loader)
    assert grain.loaders(streams, train, model, spec, tmp_path) == loader.return_value
    loader.assert_called_once()
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    assert not groups
    if stage.endswith("_sft"):
        foreign = ResolutionPolicy(min_pixels=1, max_pixels=4096**2) if kimi else ResolutionPolicy()
        bad = [streams[0].model_copy(update={"resolution_policy": foreign})]
        with pytest.raises(ValueError, match="native image resolution"):
            grain.loaders(bad, train, model, spec, tmp_path)
        with pytest.raises(ValueError, match="native image resolution|unsupported Grain vision freeze"):
            _build_optimizer_config(train, groups, model, spec, streams=bad)
        loader.assert_called_once()
    wrapper = _build_optimizer_config(train, groups, model, spec, streams=streams)
    inner = wrapper.full_matrix_optimizer
    assert isinstance(inner, KimiVLDistMuonContainer.Config if kimi else Inkling2DistMuonContainer.Config)
    _check_groups(inner, train)
    if not kimi:
        assert inner.ep == 8 and inner.muon_compile_ns is False
        assert inner.muon_adjust_lr_fn == "match_rms_adamw"
        return

    # Intercept only the distributed constructor after the wrapper has applied
    # its real freeze. Check the actual spec, not a substitute text inventory.
    with torch.device("meta"):
        module = spec.build()

    def inspect(self, *, model_parts):
        assert self is inner
        owners, frozen = kimi_vl_parameter_groups(model_parts[0], self.layer_lr_overrides)
        groups = [{"params": [p for _, p in entries]} for entries in owners.values()]
        return NS(owners=owners, frozen=frozen, param_groups=groups, state={})

    monkeypatch.setattr(type(inner), "build", inspect)
    result = wrapper.build(model_parts=[module])
    owners, frozen = result.owners, result.frozen
    assert len(frozen) == 443 and all(n.startswith("vision_encoder.") for n in frozen)
    matrices = dict(owners["muon", 1.0])
    adam = dict(owners["adamw", 1.0])
    assert tuple(matrices["layers.1.feed_forward.routed_experts.w13.weight"].shape) == (64, 2, 1408, 2048)
    assert tuple(matrices["layers.0.feed_forward.w13.weight"].shape) == (2, 11264, 2048)
    assert {
        "norm.weight",
        "lm_head.weight",
        "tok_embeddings.weight",
        "layers.1.feed_forward.router.gate.weight",
    } <= adam.keys()
    assert len(matrices) == 214 and len(adam) == 110 and not matrices.keys() & adam.keys()
    assert matrices.keys() | adam.keys() == {n for n, p in module.named_parameters() if p.requires_grad}


def _rl_engine_config(cfg):
    from titaninfra.rl.services.trainer import _rl_param_groups

    groups = _rl_param_groups(cfg.train, None, _adamw_shared_kwargs(cfg.train))
    return _build_optimizer_config(cfg.train, groups, cfg.model, stage="rl")


@pytest.mark.parametrize("name,dp,ep", _MATRIX_GRAIN)
def test_grain_matrix_worker_and_physical_inventory(name, dp, ep, monkeypatch, tmp_path):
    from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan

    monkeypatch.setenv("WORLD_SIZE", str(dp))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(dp))
    model, train = _matrix_grain(name, dp, ep)
    spec = build_model_spec(model, train)
    stream = StreamConfig(
        local=str(tmp_path / "text.jsonl"),
        tokenizer_name=model.family,
        data_type="text",
        pack_strategy="hard_truncate",
        add_bos_eos=True,
        proportion=1.0,
    )
    # Stop at the reader boundary, after the real worker and router checks.
    reader = NS()
    loader = Mock(return_value=(reader, None))
    monkeypatch.setattr(grain, "data_loaders", loader)
    assert grain.loaders([stream], train, model, spec, tmp_path) == (reader, None)
    assert reader.moe is (dp == 2)
    loader.assert_called_once()
    with torch.device("meta"):
        module = spec.build()
    plan = build_matrix_plan(module)
    groups = plan.groups
    muon = dict(groups["muon", 1.0])
    adamw = dict(groups["adamw", 1.0])
    assert not muon.keys() & adamw.keys()
    assert muon.keys() == plan.matrices.keys()
    assert muon.keys() | adamw.keys() == {n for n, p in module.named_parameters() if p.requires_grad}
    assert "tok_embeddings.weight" in adamw
    assert "lm_head.weight" in adamw or plan.aliases["lm_head.weight"] == "tok_embeddings.weight"
    assert all(k in adamw for k in muon.keys() | adamw.keys() if k.endswith(".bias"))
    if dp == 1:
        assert not any(m.expert for m in plan.matrices.values())
        assert plan.matrices["layers.0.feed_forward.w13.weight"].shape == (2, 3072, 1024)
        assert plan.matrices["layers.0.feed_forward.w13.weight"].gate_up
        return
    experts = 32 if model.family == "gpt_oss" else 128
    assert sum(m.expert for m in plan.matrices.values()) == len(spec.layers) * 2
    for index in range(len(spec.layers)):
        prefix = f"layers.{index}.feed_forward"
        gate = plan.matrices[f"{prefix}.routed_experts.w13.weight"]
        down = plan.matrices[f"{prefix}.routed_experts.w2.weight"]
        assert gate.expert and gate.gate_up and gate.shape[:-2] == (experts, 2)
        assert down.expert and not down.gate_up and down.shape == (experts, *reversed(gate.matrix_shape))
        assert f"{prefix}.router.gate.weight" in adamw


def test_mini_example_chooses_an_explicit_recipe_independently_of_compilation(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config

    current = build_config(tmp_path, saturated=True, optimizer_name="DistMuon", muon_lr=5e-6)
    legacy = build_config(tmp_path, saturated=True, optimizer_name="MuonAdamW", muon_lr=1e-4)
    assert isinstance(_rl_engine_config(current), Inkling2DistMuonContainer.Config)
    assert current.train.optimizer.muon_gather_mode and current.train.optimizer.muon_lr == 5e-6
    assert legacy.train.optimizer.name == "MuonAdamW" and not legacy.train.optimizer.muon_gather_mode
    with pytest.raises(ValueError, match="DistMuon|dist_muon_compile_ns"):
        build_config(tmp_path, saturated=True, optimizer_name="MuonAdamW", dist_muon_compile_ns=False, muon_lr=5e-6)


def test_w1225_mini_physical_ownership_rates_and_decay(monkeypatch):
    """Reconstruct the two recipe inventories. No projection of local NS onto EP8."""
    from collections import Counter

    from torchtitan.config.parallelism import ParallelismConfig

    from recipes.inkling2_mini import grpo, grpo_muon_adamw
    from tests.test_inkling2_dist_muon_vlm import _MetaMuon
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.models.inkling2_loop.flavors import model_registry
    from titaninfra.optimizers import inkling2_dist_muon_container as loop
    from titaninfra.optimizers.inkling2_dist_muon_preflight import _EP8_MESH
    from titaninfra.optimizers.muon import Muon
    from titaninfra.optimizers.resume import LRSchedulersContainer

    class CaptureMuon(_MetaMuon):
        def __init__(self, entries, *, weight_decay, **kwargs):
            assert kwargs["adjust_lr_fn"] == "match_rms_adamw"
            super().__init__(entries, **kwargs)
            self.param_groups[0]["weight_decay"] = weight_decay

    # Only the DistMuon collective needs a stand-in. Exercise both real
    # grouping implementations and the actual scheduler for every owner.
    monkeypatch.setattr(loop, "Inkling2DistMuon", CaptureMuon)
    spec = model_registry("Mini", parallelism=ParallelismConfig(**_EP8_MESH))
    with torch.device("meta"):
        model = spec.build()
    model.vision_encoder.requires_grad_(False)
    trainable = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    assert len(trainable) == 669

    def inventory(cfg, muon_lr):
        train = cfg.train
        assert train.steps == 2
        optim = _rl_engine_config(cfg).build(model_parts=[model])
        schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=train.steps))
        schedulers = schedule.build(optimizers=optim, training_steps=train.steps)
        owners = {}
        for item in schedulers.schedulers:
            muon = isinstance(item.optimizer, (Muon, CaptureMuon))
            groups = item.optimizer.param_groups
            for group, base, factor in zip(groups, item.base_lrs, item.lr_lambdas, strict=True):
                assert group["lr"] == base
                assert (factor(0), factor(1)) == pytest.approx((1.0, 0.55))
                assert group["weight_decay"] == (0.0 if muon else 0.1)
                for param in group["params"]:
                    name = trainable[id(param)]
                    assert name not in owners
                    scaled = name.startswith("layers.") and 6 <= int(name.split(".")[1]) < 18
                    assert base == (muon_lr if muon else 1e-6) * (0.5 if scaled else 1.0)
                    owners[name] = (muon, scaled)
        assert set(owners) == set(trainable.values())
        for layer in range(24):
            assert not owners[f"layers.{layer}.feed_forward.router.gate.weight"][0]
        return owners

    old, new = grpo_muon_adamw.config, grpo.config
    assert not old.train.optimizer.muon_gather_mode and old.train.optimizer.muon_scale_factor == 1.0
    assert new.train.optimizer.muon_gather_mode and new.train.optimizer.muon_scale_factor == 0.2
    legacy = inventory(old, 1e-4)
    native = inventory(new, 5e-6)
    assert Counter(legacy.values()) == {(True, False): 118, (True, True): 118, (False, False): 147, (False, True): 286}
    assert sum(muon for muon, _ in native.values()) == 232
    changed = {name for name in legacy if legacy[name] != native[name]}
    assert changed == {f"layers.{layer}.attn_query" for layer in (5, 11, 17, 23)}
    expert = [p for p in model.parameters() if ".routed_experts." in trainable.get(id(p), "")]
    assert len(expert) == 48 and all(native[trainable[id(p)]][0] for p in expert)
    assert sum(p.shape[:-2].numel() for p in expert) == 9216


_QUERIES = {f"layers.{i}.attn_query": i for i in (5, 11, 17, 23)}


class _QueryAdamWGroups(DistMuonContainer):
    """Use the native auxiliary group builder without claiming to own an EP8 checkpoint."""

    _label = "Mini query subset"


def _query_run(full, cfg):
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.optimizers.inkling2_dist_muon import Inkling2DistMuon
    from titaninfra.optimizers.inkling2_dist_muon_container import _parameter_plan
    from titaninfra.optimizers.resume import LRSchedulersContainer

    # Use the registered model's exact FQNs and shapes. Only these four
    # parameters need physical storage. Keep all other Meta parameters frozen.
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleDict()
    for name, index in _QUERIES.items():
        original = full.get_parameter(name)
        assert tuple(original.shape) == (3, 2304) and original.dtype == torch.float32
        value = torch.zeros_like(original, device="cpu")
        value[:, 0] = 1  # Isolated decay witness. This column never gets a gradient signal.
        block = torch.nn.Module()
        block.attn_query = torch.nn.Parameter(value)
        model.layers[str(index)] = block
        full.layers[str(index)].attn_query = block.attn_query

    recipe = _rl_engine_config(cfg)
    if isinstance(recipe, Inkling2DistMuonContainer.Config):
        groups, _ = _parameter_plan(full, recipe.layer_lr_overrides)
        assert groups.keys() == {("adamw", 1.0), ("adamw", 0.5)}
        optimizers = _QueryAdamWGroups(
            recipe, model_parts=[model], parallelism_context=None, groups=groups,
            make_muon=Inkling2DistMuon, ns_backend=recipe.muon_ns_backend,
            compile_ns=recipe.muon_compile_ns, merge_equal_rates=True,
        )
    else:
        optimizers = recipe.build(model_parts=[model])
    assert cfg.train.steps == 2
    schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(cfg.train, main_steps=2))
    return model, optimizers, schedule.build(optimizers=optimizers, training_steps=2)


def _query_state(run):
    from torchtitan.components.optim.utils import get_flat_optim_state_dict

    model, optimizers, schedule = run
    if isinstance(optimizers, _QueryAdamWGroups):
        # The real W1107 container marker binds all 669 parameters and EP8.
        # Exercise its FQN leaf serialization only, without faking that marker.
        state = {}
        for leaf in optimizers:
            flat = get_flat_optim_state_dict(leaf)
            assert not state.keys() & flat.keys()
            state.update(flat)
    else:
        state = optimizers.state_dict()
    return model.state_dict(), state, schedule.state_dict()


def _restore_query_run(run, saved):
    from torchtitan.components.optim.utils import init_optim_state, load_flat_optim_state_dict

    model, optimizers, schedule = run
    weights, state, clock = saved
    model.load_state_dict(weights, strict=True)
    if isinstance(optimizers, _QueryAdamWGroups):
        for leaf in optimizers:
            init_optim_state(leaf)
            load_flat_optim_state_dict(leaf, state)
    else:
        optimizers.load_state_dict(state)
    schedule.load_state_dict(clock)


def _query_update(run, step, legacy):
    from titaninfra.optimizers.muon import Muon

    model, optimizers, schedule = run
    optimizers.zero_grad(set_to_none=True)
    by_id = {id(p): name for name, p in model.named_parameters()}
    rates = {}
    for leaf in optimizers:
        assert isinstance(leaf, Muon if legacy else torch.optim.AdamW)
        for group in leaf.param_groups:
            for p in group["params"]:
                name = by_id[id(p)]
                assert name not in rates
                factor = 0.5 if _QUERIES[name] in (11, 17) else 1.0
                scheduled = (1e-4 if legacy else 1e-6) * factor * (1.0 if step == 1 else 0.55)
                assert group["lr"] == pytest.approx(scheduled, rel=1e-12, abs=0)
                assert group["weight_decay"] == (0.0 if legacy else 0.1)
                rates[name] = group["lr"]
    assert rates.keys() == _QUERIES.keys()

    # Different support per FQN detects swapped states within the same group.
    # The reversed signal on step two would reverse a cold optimizer's update.
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    signal = 1.0 if step == 1 else -0.25
    loss = sum(model.get_parameter(name)[:, i:i + 3].diagonal().sum() for name, i in _QUERIES.items())
    (loss * signal).backward()
    optimizers.step()
    schedule.step()
    changes = {}
    for name, i in _QUERIES.items():
        p = model.get_parameter(name).detach()
        prior = before[name]
        assert torch.equal(p[:, 0], prior[:, 0] * (1 - rates[name] * (0.0 if legacy else 0.1)))
        delta = (prior - p)[:, i:i + 3].diagonal()
        assert torch.isfinite(p).all() and (delta > 0).all()
        changes[i] = delta[0].item()
        if step == 1:
            if legacy:
                assert changes[i] > rates[name]  # Muon scales the orthogonal direction by sqrt(2304).
            else:
                assert changes[i] == pytest.approx(rates[name] / (1.0 + 1e-8), rel=1e-5)
    assert changes[5] == pytest.approx(changes[23])
    assert changes[11] == pytest.approx(changes[17])
    assert changes[5] == pytest.approx(2 * changes[11], rel=1e-5)
    return changes


@pytest.mark.parametrize("legacy", [True, False], ids=["W801-Muon", "W1107-AdamW"])
def test_w1225_reassigned_query_updates_and_first_step_after_restart(tmp_path, legacy):
    from torchtitan.config.parallelism import ParallelismConfig

    from recipes.inkling2_mini import grpo, grpo_muon_adamw
    from titaninfra.models.inkling2_loop.flavors import model_registry
    from titaninfra.optimizers.inkling2_dist_muon_preflight import _EP8_MESH

    spec = model_registry("Mini", parallelism=ParallelismConfig(**_EP8_MESH))
    with torch.device("meta"):
        full = spec.build().requires_grad_(False)
    cfg = grpo_muon_adamw.config if legacy else grpo.config
    continuous = _query_run(full, cfg)
    _query_update(continuous, 1, legacy)
    saved = _query_state(continuous)
    for name in _QUERIES:
        for key in (("momentum_buffer",) if legacy else ("exp_avg", "exp_avg_sq")):
            assert saved[1][f"state.{name}.{key}"].count_nonzero() == 3
    path = tmp_path / "query-step1.pt"
    torch.save(saved, path)
    expected = _query_update(continuous, 2, legacy)
    restarted = _query_run(full, cfg)
    _restore_query_run(restarted, torch.load(path, map_location="cpu", weights_only=True))
    assert _query_update(restarted, 2, legacy) == expected
    a, b = _query_state(continuous), _query_state(restarted)
    assert a[2] == b[2]
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    for key, value in a[1].items():
        if key.startswith("state."):
            torch.testing.assert_close(value, b[1][key], rtol=0, atol=0)


@pytest.mark.parametrize("family", ["kimi", "mini"])
def test_grpo_binds_both_rates_and_rejects_foreign_resume(family, monkeypatch):
    from examples.rl import kimi_geometry3k, kimi_geometry3k_dist_muon
    from recipes.inkling2_mini import grpo, grpo_muon_adamw
    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer
    from titaninfra.rl.services.trainer import TrainerStateError, _check_training_determinism, _optimizer_bindings

    if family == "kimi":
        cfg = kimi_geometry3k_dist_muon.build_config()
        assert cfg.generator.image_inputs and not cfg.algorithm.expert_replay.enabled
        assert cfg.resources.trainer_gpus == cfg.resources.generator_gpus == 4
        expected = KimiVLDistMuonContainer.Config
        key = "kimi_vl_dist_muon_sha256"
        legacy = kimi_geometry3k.build_config()
        assert legacy.train.optimizer.name == "AdamW"
        with pytest.raises(ValueError, match="preserve"):
            cfg.model_copy(update={"resources": {"sleep_preserve_parameter_names": []}})
    else:
        cfg = grpo.config
        expected = Inkling2DistMuonContainer.Config
        key = "mini_dist_muon_sha256"
        with pytest.raises(ValueError, match="image"):
            cfg.model_copy(update={"generator": {"image_inputs": True}})
        legacy = grpo_muon_adamw.config
        assert legacy.train.optimizer.name == "MuonAdamW"
        control = _rl_engine_config(legacy)
        assert isinstance(control, MixedOptimizersContainer.Config)
        assert control.muon_lr == legacy.train.optimizer.muon_lr
        assert control.optimizers[0].lr == legacy.train.optimizer.lr
    cfg = RLConfig.model_validate_json(cfg.model_dump_json())
    monkeypatch.setenv("WORLD_SIZE", str(cfg.resources.trainer_gpus))
    preflight(rl=cfg, cluster=ClusterConfig(nodes=1, gpus_per_node=8)).require_valid()
    actual = _rl_engine_config(cfg)
    assert isinstance(actual, expected)
    _check_groups(actual, cfg.train)
    state = _optimizer_bindings(cfg)
    assert key in state
    _check_training_determinism(cfg, state)
    for edit in ({"optimizer": {"lr": 3e-6}}, {"optimizer": {"muon_lr": 2e-6}}, {"scheduler": {"min_lr_ratio": 0.3}}):
        with pytest.raises(TrainerStateError, match=key):
            _check_training_determinism(cfg.model_copy(update={"train": edit}), state)
    with pytest.raises(TrainerStateError, match=key):
        _check_training_determinism(legacy, state)
    with pytest.raises(TrainerStateError, match=key):
        _check_training_determinism(cfg, _optimizer_bindings(legacy))


def _schedule(train):
    trainer = NS(
        config=NS(
            parallelism=NS(data_parallel_shard_degree=-1, data_parallel_replicate_degree=2, expert_parallel_degree=2)
        ),
        engine=NS(optim=NS(optimizers=object.__new__(KimiVLDistMuonContainer))),
    )
    return {"recipe": schedule_recipe(train), **checkpoint._dist_muon_schedule(trainer, NS(dp_size=4), train)}


def test_grain_full_preserves_kimi_mesh_and_separates_mini(tmp_path):
    from titaninfra.planning.recovery import _check_schedule, _source_dp

    model, train, _ = _kimi_sft(tmp_path)
    schedule = _schedule(train)
    mesh = {"dp_replicate": 2, "dp_shard": 2, "ep": 2}
    info = {"dp": 4, "world_size": 4, "source_mesh": mesh, "schedule": schedule}
    assert checkpoint._validate_source_mesh(info) == mesh
    assert _source_dp(info, model, train, 4, []) == 4
    assert "mini_dist_muon" not in schedule
    assert schedule["recipe"][0] == train.optimizer.lr
    assert schedule["kimi_vl_dist_muon"]["muon"]["muon_lr"] == train.optimizer.muon_lr
    for field in ("lr", "muon_lr"):
        changed = train.model_copy(update={"optimizer": {field: 9e-6}})
        with pytest.raises(ValueError, match="recipe|kimi_vl_dist_muon"):
            _check_schedule(schedule, changed, None, 0, [])
            _source_dp(info, model, changed, 4, [])
    for patch in (
        {"source_mesh": None},
        {"source_mesh": {**mesh, "ep": 1}},
        {"world_size": 8},
        {"schedule": {**schedule, "mini_dist_muon": {}}},
        {"schedule": {**schedule, "kimi_vl_dist_muon": {"layout": "mini-hsdp2x4-ep4-full-matrix-v1"}}},
    ):
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            checkpoint._validate_source_mesh({**info, **patch})


def test_grain_full_checks_momentum_adamw_and_next_rates(tmp_path):
    # Isolate the checkpoint seam. The CPU fixture supplies a saved momentum
    # tensor without invoking a GPU Newton-Schulz collective.
    _, train, _ = _kimi_sft(tmp_path)
    schedule = _schedule(train)
    model = torch.nn.ModuleDict(
        {
            "vision_encoder": torch.nn.Linear(2, 2).requires_grad_(False),
            "dense": torch.nn.Linear(4, 2, bias=False),
            "norm": torch.nn.LayerNorm(2),
        }
    )
    param = model.dense.weight
    muon = object.__new__(KimiVLDistMuon)
    muon.param_groups = [{"params": [param], "lr": train.optimizer.muon_lr}]
    muon.state = {param: {"momentum_buffer": torch.ones_like(param)}}
    adam = torch.optim.AdamW(model.norm.parameters(), lr=train.optimizer.lr)
    for p in model.norm.parameters():
        p.grad = torch.ones_like(p)
    adam.step()
    opts = [muon, adam]
    layout, groups = checkpoint.contract(model, opts, 1, schedule)
    assert layout["dense.weight"][1] == (2, 4)
    assert checkpoint._flex_members(groups, schedule) == {"dense.weight"}
    assert {groups[n][0] for n in ("norm.weight", "norm.bias")} == {"AdamW"}
    schedulers = [
        NS(
            optimizer=opt,
            last_epoch=1,
            base_lrs=[opt.param_groups[0]["lr"]],
            host_lrs=[opt.param_groups[0]["lr"]],
            lr_lambdas=[lambda n: 1 / n],
        )
        for opt in opts
    ]
    lr = NS(schedulers=schedulers, get_metrics=lambda: current_learning_rates(schedulers))
    trainer = NS(
        engine=NS(num_completed_steps=1, model_parts=[model], optim=NS(lr_schedulers=lr)), dataloader=NS(mm=True)
    )
    phase = checkpoint.phase(trainer, schedule)
    assert phase["metrics"] == {"lr/KimiVLDistMuon": train.optimizer.muon_lr, "lr/AdamW": train.optimizer.lr}
    assert phase["next_lr"] == {k: v / 2 for k, v in phase["lr"].items()}
    with pytest.raises(ValueError):
        checkpoint._flex_members(groups, {"mini_dist_muon": {}})
    with pytest.raises(ValueError):
        checkpoint.contract(model, opts, 0, {"mini_dist_muon": {}, "recipe": schedule["recipe"]})
    for state in (
        {"momentum_buffer": param[:1]},
        {"momentum_buffer": param.bfloat16()},
        {"step": 1, "momentum_buffer": param},
    ):
        muon.state[param] = state
        with pytest.raises(ValueError):
            checkpoint.contract(model, opts, 1, schedule)
    muon.state[param] = {"momentum_buffer": torch.ones_like(param)}
    adam.state[model.norm.bias].pop("exp_avg_sq")
    with pytest.raises(ValueError):
        checkpoint.contract(model, opts, 1, schedule)
