"""Tests for MoE auxiliary-loss load balancing (spec 2026-06-09)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ModelConfig


class TestConfigCoupling:
    def test_coeff_coupling_allowed(self):
        """Verify coeff coupling allowed."""

        cfg = make_test_model_config(
            name="deepseek_v3/16B",
            moe_load_balance_coeff=1e-3,
            moe_aux_loss_coeff=1e-4,
        )
        assert cfg.moe_load_balance_coeff == 1e-3
        assert cfg.moe_aux_loss_coeff == 1e-4

    def test_aux_loss_coeff_alone_ok(self):

        cfg = make_test_model_config(name="deepseek_v4/debugmodel", moe_aux_loss_coeff=1e-2)
        assert cfg.moe_aux_loss_coeff == 1e-2
        assert cfg.moe_load_balance_coeff is None

    def test_neither_set_ok(self):

        cfg = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")
        assert cfg.moe_aux_loss_coeff is None

    @pytest.mark.parametrize(
        "name",
        [
            "qwen3/30B-A3B_titaninfra",
            "qwen3_5/122B-A10B",
            "gpt_oss/20b_titaninfra",
            "gemma4/debugmodel",
            "kimi_vl/Kimi-VL-A3B",
            "kimi_k2_7/Kimi-VL-A3B",
            "kimi_k3/Kimi-K3",
        ],
    )
    @pytest.mark.parametrize("field", ["moe_load_balance_coeff", "moe_aux_loss_coeff"])
    def test_unsupported_coefficients_rejected_even_at_zero(self, name, field):
        model = make_test_model_config(name=name)
        assert ModelConfig.model_validate_json(model.model_dump_json()) == model
        with pytest.raises(ValidationError, match=rf"{field}=.*{model.family}"):
            make_test_model_config(name=name, **{field: 0.0})
        with pytest.raises(ValidationError, match=field):
            model.model_copy(update={field: 1e-3})
        assert model.moe_load_balance_coeff is model.moe_aux_loss_coeff is None

    def test_family_change_rechecks_aux_before_assignment_or_reload(self):
        model = make_test_model_config(name="deepseek_v3/16B", moe_aux_loss_coeff=1e-4)
        with pytest.raises(ValidationError, match="moe_aux_loss_coeff=.*inkling2_loop"):
            model.name = "inkling2_loop/Mini"
        assert model.name == "deepseek_v3/16B"
        with pytest.raises(ValidationError, match="moe_aux_loss_coeff=.*inkling2_loop"):
            ModelConfig.model_validate({**model.model_dump(), "name": "inkling2_loop/Mini"})


class TestPureCompute:
    def test_normalize_counts_sums_to_one(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import normalize_counts

        counts = torch.tensor([10.0, 30.0, 60.0, 0.0])
        f = normalize_counts(counts)
        assert torch.isclose(f.sum(), torch.tensor(1.0))
        assert torch.allclose(f, torch.tensor([0.1, 0.3, 0.6, 0.0]))

    def test_normalize_counts_uniform(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import normalize_counts

        counts = torch.full((8,), 5.0)
        f = normalize_counts(counts)
        assert torch.allclose(f, torch.full((8,), 1.0 / 8))

    def test_normalize_counts_all_zero_is_uniform(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import normalize_counts

        f = normalize_counts(torch.zeros(4))
        assert torch.allclose(f, torch.full((4,), 0.25))  # no NaN

    def test_balanced_routing_loss_is_one(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import compute_load_balancing_loss

        n = 8
        f_global = torch.full((n,), 1.0 / n)
        p_sum = torch.full((n,), 1.0 / n) * 100  # 100 tokens, uniform prob
        loss = compute_load_balancing_loss(p_sum, token_count=100, f_global=f_global, n_experts=n)
        assert torch.isclose(loss, torch.tensor(1.0), atol=1e-5)

    def test_collapsed_routing_loss_is_n(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import compute_load_balancing_loss

        n = 8
        f_global = torch.zeros(n)
        f_global[0] = 1.0
        p_sum = torch.zeros(n)
        p_sum[0] = 100.0  # all prob mass on expert 0
        loss = compute_load_balancing_loss(p_sum, token_count=100, f_global=f_global, n_experts=n)
        assert torch.isclose(loss, torch.tensor(float(n)), atol=1e-5)

    def test_matches_reference_implementation(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import compute_load_balancing_loss, normalize_counts

        torch.manual_seed(0)
        n, top_k, T = 8, 2, 64
        logits = torch.randn(T, n)
        probs = torch.softmax(logits, dim=-1)
        _, sel = torch.topk(probs, top_k, dim=-1)

        # Reference (sum-to-1 convention): f_i = count_i / (top_k * T), P_i = mean prob
        counts = torch.histc(sel.float().view(-1), bins=n, min=0, max=n)
        f_ref = counts / (top_k * T)
        p_ref = probs.mean(dim=0)
        ref_loss = n * (f_ref * p_ref).sum()

        f_global = normalize_counts(counts)  # == f_ref since counts sum to top_k*T
        p_sum = probs.sum(dim=0)
        got = compute_load_balancing_loss(p_sum, token_count=T, f_global=f_global, n_experts=n)
        assert torch.isclose(got, ref_loss, atol=1e-6)

    def test_gradient_flows_to_logits(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import compute_load_balancing_loss

        n, T = 8, 32
        logits = torch.randn(T, n, requires_grad=True)
        probs = torch.softmax(logits, dim=-1)
        p_sum = probs.sum(dim=0)  # grad-carrying
        f_global = torch.full((n,), 1.0 / n)  # detached weighting
        loss = compute_load_balancing_loss(p_sum, token_count=T, f_global=f_global, n_experts=n)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() > 0

    def test_f_global_detached(self):
        import torch

        from titaninfra.monitoring._moe_aux_compute import compute_load_balancing_loss

        n, T = 4, 16
        f_global = torch.full((n,), 1.0 / n, requires_grad=True)
        # p_sum carries grad so the loss is connected to the autograd graph and
        # backward() can run; f_global is the input under test.
        p_sum = torch.full((n,), float(T) / n, requires_grad=True)
        loss = compute_load_balancing_loss(p_sum, token_count=T, f_global=f_global, n_experts=n)
        loss.backward()
        # f_global must be treated as a constant: compute detaches it internally,
        # so no grad reaches it (stays None), while p_sum does receive grad.
        assert f_global.grad is None
        assert p_sum.grad is not None


class _FakeAuxSource:
    """Minimal stand-in for MoEAuxLossPlugin: returns a fixed grad-carrying scalar."""

    def __init__(self, value_tensor):
        self._v = value_tensor

    def compute_microbatch_aux_loss(self):
        return self._v


class TestLossFnAux:
    def test_weighted_ce_adds_aux(self):
        import torch

        from titaninfra.data.loss import WeightedCELoss

        # inner CE (3-arg upstream contract) that returns a known sum tuple
        def inner(pred, labels, gvt=None):
            return torch.tensor(5.0), {}

        loss_fn = WeightedCELoss(inner)
        aux_val = torch.tensor(2.0, requires_grad=True)
        loss_fn.set_aux_loss_source(_FakeAuxSource(aux_val))

        pred = torch.zeros(1, 2, 4)
        labels = torch.full((1, 2), -100)
        out, _ = loss_fn(pred, labels)
        assert torch.isclose(out, torch.tensor(7.0))

    def test_weighted_ce_no_aux_source_unchanged(self):
        import torch

        from titaninfra.data.loss import WeightedCELoss

        def inner(pred, labels, gvt=None):
            return torch.tensor(5.0), {}

        loss_fn = WeightedCELoss(inner)
        pred = torch.zeros(1, 2, 4)
        labels = torch.full((1, 2), -100)
        out, _ = loss_fn(pred, labels)
        assert torch.isclose(out, torch.tensor(5.0))


class TestPlugin:
    def test_chunked_aux(self):
        import copy
        from unittest.mock import patch

        import torch
        from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

        from titaninfra.config import BlockMetricsConfig
        from titaninfra.data.block_metrics import BlockWindow
        from titaninfra.data.loss import WeightedCELoss
        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        torch.manual_seed(23)
        labels = torch.tensor([-100] * 8 + [0, 1, 2, 3, 1, 2, 3, 0])
        weights = torch.tensor([0.0] * 8 + [1.0, 0.25, 2.0, 1.0] * 2)
        denom = torch.tensor(37)
        base = self._make_fake_model(1, 4, 4, 2)
        head = torch.nn.Linear(4, 5, bias=False)
        inputs = torch.randn(16, 4)

        def execute(chunks, weighted):
            router = copy.deepcopy(base)
            projection = copy.deepcopy(head)
            plugin = MoEAuxLossPlugin(model_parts=[router], coeff=0.13, aux_scope="global")
            plugin.set_step_scale(gvt=37.0, gas=2)
            plugin._f_global[0].copy_(torch.tensor([0.7, 0.1, 0.1, 0.1]))
            x = inputs.clone().requires_grad_()
            hidden = x.tanh()
            router(hidden)
            kwargs = dict(loss_weights=weights, block_type_ids=labels.ne(-100).byte()) if weighted else {}
            window = BlockWindow(BlockMetricsConfig(enabled=True))
            if chunks:
                native = ChunkedLossWrapper.Config(num_chunks=chunks, loss_fn=CrossEntropyLoss.Config()).build()
                native.set_lm_head(projection)
                loss_fn = WeightedCELoss(native)
                loss_fn.set_aux_loss_source(plugin)
                with (
                    patch.object(
                        plugin, "compute_microbatch_aux_loss", wraps=plugin.compute_microbatch_aux_loss
                    ) as compute,
                    window.capture(),
                ):
                    value, _ = loss_fn(hidden, labels, denom, **kwargs)
                    compute.assert_called_once_with()
                assert x.grad is None and router.layers["0"].feed_forward.router.gate.weight.grad is None
            else:
                ce = torch.nn.functional.cross_entropy(projection(hidden), labels, reduction="none")
                value = ((ce * weights if weighted else ce).sum() + plugin.compute_microbatch_aux_loss()) / denom
            value.backward()
            gate = router.layers["0"].feed_forward.router.gate.weight.grad
            assert gate.abs().sum() > 0
            plugin.remove_hooks()
            if weighted and chunks:
                stats = window.flush()
                assert stats["tokens_block/text"] == 8
                expected_ce = torch.nn.functional.cross_entropy(head(inputs.tanh()), labels, reduction="sum")
                torch.testing.assert_close(torch.tensor(stats["loss_block/text"]), expected_ce.detach() / 8)
            return value.detach(), x.grad, projection.weight.grad, gate

        for weighted in (True, False):
            expected = execute(0, weighted)
            for chunks in (1, 2, 8):
                torch.testing.assert_close(execute(chunks, weighted), expected)

    def _make_fake_model(self, n_layers, n_experts, dim, top_k, device="cpu"):
        import torch
        from torch import nn

        class FakeRouter(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(dim, n_experts, bias=False)
                self.top_k = top_k
                self.num_experts = n_experts
                self.score_func = nn.Softmax(dim=-1)
                self.register_buffer("tokens_per_expert_E", torch.zeros(n_experts))

            def forward(self, x):
                scores = self.score_func(self.gate(x))
                _, sel = torch.topk(scores, top_k, dim=-1)
                routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, sel, True)
                return scores.gather(-1, sel), sel, routing_map

        class FakeMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = FakeRouter()

            def forward(self, x):
                return self.router(x)[0]

        class FakeBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.feed_forward = FakeMoE()

            def forward(self, x):
                self.feed_forward(x)
                return x

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleDict({str(i): FakeBlock() for i in range(n_layers)})

            def get_submodule(self, target):
                return self.layers

            def forward(self, x):
                for b in self.layers.values():
                    b(x)
                return x

        return FakeModel().to(device)

    def test_plugin_no_moe_noop(self):
        from torch import nn

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        class Dense(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleDict({"0": nn.Linear(4, 4)})

            def get_submodule(self, target):
                return self.layers

        plugin = MoEAuxLossPlugin(model_parts=[Dense()], coeff=1e-2)
        assert plugin.has_moe is False
        out = plugin.compute_microbatch_aux_loss()
        assert float(out) == 0.0
        plugin.reduce_and_cache_counts(loss_pg=None)

    def test_first_step_uniform_f_global(self):
        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        model = self._make_fake_model(n_layers=2, n_experts=8, dim=16, top_k=2)
        plugin = MoEAuxLossPlugin(model_parts=[model], coeff=1.0)
        assert plugin.has_moe is True
        for f in plugin._f_global:
            assert torch.allclose(f, torch.full((8,), 1.0 / 8))

    def test_aux_loss_grad_flows_to_gate(self):
        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        model = self._make_fake_model(n_layers=1, n_experts=8, dim=16, top_k=2)
        plugin = MoEAuxLossPlugin(model_parts=[model], coeff=1.0)
        plugin.set_step_scale(gvt=64.0, gas=1)

        x = torch.randn(64, 16)
        # A uniform stale fraction has constant loss for every softmax.
        plugin._f_global[0].copy_(torch.arange(1, 9) / 36)
        model(x)
        aux = plugin.compute_microbatch_aux_loss()
        assert aux.requires_grad
        aux.backward()
        gate_w = model.layers["0"].feed_forward.router.gate.weight
        assert gate_w.grad is not None and gate_w.grad.abs().sum() > 0

    def test_compute_clears_microbatch_buffers(self):
        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        model = self._make_fake_model(n_layers=1, n_experts=8, dim=16, top_k=2)
        plugin = MoEAuxLossPlugin(model_parts=[model], coeff=1.0)
        plugin.set_step_scale(gvt=64.0, gas=1)

        x = torch.randn(64, 16)
        model(x)
        _ = plugin.compute_microbatch_aux_loss()
        again = plugin.compute_microbatch_aux_loss()
        assert float(again) == 0.0

    def test_reduce_single_rank_updates_f_global(self):
        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        model = self._make_fake_model(n_layers=1, n_experts=8, dim=16, top_k=2)
        plugin = MoEAuxLossPlugin(model_parts=[model], coeff=1.0)
        plugin.set_step_scale(gvt=64.0, gas=1)

        x = torch.randn(64, 16)
        model(x)
        _ = plugin.compute_microbatch_aux_loss()
        plugin.reduce_and_cache_counts(loss_pg=None)
        f = plugin._f_global[0]
        assert torch.isclose(f.sum(), torch.tensor(1.0), atol=1e-5)

    def test_collect_returns_aux_scalar(self):
        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        # Seed for determinism — value must not depend on sibling-test RNG state.
        torch.manual_seed(0)
        n_experts = 8
        model = self._make_fake_model(n_layers=1, n_experts=n_experts, dim=16, top_k=2)
        plugin = MoEAuxLossPlugin(model_parts=[model], coeff=1.0)
        plugin.set_step_scale(gvt=64.0, gas=1)
        x = torch.randn(64, 16)
        model(x)
        _ = plugin.compute_microbatch_aux_loss()
        metrics = plugin.collect(step=10, trainer=None)
        assert "moe/aux_loss" in metrics
        # Unscaled L_aux ∈ [1, N_experts]. On step 1, f_global is uniform 1/N so
        # L_aux = Σ P_i = 1.0 in exact arithmetic; float32 softmax summation may
        # land a hair below 1.0, so allow a small tolerance on the lower bound.
        assert 1.0 - 1e-4 <= metrics["moe/aux_loss"] <= n_experts + 1e-4

    @pytest.mark.parametrize("target", ["log_async", "log"])
    def test_local_aux_metric_tracks_only_the_current_step(self, monkeypatch, target):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import torch

        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin
        from titaninfra.utils.metrics_plugin import inject_metrics_plugins

        model = self._make_fake_model(n_layers=1, n_experts=2, dim=2, top_k=1)
        with torch.no_grad():
            model.layers["0"].feed_forward.router.gate.weight.copy_(torch.eye(2))
        plugin = MoEAuxLossPlugin([model], coeff=0.125, aux_scope="sequence")
        sink = Mock()
        processor = SimpleNamespace(**{target: sink})
        inject_metrics_plugins(SimpleNamespace(metrics_processor=processor), [plugin])

        def observe(score, *, padding=False):
            plugin.set_positions(torch.tensor([0, 1]), torch.full((2,), padding))
            model(torch.tensor([[score, 0.0]] * 2))
            plugin.compute_microbatch_aux_loss()

        def log(step):
            def unexpected(*args, **kwargs):
                pytest.fail("Unexpected host scalar read or distributed reduction")

            with monkeypatch.context() as guard:
                guard.setattr(torch.distributed, "all_reduce", unexpected)
                if target == "log_async":
                    guard.setattr(torch.Tensor, "__float__", unexpected)
                    guard.setattr(torch.Tensor, "item", unexpected)
                getattr(processor, target)(step, 0.0, 0.0, 0.0)
            return sink.call_args.args[4]

        plugin.set_step_scale(gvt=8, gas=1)
        observe(5.0)  # No log on this step.
        plugin.set_step_scale(gvt=37, gas=2)
        observe(0.0)
        observe(2.0)
        pending = log(2)["moe/aux_loss"]
        if target == "log_async":
            assert isinstance(pending, torch.Tensor) and pending.ndim == 0 and not pending.requires_grad
        else:
            assert isinstance(pending, float)

        plugin.set_step_scale(gvt=8, gas=1)
        observe(0.0, padding=True)
        assert log(3)["moe/aux_loss"] == 0.0
        # The previous pending value survives a new step with a different GAS.
        torch.testing.assert_close(torch.as_tensor(pending), 0.5 + torch.tensor(2.0).sigmoid())
        plugin.set_step_scale(gvt=8, gas=1)
        assert log(4) == {}
        plugin.remove_hooks()


class TestEngineWiring:
    @staticmethod
    def _engine(monkeypatch, family, coeff, *, chunked=False, native=False, use_scores=False):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import torch
        from torch import nn
        from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
        from torchtitan.models.common import HiMidLoLinear, Sigmoid, SqrtSoftplus

        from titaninfra.engine._pretrain_helpers import _build_loss_config, build_and_inject_data_metrics
        from titaninfra.engine.train_step import TitanInfraTrainingEngine
        from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
        from titaninfra.models.deepseek_v4.router import DeepSeekV4Router

        v4 = family == "deepseek_v4"
        model = make_test_model_config(name=f"{family}/debugmodel", moe_aux_loss_coeff=coeff)
        train = make_test_train_config(
            data_loading="full_preload", chunked_loss=chunked, loss_num_chunks=2 if chunked else 1
        )
        gate = HiMidLoLinear.Config(in_features=16, out_features=8, bias=False)
        router_config = (
            DeepSeekV4Router.Config(
                gate=gate,
                num_experts=8,
                top_k=2,
                score_func=SqrtSoftplus.Config(),
                n_hash_layers=1,
                vocab_size=32,
            )
            if v4
            else DeepSeekV3Router.Config(gate=gate, num_experts=8, top_k=2, score_func=Sigmoid.Config())
        )
        router = router_config.build()
        router.init_states(buffer_device=torch.device("cpu"))
        if native:
            router.aux_loss = nn.Identity()
        projection = nn.Linear(16, 5, bias=False)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleDict({"0": nn.Module()})
                self.layers["0"].feed_forward = nn.Module()
                self.layers["0"].feed_forward.router = router

            def forward(self, x, *, positions, padding_mask):
                kwargs = {"input_ids_T": torch.arange(len(x))} if v4 else {}
                scores, self.selected, mapping = router(x, padding_mask_T=padding_mask, **kwargs)
                assert mapping.dtype == torch.bool
                if use_scores:
                    x = x + scores[:, :1]
                return x if chunked else projection(x)

        # Keep the pinned non-PP forward/backward body and native loss builder.
        engine = TitanInfraTrainingEngine.__new__(TitanInfraTrainingEngine)
        engine.parallelism_context = SimpleNamespace(
            dp_shard=2,
            dp_replicate=2,
            get_optional_mesh=lambda _: None,
            activate_spmd=lambda **_: nullcontext(),
        )
        engine.config = SimpleNamespace(debug=SimpleNamespace(spmd_typechecking=False))
        engine.model_parts = [Model()]
        engine.loss_fn = _build_loss_config(train, ChunkedLossWrapper, CrossEntropyLoss).build()
        if chunked:
            engine.loss_fn.set_lm_head(projection)
        monkeypatch.setattr("titaninfra.utils.metrics_plugin.inject_metrics_plugins", lambda *args: None)
        build_and_inject_data_metrics(SimpleNamespace(engine=engine), train, [], model)
        return engine, router, projection

    def test_partial_documents_do_not_join_across_rows_or_padding(self, monkeypatch):
        import torch

        engine, _, _ = self._engine(monkeypatch, "deepseek_v3", 0.13)
        plugin = engine._moe_aux_plugin
        plugin.set_positions(torch.tensor([[5, 6, 7, 8], [9, 10, -1, 17]]))
        assert plugin._build_seq_ids().tolist() == [0, 0, 0, 0, 1, 1, -1, 2]
        plugin.remove_hooks()

    @pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4"])
    def test_activation_checkpoint_keeps_the_same_router_gradients(self, monkeypatch, family):
        import torch
        import torch_remat as remat

        torch.manual_seed(71)
        engine, router, _ = self._engine(monkeypatch, family, 0.13, use_scores=True)
        plugin = engine._moe_aux_plugin
        plugin.set_step_scale(gvt=1, gas=1)
        inputs = torch.randn(8, 16)
        pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        padding = torch.arange(8) >= 6
        calls = []

        def block(x):
            calls.append(remat.is_recomputing())
            y = engine.model_parts[0](x, positions=pos, padding_mask=padding)
            # A downstream activation must see the same saved-tensor order.
            return y.sin().square()

        def gradient(forward):
            router.tokens_per_expert_E.zero_()
            x = inputs.detach().requires_grad_()
            plugin.set_positions(pos, padding)
            loss = forward(x).sum() + plugin.compute_microbatch_aux_loss()
            result = torch.autograd.grad(loss, (x, router.gate.weight))
            selected = engine.model_parts[0].selected[~padding].flatten()
            counts = torch.bincount(selected.long(), minlength=8)
            torch.testing.assert_close(router.tokens_per_expert_E, counts.float())
            assert result[1].abs().sum() > 0
            assert all(c is None for c in plugin._captures)
            return (loss.detach(), *result)

        expected = gradient(block)
        actual = gradient(remat.checkpoint(region_name="router_aux")(block))
        assert calls == [False, False, True]
        torch.testing.assert_close(actual, expected)
        plugin.remove_hooks()

    @pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4"])
    def test_archive_requires_the_installed_document_loss(self, monkeypatch, family):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from titaninfra.config import ModelConfig
        from titaninfra.monitoring.ordinary import OrdinaryRunOutput

        model = make_test_model_config(name=f"{family}/debugmodel", moe_aux_loss_coeff=0.13)
        fields = model.model_dump(mode="json")
        for default in (None, 0.0):
            quiet = {**fields, "moe_aux_loss_coeff": default}
            assert ModelConfig.from_manifest(quiet).moe_aux_loss_coeff == default
        with pytest.raises(ValueError, match="moe_aux_loss_coeff"):
            ModelConfig.from_manifest(fields)

        engine, _, _ = self._engine(monkeypatch, family, 0.13)
        output = SimpleNamespace(_model=model, trainer=SimpleNamespace(engine=engine), state={}, persist=Mock())
        OrdinaryRunOutput.record_loss_execution(output)
        output.persist.assert_called_once()
        proof = output.state["model_execution"]
        assert ModelConfig.from_manifest(fields, model_execution=proof) == model
        assert proof["moe_aux_loss_coeff"] == 0.13
        with pytest.raises(ValueError, match="moe_aux_loss_coeff"):
            ModelConfig.from_manifest({**fields, "moe_aux_loss_coeff": 0.15}, model_execution=proof)
        engine.loss_fn.set_aux_loss_source(None)
        output.state = {}
        with pytest.raises(ValueError, match="moe_aux_loss_coeff"):
            OrdinaryRunOutput.record_loss_execution(output)
        assert not output.state
        engine._moe_aux_plugin.remove_hooks()

    @pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4"])
    @pytest.mark.parametrize("chunked", [False, True])
    def test_real_loss_and_router_gradients(self, monkeypatch, family, chunked):
        import torch
        from torch.nn import functional as F

        torch.manual_seed(31)
        engine, router, projection = self._engine(monkeypatch, family, 0.13, chunked=chunked)
        plugin = engine._moe_aux_plugin
        plugin.set_step_scale(gvt=37, gas=2)
        x = torch.randn(8, 16, requires_grad=True)
        labels = torch.tensor([1, -100, 2, 0, 4, 1, -100, -100])
        # Unequal document lengths, an unsupervised token and a filler row
        # whose positions reset to zero independently of real documents.
        value = engine._non_pp_forward_backward_microbatch(
            inputs=x,
            labels=labels,
            model_kwargs={
                "positions": torch.tensor([0, 1, 0, 1, 2, 3, 0, 1]),
                "padding_mask": torch.arange(8) >= 6,
            },
            loss_kwargs={"global_loss_token_counts": torch.tensor(37)},
        )
        ref_x = x.detach().requires_grad_()
        weight = router.gate.weight.detach().requires_grad_()
        gate = F.linear(ref_x, weight)
        scores = F.softplus(gate).sqrt() if family == "deepseek_v4" else gate.sigmoid()
        p = scores / scores.sum(-1, keepdim=True)
        ids = engine.model_parts[0].selected
        terms = []
        for doc in (slice(0, 2), slice(2, 6)):
            counts = F.one_hot(ids[doc], num_classes=8).float().mean((0, 1))
            terms.append(8 * (counts * p[doc].mean(0)).sum())
        aux = torch.stack(terms).mean()
        ref_ce = F.cross_entropy(projection(ref_x), labels, reduction="sum")
        expected = ref_ce / 37 + 0.13 * aux / (2 * 2 * 2)
        x_grad, gate_grad = torch.autograd.grad(expected, (ref_x, weight))
        assert gate_grad.abs().sum() > 0
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(router.gate.weight.grad, gate_grad)
        torch.testing.assert_close(x.grad, x_grad)
        assert plugin.collect(1, None)["moe/aux_loss"] == pytest.approx(aux.item())
        assert not plugin._step_count_accum[0].any()
        plugin.remove_hooks()
        assert not router._forward_hooks and not router.gate._forward_hooks

    @pytest.mark.parametrize("coeff", [None, 0.0])
    def test_no_aux_is_the_unwrapped_native_loss(self, monkeypatch, coeff):
        from torchtitan.components.loss import CrossEntropyLoss

        engine, router, _ = self._engine(monkeypatch, "deepseek_v3", coeff)
        assert isinstance(engine.loss_fn, CrossEntropyLoss)
        assert engine._moe_aux_plugin is None
        assert not router._forward_hooks and not router.gate._forward_hooks

    def test_duplicate_native_term_is_rejected(self, monkeypatch):
        with pytest.raises(ValueError, match="duplicate the native router"):
            self._engine(monkeypatch, "deepseek_v3", 0.1, native=True)

    def test_missing_positions_never_falls_back_to_global(self, monkeypatch):
        import torch

        engine, _, _ = self._engine(monkeypatch, "deepseek_v3", 0.1)
        plugin = engine._moe_aux_plugin
        with pytest.raises(ValueError, match="requires document positions"):
            plugin.set_positions(None)
        plugin.set_positions(torch.tensor([4, 5, -1, 1, 0, 1]))
        torch.testing.assert_close(plugin._build_seq_ids(), torch.tensor([0, 0, -1, 1, 2, 2]))
        with pytest.raises(RuntimeError, match="Missing per-document"):
            plugin.compute_microbatch_aux_loss()


class TestExecution:
    @pytest.mark.parametrize("graph", ["auto", "off", "per_group", "all_groups"])
    def test_aux_requires_eager(self, graph):
        from titaninfra.config._execution import resolve_execution

        train = make_test_train_config(data_loading="full_preload", accelerator_graph=graph)
        model = make_test_model_config(name="deepseek_v3/16B", moe_aux_loss_coeff=1e-4)
        if graph in ("per_group", "all_groups"):
            with pytest.raises(ValueError, match="accelerator_graph.*moe_aux_loss_coeff"):
                resolve_execution(train, model)
        else:
            assert resolve_execution(train, model).mode == "off"
        if graph == "auto":
            assert resolve_execution(train, model.model_copy(update={"moe_aux_loss_coeff": 0.0})).mode == "all_groups"

    @pytest.mark.parametrize("setting", ["grain", "pp", "tp", "cp", "mtp"])
    def test_unsupported_objective_rejected_even_without_capture(self, setting):
        from types import SimpleNamespace

        from titaninfra.config._execution import resolve_execution

        kwargs = {setting: 2} if setting in ("pp", "tp", "cp") else {}
        model = make_test_model_config(name="deepseek_v3/16B", moe_aux_loss_coeff=1e-4, **kwargs)
        train = make_test_train_config(
            data_loading="streaming" if setting == "grain" else "full_preload",
            accelerator_graph="off",
        )
        spec = SimpleNamespace(mtp_layers=[object()] if setting == "mtp" else [])
        with pytest.raises(ValueError, match="moe_aux_loss_coeff.*full_preload"):
            resolve_execution(train, model, model_spec=spec)

    @pytest.mark.parametrize("coeff", [0.0, 1e-4])
    def test_rl_rejects_explicit_coeff_even_without_replay(self, coeff):
        from tests.rl.test_trainer_service import _config, _train

        model = make_test_model_config(name="deepseek_v3/16B")
        recipe = _config(model=model, train=_train(freeze_params=(), accelerator_graph="off"))
        assert not recipe.algorithm.expert_replay.enabled
        archived = recipe.model_dump(mode="json")
        assert type(recipe).model_validate(archived).model.moe_aux_loss_coeff is None
        archived["model"]["moe_aux_loss_coeff"] = coeff
        with pytest.raises(ValidationError, match="RL.*moe_aux_loss_coeff"):
            type(recipe).model_validate(archived)
