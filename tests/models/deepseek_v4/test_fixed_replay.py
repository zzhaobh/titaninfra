"""Internal V4 fixed-action tests. CPU captures cannot qualify an RL worker."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

pytest.importorskip("torchtitan.models.common.moe")

from tests.models.deepseek_v4.test_released_runtime import _cpu_grouped_mm  # noqa: E402
from titaninfra.config import ExpertReplayConfig  # noqa: E402
from titaninfra.models.deepseek_v4 import build_model_config, enable_mtp, model_registry  # noqa: E402
from titaninfra.models.expert_replay.router import DeepSeekV4ReplayRouter  # noqa: E402
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput  # noqa: E402
from titaninfra.rl.expert_replay.engine import replay_microbatch  # noqa: E402
from titaninfra.rl.expert_replay.state import ReplayState, activate_replay, current_replay_state  # noqa: E402
from titaninfra.rl.expert_replay.transform import _apply_v4_fixed_replay_transform  # noqa: E402


def _spec():
    return build_model_config("debugmodel", seq_len=128, indexer_loss_coeff=0)


def _forward(model, tokens):
    positions = torch.arange(len(tokens))
    return model(tokens, positions=positions, attention_metadata=model._get_attention_metadata(positions))


def _observe(model, records):
    def capture(module, args, output):
        scores, order, _ = output
        records.append((module.layer_id, order.detach().clone(), scores.detach().clone()))

    return [block.feed_forward.router.register_forward_hook(capture) for block in model.layers.values()]


def test_four_actual_layers_replay_captured_actions_and_live_gate_gradients(monkeypatch):
    # As in the loaded forward control, CPU replaces only grouped GEMM.
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(188)
        spec = _spec()
        fixed = deepcopy(spec)
        slots = _apply_v4_fixed_replay_transform(fixed, ExpertReplayConfig.from_model_config(spec))
        assert slots == (0, 1, 2, 3)
        native, replay = spec.build(), fixed.build()
        for model in (native, replay):
            model.init_states(buffer_device=torch.device("cpu"))
        for depth in (2, 3):
            native.layers[str(depth)].feed_forward.expert_bias_E.copy_(torch.tensor([40.0, 30.0, 20.0, 10.0]))
        replay.load_state_dict(native.state_dict())
        tokens = (7 * torch.arange(128) + 1) % 127
        captured, observed = [], []
        handles = [*_observe(native, captured), *_observe(replay, observed)]
        try:
            baseline = _forward(native, tokens)
            assert [layer for layer, _, _ in captured] == list(slots)
            routes = torch.stack([order for _, order, _ in captured], dim=1).short()
            for index in slots:
                router = replay.layers[str(index)].feed_forward.router
                assert type(router) is DeepSeekV4ReplayRouter
                if index < 2:
                    assert torch.equal(router.tid2eid[tokens], routes[:, index])
                else:
                    # Current native selection now differs in set and order.
                    # The learned gate scores themselves have not changed.
                    replay.layers[str(index)].feed_forward.expert_bias_E.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
            kwargs = {"routed_experts": RoutedExpertsReplayInput(routes)}
            with replay_microbatch(tokens, kwargs, slots):
                actual = _forward(replay, tokens)
                state = current_replay_state()
                assert state.consumed_layer_indices == slots
                assert state.native_route_rows == 4 * len(tokens)
                assert state.native_mismatch_rows == 2 * len(tokens)
                torch.nn.functional.cross_entropy(actual, tokens + 1).backward()
            assert current_replay_state() is None
            torch.nn.functional.cross_entropy(baseline, tokens + 1).backward()
        finally:
            for handle in handles:
                handle.remove()
        torch.testing.assert_close(actual.log_softmax(-1), baseline.log_softmax(-1))
        for source, target in zip(captured, observed, strict=True):
            assert target[0] == source[0]
            assert torch.equal(target[1], source[1])
            torch.testing.assert_close(target[2], source[2])
            index = str(target[0])
            gradient = replay.layers[index].feed_forward.router.gate.weight.grad
            reference = native.layers[index].feed_forward.router.gate.weight.grad
            assert gradient is not None and torch.isfinite(gradient).all() and gradient.count_nonzero()
            torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize(
    "failure, error",
    [
        ("legacy", "released layout"),
        ("disabled", "enabled ExpertReplayConfig"),
        ("mtp", "MTP"),
        ("loop", "loop"),
        ("dense", "every physical layer"),
        ("truncated", "one route slot"),
        ("off_by_one", "ordered router topology"),
        ("hash_boundary", "ordered router topology"),
        ("unordered", "ordered router topology"),
        ("router_aux", "auxiliary losses"),
        ("dispatch_width", "ordered router topology"),
        ("alias", "every physical layer|ordered router topology"),
        ("repeat", "native DeepSeekV4Router"),
    ],
)
def test_fixed_replay_rejects_non_original_topology_before_mutation(failure, error):
    spec = _spec()
    replay = ExpertReplayConfig.from_model_config(spec)
    last = spec.layers[-1].feed_forward
    if failure == "legacy":
        spec = model_registry("debugmodel")
    elif failure == "disabled":
        replay = ExpertReplayConfig.from_model_config(spec, enabled=False)
    elif failure == "mtp":
        spec = enable_mtp(spec)
    elif failure == "loop":
        replay = replay.model_copy(update={"loop_start": 1, "loop_end": 3, "loop_passes": 2})
    elif failure == "dense":
        spec.layers[0].feed_forward = model_registry("debugmodel").layers[0].feed_forward
    elif failure == "truncated":
        spec.layers.pop()
    elif failure == "off_by_one":
        last.router = replace(last.router, layer_id=2)
    elif failure == "hash_boundary":
        last.router = replace(last.router, n_hash_layers=1)
    elif failure == "unordered":
        last.router = replace(last.router, ordered_topk=False)
    elif failure == "router_aux":
        last.router.aux_loss = object()
    elif failure == "dispatch_width":
        last.routed_experts.token_dispatcher.top_k = 2
    elif failure == "alias":
        last.router = spec.layers[0].feed_forward.router
    elif failure == "repeat":
        _apply_v4_fixed_replay_transform(spec, replay)
    before = [getattr(b.feed_forward, "router", None) for b in spec.layers]
    with pytest.raises(ValueError, match=error):
        _apply_v4_fixed_replay_transform(spec, replay)
    for block, original in zip(spec.layers, before, strict=True):
        assert getattr(block.feed_forward, "router", None) is original


@pytest.fixture
def capture():
    spec = _spec()
    native = [layer.feed_forward.router.build() for layer in spec.layers]
    slots = _apply_v4_fixed_replay_transform(spec, ExpertReplayConfig.from_model_config(spec))
    routers = [layer.feed_forward.router.build() for layer in spec.layers]
    tokens = torch.tensor([1, 17, 11, 17])
    x = torch.randn(len(tokens), spec.dim)
    with torch.no_grad():
        recorded = []
        for index, (source, target) in enumerate(zip(native, routers, strict=True)):
            source.init_states(buffer_device=torch.device("cpu"))
            if source.hash:
                source.tid2eid.copy_((torch.arange(spec.vocab_size)[:, None] + torch.arange(3) + index) % 4)
            target.load_state_dict(source.state_dict())
            recorded.append(source(x, input_ids_T=tokens)[1])
    return slots, routers, tokens, x, torch.stack(recorded, dim=1).short()


def test_no_fallback_on_missing_actions_or_unconsumed_layer(capture):
    slots, routers, tokens, x, routes = capture
    with pytest.raises(RuntimeError, match="active expert replay state"):
        routers[0](x, input_ids_T=tokens)
    with pytest.raises(RuntimeError, match="no 'routed_experts'"), replay_microbatch(tokens, {}, slots):
        pytest.fail("missing capture entered model")
    with (
        pytest.raises(RuntimeError, match="closure violated"),
        replay_microbatch(tokens, {"routed_experts": RoutedExpertsReplayInput(routes)}, slots),
    ):
        routers[0](x, input_ids_T=tokens)
    assert current_replay_state() is None


@pytest.mark.parametrize(
    "failure, error",
    [
        ("hash_order", "tid2eid"),
        ("table_dtype", "integer tid2eid"),
        ("token", "tid2eid"),
        ("no_tokens", "input_ids_T"),
        ("token_range", "invalid token"),
        ("out_of_order", "absolute layer order"),
        ("missing", "capture/padding mismatch"),
        ("spurious_mask", "capture/padding mismatch"),
        ("extra_column", "one route column"),
        ("duplicate", "distinct expert IDs"),
        ("all_zero", "distinct expert IDs"),
    ],
)
def test_failed_checks_do_not_consume_a_visit(capture, failure, error):
    slots, routers, tokens, x, routes = capture
    mask = torch.zeros(len(x), dtype=torch.bool)
    target = 0
    if failure == "hash_order":
        routes[0, 0] = routes[0, 0].flip(0)
    elif failure == "table_dtype":
        routers[0].tid2eid = routers[0].tid2eid.float()
    elif failure == "token":
        tokens[0] += 1
    elif failure == "no_tokens":
        tokens = None
    elif failure == "token_range":
        tokens[0] = -1
    elif failure == "out_of_order":
        target = 1
    elif failure == "missing":
        routes[0, 0] = -1
    elif failure == "spurious_mask":
        mask[0] = True
    elif failure == "extra_column":
        routes = torch.cat([routes, routes[:, :1]], dim=1)
    elif failure in ("duplicate", "all_zero"):
        target = 2
        if failure == "duplicate":
            routes[0, 2, 0] = routes[0, 2, 1]
        else:
            routes[0, 2] = 0
    state = ReplayState(routes, slots, compare_native_routes=False)
    with activate_replay(state):
        if target == 2:
            for router in routers[:2]:
                router(x, input_ids_T=tokens)
        before = state.consumed_layer_indices
        with pytest.raises(ValueError, match=error):
            routers[target](x, input_ids_T=tokens, padding_mask_T=mask)
        assert state.consumed_layer_indices == before


def test_padding_is_explicit_and_learned_slots_preserve_order_with_live_scores(capture):
    slots, routers, tokens, x, routes = capture
    padding = torch.tensor([False, False, False, True])
    routes[-1] = -1
    state = ReplayState(routes, slots, compare_native_routes=False)
    with activate_replay(state):
        for index, router in enumerate(routers):
            if not router.hash:
                with torch.no_grad():
                    router.gate.weight.mul_(-1)
            weights, ids, _ = router(x, input_ids_T=tokens, padding_mask_T=padding)
            assert torch.equal(ids[:-1], routes[:-1, index])
            live = router.score_func(router.gate(x))
            if not router.hash:
                assert torch.equal(ids[-1], live[-1].topk(3).indices)
            expected = live.gather(1, ids) * router.route_scale
            torch.testing.assert_close(weights, expected)
            grad = torch.autograd.grad(weights.sum(), router.gate.weight)[0]
            ref = torch.autograd.grad(expected.sum(), router.gate.weight)[0]
            torch.testing.assert_close(grad, ref)
    assert state.all_layers_consumed()
