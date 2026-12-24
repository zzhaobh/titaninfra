"""Tail trimming must preserve the complete packed policy and routing prefix."""

from dataclasses import dataclass, replace

import pytest
import torch

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.config import RLConfig
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.services.packed_trim import trim_rank_column
from titaninfra.rl.services.supervision import MessageMicrobatch


@dataclass(kw_only=True, slots=True)
class _CompactMicrobatch(MessageMicrobatch):
    # Optional compact payloads exercise the trim adapter independently of
    # TorchTitan 0.5.0, whose native microbatch has neither of these fields.
    generator_topk_token_ids: torch.Tensor
    generator_topk_logprobs: torch.Tensor


def _leaf(real):
    positions = torch.arange(8)
    padding = positions >= real
    positions[3:] -= 3
    loss = ~padding & (positions > 0)
    values = torch.randn(8)
    routes = torch.where(padding, -1, 3)[:, None, None].expand(-1, 2, 2).contiguous()
    return _CompactMicrobatch(
        input=torch.arange(8),
        labels=torch.arange(1, 9),
        positions=positions,
        padding_mask=padding,
        loss_token_counts=loss.sum().reshape(1),
        routing_token_counts=(~padding).sum().reshape(1),
        generator_logprobs=values,
        temperature=torch.ones(8),
        loss_mask=loss,
        advantages=values + 1,
        loss_weight=loss.float() * 0.5,
        block_ids=loss.to(torch.uint8),
        generator_topk_token_ids=torch.ones(int(loss.sum()), 3, dtype=torch.long),
        generator_topk_logprobs=torch.zeros(int(loss.sum()), 3),
        model_kwargs={
            "routed_experts": RoutedExpertsReplayInput(tensor=routes),
            "mrope_positions": positions[:, None].repeat(1, 3),
            "image_vision_bank_indices_T": torch.where(~padding & (positions == 1), 0, -1),
            "pixel_values": torch.ones(16, 6),
            "grid_thw": torch.tensor([[1, 4, 4]]),
        },
    )


def _trim(grid, rank, **kwargs):
    leaves = [leaf for group in grid for row in group for leaf in row]
    options = {
        "width": 8,
        "alignment": 2,
        "dp_rank": rank,
        "dp_degree": 2,
        "model_family": "inkling2_loop",
        "expect_r3": True,
        "global_loss_token_counts": sum(mb.loss_token_counts for mb in leaves),
        "global_routing_token_counts": sum(mb.routing_token_counts for mb in leaves),
    }
    return trim_rank_column(grid, **(options | kwargs))


def test_common_width_preserves_full_prefix_and_empty_rank_and_never_rebinds_host_fields():
    grid = [[(_leaf(0), _leaf(5))], [(_leaf(3), _leaf(1))], [(_leaf(0), _leaf(0))]]
    for rank in (0, 1):
        column, metrics = _trim(grid, rank)
        assert [row[0].input.shape for row in column] == [(6,), (4,), (2,)]
        assert metrics["packing/original_slots_per_rank"] == 24
        assert metrics["packing/executed_slots_per_rank"] == 12
        assert metrics["packing/non_padding_per_rank"] == (3, 6)[rank]
        assert metrics["packing/executed_padding_fraction"] == 1 - 9 / 24
        for i, (after,) in enumerate(column):
            before = grid[i][0][rank]
            width = len(after.input)
            assert before.input.shape == (8,)
            for key in (
                "input",
                "labels",
                "positions",
                "padding_mask",
                "generator_logprobs",
                "temperature",
                "loss_mask",
                "advantages",
                "loss_weight",
                "block_ids",
            ):
                assert torch.equal(getattr(after, key), getattr(before, key)[:width])
            for key in (
                "generator_topk_token_ids",
                "generator_topk_logprobs",
                "loss_token_counts",
                "routing_token_counts",
            ):
                assert getattr(after, key) is getattr(before, key)
            for key in ("pixel_values", "grid_thw"):
                assert after.model_kwargs[key] is before.model_kwargs[key]
            for key in ("mrope_positions", "image_vision_bank_indices_T"):
                assert torch.equal(after.model_kwargs[key], before.model_kwargs[key][:width])
            original = before.model_kwargs["routed_experts"].tensor
            assert original.shape == (8, 2, 2)
            assert torch.equal(after.model_kwargs["routed_experts"].tensor, original[:width])


def test_full_width_returns_original_leaf():
    a, b = _leaf(2), _leaf(7)
    column, metrics = _trim([[(a, b)]], 0)
    assert column[0][0] is a
    assert metrics["packing/executed_slots_per_rank"] == 8


@pytest.mark.parametrize("name", ["loss", "routing"])
def test_global_denominators_cannot_change(name):
    with pytest.raises(ValueError, match=f"global {name}"):
        _trim([[(_leaf(3), _leaf(0))]], 0, **{f"global_{name}_token_counts": torch.tensor([123])})


def test_remote_corruption_fails_before_consuming_local_column():
    other = _leaf(3)
    grid = [[(_leaf(1), other)]]
    other.model_kwargs["routed_experts"].tensor[-1] = 0
    with pytest.raises(ValueError, match="sentinel"):
        _trim(grid, 0)
    other.model_kwargs["routed_experts"].tensor[-1] = -1
    other.model_kwargs["image_vision_bank_indices_T"][-1] = 0
    with pytest.raises(ValueError, match="image placeholder"):
        _trim(grid, 0)
    with pytest.raises(ValueError, match="incomplete DP row"):
        _trim([[(_leaf(1),)]], 0)
    with pytest.raises(ValueError, match="routing counts disagree"):
        _trim([[(_leaf(1), replace(_leaf(2), routing_token_counts=torch.tensor([4])))]], 0)


def test_alignment_keeps_legacy_identity_and_never_reduces_the_rollout_budget(tmp_path):
    _assert_alignment_budget(build_config(tmp_path, saturated=True), width=32768, response=16384, ep=8)


def test_alignment_preserves_explicit_ep4_replay_budget(tmp_path):
    original = build_config(tmp_path, saturated=True, ep=4, context_tokens=8192, max_response_tokens=4096)
    _assert_alignment_budget(original, width=8192, response=4096, ep=4)


def _assert_alignment_budget(original, *, width, response, ep):
    config = original.model_dump()
    assert "packed_trim_alignment" not in config
    assert RLConfig(**config, packed_trim_alignment=None).model_dump_json() == original.model_dump_json()
    selected = RLConfig(**config, packed_trim_alignment=128)
    assert selected.train.seq_len == selected.generator.max_model_len == width
    assert selected.rollout.max_response_tokens == response
    assert selected.model.ep == selected.model.dp_shard == ep
    assert selected.model.dp_replicate == 8 // ep
    assert selected.generator == original.generator and selected.rollout == original.rollout
    # Half the window is valid for both recipes, including 16K for a 32K window.
    assert RLConfig(**config, packed_trim_alignment=width // 2).train.seq_len == width
    for invalid in (False, True, "128", 0, -1, 3, 4, 384, width * 2):
        with pytest.raises(ValueError, match="packed_trim_alignment"):
            RLConfig(**config, packed_trim_alignment=invalid)
    # DeepEP uses the full training width as its group stride even for shorter rows.
    deep = selected.model_copy(update={"model": {"ep_backend": "deepep"}})
    assert RLConfig.model_validate_json(deep.model_dump_json()) == deep
    assert deep.packed_trim_alignment == 128 and deep.train.seq_len == width
    assert deep.model.ep_backend == "deepep" and deep.algorithm.expert_replay.enabled
    with pytest.raises(ValueError, match="packed_trim_alignment.*QK-Clip"):
        deep.model_copy(update={"train": {"optimizer": {"muon_qk_clip_tau": 30.0}}})
    for section, overrides in (
        ("train", {"local_batch_size": 2}),
        ("train", {"optimizer": {**config["train"]["optimizer"], "muon_qk_clip_tau": 30.0}}),
        ("algorithm", {"loss_reduction": "sequence_mean"}),
        ("algorithm", {"tis": {}}),
    ):
        with pytest.raises(ValueError, match="packed_trim_alignment"):
            RLConfig.model_validate({**config, section: {**config[section], **overrides}, "packed_trim_alignment": 128})


def test_native_kimi_image_scatter_uses_renderer_and_preserves_the_complete_image():
    native = _leaf(3)
    native.input[1] = 163605
    native.model_kwargs = {
        "special_tokens": {"image_id": 163605, "video_id": 163605},
        "grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        "pixel_values": torch.ones(4, 3 * 14 * 14),
    }
    empty = replace(_leaf(0), model_kwargs={})
    grid = [[(native, empty)]]
    column, metrics = _trim(grid, 0, model_family="kimi_vl", expect_r3=False)
    image = column[0][0].preprocess_images()
    assert metrics["packing/executed_slots_per_rank"] == 4
    assert image.input.tolist() == [0, 163605, 2, 3]
    assert image.model_kwargs["pixel_values"] is native.model_kwargs["pixel_values"]
    assert image.model_kwargs["grid_thw"] is native.model_kwargs["grid_thw"]
    native.input[1] = 0
    native.input[7] = 163605
    with pytest.raises(ValueError, match="image placeholder"):
        _trim(grid, 1, model_family="kimi_vl", expect_r3=False)


def test_shadow_reuses_verified_trim_plans_and_preserves_finer_alignment(monkeypatch):
    from titaninfra.rl.diagnostics import packed_extent_adapter
    from titaninfra.rl.services import packed_trim

    grid = [[(_leaf(0), _leaf(5))], [(_leaf(0), _leaf(0))]]
    standalone = packed_extent_adapter.summarize_packed_grid(
        grid,
        dp_degree=2,
        ep_degree=2,
        alignment=2,
        expect_r3=True,
        model_family="inkling2_loop",
    )
    plans = []
    scans = []
    plan_grid_row = packed_trim.plan_grid_row

    def count_plan(row, **kwargs):
        scans.append(row)
        return plan_grid_row(row, **kwargs)

    monkeypatch.setattr(packed_trim, "plan_grid_row", count_plan)
    _, metrics = _trim(grid, 0, alignment=4, shadow_plans=plans)
    assert len(scans) == len(plans) == 2
    assert metrics["packing/executed_slots_per_rank"] == 12
    assert [plan.proposed_width for plan in plans] == [8, 4]

    def forbid_scan(*args, **kwargs):
        pytest.fail("shadow must summarize receipts without reading a tensor")

    monkeypatch.setattr(packed_extent_adapter, "plan_grid_row", forbid_scan)
    monkeypatch.setattr(packed_extent_adapter, "plan_packed_extent", forbid_scan)
    reused = packed_extent_adapter.summarize_validated_trim_plans(plans, dp_degree=2, ep_degree=2, alignment=2)
    assert reused == standalone
    assert [row["proposed_width"] for row in reused["rows"]] == [6, 2]


def test_failed_trim_does_not_publish_plans_to_shadow():
    plans = []
    with pytest.raises(ValueError, match="global routing"):
        _trim(
            [[(_leaf(3), _leaf(0))]],
            0,
            shadow_plans=plans,
            global_routing_token_counts=torch.tensor([123]),
        )
    assert plans == []


@pytest.mark.parametrize("shape", [(), (1,)])
def test_trim_preserves_scalar_and_single_depth_loss_receipts(shape):
    real, empty = _leaf(5), _leaf(0)
    leaves = tuple(replace(m, loss_token_counts=m.loss_token_counts.reshape(shape)) for m in (real, empty))
    column, _ = _trim([[leaves]], 0)
    trimmed = column[0][0]
    assert trimmed.loss_token_counts is leaves[0].loss_token_counts
    assert trimmed.loss_token_counts.shape == shape
    assert trimmed.loss_token_counts.item() == (trimmed.loss_mask & trimmed.generator_logprobs.isfinite()).sum().item()
    assert trimmed.routing_token_counts.tolist() == [5]


@pytest.mark.parametrize("field,total", [("loss", 2), ("routing", 3)])
@pytest.mark.parametrize("layout", ["matrix", "multiple", "empty"])
@pytest.mark.parametrize("global_count", [True, False])
def test_trim_rejects_non_policy_counts_even_when_first_value_matches(field, total, layout, global_count):
    invalid = {
        "matrix": torch.tensor([[total]]),
        "multiple": torch.tensor([total, 0]),
        "empty": torch.empty(0, dtype=torch.int64),
    }[layout]
    real = _leaf(3)
    key = f"{field}_token_counts"
    options = {}
    if global_count:
        options[f"global_{key}"] = invalid
    else:
        real = replace(real, **{key: invalid})
    with pytest.raises(ValueError, match=f"global {field}" if global_count else f"{key} has an unsupported shape"):
        _trim([[(real, _leaf(0))]], 1, **options)
