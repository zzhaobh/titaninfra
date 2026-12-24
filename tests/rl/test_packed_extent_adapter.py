import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.diagnostics.packed_extent_adapter import summarize_packed_grid


@dataclass
class Leaf:
    input: torch.Tensor
    labels: torch.Tensor
    positions: torch.Tensor
    padding_mask: torch.Tensor
    loss_mask: torch.Tensor
    generator_logprobs: torch.Tensor
    temperature: torch.Tensor
    advantages: torch.Tensor
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor
    model_kwargs: dict
    generator_topk_token_ids: torch.Tensor | None = None
    generator_topk_logprobs: torch.Tensor | None = None

    def preprocess_images(self):
        raise AssertionError("shadow must not call the image processor")


def _leaf(real: int, *, r3: bool = False, image: bool = False, rows: int = 0) -> Leaf:
    positions = torch.arange(8)
    pad = positions >= real
    if rows:
        positions = positions.repeat(rows, 1)
        pad = pad.repeat(rows, 1)
    loss = ~pad
    values = torch.zeros(positions.shape)
    kwargs = {}
    if r3:
        routes = torch.where(pad, -1, 0)[..., None, None]
        kwargs["routed_experts"] = SimpleNamespace(tensor=routes)
    if image:
        kwargs.update(
            image_vision_bank_indices_T=torch.where(positions == 1, 0, -1),
            pixel_values=torch.ones(3, 2),
            grid_thw=torch.tensor([[1, 1, 1]]),
        )
    return Leaf(
        positions.clone(),
        positions.clone(),
        positions,
        pad,
        loss,
        values,
        values,
        values,
        loss.sum(),
        (~pad).sum().reshape(1),
        kwargs,
    )


def test_shadow_uses_full_dp_rows_and_is_read_only():
    first = _leaf(2, r3=True, image=True)
    second = _leaf(3, r3=True)
    empty = _leaf(0, r3=True)
    packed = [[(first, second), (empty, empty)]]
    before = first.model_kwargs["routed_experts"].tensor.clone()

    report = summarize_packed_grid(
        packed,
        dp_degree=2,
        ep_degree=2,
        alignment=2,
        max_context_length=8,
        max_num_documents=1,
        expect_r3=True,
    )

    assert json.loads(json.dumps(report)) == report
    assert report["ep_degree"] == 2
    assert report["planned_rows"] == 2
    assert report["unsupported_rows"] == 0
    assert report["original_slots_in_planned_rows"] == 32
    assert report["removable_padding_slots_in_planned_rows"] == 20
    assert [row["proposed_width"] for row in report["rows"]] == [4, 2]
    assert report["rows"][0]["real_extents"] == [[2], [3]]
    assert report["rows"][0]["image_tokens"] == 1
    assert report["rows"][0]["effective_loss_tokens"] == 5
    assert packed[0][0][0] is first
    assert torch.equal(first.model_kwargs["routed_experts"].tensor, before)


def test_reports_mixed_supported_rows_without_counting_unsupported_slots():
    good = _leaf(3, rows=2)
    missing = SimpleNamespace(positions=good.positions)
    remote = replace(good, positions=torch.empty_like(good.positions, device="meta"))
    missing_route = good
    routed = _leaf(3, r3=True, rows=2)
    incomplete_vision = replace(
        routed, model_kwargs={**routed.model_kwargs, "pixel_values": torch.zeros(1), "grid_thw": torch.zeros(1, 3)}
    )
    report = summarize_packed_grid(
        [
            [
                (routed, routed),
                (missing, good),
                (incomplete_vision, good),
                (remote, good),
                (missing_route, routed),
                (good,),
            ]
        ],
        dp_degree=2,
        ep_degree=1,
        alignment=2,
        expect_r3=True,
    )
    assert report["planned_rows"] == 1
    assert report["unsupported_rows"] == 5
    assert report["original_slots_in_planned_rows"] == 32
    assert report["removable_padding_slots_in_planned_rows"] == 16
    assert report["rows"][0]["rows_per_rank"] == 2
    reasons = [row["reason"] for row in report["rows"][1:]]
    assert "missing native host microbatch fields" in reasons[0]
    assert "image bank index map" in reasons[1]
    assert "positions requires an ordinary dense CPU tensor" in reasons[2]
    assert "R3 routed_experts.tensor" in reasons[3]
    assert "incomplete DP row" in reasons[4]


@pytest.mark.parametrize("bad", ["counts", "compact"])
def test_shadow_checks_original_objective_and_compact_receipts(bad):
    leaf = _leaf(3)
    if bad == "counts":
        leaf = replace(leaf, loss_token_counts=torch.tensor(4))
    else:
        leaf = replace(
            leaf,
            generator_topk_token_ids=torch.zeros(2, 1, dtype=torch.long),
            generator_topk_logprobs=torch.zeros(2, 1),
        )
    report = summarize_packed_grid([[(leaf,)]], dp_degree=1, ep_degree=1, alignment=1)
    assert report["unsupported_rows"] == 1
    assert {"counts": "counts disagree", "compact": "compact top-k row count"}[bad] in report["rows"][0]["reason"]


@pytest.mark.parametrize(
    ("family", "placeholder", "grid"),
    [("kimi_vl", 163605, [1, 2, 4]), ("inkling2_loop", 200054, [1, 1, 2])],
)
def test_native_contiguous_image_scatter(family, placeholder, grid):
    leaf = _leaf(3)
    inputs = torch.tensor([0, placeholder, placeholder, 0, 0, 0, 0, 0])
    images = {
        "pixel_values": torch.ones(8, 3),
        "grid_thw": torch.tensor([grid]),
        "special_tokens": {"image_id": placeholder},
    }
    leaf = replace(leaf, input=inputs, model_kwargs=images)
    bad = replace(leaf, input=torch.tensor([0, 0, 0, placeholder, placeholder, 0, 0, 0]))
    report = summarize_packed_grid(
        [[(leaf,), (bad,)]],
        dp_degree=1,
        ep_degree=1,
        alignment=2,
        model_family=family,
    )
    assert report["rows"][0]["image_tokens"] == 2
    assert report["rows"][0]["proposed_width"] == 4
    assert report["rows"][1]["reason"] == "padding carries an image placeholder"


def test_packed_extent_config_is_strict_and_preserves_disabled_recipe():
    from pydantic import ValidationError

    from tests.rl.test_trainer_service import _config
    from titaninfra.config import RLDiagnosticsConfig

    base = _config()
    assert "rl" not in base.model_dump()["train"]["logging"]
    assert base.train.logging.rl.packed_extent_shadow is False
    implicit = base.model_copy(update={"train": {"logging": {"rl": RLDiagnosticsConfig()}}})
    explicit = implicit.model_copy(update={"train": {"logging": {"rl": {"packed_extent_shadow": False}}}})
    assert implicit.model_dump_json() == explicit.model_dump_json()
    enabled = base.model_copy(update={"train": {"logging": {"rl": {"packed_extent_shadow": True}}}})
    assert enabled.model_dump(mode="json")["train"]["logging"]["rl"]["packed_extent_shadow"] is True
    with pytest.raises(ValidationError, match="packed_extent_shadow"):
        RLDiagnosticsConfig.model_validate({"packed_extent_shadow": "true"})


@pytest.mark.parametrize(
    ("enabled", "rank", "expected"),
    [(True, 0, True), (False, 0, False), (True, 1, False)],
)
def test_trainer_dispatches_shadow_only_for_enabled_dp_zero(monkeypatch, tmp_path, caplog, enabled, rank, expected):
    import logging
    from threading import Event

    from tests.rl.test_trainer_service import (
        _admitted_groups,
        _config,
        _initialize,
        _make_service,
        _run,
        _train,
    )
    from titaninfra.config import LoggingConfig, RLDiagnosticsConfig
    from titaninfra.rl.diagnostics import packed_extent_adapter
    from titaninfra.rl.services import trainer

    calls = []
    training_returned = Event()

    def summarize(grid, **kwargs):
        assert training_returned.wait(timeout=3)
        calls.append((grid, kwargs))
        return {"planned_rows": 1, "unsupported_rows": 0}

    monkeypatch.setattr(packed_extent_adapter, "summarize_packed_grid", summarize)
    monkeypatch.setattr(trainer, "_trainer_rank", lambda: rank)
    caplog.set_level(logging.INFO, logger=trainer.__name__)
    config = _config(
        train=_train(
            ckpt_subdir=str(tmp_path / "rl-ckpt"),
            logging=LoggingConfig(rl=RLDiagnosticsConfig(packed_extent_shadow=enabled)),
        ),
    )
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config, dp_size=2, dp_rank=rank))

    async def run_update():
        version = await fakes.service.train(_admitted_groups(fakes), expected_version=0)
        training_returned.set()
        job = getattr(fakes.service, "_packed_extent_shadow_future", None)
        assert (job is not None) == expected
        if job is not None:
            await job
        return version

    assert _run(run_update()) == 1
    records = [json.loads(line) for line in caplog.messages if line.startswith('{"event": "packed_extent_shadow"')]
    if expected:
        ((grid, options),) = calls
        assert all(len(row) == 2 for group in grid for row in group)
        assert options["dp_degree"] == 2
        assert options["model_family"] == config.model.family
        (record,) = records
        assert record["schema_version"] == 1
        assert record["policy_version"] == 0
        assert record["status"] == "planned"
    else:
        assert calls == []
        assert records == []
