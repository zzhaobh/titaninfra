"""Exercise the real run manifest with successful and incomplete Lance draws."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.rl.test_rl_trainer import _committed, _FakeRuntime, _make_config, _run_trainer, _train
from titaninfra.config import LoggingConfig, RLDiagnosticsConfig
from titaninfra.rl.diagnostics.lance import read_rollout_lance
from titaninfra.rl.diagnostics.lance_driver import processor_revision


class _WithSelection(_FakeRuntime):
    def _attach_groups(self, result, samples, prefix):
        from tests.rl.test_trainer_service import _algorithm
        from titaninfra.rl.diagnostics.lance_records import capture_column
        from titaninfra.rl.services.trainer import _build_training_sample_group, _default_batcher_factory

        result = super()._attach_groups(result, samples, prefix)
        selected = tuple(replace(g, advantages=(-0.5, 0.5)) for g in result.rollout_groups)
        batcher = _default_batcher_factory(
            num_tokens_per_microbatch_per_dp_rank=128, max_context_length=128,
            num_prompts_per_train_step=len(selected), dp_degree=1, pad_id=0,
            temperature=1, rdma_min_tensor_bytes=None, hf_assets_path=None,
        )
        batcher.record_lance = True
        indices = {g.group_id: i for i, g in enumerate(selected)}
        for group in selected:
            converted = _build_training_sample_group(group, _algorithm(), indices[group.group_id])
            batch, _ = batcher.add_training_samples(training_sample_group=converted)
        leaves = [[row[0] for row in group] for group in batch.microbatch_groups]
        column = capture_column(0, 1, indices, leaves, batch.global_loss_token_counts)
        return replace(result, lance_admitted=selected, lance_columns=(column,),
                       lance_rejections=tuple((None, None) for _ in selected))


@pytest.mark.parametrize("selection", [True, False])
def test_lance_training_commit_and_delivery_are_independent(tmp_path, selection):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=1, logging=LoggingConfig(rl=RLDiagnosticsConfig(rollout_lance=True))),
    )
    runtime = (_WithSelection if selection else _FakeRuntime)([_committed(1)], record_rollouts=True)
    result, _ = _run_trainer(config, runtime)
    root = Path(result.run_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    assert result.final_policy_version == 1
    assert not (root / "rollouts.jsonl").exists()
    assert "lance_admitted" not in manifest["step_results"][0]
    assert "lance_columns" not in manifest["step_results"][0]
    counts = manifest["rollout_lance"]
    assert counts["complete"] is selection
    if selection:
        (draw,) = read_rollout_lance(root, expected_steps=[1])
        assert draw.optimizer_updated and draw.committed_version == 1
        assert len(draw.training_samples) == 4
        assert draw.rank_loss_tokens == {0: 12}
        assert counts["lost_steps"] == []
    else:
        assert counts["lost_steps"] == [1]
        assert counts["errors"] == ["submit/ValueError"]


def test_processor_revision_changes_with_assets(tmp_path):
    config = tmp_path / "preprocessor_config.json"
    config.write_text('{"patch_size": 14}')
    before = processor_revision(str(tmp_path))
    config.write_text('{"patch_size": 16}')
    assert before != processor_revision(str(tmp_path))
