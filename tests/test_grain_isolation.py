"""Exercise Grain from a clean interpreter with legacy backends unavailable."""

import subprocess
import sys
from pathlib import Path


def test_grain_isolation(tmp_path):
    subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True, timeout=90
    )


SCRIPT = r"""
import sys
from pathlib import Path

blocked = {
    "streaming",
    "titaninfra.engine._preload_tail",
    "titaninfra.engine._preload_stream_loss",
} | {"titaninfra.data." + name for name in (
    "token_dataloader", "preload_quota", "preload_exposure",
    "streaming_dataset", "token_estimator", "converter", "recompute_stats", "inspect_mds",
    "multimodal.lance_to_mds",
)}

class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked:
            raise AssertionError(f"legacy import: {fullname}")

sys.meta_path.insert(0, Guard())
from contextlib import closing
from tests.test_grain_loader import build, config
from titaninfra import OfflineTrainer
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.config import StreamConfig
from titaninfra.engine import grain, pretrain

assert callable(OfflineTrainer.run) and callable(pretrain.run_train)
assert callable(TitanInfraCheckpointManager.load) and callable(grain.loaders)

path = Path(sys.argv[1]) / "rows.jsonl"
if not path.exists():
    path.write_text('{"text":"abcd"}\n{"text":"xyz"}\n' * 4)
stream = StreamConfig(local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack")

def step(loader, weighted):
    info = loader.prepare_step()
    it = iter(loader)
    rows = []
    for _ in range(info.gas):
        batch = next(it)
        weights = batch.model_kwargs.get("loss_kwargs", {}).get("loss_weights")
        assert (weights is not None) == weighted
        if weighted:
            assert weights.tolist() == batch.labels.ne(-100).float().tolist()
        rows.append((batch.input.tolist(), batch.labels.tolist(), batch.positions.tolist(), batch.padding_mask.tolist()))
    assert rows[0][:2] == ([97, 98, 99, 0, 0], [98, 99, 100, -100, -100])
    loader.commit(info.step)
    return info, rows, loader.state_dict()

for weighted in (False, True):
    cfg = config(stream, weighted=weighted)
    with closing(build(cfg)) as ref, closing(build(cfg)) as restored:
        state = step(ref, weighted)[2]
        restored.load_state_dict(state)
        assert step(restored, weighted) == step(ref, weighted)
    with closing(build(config(stream, validation=True, steps=None, weighted=weighted))) as validation:
        assert [int(batch.loss_token_counts) for batch in validation] == [3, 2] * 4
        assert validation.committed_input_tokens == 0
assert blocked.isdisjoint(sys.modules)
"""


def test_mml_boundaries():
    from titaninfra.data.multimodal.mml import parse_mml_text

    assert parse_mml_text("[IMG_0][IMG_1]body[IMG_2]") == (["body"], [0, 0, 1])
    assert parse_mml_text("left[IMG_0]right") == (["left", "right"], [1])
    assert parse_mml_text("plain") == (["plain"], [])


def test_mml_invalid_order():
    import pytest

    from titaninfra.config import ResolutionPolicy, StreamConfig
    from titaninfra.data.grain_documents import DocumentRejected, _interleaved

    class Vocabulary:
        def get_vocab(self):
            return {"<|vision_start|>": 1, "<|image_pad|>": 2, "<|vision_end|>": 3}

    config = StreamConfig(
        local="unused", tokenizer_name="qwen3", resolution_policy=ResolutionPolicy(), pack_strategy="full_sample"
    )
    for text in ("[IMG_1][IMG_0]", "[IMG_0][IMG_0]", "[IMG_bad]"):
        data = dict(metadata={"mml_text": text}, media=[{}, {}], image_sizes=[[28, 28]] * 2)
        with pytest.raises(DocumentRejected, match="image_order"):
            _interleaved(data, Vocabulary(), config, 64)
