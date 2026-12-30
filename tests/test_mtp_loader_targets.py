"""Check document boundaries before and after the two ordinary loaders shift labels."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from titaninfra.config import StreamConfig
from titaninfra.data.grain_loader import GrainLoader


class _Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def _stream(path: Path, documents: list[str], strategy: str) -> StreamConfig:
    pq.write_table(pa.table({"text": documents}), path)
    return StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy=strategy
    )


def _loader(stream: StreamConfig, backend: str, *, depth: int, rows: int = 1):
    options = dict(streams=[stream], label_vocab_size=256, shuffle=False, num_mtp_layers=depth)
    args = dict(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=_Text(),
        max_context_length=5,
        num_tokens_per_microbatch=5 * rows,
    )
    if backend == "full_preload":
        from titaninfra.data.token_dataloader import TokenTextDataLoader

        return TokenTextDataLoader(TokenTextDataLoader.Config(**options), **args)
    config = GrainLoader.Config(**options, processors=[_Text], asset_files=[(__file__,)], steps=3, lookahead=1)
    return config.build(vision_processor=None, **args)


@pytest.mark.parametrize("backend", ["full_preload", "streaming"])
@pytest.mark.parametrize("depth", [0, 2])
def test_packed_final_label_may_be_the_next_documents_only_token(tmp_path, backend, depth):
    # Each row has six original tokens. Rows one and two have identical
    # visible positions but the first ends in the start of a new document.
    stream = _stream(tmp_path / "packed.parquet", ["abcde", "fghijkl", "mn", "opqr"] * 2, "hard_truncate")
    loader = _loader(stream, backend, depth=depth)
    try:
        it = iter(loader)
        for text, expected in (
            ("abcdef", [True, True, True, True, False]),
            ("ghijkl", [True] * 5),
            ("mnopqr", [True, False, True, True, True]),
        ):
            if backend == "streaming":
                info = loader.prepare_step()
                assert info.gas == 1 and info.global_loss_tokens == 5
            batch = next(it)
            assert batch.input.tolist() == list(map(ord, text[:-1]))
            assert batch.labels.tolist() == list(map(ord, text[1:]))
            assert batch.loss_token_counts.item() == 5
            assert batch.routing_token_counts.tolist() == [5]
            kwargs = batch.as_input_dict().get("loss_kwargs", {})
            if depth:
                assert kwargs["mtp_target_mask"].dtype == torch.bool
                assert kwargs["mtp_target_mask"].tolist() == expected
            else:
                assert "mtp_target_mask" not in kwargs
            if backend == "streaming":
                loader.commit(info.step)
    finally:
        loader.close()


def test_preload_independently_shifted_short_rows_keep_their_last_targets(tmp_path):
    from torchtitan.components.loss import CrossEntropyLoss

    from titaninfra.engine.mtp_objective import BuiltinMTPObjective

    stream = _stream(tmp_path / "rows.parquet", ["abcd", "efghi"], "no_pack")
    loader = _loader(stream, "full_preload", depth=1, rows=2)
    try:
        batch = next(loader)
        assert batch.labels[:7].tolist() == list(map(ord, "bcdfghi"))
        assert batch.positions[:7].tolist() == [0, 1, 2, 0, 1, 2, 3]
        assert batch.as_input_dict()["loss_kwargs"]["mtp_target_mask"].tolist() == [True] * 7 + [False] * 3
        objective = BuiltinMTPObjective(CrossEntropyLoss(CrossEntropyLoss.Config()), depths=1, mtp_scale=0.3)
        data = batch.as_input_dict()
        targets = objective.targets(batch.labels, data, data["loss_kwargs"])
        assert targets.weights[:, 0].tolist() == [1, 1, 0, 1, 1, 1, 0, 0, 0, 0]
    finally:
        loader.close()


def test_grain_keeps_the_valid_target_before_padding_and_seals_the_mask(tmp_path):
    from torchtitan.components.loss import CrossEntropyLoss

    from titaninfra.engine.mtp_objective import BuiltinMTPObjective

    stream = _stream(tmp_path / "rows.parquet", ["abcd", "xyz"] * 4, "no_pack")
    loader = _loader(stream, "streaming", depth=1)
    try:
        assert loader.prepare_step().gas == 2
        batch = loader.batches[0]
        mask = batch.model_kwargs["loss_kwargs"]["mtp_target_mask"]
        assert mask.tolist() == [True, True, True, False, False]
        assert batch.labels.tolist() == [*map(ord, "bcd"), -100, -100]
        objective = BuiltinMTPObjective(CrossEntropyLoss(CrossEntropyLoss.Config()), depths=1, mtp_scale=0.3)
        data = batch.as_input_dict()
        targets = objective.targets(batch.labels, data, data["loss_kwargs"])
        # The second input predicts the final valid label "d" at depth one.
        assert targets.weights[:, 0].tolist() == [1, 1, 0, 0, 0]
        mask[2] = False
        with pytest.raises(ValueError):
            next(iter(loader))
    finally:
        loader.close()
