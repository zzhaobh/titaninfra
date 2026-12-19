"""Unit tests for static analysis fixes."""

import pytest

from tests.conftest import make_test_model_config

# ============================================================================
# ============================================================================


class TestPackerBoundaryRegression:
    """Tests for test packer boundary regression."""

    @staticmethod
    def _make_sft_packer(seq_len: int):
        """Make sft packer."""
        from titaninfra.data.packer import PackMode, StreamingPacker

        return StreamingPacker(seq_len=seq_len, mode=PackMode.SFT)

    def test_overlong_doc_dropped_boundaries_clean(self):
        """Verify overlong doc dropped boundaries clean."""
        packer = self._make_sft_packer(seq_len=8)

        tokens = [(i, i) for i in range(25)]
        packer.add_document(tokens)

        results = list(packer.flush_ready())
        assert len(results) == 0, "超长文档应被防御性丢弃"
        for b in packer._doc_boundaries:
            assert b >= 0, f"边界值不应为负: {b}"

    def test_overlong_doc_dropped_no_output(self):
        """Verify overlong doc dropped no output."""
        packer = self._make_sft_packer(seq_len=8)

        doc_len = 20
        tokens = [(i, i) for i in range(doc_len)]
        packer.add_document(tokens)

        all_chunks = list(packer.flush_ready())
        assert len(all_chunks) == 0, "超长文档应被丢弃，不产生输出"

    def test_overlong_then_normal_doc(self):
        """Verify overlong then normal doc."""
        packer = self._make_sft_packer(seq_len=8)

        long_doc = [(100 + i, 100 + i) for i in range(20)]
        packer.add_document(long_doc)
        list(packer.flush_ready())

        short_doc = [(200 + i, 200 + i) for i in range(5)]
        packer.add_document(short_doc)

        assert all(b >= 0 for b in packer._doc_boundaries), \
            f"边界值不应为负: {packer._doc_boundaries}"
        remaining = list(packer.flush_all())
        total = sum(len(c.input_ids) for c in remaining)
        assert total > 0, "正常文档应可通过 flush_all 输出"

    def test_normal_docs_bin_packed(self):
        """Verify normal docs bin packed."""
        seq_len = 8
        packer = self._make_sft_packer(seq_len=seq_len)

        for doc_idx in range(3):
            base = doc_idx * 100
            tokens = [(base + i, base + i) for i in range(4)]
            packer.add_document(tokens)

        all_chunks = list(packer.flush_ready()) + list(packer.flush_all())
        total_tokens = sum(len(c.input_ids) for c in all_chunks)
        assert total_tokens > 0, "正常文档应产生输出"
        for i, c in enumerate(all_chunks):
            assert len(c.input_ids) > 0, f"chunk {i} 不应为空"
        assert all(b >= 0 for b in packer._doc_boundaries)

    def test_three_consecutive_overlong_docs_all_dropped(self):
        """Verify three consecutive overlong docs all dropped."""
        packer = self._make_sft_packer(seq_len=4)

        all_chunks = []
        for doc_idx in range(3):
            base = doc_idx * 100
            tokens = [(base + i, base + i) for i in range(15)]
            packer.add_document(tokens)
            all_chunks.extend(packer.flush_ready())

        assert len(all_chunks) == 0, "超长文档应全部被丢弃"
        assert len(packer._doc_boundaries) == 0
        assert len(packer._buffer) == 0


# ============================================================================
# ============================================================================


class TestWarningsStacklevel:
    """Tests for test warnings stacklevel."""

    def test_memory_budget_warning_and_auto_fix(self):
        """Verify memory budget warning and auto fix."""
        import warnings


        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cfg = make_test_model_config(
                name="qwen3/8B",
                ac_mode="memory_budget",
                compile=False,
            )
            assert cfg.compile is True
            budget_warns = [x for x in w if "memory_budget" in str(x.message)]
            assert len(budget_warns) == 1
            assert "torch.compile" in str(budget_warns[0].message)

    def test_async_tp_warning_and_auto_fix(self):
        """Verify async tp warning and auto fix."""
        import warnings


        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cfg = make_test_model_config(
                name="qwen3/8B",
                enable_async_tensor_parallel=True,
                compile=False,
                ac_mode="none",
            )
            assert cfg.compile is True
            tp_warns = [x for x in w if "async_tensor_parallel" in str(x.message)]
            assert len(tp_warns) == 1

    def test_sdpa_backend_rejected(self):
        """Verify sdpa backend rejected."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            make_test_model_config(
                name="qwen3/8B",
                attn_backend="sdpa",
                attn_mask_type="block_causal",
            )


# ============================================================================
# ============================================================================


class TestLstripFix:
    """Tests for test lstrip fix."""

    def test_removeprefix_exact(self):
        """Verify removeprefix exact."""
        assert "./checkpoints".removeprefix("./") == "checkpoints"
        assert "checkpoints".removeprefix("./") == "checkpoints"
        assert "../data".removeprefix("./") == "../data"
        assert "...dots".removeprefix("./") == "...dots"
        assert "/absolute".removeprefix("./") == "/absolute"

    def test_lstrip_was_wrong(self):
        """Verify lstrip was wrong."""
        assert "../data".lstrip("./") == "data"
        assert "../data".removeprefix("./") == "../data"
