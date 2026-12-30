# Development and Testing

[简体中文](../zh-CN/development.md) · [README](../../README.md) · [Architecture](architecture.md) · [Research](research.md)

For Grain use the [separate training install](../../README.md#elastic-grain), then `python -m pip install -e '.[dev]'` and `bash scripts/verify_install.sh`. The development requirements use the same `renderers==0.1.12` as TorchTitan v0.5.0. The full GPU image has a different runtime; a Grain pin alone does not qualify it.

## Environment

Start with a fresh Python 3.12 environment. Earlier GPU training and resume tests used PyTorch 2.15.0+cu132 and Transformers 5.20.2. Current installs pin PyTorch 2.16.0 and Transformers 5.25.1. Training and resume on these versions require separate validation. On Linux with CUDA 13.2 only, if your mirror lacks the pinned PyTorch build, run the README’s `cu132` command first. Do not replace the pinned TorchTitan engine through implicit dependency resolution.

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout main
# Complete the README Elastic Grain installation first.
python -m pip install -e '.[dev]'
bash scripts/verify_install.sh
```

For CPU-only lint/release checks, a lightweight virtual environment with `pytest` is enough. Runtime tests require the dependencies above.

## Test fixtures

Download tokenizer assets before running the full suite:

```bash
python tests/fixtures/tokenizers/download_all.py
```

These files are generated test inputs and are intentionally ignored by Git. Some upstream assets require access approval or may be unavailable. Small FSB, MATH500, AIME/basic, and multi-turn fixtures are tracked under `tests/fixtures/datasets/`.

## CPU tests

```bash
pytest tests/ -v -n auto -k "not roundtrip" \
    --ignore=tests/alignment \
    --basetemp=$TMPDIR/titaninfra-pytest
```

Run focused tests while developing:

```bash
pytest tests/test_public_snapshot.py tests/test_public_examples.py tests/test_kimi_vl_tutorial.py -v
pytest tests/test_basic.py tests/test_trainer.py tests/test_config.py -v
python -m py_compile examples/pretrain.py examples/sft.py
```

The public-example tests validate configurations only; they do not start training. Roundtrip, multi-GPU, external-weight, and some tokenizer tests require additional hardware, assets, or network access and must not be reported as self-contained CPU coverage.

## Static and release checks

```bash
git diff --check
ruff check titaninfra/ tests/ scripts/ examples/
python -m build
bash scripts/verify_install.sh
```

`tests/test_public_snapshot.py` checks required documents, local Markdown links, internal-path cleanup, private residue, BSD metadata, and the native RL public surface (configuration types in `titaninfra.config` and `RLTrainer` in both `titaninfra` and `titaninfra.rl`). `tests/test_public_examples.py` validates the complete Pretrain/SFT configurations and the import-safe native RL recipes (GRPO, PPO, tool/message environments, RLGym, and the IF gym) against the real models and scheduling validators.

The public release contains every tracked file outside the top-level `internal/` directory. The release tool verifies each path, file mode and Git blob against a single source commit. The same snapshot tests check the public subset during development and every tracked file after release.

## Documentation changes

Update both languages in the same change:

- `README.md` ↔ `README.zh-CN.md`
- `docs/en/api.md` ↔ `docs/zh-CN/api.md`
- `docs/en/data.md` ↔ `docs/zh-CN/data.md`
- `docs/en/training.md` ↔ `docs/zh-CN/training.md`
- `docs/en/rl.md` ↔ `docs/zh-CN/rl.md`
- `docs/en/development.md` ↔ `docs/zh-CN/development.md`

Keep examples executable and consistent with current source. Use English for source comments, Python docstrings and Pydantic field descriptions. The public release uses the same source files.

## Before submitting

1. Review the final diff and confirm no private path, credential, generated dataset, checkpoint, or agent-specific file is included.
2. Run relevant behavioral tests and the release checks.
3. Build the wheel/sdist and verify the public import.
4. Document Python/PyTorch/TorchTitan revisions and any unverified hardware/model combinations.
5. Preserve BSD 3-Clause and third-party notices.

See [CONTRIBUTING.md](../../CONTRIBUTING.md) for the pull-request workflow.
