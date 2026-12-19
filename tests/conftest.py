"""Unit tests for conftest."""

import importlib.util
import sys

import pytest

# ============================================================
# ============================================================

_MODEL_DEFAULTS = {
    "dtype": "bf16",
    "param_dtype": "fp32",
    "attn_backend": "flex",
    "attn_mask_type": "causal",
    "ac_mode": "none",
    "compile": False,
}

_TRAIN_DEFAULTS = {
    "local_batch_size": 1,
    "global_batch_size": -1,
    "seq_len": 4096,
    "optimizer_name": "AdamW",
    "lr": 1e-4,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.1,
    "optimizer_state_dtype": "fp32",
    "min_lr_ratio": 0.1,
    "lr_decay_type": "cosine",
    "max_grad_norm": 1.0,
}

_MUON_DEFAULTS = {
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_weight_decay": 0.0,
    "muon_min_ndim_size": 4096,
    "muon_scale_factor": 1.0,
    "muon_ns_dtype": "bf16",
    "muon_gather_mode": False,
    "muon_include_router": False,
}


def make_test_model_config(**overrides):
    """Make test model config."""
    from titaninfra.config.model import ModelConfig

    return ModelConfig(**{**_MODEL_DEFAULTS, **overrides})


def make_test_train_config(**overrides):
    """Make test train config."""
    from titaninfra.config.train import TrainConfig

    merged = {**_TRAIN_DEFAULTS, **overrides}
    if "warmup_steps" not in overrides and "warmup_ratio" not in overrides:
        merged["warmup_steps"] = 200
    if merged.get("optimizer_name") == "MuonAdamW":
        merged = {**_MUON_DEFAULTS, **merged}
    return TrainConfig(**merged)


def pytest_configure(config):
    """Auto-download missing tokenizer fixtures at session startup.

    Uses tests/fixtures/tokenizers/download_all.py registry.
    Downloads from HF_ENDPOINT (default hf-mirror.com) if any fixture is missing.
    Runs once per session (xdist workers skip via workerinput check).
    """
    if hasattr(config, "workerinput"):
        return

    # Lightweight release/lint environments should never access the network.
    # Runtime suites with data dependencies opt into fixture materialization.
    if importlib.util.find_spec("transformers") is None:
        return

    from tests.fixtures.tokenizers.download_all import check_missing, download_all, offline

    missing = check_missing()
    if missing and offline():
        print(f"[conftest] Offline; missing tokenizer fixtures: {missing}", file=sys.stderr)
        if "llama4" in missing:
            print("[conftest] llama4 tokenizer fixture unavailable: gated Meta repo", file=sys.stderr)
    elif missing:
        download_all()
