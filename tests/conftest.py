"""Unit tests for conftest."""

import importlib.util
import sys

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
    "max_grad_norm": 1.0,
}

_OPTIMIZER_DEFAULTS = {
    "name": "AdamW",
    "lr": 1e-4,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.1,
    "state_dtype": "fp32",
}

_SCHEDULER_DEFAULTS = {
    "name": "cosine",
    "min_lr_ratio": 0.1,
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
    from titaninfra.config import ModelConfig

    return ModelConfig(**{**_MODEL_DEFAULTS, **overrides})


def make_test_train_config(**overrides):
    """Make test train config."""
    from titaninfra.config import TrainConfig

    merged = {**_TRAIN_DEFAULTS, **overrides}
    optimizer = merged.get("optimizer", {})
    if isinstance(optimizer, dict):
        muon = _MUON_DEFAULTS if optimizer.get("name") == "MuonAdamW" else {}
        merged["optimizer"] = {**_OPTIMIZER_DEFAULTS, **muon, **optimizer}
    scheduler = merged.get("scheduler", {})
    if isinstance(scheduler, dict):
        scheduler = {**_SCHEDULER_DEFAULTS, **scheduler}
        if "warmup_steps" not in scheduler and "warmup_ratio" not in scheduler:
            scheduler["warmup_steps"] = 200
        merged["scheduler"] = scheduler
    return TrainConfig(**merged)


def pytest_addoption(parser):
    """Register HF roundtrip options before pytest parses the command line."""
    group = parser.getgroup("HF roundtrip")
    group.addoption("--hf-path", help="HF checkpoint directory")
    group.addoption("--model-name", default="qwen3/0.6B", help="Model family and flavor for the HF roundtrip")
    group.addoption("--work-dir", help="Fresh output directory for the HF roundtrip")
    group.addoption("--random-init", action="store_true", help="Skip the external HF checkpoint test")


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
