"""Executable checks for the public open-source snapshot contract.

Dual-view: on the internal development tree the public surface is the tracked
tree minus ``internal/**`` (exactly what
``internal/release/sync_public_tree.py`` publishes); on a generated public
tree every tracked file is scanned. The same pytest command works in both
trees because the view is derived from the tree itself.
"""

import ast
import io
import json
import re
import subprocess
import tokenize
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PUBLIC_DOCS = (
    "README.md",
    "README.zh-CN.md",
    "CONTRIBUTING.md",
    "docs/en/api.md",
    "docs/en/config.md",
    "docs/en/data.md",
    "docs/en/message-system.md",
    "docs/en/training.md",
    "docs/en/development.md",
    "docs/en/rl.md",
    "docs/en/architecture.md",
    "docs/en/research.md",
    "docs/zh-CN/api.md",
    "docs/zh-CN/config.md",
    "docs/zh-CN/data.md",
    "docs/zh-CN/message-system.md",
    "docs/zh-CN/training.md",
    "docs/zh-CN/development.md",
    "docs/zh-CN/rl.md",
)

# Paths that must never appear on the published surface. On the internal tree
# the view already excludes internal/** by construction, so the
# remaining entries guard against internal material reappearing at the root;
# on a generated public tree every entry is a live release blocker.
FORBIDDEN_PUBLIC_PATHS = (
    "CLAUDE.md",
    ".claude",
    "docs/superpowers",
    "docs/research",
    "experiments",
    "amp",
    "data",
    "env_scripts",
    "internal",
)


def _tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [path for path in result.stdout.splitlines() if path]


def _is_internal_layout(tracked: list[str]) -> bool:
    """Use the private guide as the development tree marker."""
    return "internal/CLAUDE.md" in tracked


def _derive_public_view(tracked: list[str]) -> list[str]:
    """Exclude only the internal root on development trees. Scan public trees in full."""
    if not _is_internal_layout(tracked):
        return tracked
    return [path for path in tracked if path.partition("/")[0] != "internal"]


def _public_view_files() -> list[str]:
    """Files that make up (or would become) the published public tree."""
    return _derive_public_view(_tracked_files())


def test_public_view_derivation() -> None:
    """The scanned public view is exactly the source tree outside internal/."""
    # One snapshot only: deriving the view from a second listing races with
    # tests that transiently create untracked files (e.g. the probe below).
    tracked = _tracked_files()
    view = _derive_public_view(tracked)
    if _is_internal_layout(tracked):
        assert "CLAUDE.md" not in view
        assert not any(path.startswith("internal/") for path in view)
        assert set(tracked) - set(view) == {path for path in tracked if path.startswith("internal/")}
        # The deterministic sync tool that derives the public tree is itself
        # internal-only and must never enter the view it publishes.
        assert "internal/release/sync_public_tree.py" in tracked
        assert "internal/release/sync_public_tree.py" not in view
    else:
        assert view == tracked


def test_required_public_docs_exist() -> None:
    """A public reader receives every document in the bilingual release set."""
    missing = [path for path in REQUIRED_PUBLIC_DOCS if not (REPO_ROOT / path).is_file()]
    assert not missing, f"missing public documents: {missing}"


def test_forbidden_public_paths_absent() -> None:
    """Internal agent notes, experiments, and root datasets stay out of the release."""
    view = _public_view_files()
    present = [
        path
        for path in FORBIDDEN_PUBLIC_PATHS
        if path in view or any(relative.startswith(path + "/") for relative in view)
    ]
    assert not present, f"internal paths still tracked: {present}"


# Downloadable tokenizer/model blobs are bootstrapped by
# tests/fixtures/tokenizers/download_all.py (or copied between dev checkouts)
# and must never be tracked on the published surface — at any path, so a copy
# dropped under assets/ or elsewhere cannot bypass the gate.
_DOWNLOADABLE_TOKENIZER_BLOBS = frozenset({
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "tiktoken.model",
    "tokenization_moonshot.py",
})


def _downloadable_blob_offenders(paths: list[str]) -> list[str]:
    return [
        path
        for path in paths
        if path.rsplit("/", 1)[-1] in _DOWNLOADABLE_TOKENIZER_BLOBS
    ]


def test_no_tracked_downloadable_tokenizer_blobs() -> None:
    """Tokenizer/model blobs stay ignored runtime assets, never release content."""
    offenders = _downloadable_blob_offenders(_public_view_files())
    assert not offenders, f"downloadable tokenizer blobs tracked in the public view: {offenders}"


def test_downloadable_blob_gate_matches_any_directory() -> None:
    """The blob ban keys on the basename, not the fixtures directory."""
    planted = [
        "assets/qwen3/tokenizer.json",
        "examples/tiktoken.model",
        "docs/generation_config.json",
        "tokenizer_config.json",
    ]
    assert _downloadable_blob_offenders(planted) == planted
    assert _downloadable_blob_offenders(["tests/fixtures/tokenizers/qwen3/chat_template.jinja"]) == []


def test_public_view_includes_untracked_commit_candidates() -> None:
    """The scanned view is tracked files plus untracked, non-ignored candidates."""
    probe = REPO_ROOT / "public-view-probe.txt"
    probe.write_text("probe\n", encoding="utf-8")
    try:
        assert "public-view-probe.txt" in _public_view_files()
    finally:
        probe.unlink()


def test_only_the_top_level_internal_directory_is_private() -> None:
    shared = ["src/ok.py", "docs/internal/guide.md", "internalize.py"]
    assert _derive_public_view(["internal/CLAUDE.md", "internal/x.py", *shared]) == shared
    # A stray internal file in a public checkout must remain visible to the gate.
    assert _derive_public_view(["internal/x.py", *shared]) == ["internal/x.py", *shared]


def test_no_forbidden_release_content() -> None:
    """Private workstation/cluster details cannot leak into the public snapshot."""
    forbidden = re.compile(
        r"/Users/|/mnt/workspace/|root@|session-[0-9a-f]{8}|your-org|"
        r"\b10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b|"
        r"\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b|"
        r"\brl_run_[0-9]{8}",
        re.IGNORECASE,
    )
    findings = []
    for relative in _public_view_files():
        if relative == "tests/test_public_snapshot.py":
            continue
        path = REPO_ROOT / relative
        if not path.is_file() or path.suffix.lower() not in {
            ".py", ".md", ".txt", ".toml", ".sh", ".json", ".jsonl", ".yml", ".yaml", ".dockerfile",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if forbidden.search(line):
                findings.append(f"{relative}:{line_number}: {line.strip()[:160]}")
    assert not findings, "private release residue:\n" + "\n".join(findings[:20])


# Files that legitimately name the H20 as GPU hardware (roofline spec tables
# and their tests, CUDA arch build targets). Everything else must use neutral
# wording such as "GPU dev node".
_H20_HARDWARE_ALLOWLIST = frozenset({
    "titaninfra/compile_cache/flashinfer.py",  # Qualified native build target.
    "titaninfra/profiling/op_efficiency.py",
    "tests/test_op_efficiency.py",
    "docker/titaninfra-full.Dockerfile",
})

# Word-boundary anchors miss glued forms such as "4xH20"; a trailing-digit
# lookahead catches them while leaving hardware tokens like H200 or BH2019MV0
# alone.
_H20_NODE_PATTERN = re.compile(r"H20(?!\d)")


def test_h20_gate_pattern_boundaries() -> None:
    """The node-wording pattern rejects glued forms and spares hardware tokens."""
    for text in ("4xH20", "H20 node", "(H20)", "2x H20,", "the H20."):
        assert _H20_NODE_PATTERN.search(text), text
    for text in ("H200", "BH2019MV0", "H200 NVL", "H20" + "0"):
        assert not _H20_NODE_PATTERN.search(text), text


def test_no_internal_node_wording() -> None:
    """Internal GPU-node names stay out of the release; only hardware spec/build-target references may say H20."""
    findings = []
    for relative in _public_view_files():
        if relative == "tests/test_public_snapshot.py" or relative in _H20_HARDWARE_ALLOWLIST:
            continue
        path = REPO_ROOT / relative
        if not path.is_file() or path.suffix.lower() not in {
            ".py", ".md", ".txt", ".toml", ".sh", ".json", ".jsonl", ".yml", ".yaml", ".dockerfile",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if _H20_NODE_PATTERN.search(line):
                findings.append(f"{relative}:{line_number}: {line.strip()[:160]}")
    assert not findings, "internal node wording outside the hardware allowlist:\n" + "\n".join(findings[:20])


# Public files that legitimately name internal-only paths: ignore/ruff rules
# must cover the internal tree on the development checkout, and this gate
# declares the pattern itself. Everything else must reference public paths.
_INTERNAL_REFERENCE_ALLOWLIST = frozenset({
    ".gitignore",
    "pyproject.toml",
    "tests/test_public_snapshot.py",
})

# A root-anchored reference into the internal tree: internal docs, harnesses,
# live tests, legacy code, datasets, or release tooling. The bare word
# "internal/" with no concrete subpath (e.g. the release-contract sentence in
# docs/*/development.md) is deliberately allowed — the pattern requires at
# least one path character after the slash. Bibliographic
# docs/superpowers/... citations that the reviewed public tree already ships
# are link-level concerns covered by test_no_removed_doc_links instead.
_INTERNAL_REFERENCE_PATTERN = re.compile(r"(?<![\w./-])internal/[\w./-]+")


def test_no_internal_tree_references() -> None:
    """Public files must not point readers or code at internal-only material."""
    findings = []
    for relative in _public_view_files():
        if relative in _INTERNAL_REFERENCE_ALLOWLIST:
            continue
        path = REPO_ROOT / relative
        if not path.is_file() or path.suffix.lower() not in {
            ".py", ".md", ".txt", ".toml", ".sh", ".json", ".jsonl", ".yml", ".yaml", ".dockerfile", ".mjs",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            match = _INTERNAL_REFERENCE_PATTERN.search(line)
            if match:
                findings.append(f"{relative}:{line_number}: {match.group(0)[:80]}")
    assert not findings, "references into the internal tree from the public view:\n" + "\n".join(findings[:20])


def test_small_dataset_fixtures_exist() -> None:
    """Dataset cleanup preserves the exact small inputs used by behavioral tests."""
    fixtures = REPO_ROOT / "tests" / "fixtures" / "datasets"
    fsb = fixtures / "fsb.json"
    math500 = fixtures / "math500.jsonl"
    math_tools = fixtures / "math_tools_multiturn.jsonl"
    assert len(fsb.read_text(encoding="utf-8").splitlines()) == 10
    assert len(math500.read_text(encoding="utf-8").splitlines()) == 500
    record = json.loads(math_tools.read_text(encoding="utf-8").strip())
    assert sum(message.get("role") == "assistant" for message in record["messages"]) >= 3


def _literal_all_assignment(module: Path) -> list[str]:
    tree = ast.parse(module.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"__all__ not found in {module}")


# A tests/ line may name the external framework only as part of a
# dependency-boundary guard's banned-module declaration.
_VERL_GUARD_LINE = re.compile(
    r"_BANNED_ROOT_MODULES|_HEAVY_BACKENDS|banned = [({]|not in names"
)


def test_native_rl_without_legacy_rl_api() -> None:
    """Training and RL share one configuration API and retain separate runtime entry points."""
    source = REPO_ROOT / "titaninfra"
    root = set(_literal_all_assignment(source / "__init__.py"))
    config = set(_literal_all_assignment(source / "config" / "__init__.py"))
    rl = set(_literal_all_assignment(source / "rl" / "__init__.py"))
    assert {"Trainer", "TrainResult"} <= root
    assert {"RLTrainer", "RLResult"} <= rl
    assert not (root | rl) & config
    assert "RLDataConfig" not in root | rl | config
    assert "DiagnosticsConfig" not in root | rl | config
    assert {
        "ModelConfig", "TrainConfig", "StreamConfig", "RLConfig", "GRPOConfig", "PPOConfig",
        "AdamWConfig", "DistMuonConfig", "MuonAdamWConfig", "ConstantSchedulerConfig",
        "CosineSchedulerConfig", "LinearSchedulerConfig", "SqrtSchedulerConfig",
        "PipelinedConfig", "MessageEnvironmentConfig", "ActorEnvironmentConfig", "VectorEnvironmentConfig",
        "IFEnvironmentConfig", "RLGymConfig", "RLGymEnvironmentConfig",
        "CompositeRubricConfig", "GroupTermConfig", "RewardTermConfig",
        "LoggingConfig", "MetricsConfig", "PeriodicDiagnosticsConfig", "ProfilingConfig",
        "RLDiagnosticsConfig", "TensorBoardConfig", "CheckpointSchedule",
    } <= config
    for relative in (
        "titaninfra/engine/rl.py",
        "titaninfra/data/sft/rl_assembler.py",
    ):
        assert not (REPO_ROOT / relative).exists(), relative

    findings = []
    for relative in _public_view_files():
        if not relative.startswith(("titaninfra/", "docs/", "tests/")) and relative not in {
            "pyproject.toml", "requirements.txt", "requirements-dev.txt", "THIRD_PARTY_NOTICES.md",
        }:
            continue
        if relative == "tests/test_public_snapshot.py":
            continue
        path = REPO_ROOT / relative
        if not (path.is_file() and path.suffix.lower() in {".py", ".md", ".txt", ".toml"}):
            continue
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not re.search(r"\bverl\b", line, re.IGNORECASE):
                continue
            # The only tolerated occurrence in tests is the banned-module
            # declaration of a dependency-boundary guard; prose mentions of
            # the external framework must use the public wording.
            if relative.startswith("tests/") and _VERL_GUARD_LINE.search(line):
                continue
            findings.append(f"{relative}:{line_number}")
    assert not findings, f"VERL references remain: {findings}"


def test_grain_training_dependencies() -> None:
    """The shared collators require TorchData even without the data extra."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    train = project["optional-dependencies"]["train"]
    assert project["requires-python"] == ">=3.12"
    engine = "0.5.0+titaninfra.grain019"
    assert {"grain==0.2.19", "torchdata==0.11.0", f"torchtitan=={engine}", "tiktoken==0.14.0"} <= set(train)
    assert {f"torchtitan[rl]=={engine}", "torchmonarch==0.8.1"} <= set(project["optional-dependencies"]["rl"])
    assert "pydantic>=2.12,<3" in project["dependencies"]
    assert "torchvision==0.29.2" in train
    assert not any(dep.startswith("mosaicml-streaming") for dep in train)


def test_grain_install_metadata(tmp_path):
    import os
    import sys

    def dist(name, version, requirements=""):
        metadata = tmp_path / f"{name}-1.dist-info" / "METADATA"
        metadata.parent.mkdir(exist_ok=True)
        metadata.write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requirements}", encoding="utf-8")

    dist("torchtitan", "0.5.0+titaninfra.grain019")
    dist(
        "titaninfra",
        "1",
        'Provides-Extra: train\nRequires-Dist: torch==2.16.0\n'
        'Requires-Dist: transformers==5.25.1; extra == "train"\n'
        'Requires-Dist: missing-train-lib>=1; extra == "train" and python_version >= "3"\n'
        'Requires-Dist: ignored-lib; extra == "eval" or python_version < "3"\n',
    )
    dist("transformers", "5.20.2")
    dist("torch", "2.15.0+cu132")

    def verify():
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts/verify_install.sh"), "--quick"],
            env=dict(os.environ, PYTHON_BIN=sys.executable, PYTHONPATH=str(tmp_path)),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        return result.stderr

    errors = verify()
    assert "torch==2.16.0: installed 2.15.0+cu132" in errors
    assert "transformers==5.25.1: installed 5.20.2" in errors
    assert "missing-train-lib>=1: missing" in errors
    assert "ignored-lib" not in errors
    dist("torch", "2.16.0+cu132")
    errors = verify()
    assert "torch==" not in errors and "transformers==5.25.1" in errors


def test_standard_docker_runtime() -> None:
    """The public Dockerfile reproduces the pinned CPU/GPU runtime."""
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert text.splitlines()[0] == (
        "FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04"
        "@sha256:6435dc5a825b0095648d87a3c91240fd7788a85fafaf215739544d389ab74366"
    )
    assert "cuda-toolkit-13-2=13.2.2-1 " in text
    assert 'cuda-toolkit-13-2)" = 13.2.2-1 && nvcc --version' in text
    assert r"printf 'torch==2.16.0+cu132\ntransformers==5.25.1\n' > /opt/constraints.txt" in text
    assert "PIP_CONSTRAINT=/opt/constraints.txt" in text
    assert "ENV TORCH_VERSION=2.16.0" in text.splitlines()
    assert '"torch==${TORCH_VERSION}+cu132"' in text
    assert "python -m pip install 'cuda-toolkit[curand]==13.2.2'" in text
    assert "python3-venv" in text
    assert "cfd0d6e12a137fd36175b5fa3a69d240705894da" in text
    assert "scripts/_build_grain_models.py" in text
    assert "COPY titaninfra/models/base/" in text and "COPY titaninfra/models/common/" in text
    assert "build_grain_engine.sh --local-models /opt/torchtitan" in text
    assert "flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl" in text
    assert 'RUN python -m pip install -r requirements.txt /opt/wheels/*.whl -e ".[train,data,eval,rl]"' in text
    assert "grain.__version__ == '0.2.19'" in text
    assert "&& python -m pip check " in text
    assert "version('transformers') == '5.25.1'" in text
    assert "torch.__version__ == '${TORCH_VERSION}+cu132'" in text
    assert "version('cuda-toolkit') == '13.2.2'" in text
    assert "requirements.txt" in text
    assert "mosaicml/streaming.git" not in text
    assert "python -m pip wheel --no-deps -w /opt/wheels ." not in text
    assert "check_grain_runtime()" in text and "0.5.0+titaninfra.grain019" in text
    assert "ARG VLLM_VERSION=0.35.0" in text
    # The source build must advertise the same Python dependency that the
    # final layer checks alongside the precompiled kernels.
    build, final = text.rsplit("\nRUN ", 1)
    assert 'VLLM_VERSION_OVERRIDE="${VLLM_VERSION}+titaninfra.cu132.fi078"' in build
    assert 'VLLM_PRECOMPILED_WHEEL_COMMIT="$vllm_commit"' in build
    assert "vllm.__version__ == version('vllm')" in build
    assert "VLLM_USE_PRECOMPILED_RUST=1" in build
    assert "VLLM_USE_PRECOMPILED=1" not in build
    assert build.index("flashinfer-python==0.7.8/") < build.index("python tools/use_existing_torch.py")
    assert (
        "flashinfer_python-0.7.8-py3-none-any.whl#sha256="
        "6892a80a909c4a3b6f9b20ca60e7d748477f79432873c78d8383ae3eace8923b" in build
    )
    assert "flashinfer-python==0.7.8" in final
    assert (
        "flashinfer_cubin-0.7.8-py3-none-any.whl#sha256="
        "fafb513bf4f891ebfcafd66fda374cdd4c5ea329a9c61f5cffd392ea12ef50c9" in final
    )
    assert final.index("flashinfer_cubin-") < final.index("python -m pip check") < final.index("CMD ")
    assert "version('flashinfer-cubin')" in final and "requires('vllm')" in final
    dockerfiles = [
        relative
        for relative in _public_view_files()
        if relative == "Dockerfile" or relative.lower().endswith(".dockerfile")
    ]
    assert dockerfiles == ["Dockerfile", "docker/titaninfra-full.Dockerfile"]
    assert (REPO_ROOT / ".dockerignore").is_file()


def test_full_gpu_environment_definition() -> None:
    """The complete upstream GPU environment is public without internal history."""
    text = (REPO_ROOT / "docker" / "titaninfra-full.Dockerfile").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04" in text
    assert "ARG TORCH_VERSION=2.16.0" in text
    assert "FlashMLA" in text
    assert "DeepEP" in text
    assert "vllm" in text
    assert "mosaicml" not in text.lower()
    assert "docker.m.daocloud.io" not in text
    assert "verl" not in text.lower()
    assert not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text), "Dockerfile text must be English"


def test_bsd_license_metadata() -> None:
    """The public package consistently uses BSD 3-Clause like TorchTitan."""
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("BSD 3-Clause License")
    assert "TitanInfra Contributors" in license_text
    for clause in (
        "Redistributions of source code must retain",
        "Redistributions in binary form must reproduce",
        "Neither the name of the copyright holder",
    ):
        assert clause in license_text

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "BSD-3-Clause"
    assert not any("MIT License" in classifier for classifier in project["classifiers"])

    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "TorchTitan (BSD 3-Clause)" in notices
    assert "BSD 3-Clause" in notices
    assert "verl" not in notices.lower()


def _public_markdown_files() -> list[Path]:
    view = set(_public_view_files())
    candidates = list(REPO_ROOT.glob("*.md"))
    for subtree in ("docs", "recipes", "examples", "scripts", "titaninfra"):
        candidates.extend((REPO_ROOT / subtree).rglob("*.md"))
    return sorted(path for path in candidates if str(path.relative_to(REPO_ROOT)) in view)


def _markdown_links(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)


def test_bilingual_doc_pairs_exist() -> None:
    """Required bilingual pairs exist; architecture and research are English-only."""
    english = {path.name for path in (REPO_ROOT / "docs" / "en").glob("*.md")}
    chinese = {path.name for path in (REPO_ROOT / "docs" / "zh-CN").glob("*.md")}
    required = {"api.md", "config.md", "data.md", "message-system.md", "training.md", "development.md"}
    required.update({"kimi-vl-5d.md", "public-api.md", "training-settings.md", "rl.md", "rl-settings.md"})
    assert required <= english
    assert required <= chinese
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "README.zh-CN.md").is_file()


def _config_guide_names(source: Path) -> tuple[set[str], set[str]]:
    """Collect exported settings and inherited fields, including those on private base classes."""
    public = set(_literal_all_assignment(source / "__init__.py"))
    rl_modules = {
        "agent", "datasets", "environment", "expert_replay", "gpu", "gym", "llm_judge", "repetition", "rl", "task_pair", "vllm"
    }
    classes = {}
    rl = set()
    for path in source.glob("*.py"):
        if path.stem.startswith("_"):
            continue
        for cls in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(cls, ast.ClassDef):
                classes[cls.name] = cls
                if path.stem in rl_modules:
                    rl.add(cls.name)

    def fields(names):
        required = set(names)
        pending = list(names)
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen or name not in classes:
                continue
            seen.add(name)
            cls = classes[name]
            pending.extend(base.id for base in cls.bases if isinstance(base, ast.Name))
            required.update(
                node.target.id for node in cls.body
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and not node.target.id.startswith("_") and "ClassVar" not in ast.unparse(node.annotation)
            )
        return required

    shared = {"RLDiagnosticsConfig", "RolloutParityConfig", "MetricQueueConfig", "ResourceMonitorConfig"}
    return fields(public - rl), fields(public & (rl | shared))


def test_bilingual_api_coverage() -> None:
    """Catch missing public names in the API guides without importing training dependencies."""
    source = REPO_ROOT / "titaninfra"
    train, rl = _config_guide_names(source / "config")
    for package, required, guides in (
        (source, train, ("api", "public-api", "config", "training-settings")),
        (source / "rl", rl, ("rl", "rl-settings")),
    ):
        required.update(_literal_all_assignment(package / "__init__.py"))
        for language in ("en", "zh-CN"):
            root = REPO_ROOT / "docs" / language
            text = "\n".join((root / f"{page}.md").read_text(encoding="utf-8") for page in guides)
            code = " ".join(re.findall(r"`([^`\n]+)`", text))
            missing = required - set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", code))
            assert not missing, f"{language} {package.name} guide lacks {sorted(missing)}"


def _heading_slug(heading: str) -> str:
    """Approximate GitHub's heading anchors, including Chinese headings."""
    text = re.sub(r"[`*~]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- \u3400-\u9fff]", "", text)
    return text.replace(" ", "-")


def test_markdown_links_resolve() -> None:
    """Local documentation links and their optional heading anchors resolve."""
    broken = []
    anchors: dict[Path, set[str]] = {}
    for document in _public_markdown_files():
        for link in _markdown_links(document):
            clean = link.strip()
            target, _, anchor = clean.partition("#")
            target = target.split(" ", 1)[0]
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (document.parent / target).resolve() if target else document
            if not resolved.exists():
                broken.append(f"{document.relative_to(REPO_ROOT)} -> {link}")
                continue
            if anchor and resolved.suffix == ".md":
                if resolved not in anchors:
                    text = resolved.read_text(encoding="utf-8")
                    # The bilingual API guides also provide stable, language-independent fragment IDs.
                    anchors[resolved] = {
                        _heading_slug(match.group(1))
                        for match in re.finditer(r"^#{1,6}\s+(.+?)\s*$", text, re.MULTILINE)
                    }
                    anchors[resolved].update(re.findall(r"""<a\s+(?:id|name)=["']([^"']+)["']""", text))
                if anchor not in anchors[resolved]:
                    broken.append(f"{document.relative_to(REPO_ROOT)} -> missing anchor {link}")
    assert not broken, "broken local Markdown links:\n" + "\n".join(broken)


def test_architecture_guide_is_complete() -> None:
    """The consolidated architecture guide covers the full system path."""
    path = REPO_ROOT / "docs" / "en" / "architecture.md"
    text = path.read_text(encoding="utf-8")
    for section in ("Data streams", "Message system", "Model adaptation", "Distributed execution"):
        assert section in text, f"architecture guide lacks {section}"


def test_research_guide_is_complete() -> None:
    """The consolidated research guide covers the main design rationales."""
    path = REPO_ROOT / "docs" / "en" / "research.md"
    text = path.read_text(encoding="utf-8")
    for section in ("Native training encoders", "Muon", "Multimodal", "Tool use"):
        assert section in text, f"research guide lacks {section}"


def test_research_guides_are_linked_from_navigation() -> None:
    """README, API, and development navigation link both complete guides."""
    for relative in ("README.md", "README.zh-CN.md"):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "docs/en/architecture.md" in text
        assert "docs/en/research.md" in text
    for relative in ("docs/en/api.md", "docs/en/development.md"):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "architecture.md" in text
        assert "research.md" in text


def test_message_system_spec_is_complete() -> None:
    """The dedicated Message specification covers schema, runtime, and limits."""
    for language in ("en", "zh-CN"):
        text = (REPO_ROOT / "docs" / language / "message-system.md").read_text(encoding="utf-8")
        for section in ("Block", "Loss", "History", "Tool", "Grain", "tokenize_sample"):
            assert section.lower() in text.lower(), f"{language} Message spec lacks {section}"
    for relative in ("README.md", "README.zh-CN.md"):
        assert "message-system.md" in (REPO_ROOT / relative).read_text(encoding="utf-8")


def test_public_recipes_leave_input_dispatch_to_the_training_stage() -> None:
    for folder in ("examples", "recipes", "docs/assets"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "TrainConfig":
                    assert {"data_loading", "data_backend"}.isdisjoint(k.arg for k in node.keywords), path


def test_readme_release_focus() -> None:
    """Both READMEs lead with the data pipeline and complete recipes."""
    for relative, data_guide in (("README.md", "docs/en/data.md"), ("README.zh-CN.md", "docs/zh-CN/data.md")):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        for target in (
            data_guide.replace("data.md", "kimi-vl-5d.md"),
            "docs/en/architecture.md", "docs/en/research.md", data_guide, "LICENSE",
        ):
            assert target in text, f"{relative} does not link {target}"
        for stage in ("pretrain", "sft", "cpt", "grpo", "ppo"):
            script = f"docs/assets/kimi_vl/train_{stage}.py"
            assert script in text
            code = (REPO_ROOT / script).read_text(encoding="utf-8").rstrip()
            assert f"```python\n{code}\n```" in text
            assert 'name="kimi_k2_7/Kimi-VL-A3B"' in code
            train_calls = [
                node for node in ast.walk(ast.parse(code))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TrainConfig"
            ]
            assert len(train_calls) == 1, script
            settings = {item.arg: item.value for item in train_calls[0].keywords}
            assert "data_backend" not in settings, script
            assert not {"optimizer_name", "lr", "warmup_steps", "lr_decay_type"} & settings.keys(), script
            for key, expected in (("optimizer", "AdamWConfig"), ("scheduler", "CosineSchedulerConfig")):
                call = settings[key]
                assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == expected, script
            assert "data_loading" not in settings, script
            if stage in {"sft", "cpt"}:
                assert ast.literal_eval(settings["grain_budget_policy"]) == "cumulative", script
        for source in (relative, data_guide):
            page = (REPO_ROOT / source).read_text(encoding="utf-8")
            for option in ("data_loading", "streaming", "prefetch_depth", "environment.dataset"):
                assert option in page, f"{source} lacks {option}"
        for topic in ("proportion", "repeat", "choose", "pack", "RecordV1", "layer_lr_overrides", "param_dtype"):
            assert topic in text, f"{relative} lacks {topic}"
        if relative == "README.md":
            assert "from-scratch pretraining" in text
            assert "singular-value entropy" in text
            assert "One API for Pretrain, SFT, and CPT" in text
            assert "prepare data, define streams, run the same API" in text
        else:
            assert "从零构建" in text
            assert "奇异值熵" in text
            assert "一套 API 定义 Pretrain、SFT 和 CPT" in text
            assert "准备数据、定义 streams、调用同一套 API" in text


def test_no_removed_doc_links() -> None:
    """Navigation never sends public readers to removed internal material."""
    forbidden = re.compile(r"docs/superpowers|CLAUDE\.md|\.claude/|docs/research", re.IGNORECASE)
    findings = []
    for document in _public_markdown_files():
        for link in _markdown_links(document):
            if forbidden.search(link):
                findings.append(f"{document.relative_to(REPO_ROOT)} -> {link}")
    assert not findings, findings


def test_brand_assets() -> None:
    """The local vector logo and image-generation prompt express full-stack LM development."""
    logo = REPO_ROOT / "docs" / "assets" / "titaninfra-logo.svg"
    ET.parse(logo)
    for relative in ("README.md", "README.zh-CN.md"):
        assert "docs/assets/titaninfra-logo.svg" in (REPO_ROOT / relative).read_text(encoding="utf-8")


_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _python_comment_findings(files: list[str]) -> list[str]:
    findings = []
    for relative in files:
        if not relative.endswith((".py", ".pyi")):
            continue
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
            tree = ast.parse(text)
        except (tokenize.TokenError, SyntaxError) as exc:
            findings.append(f"{relative}: cannot check Python documentation: {exc}")
            continue
        # Always parse for syntax errors. CJK in strings may be written as Unicode escapes.
        if not _CJK.search(text) and not re.search(r"\\[uUN]", text):
            continue
        for token in tokens:
            if token.type == tokenize.COMMENT and _CJK.search(token.string):
                findings.append(f"{relative}:{token.start[0]}: {token.string.strip()[:100]}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Name) and node.func.id == "Field"
                or isinstance(node.func, ast.Attribute) and node.func.attr == "Field"
            ):
                for keyword in node.keywords:
                    if keyword.arg == "description" and any(
                        isinstance(part, ast.Constant) and isinstance(part.value, str) and _CJK.search(part.value)
                        for part in ast.walk(keyword.value)
                    ):
                        findings.append(f"{relative}:{keyword.lineno}: Field description contains CJK")
            # Covers module/class/function docstrings and standalone attribute
            # documentation strings after dataclass/Pydantic field declarations.
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and _CJK.search(node.value.value)
            ):
                findings.append(f"{relative}:{node.lineno}: documentation string contains CJK")
    return findings


def test_python_comments_and_docstrings_are_english() -> None:
    """Check comments, docstrings and Pydantic field descriptions in the public tree."""
    findings = _python_comment_findings(_public_view_files())
    assert not findings, "non-English Python documentation:\n" + "\n".join(findings[:30])


def _hash_comment(line: str, suffix: str = ".sh") -> str:
    """Return the first unquoted comment, preserving hashes embedded in words."""
    shell = suffix not in (".toml", ".yaml", ".yml")
    quote = ""
    escaped = False
    boundary = True
    for char_index, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\" and (quote == '"' or (shell and not quote)):
            escaped = True
        elif quote:
            if char == quote:
                quote = ""
        elif char in "\"'" and (shell or boundary or line[char_index - 1] in "=:[{,"):
            quote = char
        elif char == "#" and (boundary or suffix == ".toml"):
            return line[char_index:]
        else:
            boundary = char.isspace() or (shell and char in ";|&()<>")
            continue
        boundary = False
    return ""


def test_hash_comment_extraction() -> None:
    assert _hash_comment("  # full line") == "# full line"
    assert _hash_comment("RUN true  # trailing") == "# trailing"
    assert _hash_comment("echo https://example.org/#anchor") == ""
    assert _hash_comment('echo "value # text" \' # data\' # real') == "# real"
    assert _hash_comment(r'echo "a \" # text" \#literal') == ""
    assert _hash_comment("echo ${name#prefix} $#;#note") == "#note"
    assert _hash_comment('key = "# data"#note', ".toml") == "#note"


def test_cjk_in_hash_comments() -> None:
    assert _CJK.search(_hash_comment("# 中文"))
    assert _CJK.search(_hash_comment("echo ok # 中文"))
    assert not _CJK.search(_hash_comment('echo " # 中文" https://example.org/#中文 # English'))


def _script_comment_findings(files: list[str]) -> list[str]:
    findings = []
    for relative in files:
        path = REPO_ROOT / relative
        name = path.name.lower()
        docker = name.startswith("dockerfile") or name.endswith(".dockerfile")
        git_config = name in {".gitignore", ".gitattributes", ".dockerignore"}
        if not (docker or git_config) and path.suffix not in (".sh", ".bash", ".toml", ".yaml", ".yml"):
            continue
        if not path.is_file():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if git_config and not line.startswith("#"):
                continue
            comment = _hash_comment(line, ".dockerfile" if docker else path.suffix)
            if _CJK.search(comment):
                findings.append(f"{relative}:{lineno}: {comment[:100]}")
    return findings


def test_script_and_config_comments_are_english() -> None:
    findings = _script_comment_findings(_public_view_files())
    assert not findings, "non-English script/config comments:\n" + "\n".join(findings[:30])


def test_internal_comments_and_docstrings_are_english() -> None:
    tracked = _tracked_files()
    if not _is_internal_layout(tracked):
        return
    files = [path for path in tracked if path.startswith("internal/")]
    findings = _python_comment_findings(files) + _script_comment_findings(files)
    assert not findings, "non-English internal documentation:\n" + "\n".join(findings[:30])


def test_english_source_documentation_scope(tmp_path: Path) -> None:
    """Check source documentation while preserving multilingual data and runtime messages."""
    source = tmp_path / "config.py"
    source.write_text(
        'limit: int = Field(1, description="中文")\n'
        'mode: str = pd.Field(description=("mode " "中文"))\n'
        'item = Tool(description="中文")\n'
        'raise ValueError("中文")\n',
        encoding="utf-8",
    )
    assert _python_comment_findings([str(source)]) == [
        f"{source}:1: Field description contains CJK",
        f"{source}:2: Field description contains CJK",
    ]
    for text, expected in (
        ("# 中文", "# 中文"),
        (r'"\u4e2d"', "documentation string contains CJK"),
        (r'limit = Field(description="\U00004e2d")', "Field description contains CJK"),
        (r'mode = pd.Field(description="\N{CJK UNIFIED IDEOGRAPH-4E2D}")', "Field description contains CJK"),
    ):
        source.write_text(text, encoding="utf-8")
        assert _python_comment_findings([str(source)]) == [f"{source}:1: {expected}"]
    for invalid in ("if :\n", "x = (\n"):
        source.write_text(invalid, encoding="utf-8")
        (finding,) = _python_comment_findings([str(source)])
        assert finding.startswith(f"{source}: cannot check Python documentation:")
    for name in (".gitignore", ".gitattributes", ".dockerignore", "train.Dockerfile"):
        path = tmp_path / name
        path.write_text("# 中文\n", encoding="utf-8")
        assert _script_comment_findings([str(path)]) == [f"{path}:1: # 中文"]
