"""Executable checks for the public open-source snapshot contract."""

import ast
import io
import json
import re
import subprocess
import tokenize
import xml.etree.ElementTree as ET
from pathlib import Path

import tomllib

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

FORBIDDEN_PUBLIC_PATHS = (
    "CLAUDE.md",
    ".claude",
    "docs/superpowers",
    "experiments",
    "amp",
    "data",
    "env_scripts",
)


def test_required_public_docs_exist() -> None:
    """A public reader receives every document in the bilingual release set."""
    missing = [path for path in REQUIRED_PUBLIC_DOCS if not (REPO_ROOT / path).is_file()]
    assert not missing, f"missing public documents: {missing}"


def test_forbidden_public_paths_absent() -> None:
    """Internal agent notes, experiments, and root datasets stay out of the release."""
    tracked = _tracked_files()
    present = [
        path
        for path in FORBIDDEN_PUBLIC_PATHS
        if path in tracked or any(relative.startswith(path + "/") for relative in tracked)
    ]
    assert not present, f"internal paths still tracked: {present}"


def _tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [path for path in result.stdout.splitlines() if path]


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
    for relative in _tracked_files():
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
    for relative in _tracked_files():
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
    """Native RL has a dedicated public API; the legacy engine stays absent."""
    for module in (REPO_ROOT / "titaninfra" / "__init__.py", REPO_ROOT / "titaninfra" / "config" / "__init__.py"):
        exports = _literal_all_assignment(module)
        assert "RLConfig" not in exports
        assert "RLDataConfig" not in exports
    for relative in (
        "titaninfra/engine/rl.py",
        "titaninfra/data/sft/rl_assembler.py",
    ):
        assert not (REPO_ROOT / relative).exists(), relative

    rl_exports = set(_literal_all_assignment(REPO_ROOT / "titaninfra" / "rl" / "__init__.py"))
    assert {
        "RLConfig", "RLTrainer", "RLResult", "GRPOConfig", "PPOConfig",
        "PipelinedConfig", "MessageEnvironmentConfig", "ActorEnvironmentConfig",
        "IFEnvironmentConfig", "RLGymConfig", "RLGymEnvironmentConfig",
        "CompositeRubricConfig", "GroupTermConfig", "RewardTermConfig",
    } <= rl_exports

    findings = []
    for relative in _tracked_files():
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


def test_standard_docker_runtime() -> None:
    """The public Dockerfile reproduces the pinned CPU/GPU runtime."""
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04" in text
    assert "python3-venv" in text
    assert "3f967b109edc0c3653fd5a7c82152636a0cb6cdd" in text
    assert 'pip install --no-deps -e ".[data]"' in text
    assert "requirements.txt" in text
    assert "mosaicml/streaming.git" in text
    assert "python -m pip install --no-build-isolation --no-deps ." in text
    assert "1381ca1213fc95b6573efb44e5ec9f85c765ce1c" in text
    dockerfiles = [
        relative
        for relative in _tracked_files()
        if relative == "Dockerfile" or relative.lower().endswith(".dockerfile")
    ]
    assert dockerfiles == ["Dockerfile", "docker/titaninfra-full.Dockerfile"]
    assert (REPO_ROOT / ".dockerignore").is_file()


def test_full_gpu_environment_definition() -> None:
    """The complete upstream GPU environment is public without internal history."""
    text = (REPO_ROOT / "docker" / "titaninfra-full.Dockerfile").read_text(encoding="utf-8")
    assert "FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04" in text
    assert "TORCH_VERSION=2.15.0" in text
    assert "FlashMLA" in text
    assert "DeepEP" in text
    assert "vllm" in text
    assert "1381ca1213fc95b6573efb44e5ec9f85c765ce1c" in text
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
    return sorted(REPO_ROOT.glob("*.md")) + sorted((REPO_ROOT / "docs").rglob("*.md"))


def _markdown_links(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)


def test_bilingual_doc_pairs_exist() -> None:
    """Required bilingual pairs exist; architecture and research are English-only."""
    english = {path.name for path in (REPO_ROOT / "docs" / "en").glob("*.md")}
    chinese = {path.name for path in (REPO_ROOT / "docs" / "zh-CN").glob("*.md")}
    required = {"api.md", "config.md", "data.md", "message-system.md", "training.md", "development.md"}
    assert required <= english
    assert required <= chinese
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "README.zh-CN.md").is_file()


def _heading_slug(heading: str) -> str:
    """Approximate GitHub's heading anchors, including Chinese headings."""
    text = re.sub(r"[`*_~]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- \u3400-\u9fff]", "", text)
    return text.replace(" ", "-")


def test_markdown_links_resolve() -> None:
    """Local documentation links and their optional heading anchors resolve."""
    broken = []
    for document in _public_markdown_files():
        for link in _markdown_links(document):
            clean = link.strip()
            target, _, anchor = clean.partition("#")
            target = target.split(" ", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (document.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{document.relative_to(REPO_ROOT)} -> {link}")
                continue
            if anchor and resolved.suffix == ".md":
                headings = {
                    _heading_slug(match.group(1))
                    for match in re.finditer(r"^#{1,6}\s+(.+?)\s*$", resolved.read_text(encoding="utf-8"), re.MULTILINE)
                }
                if anchor not in headings:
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
        for section in ("Block", "Loss", "History", "Tool", "MDS", "tokenize_sample"):
            assert section.lower() in text.lower(), f"{language} Message spec lacks {section}"
    for relative in ("README.md", "README.zh-CN.md"):
        assert "message-system.md" in (REPO_ROOT / relative).read_text(encoding="utf-8")


def test_readme_release_focus() -> None:
    """Both READMEs lead with the data pipeline and complete recipes."""
    for relative, data_guide in (("README.md", "docs/en/data.md"), ("README.zh-CN.md", "docs/zh-CN/data.md")):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        for target in (
            "examples/api_tour.py", "examples/pretrain.py", "examples/sft.py",
            "docs/en/architecture.md", "docs/en/research.md", data_guide, "LICENSE",
        ):
            assert target in text, f"{relative} does not link {target}"
        for topic in ("proportion", "repeat", "choose", "pack", "stream_stats.json"):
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


def test_python_comments_and_docstrings_are_english() -> None:
    """Public Python comments and docstrings contain no Chinese characters."""
    cjk = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
    findings = []
    for relative in _tracked_files():
        if not relative.endswith(".py") or not relative.startswith(("titaninfra/", "tests/", "scripts/", "examples/")):
            continue
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
            tree = ast.parse(text)
        except (tokenize.TokenError, SyntaxError):
            continue
        for token in tokens:
            if token.type == tokenize.COMMENT and cjk.search(token.string):
                findings.append(f"{relative}:{token.start[0]}: {token.string.strip()[:100]}")
        for node in ast.walk(tree):
            # Covers module/class/function docstrings and standalone attribute
            # documentation strings after dataclass/Pydantic field declarations.
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and cjk.search(node.value.value)
            ):
                findings.append(f"{relative}:{node.lineno}: documentation string contains CJK")
    assert not findings, "non-English Python comments/docstrings:\n" + "\n".join(findings[:30])
