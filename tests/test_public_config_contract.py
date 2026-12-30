"""Guard the configuration boundary without starting a training runtime."""

import ast
import re
import subprocess
import sys
from dataclasses import FrozenInstanceError, is_dataclass, replace
from importlib import import_module
from importlib.util import resolve_name
from inspect import signature
from textwrap import dedent

import pytest

from tests.test_public_snapshot import REPO_ROOT, _literal_all_assignment, _public_markdown_files

PACKAGE = REPO_ROOT / "titaninfra"
CONFIG = PACKAGE / "config"


def _config_definitions(tree, public, package=None):
    """Resolve class bases without importing model implementations or their runtimes."""
    imports = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            module = statement.module or ""
            if statement.level and package:
                module = resolve_name("." * statement.level + module, package)
            for item in statement.names:
                imports[item.asname or item.name] = f"{module}.{item.name}"
        elif isinstance(statement, ast.Import):
            for item in statement.names:
                if item.asname:
                    imports[item.asname] = item.name

    bases = public | {"BaseModel", "RootModel", "ConfigModel"}

    def config_base(base):
        if isinstance(base, ast.Subscript):
            base = base.value
        if not isinstance(base, (ast.Name, ast.Attribute)):
            return False
        root, dot, tail = ast.unparse(base).partition(".")
        module, _, name = (imports.get(root, root) + dot + tail).rpartition(".")
        if not module:
            return name in bases
        if module.partition(".")[0] == "pydantic":
            return name in {"BaseModel", "RootModel"}
        return name in bases and (module == "titaninfra.config" or module.startswith("titaninfra.config."))

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and (node.name in public or any(map(config_base, node.bases))):
            yield node


def _exported_names(node):
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    else:
        return set()
    if node.value is None or not any(
        isinstance(target, ast.Name) and target.id in {"__all__", "_LAZY_EXPORTS"} for target in targets
    ):
        return set()
    return {
        item.value for item in ast.walk(node.value) if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }


def test_readme_indexes_cover_every_public_type_in_both_languages():
    expected = sorted(_literal_all_assignment(CONFIG / "__init__.py"))
    indexes = []
    examples = []
    for readme, locale in (("README.md", "en"), ("README.zh-CN.md", "zh-CN")):
        intro = (REPO_ROOT / readme).read_text(encoding="utf-8").split("\n## ", 1)[0]
        index = intro.split("<details open>", 1)[1].split("</details>", 1)[0]
        assert str(len(expected)) in index.split("</summary>")[0]
        names = re.findall(r"`([A-Za-z_]\w*)`", index)
        assert sorted(names) == expected, readme
        indexes.append(names)
        guide = (REPO_ROOT / "docs" / locale / "config.md").read_text(encoding="utf-8")
        overview, first_example = guide.split("```python\n", 1)
        assert str(len(expected)) in overview, locale
        examples.append(first_example.split("\n```", 1)[0])
    assert indexes[0] == indexes[1]
    assert examples[0] == examples[1]


def test_grain_concurrency_guide_and_recipe_fields_match():
    from titaninfra.config import TrainConfig

    removed = {"num_workers", "worker_cpu_cores", "multimodal_worker_cpu_ratio"}
    assert removed.isdisjoint(TrainConfig.model_fields)
    for mode in ("validation", "serialization"):
        fields = TrainConfig.model_json_schema(mode=mode)["properties"]
        assert removed.isdisjoint(fields)
        depth = fields["prefetch_depth"]
        assert (depth["default"], depth["minimum"], depth["maximum"]) == (2, 1, 64)
    for locale in ("en", "zh-CN"):
        guide = (REPO_ROOT / "docs" / locale / "config.md").read_text(encoding="utf-8")
        documented = re.findall(r"^\| `(\w+)` \|", guide, re.MULTILINE)
        assert "prefetch_depth" in documented and removed.isdisjoint(documented)


def test_mtp_config_loads_saved_settings_and_checks_model_support():
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.config import MTPConfig, RLConfig

    base = _make_config()
    assert base.mtp is None and "mtp" not in base.model_dump()
    draft = MTPConfig(raw_model_path="/models/mini")
    with pytest.raises(ValueError, match="mtp requires"):
        base.model_copy(update={"mtp": draft})

    saved = base.model_dump()
    saved["model"]["name"] = "inkling2_loop/Mini"
    saved["renderer"] = {"family": "inkling2_loop"}
    saved["algorithm"]["expert_replay"] = {"enabled": False}
    saved["mtp"] = {"raw_model_path": "/models/mini"}
    config = RLConfig.model_validate(saved)
    assert config.mtp == draft
    assert RLConfig.model_validate_json(config.model_dump_json()).mtp == draft
    assert config.generator == base.generator


@pytest.mark.parametrize("section", ["CompileCacheConfig", "KernelConfig"])
def test_restart_and_kernel_examples_run_in_a_fresh_cpu_process(section):
    examples = []
    for locale in ("en", "zh-CN"):
        text = (REPO_ROOT / "docs" / locale / "config.md").read_text(encoding="utf-8")
        guide = text.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
        examples.append(guide.split("```python\n", 1)[1].split("\n```", 1)[0])
    assert examples[0] == examples[1]
    check = "import sys\nassert not {'torch', 'triton', 'vllm', 'torchtitan'} & sys.modules.keys()"
    subprocess.run([sys.executable, "-c", examples[0] + "\n" + check], cwd=REPO_ROOT, check=True)


@pytest.mark.parametrize(
    ("readme", "locale", "heading"),
    [("README.md", "en", "Rollout supervision"), ("README.zh-CN.md", "zh-CN", "Rollout 监督范围")],
)
def test_rollout_supervision_replaces_the_readme_grpo_sampling_settings(readme, locale, heading):
    def example(path, section):
        text = path.read_text(encoding="utf-8").split(f"\n{section}\n", 1)[1]
        return text.split("```python\n", 1)[1].split("\n```", 1)[0]

    recipe = example(REPO_ROOT / readme, "### GRPO").split('if __name__ == "__main__":', 1)[0]
    supervision = example(REPO_ROOT / "docs" / locale / "rl.md", f"## {heading}")
    recipe = recipe.replace("ExpertReplayConfig(enabled=True)", "ExpertReplayConfig(enabled=False)")
    recipe, count = re.subn(r"(?ms)^rollout = RolloutConfig\(.*?^\)$", lambda _: supervision, recipe)
    assert count == 1
    namespace = {"__name__": "guide"}
    exec(recipe, namespace)
    config = namespace["config"]
    assert not config.algorithm.expert_replay.enabled
    assert config.rollout == namespace["rollout"] and config.rollout.message_mask is not None
    generator = config.generator_for_replica(0)
    assert (generator.temperature, generator.max_tokens, generator.seed) == (1.0, 512, 42)
    assert config.rollout.max_prompt_tokens + config.rollout.max_response_tokens == 2560


def test_monitoring_has_one_typed_owner_and_independent_checkpoints():
    from titaninfra.config import (
        CheckpointSchedule,
        LoggingConfig,
        MetricsConfig,
        MoEHealthConfig,
        PeriodicDiagnosticsConfig,
        ProfilingConfig,
        RLConfig,
        RLDiagnosticsConfig,
        TensorBoardConfig,
        TrainConfig,
    )

    assert TrainConfig.model_fields["logging"].annotation is LoggingConfig
    assert "diagnostics" not in TrainConfig.model_fields | RLConfig.model_fields
    assert "resources" not in LoggingConfig.model_fields
    assert not hasattr(LoggingConfig, "preset")
    logging = LoggingConfig()
    assert logging.enabled and isinstance(logging.tensorboard, TensorBoardConfig)
    assert logging.tensorboard.enabled and MetricsConfig().enabled
    assert isinstance(logging.profiling, ProfilingConfig)
    assert isinstance(logging.rl, RLDiagnosticsConfig)
    assert logging.rl.block_metrics is False
    probes = PeriodicDiagnosticsConfig()
    assert isinstance(probes.moe_health, MoEHealthConfig)
    assert probes.moe_health.loop_drift and not probes.block_metrics.enabled

    for monitoring in (False, True):
        for saves in (False, True):
            policy = LoggingConfig(enabled=monitoring, checkpoint=CheckpointSchedule(enabled=saves))
            restored = LoggingConfig.model_validate_json(policy.model_dump_json())
            assert restored.enabled is monitoring
            assert restored.checkpoint is not None
            assert restored.checkpoint.enabled is restored.save_weights is saves


def test_readme_performance_defaults_match_both_languages_and_the_public_schema():
    from titaninfra.config import (
        AdamWConfig,
        CompileCacheConfig,
        DistMuonConfig,
        KernelConfig,
        ModelConfig,
        TrainConfig,
    )

    configs = (CompileCacheConfig, ModelConfig, TrainConfig, AdamWConfig, DistMuonConfig)
    schemas = {model.__name__: model for model in configs}
    tables = []
    for readme in ("README.md", "README.zh-CN.md"):
        intro = (REPO_ROOT / readme).read_text(encoding="utf-8").split("\n## ", 1)[0]
        fields = {}
        rows = re.sub(r"^\| \[(`[^\n`]+`)\]\([^)]+\) \|", r"| \1 |", intro, flags=re.MULTILINE)
        owners = "|".join(schemas)
        for owner, cell in re.findall(rf"^\| `({owners})` \| ([^|]+) \|", rows, re.MULTILINE):
            for assignment in re.findall(r"`([^`]+)`", cell):
                name, literal = assignment.split("=", 1)
                field = schemas[owner].model_fields[name]
                assert not field.is_required() and (owner, name) not in fields
                value = ast.literal_eval(literal)
                default = field.get_default(call_default_factory=True)
                assert type(value) is type(default) and value == default, (readme, owner, name)
                fields[owner, name] = literal
        assert {owner for owner, _ in fields} == schemas.keys()
        kernels = ModelConfig.model_fields["kernels"].get_default(call_default_factory=True)
        assert kernels == KernelConfig(overrides=())
        assert re.findall(r"^\| `ModelConfig\.kernels` \| `([^`]+)` \|", rows, re.MULTILINE) == [repr(kernels)]
        cold = re.findall(r"`TITANINFRA_COMPILE_CACHE='([^']+)'`", intro)
        assert len(cold) == 1
        assert CompileCacheConfig.from_env({"TITANINFRA_COMPILE_CACHE": cold[0]}) == CompileCacheConfig(mode="cold")
        assert {
            ("CompileCacheConfig", "mode"),
            ("ModelConfig", "cpu_offload"),
            ("ModelConfig", "ac_offload_block_input"),
            ("AdamWConfig", "adamw_moment_cpu_offload_fraction"),
            ("DistMuonConfig", "dist_muon_compile_ns"),
            ("DistMuonConfig", "dist_muon_ns_backend"),
            ("DistMuonConfig", "max_nccl_ctas_for_comms"),
        } <= fields.keys()
        tables.append(fields)
    assert tables[0] == tables[1]


def test_public_markdown_uses_the_config_entry_point_and_required_fields():
    """Inspect examples without executing training, downloads or shell commands."""
    import titaninfra.config as config

    public = set(config.__all__)
    required = {}
    accepted = {}
    constructors = {}
    for name in public:
        cls = getattr(config, name)
        if is_dataclass(cls):
            constructors[name] = signature(cls)
            continue
        fields = getattr(cls, "model_fields", {})
        required[name] = {key for key, field in fields.items() if field.is_required()}
        if fields:
            accepted[name] = set(fields)
    python = re.compile(r"^[ \t]*```(?:python3?|py)[ \t]*\n(.*?)^[ \t]*```", re.MULTILINE | re.DOTALL)
    for document in _public_markdown_files():
        text = document.read_text(encoding="utf-8")
        for block in python.finditer(text):
            tree = ast.parse(dedent(block[1]), filename=str(document))
            ast.increment_lineno(tree, text.count("\n", 0, block.start()) + 1)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "titaninfra":
                    names = {alias.name for alias in node.names}
                    invalid = names - public if node.module == "titaninfra.config" else names & public
                    assert not invalid, f"{document}:{node.lineno} check config imports {sorted(invalid)}"
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    assert (node.value.id, node.attr) != ("LoggingConfig", "preset"), (document, node.lineno)
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                keys = {keyword.arg for keyword in node.keywords}
                if node.func.id in accepted:
                    unknown = keys - accepted[node.func.id] - {None}
                    assert not unknown, f"{document}:{node.lineno} {node.func.id} unknown fields {sorted(unknown)}"
                if node.func.id in constructors and None not in keys and not any(
                    isinstance(arg, ast.Starred) for arg in node.args
                ):
                    try:
                        constructors[node.func.id].bind(*node.args, **{kw.arg: kw.value for kw in node.keywords})
                    except TypeError as exc:
                        raise AssertionError(f"{document}:{node.lineno} {node.func.id} {exc}") from exc
                if not node.args and None not in keys:
                    missing = required.get(node.func.id, set()) - keys
                    assert not missing, f"{document}:{node.lineno} {node.func.id} needs {sorted(missing)}"


def test_frozen_configs_keep_positional_construction_and_have_one_public_import(tmp_path):
    from titaninfra.config import BlockTag, EvalConfig, LLMJudgeConfig, RoleTag, TemplateConfig

    role = RoleTag("user", "end")
    block = BlockTag("<think>", "</think>")
    template = TemplateConfig("test", {"user": role}, {"thinking": block})
    evaluation = EvalConfig(tmp_path, tmp_path / "q.jsonl", tmp_path / "out", "qwen3", "jsonl")
    judge = LLMJudgeConfig("https://judge.example/v1", "grader")
    for instance in (role, block, template, evaluation, judge):
        assert is_dataclass(instance)
        with pytest.raises(FrozenInstanceError):
            setattr(instance, next(iter(signature(type(instance)).parameters)), None)
    assert replace(evaluation, limit=1).limit == 1 and evaluation.limit is None
    assert judge.endpoint == "https://judge.example/v1/chat/completions"
    with pytest.raises(ValueError, match="max_retries"):
        replace(judge, max_retries=4)

    for path in (
        "titaninfra.eval", "titaninfra.eval.offline", "titaninfra.eval.api", "titaninfra.eval.cli",
        "titaninfra.rl.rubrics.llm_judge", "titaninfra.data.template_registry",
    ):
        module = import_module(path)
        for cls in (BlockTag, EvalConfig, LLMJudgeConfig, RoleTag, TemplateConfig):
            assert not hasattr(module, cls.__name__), (path, cls.__name__)


def test_models_live_in_config_and_recipes_use_the_public_import():
    """Inspect actual imports and class bases. Trusted dataset factory strings are data."""
    _check_config_ownership(("titaninfra", "recipes", "examples", "scripts", "docs/assets"))


def test_config_ownership_distinguishes_external_bases_with_the_same_short_name():
    tree = ast.parse(dedent("""
        from torchtitan.models.base import BaseModel
        from torchtitan.components.renderer import RendererConfig
        from pydantic import BaseModel as Schema
        from titaninfra.config import RendererConfig as RecipeRenderer
        import pydantic as pd

        class Network(BaseModel): pass
        class Renderer(RendererConfig): pass
        class Settings(Schema): pass
        class Rule(RecipeRenderer): pass
        class Table(pd.RootModel[list[str]]): pass
    """))
    assert [node.name for node in _config_definitions(tree, {"RendererConfig"})] == ["Settings", "Rule", "Table"]


def _check_config_ownership(folders):
    public = set(_literal_all_assignment(CONFIG / "__init__.py"))
    problems = []
    for namespace in ("rl", "rl/agent", "rl/backends/vllm", "rl/gym", "monitoring"):
        old = PACKAGE / namespace / "config"
        if old.with_suffix(".py").exists() or old.is_dir():
            problems.append(f"{namespace}/config restores an obsolete entry point")

    for folder in folders:
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if CONFIG in path.parents:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            relative = path.relative_to(REPO_ROOT)
            for statement in tree.body:
                names = _exported_names(statement)
                # A package-level import also enables direct imports outside __all__.
                if folder == "titaninfra" and path.name == "__init__.py" and isinstance(statement, ast.ImportFrom):
                    names.update(alias.asname or alias.name for alias in statement.names)
                if leaked := public & names:
                    problems.append(f"{relative}:{statement.lineno} re-exports {sorted(leaked)}")
            package = ".".join(relative.parent.parts) if folder == "titaninfra" else None
            for node in _config_definitions(tree, public, package):
                problems.append(f"{relative}:{node.lineno} defines {node.name} outside titaninfra/config")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level and folder == "titaninfra":
                        module = resolve_name("." * node.level + module, ".".join(relative.parent.parts))
                    for alias in node.names:
                        if alias.name not in public or module.split(".")[0] != "titaninfra":
                            continue
                        if module == "titaninfra.config":
                            continue
                        problems.append(f"{relative}:{node.lineno} imports {alias.name} from {module}")
    assert not problems, "\n".join(problems)


def test_public_types_are_eager_and_independent_of_runtime_packages():
    """Use a fresh interpreter so an earlier test cannot preload a missing export or backend."""
    script = dedent("""
        import importlib
        import pkgutil
        import sys
        from dataclasses import is_dataclass
        from enum import Enum

        sys.path.insert(0, sys.argv[1])
        blocked = {
            "torch", "torchtitan", "triton", "vllm", "monarch", "torchstore", "ray",
            "transformers", "datasets", "grain", "wandb", "trackio", "tensorboard",
            "titaninfra.trainer", "titaninfra.engine", "titaninfra.rl", "titaninfra.monitoring",
            "titaninfra.eval", "titaninfra.data.template_registry",
        }

        class Guard:
            def find_spec(self, fullname, path, target=None):
                if fullname in blocked:
                    raise AssertionError(f"Configuration imported {fullname}")

        sys.meta_path.insert(0, Guard())
        import titaninfra.config as config
        from pydantic import BaseModel

        public = set(config.__all__)
        assert len(public) == len(config.__all__)
        assert "_LAZY_EXPORTS" not in vars(config)
        assert public <= vars(config).keys(), public - vars(config).keys()
        for name in public:
            cls = vars(config)[name]
            assert cls.__module__.startswith("titaninfra.config."), name
            assert vars(sys.modules[cls.__module__])[name] is cls, name

        for info in pkgutil.iter_modules(config.__path__):
            if info.name.startswith("_"):
                continue
            module = importlib.import_module(f"titaninfra.config.{info.name}")
            assert "_LAZY_EXPORTS" not in vars(module), info.name
            for name, cls in vars(module).items():
                if name.startswith("_") or not isinstance(cls, type) or cls.__module__ != module.__name__:
                    continue
                model = issubclass(cls, BaseModel) and (cls.model_fields or name.endswith("Config"))
                record = is_dataclass(cls) and name.endswith(("Config", "Tag"))
                if issubclass(cls, Enum) or model or record:
                    assert name in public and vars(config)[name] is cls, name

        assert "inkling2_loop_settings" in public
        loop = config.inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
        assert loop.num_experts == 128
        assert list(loop.layer_lr_overrides.values()) == [0.5]
        assert "titaninfra.models" not in sys.modules

        assert config.ModelConfig.model_fields["lora"].annotation == config.LoRAConfig | None
        assert config.LoRAConfig.__module__ == "titaninfra.config.lora"
        assert config.LoRAConfig(rank=8).alpha == 16.0
        assert issubclass(config.CompactionConfig, config.BaseCompactionConfig)
        assert "policy" not in config.BaseCompactionConfig.model_fields
        assert config.CompactionConfig.model_fields["policy"].annotation is config.PolicyCompactionConfig
        assert not blocked.intersection(sys.modules)

        blocked.difference_update({"titaninfra.rl", "titaninfra.monitoring"})
        for package in (
            "titaninfra", "titaninfra.rl", "titaninfra.rl.algorithms",
            "titaninfra.rl.gym", "titaninfra.monitoring",
        ):
            module = importlib.import_module(package)
            lazy = vars(module).get("_LAZY_EXPORTS", {})
            exposed = public.intersection(module.__all__) | public.intersection(lazy)
            exposed.update(name for name in public if hasattr(module, name))
            assert not exposed, (package, exposed)
    """)
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(REPO_ROOT)], check=True, timeout=60)
