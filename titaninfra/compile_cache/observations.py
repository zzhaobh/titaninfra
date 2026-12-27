"""Read process-local compiler evidence at launch and shutdown without importing Torch."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ._dynamo import DynamoWindow
from .artifacts import COMPILER_CACHE_OPTIONS, COMPILER_CACHE_PATHS

# Never copy the full environment, raw policy JSON, or arbitrary backend-prefixed variables.
LAUNCH_ID_ENV = "TITANINFRA_COMPILE_CACHE_LAUNCH_ID"
_ENVIRONMENT = ("LOCAL_CACHE_ROOT", *COMPILER_CACHE_PATHS, *COMPILER_CACHE_OPTIONS)
_EVENTS = {"hits": "hit", "misses": "miss", "bypasses": "bypass"}
# Keep the PyTorch counter names. In 2.16 AsyncCompile.triton increments
# "miss" on entry, even for calls that then increment "hit".
INDUCTOR_EVENTS = (
    "async_compile_cache_miss",
    "async_compile_cache_hit",
    "select_algorithm_autotune",
    "select_algorithm_num_precompiles",
)
_FAMILIES = {
    "fx": ("inductor", {name: f"fxgraph_cache_{suffix}" for name, suffix in _EVENTS.items()}),
    "aot": ("aot_autograd", {name: f"autograd_cache_{suffix}" for name, suffix in _EVENTS.items()}),
    "inductor": ("inductor", {key: key for key in INDUCTOR_EVENTS}),
}
_BINDING = (
    LAUNCH_ID_ENV,
    "TITANINFRA_COMPILE_CACHE_MODE",
    *(k for k in COMPILER_CACHE_PATHS if k != "XDG_CACHE_HOME"),
    *COMPILER_CACHE_OPTIONS,
)


def valid_launch_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def vllm_inductor_layout(environment: Mapping[str, str], channel: Mapping[str, object]) -> str | None:
    """Recognize the pinned vLLM layouts for one model worker per dense generator."""
    if not valid_launch_id(environment.get(LAUNCH_ID_ENV)):
        return None
    for key, expected in (("rank", 0), ("dp_index", 0), ("model_world_size", 1)):
        if type(channel.get(key)) is not int or channel[key] != expected:
            return None
    root = environment.get("VLLM_CACHE_ROOT")
    path = environment.get("TORCHINDUCTOR_CACHE_DIR")
    if not isinstance(root, str) or not root.startswith("/") or not isinstance(path, str):
        return None
    prefix = f"{root}/torch_compile_cache/"
    if not path.startswith(prefix):
        return None
    relative = path[len(prefix) :]
    if re.fullmatch(r"[0-9a-f]{10}/rank_0_0/inductor_cache", relative):
        return "rank"
    if re.fullmatch(r"torch_aot_compile/[0-9a-f]{64}/inductor_cache", relative):
        return "aot"
    return None


@dataclass(frozen=True)
class TorchTitanSeed:
    """Witness the pinned set_determinism environment write around engine construction."""

    pid: int
    launch_id: str
    before: str | None
    after: str | None = None

    @classmethod
    def start(cls) -> TorchTitanSeed | None:
        launch_id = os.getenv(LAUNCH_ID_ENV)
        if launch_id is None or not valid_launch_id(launch_id):
            return None
        return cls(os.getpid(), launch_id, os.getenv("PYTHONHASHSEED"))

    def observed(self, torch_seed: int) -> TorchTitanSeed | None:
        # This changes what a new interpreter will inherit. Python has already
        # chosen the current interpreter's hash secret before importing Torch.
        after = os.getenv("PYTHONHASHSEED")
        if (
            self.pid == os.getpid()
            and self.launch_id == os.getenv(LAUNCH_ID_ENV)
            and after != self.before
            and after == str(torch_seed % 2**32)
        ):
            return replace(self, after=after)
        return None


def observed_environment() -> dict[str, str]:
    """Return only explicit cache settings and a validated launch identifier."""
    env = {key: value for key in _ENVIRONMENT if (value := os.environ.get(key)) is not None}
    if (launch_id := os.environ.get(LAUNCH_ID_ENV)) and valid_launch_id(launch_id):
        env[LAUNCH_ID_ENV] = launch_id
    return env


class _Snapshot:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.binding = tuple(os.environ.get(key) for key in _BINDING)
        module = sys.modules.get("torch._dynamo.utils")
        self.loaded = module is not None
        self.source = getattr(module, "__dict__", {}).get("counters")
        self.groups: dict[str, Mapping] = {}
        self.counts: dict[str, dict[str, int]] = {}
        self.valid = isinstance(self.source, Mapping)
        if not self.valid:
            return
        for family, (namespace, keys) in _FAMILIES.items():
            # Keep source identities to detect clear/repopulation even if new totals grew.
            if namespace not in self.source:
                continue
            group = self.source.get(namespace)
            if not isinstance(group, Mapping):
                self.valid = False
                return
            self.groups[family] = group
            self.counts[family] = {}
            for event, key in keys.items():
                if key in group:
                    value = group.get(key)
                    if type(value) is not int or value < 0:
                        self.valid = False
                        return
                    self.counts[family][event] = value


def process_compiler_totals() -> dict[str, object]:
    """Read current process totals once, including work before the first worker inventory.

    These counters may include earlier work in a reused process or start after
    a reset. They do not establish a per-job delta or attribute hits to a region.
    """
    snapshot = _Snapshot()
    if not snapshot.loaded:
        status = "not_loaded"
    elif not snapshot.valid:
        status = "unavailable"
    else:
        status = "observed" if any(snapshot.counts.values()) else "no_events"
    # The bounded Dynamo window cannot establish a cumulative process total.
    report: dict[str, object] = {
        "status": status,
        "pid": snapshot.pid,
        "dynamo_guarded_compiles": None,
        "dynamo_recompiles": None,
    }
    for family, (_, keys) in _FAMILIES.items():
        counts = snapshot.counts.get(family, {}) if snapshot.valid else {}
        report[family] = {event: counts.get(event) for event in keys}
    return report


class CompilerObservations:
    """Compare two snapshots in one process, leaving shared counters untouched.

    A newly recorded event in a sparse Counter starts at its first value.
    A missing event remains unknown. Report a copied FX bucket separately:
    even with continuous AOT counters, two samples cannot prove that a new
    bucket preserved its history or detect a reset that regrew past the baseline.
    """

    def __init__(self) -> None:
        self._start = _Snapshot()
        self._window = DynamoWindow()

    def finish(self, *, seed_change: TorchTitanSeed | None = None) -> dict[str, object]:
        start, end = self._start, _Snapshot()
        fx_replaced = "fx" in start.groups and start.groups["fx"] is not end.groups.get("fx")
        report: dict[str, object] = {
            "fx_group_replaced": fx_replaced,
            "start_pid": start.pid,
            "pid": end.pid,
            **{family: dict.fromkeys(keys) for family, (_, keys) in _FAMILIES.items()},
            "dynamo_guarded_compiles": None,
            "dynamo_recompiles": None,
        }
        if start.pid != end.pid:
            return report | {"status": "pid_changed"}
        expected = dict(zip(_BINDING, start.binding, strict=True))
        if seed_change is not None:
            if (
                seed_change.pid != start.pid
                or seed_change.launch_id != expected[LAUNCH_ID_ENV]
                or seed_change.before != expected["PYTHONHASHSEED"]
                or seed_change.after is None
            ):
                return report | {"status": "environment_changed"}
            expected["PYTHONHASHSEED"] = seed_change.after
        if tuple(expected.values()) != end.binding:
            return report | {"status": "environment_changed"}
        if seed_change is not None:
            report["torchtitan_pythonhashseed"] = seed_change.after
        if not start.loaded and not end.loaded:
            return report | {"status": "not_loaded"}
        if not end.valid or (start.loaded and not start.valid):
            return report | {"status": "unavailable"}
        if start.loaded and start.source is not end.source:
            return report | {"status": "reset"}
        # Torch 2.16 pattern_matcher.init_once_fakemode restores a copy of
        # the Inductor Counter. Accept this only with the original AOT bucket
        # and nondecreasing totals. A whole-registry clear replaces both.
        if "aot" in start.groups and start.groups["aot"] is not end.groups.get("aot"):
            return report | {"status": "reset"}
        if fx_replaced and ("aot" not in start.groups or "fx" not in end.groups):
            return report | {"status": "reset"}
        for family, previous in start.counts.items():
            if any(end.counts[family].get(key, -1) < value for key, value in previous.items()):
                return report | {"status": "reset"}
        for family, values in end.counts.items():
            previous = start.counts.get(family, {})
            report[family] = {
                event: values[event] - previous.get(event, 0) if event in values else None
                for event in _FAMILIES[family][1]
            }
        guarded, recompiled = self._window.counts()
        report.update(dynamo_guarded_compiles=guarded, dynamo_recompiles=recompiled)
        status = "observed" if guarded is not None or any(end.counts.values()) else "no_events"
        return report | {"status": status if start.loaded else "initialized_during_run"}
