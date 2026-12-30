"""Contract tests for ``titaninfra.rl.services.generator.GeneratorService`` (plan 2026-11-28-rl-sync-p2.md Task 4/5 seam).

The production module has since landed; this file remains the executable
contract pinning its behavior.

Expected public surface (``titaninfra.rl.services.generator``):

* ``GeneratorService(config: VLLMConfig, detokenize=None, generate_client=None,
  weight_client=None, parse_completion=None)``. ``config`` is the existing narrow
  ``titaninfra.config.VLLMConfig`` (both fake-ready clients
  are built from it); the two clients are keyword test seams whose defaults are
  the real ``VLLMGenerateClient`` / ``VLLMWeightClient`` builders. At least one
  message callable is required: the legacy ``detokenize=(token_ids) -> str``
  or the token-first ``parse_completion=(token_ids, finish_reason) ->
  assistant message mapping`` (``KimiVLRenderer.parse_completion`` in
  production, whose extra ``context`` parameter stays renderer-defaulted and
  is not propagated by this seam). No Monarch
  import of any kind (design doc §3.1: standalone services must not import
  Monarch), and no torch/vllm import — this is pure orchestration over the
  narrow HTTP clients.
* ``GeneratorStateError(RuntimeError)`` — lifecycle violations: use before
  ``start``, double ``start``, ``generate``/``probe`` while paused or closed,
  ``resume`` when not paused, any use after ``close``.
* ``GeneratorVerificationError(RuntimeError)`` — version/content verification
  failures: server not at ``default`` on ``start``, wrong/stale receipt,
  version not exactly committed+1, server weight label mismatch, empty
  checksum readback, stale-policy ``Completion``, ``probe`` under a version
  other than the committed one.
* ``GeneratorQuarantinedError(GeneratorStateError)`` — latched terminal state
  entered after any ``GeneratorVerificationError``: a half-updated or
  version-drifting generator must not continue generating. Quarantine blocks
  ``generate``/``probe``/``pause``/``resume``/``verify_and_resume`` (a failed
  verify must never be resumed into service), while ``current_version`` /
  ``checksum`` keep delegating (evidence gathering) and ``close`` stays
  idempotent. External ``asyncio.CancelledError`` is never rewritten and never
  latches quarantine.

Service contract pinned here:

* Weight-version label mapping (plan Global Constraints): trainer policy
  version ``0`` pairs with the fresh-server weight label ``"default"``; version
  ``N`` pairs with ``str(N)`` only after the trainer's single official
  ``send_weights`` transaction committed that label.
* async ``start()``: reads ``weight_client.current_version()`` and requires
  ``"default"`` (a server already carrying another label is not a fresh v0),
  then takes one nonempty ``weight_client.checksum()`` readback as the born
  evidence for version 0. Any later ``start`` is a ``GeneratorStateError``.
* async ``generate(request_id, token_ids, *, max_tokens=None) -> Completion``:
  forwards all arguments plus the constructor ``detokenize`` and
  ``parse_completion`` verbatim to
  ``generate_client.generate`` and returns the completion unchanged, but only
  while running (started, not paused, not quarantined, not closed) and only if
  ``completion.policy_version`` equals the committed version — a stale-policy
  completion is a ``GeneratorVerificationError`` that latches quarantine,
  never silently trained on.
* async ``pause(mode="abort", *, clear_cache=True)`` / async ``resume()``:
  forward verbatim to the weight client and gate generation: while paused,
  ``generate``/``probe`` refuse with ``GeneratorStateError``. ``resume`` when
  not paused is a ``GeneratorStateError``.
* async ``current_version() -> str`` / async ``checksum() -> dict[str, str]``:
  thin delegation, values returned verbatim.
* async ``verify_and_resume(version, receipt) -> WeightVerification`` — the second half of
  the commit transaction (the controller paused the generator and the trainer
  already ran the one official ``publish_weights``). It requires the paused
  state: called unpaused it raises a loud ``GeneratorStateError`` before any
  weight-client call, resumes nothing and latches no quarantine. Strict order
  once paused: (1) local receipt/version checks — ``receipt.policy_version ==
  version``, ``receipt.weight_version`` equals the expected label
  (``"default"`` for 0, ``str(N)`` for N), and ``version`` is exactly
  committed+1, all before any weight-client call; (2) ``weight_client.current_version()`` must equal the
  expected label; (3) ``weight_client.checksum()`` readback must be nonempty;
  (4) only then ``weight_client.resume()``. On success the service commits
  ``version`` (subsequent ``generate``/``probe`` run under it, and the real
  implementation re-aliases its generate client to
  ``policy_version=version`` / ``expected_weight_version=<label>`` so every
  completion is born under the committed weights). Any failure raises
  ``GeneratorVerificationError`` before ``resume``, latches quarantine and
  leaves the generator paused — a half-updated generator never keeps serving.
* async ``restore(version, receipt) -> WeightVerification`` — the runtime
  recovery path: after a fresh ``start()`` (service at v0/default) the
  controller/runtime pauses the generator and the already-resumed trainer
  publishes its current checkpoint version ``N``. Same verified resume as
  ``verify_and_resume`` (receipt certifies ``policy_version=version`` /
  ``weight_version=str(N)``, paused state required, server label must read
  ``str(N)``, checksum readback nonempty with the exact born key set, only
  then resume), except: only ``N >= 1`` is accepted (version 0 is the born
  state and can never be restored), the version may jump straight to any
  ``N`` (not just committed+1), and the returned
  :class:`~titaninfra.rl.types.WeightVerification` evidence carries
  ``previous_policy_version=0`` plus the checksum diff against the born
  baseline. Same failure semantics: verification failures latch quarantine
  and never resume; restore never touches the weight update lifecycle.
* async ``probe(version) -> Completion`` — born-fresh check under the
  committed version: requires ``version`` to be the committed version and the
  service to be running, then issues exactly one generate through the same
  client with the service's fixed probe token ids and a fresh request id on
  every call, asserting the returned ``completion.policy_version == version``.
  A version-mismatched probe answer latches quarantine.
* async ``close()`` — idempotent from any state, including before ``start``;
  afterwards every operation raises ``GeneratorStateError``.
* Sleep/wake phases (native vLLM ``--enable-sleep-mode``): the service tracks
  one explicit phase — ``awake`` / ``sleeping`` / ``weights_awake`` /
  ``ready_to_commit`` — never boolean combinations. async ``hibernate()``
  requires the paused state and ``VLLMConfig.enable_sleep_mode=True``
  (otherwise a loud :class:`GeneratorStateError` before any HTTP), and
  refuses ``VLLMConfig.sleep_level != 1`` with a loud
  :class:`GeneratorStateError` before any HTTP — the current partial LM
  publish path only supports level-1 sleep (weights offloaded to host
  memory); level 2 discards the weights and would require a full-weight
  restore. Only then it calls
  ``sleep_client.sleep(level=config.sleep_level, mode="wait")`` and requires
  ``is_sleeping()`` to read ``True`` — a 200 no-op from a server started
  without sleep mode fails closed with :class:`GeneratorVerificationError`
  and latches quarantine. async ``wake_for_publish()`` only from
  ``sleeping``: ``wake_up(tags=("weights",))`` must return ``False`` with
  ``is_sleeping()`` still ``True`` -> ``weights_awake`` (level-2 weights may
  be readable but uncommitted: generation, probes and verifies keep refusing).
  async ``complete_wakeup()`` only from ``weights_awake``:
  ``wake_up(tags=("kv_cache",))`` must return ``True`` with ``is_sleeping()``
  ``False`` -> ``ready_to_commit``; the service stays paused. Only from
  ``ready_to_commit`` do ``verify_and_resume``/``restore`` take the
  sleep-aware commit: the strict label/checksum verification is unchanged but
  the ``POST /resume`` is skipped (the kv-cache wakeup already restored the
  scheduler), and success returns the service to ``awake`` + unpaused. From
  ``sleeping``/``weights_awake`` both verify paths raise a loud
  :class:`GeneratorStateError` before any weight-client call; the legacy
  ``awake`` path keeps posting ``/resume`` exactly as before.

Responsibility boundary pinned here (no double commit):

* ``RLTrainerService.publish_weights`` (``tests/rl/test_trainer_service.py``)
  owns the ONE official weight-update transaction: HTTP metadata, NCCL
  rendezvous/transfer, and the server-side ``finish_weight_update(str(N))``
  labeling inside ``send_weights``. Its ``WeightPublishReceipt`` exists only
  after that finish succeeded.
* ``GeneratorService`` is a pure verifier: it must never call
  ``init_transfer_engine`` / ``start_update`` / ``update_weights`` /
  ``finish_update`` / ``reset_weights`` / ``compare``. In particular it has NO
  ``finish_update`` method at all — labeling the weights is the trainer's
  transaction, and finishing the same update round a second time from the
  generator side would double-commit it.
* Consequence for the actor layer: ``GeneratorActor.finish_update`` (pinned
  earlier by ``tests/rl/test_monarch_actors.py`` against the pre-Task-3 seam)
  has no counterpart on this service and must be removed/rewired to the
  controller seam (``trainer.train`` -> ``generator.pause`` ->
  ``trainer.publish_weights`` -> ``generator.verify_and_resume`` ->
  ``generator.probe``, per ``tests/rl/test_sync_controller.py``) when the
  services land. The P2 commit path must never route through the actor's
  ``finish_update`` endpoint.

Scope contract: fake clients record calls and return canned values verbatim;
no Monarch, no vLLM, no torch, no GPU numerics. Real-server verification is
reserved for the skipped remote case at the bottom (GPU dev node).
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from titaninfra.config import ExpertReplayConfig, VLLMConfig
from titaninfra.rl.backends.vllm.errors import VLLMVersionMismatchError
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.services.generator import (
    GeneratorQuarantinedError,
    GeneratorService,
    GeneratorStateError,
    GeneratorVerificationError,
)
from titaninfra.rl.types import Completion, WeightVerification

# The controller drives pause/verify_and_resume/probe. Recovery uses restore.
# Only a verified online pair may cross the separate pool admission barrier.
_PUBLIC_METHODS = frozenset(
    {
        "start",
        "generate",
        "pause",
        "resume",
        "current_version",
        "checksum",
        "verify_and_resume",
        "restore",
        "activate_pair",
        "probe",
        "hibernate",
        "wake_for_publish",
        "complete_wakeup",
        "close",
    }
)

# Weight-mutating calls the generator service must never make; the one
# official send_weights transaction lives inside RLTrainerService.publish_weights.
_FORBIDDEN_WEIGHT_CALLS = frozenset(
    {"init_transfer_engine", "start_update", "update_weights", "finish_update", "reset_weights", "compare"}
)
_ALLOWED_WEIGHT_CALLS = frozenset({"current_version", "checksum", "pause", "resume"})

_PROBE_TOKENS_NOTE = "the service's own fixed probe token ids"


def _detokenize(token_ids) -> str:
    return " ".join(str(token_id) for token_id in token_ids)


def _completion(request_id: str, policy_version: int) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _receipt(version: int) -> SimpleNamespace:
    """Duck-typed stand-in for RLTrainerService's frozen WeightPublishReceipt."""
    return SimpleNamespace(
        policy_version=version,
        weight_version="default" if version == 0 else str(version),
        backend="nccl",
        num_parameters=3,
        sender_rank=0,
        timings={"send_weights_s": 0.01},
    )


def _run(coro):
    """Run one coroutine in a fresh loop with a hang guard (repo convention)."""

    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


class _FakeGenerateClient:
    """Records the narrow generate seam; canned completion, no GPU numerics."""

    def __init__(self, events, completion):
        self._events = events
        self.completion = completion
        self.calls: list[tuple] = []
        self.fail: Exception | None = None
        self.block = False
        self.entered: asyncio.Event | None = None

    async def generate(
        self, request_id, token_ids, *, max_tokens=None, detokenize=None, parse_completion=None
    ):
        self.calls.append(
            ("generate", request_id, tuple(token_ids), max_tokens, detokenize, parse_completion)
        )
        self._events.append(("generate", request_id))
        if self.fail is not None:
            raise self.fail
        if self.block:
            if self.entered is not None:
                self.entered.set()
            await asyncio.Event().wait()  # released only by external cancellation
        return self.completion


class _FakeWeightClient:
    """Records the narrow weight seam; scripts version/checksum answers.

    The update-lifecycle methods exist only to be detected if called: the
    generator service must never touch them (double-commit guard).
    """

    def __init__(
        self,
        events,
        *,
        version_schedule: list[str] | None = None,
        checksums: dict[str, str] | None = None,
    ):
        self._events = events
        # Scripted server-side labels, one per current_version read: the real
        # label only advances when the TRAINER's send_weights finishes the
        # update round on the server, so this fake simulates that evolution.
        self._version_schedule = ["default"] if version_schedule is None else list(version_schedule)
        self._version_cursor = 0
        self.checksums = {"w1": "aa", "w2": "bb"} if checksums is None else dict(checksums)
        self.empty_checksums = False
        self.calls: list[tuple] = []
        self.fail: dict[str, Exception] = {}
        self.block: dict[str, asyncio.Event] = {}

    async def _gate(self, name: str) -> None:
        failure = self.fail.get(name)
        if failure is not None:
            raise failure
        entered = self.block.get(name)
        if entered is not None:
            entered.set()
            await asyncio.Event().wait()  # released only by external cancellation

    async def current_version(self) -> str:
        self.calls.append(("current_version",))
        self._events.append(("current_version",))
        await self._gate("current_version")
        index = min(self._version_cursor, len(self._version_schedule) - 1)
        self._version_cursor += 1
        return self._version_schedule[index]

    async def checksum(self) -> dict[str, str]:
        self.calls.append(("checksum",))
        self._events.append(("checksum",))
        await self._gate("checksum")
        if self.empty_checksums:
            return {}
        return dict(self.checksums)

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        self.calls.append(("pause", mode, clear_cache))
        self._events.append(("pause", mode, clear_cache))
        await self._gate("pause")

    async def resume(self) -> None:
        self.calls.append(("resume",))
        self._events.append(("resume",))
        await self._gate("resume")

    # -- update lifecycle: recorded so a call shows up as a violation ----------
    async def init_transfer_engine(self, init_info) -> None:
        self.calls.append(("init_transfer_engine", init_info))

    async def start_update(self) -> None:
        self.calls.append(("start_update",))

    async def update_weights(self, update_info) -> None:
        self.calls.append(("update_weights", update_info))

    async def finish_update(self, weight_version=None) -> None:
        self.calls.append(("finish_update", weight_version))

    async def reset_weights(self) -> None:
        self.calls.append(("reset_weights",))

    async def compare(self, baseline) -> list[str]:
        self.calls.append(("compare", baseline))
        return []


class _FakeSleepClient:
    """Records the narrow sleep seam; scripts the server-side sleep state.

    The default behavior models a healthy level-2 engine: ``sleep`` flips the
    engine to sleeping, a ``("weights",)`` wakeup is partial (returns
    ``False`` and the engine stays sleeping) and a ``("kv_cache",)`` wakeup
    restores the scheduler (returns ``True`` and the engine reports awake).
    ``sleep_noop=True`` models a server started without
    ``--enable-sleep-mode``: it 200s the sleep request but never sleeps.
    """

    def __init__(self, events) -> None:
        self._events = events
        self.calls: list[tuple] = []
        self.fail: dict[str, Exception] = {}
        self.sleep_noop = False
        self.sleeping = False
        self.wake_results: list[bool] = []

    async def _gate(self, name: str) -> None:
        failure = self.fail.get(name)
        if failure is not None:
            raise failure

    async def sleep(self, *, level: int = 2, mode: str = "wait") -> None:
        self.calls.append(("sleep", level, mode))
        self._events.append(("sleep", level, mode))
        await self._gate("sleep")
        if not self.sleep_noop:
            self.sleeping = True

    async def wake_up(self, tags=None):
        recorded = None if tags is None else tuple(tags)
        self.calls.append(("wake_up", recorded))
        self._events.append(("wake_up", recorded))
        await self._gate("wake_up")
        if self.wake_results:
            result = self.wake_results.pop(0)
        else:
            result = recorded == ("kv_cache",)
        if result:
            self.sleeping = False
        return result

    async def is_sleeping(self) -> bool:
        self.calls.append(("is_sleeping",))
        self._events.append(("is_sleeping",))
        await self._gate("is_sleeping")
        return self.sleeping


def _make_service(
    *,
    weight: _FakeWeightClient | None = None,
    generate: _FakeGenerateClient | None = None,
    detokenize=_detokenize,
    parse_completion=None,
    config: VLLMConfig | None = None,
    sleep_client: _FakeSleepClient | None = None,
):
    events: list[tuple] = []
    weight = weight if weight is not None else _FakeWeightClient(events)
    generate = generate if generate is not None else _FakeGenerateClient(events, _completion("req-0", 0))
    config = config if config is not None else VLLMConfig(base_url="http://127.0.0.1:18090")
    sleep_client = sleep_client if sleep_client is not None else _FakeSleepClient(events)
    service = GeneratorService(
        config,
        detokenize,
        generate_client=generate,
        weight_client=weight,
        parse_completion=parse_completion,
        sleep_client=sleep_client,
    )
    return SimpleNamespace(
        service=service,
        weight=weight,
        generate=generate,
        sleep=sleep_client,
        detokenize=detokenize,
        events=events,
    )


def _sleep_config(**updates) -> VLLMConfig:
    """A vLLM config with the sleep-mode fields set (fields the service reads).

    ``sleep_level`` defaults to 1: the current partial LM publish path only
    supports level-1 sleep, so every sleep-phase test exercises level 1
    unless it explicitly overrides the level (the level-2 rejection tests).
    """
    updates.setdefault("sleep_level", 1)
    return VLLMConfig(base_url="http://127.0.0.1:18090", **updates)


def _started(fakes, *, paused: bool = False):
    _run(fakes.service.start())
    if paused:
        _run(fakes.service.pause(mode="wait", clear_cache=True))
    return fakes


def _assert_only_allowed_weight_calls(weight: _FakeWeightClient) -> None:
    names = {call[0] for call in weight.calls}
    assert names <= _ALLOWED_WEIGHT_CALLS, f"forbidden weight-client calls: {names - _ALLOWED_WEIGHT_CALLS}"


# ---------------------------------------------------------------------------
# Public surface and error hierarchy
# ---------------------------------------------------------------------------


def test_public_surface_matches_the_controller_seam_without_finish_update():
    actual = {
        name
        for name, member in inspect.getmembers(GeneratorService)
        if not name.startswith("_") and inspect.iscoroutinefunction(member)
    }
    assert actual == _PUBLIC_METHODS
    # The update lifecycle belongs to RLTrainerService.publish_weights'
    # single official send_weights transaction; exposing it here would
    # invite a second finish_weight_update = double commit.
    for banned in _FORBIDDEN_WEIGHT_CALLS:
        assert not hasattr(GeneratorService, banned), f"GeneratorService must not expose {banned}"


@pytest.mark.parametrize("paused", [False, True])
def test_activate_pair_never_resumes_an_unprepared_service(paused):
    fakes = _started(_make_service(), paused=paused)
    before = list(fakes.weight.calls)
    with pytest.raises(GeneratorStateError, match="no pending online pair"):
        _run(fakes.service.activate_pair(0, "a" * 64, "b" * 64))
    assert fakes.weight.calls == before
    assert fakes.service._paused is paused
    assert fakes.generate.calls == []


def test_error_hierarchy():
    assert issubclass(GeneratorStateError, RuntimeError)
    assert issubclass(GeneratorVerificationError, RuntimeError)
    assert issubclass(GeneratorQuarantinedError, GeneratorStateError)


def test_constructor_rejects_noncallable_detokenize():
    config = VLLMConfig(base_url="http://127.0.0.1:18090")
    with pytest.raises(TypeError):
        GeneratorService(config, "not-a-callable", generate_client=object(), weight_client=object())


def test_constructor_rejects_noncallable_parse_completion():
    config = VLLMConfig(base_url="http://127.0.0.1:18090")
    with pytest.raises(TypeError, match="parse_completion"):
        GeneratorService(
            config,
            _detokenize,
            generate_client=object(),
            weight_client=object(),
            parse_completion="not-a-callable",
        )


def test_constructor_requires_at_least_one_message_callable():
    config = VLLMConfig(base_url="http://127.0.0.1:18090")
    with pytest.raises(TypeError, match="at least one"):
        GeneratorService(
            config,
            detokenize=None,
            generate_client=object(),
            weight_client=object(),
            parse_completion=None,
        )


def _parse_completion(token_ids, finish_reason):
    return {"role": "assistant", "content": f"parsed:{finish_reason}"}


def test_generate_forwards_parse_completion_verbatim():
    fakes = _started(_make_service(parse_completion=_parse_completion))
    completion = _completion("req-parser", 0)
    fakes.generate.completion = completion

    result = _run(fakes.service.generate("req-parser", [10, 11], max_tokens=32))

    assert result is completion
    assert fakes.generate.calls == [
        ("generate", "req-parser", (10, 11), 32, fakes.detokenize, _parse_completion)
    ]


def test_generate_runs_with_parse_completion_only():
    # detokenize=None is fine as long as the token-first parser is present.
    fakes = _started(_make_service(detokenize=None, parse_completion=_parse_completion))
    completion = _completion("req-parser-only", 0)
    fakes.generate.completion = completion

    result = _run(fakes.service.generate("req-parser-only", [3]))

    assert result is completion
    assert fakes.generate.calls == [("generate", "req-parser-only", (3,), None, None, _parse_completion)]


def test_realias_rebuilds_the_owned_client_with_both_message_callables(monkeypatch):
    import titaninfra.rl.services.generator as generator_module

    constructions: list[dict] = []
    real_cls = generator_module.VLLMGenerateClient

    def recording_cls(config, **kwargs):
        constructions.append(kwargs)
        return real_cls(config, **kwargs)

    monkeypatch.setattr(generator_module, "VLLMGenerateClient", recording_cls)
    events: list[tuple] = []
    weight = _FakeWeightClient(events, version_schedule=["default", "1"])
    service = GeneratorService(
        VLLMConfig(base_url="http://127.0.0.1:18090"),
        None,
        weight_client=weight,
        parse_completion=_parse_completion,
    )
    _run(service.start())
    _run(service.pause(mode="wait", clear_cache=True))
    _run(service.verify_and_resume(1, _receipt(1)))

    assert constructions == [
        {
            "detokenize": None,
            "parse_completion": _parse_completion,
            "expert_replay": None,
            "request_namespace": None,
            "generate_transport": None,
        },
        {
            "detokenize": None,
            "parse_completion": _parse_completion,
            "expert_replay": None,
            "request_namespace": None,
            "generate_transport": None,
        },
    ]


def test_realias_preserves_the_expert_replay_spec(monkeypatch):
    import titaninfra.rl.services.generator as generator_module

    constructions: list[dict] = []
    real_cls = generator_module.VLLMGenerateClient

    def recording_cls(config, **kwargs):
        constructions.append(kwargs)
        return real_cls(config, **kwargs)

    monkeypatch.setattr(generator_module, "VLLMGenerateClient", recording_cls)
    spec = ExpertReplayConfig(enabled=True, record_artifacts=True)
    events: list[tuple] = []
    weight = _FakeWeightClient(events, version_schedule=["default", "1"])
    service = GeneratorService(
        VLLMConfig(base_url="http://127.0.0.1:18090"),
        None,
        weight_client=weight,
        parse_completion=_parse_completion,
        expert_replay=spec,
    )
    _run(service.start())
    _run(service.pause(mode="wait", clear_cache=True))
    _run(service.verify_and_resume(1, _receipt(1)))

    # Both the born client and the re-aliased one carry the same spec object.
    assert constructions == [
        {
            "detokenize": None,
            "parse_completion": _parse_completion,
            "expert_replay": spec,
            "request_namespace": None,
            "generate_transport": None,
        },
        {
            "detokenize": None,
            "parse_completion": _parse_completion,
            "expert_replay": spec,
            "request_namespace": None,
            "generate_transport": None,
        },
    ]


def test_service_defaults_to_no_expert_replay():
    fakes = _make_service()
    assert fakes.service._expert_replay is None


# ---------------------------------------------------------------------------
# Import discipline: no Monarch, no heavy backends (static, mirrors Task 5)
# ---------------------------------------------------------------------------


def _service_source_path() -> Path:
    spec = importlib.util.find_spec("titaninfra.rl.services.generator")
    assert spec is not None and spec.origin, "titaninfra.rl.services.generator module missing"
    return Path(spec.origin)


def test_service_module_has_no_monarch_or_backend_imports():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="generator.py")
    banned = {"monarch", "vllm", "torch", "torchtitan", "torchstore", "verl"}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            candidates = [node.module]
        else:
            continue
        for name in candidates:
            if name.split(".")[0] in banned:
                violations.append(f"{name} (line {node.lineno})")
    assert not violations, "banned imports in the standalone generator service:\n" + "\n".join(violations)


def test_service_module_builds_the_real_narrow_clients():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="generator.py")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }
    assert "VLLMGenerateClient" in names, "must build the narrow titaninfra generate client by default"
    assert "VLLMWeightClient" in names, "must build the narrow titaninfra weight client by default"


# ---------------------------------------------------------------------------
# start(): fresh-server discipline, version 0 <-> "default"
# ---------------------------------------------------------------------------


def test_start_commits_version_zero_on_a_default_server():
    fakes = _make_service()
    assert _run(fakes.service.start()) is None
    assert fakes.weight.calls == [("current_version",), ("checksum",)]
    assert fakes.generate.calls == []


def test_start_fails_when_the_server_already_carries_another_label():
    fakes = _make_service(weight=_FakeWeightClient([], version_schedule=["p0_v1_perturbed"]))
    with pytest.raises(GeneratorVerificationError, match="default"):
        _run(fakes.service.start())
    # The version read happened; nothing else, and the service never starts.
    assert fakes.weight.calls == [("current_version",)]
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))


def test_double_start_and_use_before_start_are_state_errors():
    fakes = _make_service()
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.probe(0))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    _run(fakes.service.start())
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.start())
    assert fakes.weight.calls == [("current_version",), ("checksum",)]  # one start, no extra reads


# ---------------------------------------------------------------------------
# generate(): verbatim forwarding, running-only, born under the committed version
# ---------------------------------------------------------------------------


def test_generate_forwards_arguments_and_detokenize_verbatim():
    fakes = _started(_make_service())
    completion = _completion("req-7", 0)
    fakes.generate.completion = completion

    result = _run(fakes.service.generate("req-7", [10, 11], max_tokens=32))

    assert result is completion
    assert fakes.generate.calls == [("generate", "req-7", (10, 11), 32, fakes.detokenize, None)]
    default_result = _run(fakes.service.generate("req-8", [20]))
    assert default_result is completion
    assert fakes.generate.calls[1] == ("generate", "req-8", (20,), None, fakes.detokenize, None)


def test_generate_rejects_a_stale_policy_completion_and_quarantines():
    fakes = _started(_make_service())
    fakes.generate.completion = _completion("req-stale", 1)  # committed version is still 0

    with pytest.raises(GeneratorVerificationError, match="policy_version") as caught:
        _run(fakes.service.generate("req-stale", [1]))
    assert isinstance(caught.value, RolloutPolicyError)

    # Version drift latches quarantine: generation can never continue.
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-2", [1]))
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.probe(0))


def test_generate_version_span_failure_quarantines_generator():
    fakes = _started(_make_service())
    fakes.generate.fail = VLLMVersionMismatchError(
        "mixed weight versions", expected="1", actual="default"
    )

    with pytest.raises(GeneratorVerificationError, match="mixed weight versions") as caught:
        _run(fakes.service.generate("req-drift", [1]))
    assert isinstance(caught.value, RolloutPolicyError)
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-after-drift", [1]))


def test_generate_refused_while_paused():
    fakes = _started(_make_service(), paused=True)
    with pytest.raises(GeneratorStateError) as exc_info:
        _run(fakes.service.generate("req-1", [1]))
    assert type(exc_info.value) is GeneratorStateError  # paused, not quarantined
    assert fakes.generate.calls == []


# ---------------------------------------------------------------------------
# pause/resume/current_version/checksum: verbatim delegation and gating
# ---------------------------------------------------------------------------


def test_pause_and_resume_forward_verbatim_and_gate_generation():
    fakes = _started(_make_service())
    completion = _completion("req-1", 0)
    fakes.generate.completion = completion

    _run(fakes.service.pause(mode="wait", clear_cache=True))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))
    _run(fakes.service.resume())
    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("resume",),
    ]
    assert _run(fakes.service.generate("req-1", [1])) is completion

    # Pinned defaults mirror the actor layer; resume when not paused is loud.
    _run(fakes.service.pause())
    assert fakes.weight.calls[-1] == ("pause", "abort", True)
    _run(fakes.service.resume())
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.resume())


def test_current_version_and_checksum_delegate_verbatim():
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default"], checksums={"k": "v"}))
    )
    assert _run(fakes.service.current_version()) == "default"
    checksums = _run(fakes.service.checksum())
    assert checksums == {"k": "v"}
    checksums["injected"] = "mutation"  # a copy, not the client's live mapping
    assert fakes.weight.calls[-2:] == [("current_version",), ("checksum",)]


# ---------------------------------------------------------------------------
# verify_and_resume: receipt/version first, then version, then checksum, then
# resume; any failure quarantines and never resumes
# ---------------------------------------------------------------------------


def test_verify_and_resume_commits_each_version_in_strict_call_order():
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default", "1", "2"])),
        paused=True,
    )
    receipt1 = _receipt(1)
    receipt2 = _receipt(2)

    verified = _run(fakes.service.verify_and_resume(1, receipt1))
    assert verified.policy_version == 1
    import hashlib
    import json

    expected = json.dumps(fakes.weight.checksums, sort_keys=True, separators=(",", ":"))
    assert verified.inventory_sha256 == hashlib.sha256(expected.encode()).hexdigest()
    # Committed: generation and probe now run under version 1.
    fakes.generate.completion = _completion("roll-1", 1)
    assert _run(fakes.service.generate("roll-1", [7])).policy_version == 1
    fakes.generate.completion = _completion("probe-1", 1)
    assert _run(fakes.service.probe(1)).policy_version == 1

    _run(fakes.service.pause(mode="wait", clear_cache=True))
    assert _run(fakes.service.verify_and_resume(2, receipt2)).policy_version == 2
    fakes.generate.completion = _completion("roll-2", 2)
    assert _run(fakes.service.generate("roll-2", [8])).policy_version == 2

    assert fakes.weight.calls == [
        ("current_version",), ("checksum",),  # start: version 0 <-> "default"
        ("pause", "wait", True),
        ("current_version",), ("checksum",), ("resume",),  # verify v1: "1"
        ("pause", "wait", True),
        ("current_version",), ("checksum",), ("resume",),  # verify v2: "2"
    ]
    _assert_only_allowed_weight_calls(fakes.weight)


def test_verify_and_resume_reports_local_checksum_differences():
    weight = _FakeWeightClient([], version_schedule=["default", "1"])
    fakes = _started(_make_service(weight=weight), paused=True)
    weight.checksums = {"w1": "changed", "w2": "bb"}

    evidence = _run(fakes.service.verify_and_resume(1, _receipt(1)))

    assert evidence.policy_version == 1
    assert evidence.previous_policy_version == 0
    assert evidence.weight_version == "1"
    assert evidence.checksum_count == 2
    assert evidence.changed == 1
    assert evidence.unchanged == 1
    assert evidence.changed_keys == ("w1",)
    assert evidence.added == ()
    assert evidence.removed == ()


def test_verify_and_resume_rejects_server_weight_key_set_changes():
    weight = _FakeWeightClient([], version_schedule=["default", "1"])
    fakes = _started(_make_service(weight=weight), paused=True)
    weight.checksums = {"w1": "changed", "w3": "new"}

    with pytest.raises(GeneratorVerificationError, match="key set"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    assert ("resume",) not in weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.probe(1))


@pytest.mark.parametrize(
    "version,receipt",
    [
        (1, SimpleNamespace(policy_version=0, weight_version="default")),
        (1, SimpleNamespace(policy_version=1, weight_version="default")),
        (1, _receipt(2)),
        (1, SimpleNamespace(policy_version=1)),
    ],
)
def test_verify_rejects_a_wrong_receipt_before_touching_the_server(version, receipt):
    fakes = _started(_make_service(), paused=True)
    calls_before = list(fakes.weight.calls)

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.verify_and_resume(version, receipt))

    # Local checks run before any weight-client call; no resume, quarantined.
    assert fakes.weight.calls == calls_before
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.resume())


@pytest.mark.parametrize("version", [0, 2])
def test_verify_rejects_a_version_that_is_not_exactly_next(version):
    fakes = _started(_make_service(), paused=True)

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.verify_and_resume(version, _receipt(version)))

    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_verify_and_resume_requires_the_paused_transaction_first():
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default", "1"]))
    )
    receipt = _receipt(1)
    calls_before = list(fakes.weight.calls)

    # Unpaused: loud lifecycle error before any weight-client call — nothing
    # reaches the server, nothing is resumed, and no quarantine latches (the
    # pause -> publish -> verify order was violated locally, not on the server).
    with pytest.raises(GeneratorStateError, match="pause") as exc_info:
        _run(fakes.service.verify_and_resume(1, receipt))
    assert type(exc_info.value) is GeneratorStateError
    assert fakes.weight.calls == calls_before
    assert ("resume",) not in fakes.weight.calls
    assert fakes.generate.calls == []

    # The same publish verifies and resumes once the controller pauses first.
    _run(fakes.service.pause(mode="wait", clear_cache=True))
    assert _run(fakes.service.verify_and_resume(1, receipt)).policy_version == 1
    fakes.generate.completion = _completion("roll-1", 1)
    assert _run(fakes.service.generate("roll-1", [7])) is fakes.generate.completion


def test_verify_fails_when_the_server_label_never_advanced():
    fakes = _started(_make_service(), paused=True)  # weight client still answers "default"

    with pytest.raises(GeneratorVerificationError, match="1"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    # Never resumed and quarantined: the half-updated generator stays paused
    # and can never resume into service.
    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("current_version",),
    ]
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.resume())


def test_version_timeout_quarantines_generator_before_checksum_or_resume():
    fakes = _started(_make_service(), paused=True)
    fakes.weight.fail["current_version"] = TimeoutError("version read exceeded control budget")
    before = len(fakes.weight.calls)

    with pytest.raises(TimeoutError, match="version read exceeded"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    assert fakes.weight.calls[before:] == [("current_version",)]
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.resume())
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_verify_fails_when_the_checksum_readback_is_empty():
    # The label advanced but the checker returned nothing: fail at checksum.
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default", "1"])),
        paused=True,
    )
    fakes.weight.empty_checksums = True

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("current_version",),
        ("checksum",),
    ]
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_verify_never_sends_weight_updates_no_double_commit():
    fakes = _started(_make_service(), paused=True)
    try:
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    except GeneratorVerificationError:  # pragma: no cover - both paths checked below
        pass
    names = {call[0] for call in fakes.weight.calls}
    assert names.isdisjoint(_FORBIDDEN_WEIGHT_CALLS), (
        "the generator service must leave the update lifecycle to "
        f"RLTrainerService.publish_weights' single send_weights: {names & _FORBIDDEN_WEIGHT_CALLS}"
    )


# ---------------------------------------------------------------------------
# restore: the runtime recovery path jumps straight to a resumed checkpoint
# version N (any N >= 1, not only committed+1), same verified resume
# ---------------------------------------------------------------------------


def test_restore_jumps_to_a_resumed_checkpoint_version():
    weight = _FakeWeightClient([], version_schedule=["default", "3"])
    fakes = _started(_make_service(weight=weight), paused=True)
    # The restored trainer published its current checkpoint: same born key
    # set, checkpoint content (values differ from the born baseline).
    weight.checksums = {"w1": "ckpt3-a", "w2": "ckpt3-b"}

    evidence = _run(fakes.service.restore(3, _receipt(3)))

    assert isinstance(evidence, WeightVerification)
    assert evidence.policy_version == 3
    assert evidence.previous_policy_version == 0
    assert evidence.weight_version == "3"
    assert evidence.checksum_count == 2
    assert evidence.changed == 2
    assert evidence.unchanged == 0
    assert evidence.changed_keys == ("w1", "w2")
    assert evidence.added == ()
    assert evidence.removed == ()

    assert fakes.weight.calls == [
        ("current_version",), ("checksum",),  # start: version 0 <-> "default"
        ("pause", "wait", True),
        ("current_version",), ("checksum",), ("resume",),  # restore v3: "3"
    ]
    _assert_only_allowed_weight_calls(fakes.weight)

    # Resumed under N directly: generation and probe run under version 3.
    fakes.generate.completion = _completion("roll-3", 3)
    assert _run(fakes.service.generate("roll-3", [7])) is fakes.generate.completion
    fakes.generate.completion = _completion("probe-3", 3)
    assert _run(fakes.service.probe(3)) is fakes.generate.completion


def test_restore_requires_the_paused_state_first():
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default", "2"]))
    )
    receipt = _receipt(2)
    calls_before = list(fakes.weight.calls)

    # Unpaused: loud lifecycle error before any weight-client call — nothing
    # reaches the server, nothing is resumed, and no quarantine latches.
    with pytest.raises(GeneratorStateError, match="pause") as exc_info:
        _run(fakes.service.restore(2, receipt))
    assert type(exc_info.value) is GeneratorStateError
    assert fakes.weight.calls == calls_before
    assert ("resume",) not in fakes.weight.calls
    assert fakes.generate.calls == []

    # The same checkpoint restores once the runtime pauses first.
    _run(fakes.service.pause(mode="wait", clear_cache=True))
    assert _run(fakes.service.restore(2, receipt)).policy_version == 2
    fakes.generate.completion = _completion("roll-2", 2)
    assert _run(fakes.service.generate("roll-2", [7])) is fakes.generate.completion


def test_restore_rejects_version_zero():
    fakes = _started(_make_service(), paused=True)
    calls_before = list(fakes.weight.calls)

    # Version 0 is the born state and can never be "restored".
    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.restore(0, _receipt(0)))

    assert fakes.weight.calls == calls_before  # local check, zero server calls
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


@pytest.mark.parametrize(
    "receipt",
    [
        SimpleNamespace(policy_version=2, weight_version="2"),  # stale receipt
        SimpleNamespace(policy_version=3, weight_version="default"),  # unlabeled round
        _receipt(4),  # receipt for a checkpoint that was never published here
        SimpleNamespace(policy_version=3),  # malformed: no weight_version
    ],
)
def test_restore_rejects_a_wrong_receipt_before_touching_the_server(receipt):
    fakes = _started(_make_service(), paused=True)
    calls_before = list(fakes.weight.calls)

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.restore(3, receipt))

    assert fakes.weight.calls == calls_before
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_restore_fails_when_the_server_label_never_advanced():
    fakes = _started(_make_service(), paused=True)  # weight client still answers "default"

    with pytest.raises(GeneratorVerificationError, match="3"):
        _run(fakes.service.restore(3, _receipt(3)))

    # Never resumed and quarantined: the restore stays paused and can never
    # resume into service.
    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("current_version",),
    ]
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.resume())


def test_restore_fails_when_the_checksum_readback_is_empty():
    fakes = _started(
        _make_service(weight=_FakeWeightClient([], version_schedule=["default", "2"])),
        paused=True,
    )
    fakes.weight.empty_checksums = True

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.restore(2, _receipt(2)))

    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("current_version",),
        ("checksum",),
    ]
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_restore_rejects_server_weight_key_set_changes():
    weight = _FakeWeightClient([], version_schedule=["default", "2"])
    fakes = _started(_make_service(weight=weight), paused=True)
    weight.checksums = {"w1": "x", "w3": "new"}  # w2 dropped, w3 added

    with pytest.raises(GeneratorVerificationError, match="key set"):
        _run(fakes.service.restore(2, _receipt(2)))

    assert ("resume",) not in weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.probe(2))


def test_restore_never_sends_weight_updates_no_double_commit():
    weight = _FakeWeightClient([], version_schedule=["default", "2"])
    fakes = _started(_make_service(weight=weight), paused=True)
    weight.checksums = {"w1": "x", "w2": "y"}

    _run(fakes.service.restore(2, _receipt(2)))

    names = {call[0] for call in weight.calls}
    assert names.isdisjoint(_FORBIDDEN_WEIGHT_CALLS), (
        "restore must leave the update lifecycle to the trainer's single "
        f"send_weights: {names & _FORBIDDEN_WEIGHT_CALLS}"
    )


def test_quarantined_service_still_reports_evidence_and_closes():
    fakes = _started(_make_service(), paused=True)
    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))

    # Diagnostics keep working so the owner can collect evidence ...
    assert _run(fakes.service.current_version()) == "default"
    assert _run(fakes.service.checksum()) == {"w1": "aa", "w2": "bb"}
    # ... the commit path stays blocked ...
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    assert fakes.weight.calls.count(("resume",)) == 0
    # ... and close remains idempotent.
    assert _run(fakes.service.close()) is None
    assert _run(fakes.service.close()) is None


def test_verify_and_resume_cancellation_propagates_without_quarantine():
    async def exercise():
        fakes = _make_service(weight=_FakeWeightClient([], version_schedule=["default", "1"]))
        await fakes.service.start()
        await fakes.service.pause(mode="wait", clear_cache=True)
        entered = asyncio.Event()
        fakes.weight.block["checksum"] = entered

        task = asyncio.create_task(fakes.service.verify_and_resume(1, _receipt(1)))
        await entered.wait()
        calls_before = list(fakes.weight.calls)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

        assert fakes.weight.calls == calls_before  # nothing ran past the cancelled call
        assert ("resume",) not in fakes.weight.calls  # generation stays paused
        # Cancellation is not a verification failure: no quarantine was latched.
        with pytest.raises(GeneratorStateError) as exc_info:
            await fakes.service.generate("req-1", [1])
        assert type(exc_info.value) is GeneratorStateError

    asyncio.run(exercise())


def test_generate_cancellation_propagates_and_the_service_keeps_running():
    async def exercise():
        fakes = _make_service()
        await fakes.service.start()
        entered = asyncio.Event()
        fakes.generate.block = True
        fakes.generate.entered = entered

        task = asyncio.create_task(fakes.service.generate("req-1", [1]))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        fakes.generate.block = False
        completion = _completion("req-2", 0)
        fakes.generate.completion = completion
        assert await fakes.service.generate("req-2", [1]) is completion  # still running

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# probe: fixed token ids, born-fresh request id, committed version only
# ---------------------------------------------------------------------------


def test_probe_is_a_fixed_token_born_fresh_request_validating_the_version():
    fakes = _started(_make_service())
    fakes.generate.completion = _completion("probe", 0)

    first = _run(fakes.service.probe(0))
    second = _run(fakes.service.probe(0))
    assert first is fakes.generate.completion and second is fakes.generate.completion

    assert len(fakes.generate.calls) == 2
    (_, first_id, first_tokens, first_max_tokens, first_detok, first_parser) = fakes.generate.calls[0]
    (_, second_id, second_tokens, second_max_tokens, second_detok, second_parser) = fakes.generate.calls[1]
    assert first_tokens and isinstance(first_tokens, tuple)
    assert first_tokens == second_tokens, _PROBE_TOKENS_NOTE
    assert first_max_tokens is not None and first_max_tokens == second_max_tokens
    assert first_detok is fakes.detokenize and second_detok is fakes.detokenize
    assert first_parser is None and second_parser is None
    assert isinstance(first_id, str) and first_id
    assert first_id != second_id, "born-fresh: every probe carries a fresh request id"


def test_probe_validates_the_requested_version_and_refuses_while_paused():
    fakes = _started(_make_service(), paused=True)
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.probe(0))  # never generates mid weight-move
    assert fakes.generate.calls == []

    running = _started(_make_service())
    running.generate.completion = _completion("probe", 0)
    with pytest.raises(GeneratorVerificationError):
        _run(running.service.probe(1))  # committed version is still 0
    # A probe answer disagreeing with the committed version is version drift.
    drifted = _started(_make_service())
    drifted.generate.completion = _completion("probe", 1)
    with pytest.raises(GeneratorVerificationError):
        _run(drifted.service.probe(0))
    with pytest.raises(GeneratorQuarantinedError):
        _run(drifted.service.generate("req-1", [1]))


# ---------------------------------------------------------------------------
# sleep/wake phases: hibernate -> wake_for_publish -> complete_wakeup
# ---------------------------------------------------------------------------


def test_hibernate_sleeps_a_paused_generator_without_touching_pause_or_resume():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    weight_calls_before = list(fakes.weight.calls)

    assert _run(fakes.service.hibernate()) is None

    assert ("sleep", 1, "wait") in fakes.sleep.calls
    assert ("is_sleeping",) in fakes.sleep.calls
    # hibernate never re-pauses: the weight client only saw the explicit pause.
    assert fakes.weight.calls == weight_calls_before
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.probe(0))
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    assert fakes.weight.calls == weight_calls_before  # refused before any weight readback


def test_hibernate_rejects_sleep_level_2_before_any_http():
    # M5 defense in depth: the root RLConfig already forbids level 2, but a
    # directly assembled service/runtime could bypass it. The current partial
    # LM publish path only supports level-1 sleep; level 2 discards the
    # weights and would require a full-weight restore, so hibernate refuses
    # before any HTTP.
    fakes = _started(
        _make_service(config=_sleep_config(enable_sleep_mode=True, sleep_level=2)), paused=True
    )

    with pytest.raises(GeneratorStateError, match="full-weight restore"):
        _run(fakes.service.hibernate())

    assert fakes.sleep.calls == []  # zero sleep-client calls
    assert fakes.weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
    ]  # nothing beyond the explicit pause
    # A loud config refusal, not a verification failure: still paused, not
    # quarantined, and evidence reads keep working.
    assert _run(fakes.service.current_version()) == "default"
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))


def test_hibernate_sends_the_configured_level_1_sleep():
    fakes = _started(
        _make_service(config=_sleep_config(enable_sleep_mode=True, sleep_level=1)), paused=True
    )
    _run(fakes.service.hibernate())
    assert ("sleep", 1, "wait") in fakes.sleep.calls


def test_hibernate_requires_started_paused_sleep_mode_and_a_healthy_service():
    # Not started: loud lifecycle error, no sleep HTTP.
    fakes = _make_service(config=_sleep_config(enable_sleep_mode=True))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.hibernate())
    assert fakes.sleep.calls == []

    # Started but not paused.
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)))
    with pytest.raises(GeneratorStateError, match="paused"):
        _run(fakes.service.hibernate())
    assert fakes.sleep.calls == []

    # Paused but sleep mode disabled: refused before any HTTP at all.
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=False)), paused=True)
    with pytest.raises(GeneratorStateError, match="enable_sleep_mode"):
        _run(fakes.service.hibernate())
    assert fakes.sleep.calls == []
    assert fakes.weight.calls == [("current_version",), ("checksum",), ("pause", "wait", True)]

    # Quarantined services never hibernate.
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))  # latches quarantine
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.hibernate())

    # Closed services never hibernate.
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.close())
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.hibernate())


def test_hibernate_fails_loudly_when_the_server_no_ops_the_sleep_request():
    # The server answered 200 to /sleep but was started without
    # --enable-sleep-mode: is_sleeping() still reports False, so hibernate
    # must fail closed instead of pretending the GPU memory was released.
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    fakes.sleep.sleep_noop = True

    with pytest.raises(GeneratorVerificationError, match="is_sleeping"):
        _run(fakes.service.hibernate())

    # Fail-closed: quarantined, and the paused state is untouched.
    assert ("resume",) not in fakes.weight.calls
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.wake_for_publish())


def test_hibernate_quarantines_when_the_sleep_call_itself_fails():
    failure = RuntimeError("sleep endpoint 500")
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    fakes.sleep.fail["sleep"] = failure

    with pytest.raises(RuntimeError) as exc_info:
        _run(fakes.service.hibernate())
    assert exc_info.value is failure  # not swallowed, not rewritten
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_wake_for_publish_requires_the_sleeping_phase():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    with pytest.raises(GeneratorStateError, match="sleeping"):
        _run(fakes.service.wake_for_publish())
    assert fakes.sleep.calls == []

    _run(fakes.service.hibernate())
    _run(fakes.service.wake_for_publish())
    with pytest.raises(GeneratorStateError):  # already weights_awake
        _run(fakes.service.wake_for_publish())


def test_wake_for_publish_wakes_only_the_weights_and_keeps_everything_refused():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.hibernate())
    weight_calls_before = list(fakes.weight.calls)

    assert _run(fakes.service.wake_for_publish()) is None

    assert ("wake_up", ("weights",)) in fakes.sleep.calls
    # Level-2 weights can already be readable while the kv cache is still
    # asleep, but nothing is committed: generation, probes and verifies all
    # stay refused until the wakeup completes.
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.probe(0))
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.restore(1, _receipt(1)))
    assert fakes.weight.calls == weight_calls_before
    assert ("resume",) not in fakes.weight.calls


def test_wake_for_publish_fails_closed_when_the_server_over_woke():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.hibernate())
    fakes.sleep.wake_results = [True]  # a "weights" wakeup must never fully wake the engine

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.wake_for_publish())
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_wake_for_publish_fails_closed_when_the_engine_drops_the_sleeping_flag():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.hibernate())
    fakes.sleep.sleeping = False  # partial wakeup, but the engine reports awake

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.wake_for_publish())
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.hibernate())


def test_complete_wakeup_requires_the_weights_awake_phase():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.complete_wakeup())
    _run(fakes.service.hibernate())
    with pytest.raises(GeneratorStateError, match="weights_awake"):
        _run(fakes.service.complete_wakeup())
    assert ("wake_up", ("kv_cache",)) not in fakes.sleep.calls


def test_complete_wakeup_restores_the_scheduler_and_commits_without_a_resume_post():
    weight = _FakeWeightClient([], version_schedule=["default", "1", "2"])
    fakes = _started(
        _make_service(weight=weight, config=_sleep_config(enable_sleep_mode=True)), paused=True
    )
    _run(fakes.service.hibernate())
    _run(fakes.service.wake_for_publish())
    weight.checksums = {"w1": "v1", "w2": "v2"}  # published weights landed

    assert _run(fakes.service.complete_wakeup()) is None
    assert ("wake_up", ("kv_cache",)) in fakes.sleep.calls

    # The scheduler is back but the service stays paused: generation is still
    # refused until the verified commit completes.
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.generate("req-1", [1]))

    evidence = _run(fakes.service.verify_and_resume(1, _receipt(1)))
    assert evidence.policy_version == 1
    # Sleep-aware commit: the strict label/checksum verification is unchanged,
    # but the kv-cache wakeup already restored the scheduler, so NO resume post.
    assert weight.calls == [
        ("current_version",),
        ("checksum",),
        ("pause", "wait", True),
        ("current_version",),
        ("checksum",),
    ]

    # Back to awake: generation/probe run under the committed version and the
    # ordinary pause -> verify cycle (with its resume post) works again.
    fakes.generate.completion = _completion("roll-1", 1)
    assert _run(fakes.service.generate("roll-1", [7])).policy_version == 1
    _run(fakes.service.pause(mode="wait", clear_cache=True))
    weight.checksums = {"w1": "v2", "w2": "v2b"}
    assert _run(fakes.service.verify_and_resume(2, _receipt(2))).policy_version == 2
    assert weight.calls[-1] == ("resume",)  # the legacy awake path resumes the server


def test_complete_wakeup_fails_closed_when_the_engine_stays_sleeping():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.hibernate())
    _run(fakes.service.wake_for_publish())
    fakes.sleep.wake_results = [False]  # the kv-cache wakeup did not restore the scheduler

    with pytest.raises(GeneratorVerificationError):
        _run(fakes.service.complete_wakeup())
    with pytest.raises(GeneratorQuarantinedError):
        _run(fakes.service.generate("req-1", [1]))


def test_verify_and_resume_refuses_sleeping_phases_before_any_weight_call():
    weight = _FakeWeightClient([], version_schedule=["default", "1"])
    fakes = _started(
        _make_service(weight=weight, config=_sleep_config(enable_sleep_mode=True)), paused=True
    )
    _run(fakes.service.hibernate())
    calls_before = list(weight.calls)

    # From SLEEPING: loud refusal, no quarantine, the wakeup can still finish.
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    assert weight.calls == calls_before

    _run(fakes.service.wake_for_publish())
    # From WEIGHTS_AWAKE: the same loud refusal.
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.verify_and_resume(1, _receipt(1)))
    assert weight.calls == calls_before

    # The interrupted transaction still completes through the sleep-aware path.
    _run(fakes.service.complete_wakeup())
    weight.checksums = {"w1": "n1", "w2": "n2"}
    assert _run(fakes.service.verify_and_resume(1, _receipt(1))).policy_version == 1


def test_restore_commits_sleep_aware_after_complete_wakeup():
    weight = _FakeWeightClient([], version_schedule=["default", "3"])
    fakes = _started(
        _make_service(weight=weight, config=_sleep_config(enable_sleep_mode=True)), paused=True
    )
    _run(fakes.service.hibernate())
    _run(fakes.service.wake_for_publish())
    weight.checksums = {"w1": "c3a", "w2": "c3b"}

    assert _run(fakes.service.complete_wakeup()) is None
    evidence = _run(fakes.service.restore(3, _receipt(3)))
    assert evidence.policy_version == 3
    assert ("resume",) not in weight.calls


def test_resume_is_refused_while_a_sleep_phase_is_active():
    fakes = _started(_make_service(config=_sleep_config(enable_sleep_mode=True)), paused=True)
    _run(fakes.service.hibernate())
    with pytest.raises(GeneratorStateError, match="sleep phase"):
        _run(fakes.service.resume())
    assert ("resume",) not in fakes.weight.calls


def test_default_sleep_client_is_built_from_the_config(monkeypatch):
    # The default constructor path builds VLLMSleepClient(config); stand the
    # module in sys.modules so the build is observable without a server.
    constructions: list = []
    fake_module = types.ModuleType("titaninfra.rl.backends.vllm.sleep")

    class _RecordingSleepClient:
        def __init__(self, config):
            constructions.append(config)

    fake_module.VLLMSleepClient = _RecordingSleepClient
    monkeypatch.setitem(sys.modules, "titaninfra.rl.backends.vllm.sleep", fake_module)

    config = _sleep_config(enable_sleep_mode=True)
    events: list[tuple] = []
    GeneratorService(
        config,
        _detokenize,
        generate_client=_FakeGenerateClient(events, _completion("req-0", 0)),
        weight_client=_FakeWeightClient(events),
    )

    assert constructions == [config]


# ---------------------------------------------------------------------------
# close: idempotent, terminal, safe before start
# ---------------------------------------------------------------------------


def test_close_is_idempotent_and_terminal_from_any_state():
    fakes = _started(_make_service(), paused=True)
    calls_before = list(fakes.weight.calls)

    assert _run(fakes.service.close()) is None
    assert _run(fakes.service.close()) is None  # idempotent
    assert fakes.weight.calls == calls_before  # close performs no weight calls

    for operation in (
        fakes.service.generate("req-1", [1]),
        fakes.service.probe(0),
        fakes.service.pause(),
        fakes.service.resume(),
        fakes.service.verify_and_resume(1, _receipt(1)),
    ):
        with pytest.raises(GeneratorStateError):
            _run(operation)
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.current_version())
    with pytest.raises(GeneratorStateError):
        _run(fakes.service.checksum())


def test_close_before_start_is_a_safe_no_op():
    fakes = _make_service()
    assert _run(fakes.service.close()) is None
    assert _run(fakes.service.close()) is None
    assert fakes.weight.calls == []
    assert fakes.generate.calls == []


# ---------------------------------------------------------------------------
# Reserved remote acceptance (never runs on CPU)
# ---------------------------------------------------------------------------

REMOTE_VERIFY_CASE_ID = "P2-GENERATOR-SERVICE-LIVE"


@pytest.mark.skip(
    reason=(
        f"{REMOTE_VERIFY_CASE_ID} is reserved for the real GPU dev node (native "
        "vLLM 0.35.0 with --weight-transfer-config '{\"backend\":\"nccl\"}'). The CPU "
        "suite must not pretend to verify real weight installation."
    )
)
def test_real_verify_and_resume_and_probe_remote_case():
    """Remote-only acceptance reservation for GeneratorService.

    Preconditions (run by the external GPU smoke harness in a later round):
    the locked native vLLM 0.35.0 server on a generator GPU disjoint from the trainer
    mesh, the real RLTrainerService publishing v1 through the native
    dense NCCL channel, and the pinned HF Kimi revision.

    Assertions (design doc §7.4, plan Task 4/5):
    * ``start()`` observes ``/weight_info`` == ``default`` and a nonempty
      checksum readback on the untouched server;
    * after the real ``publish_weights(1)`` receipt exists,
      ``verify_and_resume(1, receipt)`` sees server label ``"1"``, a nonempty
      checksum readback and only then resumes; a fixed-token ``probe(1)``
      returns a completion stamped with policy version 1;
    * a tampered server (label still ``default``, or an empty checksum map)
      fails ``verify_and_resume`` before any resume and quarantines the
      service: generation cannot continue;
    * the generator's weight client records no init/start/update/finish
      calls. Only trainer rank 0 commits the label, once per replica,
      and reads it back before returning a successful publication.
    """
    raise AssertionError("reserved remote case must be implemented and run on the node")


@pytest.mark.parametrize("timeout", [None, 5.0])
def test_owned_generation_uses_replica_slots_without_starving_abort(monkeypatch, timeout):
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar

    from titaninfra.rl.backends.vllm.http import UrllibTransport

    marker = ContextVar("marker")
    workers = {}
    original = UrllibTransport._request

    def record(self, method, path, body, *rest):
        if path == "/inference/v1/generate":
            workers[body["request_id"]] = (threading.current_thread(), marker.get())
        return original(self, method, path, body, *rest)

    monkeypatch.setattr(UrllibTransport, "_request", record)

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        control_thread = await asyncio.to_thread(threading.current_thread)
        active, disconnected, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        arrivals, aborts = [], []

        async def serve(reader, writer):
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                size = int(headers.lower().split(b"content-length: ")[1].splitlines()[0])
                body = json.loads(await reader.readexactly(size))
                if b"/inference/v1/abort_requests " in headers:
                    aborts.extend(body["request_ids"])
                    result = {}
                else:
                    name = body["request_id"]
                    arrivals.append(name)
                    if len(arrivals) == 2:
                        active.set()
                    if name == "cancel":
                        if not await reader.read():
                            disconnected.set()
                        return
                    await release.wait()
                    result = {
                        "request_id": name,
                        "choices": [
                            {
                                "token_ids": [7],
                                "finish_reason": "stop",
                                "stop_reason": 7,
                                "logprobs": {"content": [{"token_id": 7, "logprob": -0.1}]},
                                "weight_versions": [
                                    {"version": "1" if name == "v1" else "default", "start": 0, "end": 1}
                                ],
                            }
                        ],
                    }
                data = json.dumps(result).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\n" + f"Content-Length: {len(data)}\r\n\r\n".encode() + data
                )
                await writer.drain()
            finally:
                writer.close()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            config = VLLMConfig(base_url=f"http://127.0.0.1:{port}", max_num_seqs=2, request_timeout_seconds=timeout)
            service = GeneratorService(
                config, _detokenize, weight_client=_FakeWeightClient([], version_schedule=["default", "1"])
            )
            await service.start()
            tasks = []
            try:
                for name in ("cancel", "keep", "queued"):
                    marker.set(name)
                    tasks.append(asyncio.create_task(service.generate(name, [3])))
                await asyncio.wait_for(active.wait(), 1)
                assert await asyncio.wait_for(asyncio.to_thread(threading.current_thread), 1) is control_thread
                assert sorted(arrivals) == ["cancel", "keep"]
                for task in (tasks[2], tasks[0]):
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 1)
                await asyncio.wait_for(disconnected.wait(), 1)
                assert aborts == ["generate-tokens-queued", "generate-tokens-cancel"]
                release.set()
                assert (await tasks[1]).policy_version == 0
                await service.pause(mode="wait", clear_cache=True)
                await service.verify_and_resume(1, _receipt(1))
                marker.set("v1")
                assert (await service.generate("v1", [3])).policy_version == 1
                assert {name: pair[1] for name, pair in workers.items()} == {k: k for k in ("cancel", "keep", "v1")}
                assert workers["v1"][0] in (workers["cancel"][0], workers["keep"][0])
                assert all(t is not control_thread for t, _ in workers.values())
            finally:
                release.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await service.close()
                await service.close()
            for thread, _ in workers.values():
                await asyncio.to_thread(thread.join, 1)
                assert not thread.is_alive()

    asyncio.run(run())
