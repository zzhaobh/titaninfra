"""Standalone generator service for the synchronous Monarch RL MVP (P2 plan Task 4/5 seam).

:class:`GeneratorService` owns the narrow native-vLLM client pair (generation plus
the read-only weight endpoints) and enforces the version discipline the
controller relies on (``tests/rl/test_sync_controller.py``): version 0 pairs
with the fresh-server weight label ``"default"`` and version ``N`` pairs with
``str(N)`` only after the trainer's single official ``send_weights``
transaction committed that label. This module is pure orchestration over the
HTTP clients in ``titaninfra.rl.backends.vllm`` — it never imports Monarch,
vllm, torch, torchtitan, torchstore or any external RL framework, and it
never touches the weight update lifecycle (no ``init_transfer_engine`` / ``start_update`` /
``update_weights`` / ``finish_update`` / ``reset_weights`` / ``compare`` and no
``finish_update`` method at all): labeling the weights is
``RLTrainerService.publish_weights``'s one official transaction, and finishing the
same update round a second time from the generator side would double-commit it.

Lifecycle: ``start()`` reads the server's label (must be ``"default"``) and one
nonempty checksum readback as the born evidence for version 0; ``generate``
forwards verbatim to the generate client but refuses stale-policy completions;
``pause``/``resume`` gate generation around weight moves; ``current_version``
and ``checksum`` are thin delegations; ``verify_and_resume(version, receipt)``
is the second half of the controller's ``pause -> publish -> verify``
transaction and therefore requires the paused state (loud
:class:`GeneratorStateError` before any weight-client call otherwise), then
re-checks the publish receipt locally, then the server label, then takes a
fresh checksum readback, compares it with the previously committed map, and only
then resumes; ``restore(version, receipt)`` is the recovery twin used when the
runtime resumes from a trainer checkpoint: identical verified resume (shared
helper), but from a fresh v0 it jumps straight to any checkpoint version
``N >= 1`` instead of only committed+1, with the same
:class:`~titaninfra.rl.types.WeightVerification` evidence; ``probe(version)``
issues the fixed-token born-fresh canary through
the same generate path; ``close`` is
idempotent and terminal.

For online drafts, ``activate_pair`` releases a verified target and draft
after the driver checks all required acknowledgements. A warm bootstrap
or online recovery starts paused. An ordinary ``resume`` cannot open this
gate. Activation never sends a second weight update.

Sleep/wake phases (native vLLM ``--enable-sleep-mode``): the service tracks one
explicit phase — ``awake`` / ``sleeping`` / ``weights_awake`` /
``ready_to_commit`` — instead of boolean combinations. ``hibernate()`` requires
the paused state and ``config.enable_sleep_mode`` (a loud
:class:`GeneratorStateError` before any HTTP otherwise), and — as defense in
depth for direct assembly that bypasses the root RLConfig validation — requires
level 1 except for full dense Mini factory publication with verified
retention of the frozen visual tower and private draft. Only then it calls
``sleep_client.sleep(level=config.sleep_level, mode="wait")`` and requires
``is_sleeping()`` to read ``True`` — a 200 no-op from a server started without
sleep support fails closed with :class:`GeneratorVerificationError` and
latches quarantine. ``wake_for_publish()`` only from ``sleeping``:
``wake_up(tags=("weights",))`` must return ``False`` with ``is_sleeping()``
still ``True`` (the kv cache stays asleep while level-2 weights reload, so
generation keeps refusing) -> ``weights_awake``. ``complete_wakeup()`` only
from ``weights_awake``: ``wake_up(tags=("kv_cache",))`` must return ``True``
with ``is_sleeping()`` ``False`` -> ``ready_to_commit``; the service stays
paused. Only from ``ready_to_commit`` do ``verify_and_resume``/``restore`` take
the sleep-aware commit: the strict label/checksum verification is unchanged but
the ``POST /resume`` is skipped (the kv-cache wakeup already restored the
scheduler), and success returns the service to ``awake`` + unpaused. From
``sleeping``/``weights_awake`` both verify paths raise a loud
:class:`GeneratorStateError` before any weight-client call; the legacy
``awake`` path keeps posting ``/resume`` exactly as before.

Failure semantics: any version/content verification failure raises
:class:`GeneratorVerificationError` and latches the QUARANTINED terminal state
(:class:`GeneratorQuarantinedError`) — a half-updated or version-drifting
generator never keeps serving, and a quarantined generator can never be resumed
into service. External ``asyncio.CancelledError`` is never rewritten and never
latches quarantine: cancellation leaves the generator paused (no implicit
resume) and the owner/controller owns the transaction latch.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from titaninfra.config import ExpertReplayConfig, VLLMConfig
from titaninfra.rl.backends.vllm.client import (
    DetokenizeFn,
    ParseCompletionFn,
    VLLMGenerateClient,
)
from titaninfra.rl.backends.vllm.errors import VLLMVersionMismatchError
from titaninfra.rl.backends.vllm.http import UrllibTransport
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.types import Completion, WeightVerification

if TYPE_CHECKING:
    from titaninfra.rl.inkling2_draft_publication import DraftVerification
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

__all__ = [
    "GeneratorQuarantinedError",
    "GeneratorService",
    "GeneratorStateError",
    "GeneratorVerificationError",
]

logger = logging.getLogger(__name__)

# Born-fresh canary sent through the same generate path after every commit:
# fixed prompt tokens and a fixed output budget, a fresh request id per call.
# The recipe-specific golden probe prompt is a later refinement; what the P2
# contract pins is "fixed tokens, fresh request, committed-version stamp".
_PROBE_TOKEN_IDS: tuple[int, ...] = (9707, 11, 1217)
_PROBE_MAX_TOKENS = 16


def _sample_names(names, version: int) -> tuple[str, ...]:
    """Use the same rotation across replicas so every sampled digest is comparable."""
    return tuple(sorted(names, key=lambda name: hashlib.sha256(f"{version}:{name}".encode()).digest())[:16])


def _weight_label(version: int) -> str:
    """Trainer policy version -> server weight label (0 is the fresh ``default``)."""
    return "default" if version == 0 else str(version)


class _GeneratorSleepPhase(Enum):
    """Explicit sleep/wake phase; replaces boolean combinations of latches."""

    AWAKE = "awake"
    SLEEPING = "sleeping"
    WEIGHTS_AWAKE = "weights_awake"
    READY_TO_COMMIT = "ready_to_commit"


class GeneratorStateError(RuntimeError):
    """Lifecycle violation: use before ``start``, double ``start``, generation
    while paused, ``resume`` when not paused, or any use after ``close``."""


class GeneratorVerificationError(RuntimeError):
    """Version/content verification failed; latches QUARANTINED."""


class GeneratorRolloutPolicyError(GeneratorVerificationError, RolloutPolicyError):
    """A generation result failed the committed policy or request binding."""


class GeneratorQuarantinedError(GeneratorStateError):
    """The generator reached the QUARANTINED terminal state and refuses to
    generate, probe, pause, resume or verify again."""


class GeneratorService:
    """Verified native-vLLM generation behind the controller's commit seam.

    The service holds the committed policy version, the last verified checksum
    readback, and a paused/quarantined/closed latch. Besides the production
    path it exposes exactly the delegation surface the Monarch actor and the
    stability diagnostics need; all weight *mutation* stays on the trainer.

    Message production needs at least one callable: the legacy
    ``detokenize=(token_ids) -> str`` or the token-first
    ``parse_completion=(token_ids, finish_reason) -> assistant message
    mapping`` (``KimiVLRenderer.parse_completion`` in production, whose extra
    ``context`` parameter stays renderer-defaulted and is not propagated
    here). Both are forwarded verbatim to the generate client on every call,
    and the client prefers the parser over the detokenizer.
    """

    def __init__(
        self,
        config: VLLMConfig,
        detokenize: DetokenizeFn | None = None,
        generate_client: Any | None = None,
        weight_client: Any | None = None,
        parse_completion: ParseCompletionFn | None = None,
        sleep_client: Any | None = None,
        expert_replay: ExpertReplayConfig | None = None,
        weights: Any = None,
        final_version: int | None = None,
        dspark_raw_path: str | None = None,
        dspark_source: dict | None = None,
        draft_binding: Any = None,
        *,
        request_namespace: str | None = None,
        kernel_binding: GeneratorKernelBinding | None = None,
    ) -> None:
        if detokenize is not None and not callable(detokenize):
            raise TypeError(
                f"detokenize must be a callable mapping sampled token ids to text, "
                f"got {detokenize!r}"
            )
        if parse_completion is not None and not callable(parse_completion):
            raise TypeError(
                f"parse_completion must be a callable mapping sampled token ids "
                f"and finish_reason to an assistant message mapping, got "
                f"{parse_completion!r}"
            )
        if detokenize is None and parse_completion is None:
            raise TypeError(
                "generator service needs at least one message callable: pass "
                "detokenize=(token_ids) -> text or parse_completion="
                "(token_ids, finish_reason) -> assistant message mapping"
            )
        self._kernel_binding = kernel_binding
        self._kernel_receipt: dict | None = None
        self._kernel_checked_version: int | None = None
        self._kernel_lock = asyncio.Lock() if kernel_binding is not None else None
        self._weights = weights
        self._final_version = final_version
        self._last_full = 0
        self._config = config
        self._detokenize = detokenize
        self._parse_completion = parse_completion
        self._expert_replay = expert_replay
        self._request_namespace = request_namespace
        self._dspark_identity: tuple[str, int, str] | None = None
        self._retained_sha256: str | None = None
        self._dspark_raw_path: Path | None = None
        self._dspark_source: dict | None = None
        self._draft_binding = draft_binding
        self._decode_split_pid: int | None = None
        self._draft_request = None
        self._draft_resident_sha256 = None
        if (config.inkling2_dspark == "online") != (draft_binding is not None):
            raise ValueError("online DSpark requires the controller's draft binding")
        if config.inkling2_dspark is not None:
            from titaninfra.rl.backends.vllm.inkling2_dspark import validate_source_receipt

            if not dspark_raw_path or not Path(dspark_raw_path).is_absolute() or dspark_source is None:
                raise ValueError("Factory DSpark requires the provisioned absolute raw path and source receipt")
            if expert_replay is None or not expert_replay.enabled:
                raise ValueError("Factory DSpark requires native Expert Replay")
            validate_source_receipt(dspark_source)
            self._dspark_raw_path = Path(dspark_raw_path).resolve(strict=True)
            self._dspark_source = deepcopy(dspark_source)
        elif dspark_raw_path is not None or dspark_source is not None:
            raise ValueError("Factory DSpark source metadata requires the factory generator option")
        # Test seam: injected clients are used verbatim; otherwise the narrow
        # real clients are built from the same VLLMConfig (no I/O until called).
        self._owns_generate_client = generate_client is None
        # One lazy worker pool per replica, shared across policy versions.
        # The rollout pool remains responsible for global admission.
        self._generate_transport = (
            UrllibTransport(config.base_url, config.request_timeout_seconds, max_workers=config.max_num_seqs)
            if self._owns_generate_client and config.max_num_seqs is not None
            else None
        )
        self._generate_client = generate_client if generate_client is not None else self._new_generate_client(config)
        self._weight_client = weight_client if weight_client is not None else VLLMWeightClient(config)
        self._started = False
        self._paused = False
        self._awaiting_pool = False
        self._startup_version: int | None = None
        self._pending_pair: tuple[DraftVerification, dict[str, str], bool] | None = None
        self._quarantined = False
        self._closed = False
        self._version = 0
        self._committed_checksums: dict[str, str] = {}
        self._probe_serial = 0
        self._sleep_phase = _GeneratorSleepPhase.AWAKE
        if sleep_client is None:
            # Lazy import: the standalone service must stay importable without
            # the narrow sleep client module and never touches heavy backends.
            from titaninfra.rl.backends.vllm.sleep import VLLMSleepClient

            sleep_client = VLLMSleepClient(config)
        self._sleep_client = sleep_client

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(
        self, *, bootstrap_draft: dict | None = None, admission_version: int | None = None
    ) -> dict | None:
        """Verify born weights. Warm starts and online restores stay paused for pool admission."""
        self._ensure_not_closed()
        if self._started:
            raise GeneratorStateError("generator service is already started")
        if self._quarantined:
            raise GeneratorQuarantinedError("generator service failed born verification")
        if admission_version is not None and (
            type(admission_version) is not int or admission_version < 1
            or bootstrap_draft is not None or self._draft_binding is None
        ):
            raise ValueError("admission_version requires a positive online restore version without bootstrap")
        label = await self._weight_client.current_version()
        if label != _weight_label(0):
            raise GeneratorVerificationError(
                f"a fresh generator server must report weight version "
                f"{_weight_label(0)!r}, got {label!r}; refusing to start on a "
                f"server that already carries another policy version"
            )
        if self._config.inkling2_single_decode_split:
            await self._check_decode_split(install=True)
        joint_bootstrap = bootstrap_draft is not None and self._config.inkling2_joint_verification
        checksums = None if joint_bootstrap else await self._weight_client.checksum()
        if not joint_bootstrap and not checksums:
            raise GeneratorVerificationError(
                "the born checksum readback is empty; the server's weight "
                "checker reported no weights"
            )
        if self._dspark_source is not None:
            try:
                await self._verify_factory_dspark(label)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._quarantined = True
                raise
        bootstrap_receipt = None
        if bootstrap_draft is not None:
            from titaninfra.rl.backends.vllm.inkling2_draft_update import _inventory_sha256
            from titaninfra.rl.inkling2_draft import is_full_mini_draft_count

            try:
                if self._draft_binding is None:
                    raise ValueError("SFT draft bootstrap requires an online draft binding")
                if joint_bootstrap:
                    self._draft_binding.validate_export(bootstrap_draft, 0, bootstrap=True)
                    request = {
                        **bootstrap_draft,
                        "warm_start_manifest_sha256": self._draft_binding.warm_manifest_sha256,
                    }
                else:
                    request = self._draft_binding.request(
                        bootstrap_draft, 0, _inventory_sha256(checksums), bootstrap=True
                    )
                await self._weight_client.pause("wait", clear_cache=True)
                self._paused = True
                row = await self._check_online_draft(request, install=True, joint=joint_bootstrap)
                if joint_bootstrap:
                    checksums = row["target_checksums"]
                    request = self._draft_binding.request(
                        bootstrap_draft, 0, _inventory_sha256(checksums), bootstrap=True
                    )
                    if any(row.get(key) != value for key, value in request.items()):
                        raise ValueError("Joint bootstrap receipt conflicts with target or draft")
                if not is_full_mini_draft_count(row.get("verified_tensors")):
                    raise ValueError("Incomplete SFT draft bootstrap tensor verification")
                if row["installed_weights"] is not True:
                    raise ValueError("SFT draft bootstrap did not install weights")
                if await self._weight_client.current_version() != label:
                    raise ValueError("SFT draft bootstrap changed the born target version")
                self._draft_request = request
                self._draft_resident_sha256 = row["resident_draft_sha256"]
                admission_version = 0
                bootstrap_receipt = {key: value for key, value in row.items() if key != "target_checksums"}
                bootstrap_receipt["weight_version"] = label
            except Exception:
                self._quarantined = True
                raise
        elif admission_version is not None:
            # Pause before exposing the actor as started. A fast replica must
            # not serve the factory pair while a slower peer is still booting.
            await self._weight_client.pause("wait", clear_cache=True)
            self._paused = True
            if self._config.inkling2_single_decode_split:
                await self._check_decode_split()
        if self._kernel_binding is not None:
            self._kernel_receipt = await self._read_kernel_receipt()
        self._startup_version = admission_version
        self._awaiting_pool = admission_version is not None
        self._committed_checksums = dict(checksums)
        self._version = 0
        self._started = True
        logger.info(
            "generator service started at policy version 0 (%d checksum entries)",
            len(checksums),
        )
        return bootstrap_receipt

    async def close(self) -> None:
        """Release owned generation workers without sending any control RPCs."""
        self._closed = True
        if self._generate_transport is not None:
            self._generate_transport.close()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
        cache_salt: str | None = None,
        images: tuple = (),
    ) -> Completion:
        """Sample one completion under the committed version, fail-closed."""
        self._ensure_running()
        binding = self._draft_request
        if self._draft_binding is not None and (
            (binding is None and self._version != 0)
            or (binding is not None and binding["draft_receipt"]["policy_version"] != self._version)
        ):
            self._quarantine("online draft binding does not match the committed target", rollout_failure=True)
        try:
            completion = await self._generate_client.generate(
                request_id,
                token_ids,
                max_tokens=max_tokens,
                **({"cache_salt": cache_salt} if cache_salt is not None else {}),
                **({"images": images} if images else {}),
                detokenize=self._detokenize,
                parse_completion=self._parse_completion,
            )
        except VLLMVersionMismatchError as exc:
            self._quarantine(f"generation weight-version drift: {exc}", rollout_failure=True)
        self._check_completion_version(completion)
        if self._kernel_lock is not None and self._kernel_checked_version != self._version:
            # Concurrent first completions share one worker readback. A refresh resets all counters.
            async with self._kernel_lock:
                self._ensure_running()
                self._check_completion_version(completion)
                if self._kernel_checked_version != self._version:
                    used = await self._read_kernel_receipt(require_calls=True)
                    self._check_completion_version(completion)
                    if request_id != completion.request_id:
                        self._quarantine("generator kernel request ID mismatch", rollout_failure=True)
                    # Completion validates contiguous full-token coverage for nonempty weight spans.
                    spans = completion.weight_version_spans
                    record = {
                        "request_id": request_id,
                        "policy_version": self._version,
                        "weight_version": spans[-1][2] if spans else None,
                        "completion_tokens": len(completion.token_ids),
                        "previous": self._kernel_receipt,
                        "current": used,
                    }
                    if logger.isEnabledFor(logging.INFO):
                        logger.info("generator_kernel_request %s", json.dumps(record, sort_keys=True))
                    self._kernel_receipt = used
                    self._kernel_checked_version = self._version
        if self._draft_binding is not None:
            if binding is not self._draft_request or request_id != completion.request_id:
                self._quarantine("online draft binding or request ID changed during generation", rollout_failure=True)
            host, pid, gpu_uuid = self._dspark_identity
            # This is the service's committed binding, not a per-token
            # observation of the speculative decoder's internal decisions.
            record = {
                "request_id": request_id,
                "policy_version": completion.policy_version,
                "draft_version": binding["draft_receipt"]["draft_version"] if binding else 0,
                "manifest_sha256": binding["manifest_sha256"] if binding else None,
                "resident_draft_sha256": self._draft_resident_sha256,
                "worker": {"host": host, "pid": pid, "gpu_uuid": gpu_uuid},
            }
            logger.info("online_dspark_completion %s", json.dumps(record, sort_keys=True))
        return completion

    async def probe(self, version: int) -> Completion:
        """Born-fresh canary: fixed probe tokens, fresh request id, committed version."""
        self._ensure_running()
        if version != self._version:
            self._quarantine(
                f"probe requested for version {version} but the committed version "
                f"is {self._version}"
            )
        self._probe_serial += 1
        request_id = f"rl-probe-v{version}-{self._probe_serial}"
        return await self.generate(request_id, _PROBE_TOKEN_IDS, max_tokens=_PROBE_MAX_TOKENS)

    # ------------------------------------------------------------------
    # Weight endpoints (read-only plus pause/resume; never the update path)
    # ------------------------------------------------------------------

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        """Quiesce generation (controller uses ``mode="wait"`` before a swap)."""
        self._ensure_committable()
        if self._dspark_source is not None and (mode != "wait" or not clear_cache):
            raise GeneratorStateError("Factory DSpark requires pause(mode='wait', clear_cache=True)")
        await self._weight_client.pause(mode, clear_cache=clear_cache)
        self._paused = True
        if self._config.inkling2_single_decode_split:
            await self._check_decode_split()

    async def resume(self) -> None:
        """Resume generation after a pause; a quarantined generator never resumes."""
        self._ensure_committable()
        if not self._paused:
            raise GeneratorStateError("generator service is not paused")
        if self._sleep_phase is not _GeneratorSleepPhase.AWAKE:
            raise GeneratorStateError(
                "resume is the legacy awake-phase path; while the generator is in "
                f"the {self._sleep_phase.value!r} sleep phase use complete_wakeup "
                "and verify_and_resume instead"
            )
        if self._dspark_source is not None:
            try:
                if self._draft_request is None:
                    await self._verify_factory_dspark(_weight_label(self._version))
                else:
                    await self._check_online_draft(self._draft_request, install=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._quarantined = True
                raise
        await self._weight_client.resume()
        self._paused = False

    # ------------------------------------------------------------------
    # Sleep/wake phases (native vLLM --enable-sleep-mode)
    # ------------------------------------------------------------------

    async def hibernate(self) -> None:
        """Release the engine's GPU memory after an explicit ``pause``.

        The generator must already be paused (``pause(mode="wait")``) and
        ``config.enable_sleep_mode`` must be enabled, otherwise a loud
        :class:`GeneratorStateError` is raised before any HTTP. Defense in
        depth for direct service/runtime assembly (which bypasses the root
        RLConfig validation) requires an initial retention digest for
        level 2 and complete dense target verification after wake.
        Calls ``sleep_client.sleep(level=config.sleep_level, mode="wait")``
        and then requires ``is_sleeping()`` to read ``True``: a server started
        without ``--enable-sleep-mode`` answers the sleep request with a 200
        no-op, and pretending the memory was released would corrupt the
        co-location accounting, so that mismatch fails closed with
        :class:`GeneratorVerificationError`, latches quarantine and leaves the
        generator paused. Success enters the ``sleeping`` phase; the paused
        state is untouched (hibernate never re-pauses).
        """
        self._ensure_committable()
        if not self._paused:
            raise GeneratorStateError(
                "hibernate requires the generator to be paused first "
                "(pause(mode='wait', clear_cache=True)); sleeping an unpaused "
                "generator would strand in-flight rollouts"
            )
        if not self._config.enable_sleep_mode:
            raise GeneratorStateError(
                "hibernate requires VLLMConfig.enable_sleep_mode=True; the "
                "server was started without sleep support, so no sleep request "
                "was sent"
            )
        if self._config.sleep_level != 1 and not (
            self._config.factory_sleep_retention and self._retained_sha256 is not None
            and self._weights is not None and self._weights.backend == "nccl"
            and self._weights.verification_mode == "full"
        ):
            raise GeneratorStateError(
                "hibernate refuses VLLMConfig.sleep_level=2 without a full-weight restore "
                "or verified factory DSpark retention and dense publication"
            )
        try:
            await self._sleep_client.sleep(level=self._config.sleep_level, mode="wait")
            sleeping = await self._sleep_client.is_sleeping()
        except asyncio.CancelledError:
            # External cancellation is never rewritten and never latches
            # quarantine; the generator simply stays paused.
            raise
        except Exception:
            self._quarantined = True
            raise
        if not sleeping:
            self._quarantine(
                "the server accepted the sleep request but is_sleeping() still "
                "reports False; the server was likely started without "
                "--enable-sleep-mode and the GPU memory was never released"
            )
        self._sleep_phase = _GeneratorSleepPhase.SLEEPING

    async def wake_for_publish(self) -> None:
        """Wake only the weights so the trainer can publish the next version.

        Only callable from the ``sleeping`` phase. ``wake_up(tags=("weights",))``
        must return ``False`` and ``is_sleeping()`` must stay ``True``: the
        level-1 weights are restored from host memory; level-2 storage would be
        re-mapped with undefined content until NCCL publish. In either case the
        kv cache and scheduler stay asleep and the content is uncommitted, so
        generation, probes and verifies keep refusing. Any other answer fails
        closed with :class:`GeneratorVerificationError` and latches quarantine.
        Success enters the ``weights_awake`` phase; the service stays paused.
        """
        self._ensure_committable()
        self._require_sleep_phase(_GeneratorSleepPhase.SLEEPING, "wake_for_publish")
        try:
            fully_awake = await self._sleep_client.wake_up(tags=("weights",))
            still_sleeping = await self._sleep_client.is_sleeping()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._quarantined = True
            raise
        if fully_awake or not still_sleeping:
            self._quarantine(
                "wake_for_publish expected a partial wakeup (weights only, the "
                "kv cache still asleep) but the engine reports it is awake; "
                "the sleep/wake protocol was violated"
            )
        self._sleep_phase = _GeneratorSleepPhase.WEIGHTS_AWAKE

    async def complete_wakeup(self) -> None:
        """Wake the kv cache and scheduler so the new weights can be verified.

        Only callable from the ``weights_awake`` phase.
        ``wake_up(tags=("kv_cache",))`` must return ``True`` and
        ``is_sleeping()`` must read ``False``: the wakeup restores the
        scheduler, so no ``POST /resume`` is needed on commit. Any other answer
        fails closed with :class:`GeneratorVerificationError` and latches
        quarantine. Success enters the ``ready_to_commit`` phase; the service
        stays paused until the verified commit completes.
        """
        self._ensure_committable()
        self._require_sleep_phase(_GeneratorSleepPhase.WEIGHTS_AWAKE, "complete_wakeup")
        try:
            fully_awake = await self._sleep_client.wake_up(tags=("kv_cache",))
            sleeping = await self._sleep_client.is_sleeping()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._quarantined = True
            raise
        if not fully_awake or sleeping:
            self._quarantine(
                "complete_wakeup expected the kv-cache wakeup to restore the "
                "scheduler but the engine still reports sleeping; the sleep/"
                "wake protocol was violated"
            )
        self._sleep_phase = _GeneratorSleepPhase.READY_TO_COMMIT

    def _require_sleep_phase(self, phase: _GeneratorSleepPhase, operation: str) -> None:
        if self._sleep_phase is not phase:
            raise GeneratorStateError(
                f"{operation} requires the {phase.value!r} sleep phase; the "
                f"generator is currently in the {self._sleep_phase.value!r} phase"
            )

    async def current_version(self) -> str:
        """Delegate the server's current weight version label."""
        self._ensure_not_closed()
        self._ensure_started()
        return await self._weight_client.current_version()

    async def checksum(self) -> dict[str, str]:
        """Delegate the server's per-weight checksum map."""
        self._ensure_not_closed()
        self._ensure_started()
        return await self._weight_client.checksum()

    async def verify_and_resume(
        self, version: int, receipt: Any, *, defer_admission: bool = False
    ) -> WeightVerification:
        """Verify the trainer's published version and only then resume.

        The returned evidence compares the server's checksum map locally with
        the last observation of each requested key. Within that scope, changed and
        unchanged counts are evidence, not a claim of trainer/server numeric
        equality.

        This is the second half of the controller's ``pause -> publish ->
        verify`` transaction: the generator must currently be paused, otherwise
        a loud :class:`GeneratorStateError` is raised before any weight-client
        call (nothing reaches the server and nothing is resumed).

        Strict order once paused: (1) local receipt/version checks before any
        further weight-client call — the receipt must certify exactly this
        version (duck-typed ``policy_version`` / ``weight_version``) and the
        version must be exactly committed+1; (2) the shared server-side
        verification (see :meth:`restore` for the recovery path that jumps
        straight to a checkpoint version). Any failure raises
        :class:`GeneratorVerificationError` and latches quarantine, leaving
        the generator paused; external cancellation propagates without
        latching.
        """
        self._ensure_committable()
        if not self._paused:
            raise GeneratorStateError(
                "verify_and_resume is the second half of the pause -> publish -> "
                "verify transaction; pause the generator first (controller: "
                "pause(mode='wait', clear_cache=True) before publishing), "
                "otherwise nothing is verified and nothing is resumed"
            )
        self._ensure_committable_for_verify("verify_and_resume")
        expected_label = _weight_label(version)
        receipt_policy = getattr(receipt, "policy_version", None)
        receipt_weight = getattr(receipt, "weight_version", None)
        if receipt_policy != version or receipt_weight != expected_label:
            self._quarantine(
                f"weight publish receipt does not certify policy version {version} "
                f"(weight version {expected_label!r}): got policy_version "
                f"{receipt_policy!r}, weight_version {receipt_weight!r}"
            )
        if version != self._version + 1:
            self._quarantine(
                f"cannot verify version {version}: the committed version is "
                f"{self._version} and only the next version may be verified"
            )
        evidence = await self._verified_resume(
            version, expected_label, resume_server=self._sleep_phase is _GeneratorSleepPhase.AWAKE,
            draft_export=getattr(receipt, "draft_export", None),
            defer_admission=defer_admission,
            sampled=(self._weights is not None and self._weights.verification_mode == "sampled"
                     and version != self._final_version and version % self._weights.full_verify_interval != 0),
        )
        logger.info(
            "generator service verified policy version %s "
            "(%d checksum entries, %d changed, %d unchanged)",
            version,
            evidence.checksum_count,
            evidence.changed,
            evidence.unchanged,
        )
        return evidence

    async def restore(self, version: int, receipt: Any, *, defer_admission: bool = False) -> WeightVerification:
        """Restore a resumed checkpoint version ``N`` and only then resume.

        Runtime recovery path: after a fresh :meth:`start` (service at v0,
        server label ``default``) the controller/runtime pauses the generator
        and the already-resumed trainer publishes its current checkpoint
        version ``N``. Unlike :meth:`verify_and_resume` the version jumps
        straight to any ``N >= 1`` (checkpoints are not applied one by one);
        version 0 is the born state and can never be restored. Everything else
        matches :meth:`verify_and_resume`: the paused state is required (a
        loud :class:`GeneratorStateError` before any weight-client call
        otherwise, with no quarantine), the receipt must certify ``N`` with
        weight label ``str(N)``, and the shared server-side verification
        checks the label, the nonempty checksum readback and the exact born
        key set before resuming. The returned
        :class:`~titaninfra.rl.types.WeightVerification` evidence carries
        ``previous_policy_version=0`` (fresh start) plus the checksum diff
        against the born baseline. Any verification failure latches quarantine
        and never resumes; external cancellation propagates without latching.
        """
        self._ensure_committable(restoring=version if defer_admission else None)
        self._startup_version = None
        if not self._paused:
            raise GeneratorStateError(
                "restore is the second half of the pause -> publish -> restore "
                "recovery transaction; pause the generator first (runtime: "
                "pause(mode='wait', clear_cache=True) before publishing the "
                "restored checkpoint), otherwise nothing is verified and "
                "nothing is resumed"
            )
        self._ensure_committable_for_verify("restore")
        if version < 1:
            self._quarantine(
                f"cannot restore version {version}: only checkpoint versions "
                f"N >= 1 may be restored; version 0 is the born state and can "
                f"never be re-installed"
            )
        expected_label = _weight_label(version)
        receipt_policy = getattr(receipt, "policy_version", None)
        receipt_weight = getattr(receipt, "weight_version", None)
        if receipt_policy != version or receipt_weight != expected_label:
            self._quarantine(
                f"weight publish receipt does not certify restored policy "
                f"version {version} (weight version {expected_label!r}): got "
                f"policy_version {receipt_policy!r}, weight_version "
                f"{receipt_weight!r}"
            )
        evidence = await self._verified_resume(
            version, expected_label, resume_server=self._sleep_phase is _GeneratorSleepPhase.AWAKE,
            draft_export=getattr(receipt, "draft_export", None),
            defer_admission=defer_admission,
        )
        logger.info(
            "generator service verified policy version %s from a resumed "
            "checkpoint (%d checksum entries, %d changed, %d unchanged)",
            version,
            evidence.checksum_count,
            evidence.changed,
            evidence.unchanged,
        )
        return evidence

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _verified_resume(
        self, version: int, expected_label: str, *, resume_server: bool, sampled: bool = False,
        draft_export: dict | None = None, defer_admission: bool = False,
    ) -> WeightVerification:
        """Shared server-side half of ``verify_and_resume`` and ``restore``.

        Assumes the local receipt/version checks already passed and the
        generator is paused. Strict order: (1) the server label must equal
        ``expected_label``; (2) a fresh checksum readback must be nonempty;
        (3) the readback key set must exactly match the requested sample or
        full inventory; (4) only then resume. When ``resume_server`` is ``False`` (the
        sleep-aware path: the kv-cache wakeup already restored the scheduler)
        the final ``POST /resume`` is skipped; the strict label/checksum
        verification is identical on both paths. For a pooled online pair,
        keep generation paused until activate_pair matches the pool decision.
        For an immediate transition the service
        commits ``version`` (the evidence records ``previous_policy_version``
        from before the commit), clears the paused state, returns to the
        ``awake`` phase and re-aliases a self-built generate client to the
        committed version. Any failure raises
        :class:`GeneratorVerificationError` and latches quarantine, leaving
        the generator paused; external cancellation propagates without
        latching.
        """
        if defer_admission:
            if self._draft_binding is None or draft_export is None:
                self._quarantine("deferred admission requires a bound online draft and its export")
            # Set this before the first RPC. A concurrent resume or a cancelled
            # pool operation must never bypass the cross-replica checks.
            self._awaiting_pool = True
        try:
            start = time.monotonic()
            actual = await self._weight_client.current_version()
            version_seconds = time.monotonic() - start
            if actual != expected_label:
                raise GeneratorVerificationError(
                    f"server weight version is {actual!r}, expected "
                    f"{expected_label!r} after publishing version {version}; "
                    f"refusing to resume on a half-updated generator"
                )
            previous = self._committed_checksums
            names = _sample_names(previous, version) if sampled else None
            joint_receipt = None
            if self._draft_binding is not None and self._config.inkling2_joint_verification:
                if sampled:
                    raise GeneratorVerificationError("joint draft verification requires a full target scan")
                self._draft_binding.validate_export(draft_export, version)
                start = time.monotonic()
                joint_receipt = await self._check_online_draft(draft_export, install=True, joint=True)
                install_seconds = time.monotonic() - start
                checksums = joint_receipt["target_checksums"]
                # This checksum RPC also installs the draft. The server scan
                # is nested inside it, and the outer version checks are not.
                checksum_seconds = joint_receipt["joint_rpc_wall_seconds"]
            else:
                start = time.monotonic()
                checksums = (await self._weight_client.checksum(tensor_names=names) if sampled
                             else await self._weight_client.checksum())
                checksum_seconds = time.monotonic() - start
            if not checksums:
                raise GeneratorVerificationError(
                    "the checksum readback after the weight update is empty; "
                    "refusing to resume on a half-updated generator"
                )
            expected = set(names if names is not None else previous)
            added = tuple(sorted(set(checksums) - expected))
            removed = tuple(sorted(expected - set(checksums)))
            if added or removed:
                raise GeneratorVerificationError(
                    "server weight key set changed during the update: "
                    f"added={added!r}, removed={removed!r}"
                )
            changed_keys = tuple(
                sorted(key for key in checksums if checksums[key] != previous[key])
            )
            evidence = WeightVerification(
                policy_version=version,
                previous_policy_version=self._version,
                weight_version=expected_label,
                verification_mode="sampled" if sampled else "full",
                total_tensor_count=len(previous),
                last_full_verified_version=self._last_full if sampled else version,
                sampled_digests=tuple(sorted(checksums.items())) if sampled else (),
                inventory_sha256=None if sampled else hashlib.sha256(
                    json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                get_version_rpc_seconds=version_seconds,
                checksum_rpc_seconds=checksum_seconds,
                checksum_count=len(checksums),
                changed=len(changed_keys),
                unchanged=len(checksums) - len(changed_keys),
                changed_keys=changed_keys,
                added=added,
                removed=removed,
            )
            if self._draft_binding is not None:
                from titaninfra.rl.inkling2_draft_publication import DraftVerification

                request = self._draft_binding.request(draft_export, version, evidence.inventory_sha256)
                if joint_receipt is None:
                    start = time.monotonic()
                    row = await self._check_online_draft(request, install=True)
                    install_seconds = time.monotonic() - start
                else:
                    row = joint_receipt
                    if any(row.get(key) != value for key, value in request.items()):
                        raise GeneratorVerificationError("joint worker receipt conflicts with target or draft")
                resident = row["resident_draft_sha256"]
                evidence = DraftVerification.from_target(
                    evidence, request, install_seconds, resident, joint_receipt=joint_receipt
                )
                self._draft_request = request
                self._draft_resident_sha256 = resident
            elif draft_export is not None:
                raise GeneratorVerificationError("received an online draft export without online serving")
            elif self._dspark_source is not None:
                await self._verify_factory_dspark(expected_label)
            if self._config.inkling2_single_decode_split:
                await self._check_decode_split()
            if defer_admission:
                if not isinstance(evidence, DraftVerification):
                    raise GeneratorVerificationError("deferred admission requires verified online draft evidence")
                self._pending_pair = (evidence, checksums, resume_server)
                return evidence
            refreshed = None
            if self._kernel_binding is not None:
                refreshed = await self._read_kernel_receipt(published=True)
            if resume_server:
                start = time.monotonic()
                await self._weight_client.resume()
                evidence = replace(evidence, resume_rpc_seconds=time.monotonic() - start)
        except asyncio.CancelledError:
            # External cancellation is never rewritten and never latches
            # quarantine; the generator simply stays paused and the owner
            # owns the transaction latch.
            raise
        except Exception:
            self._quarantined = True
            raise
        if refreshed is not None:
            self._kernel_receipt = refreshed
        self._commit_verified(evidence, checksums)
        return evidence

    async def activate_pair(self, version: int, inventory_sha256: str, draft_resident_sha256: str) -> float:
        """Open admission exactly once, after the pool verified every target and draft."""
        self._ensure_not_closed()
        self._ensure_started()
        if self._quarantined or not self._paused:
            raise GeneratorStateError("no pending online pair to activate")
        if self._startup_version == 0:
            if (
                type(version) is not int or version != 0 or self._draft_request is None
                or inventory_sha256 != self._draft_request["target_inventory_sha256"]
                or draft_resident_sha256 != self._draft_resident_sha256
            ):
                self._quarantine("pool activation differs from the locally verified bootstrap pair")
            self._startup_version = None
            start = time.monotonic()
            await self._weight_client.resume()
            seconds = time.monotonic() - start
            if await self._weight_client.current_version() != _weight_label(0):
                self._quarantine("SFT draft bootstrap changed the born target version on resume")
            self._ensure_not_closed()
            self._awaiting_pool = self._paused = False
            return seconds
        if self._pending_pair is None:
            raise GeneratorStateError("no pending online pair to activate")
        evidence, checksums, resume_server = self._pending_pair
        if (
            type(version) is not int or version != evidence.policy_version
            or inventory_sha256 != evidence.inventory_sha256
            or draft_resident_sha256 != evidence.draft_resident_sha256
        ):
            self._quarantine("pool activation differs from the locally verified online pair")
        # Consume the decision before yielding to the server. A failed or
        # cancelled call stays closed to generation and cannot be replayed.
        self._pending_pair = None
        seconds = 0.0
        if resume_server:
            start = time.monotonic()
            await self._weight_client.resume()
            seconds = time.monotonic() - start
            self._ensure_not_closed()
        self._commit_verified(evidence, checksums)
        self._awaiting_pool = False
        return seconds

    def _commit_verified(self, evidence: WeightVerification, checksums: dict[str, str]) -> None:
        self._realias_generate_client(evidence.policy_version, evidence.weight_version)
        self._committed_checksums.update(checksums)
        self._last_full = evidence.last_full_verified_version
        self._version = evidence.policy_version
        self._sleep_phase = _GeneratorSleepPhase.AWAKE
        self._paused = False

    async def _check_online_draft(self, request: dict, *, install: bool, joint: bool = False) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import (
            install_online_draft,
            install_warm_bootstrap_draft,
            verify_online_draft,
            verify_target_and_install_draft,
            verify_target_and_install_warm_bootstrap,
            verify_warm_bootstrap_draft,
        )

        label = _weight_label(request["draft_receipt"]["policy_version"])
        operation = install_online_draft if install else verify_online_draft
        if "warm_start_manifest_sha256" in request:
            if joint:
                if not install:
                    raise GeneratorVerificationError("Joint SFT draft bootstrap requires installation")
                operation = verify_target_and_install_warm_bootstrap
            else:
                operation = install_warm_bootstrap_draft if install else verify_warm_bootstrap_draft
        elif joint:
            operation = verify_target_and_install_draft
        try:
            if not self._paused or await self._weight_client.current_version() != label:
                raise ValueError("expected a paused generator at the committed target version")
            rpc_started = time.monotonic()
            row = await operation(self._weight_client, request)
            if joint:
                rpc_elapsed = time.monotonic() - rpc_started
                scan = row["target_checksum_seconds"]
                if type(scan) not in (int, float) or not 0 <= scan <= rpc_elapsed:
                    raise ValueError("invalid joint target checksum timing")
                row = {**row, "joint_rpc_wall_seconds": rpc_elapsed}
            placement = row["worker"]
            self._verify_dspark_schedule(placement)
            identity = (placement["host"], placement["pid"], placement["gpu_uuid"])
            if identity != self._dspark_identity or await self._weight_client.current_version() != label:
                raise ValueError("target or worker changed during draft verification")
            if not install and row["resident_draft_sha256"] != self._draft_resident_sha256:
                raise ValueError("committed draft changed while paused")
        except Exception as exc:
            raise GeneratorVerificationError(f"online DSpark verification failed for {label!r}: {exc}") from exc
        summary = {key: value for key, value in row.items() if key != "target_checksums"}
        marker = (
            "online_dspark_bootstrap_verified" if "warm_start_manifest_sha256" in request else "online_dspark_verified"
        )
        logger.info("%s %s", marker, json.dumps(summary, sort_keys=True, allow_nan=False))
        return row

    async def _read_kernel_receipt(self, *, published: bool = False, require_calls: bool = False) -> dict:
        if self._kernel_binding is None:
            raise GeneratorStateError("generator kernel readback needs a binding")
        try:
            row = await self._kernel_binding.readback(
                self._weight_client, previous=self._kernel_receipt, published=published, require_calls=require_calls
            )
        except Exception as exc:
            self._quarantine(f"generator kernel verification failed: {exc}", rollout_failure=require_calls)
        if logger.isEnabledFor(logging.INFO):
            logger.info("generator_kernel_verified %s", json.dumps(row, sort_keys=True))
        return row

    async def _check_decode_split(self, *, install: bool = False) -> None:
        # Per-policy readback keeps the HTTP control path out of the decode loop.
        try:
            row = await self._weight_client.inkling2_decode_split(install=install)
            if install:
                self._decode_split_pid = row["worker_pid"]
            elif self._decode_split_pid != row["worker_pid"]:
                raise GeneratorVerificationError("Mini single-split worker PID changed")
            logger.info(
                "Mini decode planner version=%s install=%s native=%s effective=%s",
                self._version,
                install,
                row["native_splits_by_kind"],
                row["effective_splits_by_kind"],
            )
        except Exception:
            self._quarantined = True
            raise

    def _verify_dspark_schedule(self, worker: dict) -> None:
        from titaninfra.rl.backends.vllm.inkling2_dspark import verify_schedule

        verify_schedule(
            worker,
            verify_cap=self._config.inkling2_dspark_verify_cap,
            max_num_seqs=self._config.max_num_seqs,
        )

    async def _verify_factory_dspark(self, expected_label: str) -> None:
        from titaninfra.rl.backends.vllm.inkling2_dspark import verify_production_worker

        assert self._dspark_raw_path is not None and self._dspark_source is not None
        try:
            evidence = await self._weight_client.inkling2_dspark_identity()
            identity = verify_production_worker(evidence, self._dspark_raw_path, self._dspark_source)
            self._verify_dspark_schedule(evidence)
            if self._config.factory_sleep_retention:
                from titaninfra.rl.backends.vllm.inkling2_dspark import _is_sha256

                digest = evidence.get("retained_sha256")
                if not _is_sha256(digest) or self._retained_sha256 not in (None, digest):
                    raise ValueError("Missing or changed retained visual and private draft weights")
                self._retained_sha256 = digest
            if self._dspark_identity is not None and self._dspark_identity != identity:
                raise ValueError("Factory DSpark worker changed after born verification")
            if await self._weight_client.current_version() != expected_label:
                raise ValueError("vLLM target weight label changed during factory DSpark verification")
        except Exception as exc:
            raise GeneratorVerificationError(
                f"Factory DSpark verification failed for {expected_label!r}: {exc}"
            ) from exc
        self._dspark_identity = identity
        logger.info(
            "factory_dspark_verified %s",
            json.dumps({"weight_version": expected_label, **evidence}, sort_keys=True, allow_nan=False),
        )

    def _ensure_committable_for_verify(self, operation: str) -> None:
        """Refuse the verify/restore commit while a sleep phase is incomplete."""
        if self._sleep_phase in (
            _GeneratorSleepPhase.SLEEPING,
            _GeneratorSleepPhase.WEIGHTS_AWAKE,
        ):
            raise GeneratorStateError(
                f"{operation} refuses to commit while the generator is still in "
                f"the {self._sleep_phase.value!r} sleep phase: the weights are "
                "not committed and the kv cache and scheduler are still asleep, "
                "so nothing may be verified; finish the wakeup "
                "first (wake_for_publish -> complete_wakeup)"
            )

    def _ensure_not_closed(self) -> None:
        if self._closed:
            raise GeneratorStateError("generator service is closed")

    def _ensure_started(self) -> None:
        if not self._started:
            raise GeneratorStateError("generator service is not started")

    def _ensure_committable(self, *, restoring: int | None = None) -> None:
        """Gate the weight-path and sleep-path operations (pause/resume/verify/sleep)."""
        self._ensure_not_closed()
        if self._quarantined:
            raise GeneratorQuarantinedError(
                "generator service is quarantined after a failed verification; "
                "it can never resume into service"
            )
        self._ensure_started()
        if self._awaiting_pool and not (
            type(restoring) is int and restoring > 0 and restoring == self._startup_version
        ):
            raise GeneratorStateError("online pair is paused pending pool verification")

    def _ensure_running(self) -> None:
        """Gate the generation path."""
        self._ensure_not_closed()
        if self._quarantined:
            raise GeneratorQuarantinedError(
                "generator service is quarantined after a failed verification; "
                "generation cannot continue"
            )
        self._ensure_started()
        if (
            self._version == 0 and self._draft_request is None
            and getattr(self._draft_binding, "warm_manifest_sha256", None) is not None
        ):
            raise GeneratorStateError("warm online draft requires a verified v0 bootstrap or committed restore")
        if self._sleep_phase is not _GeneratorSleepPhase.AWAKE:
            raise GeneratorStateError(
                f"generator service is still in the {self._sleep_phase.value!r} "
                "sleep phase; generation is refused until the wakeup and the "
                "verified commit complete"
            )
        if self._paused:
            raise GeneratorStateError(
                "generator service is paused (a weight move may be in progress); "
                "generation is refused"
            )

    def _check_completion_version(self, completion: Completion) -> None:
        """A completion not born under the committed version is version drift."""
        if completion.policy_version != self._version:
            self._quarantine(
                f"completion {completion.request_id!r} carries policy_version "
                f"{completion.policy_version}, expected the committed version "
                f"{self._version}; refusing to serve or train on stale policy output",
                rollout_failure=True,
            )

    def _quarantine(self, reason: str, *, rollout_failure: bool = False) -> NoReturn:
        self._quarantined = True
        logger.error("generator service quarantined: %s", reason)
        error_type = GeneratorRolloutPolicyError if rollout_failure else GeneratorVerificationError
        raise error_type(reason)

    def _realias_generate_client(self, version: int, label: str) -> None:
        """Re-point a self-built generate client at the committed version.

        Injected test clients are left untouched; in production this stamps
        ``policy_version=version`` on every completion and arms the client's
        per-token ``expected_weight_version`` spans check, so generation after
        a commit is provably born under the new weights. The expert-replay
        spec is preserved verbatim: the re-aliased client keeps decoding
        routing rows under the same config object.
        """
        if not self._owns_generate_client:
            return
        client_config = self._config.model_copy(
            update={"policy_version": version, "expected_weight_version": label}
        )
        self._generate_client = self._new_generate_client(client_config)

    def _new_generate_client(self, config: VLLMConfig) -> VLLMGenerateClient:
        return VLLMGenerateClient(
            config,
            generate_transport=self._generate_transport,
            detokenize=self._detokenize,
            parse_completion=self._parse_completion,
            expert_replay=self._expert_replay,
            request_namespace=self._request_namespace,
        )
