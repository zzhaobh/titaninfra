"""Narrow async client for the native vLLM 0.35.0 token-in/token-out API.

Targets ``POST /inference/v1/generate`` (``output_mode="tokens"``) served by a
scale-out generate server. The original text schema was verified against vLLM 0.33.1
``vllm/entrypoints/scale_out/token_in_token_out/protocol.py``:

* request: ``request_id``, ``token_ids``, ``sampling_params``,
  ``output_mode``, ``cache_salt``, and optional image ``content_parts``;
* response (``GenerateTokensResponse``): ``request_id``, ``output_mode``,
  ``choices[0]`` with ``token_ids``, ``logprobs.content`` (one entry per
  token carrying the sampled ``token_id`` and its ``logprob``) and
  ``finish_reason``.

The tokens-level schema carries no assistant message: building
``Completion.message`` is the caller's job, either through the token-first
``parse_completion`` callable (typically ``KimiVLRenderer.parse_completion``,
which maps the sampled token ids plus ``finish_reason`` to the compatible
assistant message content; its structured ``ParsedCompletion`` result is
adapted here through the precise :class:`ParsedCompletionProtocol`) or, as
the legacy fallback, through the ``detokenize`` callable mapping sampled
token ids to message content. The parser takes priority over the
detokenizer; without either the client raises ``VLLMUnsupportedSchemaError``
rather than guessing.

``stop_reason`` is parsed strictly (vLLM reports the fired stop token id as an
int, a stop string as str, or None), drives one hard check, and is then
recorded on every produced ``Completion.stop_reason`` — per-request evidence
on the frozen record, safe under concurrent rollouts. The hard check: when
``finish_reason`` is ``"stop"`` and the int ``stop_reason`` is one of this
client's configured ``stop_token_ids``, the original ``choice.token_ids``
must still carry that id as their last element. A response that truncated the
stop token is rejected with ``VLLMResponseError`` instead of being trained as
a normal trajectory. Stops the server fires on its own (the generation-config
EOS, which is not in the extra stop ids, stop strings, or a ``length`` stop)
carry no retention requirement.

The response ``request_id`` echo is accepted verbatim or with the serving
layer's ``generate-tokens-`` prefix (observed on the real server);
``Completion.request_id`` always keeps the caller-supplied id.

Cancelling the asyncio task awaiting ``generate`` closes the active HTTP
connection and sends the vLLM scale-out request-abort call by request id.

Logprob caveat: the server clamps NaN/-inf logprobs to a ``-9999.0``
sentinel, which the client rejects as "logprob unavailable" instead of
silently feeding training with it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from time import monotonic_ns
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from titaninfra.config import ExpertReplayConfig, VLLMConfig
from titaninfra.rl.expert_replay import decode_routed_experts
from titaninfra.rl.repetition import valid_finish
from titaninfra.rl.spec_decode import SpecDecodeMetrics
from titaninfra.rl.types import Completion

from .errors import (
    VLLMResponseError,
    VLLMUnsupportedSchemaError,
    VLLMVersionMismatchError,
)
from .http import Transport, UrllibTransport, decode_json, raise_for_api_error, raise_for_status

_LOGGER = logging.getLogger(__name__)
_GENERATE_PATH = "/inference/v1/generate"
_OUTPUT_MODE = "tokens"
_REQUESTED_TOP_LOGPROBS = 1
_MISSING_LOGPROB_SENTINEL = -9999.0
# Per-request seeds derived from the request id are masked into vLLM's
# non-negative int31 range (vLLM 0.33.1 SamplingParams.seed is an int).
_SEED_MASK = (1 << 31) - 1
# The scale-out generate serving may echo the request id verbatim or with its
# internal "generate-tokens-" prefix; both are accepted, anything else is not.
_REQUEST_ID_ECHO_PREFIX = "generate-tokens-"
_TRAINING_IMAGE_REQUEST = re.compile(r"g[1-9][0-9]*-[0-9]+-(?:[0-9]+-[1-9][0-9]*|s[0-9]+)-turn-0")


def _derive_request_seed(seed: int, request_id: str) -> int:
    """Derive the wire ``sampling_params.seed`` for one request, deterministically.

    Stable: the same ``request_id`` always yields the same seed, so a replayed
    request reproduces its sampling stream. Distinct: sibling request ids
    (rollout group members) hash to distinct seeds with overwhelming
    probability. The configured recipe seed is mixed in with XOR before the
    31-bit mask, so different recipe seeds decorrelate the same request id.
    ``hashlib.sha256`` — never the process-salted ``hash()`` — keeps the
    derivation identical across processes and hosts.
    """
    digest = hashlib.sha256(request_id.encode("utf-8")).digest()
    derived = int.from_bytes(digest[:8], "big") & _SEED_MASK
    return (seed ^ derived) & _SEED_MASK


def _accepted_request_id_echoes(request_id: str) -> tuple[str, str]:
    return (request_id, f"{_REQUEST_ID_ECHO_PREFIX}{request_id}")


def _spec_decode_metrics(request_id: str, metrics: object) -> SpecDecodeMetrics | None:
    """Read the optional n=1 summary only after validating the response identity."""
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise VLLMResponseError(f"request {request_id!r}: expected a metrics object")
    summary = metrics.get("speculative_decoding")
    if summary is None:
        return None
    try:
        if not isinstance(summary, Mapping):
            raise ValueError("expected an object")
        return SpecDecodeMetrics.from_payload(summary)
    except ValueError as exc:
        raise VLLMResponseError(f"request {request_id!r}: invalid metrics.speculative_decoding: {exc}") from exc


def _normalized_placeholders(placeholders: Any) -> Any:
    """Drop an unset ``is_embed`` from the server's placeholder ranges.

    vLLM 0.35 serializes each placeholder range through a Pydantic model
    whose ``is_embed`` field defaults to ``None``, and ``model_dump()``
    keeps the key, so the wire carries ``{"offset": .., "length": ..,
    "is_embed": null}``. The key carries no information when it is unset,
    so it is dropped before the comparison. A populated ``is_embed`` mask
    stays, so a real change in which tokens receive embeddings still fails.
    """
    if not isinstance(placeholders, dict):
        return placeholders
    normalized: dict[str, Any] = {}
    for modality, entries in placeholders.items():
        if not isinstance(entries, list):
            normalized[modality] = entries
            continue
        normalized[modality] = [
            {
                key: value
                for key, value in entry.items()
                if not (key == 'is_embed' and value is None)
            }
            if isinstance(entry, dict)
            else entry
            for entry in entries
        ]
    return normalized

DetokenizeFn = Callable[[Sequence[int]], str]


@runtime_checkable
class ParsedCompletionProtocol(Protocol):
    """Precise structural type of ``titaninfra.rl.environments.renderer.ParsedCompletion``.

    Declared structurally here — field for field, type for type — so the
    narrow backend client does not import the renderer layer (the dependency
    direction stays renderer -> backend, never back). Anything claiming this
    shape must carry exactly these four members with these value types; the
    client's ``_validate_parsed_message`` enforces that strictly before
    adapting the result into the Phase-1 assistant message projection.
    """

    content: str
    stop_token_id: int | None
    finish_reason: str
    diagnostics: tuple[str, ...]


ParseCompletionFn = Callable[
    [Sequence[int], str], Mapping[str, Any] | ParsedCompletionProtocol
]


def _consume_task_exception(task: asyncio.Task) -> None:
    if not task.cancelled():
        try:
            task.exception()
        except asyncio.CancelledError:
            pass


class VLLMGenerateClient:
    """Thin, strict HTTP client producing domain ``Completion`` records."""

    @staticmethod
    def _log_abort_failure(task: asyncio.Task) -> None:
        try:
            task.result()
        except Exception:
            _LOGGER.exception("failed to abort cancelled vLLM request")

    def __init__(
        self,
        config: VLLMConfig,
        transport: Transport | None = None,
        detokenize: DetokenizeFn | None = None,
        parse_completion: ParseCompletionFn | None = None,
        expert_replay: ExpertReplayConfig | None = None,
        *,
        request_namespace: str | None = None,
        generate_transport: Transport | None = None,
    ):
        if config.inkling2_r3_cache_isolation and (expert_replay is None or not expert_replay.enabled):
            raise ValueError("generator.inkling2_r3_cache_isolation requires expert replay")
        self._config = config
        if request_namespace is not None and (not isinstance(request_namespace, str) or not request_namespace.strip()):
            raise ValueError("request_namespace must be a nonempty string when set")
        self._request_namespace = request_namespace
        # Injected test transports handle both endpoints. Keep aborts off
        # the replica's generation pool so long reads cannot block them.
        self._transport = transport if transport is not None else generate_transport
        if self._transport is None:
            self._transport = UrllibTransport(config.base_url, config.request_timeout_seconds)
        self._abort_transport = (
            self._transport
            if transport is not None or (generate_transport is None and config.request_timeout_seconds is not None)
            else UrllibTransport(config.base_url, config.abort_timeout_seconds)
        )
        self._detokenize = detokenize
        self._parse_completion = parse_completion
        self._expert_replay = expert_replay
        self._image_receipt_limit: int | None = None
        self._image_receipts_attempted = 0

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
        cache_salt: str | None = None,
        images: tuple = (),
        detokenize: DetokenizeFn | None = None,
        parse_completion: ParseCompletionFn | None = None,
    ) -> Completion:
        """Sample one completion for ``token_ids`` and return it as a ``Completion``."""
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if max_tokens is not None and (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError(
                f"max_tokens must be an integer >= 1 or None, got {max_tokens!r}"
            )
        prompt_ids = self._validate_prompt_token_ids(token_ids)
        isolate_cache = self._config.inkling2_r3_cache_isolation and cache_salt is None
        if isolate_cache:
            # Retried calls may reuse a request ID while previous KV pages remain.
            cache_salt = f"inkling2-r3:{uuid4().hex}"
        payload = self._build_payload(request_id, prompt_ids, max_tokens, cache_salt=cache_salt, images=images)
        # Only the transport identity changes across attempts. Sampling and
        # every downstream receipt continue to use the logical request ID.
        # A late cancellation can otherwise drop a newer dispatch of the same
        # logical slot. The public sampling identity must remain reproducible.
        wire_id = (
            f"{self._request_namespace}.{uuid4().hex}.{request_id}"
            if self._request_namespace is not None
            else request_id
        )
        payload["request_id"] = wire_id

        aborted = False

        async def abort_request():
            nonlocal aborted
            aborted = True
            # Native vLLM registers the server-prefixed external ID.
            abort_id = f"{_REQUEST_ID_ECHO_PREFIX}{wire_id}"
            response = await self._abort_transport.request(
                "POST", "/inference/v1/abort_requests", json_body={"request_ids": [abort_id]}
            )
            raise_for_status(response)
            raise_for_api_error(decode_json(response))

        # Time this transport attempt through the complete response body.
        # Pool admission and local token/message parsing are outside it.
        request_started_ns = monotonic_ns()
        request = asyncio.create_task(
            self._transport.request("POST", _GENERATE_PATH, json_body=payload)
        )
        try:
            response = await request
            wall_time_ms = (monotonic_ns() - request_started_ns) / 1_000_000
        except asyncio.CancelledError:
            request.cancel()
            request.add_done_callback(_consume_task_exception)
            await asyncio.gather(request, return_exceptions=True)
            abort_task = asyncio.create_task(abort_request())
            try:
                await asyncio.shield(abort_task)
            except asyncio.CancelledError:
                abort_task.add_done_callback(self._log_abort_failure)
                raise
            except Exception:
                _LOGGER.exception("failed to abort cancelled vLLM request %s", request_id)
            raise
        if aborted:
            raise asyncio.CancelledError
        raise_for_status(response)
        body = decode_json(response)
        raise_for_api_error(body)
        parsed = self._parse_choice(wire_id, body, len(prompt_ids))
        cached_tokens = None
        if isolate_cache:
            usage = body.get("usage")
            details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
            cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(cached_tokens) is not int or cached_tokens != 0:
                raise VLLMResponseError(
                    f"request {request_id!r}: expected native cached_tokens=0 for isolated Mini R3; "
                    f"got {cached_tokens!r}"
                )
        elif cache_salt is not None:
            cached_tokens = _cached_tokens(body)
        if images:
            from titaninfra.rl.vision import server_ranges

            ranges = server_ranges(prompt_ids, images)
            placeholders = _normalized_placeholders(body.get("mm_placeholders"))
            echo = body.get("prompt_token_ids")
            # JSON numbers compare equal to booleans in Python. A mask must
            # contain real booleans, and offsets and token IDs must be integers.
            if (
                echo != prompt_ids
                or not all(type(token) is int for token in echo)
                or placeholders != {"image": ranges}
                or any(
                    type(span["offset"]) is not int
                    or type(span["length"]) is not int
                    or any(type(flag) is not bool for flag in span.get("is_embed", ()))
                    for span in placeholders["image"]
                )
            ):
                raise ValueError(
                    "vLLM expanded image prompt mismatch; check content_parts support and tokenizer "
                    f"(sent_len={len(prompt_ids)}, "
                    f"echo_len={len(echo) if isinstance(echo, list) else None}, "
                    f"mm_placeholders={body.get('mm_placeholders')!r}, "
                    f'expected={{"image": {ranges!r}}}'
                )
        constraint = payload["sampling_params"].get("structured_outputs")
        if constraint is not None and _LOGGER.isEnabledFor(logging.DEBUG):
            kind = next(k for k in ("json", "regex", "choice", "grammar") if k in constraint)
            digest = hashlib.sha256(json.dumps(constraint).encode()).hexdigest()[:12]
            _LOGGER.debug(
                "vLLM structured_outputs constrained behavior support: request=%s type=%s sha256=%s",
                request_id,
                kind,
                digest,
                extra={"request_id": request_id, "constraint_type": kind, "constraint_sha256": digest},
            )

        message = self._build_message(
            parsed, detokenize=detokenize, parse_completion=parse_completion
        )
        completion = Completion(
            token_ids=tuple(parsed["token_ids"]),
            behavior_logprobs=tuple(parsed["behavior_logprobs"]),
            message=message,
            finish_reason=parsed["finish_reason"],
            policy_version=self._config.policy_version,
            request_id=request_id,
            wall_time_ms=wall_time_ms,
            stop_reason=parsed["stop_reason"],
            routed_experts=parsed["routed_experts"],
            weight_version_spans=parsed["weight_version_spans"],
            cache_salt=payload.get("cache_salt") if cache_salt is not None else None,
            cached_tokens=cached_tokens,
            sampling_seed=payload["sampling_params"].get("seed"),
            spec_decode_metrics=_spec_decode_metrics(request_id, body.get("metrics")),
        )

        if images and completion.policy_version == 0 and _TRAINING_IMAGE_REQUEST.fullmatch(request_id):
            self._record_image_protocol(completion, images, echo, placeholders, payload["sampling_params"])
        return completion

    @staticmethod
    def _image_protocol_limit(journal) -> int:
        # Live acceptance writes its launch receipt before training. Other runs
        # retain the single diagnostic sample, including other Kimi workloads.
        root = getattr(journal, "root", None)
        if root is None or not (root / "launch-identity.json").is_file():
            return 1
        try:
            config = json.loads((root / "resolved_config.json").read_text())
            from titaninfra.rl.datasets.geometry3k import is_geometry3k_dataset

            if not is_geometry3k_dataset(config["environment"]["dataset"]):
                return 1
            algorithm, schedule = config["algorithm"], config["schedule"]
            prompts = algorithm["num_prompts_per_step"]
            siblings = algorithm["group_size"]
            empty = schedule["max_consecutive_empty_steps"]
            if all(type(value) is int and value > 0 for value in (prompts, siblings, empty)):
                return prompts * siblings * (empty + 1)
        except (KeyError, OSError, TypeError, ValueError):
            _LOGGER.warning("could not read the live image protocol budget")
        return 1

    def _record_image_protocol(self, completion, images, echo, placeholders, sampling):
        if images[0].family not in ("kimi_vl", "inkling2_loop") or (
            self._image_receipt_limit is not None and self._image_receipts_attempted >= self._image_receipt_limit
        ):
            return
        from titaninfra.monitoring.resources import current_observation

        journal, _ = current_observation()
        if journal is None or journal.role != "generator" or journal.closed:
            return
        if self._image_receipt_limit is None:
            self._image_receipt_limit = self._image_protocol_limit(journal)
        self._image_receipts_attempted += 1
        keys = ("temperature", "top_p", "top_k", "max_tokens", "logprobs", "detokenize", "stop_token_ids")
        stop_reason = completion.stop_reason
        if isinstance(stop_reason, str):
            stop_reason = {"sha256": hashlib.sha256(stop_reason.encode()).hexdigest()}
        try:
            journal.safe_emit(
                {
                    "event": "vllm_image_protocol",
                    "request_id": completion.request_id,
                    "policy_version": completion.policy_version,
                    "sampling_seed": completion.sampling_seed,
                    "sampling_params": {key: sampling[key] for key in keys if key in sampling},
                    "image_sha256": [image.digest for image in images],
                    "prompt_token_ids": echo,
                    "mm_placeholders": placeholders,
                    "completion_token_ids": list(completion.token_ids),
                    "behavior_logprobs": list(completion.behavior_logprobs),
                    "finish_reason": completion.finish_reason,
                    "stop_reason": stop_reason,
                }
            )
        except Exception:
            _LOGGER.warning("could not record vLLM image protocol receipt for %s", completion.request_id)

    def _build_message(
        self,
        parsed: dict[str, Any],
        *,
        detokenize: DetokenizeFn | None,
        parse_completion: ParseCompletionFn | None,
    ) -> Mapping[str, Any]:
        """Build the assistant message, preferring the token-first parser.

        The parser receives the original sampled token ids and the parsed
        finish_reason and returns the assistant message mapping; the client
        does not re-tokenize. Without a parser the legacy detokenizer builds
        the message; without either, the tokens-level schema cannot produce
        the message the domain Completion requires.
        """
        parser = parse_completion if parse_completion is not None else self._parse_completion
        if parser is not None:
            return self._validate_parsed_message(
                parser(parsed["token_ids"], parsed["finish_reason"])
            )
        detokenizer = detokenize if detokenize is not None else self._detokenize
        if detokenizer is None:
            raise VLLMUnsupportedSchemaError(
                "the vLLM tokens-level generate schema does not return an "
                "assistant message; provide a parse_completion callable "
                "mapping (token_ids, finish_reason) to an assistant message "
                "mapping, or a detokenize callable mapping sampled token_ids "
                "to message content"
            )
        return {"role": "assistant", "content": detokenizer(parsed["token_ids"])}

    @staticmethod
    def _validate_parsed_message(message: Any) -> Mapping[str, Any]:
        """Validate a parser result and normalize it to the assistant message.

        The parser contract is a Mapping with ``role="assistant"`` and
        string ``content`` (empty for a stop-only turn). ``KimiVLRenderer.parse_completion``
        returns the structured :class:`~titaninfra.rl.environments.renderer.ParsedCompletion`
        dataclass instead (its ``context`` stays renderer-defaulted); that
        exact shape — declared as :class:`ParsedCompletionProtocol` — is
        adapted here into the Phase-1 assistant message.

        Boundary, stated plainly: ``Completion.message`` is a compatibility
        projection carrying only ``role``/``content``. The parse evidence the
        renderer computed (``stop_token_id``, ``diagnostics``) does not cross
        this boundary — it stays in the renderer's own record, and the
        wire-reported stop token id travels on ``Completion.stop_reason``
        instead. Anything not matching one of these two precise shapes is a
        loud contract error, never a silently-trained completion.
        """
        if isinstance(message, Mapping):
            if message.get("role") != "assistant":
                raise VLLMResponseError(
                    f"parse_completion must return an assistant message with "
                    f"role 'assistant', got {message.get('role')!r}"
                )
            content = message.get("content")
            if not isinstance(content, str):
                raise VLLMResponseError(
                    f"parse_completion must return an assistant message with "
                    f"string content, got {content!r}"
                )
            return message
        if isinstance(message, ParsedCompletionProtocol):
            content = message.content
            if not isinstance(content, str):
                raise VLLMResponseError(
                    f"parse_completion ParsedCompletion.content must be a "
                    f"string, got {content!r}"
                )
            stop_token_id = message.stop_token_id
            if stop_token_id is not None and (
                isinstance(stop_token_id, bool)
                or not isinstance(stop_token_id, int)
                or stop_token_id < 0
            ):
                raise VLLMResponseError(
                    f"parse_completion ParsedCompletion.stop_token_id must be "
                    f"a non-negative int or None, got {stop_token_id!r}"
                )
            if (
                not isinstance(message.finish_reason, str)
                or not message.finish_reason
            ):
                raise VLLMResponseError(
                    f"parse_completion ParsedCompletion.finish_reason must be "
                    f"a nonempty string, got {message.finish_reason!r}"
                )
            if not isinstance(message.diagnostics, tuple) or not all(
                isinstance(entry, str) for entry in message.diagnostics
            ):
                raise VLLMResponseError(
                    f"parse_completion ParsedCompletion.diagnostics must be a "
                    f"tuple of strings, got {message.diagnostics!r}"
                )
            return {"role": "assistant", "content": content}
        raise VLLMResponseError(
            f"parse_completion must return an assistant message mapping or a "
            f"ParsedCompletion (content, stop_token_id, finish_reason, "
            f"diagnostics), got {type(message).__name__}"
        )

    @staticmethod
    def _validate_prompt_token_ids(token_ids: Sequence[int]) -> list[int]:
        if isinstance(token_ids, (str, bytes)):
            raise ValueError("token_ids must be a sequence of integers")
        ids = list(token_ids)
        if not ids:
            raise ValueError("token_ids must not be empty")
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in ids):
            raise ValueError("token_ids must contain non-negative integers only")
        return ids

    def _build_payload(
        self, request_id: str, token_ids: list[int], max_tokens: int | None, *,
        cache_salt: str | None = None, images: tuple = (),
    ) -> dict[str, Any]:
        config = self._config
        sampling_params: dict[str, Any] = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_tokens": max_tokens if max_tokens is not None else config.max_tokens,
            # Behavior logprobs are required for every sampled token.
            "logprobs": _REQUESTED_TOP_LOGPROBS,
            # The tokens level never returns text; skip server detokenize.
            "detokenize": False,
        }
        if config.repetition_detection is not None:
            sampling_params["repetition_detection"] = config.repetition_detection.sampling_params()
        # Extra stop token ids (e.g. Kimi's <|im_end|>=163586, which the server
        # generation_config does not list; it only knows EOS=163585). Sent only
        # when configured, to keep the default wire payload minimal.
        if config.stop_token_ids:
            sampling_params["stop_token_ids"] = list(config.stop_token_ids)
        # Only when the recipe configures a seed: the wire omits the key
        # entirely otherwise, so a server-side default cannot be overridden
        # by accident.
        if config.seed is not None:
            sampling_params["seed"] = _derive_request_seed(config.seed, request_id)
        if config.structured_outputs is not None:
            sampling_params["structured_outputs"] = config.structured_outputs.to_sampling_param()
        payload: dict[str, Any] = {
            "request_id": request_id,
            "token_ids": token_ids,
            "sampling_params": sampling_params,
            "output_mode": _OUTPUT_MODE,
            # Explicit so a server-side default change cannot silently alter
            # the wire contract this client parses.
            "return_token_ids": True,
            "stream": False,
        }
        if cache_salt is not None:
            if not isinstance(cache_salt, str) or not cache_salt.strip() or cache_salt == config.cache_salt:
                raise ValueError("cache_salt override must be nonempty and distinct from the base salt")
            payload["cache_salt"] = cache_salt
        elif config.cache_salt is not None:
            payload["cache_salt"] = config.cache_salt
        if images:
            from titaninfra.rl.vision import image_payload

            if not config.image_inputs:
                raise ValueError('images require image_inputs=True and vLLM content_parts')
            payload.update(image_payload(token_ids, images))
        return payload

    def _parse_choice(
        self, request_id: str, body: Any, prompt_len: int
    ) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise VLLMResponseError(
                f"generate response must be a JSON object, got {type(body).__name__}"
            )
        output_mode = body.get("output_mode", _OUTPUT_MODE)
        if output_mode != _OUTPUT_MODE:
            raise VLLMResponseError(
                f"unexpected output_mode {output_mode!r}; this client only "
                f"supports {_OUTPUT_MODE!r} responses"
            )
        echo = body.get("request_id")
        if echo not in _accepted_request_id_echoes(request_id):
            raise VLLMResponseError(
                f"request_id echo mismatch: sent {request_id!r}, got {echo!r}"
            )
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise VLLMResponseError(
                f"expected exactly one entry in 'choices' (n=1), "
                f"got {choices!r}"
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise VLLMResponseError("choice must be a JSON object")

        token_ids = self._parse_token_ids(choice.get("token_ids"))
        behavior_logprobs = self._parse_logprobs(choice, token_ids)
        spans = self._check_weight_version_spans(choice, len(token_ids))

        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise VLLMResponseError(
                f"finish_reason must be a string, got {finish_reason!r}"
            )
        stop_reason = self._parse_stop_reason(choice.get("stop_reason"))
        if not valid_finish(finish_reason, stop_reason, self._config.repetition_detection):
            raise VLLMResponseError(
                f"request {request_id!r}: invalid finish_reason={finish_reason!r}, stop_reason={stop_reason!r}"
            )
        self._check_stop_token_retention(token_ids, finish_reason, stop_reason)
        routed_experts = self._parse_routed_experts(choice, prompt_len, len(token_ids))
        return {
            "token_ids": token_ids,
            "behavior_logprobs": behavior_logprobs,
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "routed_experts": routed_experts,
            "weight_version_spans": spans,
        }

    def _parse_routed_experts(
        self, choice: dict[str, Any], prompt_len: int, sampled_tokens: int
    ) -> Any:
        """Decode the captured routing rows when expert replay is enabled.

        vLLM returns one base64 ``.npy`` payload per choice holding
        ``prompt_len + sampled_tokens - 1`` rows. When the feature is
        disabled (or the spec is disabled) the field is not read at all, so a
        missing — or malformed — response field stays ignored. When enabled,
        a missing field is a :class:`VLLMResponseError`, as is any payload
        failing the strict decode; the artifact is never fabricated.
        """
        spec = self._expert_replay
        if spec is None or not spec.enabled:
            return None
        value = choice.get("routed_experts")
        if not isinstance(value, str) or not value:
            raise VLLMResponseError(
                "expert replay is enabled but the response carries no "
                f"routed_experts field: {value!r}"
            )
        return decode_routed_experts(
            value, rows=prompt_len + sampled_tokens - 1, spec=spec
        )

    @staticmethod
    def _parse_stop_reason(value: Any) -> int | str | None:
        """Strictly parse vLLM's ``stop_reason`` (int token id, stop string, or None)."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise VLLMResponseError(
                f"stop_reason must be an int, a string or None, got {value!r}"
            )
        if isinstance(value, int):
            if value < 0:
                raise VLLMResponseError(
                    f"stop_reason token id must be non-negative, got {value!r}"
                )
            return value
        if isinstance(value, str):
            if not value:
                raise VLLMResponseError(
                    "stop_reason string must be non-empty, got ''"
                )
            return value
        raise VLLMResponseError(
            f"stop_reason must be an int, a string or None, got {value!r}"
        )

    def _check_stop_token_retention(
        self, token_ids: list[int], finish_reason: str, stop_reason: int | str | None
    ) -> None:
        """Require the raw stream to retain an explicitly configured stop token.

        vLLM reports the fired stop token id in ``stop_reason``; when it is
        one of this client's configured ``stop_token_ids``, the original
        ``choice.token_ids`` must still carry that id as their last element.
        A server that truncated the stop token would hand training a
        completion whose recorded trajectory silently misses the turn end, so
        the response is rejected instead of being treated as a normal
        trajectory. Stops the server fires on its own — the generation-config
        EOS, which is deliberately not in the extra stop ids, stop strings,
        or a ``length`` finish — carry no retention requirement here.
        """
        if finish_reason != "stop" or not isinstance(stop_reason, int):
            return
        if stop_reason not in self._config.stop_token_ids:
            return
        if token_ids[-1] != stop_reason:
            raise VLLMResponseError(
                f"finish_reason is 'stop' with stop_reason {stop_reason} from "
                f"the configured stop_token_ids, but the last sampled token is "
                f"{token_ids[-1]}: the response dropped the stop token from "
                f"token_ids; refusing to treat a truncated stop as a normal "
                f"trajectory"
            )

    @staticmethod
    def _parse_token_ids(value: Any) -> list[int]:
        if not isinstance(value, list) or not value:
            raise VLLMResponseError(
                f"choice token_ids must be a non-empty list, got {value!r}"
            )
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in value):
            raise VLLMResponseError(
                f"choice token_ids must contain non-negative integers, got {value!r}"
            )
        return value

    @staticmethod
    def _parse_logprobs(choice: dict[str, Any], token_ids: list[int]) -> list[float]:
        logprobs = choice.get("logprobs")
        content = logprobs.get("content") if isinstance(logprobs, dict) else None
        if not isinstance(content, list) or len(content) != len(token_ids):
            raise VLLMResponseError(
                f"logprobs.content must hold one entry per token "
                f"({len(token_ids)}), got {content!r}"
            )
        behavior_logprobs: list[float] = []
        for index, entry in enumerate(content):
            if not isinstance(entry, dict):
                raise VLLMResponseError(
                    f"logprobs.content[{index}] must be an object, got {entry!r}"
                )
            if type(entry.get("token_id")) is not int or entry["token_id"] != token_ids[index]:
                raise VLLMResponseError(
                    f"logprobs.content[{index}].token_id mismatch: expected "
                    f"{token_ids[index]}, got {entry.get('token_id')!r}"
                )
            logprob = entry.get("logprob")
            if (
                isinstance(logprob, bool)
                or not isinstance(logprob, (int, float))
                or not math.isfinite(logprob)
            ):
                raise VLLMResponseError(
                    f"logprobs.content[{index}].logprob must be finite, "
                    f"got {logprob!r}"
                )
            logprob = float(logprob)
            if logprob <= _MISSING_LOGPROB_SENTINEL:
                raise VLLMResponseError(
                    f"logprobs.content[{index}].logprob is the server's "
                    f"{_MISSING_LOGPROB_SENTINEL} missing-logprob sentinel; "
                    f"the sampled token's behavior logprob is unavailable"
                )
            behavior_logprobs.append(logprob)
        return behavior_logprobs

    def _check_weight_version_spans(self, choice: dict[str, Any], num_tokens: int) -> tuple[tuple[int, int, int], ...]:
        expected = self._config.expected_weight_version
        if expected is None:
            return ()
        spans = choice.get("weight_versions")
        if not isinstance(spans, list) or not spans:
            raise VLLMVersionMismatchError(
                "response carries no weight_versions spans; cannot confirm "
                f"expected weight version {expected!r}",
                expected=expected,
                actual=None,
            )
        normalized: list[tuple[int, int, str]] = []
        for span in spans:
            if not isinstance(span, dict):
                raise VLLMResponseError(
                    f"weight_versions span must be an object, got {span!r}"
                )
            version, start, end = (
                span.get("version"),
                span.get("start"),
                span.get("end"),
            )
            if (
                not isinstance(version, str)
                or isinstance(start, bool)
                or not isinstance(start, int)
                or isinstance(end, bool)
                or not isinstance(end, int)
                or start < 0
                or end <= start
            ):
                raise VLLMResponseError(
                    f"malformed weight_versions span: {span!r}"
                )
            normalized.append((start, end, version))
        normalized.sort(key=lambda item: item[0])
        cursor = 0
        for start, end, version in normalized:
            if version != expected:
                raise VLLMVersionMismatchError(
                    f"sampled tokens [{start}, {end}) were produced by weight "
                    f"version {version!r}, expected {expected!r}",
                    expected=expected,
                    actual=version,
                )
            if start != cursor:
                raise VLLMVersionMismatchError(
                    f"weight version coverage gap at token {cursor}; spans do "
                    f"not cover all {num_tokens} sampled tokens",
                    expected=expected,
                    actual=version,
                )
            cursor = end
        if cursor != num_tokens:
            raise VLLMVersionMismatchError(
                f"weight version coverage ends at token {cursor} but the "
                f"completion has {num_tokens} tokens",
                expected=expected,
                actual=normalized[-1][2],
            )
        return tuple((a, b, self._config.policy_version) for a, b, _ in normalized)


def _cached_tokens(body):
    usage = body.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return details.get("cached_tokens", body.get("num_cached_tokens", body["choices"][0].get("num_cached_tokens")))
