"""One independently sampled, sealed Mini Base v0 draw for the paired update check.

Only the HTTP exchange is replayed. The rollout worker still renders the task and
the native vLLM client validates the sampled tokens, scores, images, spans and R3.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from titaninfra.rl.backends.vllm.client import VLLMGenerateClient, _accepted_request_id_echoes, _derive_request_seed
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.services.rollout import training_request_id

if TYPE_CHECKING:
    from titaninfra.config import RLConfig
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer
    from titaninfra.rl.types import Completion

_PROBE_SEED = 134
_ROW_FIELDS = {"sample_id", "request_id", "image_sha256", "grid_thw", "request", "response"}


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated key in sealed Mini actions")
    return obj


def _json(data) -> bytes:
    # Compare JSON types as well as values (True != 1 on the wire).
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _check_routing_header(response: dict) -> None:
    """Bound allocation before the native allow_pickle=False decoder runs."""
    from numpy.lib import format as npy

    (choice,) = response["choices"]
    prompt, sampled = len(response["prompt_token_ids"]), len(choice["token_ids"])
    if not 0 < prompt <= 4608 or not 0 < sampled <= 3584:
        raise ValueError("Mini actions exceed the fixed prompt or response budget")
    if any(type(t) is not int or not 0 <= t < 200058 for t in choice["token_ids"]):
        raise ValueError("Out-of-vocabulary Mini action token")
    rows = prompt + sampled - 1
    raw = base64.b64decode(choice["routed_experts"], validate=True)
    stream = io.BytesIO(raw)
    reader = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}.get(npy.read_magic(stream))
    if reader is None:
        raise ValueError("Expected a native NPY v1/v2 R3 payload")
    shape, _, dtype = reader(stream)
    if shape != (rows, 48, 8) or dtype != np.dtype("uint8") or len(raw) - stream.tell() != rows * 48 * 8:
        raise ValueError("Invalid Mini ordered R3 shape, dtype or payload size")


@dataclass(frozen=True, slots=True)
class FixedActions:
    """Non-config binding to a verified B export and a separate fixed-action capture."""

    path: str
    sha256: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        if not Path(self.path).is_absolute() or not all(
            re.fullmatch("[0-9a-f]{64}", pin) for pin in (self.sha256, self.receipt_sha256)
        ):
            raise ValueError("Fixed Mini actions require an absolute path and two SHA256 pins")

    def build(
        self, config: RLConfig, renderer: FamilyMessageRenderer, *, receipt_sha256: str, worker_index: int
    ) -> _Replay:
        config._validate_mini_image_grpo()
        ids = config.environment.dataset_kwargs["train_ids"]
        spec = config.algorithm.expert_replay
        if (
            config.model.name != "inkling2_loop/Mini"
            or not renderer.uses_base_images
            or not config.generator.image_inputs
            or config.generator.seed != 42
            or config.generator.policy_version != 0
            or config.generator.expected_weight_version != "default"
            or config.train.steps != 1
            or config.train.resume_from
            or len(set(ids)) != 4
            or config.resources.rollout_workers != 4
            or type(worker_index) is not int
            or not 0 <= worker_index < 4
            or (spec.num_route_layers, spec.top_k, spec.num_experts) != (48, 8, 128)
        ):
            raise ValueError("Expected four workers and one fresh Mini Base v0 draw")
        path = Path(self.path)
        if receipt_sha256 != self.receipt_sha256 or path.is_symlink() or not path.is_file():
            raise ValueError("Invalid fixed action file or B receipt")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("Fixed Mini action digest mismatch")
        data = json.loads(raw, object_pairs_hook=_unique_keys)
        rows = data.pop("rows", None)
        expected = dict(
            format="mini-base-fixed-actions-v1",
            purpose="fixed_action_probe",
            receipt_sha256=receipt_sha256,
            policy_version=0,
        )
        if _json(data) != _json(expected) or not isinstance(rows, list) or len(rows) != 16:
            raise ValueError("Expected a sealed v0 fixed action probe with 16 actions")

        salts, attempts = set(), set()
        assigned = {}
        for slot, row in enumerate(rows):
            group, sibling = divmod(slot, 4)
            key = training_request_id(f"g1-{group}", sibling, 4, prompts=4, workers=1) + "-turn-0"
            if set(row) != _ROW_FIELDS or row["sample_id"] != ids[group] or row["request_id"] != key:
                raise ValueError(f"Wrong sample or request at fixed action slot {slot}")
            request, response = row["request"], row["response"]
            wire = request["request_id"]
            salt = request["cache_salt"]
            cached = response["usage"]["prompt_tokens_details"]["cached_tokens"]
            (choice,) = response["choices"]
            if (
                not re.fullmatch(r"mini-fixed-v1\.[0-9a-f]{32}\." + re.escape(key), wire)
                or wire.split(".")[1] in attempts
                or response["request_id"] not in _accepted_request_id_echoes(wire)
                or choice["finish_reason"] not in ("length", "stop")
                or {"gold", "reward", "answer", "advantage"} & (choice.keys() | response.keys())
                or not re.fullmatch("inkling2-r3:[0-9a-f]{32}", salt)
                or salt in salts
                or type(cached) is not int
                or cached != 0
                or request["sampling_params"]["seed"] != _derive_request_seed(_PROBE_SEED, key)
            ):
                raise ValueError(f"Wrong Mini capture identity, isolation or seed at {key}")
            salts.add(salt)
            attempts.add(wire.split(".")[1])
            if group == worker_index:
                _check_routing_header(response)
                assigned[key] = row
        return _Replay(assigned, config, renderer)


class _Replay:
    def __init__(self, rows, config, renderer):
        self._pending = rows
        self._active = {}
        self._delivered = 0
        self._client = VLLMGenerateClient(
            config.generator_for_replica().model_copy(update={"seed": _PROBE_SEED}),
            transport=self,
            parse_completion=renderer.parse_completion,
            expert_replay=config.algorithm.expert_replay,
        )

    async def generate(self, request_id, token_ids, *, max_tokens=None, cache_salt=None, images=()) -> Completion:
        # Reserve before yielding. A failed or cancelled slot cannot be retried.
        row = self._pending.pop(request_id, None)
        if row is None or cache_salt is not None or len(images) != 1:
            raise RolloutPolicyError(f"Unexpected or repeated Mini action slot {request_id}")
        (image,) = images
        if (
            image.family != "inkling2_loop"
            or _json(image.grid_thw) != _json(row["grid_thw"])
            or image.digest != row["image_sha256"]
            or hashlib.sha256(base64.b64decode(image.png, validate=True)).hexdigest() != image.digest
        ):
            raise RolloutPolicyError(f"Mini image binding mismatch at {request_id}")
        self._active[request_id] = row
        try:
            result = await self._client.generate(
                request_id,
                token_ids,
                max_tokens=max_tokens,
                images=images,
                cache_salt=row["request"]["cache_salt"],
            )
        except Exception as exc:
            # No live transport is involved. A bad recording must abort the
            # paired update, never become an individual infrastructure skip.
            raise RolloutPolicyError(f"Invalid fixed Mini action {request_id} ({type(exc).__name__})") from exc
        finally:
            self._active.pop(request_id, None)
        self._delivered += 1
        if self._delivered == 4:
            self.verify_complete()
        # Local replay time is not the original sampling duration.
        return replace(result, wall_time_ms=None)

    async def request(self, method, path, *, json_body=None, query=None) -> HttpResponse:
        if (method, path) != ("POST", "/inference/v1/generate") or query or not json_body:
            raise ValueError("Fixed Mini actions only accept native generation requests")
        key = json_body["request_id"]
        row = self._active.pop(key)
        # Only the already-verified transport envelope has a different name.
        if _json(json_body) != _json({**row["request"], "request_id": key}):
            raise ValueError(f"Native Mini request differs from sealed request at {key}")
        return HttpResponse(200, {}, _json({**row["response"], "request_id": key}))

    def verify_complete(self) -> None:
        if self._pending or self._active or self._delivered != 4:
            raise RolloutPolicyError("Fixed Mini action group incomplete")
