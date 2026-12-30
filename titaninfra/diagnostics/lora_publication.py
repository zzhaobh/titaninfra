"""Offline LoRA qualification. Never enables a serving path or installs a hook."""

from __future__ import annotations

import hashlib
import importlib.metadata
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from titaninfra.diagnostics.rl_attention import PolicyEvidence, fixed_action_drift, verify_fresh_request
from titaninfra.diagnostics.score_drift import score_drift

if TYPE_CHECKING:
    from titaninfra.config import RLConfig
    from titaninfra.rl.diagnostics.lance_records import LanceDraw
    from titaninfra.rl.lora_publication import MergedLoRAPublication
    from titaninfra.rl.types import Rollout

_BACKEND = {
    "lora/worker_manager.py": "eced92a0c40312054581d37a6d9f39debf289642f326cbc6caf59801817c26ca",
    "lora/model_manager.py": "0f942b60b6f060271a1f2974faa8e05a491ff64435e543dffc9e7a0059ae71c2",
    "lora/request.py": "5eef585474cc9106ab1c89539d58e58b21ce3ac4b631a541ab0bc499415995dd",
    "v1/worker/lora_model_runner_mixin.py": "674dca78295114fa4a2d6cea737668c934063aaaaa9185a0eb6bcc9ac6e7a63b",
    "entrypoints/serve/lora/api_router.py": "16866a5db7ff1cd21965a854241939a7e488234e60fb11c26e406de6dc4df0eb",
    "entrypoints/openai/models/serving.py": "12cb693f1bb11da87de829fc8a096ca905f45e97325c0f695ef2fc9e7a6e88df",
}


def _shapes(value):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return [_shapes(item) for item in value]
    return list(value.shape)


def inspect_incremental_worker(runner, *, projections: tuple[str, ...], adapter_id: int) -> dict:
    """Read vLLM wrapper, active slot and loaded factor inventory without loading anything.

    Supply concrete serving module paths after the model's HF/packed mapping.
    In this build, activating an adapter resets missing projections. The API
    can reuse its old integer ID and same-path reload leaves prefix blocks
    live. Neither a loaded ID nor a matching wrapper proves a hot update.
    """
    if type(adapter_id) is not int or adapter_id < 1 or not projections or len(projections) != len(set(projections)):
        raise ValueError("Expected a positive LoRA ID and distinct serving projections")
    dist = importlib.metadata.distribution("vllm")
    root = Path(dist.locate_file("vllm"))
    if dist.version != "0.35.0" or any(
        hashlib.sha256((root / key).read_bytes()).hexdigest() != pin for key, pin in _BACKEND.items()
    ):
        raise ValueError("Incremental LoRA inspection requires the audited vLLM 0.35.0 worker")
    worker = getattr(runner, "lora_manager", None)
    manager = getattr(worker, "_adapter_manager", None)
    result = {
        "vllm": dist.version,
        "manager": manager is not None,
        "add_lora": callable(getattr(runner, "add_lora", None)),
        "active_slot": None,
        "projections": {},
        "missing": list(projections),
        "incremental_verified": False,
        "reason": "No atomic full-module, buffer, version and cache verification on the adapter path",
    }
    if manager is None:
        return result
    ids = sorted(runner.list_loras())
    slots = [i for i, value in enumerate(manager.lora_index_to_id) if value == adapter_id]
    registered = manager.list_adapters()
    if sorted(registered) != ids or len(slots) > 1 or (slots and adapter_id not in registered):
        raise ValueError("Inconsistent loaded LoRA adapter inventory")
    result.update(
        loaded_ids=ids,
        active_slot=slots[0] if slots else None,
        moe_3d=manager._is_3d_moe_model,
        moe_shared=manager._enable_moe_shared_loras,
        moe_mixed=manager._enable_mixed_moe_lora_format,
    )
    adapter = registered.get(adapter_id)
    for path in projections:
        if path not in manager.modules or adapter is None:
            continue
        weights = manager._get_lora_layer_weights(adapter, path)
        if weights is None:
            continue
        result["projections"][path] = {
            "wrapper": type(manager.modules[path]).__qualname__,
            "a": _shapes(weights.lora_a),
            "b": _shapes(weights.lora_b),
        }
        result["missing"].remove(path)
    return result


def cache_salt(snapshot: MergedLoRAPublication, request_id: str) -> str:
    """Isolate the first request even on a restart of the same policy version."""
    if not request_id:
        raise ValueError("Missing request ID")
    return hashlib.sha256(f"{snapshot.version}/{snapshot.wire_sha256}/{request_id}".encode()).hexdigest()


def verify_first_requests(
    snapshot: MergedLoRAPublication,
    *,
    receivers: tuple[str, ...],
    requests: Mapping[str, tuple[PolicyEvidence, Rollout]],
    cold: tuple[PolicyEvidence, Rollout],
    previous_requests: set[str],
    resident_sha256: str,
) -> dict:
    """Compare each first isolated request with an independent born server.

    Use one fixed, single-turn seeded canary. Keep it outside RL. The hot
    server must attest complete spans and zero reused tokens. Agreement
    on this input cannot certify a backend's general cache reset behavior.
    """
    if not receivers or len(receivers) != len(set(receivers)) or set(receivers) != requests.keys():
        raise ValueError("Missing first LoRA request on a receiver")
    policy, reference = cold
    if not snapshot.source.transferred or policy.version != 0 or policy.weights_sha256 != resident_sha256:
        raise ValueError("Missing independent cold merged reference")
    seen = set(previous_requests)
    verify_fresh_request(reference, expected=policy, observed=policy, previous_requests=seen)
    if len(reference.turns) != 1:
        raise ValueError("Expected a single cold canary")
    first = reference.turns[0]
    baseline = first.completion
    if not first.prompt_token_ids or baseline.sampling_seed is None or baseline.cached_tokens != 0:
        raise ValueError("Cold canary needs prompt, seed and verified cache miss")
    seen.add(baseline.request_id)
    expected = replace(policy, version=snapshot.version)
    results = {}
    for name in receivers:
        observed, rollout = requests[name]
        verify_fresh_request(rollout, expected=expected, observed=observed, previous_requests=seen)
        if len(rollout.turns) != 1 or rollout.sample_id != reference.sample_id:
            raise ValueError("First LoRA canary changed")
        turn = rollout.turns[0]
        action = turn.completion
        if (
            not action.weight_version_spans
            or action.cached_tokens != 0
            or action.cache_salt != cache_salt(snapshot, action.request_id)
            or turn.prompt_token_ids != first.prompt_token_ids
            or tuple(x.hash_value for x in turn.images) != tuple(x.hash_value for x in first.images)
            or action.sampling_seed != baseline.sampling_seed
            or action.token_ids != baseline.token_ids
            or action.routed_experts != baseline.routed_experts
            or action.finish_reason != baseline.finish_reason
            or action.stop_reason != baseline.stop_reason
        ):
            raise ValueError(f"{name} failed isolated LoRA canary or action identity")
        seen.add(action.request_id)
        results[name] = score_drift(
            a - b for a, b in zip(action.behavior_logprobs, baseline.behavior_logprobs, strict=True)
        )
    return results


def replay_merged_update(
    before: MergedLoRAPublication,
    after: MergedLoRAPublication,
    config: RLConfig,
    draw: LanceDraw,
    replay: Mapping[tuple[str, int], Mapping[str, Any]],
    *,
    behavior: PolicyEvidence,
    trainer: PolicyEvidence,
    resident_sha256: str,
    expected_tokens: int,
) -> dict:
    """Bind the existing same-policy replay to the before/after snapshot pair.

    The two policies identify the same independently verified resident
    inventory. Stale online samples must be checked against their own
    snapshots. These statistics do not establish gradient equivalence.
    """
    if (
        before.base_sha256 != after.base_sha256
        or after.version != before.version + 1
        or behavior.version != before.version
        or behavior.weights_sha256 != resident_sha256
        or draw.committed_version != after.version
    ):
        raise ValueError("Wrong base, weights or policy age for LoRA fixed-action replay")
    result = fixed_action_drift(
        config, draw, replay, behavior=behavior, trainer=trainer, expected_tokens=expected_tokens
    )
    return {
        **result,
        "policy_age": 0,
        "adapter_changed": before.adapter_sha256 != after.adapter_sha256,
        "master_changed": before.effective_sha256 != after.effective_sha256,
        "wire_changed": before.wire_sha256 != after.wire_sha256,
    }


def committed_policy_ages(
    draw: LanceDraw,
    *,
    verified: Mapping[int, PolicyEvidence],
    requests: Mapping[str, PolicyEvidence],
    expected_tokens: int,
    max_age: int,
) -> dict[str, int]:
    """Partition active tokens by age, independently of same-policy replay.

    Use previously verified resident identities and per-request observations.
    A delayed trajectory is valid only under its original published policy.
    """
    from collections import Counter

    from titaninfra.rl.services.policy_age import policy_age_loss_tokens, sample_loss_tokens

    if (
        not draw.committed
        or not draw.optimizer_updated
        or type(draw.committed_version) is not int
        or type(max_age) is not int
        or max_age < 0
        or type(expected_tokens) is not int
        or expected_tokens <= 0
    ):
        raise ValueError("Invalid LoRA update or policy age budget")
    trainer = draw.committed_version - 1
    groups = {group.group_id: group for group in draw.admitted or ()}
    by_version = Counter()
    seen = set()
    for (group, sibling), sample in draw.samples_by_slot().items():
        rollout = groups[group].rollouts[sibling]
        version = rollout.policy_version
        if version not in verified or not 0 <= trainer - version <= max_age:
            raise ValueError("LoRA rollout from an unknown or stale version")
        expected = verified[version]
        ids = [turn.completion.request_id for turn in rollout.turns]
        if any(requests.get(key) != expected for key in ids) or not all(
            turn.completion.weight_version_spans for turn in rollout.turns
        ):
            raise ValueError("Missing or mixed LoRA request evidence")
        verify_fresh_request(rollout, expected=expected, observed=requests[ids[0]], previous_requests=seen)
        seen.update(ids)
        by_version[version] += sample_loss_tokens(sample)
    counts = policy_age_loss_tokens(by_version, trainer_version=trainer, denominator=expected_tokens)
    if not counts:
        raise ValueError("Missing active LoRA loss tokens")
    return counts
