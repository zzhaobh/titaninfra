"""Validation of the launch-only compiler cache policy, without a runtime."""

import json
import os

import pytest
from pydantic import ValidationError

from titaninfra.config import CompileCacheConfig, RLConfig, TrainConfig

_ENV = "TITANINFRA_COMPILE_CACHE"
_DIGEST = "0123456789abcdef" * 4


def test_launch_policy_is_independent_of_recipe_identity(monkeypatch):
    monkeypatch.setenv(_ENV, '{"mode":"off"}')
    assert CompileCacheConfig.from_env().mode == "off"
    assert CompileCacheConfig.from_env({}) == CompileCacheConfig()
    assert CompileCacheConfig().to_env() == {_ENV: '{"mode":"auto"}'}
    assert "compile_cache" not in TrainConfig.model_fields
    assert "compile_cache" not in RLConfig.model_fields


@pytest.mark.parametrize("mode", ["auto", "cold", "off"])
def test_local_directory_round_trip_does_not_probe_or_create_it(tmp_path, mode):
    local = tmp_path / "not-created"
    policy = CompileCacheConfig(mode=mode, directory=str(local))
    assert CompileCacheConfig.from_env(policy.to_env()) == policy
    assert not local.exists()


@pytest.mark.parametrize("mode", ["auto", "warm"])
def test_seed_round_trip_preserves_distinct_paths_and_does_not_modify_environment(monkeypatch, mode):
    monkeypatch.delenv(_ENV, raising=False)
    policy = CompileCacheConfig(mode=mode, directory="/cache", shared_directory="/cache-seeds", seed_sha256=_DIGEST)
    env = policy.to_env()
    assert set(env) == {_ENV}
    assert json.loads(env[_ENV]) == policy.model_dump()
    assert CompileCacheConfig.from_env(env) == policy
    assert _ENV not in os.environ
    assert policy.model_copy(update={"directory": None}).directory is None


@pytest.mark.parametrize("mode", ["cold", "off"])
@pytest.mark.parametrize(
    "seed",
    [{"shared_directory": "/seed"}, {"seed_sha256": _DIGEST}, {"shared_directory": "/seed", "seed_sha256": _DIGEST}],
)
def test_no_import_modes_reject_seed_settings(mode, seed):
    with pytest.raises(ValidationError, match="shared_directory|seed_sha256"):
        CompileCacheConfig(mode=mode, **seed)


@pytest.mark.parametrize("mode", ["auto", "warm"])
def test_seed_path_and_external_digest_are_a_pair(mode):
    with pytest.raises(ValidationError, match="seed_sha256"):
        CompileCacheConfig(mode=mode, shared_directory="/seed")
    with pytest.raises(ValidationError, match="shared_directory"):
        CompileCacheConfig(mode=mode, seed_sha256=_DIGEST)


def test_warm_always_requires_a_sealed_manifest():
    with pytest.raises(ValidationError, match="shared_directory"):
        CompileCacheConfig(mode="warm", directory="/local")


@pytest.mark.parametrize("digest", ["", _DIGEST[:-1], _DIGEST + "0", _DIGEST.upper(), "g" * 64, _DIGEST + "\n", 0])
def test_seed_digest_is_exactly_64_lowercase_hex_digits(digest):
    with pytest.raises(ValidationError, match="seed_sha256"):
        CompileCacheConfig(mode="warm", shared_directory="/seed", seed_sha256=digest)


@pytest.mark.parametrize("field", ["directory", "shared_directory"])
@pytest.mark.parametrize("path", ["", " ", "cache", "~/cache", "/a/../b", "/cache ", "/a b", "/a\tb", "/a\x00b", 1])
def test_directories_must_be_unambiguous_absolute_paths(field, path):
    values = {"directory": "/local", "shared_directory": "/seed", "seed_sha256": _DIGEST, field: path}
    with pytest.raises(ValidationError, match=field):
        CompileCacheConfig.model_validate(values)


@pytest.mark.parametrize("shared", ["/cache", "/cache/", "/cache/./seed", "/cache//seed", "//cache/seed", "/"])
def test_read_only_seed_must_be_disjoint_from_local_workspace(shared):
    with pytest.raises(ValidationError, match="overlap"):
        CompileCacheConfig(directory="/cache", shared_directory=shared, seed_sha256=_DIGEST)
    with pytest.raises(ValidationError, match="overlap"):
        CompileCacheConfig(directory=shared, shared_directory="/cache", seed_sha256=_DIGEST)


@pytest.mark.parametrize("value", ["", "auto", "null", "[]", '{"mode":"other"}', '{"dir":"/tmp"}', '{"mode":"warm"}'])
def test_bad_environment_is_never_treated_as_absent(value):
    with pytest.raises(ValidationError):
        CompileCacheConfig.from_env({_ENV: value})
