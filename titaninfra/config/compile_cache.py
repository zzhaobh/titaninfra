"""Launch-time compiler cache policy shared by pretraining, SFT and RL."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from ._base import ConfigModel

_ENV = "TITANINFRA_COMPILE_CACHE"


class CompileCacheConfig(ConfigModel):
    """Choose restart behavior independently of the training recipe and checkpoint identity.

    Validation is lexical. The launcher must verify trust, filesystem isolation
    and seed contents on each host before using any cached code.
    """

    model_config = ConfigDict(strict=True)

    mode: Literal["auto", "cold", "warm", "off"] = Field(
        default="auto",
        description=(
            "Reuse compatible local artifacts automatically, start cold with a fresh workspace, "
            "require a verified warm seed, or turn managed reuse off."
        ),
    )
    directory: str | None = Field(
        default=None,
        description="Trusted absolute node-local cache root. Omit to use the deployment's local root.",
    )
    shared_directory: str | None = Field(
        default=None,
        description="Trusted absolute read-only seed directory containing manifest.json.",
    )
    seed_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Expected SHA-256 of manifest.json supplied through an independent trusted channel.",
    )

    @field_validator("directory", "shared_directory")
    @classmethod
    def _absolute_directory(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or "\x00" in value or any(c.isspace() for c in value):
            raise ValueError("Use an absolute directory without whitespace, NUL or '..' components")
        return value

    @model_validator(mode="after")
    def _validate_seed(self) -> Self:
        has_seed = self.shared_directory is not None or self.seed_sha256 is not None
        if self.mode in ("cold", "off") and has_seed:
            raise ValueError(f"mode={self.mode!r} forbids shared_directory and seed_sha256")
        if self.mode == "warm" or has_seed:
            if self.shared_directory is None or self.seed_sha256 is None:
                raise ValueError(f"mode={self.mode!r} requires both shared_directory and seed_sha256 for a seed")
        if self.directory is not None and self.shared_directory is not None:
            # POSIX paths may preserve a double leading slash. Compare components below the root.
            local = PurePosixPath("/", self.directory.lstrip("/"))
            shared = PurePosixPath("/", self.shared_directory.lstrip("/"))
            if local.is_relative_to(shared) or shared.is_relative_to(local):
                raise ValueError("directory and shared_directory must not overlap")
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Read TITANINFRA_COMPILE_CACHE as JSON. Only an absent variable selects defaults."""
        source = os.environ if environ is None else environ
        return cls.model_validate_json(source[_ENV]) if _ENV in source else cls()

    def to_env(self) -> dict[str, str]:
        """Return a launch environment overlay without changing the current process."""
        return {_ENV: self.model_dump_json(exclude_none=True)}
