import asyncio
from unittest.mock import AsyncMock

import pytest

from titaninfra.rl.services.generator_pool import GeneratorPool


def test_colocated_checksum_parity_compares_values_and_keys():
    replicas = [AsyncMock() for _ in range(4)]
    for replica in replicas:
        replica.checksum.return_value = {"embedding": "a", "head": "b"}
    pool = GeneratorPool(replicas)
    assert asyncio.run(pool.verified_checksums()) == {"embedding": "a", "head": "b"}
    for mismatch in ({"embedding": "a", "head": "c"}, {"embedding": "a"}, {}):
        replicas[2].checksum.return_value = mismatch
        with pytest.raises(RuntimeError, match="generator-2"):
            asyncio.run(pool.verified_checksums())
    for replica in replicas:
        replica.checksum.return_value = {}
    with pytest.raises(RuntimeError, match="empty"):
        asyncio.run(pool.verified_checksums())
