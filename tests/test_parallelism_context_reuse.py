from types import SimpleNamespace

from titaninfra.engine import train_step


def _context(**overrides):
    from torchtitan.config.parallelism import ParallelismConfig

    values = {
        "dp_replicate": 1,
        "dp_shard": 2,
        "cp": 1,
        "tp": 1,
        "pp": 1,
        "ep": 1,
        "world_size": 2,
        "enable_sequence_parallel": False,
        "_real_pp_group_for_fake_spmd": None,
        "storage_sharding": ParallelismConfig().storage_sharding,
        "process_group_options": {},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _cache_and_share():
    cache = getattr(train_step, "_PARALLELISM_CONTEXTS", None)
    share = getattr(train_step, "_share_parallelism_context", None)
    assert cache is not None
    assert share is not None
    cache.clear()
    return cache, share


def test_same_topology_reuses_the_first_parallelism_context():
    cache, share = _cache_and_share()
    first = _context()
    second = _context()

    assert share(first) is first
    assert share(second) is first
    assert len(cache) == 1


def test_different_topology_does_not_reuse_parallelism_context():
    cache, share = _cache_and_share()
    first = _context()
    different_tp = _context(dp_shard=1, tp=2)
    different_sp = _context(enable_sequence_parallel=True)

    assert share(first) is first
    assert share(different_tp) is different_tp
    assert share(different_sp) is different_sp
    assert len(cache) == 3


def test_different_storage_sharding_does_not_reuse_parallelism_context():
    import dataclasses

    cache, share = _cache_and_share()
    first = _context()
    base_storage = first.storage_sharding
    flipped = dataclasses.replace(
        base_storage,
        unshard_in_current_stream=not base_storage.unshard_in_current_stream,
    )
    different_storage = _context(storage_sharding=flipped)

    assert share(first) is first
    assert share(different_storage) is different_storage
    assert len(cache) == 2
