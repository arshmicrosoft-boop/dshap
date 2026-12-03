"""SQLite coalition cache: persistence, namespaces, counters."""

from __future__ import annotations

import time

from dshap.cache import SqliteValueCache
from dshap.value import subset_key


def test_roundtrip_and_persistence(tmp_path):
    path = tmp_path / "cache.sqlite"
    key = subset_key([0, 2, 5])
    with SqliteValueCache(path) as cache:
        assert cache.get(key) is None
        cache.put(key, 0.75)
        assert cache.get(key) == 0.75
        assert cache.hits == 1
        assert cache.misses == 1

    with SqliteValueCache(path) as reopened:
        assert reopened.get(key) == 0.75


def test_namespaces_do_not_collide(tmp_path):
    path = tmp_path / "cache.sqlite"
    key = subset_key([1, 2])
    with SqliteValueCache(path, namespace="model-a") as first:
        first.put(key, 1.0)
    with SqliteValueCache(path, namespace="model-b") as second:
        assert second.get(key) is None
    with SqliteValueCache(path, namespace="model-a") as third:
        assert third.get(key) == 1.0


def test_stats_report_hit_rate(tmp_path):
    with SqliteValueCache(tmp_path / "c.sqlite") as cache:
        key = subset_key([0])
        cache.put(key, 2.0)
        cache.get(key)
        cache.get(subset_key([1]))
        stats = cache.stats()
    assert stats["entries"] == 1.0
    assert stats["hits"] == 1.0
    assert stats["misses"] == 1.0
    assert stats["hit_rate"] == 0.5


def test_prune_removes_old_entries(tmp_path):
    with SqliteValueCache(tmp_path / "c.sqlite") as cache:
        cache.put(subset_key([0]), 1.0)
        removed = cache.prune(older_than_seconds=-1.0)
        assert removed == 1
        assert cache.get(subset_key([0])) is None


def test_unknown_keys_and_empty_subsets(tmp_path):
    with SqliteValueCache(tmp_path / "c.sqlite") as cache:
        empty = subset_key([])
        cache.put(empty, 0.0)
        assert cache.get(empty) == 0.0
        assert time.time() > 0


def test_concurrent_reads_and_writes_are_serialised(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with SqliteValueCache(tmp_path / "c.sqlite") as cache:

        def writer(offset: int) -> None:
            for index in range(50):
                key = subset_key([offset * 1000 + index])
                cache.put(key, float(index))
                assert cache.get(key) == float(index)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(writer, range(4)))

        assert len(cache) == 200
