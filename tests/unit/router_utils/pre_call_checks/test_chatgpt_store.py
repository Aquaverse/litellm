from typing import Final
from unittest.mock import AsyncMock, Mock

import pytest

from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore, Store


@pytest.mark.asyncio
async def test_router_switches_to_redis_when_attached_after_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = AsyncMock(spec=Store)
    database.read.return_value = "postgres-lease"
    database.replace.return_value = True
    monkeypatch.setattr(SharedQuotaStore, "postgres", database)
    cache: Final = DualCache()
    store: Final = SharedQuotaStore(cache)
    assert await store.replace("key", "", "postgres-lease", 10)
    assert await store.read("key") == "postgres-lease"

    redis: Final = Mock(spec=RedisCache)
    redis.async_register_script.return_value = AsyncMock(side_effect=[1, b"redis-lease"])
    cache.attach_redis_cache(redis)
    assert await store.replace("key", "", "redis-lease", 10)
    assert await store.read("key") == "redis-lease"
    database.read.assert_awaited_once_with("key")
    database.replace.assert_awaited_once_with("key", "", "postgres-lease", 10)


@pytest.mark.asyncio
async def test_failed_redis_cannot_claim_the_same_lease_in_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = AsyncMock(spec=Store)
    monkeypatch.setattr(SharedQuotaStore, "postgres", database)
    redis: Final = Mock(spec=RedisCache)
    redis.async_register_script.return_value = AsyncMock(side_effect=ConnectionError("offline"))
    store: Final = SharedQuotaStore(DualCache(redis_cache=redis))
    with pytest.raises(ConnectionError):
        await store.read("login")
    with pytest.raises(ConnectionError):
        await store.replace("login", "", "claimed", 25)
    database.read.assert_not_awaited()
    database.replace.assert_not_awaited()
