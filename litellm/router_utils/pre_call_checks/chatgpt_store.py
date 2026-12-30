"""Choose the same shared Codex store for routing, device login and OAuth refresh."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, Protocol

from litellm.caching.dual_cache import DualCache

# Compare the exact value read, so a late refresh or response cannot replace a newer snapshot.
_ACCESS: Final = """
local current = redis.call('GET', KEYS[1]) or ''
if #ARGV == 0 then return current end
if current ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3])
return 1
"""


class Store(Protocol):
    async def read(self, key: str) -> str: ...
    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool: ...


@dataclass(frozen=True, slots=True)
class RedisQuotaStore:
    cache: DualCache

    async def _access(self, key: str, args: Sequence[str | int]) -> object:
        redis: Final = self.cache.redis_cache
        if redis is None:
            raise RuntimeError("Router Redis is not configured")
        return await redis.async_register_script(_ACCESS)(keys=[key], args=args)

    async def read(self, key: str) -> str:
        raw: Final = await self._access(key, ())
        if isinstance(raw, bytes):
            return raw.decode()
        if isinstance(raw, str):
            return raw
        raise RuntimeError("ChatGPT quota store unavailable")

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        return await self._access(key, (previous, value, ttl)) == 1


@dataclass(frozen=True, slots=True)
class SharedQuotaStore:
    cache: DualCache
    postgres: ClassVar[Store | None] = None

    def _backend(self) -> Store:
        # Redis may be attached after router construction. Connection errors must never split a lease across stores.
        if self.cache.redis_cache is not None:
            return RedisQuotaStore(self.cache)
        fallback: Final = SharedQuotaStore.postgres
        if fallback is None:
            raise RuntimeError("Codex requires router Redis or a PostgreSQL-backed proxy")
        return fallback

    async def read(self, key: str) -> str:
        return await self._backend().read(key)

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        return await self._backend().replace(key, previous, value, ttl)
