"""Reserve managed aliases without retaining the originals or the aliases."""

from __future__ import annotations

import hmac
import threading
from collections.abc import Mapping
from functools import lru_cache
from typing import Final

from cachetools import TTLCache
from fastapi import HTTPException

from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.core_helpers import as_object_list

_LOCK: Final = threading.Lock()
_CLAIM: Final = """
local accepted = {}
for i, key in ipairs(KEYS) do
    local owner = redis.call('GET', key)
    if not owner or owner == ARGV[i+1] then
        redis.call('SET', key, ARGV[i+1], 'EX', ARGV[1])
        accepted[i] = 1
    else
        accepted[i] = 0
    end
end
return accepted
"""


@lru_cache(maxsize=4)
def _local_claims(ttl: int) -> TTLCache[str, str]:
    return TTLCache[str, str](maxsize=65536, ttl=ttl)


def alias_conflicts(aliases: Mapping[str, str], scope_key: bytes, ttl: int, cache: DualCache | None) -> frozenset[str]:
    if not aliases:
        return frozenset()

    def digest(value: str) -> str:
        return hmac.digest(scope_key, value.encode("utf-8", "surrogatepass"), "sha256").hex()

    prefix: Final = "local_presidio:claims:{" + digest("slot") + "}:"
    keys: Final = tuple(prefix + digest("alias:" + alias.casefold()) for alias in aliases.values())
    owners: Final = tuple(digest("owner:" + value) for value in aliases)
    redis: Final = cache.redis_cache if cache is not None else None
    if redis is not None:
        from redis.exceptions import RedisError

        try:
            result: Final = as_object_list(redis.run_sync_script(_CLAIM, keys, (ttl, *owners)))
        except (RedisError, OSError, NotImplementedError):
            # An independent local fallback could assign another worker's alias to a new owner.
            raise HTTPException(503, "privacy_alias_unavailable") from None
        if result is None or len(result) != len(keys) or any(item not in (0, 1) for item in result):
            raise HTTPException(503, "privacy_alias_unavailable")
        return frozenset(src for src, ok in zip(aliases, result, strict=True) if not ok)

    with _LOCK:
        claims: Final = _local_claims(ttl)
        rejected: Final[set[str]] = set()  # mutable-ok: collect occupied aliases under the same lock
        for src, key, owner in zip(aliases, keys, owners, strict=True):
            if claims.get(key, owner) != owner:
                rejected.add(src)
            else:
                claims[key] = owner
        return frozenset(rejected)
