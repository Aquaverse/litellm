"""Database-backed Codex cache and leases. All operations use the primary database."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from typing_extensions import LiteralString


class Writer(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


_READ: Final = """
SELECT "value" FROM "LiteLLM_CodexState"
WHERE "key" = $1 AND "expires_at" > clock_timestamp()
"""

# Reclaim abandoned sessions in bounded batches when claiming new keys. Never wait on another lease's cleanup.
_CLAIM: Final = """
WITH claimed AS (
    INSERT INTO "LiteLLM_CodexState" AS existing ("key", "value", "expires_at")
    VALUES ($1, $2, clock_timestamp() + $3::integer * INTERVAL '1 second')
    ON CONFLICT ("key") DO UPDATE
    SET "value" = EXCLUDED."value", "expires_at" = clock_timestamp() + $3::integer * INTERVAL '1 second'
    WHERE existing."expires_at" <= clock_timestamp()
    RETURNING "key"
), expired AS (
    SELECT "key" FROM "LiteLLM_CodexState"
    WHERE EXISTS (SELECT 1 FROM claimed) AND "expires_at" <= statement_timestamp() AND "key" <> $1
    ORDER BY "expires_at" LIMIT 16 FOR UPDATE SKIP LOCKED
), cleanup AS (
    DELETE FROM "LiteLLM_CodexState" USING expired
    WHERE "LiteLLM_CodexState"."key" = expired."key"
)
SELECT 1 AS changed FROM claimed
"""

_REPLACE: Final = """
UPDATE "LiteLLM_CodexState"
SET "value" = $3, "expires_at" = clock_timestamp() + $4::integer * INTERVAL '1 second'
WHERE "key" = $1 AND "value" = $2 AND "expires_at" > clock_timestamp()
RETURNING 1 AS changed
"""


@dataclass(frozen=True, slots=True)
class PostgresQuotaStore:
    writer: Callable[[], Writer]

    async def read(self, key: str) -> str:
        rows: Final = await self.writer().query_raw(_READ, key)
        if not rows:
            return ""
        value: Final = rows[0]["value"]
        if not isinstance(value, str):
            raise TypeError("Invalid Codex cache entry")
        return value

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        if not previous:
            return bool(await self.writer().query_raw(_CLAIM, key, value, ttl))
        return bool(await self.writer().query_raw(_REPLACE, key, previous, value, ttl))


def _writer() -> Writer:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise RuntimeError("Configure router Redis or connect the proxy to PostgreSQL for Codex.")
    return prisma_client.writer_db


postgres_store: Final = PostgresQuotaStore(_writer)
