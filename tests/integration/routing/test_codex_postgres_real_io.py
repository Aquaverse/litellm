"""Check the shared-state contract on independent PostgreSQL connections."""

import asyncio
from typing import Final
from uuid import uuid4

import pytest

from litellm.llms.chatgpt.quota import Limits, Window
from litellm.proxy.management_endpoints.codex_accounts.postgres import PostgresQuotaStore
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import ConcurrencyMeter
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota, Snapshot
from tests.integration._support.database import write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest.mark.asyncio
async def test_one_worker_claims_a_login_and_an_expired_owner_cannot_publish() -> None:
    key: Final = f"codex-login:test:{uuid4().hex}"
    async with connected_proxy_prisma() as a, connected_proxy_prisma() as b:
        first: Final = PostgresQuotaStore(lambda: a.writer_db)
        second: Final = PostgresQuotaStore(lambda: b.writer_db)
        try:
            assert await first.read(key) == ""
            assert not await first.replace(key, "missing", "late", 60)
            attempts: Final = await asyncio.gather(first.replace(key, "", "a", 60), second.replace(key, "", "b", 60))
            assert sum(attempts) == 1
            owner: Final = "a" if attempts[0] else "b"
            assert await second.read(key) == owner
            polls: Final = await asyncio.gather(
                first.replace(key, owner, "used", 60), second.replace(key, owner, "used", 60)
            )
            assert sum(polls) == 1
            write_rows(
                'UPDATE "LiteLLM_CodexState" SET expires_at = CURRENT_TIMESTAMP WHERE key = %s',
                (key,),
            )
            assert await first.read(key) == ""
            assert not await first.replace(key, "used", "late", 60)
            takeovers: Final = await asyncio.gather(
                first.replace(key, "", "fresh", 60), second.replace(key, "", "fresh", 60)
            )
            assert sum(takeovers) == 1
            assert not await second.replace(key, "used", "late", 60)
            assert await first.read(key) == "fresh"
        finally:
            write_rows('DELETE FROM "LiteLLM_CodexState" WHERE key = %s', (key,))


@pytest.mark.asyncio
async def test_postgres_workers_share_quota_probes_and_manual_pause() -> None:
    path: Final = f"/test/{uuid4().hex}.json"
    probes: Final[list[str]] = []
    limits: Final = Limits(primary_window=Window(used_percent=30, limit_window_seconds=18000, reset_at=2000))

    async def probe(ref: str) -> Limits:
        probes.append(ref)
        return limits

    async with connected_proxy_prisma() as a, connected_proxy_prisma() as b:
        first: Final = ChatGPTQuota(PostgresQuotaStore(lambda: a.writer_db), probe, clock=lambda: 1000)
        second: Final = ChatGPTQuota(PostgresQuotaStore(lambda: b.writer_db), probe, clock=lambda: 1000)
        snapshots: Final = await asyncio.gather(first.status(path), second.status(path))
        assert snapshots == [Snapshot(limits=limits, check_at=limits.next_check(1000))] * 2
        await first.reset(path, paused=True)
        paused: Final = await second.status(path)
        assert paused and paused.manual_pause and paused.limits == limits
        assert probes == [path]
        await second.reset(path)
        assert await first.status(path) == snapshots[0]
        assert probes == [path, path]
        await first.reset(path)


@pytest.mark.asyncio
async def test_measurement_uses_the_same_account_across_postgres_connections() -> None:
    ref: Final = f"db://codex/{uuid4().hex}"
    async with connected_proxy_prisma() as a, connected_proxy_prisma() as b:
        first: Final = ConcurrencyMeter(PostgresQuotaStore(lambda: a.writer_db))
        second: Final = ConcurrencyMeter(PostgresQuotaStore(lambda: b.writer_db))
        try:
            one, two = await asyncio.gather(first.start(ref, "a", "one"), second.start(ref, "b", "two"))
            assert one and two
            assert (await second.report(ref)).active == 2
            await asyncio.gather(two.finish(object()), one.finish(TimeoutError()))
            report: Final = await first.report(ref)
            assert report.active == 0 and report.peak == 2
            assert sum(row.timeouts for row in report.levels) == 1
            assert sum(row.succeeded for row in report.levels) == 1
        finally:
            write_rows('DELETE FROM "LiteLLM_CodexState" WHERE key = %s', (first.key(ref),))
