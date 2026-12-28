import base64
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
import respx

from litellm.caching.dual_cache import DualCache
from litellm.exceptions import RateLimitError, ServiceUnavailableError
from litellm.llms.chatgpt.quota import Limits, Window, fetch_usage
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota, RedisQuotaStore


class MemoryStore:
    def __init__(self) -> None:
        self.values: Final[dict[str, str]] = {}  # mutable-ok: emulate a shared key-value store

    async def read(self, key: str) -> str:
        return self.values.get(key, "")

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        if await self.read(key) != previous:
            return False
        self.values[key] = value
        return True


def _deployment(name: str) -> Mapping[str, object]:
    return {
        "model_info": {"id": name},
        "litellm_params": {"model": "chatgpt/model", "chatgpt_auth_file": f"/accounts/{name}.json"},
    }


def _usage(short: int, weekly: int) -> Limits:
    return Limits(
        primary_window=Window(used_percent=short, limit_window_seconds=18000, reset_at=1010),
        secondary_window=Window(used_percent=weekly, limit_window_seconds=604800, reset_at=1030),
    )


_POOL: Final = (_deployment("a"), _deployment("b"))


async def _balances(path: str) -> Limits:
    return _usage(10, 80) if path.endswith("a.json") else _usage(20, 10)


@pytest.mark.asyncio
@pytest.mark.parametrize(("draw", "name"), [(0.19, "a"), (0.21, "b")])
async def test_weighted_by_remaining_allowance_across_both_windows(draw: float, name: str) -> None:
    quota: Final = ChatGPTQuota(MemoryStore(), _balances, clock=lambda: 1000, draw=lambda: draw)
    assert await quota.select("pool", _POOL, {}, None) == (frozenset(), name)


@pytest.mark.asyncio
async def test_quota_does_not_repin_a_failed_deployment_on_retry() -> None:
    quota: Final = ChatGPTQuota(MemoryStore(), _balances, clock=lambda: 1000, draw=lambda: 0)
    assert await quota.select("pool", _POOL, {"_retry_skipped_deployment_ids": ("a",)}, None) == (frozenset(), "b")


@pytest.mark.asyncio
async def test_exhausted_accounts_remain_paused_until_confirmed_by_another_worker() -> None:
    store: Final = MemoryStore()

    async def paused(path: str) -> Limits:
        return _usage(100, 40) if path.endswith("a.json") else _usage(40, 100)

    first: Final = ChatGPTQuota(store, paused, clock=lambda: 1000)
    with pytest.raises(RateLimitError) as failure:
        await first.select("pool", _POOL, {}, None)
    assert failure.value.headers == {"retry-after": "10"}

    async def renewed(path: str) -> Limits:
        return Limits(primary_window=Window(used_percent=0, limit_window_seconds=18000, reset_at=2000))

    second: Final = ChatGPTQuota(store, renewed, clock=lambda: 1010)
    assert await second.select("pool", _POOL, {}, None) == (frozenset({"b"}), "a")
    after_week: Final = ChatGPTQuota(store, renewed, clock=lambda: 1030, draw=lambda: 0.9)
    assert await after_week.select("pool", _POOL, {}, None) == (frozenset(), "b")


@pytest.mark.asyncio
async def test_failed_quota_probe_excludes_only_its_account() -> None:
    async def probe(path: str) -> Limits:
        if path.endswith("a.json"):
            raise httpx.ReadTimeout("usage unavailable")
        return _usage(5, 50)

    check: Final = ChatGPTQuota(MemoryStore(), probe, clock=lambda: 1000)
    assert await check.select("pool", _POOL, {}, "a") == (frozenset({"a"}), "b")


@pytest.mark.asyncio
async def test_no_redis_does_not_route_unchecked_or_intercept_client_credentials() -> None:
    check: Final = ChatGPTQuota(RedisQuotaStore(DualCache()), _balances)
    payload: Final = base64.urlsafe_b64encode(b'{"https://api.openai.com/auth":{}}').decode().rstrip("=")
    forwarded: Final = {"extra_headers": {"Authorization": f"Bearer header.{payload}."}}
    assert await check.select("pool", _POOL, forwarded, None) == (frozenset(), None)
    assert await check.select("pool", ({"litellm_params": {"model": "openai/model"}},), {}, None) == (frozenset(), None)
    with pytest.raises(ServiceUnavailableError):
        await check.select("pool", _POOL, {}, None)


@pytest.mark.asyncio
async def test_stream_headers_pause_an_account_before_the_next_probe() -> None:
    store: Final = MemoryStore()
    writer: Final = ChatGPTQuota(store, _balances, clock=lambda: 1000)
    await writer.select("pool", _POOL, {}, None)
    headers: Final = {
        "x-codex-primary-used-percent": "100",
        "x-codex-primary-window-minutes": "300",
        "x-codex-primary-reset-at": "1010",
    }
    await writer.observe(_POOL[0], {}, SimpleNamespace(response=httpx.Response(200, headers=headers)))
    reader: Final = ChatGPTQuota(store, _balances, clock=lambda: 1002)
    assert await reader.select("pool", _POOL, {}, None) == (frozenset({"a"}), "b")
    assert all("/accounts/" not in key + value for key, value in store.values.items())


@pytest.mark.asyncio
async def test_rate_limit_without_window_headers_forces_a_usage_check() -> None:
    store: Final = MemoryStore()
    first: Final = ChatGPTQuota(store, _balances, clock=lambda: 1000)
    await first.select("pool", _POOL, {}, None)
    await first.observe(_POOL[0], {}, RateLimitError("rate limited", "chatgpt", "pool"))

    async def unavailable(path: str) -> Limits:
        return _usage(100, 20)

    second: Final = ChatGPTQuota(store, unavailable, clock=lambda: 1001)
    assert await second.select("pool", _POOL, {}, None) == (frozenset({"a"}), "b")


@pytest.mark.asyncio
async def test_reset_time_alone_does_not_reopen_an_unverified_account() -> None:
    store: Final = MemoryStore()

    async def first_usage(path: str) -> Limits:
        return _usage(100, 50) if path.endswith("a.json") else _usage(60, 70)

    async def second_usage(path: str) -> Limits | None:
        if path.endswith("a.json"):
            return None
        return Limits(primary_window=Window(used_percent=70, limit_window_seconds=604800, reset_at=1030))

    before: Final = ChatGPTQuota(store, first_usage, clock=lambda: 1000)
    after: Final = ChatGPTQuota(store, second_usage, clock=lambda: 1011)
    assert await before.select("pool", _POOL, {}, None) == (frozenset({"a"}), "b")
    assert await after.select("pool", _POOL, {}, None) == (frozenset({"a"}), "b")


@pytest.mark.asyncio
async def test_manual_pause_excludes_pinned_account_across_workers_and_retains_last_usage() -> None:
    store: Final = MemoryStore()
    admin: Final = ChatGPTQuota(store, _balances, clock=lambda: 1000)
    worker: Final = ChatGPTQuota(store, _balances, clock=lambda: 1002)
    ref: Final = "/accounts/a.json"
    assert await worker.select("pool", _POOL, {}, "a") == (frozenset(), "a")
    await admin.reset(ref, paused=True)
    await worker.observe(_POOL[0], {}, RateLimitError("late", "chatgpt", "pool"))
    assert await worker.select("pool", _POOL, {}, "a") == (frozenset({"a"}), "b")
    cached: Final = await admin.status(ref, cached_only=True)
    assert cached and cached.limits == await _balances(ref)
    await admin.reset(ref)
    assert await worker.select("pool", _POOL, {}, "a") == (frozenset(), "a")


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "needs_auth"), [(401, True), (403, True), (503, False)])
async def test_usage_status_distinguishes_login_failures_from_outages(
    status: int, needs_auth: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")

    async def probe(path: str) -> Limits | None:
        return await fetch_usage({})

    quota: Final = ChatGPTQuota(MemoryStore(), probe, clock=lambda: 1000)
    with respx.mock as upstream:
        upstream.get("https://chatgpt.com/backend-api/wham/usage").respond(status)
        snapshot: Final = await quota.status("/accounts/a.json")
    assert snapshot is not None and snapshot.limits is None
    assert snapshot.needs_auth is needs_auth
