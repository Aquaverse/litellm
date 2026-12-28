import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Final

import httpx
import pytest

from litellm.router_utils.pre_call_checks.chatgpt_concurrency import ConcurrencyMeter
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota


class MemoryStore:
    def __init__(self) -> None:
        self.values: Final[dict[str, str]] = {}  # mutable-ok: emulate shared CAS storage

    async def read(self, key: str) -> str:
        return self.values.get(key, "")

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        if await self.read(key) != previous:
            return False
        self.values[key] = value
        return True


class UnavailableStore(MemoryStore):
    async def read(self, key: str) -> str:
        raise ConnectionError("unavailable")


_REF: Final = "db://codex/test"


@pytest.mark.asyncio
async def test_overlapping_models_share_levels_but_keep_independent_outcomes() -> None:
    store: Final = MemoryStore()
    meter: Final = ConcurrencyMeter(store)
    first: Final = await meter.start(_REF, "a", "first")
    second: Final = await meter.start(_REF, "b", "second")
    assert first and second
    assert (await meter.report(_REF)).active == 2
    await second.finish(httpx.ReadTimeout("slow"))
    await second.finish(object())
    third: Final = await meter.start(_REF, "b", "third")
    assert third
    await asyncio.gather(first.finish(object()), third.finish(asyncio.CancelledError()))
    report: Final = await meter.report(_REF)
    assert (report.active, report.peak, report.models) == (0, 2, ("a", "b"))
    low, high = report.levels
    assert (low.concurrency, low.succeeded, high.concurrency, high.timeouts, high.cancelled) == (1, 1, 2, 1, 1)
    assert low.p95_ms is not None and high.p95_ms is None
    assert (await meter.report(_REF, "b")).levels == (high,)
    assert (await meter.report("another")).levels == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "field"), [(429, "limited"), (504, "timeouts"), (502, "server_errors"), (403, "other_errors")]
)
async def test_status_codes_and_no_response_data(status: int, field: str) -> None:
    store: Final = MemoryStore()
    meter: Final = ConcurrencyMeter(store)
    attempt: Final = await meter.start(_REF, "a", "test")
    assert attempt
    request: Final = httpx.Request("GET", "https://example.com")
    await attempt.finish(httpx.HTTPStatusError("private", request=request, response=httpx.Response(status)))
    level: Final = (await meter.report(_REF)).levels[0]
    assert getattr(level, field) == 1
    assert "private" not in str(store.values)


@pytest.mark.asyncio
async def test_bounded_history_and_nearest_rank_p95_of_successes() -> None:
    store: Final = MemoryStore()
    meter: Final = ConcurrencyMeter(store, clock=lambda: 100)
    previous: Final = json.dumps({"samples": [(90, "a", 1, "ok", n) for n in range(500)]})
    assert await store.replace(meter.key(_REF), "", previous, 86400)
    attempt: Final = await meter.start(_REF, "a", "latest")
    assert attempt
    await attempt.finish(TimeoutError())
    level: Final = (await meter.report(_REF)).levels[0]
    assert (level.succeeded, level.timeouts, level.p95_ms) == (499, 1, 475)


@pytest.mark.asyncio
async def test_stream_failure_with_an_http_success_status() -> None:
    meter: Final = ConcurrencyMeter(MemoryStore())
    attempt: Final = await meter.start(_REF, "a", "test")
    assert attempt
    response: Final = SimpleNamespace(error={"code": "rate_limit_exceeded"})
    await attempt.finish(SimpleNamespace(type="response.failed", response=response))
    assert (await meter.report(_REF)).levels[0].limited == 1


@pytest.mark.asyncio
async def test_expiry_and_cancelled_or_cached_requests() -> None:
    meter: Final = ConcurrencyMeter(MemoryStore(), clock=lambda: 0)
    cached: Final = await meter.start(_REF, "a", "cached")
    assert cached
    await cached.finish(object(), cached=True)
    assert not (await meter.report(_REF)).levels
    finished: Final = await meter.start(_REF, "a", "closed")
    assert finished
    await finished.finish(GeneratorExit())
    assert await meter.start(_REF, "a", "abandoned")
    later: Final = await replace(meter, clock=lambda: 3600).report(_REF)
    assert later.active == 0 and later.levels[0].cancelled == 1
    assert (await replace(meter, clock=lambda: 86400).report(_REF)).peak == 0


@pytest.mark.asyncio
async def test_only_managed_async_model_calls_and_fail_open_on_storage_error() -> None:
    quota: Final = ChatGPTQuota(MemoryStore())
    deployment: Final = {"litellm_params": {"model": "chatgpt/a", "chatgpt_auth_file": _REF}}
    assert await quota.measure(deployment, {}, "aembedding", "one") is None
    assert await quota.measure({}, {}, "acompletion", "two") is None
    assert await ChatGPTQuota(UnavailableStore()).measure(deployment, {}, "aresponses", "three") is None
    assert await quota.measure(deployment, {}, "aresponses", "four")
