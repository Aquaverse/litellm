import asyncio
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.router_utils.pre_call_checks.chatgpt_cache import CacheMeter
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import MeasuredAttempt
from tests.unit.router_utils.pre_call_checks.test_chatgpt_quota import MemoryStore


@pytest.mark.asyncio
async def test_cache_windows_weight_by_token_counts_and_ignore_unknown_observations() -> None:
    store: Final = MemoryStore()
    meter: Final = CacheMeter(store, lambda: store.now)
    completion: Final = MeasuredAttempt((), meter, "one")
    first: Final = {"usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}}
    second: Final = SimpleNamespace(
        response={"usage": {"input_tokens": 900, "input_tokens_details": {"cached_tokens": 800}}}
    )
    await completion.finish(first)
    store.now += 301
    await completion.finish(second)
    await completion.finish({"usage": {"input_tokens": 1000}})
    await completion.finish({"usage": {"input_tokens": 12, "input_tokens_details": {"cached_tokens": 100}}})
    await completion.finish(first, cached=True)
    await completion.finish(asyncio.CancelledError())
    await completion.finish(SimpleNamespace(type="response.failed", response=first))
    short, hour, day = await meter.report("one")
    assert (short.samples, short.cached_tokens, short.input_tokens) == (1, 800, 900)
    assert (hour.samples, hour.cached_tokens, hour.input_tokens) == (2, 800, 1000)
    assert day.samples == 2
    assert all(w.samples == 0 for w in await meter.report("other"))
    store.now += 3601
    assert [w.samples for w in await meter.report("one")] == [0, 0, 2]
    store.now += 86400
    assert all(w.samples == 0 for w in await meter.report("one"))


@pytest.mark.asyncio
async def test_missing_counts_are_distinct_from_a_reported_zero() -> None:
    meter: Final = CacheMeter(MemoryStore(), lambda: 1000)
    await meter.record("one", {"usage": {"input_tokens": 100, "input_tokens_details": {}}})
    assert (await meter.report("one"))[0].samples == 0
    await meter.record("one", {"usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}}})
    report: Final = (await meter.report("one"))[0]
    assert report.samples == 1 and report.cached_tokens == 0


@pytest.mark.asyncio
async def test_telemetry_outage_cannot_turn_a_successful_response_into_a_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Offline(MemoryStore):
        async def read(self, key: str) -> str:
            raise ConnectionError("offline")

    attempt: Final = MeasuredAttempt((), CacheMeter(Offline()), "account")
    await attempt.finish({"usage": {"input_tokens": 50, "input_tokens_details": {"cached_tokens": 10}}})
    assert "Codex cache usage unavailable (ConnectionError)" in caplog.text
