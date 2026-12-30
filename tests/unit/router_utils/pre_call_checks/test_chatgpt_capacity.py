import asyncio
import hashlib
from dataclasses import replace
from typing import Final

import pytest

from litellm.exceptions import RateLimitError, ServiceUnavailableError
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential
from litellm.router_utils.pre_call_checks.chatgpt_capacity import Admission, Capacity
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota, Snapshot
from tests.unit.router_utils.pre_call_checks.test_chatgpt_quota import _POOL, _SESSION, MemoryStore, _usage


async def _load(ref: str) -> ChatGPTClientCredential:
    return ChatGPTClientCredential("<API_KEY>", ref, max_concurrency=2)


@pytest.mark.asyncio
async def test_workers_share_permits_and_shrink_without_cancelling_in_flight_calls() -> None:
    store: Final = MemoryStore()
    first: Final = Capacity(store, lambda: store.now)
    second: Final = Capacity(store, lambda: store.now)
    workers: Final = tuple(Admission(capacity, _load) for capacity in (first, second, second))
    ref: Final = "db://codex/shared"
    try:
        held: Final = await asyncio.gather(*(worker.reserve(ref, "pool") for worker in workers))
        assert sum(held) == 2
        assert await second.active(ref) == 2

        async def reduced(name: str) -> ChatGPTClientCredential:
            return replace(await _load(name), max_concurrency=1)

        await second.invalidate(ref)
        assert not await first.update(ref, "another", load=reduced)
        await workers[0].release()
        assert await second.active(ref) == 1
        assert not await first.update(ref, "another", load=reduced)
        await workers[1].release()
        assert await first.update(ref, "another", load=reduced)
        store.now += 91
        assert await second.active(ref) == 0
        assert not await first.update(ref, "another")
    finally:
        for worker in workers:
            await worker.release()


@pytest.mark.asyncio
async def test_adaptive_routes_new_sessions_to_idle_accounts_without_moving_existing_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: Final = MemoryStore()
    quota: Final = ChatGPTQuota(store, clock=lambda: store.now, draw=lambda: 0.4)
    capacity: Final = Capacity(store, lambda: store.now)
    paths: Final = ("db://codex/a", "db://codex/b")
    pool: Final = tuple(
        {**deployment, "litellm_params": {"model": "chatgpt/model", "chatgpt_auth_file": ref}}
        for deployment, ref in zip(_POOL, paths, strict=True)
    )

    async def seed(ref: str, used: int) -> None:
        key: Final = "chatgpt-quota:v1:" + hashlib.sha256(ref.encode()).hexdigest()
        state: Final = Snapshot(limits=_usage(used, used), check_at=1020)
        assert await store.replace(key, await store.read(key), state.model_dump_json(), 60)

    for ref in paths:
        await seed(ref, 20)
    monkeypatch.delenv("LITELLM_CODEX_ADAPTIVE_ROUTING", raising=False)
    assert await capacity.update(paths[0], "one", load=_load)
    assert await quota.select("pool", pool, _SESSION, None) == (frozenset(), "a")
    monkeypatch.setenv("LITELLM_CODEX_ADAPTIVE_ROUTING", "true")
    assert await quota.select("pool", pool, {}, None) == (frozenset(), "b")
    assert await quota.select("pool", pool, _SESSION, None) == (frozenset(), "a")
    assert await capacity.update(paths[0], "one", release=True)
    assert await quota.select("pool", pool, {}, None) == (frozenset(), "a")
    await seed(paths[0], 80)
    assert await quota.select("pool", pool, {}, None) == (frozenset(), "b")

    assert await capacity.update(paths[0], "one", load=_load)
    assert await capacity.update(paths[0], "two", load=_load)
    admission: Final = Admission(capacity, _load)
    try:
        assert await quota.select("pool", pool, _SESSION, None, admission) == (frozenset({"a"}), "b")
        retry: Final = {**_SESSION, "_retry_skipped_deployment_ids": ("b",)}
        with pytest.raises(RateLimitError):
            await quota.select("pool", pool, retry, None, Admission(capacity, _load))
        attempt: Final = await quota.measure(pool[1], _SESSION, "aresponses", "switch", admission)
        assert attempt is not None
        await attempt.finish({})
        assert await capacity.active(paths[1]) == 0
        assert await capacity.update(paths[0], "two", release=True)
        await seed(paths[1], 99)
        assert await quota.select("pool", pool, _SESSION, None) == (frozenset(), "b")
    finally:
        await admission.release()


@pytest.mark.asyncio
async def test_admission_denies_a_request_if_the_shared_store_cannot_confirm_capacity() -> None:
    class Broken(MemoryStore):
        async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
            raise ConnectionError("unavailable")

    admission: Final = Admission(Capacity(Broken()), _load)
    with pytest.raises(ServiceUnavailableError):
        await admission.reserve("db://codex/a", "pool")
    assert admission.pending is None


@pytest.mark.asyncio
async def test_database_attempt_releases_once_on_failure_even_if_a_second_finish_arrives() -> None:
    store: Final = MemoryStore()
    cap: Final = Capacity(store, lambda: store.now)
    admission: Final = Admission(cap, _load)
    quota: Final = ChatGPTQuota(store, clock=lambda: store.now)
    ref: Final = "db://codex/a"
    deployment: Final = {
        **_POOL[0],
        "litellm_params": {"model": "chatgpt/model", "chatgpt_auth_file": ref},
    }
    attempt: Final = await quota.measure(deployment, _SESSION, "acompletion", "one", admission)
    assert attempt is not None and await cap.active(ref) == 1
    await attempt.finish(TimeoutError())
    assert await cap.active(ref) == 0
    assert await admission.reserve(ref, "other")
    await attempt.finish(asyncio.CancelledError())
    assert await cap.active(ref) == 1
    await admission.release()
