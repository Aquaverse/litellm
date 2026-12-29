import asyncio
import base64
import json
from collections.abc import Iterator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import pytest
import respx

from litellm import Router
from litellm.exceptions import InternalServerError, RateLimitError, Timeout
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential
from litellm.router_utils.pre_call_checks.chatgpt_cache import CacheMeter
from litellm.router_utils.pre_call_checks.chatgpt_capacity import Capacity
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import ConcurrencyMeter
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.integration._support.redis_process import OwnedRedis, owned_redis


@pytest.fixture(scope="module")
def quota_redis(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedRedis]:
    with owned_redis(tmp_path_factory.mktemp("chatgpt-quota")) as server:
        yield server


def _usage(request: httpx.Request) -> httpx.Response:
    account: Final = request.headers["chatgpt-account-id"]
    return httpx.Response(
        200,
        json={
            "rate_limit": {
                "primary_window": {
                    "used_percent": 100 if account == "short" else 10,
                    "limit_window_seconds": 18000,
                    "reset_at": 4102444800,
                },
                "secondary_window": {
                    "used_percent": 100 if account == "weekly" else 20,
                    "limit_window_seconds": 604800,
                    "reset_at": 4102544800,
                },
            }
        },
    )


def _inference(request: httpx.Request, *, cached: int | None = 80) -> httpx.Response:
    account: Final = request.headers["chatgpt-account-id"]
    assert account in ("ready", "standby")
    assert "chatgpt_auth_file" not in request.content.decode()
    message: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "served", "annotations": []}],
    }
    response: Final = {
        "id": "resp_ready",
        "object": "response",
        "created_at": 1780000000,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [message],
        "usage": {
            "input_tokens": 100,
            **({"input_tokens_details": {"cached_tokens": cached}} if cached is not None else {}),
            "output_tokens": 0,
            "total_tokens": 100,
        },
    }
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "served",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": response},
    )
    return httpx.Response(
        200,
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={
            "content-type": "text/event-stream",
            "x-codex-primary-used-percent": "100",
            "x-codex-primary-window-minutes": "300",
            "x-codex-primary-reset-at": "4102444800",
        },
    )


def _deployment(directory: Path, account: str) -> dict[str, object]:
    auth: Final = directory / f"{account}.json"
    auth.write_text(json.dumps({"access_token": "<TOKEN>", "expires_at": 4102444800, "account_id": account}))
    return {
        "model_name": "pool",
        "model_info": {"mode": "responses", "id": account},
        "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": str(auth)},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["responses", "chat"])
@pytest.mark.parametrize("stream", [True, False])
async def test_two_routers_share_usage_probes_and_pause_on_response_headers(
    tmp_path: Path, quota_redis: OwnedRedis, monkeypatch: pytest.MonkeyPatch, endpoint: str, stream: bool
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    deployments: Final = tuple(_deployment(tmp_path, name) for name in ("short", "weekly", "ready"))
    first, second = (
        Router(
            model_list=list(deployments),
            redis_host=quota_redis.host,
            redis_port=quota_redis.port,
            optional_pre_call_checks=["chatgpt_quota"],
            num_retries=0,
        )
        for _ in range(2)
    )
    with respx.mock as http:
        usage: Final = http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
        inference: Final = http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_inference)
        picks: Final = await asyncio.gather(*(r.select("pool") for r in (first, second)))
        assert [pick["model_info"]["id"] for pick in picks] == ["ready", "ready"]
        messages: Final = [{"role": "user", "content": "test"}]
        result: Final = await (
            first.aresponses(model="pool", input=messages, stream=stream)
            if endpoint == "responses"
            else first.acompletion(model="pool", messages=messages, stream=stream)
        )
        if stream:
            assert [chunk async for chunk in result]
        with pytest.raises(RateLimitError):
            await second.aresponses(model="pool", input=[{"role": "user", "content": "test"}])
        assert (usage.call_count, inference.call_count) == (3, 1)


@pytest.fixture
def managed_routers(quota_redis: OwnedRedis, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Router, ConcurrencyMeter]:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    ref: Final = f"db://codex/{uuid4().hex}"

    async def load_account(name: str) -> ChatGPTClientCredential:
        assert name == ref
        claim: Final = b'{"https://api.openai.com/auth":{"chatgpt_account_id":"ready"}}'
        token: Final = "mock." + base64.urlsafe_b64encode(claim).decode().rstrip("=") + ".mock"
        return ChatGPTClientCredential(token, "ready")

    monkeypatch.setattr(ChatGPTQuota, "load_account", load_account)
    deployment: Final = {
        "model_name": "pool",
        "model_info": {"mode": "responses", "id": "ready"},
        "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": ref},
    }
    first, second = (
        Router(
            model_list=[deployment],
            redis_host=quota_redis.host,
            redis_port=quota_redis.port,
            optional_pre_call_checks=["chatgpt_quota"],
            num_retries=0,
        )
        for _ in range(2)
    )

    return ref, first, ConcurrencyMeter(SharedQuotaStore(second.health().store))


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("timeout", [False, True])
async def test_failed_attempt_frees_capacity_and_does_not_contribute_cache_hits(
    managed_routers: tuple[str, Router, ConcurrencyMeter], endpoint: str, timeout: bool
) -> None:
    ref, router, meter = managed_routers
    capacity: Final = Capacity(meter.store)

    async def fail(request: httpx.Request) -> httpx.Response:
        assert await capacity.active(ref) == 1
        if timeout:
            raise httpx.ReadTimeout("Timed out", request=request)
        return httpx.Response(500, json={"error": {"message": "Unavailable"}})

    with respx.mock as http:
        http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
        http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=fail)
        messages: Final = [{"role": "user", "content": "test"}]
        request: Final = (
            router.aresponses(model="pool", input=messages)
            if endpoint == "responses"
            else router.acompletion(model="pool", messages=messages)
        )
        with pytest.raises(Timeout if timeout else InternalServerError):
            await request
        assert await capacity.active(ref) == 0
        assert (await meter.report(ref)).active == 0
        assert (await CacheMeter(meter.store).report(ref))[0].samples == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize(
    ("streaming", "cancel", "cached"),
    [
        (False, False, 80),
        (True, False, 80),
        (True, True, 80),
        (False, False, None),
        (True, False, None),
        (True, False, 0),
    ],
)
async def test_managed_attempts_track_stream_lifetime_in_redis(
    managed_routers: tuple[str, Router, ConcurrencyMeter],
    endpoint: str,
    streaming: bool,
    cancel: bool,
    cached: int | None,
) -> None:
    ref, first, meter = managed_routers

    def serve(request: httpx.Request) -> httpx.Response:
        return _inference(request, cached=cached)

    with respx.mock as http:
        http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
        http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=serve)
        messages: Final = [{"role": "user", "content": "test"}]
        stream: Final = await (
            first.aresponses(model="pool", input=messages, stream=streaming)
            if endpoint == "responses"
            else first.acompletion(model="pool", messages=messages, stream=streaming)
        )
        capacity: Final = Capacity(meter.store)
        assert await capacity.active(ref) == int(streaming)
        assert (await meter.report(ref)).active == int(streaming)
        if cancel:
            await stream.aclose()
        elif streaming:
            assert [chunk async for chunk in stream]
        report: Final = await meter.report(ref)
        assert await capacity.active(ref) == 0
        assert report.active == 0 and report.peak == 1
        assert (report.levels[0].succeeded, report.levels[0].cancelled) == (int(not cancel), int(cancel))
        window: Final = (await CacheMeter(meter.store).report(ref))[0]
        assert (window.samples, window.input_tokens, window.cached_tokens) == (
            (0, 0, 0) if cancel or cached is None else (1, 100, cached)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["redis", "postgres"])
async def test_two_workers_reserve_slots_across_groups_and_use_another_account_when_full(
    quota_redis: OwnedRedis, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("LITELLM_CODEX_ADAPTIVE_ROUTING", "true")
    primary: Final = f"db://codex/{uuid4().hex}"
    other: Final = f"db://codex/{uuid4().hex}"

    async def load_account(ref: str) -> ChatGPTClientCredential:
        name: Final = "ready" if ref == primary else "standby"
        claim: Final = json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": name}}).encode()
        token: Final = "mock." + base64.urlsafe_b64encode(claim).decode().rstrip("=") + ".mock"
        return ChatGPTClientCredential(token, name, max_concurrency=2 if ref == primary else 1)

    def member(group: str, ref: str) -> dict[str, object]:
        return {
            "model_name": group,
            "model_info": {"mode": "responses", "id": group + ref[-8:]},
            "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": ref},
        }

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_inference(request).content, headers={"content-type": "text/event-stream"})

    async with AsyncExitStack() as stack:
        if backend == "postgres":
            from litellm.proxy import proxy_server

            client: Final = await stack.enter_async_context(connected_proxy_prisma())
            monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(ChatGPTQuota, "load_account", load_account)
        workers: Final = tuple(
            Router(
                model_list=[
                    member("luna", primary),
                    member("astra", primary),
                    member("both", primary),
                    member("both", other),
                ],
                redis_host=quota_redis.host if backend == "redis" else None,
                redis_port=quota_redis.port if backend == "redis" else None,
                optional_pre_call_checks=["chatgpt_quota"],
                num_retries=0,
            )
            for _ in range(2)
        )
        store: Final = SharedQuotaStore(workers[0].health().store)
        assert (store.cache.redis_cache is None) == (backend == "postgres")
        capacity: Final = Capacity(store)
        with respx.mock(using="httpx") as http:
            if backend == "postgres":
                http.route(host__in=("localhost", "127.0.0.1")).pass_through()
                assert await capacity.active(primary) == 0
            http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
            calls: Final = http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=serve)
            messages: Final = [{"role": "user", "content": "test"}]
            turns: Final = await asyncio.gather(
                *(
                    workers[n % 2].aresponses(model=("luna", "astra")[n % 2], input=messages, stream=True)
                    for n in range(6)
                ),
                return_exceptions=True,
            )
            streams: Final = tuple(turn for turn in turns if not isinstance(turn, BaseException))
            for stream in streams:
                stack.push_async_callback(stream.aclose)
            assert len(streams) == 2
            assert sum(isinstance(turn, RateLimitError) for turn in turns) == 4
            assert calls.call_count == 2
            assert await capacity.active(primary) == 2
            replacement: Final = await workers[1].aresponses(model="both", input=messages, stream=True)
            stack.push_async_callback(replacement.aclose)
            assert await capacity.active(other) == 1
            with pytest.raises(RateLimitError) as busy:
                await workers[0].aresponses(model="both", input=messages)
            assert busy.value.headers["retry-after"] == "1"
            assert calls.call_count == 3
            await replacement.aclose()
            await asyncio.gather(*(stream.aclose() for stream in streams))
            assert await capacity.active(primary) == await capacity.active(other) == 0
