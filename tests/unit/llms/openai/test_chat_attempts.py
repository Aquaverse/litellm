"""OpenAI SDK dispatch evidence belongs to the active managed chat only."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Final
from uuid import UUID

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.chat_attempts import ChatAttempts, observe_chat_attempts
from litellm.llms.openai.openai import OpenAIChatCompletion


async def _chat(client: AsyncOpenAI, call_id: str, stream: bool) -> None:
    log: Final = Logging(
        model="demo",
        messages=[],
        stream=stream,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id="chat",
    )
    await OpenAIChatCompletion().make_openai_chat_completion_request(
        openai_aclient=client,
        data={"model": "demo", "messages": [{"role": "user", "content": "private input"}], "stream": stream},
        timeout=2,
        logging_obj=log,
    )


def _client(monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport, retries: int) -> AsyncOpenAI:
    http: Final = OpenAIChatCompletion.get_async_http_client()
    assert http is not None
    monkeypatch.setattr(http, "_transport_for_url", lambda url: transport)
    return AsyncOpenAI(
        api_key="<API_KEY>", base_url="https://model.example.invalid", http_client=http, max_retries=retries
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_every_sdk_retry_has_a_distinct_dispatch_even_if_the_call_fails(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    attempts: Final = ChatAttempts("call")
    dispatched: Final[list[str]] = []  # mutable-ok: capture each distinct dispatch as seen by HTTPX

    def respond(request: httpx.Request) -> httpx.Response:
        event: Final = tuple(attempts.events.values())[-1]
        assert event.http_status is None
        assert event.attempt_id not in str(request.headers) and event.attempt_id.encode() not in request.content
        dispatched.append(event.attempt_id)
        return httpx.Response(504, headers={"retry-after-ms": "1"}, json={"message": "private error"})

    async with _client(monkeypatch, httpx.MockTransport(respond), 1) as client:
        with observe_chat_attempts(attempts), pytest.raises(APIStatusError) as error:
            await _chat(client, "call", stream)
    assert error.value.status_code == 504
    assert len(set(dispatched)) == 2 and dispatched == list(attempts.events)
    for attempt in attempts.events.values():
        assert UUID(attempt.attempt_id).version == 4
        assert datetime.fromisoformat(attempt.started_at).tzinfo == timezone.utc
        assert asdict(attempt) == {
            "attempt_id": attempt.attempt_id,
            "started_at": attempt.started_at,
            "http_status": 504,
        }


@pytest.mark.asyncio
async def test_connect_failure_records_dispatch_without_claiming_http_response(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: Final = ChatAttempts("call")

    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private diagnostic", request=request)

    async with _client(monkeypatch, httpx.MockTransport(fail), 0) as client:
        with observe_chat_attempts(attempts), pytest.raises(APIConnectionError):
            await _chat(client, "call", False)
    assert tuple(event.http_status for event in attempts.events.values()) == (None,)
    assert "private" not in repr(attempts)


@pytest.mark.asyncio
async def test_cached_client_does_not_mix_parallel_calls_or_capture_unmanaged_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = ChatAttempts("first")
    second: Final = ChatAttempts("second")

    async def respond(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return httpx.Response(200, json={"model": "demo", "choices": []})

    async with _client(monkeypatch, httpx.MockTransport(respond), 0) as client:
        with observe_chat_attempts(first):
            task: Final = asyncio.create_task(_chat(client, "first", False))
            await _chat(client, "unrelated", False)
        with observe_chat_attempts(second):
            await _chat(client, "second", False)
        await task
        await _chat(client, "second", False)
    assert tuple(event.http_status for event in first.events.values()) == (200,)
    assert tuple(event.http_status for event in second.events.values()) == (200,)
    assert first.events.keys().isdisjoint(second.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_router_retry_stays_on_the_same_chat_when_sdk_retries_are_disabled(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    from litellm import Router

    attempts: Final = ChatAttempts("retry-call")
    statuses: Final = iter((504, 200))

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        if next(statuses) == 504:
            return httpx.Response(504, headers={"retry-after-ms": "1"}, json={"message": "retry"})
        if stream:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"id":"reply","model":"demo","choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                    b'data: {"id":"reply","model":"demo","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(
            200, json={"model": "demo", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
        )

    transport: Final = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda self, url: transport)
    router: Final = Router(
        model_list=[
            {
                "model_name": "demo",
                "litellm_params": {
                    "model": "openai/demo",
                    "api_base": "https://model.example.invalid/v1",
                    "api_key": "<API_KEY>",
                    "max_retries": 0,
                },
            }
        ],
        num_retries=1,
    )
    with observe_chat_attempts(attempts):
        response: Final = await router.acompletion(
            model="demo",
            messages=[{"role": "user", "content": "test"}],
            stream=stream,
            litellm_call_id="retry-call",
            disable_fallbacks=True,
        )
        if stream:
            assert "".join([chunk.choices[0].delta.content or "" async for chunk in response]) == "ok"
        else:
            assert response.choices[0].message.content == "ok"
    assert tuple(event.http_status for event in attempts.events.values()) == (504, 200)
