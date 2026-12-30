"""OpenAI SDK dispatch evidence belongs to the active managed chat only."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Final
from uuid import UUID

import httpx
import pytest
import respx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from litellm import Router
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.chat_attempts import ChatAttempt, ChatAttempts, observe_chat_attempts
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
            "state": "headers",
            "kind": None,
            "reason": None,
            "model_group": None,
            "model": "demo",
            "provider": None,
            "deployment_id": None,
            "policy_version": None,
            "origin_sha256": hashlib.sha256(b"https|model.example.invalid|").hexdigest(),
            "provider_request_id_sha256": None,
            "provider_response_id_sha256": None,
            "upstream_gateway_call_id_sha256": None,
            "stream": stream,
            "stream_completed": None,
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
@pytest.mark.parametrize("base_handler", [False, True])
async def test_router_retry_stays_on_the_same_chat_when_sdk_retries_are_disabled(
    monkeypatch: pytest.MonkeyPatch, stream: bool, base_handler: bool
) -> None:
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(base_handler))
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
            200,
            json={
                "id": "chatcmpl-private",
                "model": "demo",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            },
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
    assert all(event.provider_response_id_sha256 is None for event in attempts.events.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [False, True])
async def test_transport_waits_for_audit_and_distinguishes_stream_headers_from_completion(
    monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    writes: Final[list[tuple[ChatAttempt, ...]]] = []  # mutable-ok: snapshots at separate durability boundaries

    async def persist(events: tuple[ChatAttempt, ...]) -> None:
        writes.append(events)

    attempts: Final = ChatAttempts("call", persist=persist, model_group="primary", policy_version=7)

    def respond(request: httpx.Request) -> httpx.Response:
        assert len(writes) == 1
        pending: Final = writes[0][0]
        assert pending.state == "reserved" and pending.http_status is None
        assert pending.attempt_id == next(iter(attempts.events))
        assert pending.model_group == "backup" and pending.model == "demo"
        assert pending.kind == "fallback" and pending.reason == "http_504" and pending.policy_version == 7
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-request-id": "private-receipt",
                "x-litellm-call-id": "private-gateway",
                "secret": "private",
            },
            content=b"data: [DONE]\n\n",
        )

    async with _client(monkeypatch, httpx.MockTransport(respond), 0) as client:
        with observe_chat_attempts(attempts), attempts.route("backup", "fallback", "http_504"):
            await _chat(client, "call", True)
    event: Final = next(iter(attempts.events.values()))
    assert event.http_status == 200 and event.state == "headers" and event.stream_completed is None
    await attempts.finish_stream(completed=completed)
    await attempts.finish_stream(completed=not completed)
    assert len(writes) == 2
    final: Final = writes[-1][0]
    assert final.attempt_id == event.attempt_id and final.stream_completed is completed
    assert final.provider_request_id_sha256 == hashlib.sha256(b"private-receipt").hexdigest()
    assert final.upstream_gateway_call_id_sha256 == hashlib.sha256(b"private-gateway").hexdigest()
    assert "private" not in repr(writes) and "secret" not in repr(writes)


@pytest.mark.asyncio
async def test_failed_preflight_write_stops_dispatch_and_internal_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: Final[list[str]] = []  # mutable-ok: count persistence attempts across SDK retries

    async def unavailable(events: tuple[ChatAttempt, ...]) -> None:
        writes.append(events[0].attempt_id)
        raise RuntimeError("private database detail")

    def unexpected(request: httpx.Request) -> httpx.Response:
        pytest.fail("The unaudited request reached the transport")

    attempts: Final = ChatAttempts("call", persist=unavailable)
    async with _client(monkeypatch, httpx.MockTransport(unexpected), 1) as client:
        with observe_chat_attempts(attempts), pytest.raises(APIConnectionError) as error:
            await _chat(client, "call", False)
    assert len(writes) == 1 and attempts.blocked.is_set() and not attempts.events
    assert "private" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("grant_route", [True, False])
async def test_sdk_retry_cannot_reuse_one_route_or_overrun_total_budget(
    monkeypatch: pytest.MonkeyPatch, grant_route: bool
) -> None:
    received: Final[list[str]] = []  # mutable-ok: independent transport observation

    async def persist(events: tuple[ChatAttempt, ...]) -> None:
        assert len(events) == 1

    def respond(request: httpx.Request) -> httpx.Response:
        received.append(request.url.path)
        return httpx.Response(504, headers={"retry-after-ms": "1"}, json={"message": "retry"})

    attempts: Final = ChatAttempts("call", persist=persist, max_attempts=2 if grant_route else 1)
    async with _client(monkeypatch, httpx.MockTransport(respond), 1) as client:
        route: Final = attempts.route("demo", "primary") if grant_route else nullcontext()
        with observe_chat_attempts(attempts), route, pytest.raises(APIConnectionError):
            await _chat(client, "call", False)
    assert received == ["/chat/completions"] and attempts.blocked.is_set()
    assert [event.http_status for event in attempts.events.values()] == [504]


@pytest.fixture
def responses_router(tmp_path: Path) -> Router:
    auth: Final = tmp_path / "account.json"
    auth.write_text(json.dumps({"access_token": "<TOKEN>", "expires_at": 4102444800, "account_id": "slot"}))
    return Router(
        model_list=[
            {
                "model_name": "pool",
                "model_info": {"mode": "responses", "id": "slot"},
                "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": str(auth)},
            }
        ],
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "incomplete"])
async def test_buffered_responses_bridge_audits_the_actual_stream_result(responses_router: Router, status: str) -> None:
    writes: Final[list[ChatAttempt]] = []  # mutable-ok: observe the order of persistence and the provider POST

    async def persist(events: tuple[ChatAttempt, ...]) -> None:
        writes.extend(events)

    def respond(request: httpx.Request) -> httpx.Response:
        assert len(writes) == 1 and writes[0].state == "reserved"
        assert json.loads(request.content)["stream"] is True
        response: Final = {
            "id": "resp_demo",
            "object": "response",
            "created_at": 1780000000,
            "status": status,
            "model": "gpt-6.3-astra",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
        }
        event: Final = {"type": f"response.{status}", "response": response}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n", headers={"content-type": "text/event-stream"})

    attempts: Final = ChatAttempts("call", persist=persist)
    with respx.mock(using="httpx") as http:
        http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=respond)
        with observe_chat_attempts(attempts), attempts.route("pool", "primary"):
            reply: Final = await responses_router.acompletion(
                model="pool", messages=[{"role": "user", "content": "test"}], stream=False, litellm_call_id="call"
            )
    assert reply.choices[0].message.content == "ok"
    (event,) = attempts.events.values()
    assert event.attempt_id == writes[0].attempt_id and event.http_status == 200
    assert event.provider == "chatgpt" and event.deployment_id == "slot"
    assert event.stream is True and event.stream_completed is (status == "completed")
    if status == "completed":
        assert event.provider_response_id_sha256 == hashlib.sha256(b"resp_demo").hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("created", "completed", "verified"),
    [
        ("resp_private", "resp_private", True),
        ("resp_private", "resp_conflict", False),
        ("resp_bad id", "resp_bad id", False),
        ("chatcmpl_other", "chatcmpl_other", False),
        (None, "resp_private", False),
        (None, None, False),
    ],
)
async def test_response_receipt_uses_only_an_unambiguous_provider_id(
    responses_router: Router, stream: bool, created: str | None, completed: str | None, verified: bool
) -> None:
    message: Final = {
        "id": "msg_private",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    base: Final = {"object": "response", "model": "gpt-6.3-astra", "created_at": 1780000000}
    start: Final = {**base, **({"id": created} if created else {}), "status": "in_progress", "output": []}
    end: Final = {**base, **({"id": completed} if completed else {}), "status": "completed", "output": [message]}
    frames: Final = (
        {"type": "response.created", "response": start},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_private",
            "output_index": 0,
            "content_index": 0,
            "delta": "ok",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": end},
    )
    text: Final = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)

    async def persist(events: tuple[ChatAttempt, ...]) -> None:
        assert "resp_" not in repr(events) and "msg_private" not in repr(events)

    attempts: Final = ChatAttempts("call", persist=persist)
    with respx.mock(using="httpx") as http:
        http.post("https://chatgpt.com/backend-api/codex/responses").respond(
            200, text=text, headers={"content-type": "text/event-stream"}
        )
        with observe_chat_attempts(attempts), attempts.route("pool", "primary"):
            call: Final = responses_router.acompletion(
                model="pool", messages=[{"role": "user", "content": "test"}], stream=stream, litellm_call_id="call"
            )
            if completed is None and not stream:
                # The buffered adapter rejects a response missing its required ID during conversion.
                with pytest.raises(APIConnectionError, match="no attribute 'id'"):
                    await call
            else:
                reply: Final = await call
        # The proxy consumes the stream after the route and observation contexts have exited.
        if stream:
            assert [chunk async for chunk in reply]
        elif completed is not None:
            assert reply.choices[0].message.content == "ok"
    (event,) = attempts.events.values()
    assert event.http_status == 200 and event.provider == "chatgpt"
    assert event.provider_request_id_sha256 is None and event.upstream_gateway_call_id_sha256 is None
    assert event.provider_response_id_sha256 == (hashlib.sha256(b"resp_private").hexdigest() if verified else None)
    assert "resp_" not in repr(event) and "msg_private" not in repr(event)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "origin"),
    [
        ("retry", "https://other.example.invalid"),
        ("fallback", "https://model.example.invalid:8443"),
        ("fallback", "http://model.example.invalid"),
    ],
)
async def test_managed_retry_cannot_change_the_actual_origin(
    monkeypatch: pytest.MonkeyPatch, kind: str, origin: str
) -> None:
    received: Final[list[str]] = []  # mutable-ok: observe actual transport destinations

    async def persist(events: tuple[ChatAttempt, ...]) -> None:
        assert len(events) == 1

    def respond(request: httpx.Request) -> httpx.Response:
        received.append(request.url.host)
        return httpx.Response(504, json={"message": "retry"})

    attempts: Final = ChatAttempts("call", persist=persist, max_attempts=2)
    async with _client(monkeypatch, httpx.MockTransport(respond), 0) as client:
        with observe_chat_attempts(attempts), attempts.route("demo", "primary"), pytest.raises(APIStatusError):
            await _chat(client, "call", False)
        route: Final = (
            attempts.route("demo", "retry", "http_504")
            if kind == "retry"
            else attempts.route("backup", "fallback", "http_504")
        )
        with observe_chat_attempts(attempts), route, pytest.raises(APIConnectionError):
            await _chat(client.with_options(base_url=origin), "call", False)
    assert attempts.blocked.is_set() and attempts.origin_mismatch.is_set()
    assert received == ["model.example.invalid"] and len(attempts.events) == 1
