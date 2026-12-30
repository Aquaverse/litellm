"""Managed retries use the admitted payload, even with independent router and SDK defaults."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest
from fastapi import HTTPException
from openai import APIError

from litellm import Router
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.chat_attempts import ChatAttempt, ChatAttempts, observe_chat_attempts
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.askpepio.gateway_routing import route_managed
from litellm.types.utils import ModelResponse

_MESSAGE: Final = {"role": "user", "content": "after masking"}


async def _persist(events: tuple[ChatAttempt, ...]) -> None:
    assert events[-1].state == "reserved"


class _Chat:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        statuses: tuple[int | httpx.TransportError, ...],
        retries: int = 4,
        *,
        delay: int = 0,
        cooldown: bool = False,
        backup_origin: str = "https://model.example.invalid/v1",
    ) -> None:
        self.attempts: Final = ChatAttempts("managed", model_group="first", persist=_persist, max_attempts=3)
        self.checked: Final[list[str]] = []  # mutable-ok: observe each authorization at the transport boundary
        self.received: Final[list[str]] = []  # mutable-ok: capture requests independently of the audit
        self.statuses: Final = iter(statuses)
        self.delay: Final = delay
        self.cooldown: Final = cooldown
        transport: Final = httpx.MockTransport(self.receive)
        monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda self, url: transport)
        self.router: Final = Router(
            model_list=[
                {
                    "model_name": model,
                    "litellm_params": {
                        "model": "openai/" + model,
                        "api_base": backup_origin if model == "second" else "https://model.example.invalid/v1",
                        "api_key": "<API_KEY>",
                        "max_retries": 3,
                    },
                }
                for model in ("first", "second", "other")
            ],
            num_retries=retries,
            disable_cooldowns=not cooldown,
            fallbacks=[{"first": ["other"]}],
            retry_policy={"DefaultRetries": 3},
        )

    def receive(self, request: httpx.Request) -> httpx.Response:
        payload: Final = json.loads(request.content)
        self.received.append(payload["model"])
        assert payload["messages"] == [_MESSAGE]
        assert request.headers.get("x-stainless-retry-count", "0") == "0"
        code: Final = next(self.statuses)
        if isinstance(code, httpx.TransportError):
            raise code
        if code != 200:
            return httpx.Response(code, headers={"retry-after": str(self.delay)}, json={"message": "failed"})
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "id": "reply",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    async def send(
        self, fallback: str | None = "second", *, deny: str | None = None, extra: Mapping[str, object] | None = None
    ) -> object:
        async def check(model: str) -> None:
            self.checked.append(model)
            if self.cooldown and model == "first":
                for deployment in self.router.registry().names(model, kind="ids"):
                    self.router.health().cooldowns.add_deployment_to_cooldown(deployment, ValueError("busy"), 503, 60)
            if model == deny:
                raise HTTPException(403, "revoked")

        with observe_chat_attempts(self.attempts):
            return await route_managed(
                data={"model": "first", "messages": [dict(_MESSAGE)], **(extra or {})},
                llm_router=self.router,
                user_model=None,
                user_api_key_dict=UserAPIKeyAuth(),
                attempts=self.attempts,
                fallback_model=fallback,
                authorize=check,
            )


@pytest.mark.asyncio
async def test_transient_errors_share_one_budget_and_reauthorize_each_send(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (504, 502, 200))
    response: Final = await chat.send(extra={"fallbacks": [{"first": ["other"]}], "max_retries": 8})
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "ok"
    assert chat.checked == ["first", "second"]
    assert chat.received == ["first", "first", "second"]
    assert [(e.kind, e.reason, e.model_group, e.http_status) for e in chat.attempts.events.values()] == [
        ("primary", None, "first", 504),
        ("retry", "http_504", "first", 502),
        ("fallback", "http_502", "second", 200),
    ]


@pytest.mark.asyncio
async def test_exhaustion_never_takes_an_implicit_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (504, 504, 200))
    with pytest.raises(APIError):
        await chat.send(None)
    assert chat.received == ["first", "first"]
    assert chat.checked == ["first"]


@pytest.mark.asyncio
async def test_switch_does_not_override_zero_primary_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (503, 200), retries=0)
    assert isinstance(await chat.send(), ModelResponse)
    assert chat.received == ["first", "second"]
    assert chat.checked == ["second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 422, 500])
async def test_other_errors_end_the_request_without_another_send(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    chat: Final = _Chat(monkeypatch, (status, 200))
    with pytest.raises(APIError):
        await chat.send()
    assert chat.received == ["first"]
    assert not chat.checked


@pytest.mark.asyncio
async def test_retry_after_outside_the_deadline_preserves_the_upstream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (429, 200), delay=300)
    with pytest.raises(APIError) as failure:
        await chat.send(extra={"timeout": 30})
    assert getattr(failure.value, "status_code", None) == 429
    assert chat.received == ["first"]
    assert not chat.checked


@pytest.mark.asyncio
async def test_revoked_backup_stops_before_the_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (504, 200), retries=0)
    with pytest.raises(HTTPException, match="revoked"):
        await chat.send(deny="second")
    assert chat.received == ["first"]
    assert chat.checked == ["second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["*", "missing", "second,other"])
async def test_backup_requires_a_single_registered_group(monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    chat: Final = _Chat(monkeypatch, (504, 200), retries=0)
    with pytest.raises(HTTPException, match="managed_fallback_not_allowed"):
        await chat.send(target)
    assert chat.received == ["first"]
    assert not chat.checked


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"litellm_call_id": "other"}, {"api_base": "https://example.invalid"}])
async def test_request_cannot_replace_admission(monkeypatch: pytest.MonkeyPatch, extra: Mapping[str, object]) -> None:
    chat: Final = _Chat(monkeypatch, (200,))
    with pytest.raises(HTTPException, match="managed_routing_mismatch"):
        await chat.send(extra=extra)
    assert not chat.received


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "reason"),
    [(httpx.ConnectError("offline"), "connection"), (httpx.ReadTimeout("late"), "timeout")],
)
async def test_retry_without_headers_requires_a_transport_failure(
    monkeypatch: pytest.MonkeyPatch, failure: httpx.TransportError, reason: str
) -> None:
    chat: Final = _Chat(monkeypatch, (failure, 200))
    assert isinstance(await chat.send(), ModelResponse)
    assert chat.received == ["first", "first"]
    assert [(e.http_status, e.reason) for e in chat.attempts.events.values()] == [(None, None), (200, reason)]


@pytest.mark.asyncio
async def test_successful_switch_logs_the_serving_model_and_keeps_the_original_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat: Final = _Chat(monkeypatch, (503, 200), retries=0)
    log: Final = Logging(
        model="first",
        messages=[dict(_MESSAGE)],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="managed",
        function_id="chat",
    )
    metadata: Final = {"model_group": "first"}
    response: Final = await chat.send(extra={"litellm_logging_obj": log, "metadata": metadata})
    assert isinstance(response, ModelResponse)
    assert log.litellm_call_id == "managed"
    assert log.litellm_params["metadata"]["model_group"] == "second"
    assert log.model_call_details["model"] == "second"
    assert metadata == {"model_group": "first"}


@pytest.mark.asyncio
async def test_different_actual_recipient_stops_before_data_leaves(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (503, 200), retries=0, backup_origin="https://elsewhere.example.invalid/v1")
    with pytest.raises(HTTPException) as failure:
        await chat.send()
    assert failure.value.status_code == 403 and failure.value.detail == "managed_backup_recipient_mismatch"
    assert chat.received == ["first"]
    assert chat.attempts.blocked.is_set()


@pytest.mark.asyncio
async def test_cooldown_during_retry_preserves_the_confirmed_failure_for_the_backup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat: Final = _Chat(monkeypatch, (503, 200), cooldown=True)
    assert isinstance(await chat.send(), ModelResponse)
    assert chat.checked == ["first", "second"]
    assert chat.received == ["first", "second"]
    assert [(e.kind, e.reason) for e in chat.attempts.events.values()] == [("primary", None), ("fallback", "http_503")]
