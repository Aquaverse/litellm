"""Managed retries use the admitted payload, even with independent router and SDK defaults."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Final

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

if TYPE_CHECKING:
    from litellm.router_api import RoutingContext
    from litellm.types.router import FallbackAccessCheck, FallbackBudgetCheck, FallbackRateLimitCheck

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
        attempts: ChatAttempts | None = None,
        backup_origin: str = "https://model.example.invalid/v1",
        backup_guardrail: bool = False,
        primary_provider: str = "openai",
        access_check: FallbackAccessCheck | None = None,
        budget_check: FallbackBudgetCheck | None = None,
        rate_limit_check: FallbackRateLimitCheck | None = None,
    ) -> None:
        self.attempts: Final = attempts or ChatAttempts(
            "managed", model_group="first", persist=_persist, max_attempts=3
        )
        self.auth: Final = UserAPIKeyAuth(user_id="server")
        self.checked: Final[list[str]] = []  # mutable-ok: observe each authorization at the transport boundary
        self.received: Final[list[str]] = []  # mutable-ok: capture requests independently of the audit
        self.statuses: Final = iter(statuses)
        self.delay: Final = delay
        self.cooldown: Final = cooldown
        transport: Final = httpx.MockTransport(self.receive)
        monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda self, url: transport)
        guarded: Final = (("second", True),) if backup_guardrail else ()
        groups: Final = (("first", False), ("second", False), ("other", False), *guarded)
        self.router: Final = Router(
            model_list=[
                {
                    "model_name": model,
                    "model_info": {"id": f"deployment-{index}"},
                    "litellm_params": {
                        "model": f"{primary_provider if model == 'first' else 'openai'}/{model}",
                        "api_base": backup_origin if model == "second" else "https://model.example.invalid/v1",
                        "api_key": "<API_KEY>",
                        "max_retries": 3,
                        **({"guardrails": ["additional-policy"]} if needs_policy else {}),
                    },
                }
                for index, (model, needs_policy) in enumerate(groups)
            ],
            num_retries=retries,
            disable_cooldowns=not cooldown,
            fallback_access_check=access_check,
            fallback_budget_check=budget_check,
            fallback_rate_limit_check=rate_limit_check,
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
                user_api_key_dict=self.auth,
                attempts=self.attempts,
                fallback_model=fallback,
                authorize=check,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [True, False])
@pytest.mark.parametrize(("status", "reason"), [(403, "managed_policy_changed"), (503, "managed_audit_unavailable")])
async def test_managed_dispatch_denial_stops_before_transport_and_preserves_request_id(
    monkeypatch: pytest.MonkeyPatch, retry: bool, status: int, reason: str
) -> None:
    from types import SimpleNamespace

    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Managed
    from litellm.proxy.management_endpoints.askpepio.store import PrismaAskPepioStore

    async def query(sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if "AS authorized" not in sql:
            return ({"call_id": "managed"},)
        if retry and not chat.received:
            return ({"authorized": True, "saved": True},)
        if status == 503:
            raise RuntimeError("audit storage unavailable")
        return ({"authorized": False, "saved": False},)

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=query)))
    managed: Final = Managed("managed", "first", (), {}, store, "bound", None)
    chat: Final = _Chat(monkeypatch, (504, 200) if retry else (200,), attempts=managed.observe("org"))
    with pytest.raises(HTTPException) as failure:
        await chat.send(fallback=None)
    assert failure.value.status_code == status and failure.value.detail == reason
    assert failure.value.headers == {"X-Request-ID": managed.call_id}
    assert chat.received == (["first"] if retry else []) and chat.attempts.blocked.is_set()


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


@pytest.mark.asyncio
async def test_backup_cannot_bypass_a_guardrail_on_one_of_its_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (504, 200), retries=0, backup_guardrail=True)
    with pytest.raises(HTTPException, match="managed_backup_guardrails_required") as rejected:
        await chat.send()
    assert rejected.value.status_code == 403
    assert chat.received == ["first"]
    assert not chat.checked


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["access", "budget", "rate"])
@pytest.mark.parametrize("decision", ["deny", "unavailable", "allow"])
async def test_backup_policy_uses_the_authenticated_caller(
    monkeypatch: pytest.MonkeyPatch, policy: str, decision: str
) -> None:
    checked: Final[list[tuple[str, object]]] = []  # mutable-ok: capture the target and identity seen by the limiter

    async def limit(*, model: str, request_kwargs: Mapping[str, object], ctx: RoutingContext) -> bool:
        metadata: Final = request_kwargs.get("metadata")
        assert isinstance(metadata, Mapping)
        checked.append((model, metadata.get("user_api_key_auth")))
        if decision == "unavailable":
            raise RuntimeError("limiter offline")
        return decision == "allow"

    chat: Final = _Chat(
        monkeypatch,
        (503, 200),
        retries=0,
        access_check=limit if policy == "access" else None,
        budget_check=limit if policy == "budget" else None,
        rate_limit_check=limit if policy == "rate" else None,
    )
    request: Final = {"metadata": {"user_api_key_auth": {"user_id": "untrusted"}}}
    if decision == "allow":
        assert isinstance(await chat.send(extra=request), ModelResponse)
        assert chat.received == ["first", "second"]
    else:
        detail: Final = "managed_backup_rate_limited" if policy == "rate" else "managed_fallback_not_allowed"
        with pytest.raises(HTTPException, match=detail) as rejected:
            await chat.send(extra=request)
        assert rejected.value.status_code == (429 if policy == "rate" else 403)
        assert chat.received == ["first"]
        assert [event.kind for event in chat.attempts.events.values()] == ["primary"]
    assert chat.checked == ["second"]
    assert checked == [("second", chat.auth)]


@pytest.mark.asyncio
async def test_incompatible_provider_is_rejected_before_the_first_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    chat: Final = _Chat(monkeypatch, (200,), primary_provider="aiohttp_openai")
    with pytest.raises(HTTPException, match="managed_transport_unsupported") as rejected:
        await chat.send()
    assert rejected.value.status_code == 403
    assert not chat.received
    assert not chat.checked
    assert not chat.attempts.events


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["custom_openai", "groq"])
async def test_compatible_primary_transports_must_still_report_the_dispatch(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    chat: Final = _Chat(monkeypatch, (200,), primary_provider=provider)
    assert isinstance(await chat.send(), ModelResponse)
    assert chat.received == ["first"]
    (event,) = chat.attempts.events.values()
    assert event.kind == "primary" and event.http_status == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["backup_only", "conditional_parent", "shared"])
async def test_backup_rechecks_server_policy_attachments_and_inherited_model_conditions(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    from litellm.proxy.policy_engine import attachment_registry, policy_registry

    policies: Final = policy_registry.PolicyRegistry()
    attachments: Final = attachment_registry.AttachmentRegistry()
    policies.load_policies(
        {
            "base": {"condition": {"model": "second"}, "guardrails": {"add": ["extra"]}},
            "shared": {"inherit": "base", "guardrails": {"add": ["common"]}},
            "common": {"guardrails": {"add": ["common"]}},
        }
    )
    if policy == "backup_only":
        attachments.load_attachments([{"policy": "common", "models": ["second"]}])
    else:
        attached: Final = "shared" if policy == "conditional_parent" else "common"
        attachments.load_attachments([{"policy": attached, "scope": "*"}])
    monkeypatch.setattr(policy_registry, "_policy_registry", policies)
    monkeypatch.setattr(attachment_registry, "_attachment_registry", attachments)
    chat: Final = _Chat(monkeypatch, (503, 200), retries=0)
    request: Final = {"metadata": {"applied_policies": ["common", "shared"], "guardrails": ["common", "extra"]}}
    if policy == "shared":
        assert isinstance(await chat.send(extra=request), ModelResponse)
        assert chat.received == ["first", "second"]
    else:
        with pytest.raises(HTTPException, match="managed_backup_guardrails_required") as rejected:
            await chat.send(extra=request)
        assert rejected.value.status_code == 403
        assert chat.received == ["first"]
        assert [event.kind for event in chat.attempts.events.values()] == ["primary"]
