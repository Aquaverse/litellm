"""Keep managed chat retries and an optional backup within one admission and one deadline."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import httpx
import openai
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import is_guardrail_intervention
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    add_fallback_headers_to_response,
    add_retry_headers_to_response,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.litellm_core_utils.total_deadline import current_total_deadline, within_deadline
from litellm.llms.openai.chat_attempts import ChatAttempts
from litellm.proxy.route_llm_request import route_request
from litellm.router_rust.core import retry_after_seconds
from litellm.types.router import RouterRateLimitError

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.router import Router

_DISALLOWED: Final = frozenset(("api_key", "api_base", "user_config", "specific_deployment", "client"))
_ROUTER_OVERRIDES: Final = frozenset(
    (
        "router_settings_override",
        "fallbacks",
        "content_policy_fallbacks",
        "context_window_fallbacks",
        "context_window_fallback_dict",
        "model_group_retry_policy",
    )
)
_MAX_SECONDS: Final = 120.0


@dataclass(frozen=True, slots=True)
class _Step:
    model: str
    kind: Literal["primary", "retry", "fallback"]


def _budget(seconds: object) -> float:
    return (
        seconds
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and 0 < seconds < _MAX_SECONDS
        else _MAX_SECONDS
    )


def _admitted_model(data: Mapping[str, object], attempts: ChatAttempts) -> str:
    primary: Final = data.get("model")
    headers: Final = {"X-Request-ID": attempts.call_id}
    if not isinstance(primary, str) or not primary or "," in primary:
        raise HTTPException(403, "managed_routing_mismatch", headers=headers)
    logger: Final = data.get("litellm_logging_obj")
    if not _DISALLOWED.isdisjoint(data) or attempts.model_group not in (None, primary):
        raise HTTPException(403, "managed_routing_mismatch", headers=headers)
    if data.get("litellm_call_id", attempts.call_id) != attempts.call_id or (
        logger is not None and getattr(logger, "litellm_call_id", None) != attempts.call_id
    ):
        raise HTTPException(403, "managed_routing_mismatch", headers=headers)
    return primary


def _transport_failure(error: BaseException, depth: int = 0) -> str | None:
    # The OpenAI adapter can wrap a transport failure as an internal error with no HTTP response.
    if isinstance(error, (openai.APITimeoutError, httpx.TimeoutException, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(error, (openai.APIConnectionError, httpx.NetworkError)):
        return "connection"
    cause: Final = error.__cause__ or error.__context__
    return _transport_failure(cause, depth + 1) if cause and depth < 6 else None


def _retry_reason(error: Exception, attempts: ChatAttempts, index: int, previous: str | None) -> str | None:
    if isinstance(error, RouterRateLimitError) and error.all_deployments_in_cooldown:
        return previous if len(attempts.events) == index else None
    if len(attempts.events) != index + 1 or is_guardrail_intervention(error):
        return None
    event: Final = next(reversed(attempts.events.values()))
    if event.http_status is not None:
        return f"http_{event.http_status}" if event.http_status in (429, 502, 503, 504) else None
    return _transport_failure(error)


def _can_switch(router: Router | None, model: str, data: Mapping[str, object]) -> bool:
    if router is None or not model or any(c in model for c in "*\r\n,"):
        return False
    registry: Final = router.registry()
    team: Final = get_request_team_id(data)
    return (
        model in registry.names(kind="group_set")
        and registry.resolve(model, kind="alias") in (None, model)
        and (team is None or registry.resolve(model, kind="team_model", team_id=team) in (None, model))
    )


def _payload(data: Mapping[str, object], step: _Step, call_id: str) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(data.get("metadata"))
    return {
        **{key: value for key, value in data.items() if key not in _ROUTER_OVERRIDES},
        "model": step.model,
        "messages": deepcopy(data.get("messages")),
        **({"tools": deepcopy(data["tools"])} if "tools" in data else {}),
        **({"metadata": dict(metadata)} if metadata is not None else {}),
        **({"caching": False} if step.kind == "fallback" else {}),
        "litellm_call_id": call_id,
        "disable_fallbacks": True,
        "num_retries": 0,
        "max_retries": 0,
    }


async def route_managed(
    *,
    data: Mapping[str, object],
    llm_router: Router | None,
    user_model: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    attempts: ChatAttempts,
    fallback_model: str | None,
    authorize: Callable[[str], Awaitable[None]],
) -> object:
    primary: Final = _admitted_model(data, attempts)
    headers: Final = {"X-Request-ID": attempts.call_id}
    settings: Final[Mapping[str, object]] = llm_router.settings().as_dict() if llm_router else {}
    retry: Final = settings.get("num_retries") != 0 and data.get("num_retries") != 0
    steps: Final = (
        _Step(primary, "primary"),
        *((_Step(primary, "retry"),) if retry else ()),
        *((_Step(fallback_model, "fallback"),) if fallback_model and fallback_model != primary else ()),
    )
    outer: Final = current_total_deadline()
    remaining: Final = outer.remaining() if outer else None
    clock: Final = asyncio.get_running_loop().time
    deadline: Final = clock() + min(
        _budget(data.get("timeout")),
        _budget(data.get("request_timeout")),
        _budget(settings.get("timeout")),
        remaining if remaining is not None else _MAX_SECONDS,
    )

    async def send(index: int, reason: str | None) -> object:
        step: Final = steps[index]
        if step.kind == "fallback" and not _can_switch(llm_router, step.model, data):
            raise HTTPException(403, "managed_fallback_not_allowed", headers=headers)
        if index:
            await authorize(step.model)
        if clock() >= deadline:
            raise asyncio.TimeoutError
        try:
            with attempts.route(step.model, step.kind, reason):
                call: Final = await route_request(
                    data=dict(_payload(data, step, attempts.call_id)),
                    llm_router=llm_router,
                    user_model=user_model,
                    route_type="acompletion",
                    user_api_key_dict=user_api_key_dict,
                )
                response: Final = await call
        except Exception as error:
            if attempts.origin_mismatch.is_set():
                raise HTTPException(403, "managed_backup_recipient_mismatch", headers=headers) from None
            if attempts.blocked.is_set():
                raise HTTPException(503, "managed_audit_unavailable", headers=headers) from None
            next_reason: Final = _retry_reason(error, attempts, index, reason)
            if next_reason is None or index + 1 >= len(steps):
                raise
            delay: Final = max(0.2, retry_after_seconds(error) or 0.0) if steps[index + 1].kind == "retry" else 0.0
            if clock() + delay >= deadline:
                raise
        else:
            return add_fallback_headers_to_response(
                add_retry_headers_to_response(response, sum(e.kind == "retry" for e in attempts.events.values())),
                int(step.kind == "fallback"),
            )
        if delay:
            await asyncio.sleep(delay)
        return await send(index + 1, next_reason)

    try:
        return await within_deadline(deadline, send(0, None))
    except asyncio.TimeoutError:
        raise HTTPException(504, "managed_routing_timeout", headers=headers) from None
