"""Keep managed chat retries and an optional backup within one admission and one deadline."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal

import httpx
import openai
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import is_guardrail_intervention
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    add_fallback_headers_to_response,
    add_retry_headers_to_response,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.litellm_core_utils.total_deadline import current_total_deadline, within_deadline
from litellm.llms.openai.chat_attempts import ChatAttempts
from litellm.main import supports_chat_attempt_audit
from litellm.proxy.route_llm_request import route_request
from litellm.router_api import RoutingContext
from litellm.router_rust.core import retry_after_seconds
from litellm.types.router import RouterRateLimitError

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.router import Router

_DISALLOWED: Final = frozenset(
    ("api_key", "api_base", "user_config", "specific_deployment", "client", "custom_llm_provider")
)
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


def _audited_transport(params: Mapping[str, object]) -> bool:
    # Use the metadata resolver so inspecting a ChatGPT deployment never starts OAuth.
    model: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    base: Final = params.get("api_base")
    if not isinstance(model, str) or not model:
        return False
    if provider is not None and not isinstance(provider, str):
        return False
    try:
        target, resolved = resolve_model_and_provider_for_metadata(
            model, custom_llm_provider=provider, api_base=base if isinstance(base, str) else None
        )
        return supports_chat_attempt_audit(target, resolved, text_completion=params.get("text_completion") is True)
    except Exception:  # noqa: BLE001  # Unknown transports cannot guarantee a durable pre-send audit.
        return False


def _check_deployments(
    router: Router | None, step: _Step, data: Mapping[str, object], headers: Mapping[str, str]
) -> Router:
    if router is None:
        raise HTTPException(403, "managed_transport_unsupported", headers=headers)
    deployments: Final = router.registry().deployments(model_name=step.model, team_id=get_request_team_id(data)) or ()
    params: Final = tuple(as_str_mapping(dep["litellm_params"]) or {} for dep in deployments)
    if not params or not all(_audited_transport(p) for p in params):
        raise HTTPException(403, "managed_transport_unsupported", headers=headers)
    # Only the primary group went through pre_call. A guardrail name in client metadata
    # is not evidence that a backup's required hook ran on the admitted payload.
    if step.kind == "fallback" and any(p.get("guardrails") for p in params):
        raise HTTPException(403, "managed_backup_guardrails_required", headers=headers)
    return router


def _policy_requirements(data: Mapping[str, object], auth: UserAPIKeyAuth) -> frozenset[tuple[str, str]]:
    # Resolve against the server's policy registry, never against client-supplied
    # applied_policies. Matching names alone miss model conditions on inherited rules.
    from litellm.proxy.litellm_pre_call_utils import policy_match_context
    from litellm.proxy.policy_engine.policy_matcher import PolicyMatcher
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.proxy.policy_engine.policy_resolver import PolicyResolver

    registry: Final = get_policy_registry()
    metadata: Final = as_str_mapping(auth.model_dump(include={"metadata", "team_metadata", "project_metadata"})) or {}
    scopes: Final = (as_object_list((as_str_mapping(m) or {}).get("policies")) or () for m in metadata.values())
    configured: Final = tuple(name for name in chain.from_iterable(scopes) if isinstance(name, str))
    if not configured and not registry.is_initialized():
        return frozenset()
    context: Final = policy_match_context(data, "metadata", auth)
    attached: Final = PolicyMatcher.get_matching_policies(context)
    names: Final = [*attached, *configured]
    if not registry.is_initialized() or not set(names).issubset(registry.get_all_policies()):
        raise ValueError("unresolved_managed_policy")
    guardrails: Final = PolicyResolver.resolve_guardrails_for_context(context, policy_names=names)
    pipelines: Final = PolicyResolver.resolve_pipelines_for_context(context, policy_names=attached)
    return frozenset(
        [("attachment", name) for name in attached]
        + [("guardrail", name) for name in guardrails]
        + [("pipeline", name) for name, _ in pipelines]
    )


async def _check_backup_policy(
    router: Router, model: str, data: Mapping[str, object], auth: UserAPIKeyAuth, headers: Mapping[str, str]
) -> None:
    # Match the router's fallback checks, using server-authenticated identity only.
    # Keep the enriched metadata local to these checks, out of the provider payload.
    try:
        required: Final = _policy_requirements({**data, "model": model}, auth)
        additional: Final = required.difference(_policy_requirements(data, auth))
    except Exception:  # noqa: BLE001  # An unresolved backup policy cannot authorize reusing the primary payload.
        raise HTTPException(403, "managed_backup_guardrails_required", headers=headers) from None
    if additional:
        raise HTTPException(403, "managed_backup_guardrails_required", headers=headers)
    ctx: Final = RoutingContext(router)
    request: Final = {
        **data,
        "metadata": {**(as_str_mapping(data.get("metadata")) or {}), "user_api_key_auth": auth},
    }
    try:
        allowed: Final = await ctx.fallback_access_allowed(
            model=model, request_kwargs=request
        ) and await ctx.fallback_budget_allowed(model=model, request_kwargs=request)
    except Exception:  # noqa: BLE001  # Do not expose callback errors or allow an unchecked fallback.
        raise HTTPException(403, "managed_fallback_not_allowed", headers=headers) from None
    if not allowed:
        raise HTTPException(403, "managed_fallback_not_allowed", headers=headers)
    try:
        capacity: Final = await ctx.fallback_rate_limit_allowed(model=model, request_kwargs=request)
    except Exception:  # noqa: BLE001  # A failed limiter must not grant capacity.
        raise HTTPException(429, "managed_backup_rate_limited", headers=headers) from None
    if not capacity:
        raise HTTPException(429, "managed_backup_rate_limited", headers=headers)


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
        router: Final = _check_deployments(llm_router, step, data, headers)
        if index:
            await authorize(step.model)
        if step.kind == "fallback":
            await _check_backup_policy(router, step.model, data, user_api_key_dict, headers)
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
                from .gateway_runtime import DispatchAudit

                if isinstance(attempts.persist, DispatchAudit) and attempts.persist.denied.is_set():
                    raise HTTPException(403, "managed_policy_changed", headers=headers) from None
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
