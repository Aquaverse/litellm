"""Audit managed chat dispatches without retaining HTTP messages."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from uuid import uuid4

import httpx

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_Hooks: TypeAlias = Mapping[str, list[Callable[..., object]]]
_Kind: TypeAlias = Literal["primary", "retry", "fallback"]
_REASONS: Final = frozenset(("http_429", "http_502", "http_503", "http_504", "timeout", "connection"))


@dataclass(frozen=True, slots=True)
class ChatAttempt:
    attempt_id: str
    started_at: str
    http_status: int | None = None
    state: Literal["reserved", "dispatched", "headers"] | None = None
    kind: _Kind | None = None
    reason: str | None = None
    model_group: str | None = None
    model: str | None = None
    provider: str | None = None
    deployment_id: str | None = None
    policy_version: int | None = None
    origin_sha256: str | None = None
    provider_request_id_sha256: str | None = None
    provider_response_id_sha256: str | None = None
    upstream_gateway_call_id_sha256: str | None = None
    stream: bool | None = None
    stream_completed: bool | None = None


@dataclass(frozen=True, slots=True)
class ChatAttempts:
    call_id: str
    events: dict[str, ChatAttempt] = field(default_factory=dict[str, ChatAttempt])  # mutable-ok: one managed task tree
    persist: Callable[[tuple[ChatAttempt, ...]], Awaitable[None]] | None = field(default=None, repr=False)
    model_group: str | None = None
    policy_version: int | None = None
    max_attempts: int | None = None
    blocked: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    origin_mismatch: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @contextmanager
    def route(self, model: str, kind: _Kind, reason: str | None = None) -> Generator[None, None, None]:
        token: Final = _ROUTE.set(_Route(self, model, kind, reason if reason in _REASONS else None))
        try:
            yield
        finally:
            _ROUTE.reset(token)

    async def reserve(self, event: ChatAttempt, route: _Route | None) -> None:
        async with self._lock:
            primary: Final = next(iter(self.events.values()), None)
            if self.persist is not None and primary is not None and event.origin_sha256 != primary.origin_sha256:
                self.origin_mismatch.set()
                self.blocked.set()
                raise RuntimeError("managed_recipient_mismatch")
            exhausted: Final = self.max_attempts is not None and len(self.events) >= self.max_attempts
            reused: Final = route is not None and route.started.is_set()
            if self.blocked.is_set() or exhausted or reused:
                self.blocked.set()
                raise RuntimeError("managed_dispatch_not_allowed")
            if route:
                route.started.set()
            if self.persist is not None:
                try:
                    await self.persist((*self.events.values(), event))
                except asyncio.CancelledError:
                    self.blocked.set()
                    raise
                except Exception:  # noqa: BLE001  # Never expose a storage failure through an SDK exception.
                    self.blocked.set()
                    raise RuntimeError("managed_dispatch_audit_unavailable") from None
            self.events[event.attempt_id] = replace(event, state="dispatched")

    async def finish_stream(self, completed: bool) -> None:
        async with self._lock:
            event: Final = next(reversed(self.events.values()), None)
            if event is None or not event.stream or event.http_status != 200:
                return
            if event.stream_completed is not None:
                return
            self.events[event.attempt_id] = replace(event, stream_completed=completed)
            if self.persist is not None:
                await self.persist(tuple(self.events.values()))


@dataclass(frozen=True, slots=True)
class _Route:
    owner: ChatAttempts
    model: str
    kind: _Kind
    reason: str | None
    started: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True, slots=True)
class _Post:
    owner: ChatAttempts
    provider: str | None
    model: str | None
    deployment_id: str | None
    stream: bool


_ROUTED: Final = ContextVar[ChatAttempts | None]("routed_chat_attempts", default=None)
_ROUTE: Final = ContextVar[_Route | None]("managed_chat_route", default=None)
_POST: Final = ContextVar[_Post | None]("active_chat_post", default=None)
_EXTENSION: Final = "litellm_chat_attempt_id"


@contextmanager
def observe_chat_attempts(attempts: ChatAttempts | None) -> Generator[None, None, None]:
    token: Final = _ROUTED.set(attempts)
    try:
        yield
    finally:
        _ROUTED.reset(token)


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[\w./:-]{1,200}", value) else None


def managed_chat_post() -> bool:
    post: Final = _POST.get()
    return post is not None and post.owner.persist is not None


def _observable(client: object) -> bool:
    return (
        isinstance(client, httpx.AsyncClient)
        and _dispatch in client.event_hooks.get("request", ())
        and _headers in client.event_hooks.get("response", ())
    )


@contextmanager
def chat_post(
    log: Logging, client: object, model: object, stream: bool, provider: str | None = None
) -> Generator[None, None, None]:
    owner: Final = _ROUTED.get()
    if owner is None:
        yield
        return
    matched: Final = owner.call_id == log.litellm_call_id
    if owner.persist is not None and (not matched or not _observable(client)):
        owner.blocked.set()
        raise RuntimeError("managed_dispatch_unobservable")
    token: Final = _POST.set(
        _Post(
            owner,
            _identifier(provider or getattr(log, "custom_llm_provider", None)),
            _identifier(model),
            _identifier(log.get_router_model_id()),
            stream,
        )
        if matched
        else None
    )
    try:
        yield
    finally:
        _POST.reset(token)


async def _dispatch(request: httpx.Request) -> None:
    post: Final = _POST.get()
    if post is None:
        return
    owner: Final = post.owner
    if request.method != "POST":
        if owner.persist is not None:
            owner.blocked.set()
            raise RuntimeError("managed_redirect_not_allowed")
        return
    current: Final = _ROUTE.get()
    route: Final = current if current and current.owner is owner else None
    origin: Final = (request.url.scheme, request.url.host, str(request.url.port or ""))
    event: Final = ChatAttempt(
        str(uuid4()),
        datetime.now(timezone.utc).isoformat(),
        state="reserved",
        kind=route.kind if route else None,
        reason=route.reason if route else None,
        model_group=_identifier(route.model if route else owner.model_group),
        model=post.model,
        provider=post.provider,
        deployment_id=post.deployment_id,
        policy_version=owner.policy_version,
        origin_sha256=hashlib.sha256("|".join(origin).encode()).hexdigest(),
        stream=post.stream,
    )
    await owner.reserve(event, route)
    request.extensions[_EXTENSION] = event.attempt_id  # rebind-ok: HTTPX pairs hooks via local extensions


def _receipt(values: Sequence[str]) -> str | None:
    identifier: Final = _identifier(values[0]) if len(values) == 1 else None
    return hashlib.sha256(identifier.encode()).hexdigest() if identifier else None


async def _headers(response: httpx.Response) -> None:
    post: Final = _POST.get()
    if post is None:
        return
    key: Final[object] = response.request.extensions.get(_EXTENSION)
    events: Final = post.owner.events
    if isinstance(key, str) and key in events:
        events[key] = replace(
            events[key],
            http_status=response.status_code,
            state="headers",
            provider_request_id_sha256=_receipt(response.headers.get_list("x-request-id")),
            upstream_gateway_call_id_sha256=_receipt(response.headers.get_list("x-litellm-call-id")),
        )


@dataclass(frozen=True, slots=True)
class ResponseReceipt:
    events: dict[str, ChatAttempt]  # mutable-ok: the stream outlives its routing context
    attempt_id: str
    _rejected: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)

    def observe_event(self, frame: Mapping[str, object]) -> None:
        from litellm.litellm_core_utils.core_helpers import as_str_mapping

        if frame.get("type") in (
            "response.created",
            "response.queued",
            "response.in_progress",
            "response.completed",
            "response.incomplete",
            "response.failed",
            "response.cancelled",
        ):
            self.observe_id((as_str_mapping(frame.get("response")) or {}).get("id"))

    def observe_id(self, value: object) -> None:
        if self._rejected.is_set():
            return
        event: Final = self.events[self.attempt_id]
        digest: Final = (
            hashlib.sha256(value.encode()).hexdigest()
            if isinstance(value, str) and re.fullmatch(r"resp_[a-zA-Z0-9_-]{1,195}", value)
            else None
        )
        if digest is None or event.provider_response_id_sha256 not in (None, digest):
            self._rejected.set()
            self.events[self.attempt_id] = replace(event, provider_response_id_sha256=None)
        elif event.provider_response_id_sha256 is None:
            self.events[self.attempt_id] = replace(event, provider_response_id_sha256=digest)


def bind_response_receipt(response: httpx.Response) -> ResponseReceipt | None:
    owner: Final = _ROUTED.get()
    if owner is None:
        return None
    try:
        key: Final[object] = response.request.extensions.get(_EXTENSION)
    except RuntimeError:
        return None
    if not isinstance(key, str) or key not in owner.events:
        return None
    if owner.events[key].provider not in ("openai", "chatgpt"):
        return None
    return ResponseReceipt(owner.events, key)


def buffered_stream_result(response: httpx.Response, status: str | None) -> None:
    owner: Final = _ROUTED.get()
    if owner is None or status not in ("completed", "incomplete", "failed", "cancelled"):
        return
    key: Final[object] = response.request.extensions.get(_EXTENSION)
    if isinstance(key, str) and key in owner.events:
        owner.events[key] = replace(owner.events[key], stream_completed=status == "completed")


def chat_attempt_hooks(hooks: _Hooks | None = None) -> _Hooks:
    existing: Final = hooks or {}
    return {
        **existing,
        "request": [*(h for h in existing.get("request", ()) if h is not _dispatch), _dispatch],
        "response": [_headers, *(h for h in existing.get("response", ()) if h is not _headers)],
    }
