"""Observe managed async chat dispatches without retaining HTTP messages."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Final
from uuid import uuid4

import httpx


@dataclass(frozen=True, slots=True)
class ChatAttempt:
    attempt_id: str
    started_at: str
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class ChatAttempts:
    call_id: str
    events: dict[str, ChatAttempt] = field(default_factory=dict[str, ChatAttempt])  # mutable-ok: one managed task tree


_ROUTED: Final = ContextVar[ChatAttempts | None]("routed_chat_attempts", default=None)
_POST: Final = ContextVar[ChatAttempts | None]("active_chat_post", default=None)
_EXTENSION: Final = "litellm_chat_attempt_id"


@contextmanager
def observe_chat_attempts(attempts: ChatAttempts | None) -> Generator[None, None, None]:
    token: Final = _ROUTED.set(attempts)
    try:
        yield
    finally:
        _ROUTED.reset(token)


@contextmanager
def chat_post(call_id: str | None) -> Generator[None, None, None]:
    routed: Final = _ROUTED.get()
    token: Final = _POST.set(routed if routed and routed.call_id == call_id else None)
    try:
        yield
    finally:
        _POST.reset(token)


async def _dispatch(request: httpx.Request) -> None:
    # HTTPX invokes this for each SDK retry, just before transport dispatch. It does not prove receipt.
    attempts: Final = _POST.get()
    if attempts and request.method == "POST":
        event: Final = ChatAttempt(str(uuid4()), datetime.now(timezone.utc).isoformat())
        request.extensions[_EXTENSION] = event.attempt_id  # rebind-ok: HTTPX pairs hooks via local extensions
        attempts.events[event.attempt_id] = event


async def _headers(response: httpx.Response) -> None:
    attempts: Final = _POST.get()
    if attempts:
        key: Final[object] = response.request.extensions.get(_EXTENSION)
        if isinstance(key, str) and key in attempts.events:
            attempts.events[key] = replace(attempts.events[key], http_status=response.status_code)


def chat_attempt_hooks() -> Mapping[str, list[Callable[..., object]]]:  # mutable-ok: httpx takes hook lists
    return {"request": [_dispatch], "response": [_headers]}
