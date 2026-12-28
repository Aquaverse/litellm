"""Codex account usage snapshots and the corresponding response headers."""

import asyncio
from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.llms.chatgpt.authenticator import get_cached_authenticator
from litellm.llms.chatgpt.common_utils import get_chatgpt_default_headers
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client

_USAGE_URL: Final = "https://chatgpt.com/backend-api/wham/usage"


class Window(BaseModel):
    model_config = ConfigDict(frozen=True)

    used_percent: float = Field(ge=0, allow_inf_nan=False)
    limit_window_seconds: int = Field(gt=0)
    reset_at: int | None = Field(default=None, gt=0)


class Limits(BaseModel):
    model_config = ConfigDict(frozen=True)

    primary_window: Window | None = None
    secondary_window: Window | None = None
    allowed: bool = True
    limit_reached: bool = False

    @property
    def windows(self) -> tuple[Window, ...]:
        return tuple(w for w in (self.primary_window, self.secondary_window) if w is not None)

    @property
    def remaining(self) -> float:
        if not self.allowed or self.limit_reached:
            return 0
        return max(0, min((100 - w.used_percent for w in self.windows), default=0))

    def next_check(self, now: int) -> int:
        resets: Final = tuple(w.reset_at for w in self.windows if w.reset_at is not None and w.reset_at > now)
        if not self.remaining:
            blocked: Final = tuple(
                w.reset_at for w in self.windows if w.used_percent >= 100 and w.reset_at and w.reset_at > now
            )
            return min(now + 300, max(blocked, default=now + 30))
        return min(now + 60, min(resets, default=now + 60))

    def with_headers(self, headers: Mapping[str, object], now: int) -> "Limits":
        updates: Final = tuple(
            w for name in ("primary", "secondary") if (w := _header_window(headers, name, now)) is not None
        )
        if not updates:
            return self
        # Concurrent responses can arrive out of order. Only a usage read may clear a paused window.
        merged: Final = tuple(_merge_window(w, updates) for w in self.windows) + tuple(
            w for w in updates if all(w.limit_window_seconds != old.limit_window_seconds for old in self.windows)
        )
        return Limits(
            primary_window=merged[0],
            secondary_window=merged[1] if len(merged) > 1 else None,
            allowed=self.allowed,
            limit_reached=self.limit_reached,
        )


def _merge_window(current: Window, updates: tuple[Window, ...]) -> Window:
    if current.used_percent >= 100:
        return current
    return next(
        (
            w
            for w in updates
            if w.limit_window_seconds == current.limit_window_seconds
            and (w.used_percent >= 100 or current.reset_at is None or w.reset_at == current.reset_at)
            and w.used_percent >= current.used_percent
        ),
        current,
    )


def _header_window(headers: Mapping[str, object], name: str, now: int) -> Window | None:
    prefix: Final = f"x-codex-{name}-"
    minutes: Final = headers.get(prefix + "window-minutes")
    if not isinstance(minutes, str | int):
        return None
    try:
        window: Final = Window.model_validate(
            {
                "used_percent": headers.get(prefix + "used-percent"),
                "limit_window_seconds": int(minutes) * 60,
                "reset_at": headers.get(prefix + "reset-at"),
            }
        )
    except (ValidationError, ValueError):
        return None
    if window.reset_at is None:
        return window if window.used_percent >= 100 else None
    return window if window.reset_at > now else None


def response_headers(result: object) -> Mapping[str, object]:
    # The streaming Chat Completions bridge holds the original Responses iterator here.
    bridge: Final[object] = getattr(result, "completion_stream", None)
    source: Final[object] = getattr(bridge, "streaming_response", result)
    response: Final[object] = getattr(source, "response", None)
    if isinstance(response, httpx.Response):
        return response.headers
    hidden: Final = get_hidden_params(source) or {}
    raw: Final = as_str_mapping(hidden.get("headers"))
    if raw:
        return raw
    processed: Final = as_str_mapping(hidden.get("additional_headers")) or {}
    return {key.removeprefix("llm_provider-"): value for key, value in processed.items()}


class _Usage(BaseModel):
    model_config = ConfigDict(frozen=True)
    rate_limit: Limits


def _usage_headers(auth_file: str) -> Mapping[str, str]:
    auth: Final = get_cached_authenticator(auth_file)
    token: Final = auth.get_access_token()
    return {**get_chatgpt_default_headers(token, auth.read_account_id(token)), "accept": "application/json"}


async def fetch_limits(auth_file: str) -> Limits | None:
    headers: Final = await asyncio.to_thread(_usage_headers, auth_file)
    return await fetch_usage(headers)


async def fetch_usage(headers: Mapping[str, str]) -> Limits | None:
    response: Final = await get_async_httpx_client("chatgpt").get(
        _USAGE_URL, headers=headers, follow_redirects=False, timeout=4.0, max_response_bytes=262144
    )
    if response.status_code in (401, 403):
        response.raise_for_status()
    if response.status_code != 200:
        return None
    limits: Final = _Usage.model_validate_json(response.content).rate_limit
    return limits if limits.windows else None
