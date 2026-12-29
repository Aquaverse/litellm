"""Bounded per-subscription measurements shared by the gateway's async workers."""

import asyncio
import hashlib
import math
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter
from typing import Final, Literal, NamedTuple, TypeAlias
from weakref import WeakValueDictionary

import anyio
import httpx
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_router_logger
from litellm.exceptions import MidStreamFallbackError, RateLimitError, Timeout, is_stream_ttft_expiry
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.router_utils.pre_call_checks.chatgpt_cache import CacheMeter
from litellm.router_utils.pre_call_checks.chatgpt_store import Store

_HISTORY: Final = 500
_TTL: Final = 86400
_LEASE: Final = 3600
_LOCKS: Final[WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock]] = WeakValueDictionary()
Outcome: TypeAlias = Literal["ok", "limited", "timeout", "server", "other", "cancelled", "cached"]


class _Active(NamedTuple):
    ticket: str
    model: str
    start: int
    level: int


class _Sample(NamedTuple):
    end: int
    model: str
    level: int
    outcome: Outcome
    duration_ms: int


class _State(BaseModel):
    model_config = ConfigDict(frozen=True)
    active: tuple[_Active, ...] = ()
    samples: tuple[_Sample, ...] = ()


class CodexConcurrencyLevel(BaseModel):
    model_config = ConfigDict(frozen=True)
    concurrency: int
    succeeded: int
    limited: int
    timeouts: int
    server_errors: int
    other_errors: int
    cancelled: int
    p95_ms: int | None


class CodexConcurrency(BaseModel):
    model_config = ConfigDict(frozen=True)
    active: int
    peak: int
    models: tuple[str, ...]
    levels: tuple[CodexConcurrencyLevel, ...]


def _level(level: int, samples: Sequence[_Sample]) -> CodexConcurrencyLevel:
    outcomes: Final = tuple(s.outcome for s in samples)
    durations: Final = sorted(s.duration_ms for s in samples if s.outcome == "ok")
    return CodexConcurrencyLevel(
        concurrency=level,
        succeeded=len(durations),
        limited=outcomes.count("limited"),
        timeouts=outcomes.count("timeout"),
        server_errors=outcomes.count("server"),
        other_errors=outcomes.count("other"),
        cancelled=outcomes.count("cancelled"),
        p95_ms=durations[math.ceil(len(durations) * 0.95) - 1] if durations else None,
    )


def _response_outcome(result: object) -> Outcome:
    if (
        getattr(result, "type", None) not in ("response.failed", "error")
        and getattr(result, "status", None) != "failed"
    ):
        return "ok"
    error: Final[object] = getattr(getattr(result, "response", result), "error", None)
    details: Final = as_str_mapping(error)
    nested: Final[object] = details.get("code") if details is not None else getattr(error, "code", None)
    code: Final[object] = nested or getattr(result, "code", None)
    if code in (429, "429", "rate_limit_exceeded", "usage_limit_reached"):
        return "limited"
    if code in (408, 504, "timeout", "request_timeout"):
        return "timeout"
    if code in ("server_error", "internal_server_error") or (isinstance(code, int) and 500 <= code < 600):
        return "server"
    return "other"


def _outcome(result: object) -> Outcome:
    if not isinstance(result, BaseException):
        return _response_outcome(result)
    if isinstance(result, (asyncio.CancelledError, GeneratorExit)):
        return "cancelled"
    error: Final = (result.original_exception or result) if isinstance(result, MidStreamFallbackError) else result
    status: Final[object] = (
        error.response.status_code if isinstance(error, httpx.HTTPStatusError) else getattr(error, "status_code", None)
    )
    if isinstance(error, RateLimitError) or status == 429:
        return "limited"
    if (
        isinstance(error, (Timeout, asyncio.TimeoutError, httpx.TimeoutException))
        or status in (408, 504)
        or is_stream_ttft_expiry(result)
    ):
        return "timeout"
    if isinstance(status, int) and 500 <= status < 600:
        return "server"
    return "other"


def _read(raw: str, now: int) -> _State:
    state: Final = _State.model_validate_json(raw) if raw else _State()
    return _State(
        active=tuple(a for a in state.active if a.start > now - _LEASE),
        samples=tuple(s for s in state.samples if s.end > now - _TTL),
    )


@dataclass(frozen=True, slots=True)
class ConcurrencyMeter:
    store: Store
    clock: Callable[[], float] = time.time

    @staticmethod
    def key(ref: str) -> str:
        return "codex-traffic:v1:" + hashlib.sha256(ref.encode()).hexdigest()

    async def report(self, ref: str, model: str | None = None) -> CodexConcurrency:
        state: Final = _read(await self.store.read(self.key(ref)), int(self.clock()))
        samples: Final = sorted((s for s in state.samples if not model or s.model == model), key=attrgetter("level"))
        return CodexConcurrency(
            active=len(state.active),
            peak=max((a.level for a in (*state.active, *state.samples)), default=0),
            models=tuple(sorted({a.model for a in (*state.active, *state.samples)})),
            levels=tuple(_level(n, tuple(rows)) for n, rows in groupby(samples, key=lambda s: s.level)),
        )

    async def _write(self, key: str, update: Callable[[_State, int], _State | None]) -> bool:
        lock: Final = _LOCKS.setdefault((asyncio.get_running_loop(), key), asyncio.Lock())
        async with lock:
            for attempt in range(16):
                if attempt:
                    await asyncio.sleep(random.uniform(0.001, 0.006))
                raw = await self.store.read(key)
                now = int(self.clock())
                next_state = update(_read(raw, now), now)
                if next_state is None:
                    return False
                if await self.store.replace(key, raw, next_state.model_dump_json(), _TTL):
                    return True
        raise RuntimeError("Concurrent updates to Codex traffic")

    async def record(self, key: str, update: Callable[[_State, int], _State | None]) -> bool:
        try:
            return await asyncio.wait_for(self._write(key, update), timeout=0.5)
        except Exception as exc:  # noqa: BLE001  # measurement failures must never retry a model call
            verbose_router_logger.warning("Codex traffic measurement unavailable (%s)", type(exc).__name__)
            return False

    async def start(self, ref: str, model: str, ticket: str) -> "MeasuredAttempt | None":
        def add(state: _State, now: int) -> _State:
            entry: Final = _Active(ticket, model, now, len(state.active) + 1)
            return _State(active=(*state.active, entry), samples=state.samples)

        key: Final = self.key(ref)
        if await self.record(key, add):
            return MeasuredAttempt((_Measurement(self, key, ticket, time.monotonic()).finish,))
        return None


@dataclass(frozen=True, slots=True)
class MeasuredAttempt:
    callbacks: tuple[Callable[[Outcome], Awaitable[None]], ...]
    cache: CacheMeter | None = None
    ref: str = ""

    def watch_chat_stream(self, response: object) -> bool:
        from litellm.llms.chatgpt.chat.streaming_utils import ChatGPTToolCallNormalizer

        if isinstance(response, ChatGPTToolCallNormalizer):
            response.on_stream_end = self.finish  # rebind-ok: attach cleanup to the live provider stream
            return True
        return False

    async def finish(self, result: object, *, cached: bool = False) -> None:
        outcome: Final[Outcome] = "cached" if cached else _outcome(result)
        for callback in self.callbacks:
            await callback(outcome)
        if self.cache and outcome == "ok":
            await self.cache.record(self.ref, result)


@dataclass(frozen=True, slots=True)
class _Measurement:
    meter: ConcurrencyMeter
    key: str
    ticket: str
    started: float

    async def finish(self, outcome: Outcome) -> None:
        elapsed: Final = max(0, round((time.monotonic() - self.started) * 1000))

        def remove(state: _State, now: int) -> _State | None:
            entry: Final = next((a for a in state.active if a.ticket == self.ticket), None)
            if entry is None:
                return None
            recent: Final = (
                state.samples
                if outcome == "cached"
                else (
                    *state.samples[1 - _HISTORY :],
                    _Sample(now, entry.model, entry.level, outcome, elapsed),
                )
            )
            return _State(active=tuple(a for a in state.active if a.ticket != self.ticket), samples=recent)

        with anyio.CancelScope(shield=True):
            await self.meter.record(self.key, remove)
