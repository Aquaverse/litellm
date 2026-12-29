"""Token-weighted upstream cache reads per managed subscription, in one-minute buckets."""

import asyncio
import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, NamedTuple

import anyio
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.router_utils.pre_call_checks.chatgpt_store import Store

_MINUTES: Final = (5, 60, 1440)


class CacheWindow(BaseModel):
    model_config = ConfigDict(frozen=True)
    minutes: int
    samples: int
    input_tokens: int
    cached_tokens: int


class _Totals(NamedTuple):
    samples: int
    inputs: int
    cached: int


_BUCKETS: Final = TypeAdapter(dict[int, _Totals])
_ZERO: Final = _Totals(0, 0, 0)


def _get(obj: object, name: str) -> object:
    fields: Final = as_str_mapping(obj)
    return fields.get(name) if fields is not None else getattr(obj, name, None)


def cache_sample(result: object) -> tuple[int, int] | None:
    payload: Final = _get(result, "response") or result
    usage: Final = _get(payload, "usage") or _get(_get(payload, "_hidden_params"), "usage")
    for key in ("input_tokens", "prompt_tokens"):
        total = _get(usage, key)
        cached = _get(_get(usage, key + "_details"), "cached_tokens")
        if type(total) is not int or type(cached) is not int:
            continue
        if total > 0 and 0 <= cached <= total:
            return total, cached
    return None


def _read(raw: str, now: int) -> Mapping[int, _Totals]:
    buckets: Final = _BUCKETS.validate_json(raw) if raw else {}
    return {minute: entry for minute, entry in buckets.items() if now - 1440 < minute <= now + 1}


def _window(entries: Mapping[int, _Totals], now: int, minutes: int) -> CacheWindow:
    within: Final = tuple(v for k, v in entries.items() if k > now - minutes)
    return CacheWindow(
        minutes=minutes,
        samples=sum(v.samples for v in within),
        input_tokens=sum(v.inputs for v in within),
        cached_tokens=sum(v.cached for v in within),
    )


@dataclass(frozen=True, slots=True)
class CacheMeter:
    store: Store
    clock: Callable[[], float] = time.time

    @staticmethod
    def key(ref: str) -> str:
        return "codex-cache:v1:" + hashlib.sha256(ref.encode()).hexdigest()

    async def report(self, ref: str) -> tuple[CacheWindow, ...]:
        now: Final = int(self.clock() // 60)
        entries: Final = _read(await self.store.read(self.key(ref)), now)
        return tuple(_window(entries, now, length) for length in _MINUTES)

    async def record(self, ref: str, result: object) -> None:
        try:
            sample: Final = cache_sample(result)
            if sample is None:
                return
            with anyio.fail_after(0.5):
                key: Final = self.key(ref)
                for attempt in range(12):
                    if attempt:
                        await asyncio.sleep(0.002 * attempt)
                    raw = await self.store.read(key)
                    now = int(self.clock() // 60)
                    entries = _read(raw, now)
                    prev = entries.get(now, _ZERO)
                    updated = _Totals(prev.samples + 1, prev.inputs + sample[0], prev.cached + sample[1])
                    value = _BUCKETS.dump_json({**entries, now: updated}).decode()
                    if await self.store.replace(key, raw, value, 86400):
                        return
                raise RuntimeError("Concurrent cache updates")
        except Exception as exc:  # noqa: BLE001  # missing telemetry never invalidates an upstream response
            verbose_router_logger.warning("Codex cache usage unavailable (%s)", type(exc).__name__)
