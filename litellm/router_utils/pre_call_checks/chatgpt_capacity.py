"""Account-wide permits for async Codex traffic, independent of best-effort measurements."""

import asyncio
import hashlib
import os
import time
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final, TypeAlias
from uuid import uuid4

import anyio
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_router_logger
from litellm.exceptions import RateLimitError, ServiceUnavailableError
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential
from litellm.router_utils.pre_call_checks.chatgpt_store import Store

_LEASE: Final = 90
_LIMIT_ERRORS: Final = "Codex concurrency state unavailable."
LoadAccount: TypeAlias = Callable[[str], Awaitable[ChatGPTClientCredential]]


def full(model: str) -> RateLimitError:
    return RateLimitError("All eligible Codex accounts are busy.", "chatgpt", model, headers={"retry-after": "1"})


class _State(BaseModel):
    model_config = ConfigDict(frozen=True)
    tickets: Mapping[str, float]
    generation: str = ""


@dataclass(frozen=True, slots=True)
class Capacity:
    store: Store
    clock: Callable[[], float] = time.time

    @staticmethod
    def key(ref: str) -> str:
        return "codex-permits:v1:" + hashlib.sha256(ref.encode()).hexdigest()

    async def _read(self, key: str) -> tuple[str, _State]:
        raw: Final = await self.store.read(key)
        state: Final = _State.model_validate_json(raw) if raw else _State(tickets={})
        now: Final = self.clock()
        live: Final = {token: end for token, end in state.tickets.items() if end > now}
        return raw, _State(tickets=live, generation=state.generation)

    async def active(self, ref: str) -> int:
        _, state = await self._read(self.key(ref))
        return len(state.tickets)

    async def weights(self, eligible: Mapping[str, float], paths: Mapping[str, str], model: str) -> Mapping[str, float]:
        if os.getenv("LITELLM_CODEX_ADAPTIVE_ROUTING", "").lower() not in ("true", "1"):
            return eligible
        refs: Final = tuple(dict.fromkeys(paths[k] for k in eligible if paths[k].startswith("db://codex/")))
        try:
            loads: Final = await asyncio.gather(*(self.active(ref) for ref in refs))
        except Exception:  # noqa: BLE001  # hide store and credential errors at the proxy boundary
            raise ServiceUnavailableError(_LIMIT_ERRORS, "chatgpt", model) from None
        counts: Final = dict(zip(refs, loads, strict=True))
        return {name: weight / (1 + counts.get(paths[name], 0)) for name, weight in eligible.items()}

    async def update(self, ref: str, token: str, *, load: LoadAccount | None = None, release: bool = False) -> bool:
        key: Final = self.key(ref)
        for index in range(20):
            if index:
                await asyncio.sleep(min(0.002 * index, 0.02))
            raw, state = await self._read(key)
            if load is not None:
                limit = (await load(ref)).max_concurrency
                if limit is not None and len(state.tickets) >= limit:
                    return False
            elif token and token not in state.tickets:
                return False
            tickets = {k: v for k, v in state.tickets.items() if k != token}
            updated = _State(
                tickets=tickets if release or not token else {**tickets, token: self.clock() + _LEASE},
                generation=state.generation if token else uuid4().hex,
            )
            if await self.store.replace(key, raw, updated.model_dump_json(), 2 * _LEASE):
                return True
        raise RuntimeError(_LIMIT_ERRORS)

    async def invalidate(self, ref: str) -> None:
        # Fence off admissions that read the old database limit before an administrator changed it.
        await self.update(ref, "")


async def _renew(capacity: Capacity, ref: str, token: str) -> None:
    while True:
        await asyncio.sleep(_LEASE / 3)
        try:
            if not await capacity.update(ref, token):
                return
        except Exception as exc:  # noqa: BLE001  # try the next renewal while the lease is still valid
            verbose_router_logger.warning("Codex permit renewal failed (%s)", type(exc).__name__)


class Permit:
    def __init__(self, capacity: Capacity, ref: str, token: str) -> None:
        self.capacity: Final = capacity
        self.ref: Final = ref
        self.token: Final = token
        self._renewal: Final = asyncio.create_task(_renew(capacity, ref, token))
        self._stop: Final = weakref.finalize(self, self._renewal.cancel)

    async def finish(self, _outcome: str = "") -> None:
        if not self._stop.alive:
            return
        self._stop()
        with anyio.move_on_after(2, shield=True):
            try:
                await self.capacity.update(self.ref, self.token, release=True)
            except Exception as exc:  # noqa: BLE001  # unrenewed tickets expire even if the store is down
                verbose_router_logger.warning("Codex permit release failed (%s)", type(exc).__name__)


class Admission:
    """One per router call. A pick holds a permit until the actual attempt or stream takes ownership."""

    def __init__(self, capacity: Capacity, load: LoadAccount) -> None:
        self.capacity: Final = capacity
        self.load: Final = load
        self.pending: Permit | None = None

    async def release(self) -> None:
        if self.pending is not None:
            await self.pending.finish()
            self.pending = None

    async def reserve(self, ref: str, model: str) -> bool:
        if self.pending is not None and self.pending.ref == ref:
            return True
        await self.release()
        token: Final = uuid4().hex
        try:
            if not await self.capacity.update(ref, token, load=self.load):
                return False
        except Exception:  # noqa: BLE001  # hide store and credential errors at the proxy boundary
            raise ServiceUnavailableError(_LIMIT_ERRORS, "chatgpt", model) from None
        self.pending = Permit(self.capacity, ref, token)
        return True

    def transfer(self) -> Permit:
        """Move a reservation to the measured attempt so ending the route cannot close a live stream."""
        permit: Final = self.pending
        if permit is None:
            raise RuntimeError("Missing Codex reservation")
        self.pending = None
        return permit
