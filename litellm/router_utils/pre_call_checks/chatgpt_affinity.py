"""Conversation affinity for quota-managed Codex subscriptions."""

import asyncio
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

import anyio

from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.provider_affinity import get_caller_session_id, get_sent_session_id
from litellm.router_utils.pre_call_checks.chatgpt_store import Store
from litellm.router_utils.pre_call_checks.deployment_affinity_check import DeploymentAffinityCheck

_PREFIX: Final = "chatgpt-session:v1:"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def _conversation(request: Mapping[str, object]) -> str | None:
    session: Final = get_sent_session_id(request) or get_caller_session_id(request)
    if session and session.strip():
        return "session:" + session
    cache_key: Final = request.get("prompt_cache_key")
    return "cache:" + cache_key if isinstance(cache_key, str) and cache_key.strip() else None


@dataclass(frozen=True, slots=True)
class CodexSession:
    store: Store
    key: str
    ttl: int

    @classmethod
    def for_request(cls, store: Store, model: str, request: Mapping[str, object], ttl: int) -> "CodexSession | None":
        if ttl <= 0 or not model:
            return None
        conversation: Final = _conversation(request)
        if conversation is None:
            return None
        caller: Final = DeploymentAffinityCheck.get_user_key_from_request_kwargs(request)
        return cls(store, _PREFIX + _digest(json.dumps((model, caller, conversation))), ttl)

    async def choose(
        self, eligible: Mapping[str, float], pick: Callable[[Mapping[str, float]], str | None]
    ) -> str | None:
        try:
            with anyio.fail_after(0.5):
                prior: Final = await self.store.read(self.key)
                if not prior:
                    chosen: Final = pick(eligible)
                    if chosen is None:
                        return None
                    # Concurrent first turns share a short reservation. Only a completed request renews the full TTL.
                    if await self.store.replace(self.key, "", _digest(chosen), min(120, self.ttl)):
                        return chosen
                current: Final = prior or await self.store.read(self.key)
                pinned: Final = next((name for name in eligible if _digest(name) == current), None)
                if pinned is not None:
                    return pinned
                alternatives: Final = {name: w for name, w in eligible.items() if "!" + _digest(name) != current}
                return pick(alternatives or eligible)
        except Exception as exc:  # noqa: BLE001  # an unavailable pin must not bypass quota or fail a request
            verbose_router_logger.warning("Codex session lookup failed (%s)", type(exc).__name__)
            return pick(eligible)

    async def attempt(self, deployment_id: str) -> "SessionAttempt | None":
        try:
            previous: Final = await asyncio.wait_for(self.store.read(self.key), timeout=0.5)
            return SessionAttempt(self, previous, _digest(deployment_id)) if previous else None
        except Exception as exc:  # noqa: BLE001  # affinity is optional
            verbose_router_logger.warning("Codex session read failed (%s)", type(exc).__name__)
            return None


@dataclass(frozen=True, slots=True)
class SessionAttempt:
    session: CodexSession
    previous: str
    target: str

    async def finish(self, outcome: str) -> None:
        success: Final = outcome == "ok"
        if not success and (self.previous != self.target or outcome not in ("limited", "timeout", "server")):
            return
        value: Final = self.target if success else "!" + self.target
        ttl: Final = self.session.ttl if success else min(30, self.session.ttl)
        try:
            with anyio.fail_after(0.5):
                changed: Final = await self.session.store.replace(self.session.key, self.previous, value, ttl)
                if success and not changed:
                    # A long stream can outlive its reservation. Never replace a different worker's newer choice.
                    await self.session.store.replace(self.session.key, "", value, ttl)
        except Exception as exc:  # noqa: BLE001  # never retry an answered request
            verbose_router_logger.warning("Codex session update failed (%s)", type(exc).__name__)
