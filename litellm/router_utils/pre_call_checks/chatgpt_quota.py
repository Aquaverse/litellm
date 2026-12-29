"""Shared allowance checks for server-managed ChatGPT deployments on the async router."""

import asyncio
import hashlib
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import ClassVar, Final

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_router_logger
from litellm.exceptions import RateLimitError, ServiceUnavailableError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import deployment_ids_failed_in_request
from litellm.llms.chatgpt.authenticator import get_chatgpt_auth_file
from litellm.llms.chatgpt.common_utils import (
    CHATGPT_API_BASE,
    ChatGPTClientCredential,
    get_chatgpt_default_headers,
    get_chatgpt_request_credential,
)
from litellm.llms.chatgpt.quota import Limits, fetch_limits, fetch_usage, response_headers
from litellm.router_utils.pre_call_checks.chatgpt_affinity import CodexSession
from litellm.router_utils.pre_call_checks.chatgpt_cache import CacheMeter
from litellm.router_utils.pre_call_checks.chatgpt_capacity import Admission, Capacity, full
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import ConcurrencyMeter, MeasuredAttempt
from litellm.router_utils.pre_call_checks.chatgpt_store import RedisQuotaStore, Store

__all__ = ("ChatGPTQuota", "RedisQuotaStore", "Snapshot", "Store")


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    limits: Limits | None = None
    check_at: int
    refreshing: bool = False
    manual_pause: bool = False
    needs_auth: bool = False


def _snapshot(raw: str) -> Snapshot | None:
    try:
        return Snapshot.model_validate_json(raw) if raw else None
    except ValidationError:
        return None


def _key(path: str) -> str:
    return "chatgpt-quota:v1:" + hashlib.sha256(path.encode()).hexdigest()


def _subscription(deployment: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    model: Final = params.get("model")
    if not isinstance(model, str) or not model.startswith("chatgpt/"):
        return None
    return get_chatgpt_auth_file(params)


def _available(limits: Limits | None, now: int) -> bool:
    return limits is not None and all(w.reset_at is None or w.reset_at > now for w in limits.windows)


def _weight(snapshot: Snapshot | None) -> float:
    return snapshot.limits.remaining if snapshot and snapshot.limits and not snapshot.manual_pause else 0


@dataclass(frozen=True, slots=True)
class ChatGPTQuota:
    load_account: ClassVar[Callable[[str], Awaitable[ChatGPTClientCredential]] | None] = None
    store: Store
    fetch: Callable[[str], Awaitable[Limits | None]] = fetch_limits
    clock: Callable[[], float] = time.time
    draw: Callable[[], float] = random.random
    affinity_ttl: int = 3600

    async def _account(self, ref: str) -> ChatGPTClientCredential:
        load: Final = ChatGPTQuota.load_account
        if load is None:
            raise RuntimeError("Database subscriptions require the proxy")
        return await load(ref)

    async def prepare(self, deployment: Mapping[str, object], kwargs: Mapping[str, object]) -> Mapping[str, object]:
        ref: Final = _subscription(deployment)
        if not ref or not ref.startswith("db://codex/") or get_chatgpt_request_credential(kwargs) is not None:
            return kwargs
        try:
            credential: Final = await self._account(ref)
        except Exception:  # noqa: BLE001  # keep database and token errors private
            raise ServiceUnavailableError("Subscription unavailable", "chatgpt", str(kwargs.get("model"))) from None
        safe: Final = {k: v for k, v in kwargs.items() if k != "chatgpt_auth_file"}
        return {
            **safe,
            "api_key": credential.access_token,
            "api_base": CHATGPT_API_BASE,
            "custom_llm_provider": "chatgpt",
        }

    def admission(self, op: str) -> Admission | None:
        return (
            Admission(Capacity(self.store, self.clock), self._account) if op in ("acompletion", "aresponses") else None
        )

    async def measure(
        self,
        deployment: Mapping[str, object],
        request: Mapping[str, object],
        op: str,
        ticket: str,
        admission: Admission | None = None,
    ) -> MeasuredAttempt | None:
        if op not in ("acompletion", "aresponses"):
            return None
        ref: Final = _subscription(deployment)
        if not ref or get_chatgpt_request_credential(request) is not None:
            return None
        group: Final = deployment.get("model_name")
        identifier: Final = (as_str_mapping(deployment.get("model_info")) or {}).get("id")
        session: Final = CodexSession.for_request(self.store, str(group or ""), request, self.affinity_ttl)
        pin: Final = await session.attempt(str(identifier)) if session and identifier else None
        model: Final = (as_str_mapping(deployment.get("litellm_params")) or {}).get("model")
        managed: Final = ref.startswith("db://codex/")
        if managed and admission and not await admission.reserve(ref, str(group)):
            raise full(str(group))
        measured: Final = (
            await ConcurrencyMeter(self.store, self.clock).start(ref, str(model), ticket) if managed else None
        )
        permit: Final = admission.transfer() if managed and admission else None
        if not measured and not pin and not permit:
            return None
        return MeasuredAttempt(
            (
                *((permit.finish,) if permit else ()),
                *(measured.callbacks if measured else ()),
                *((pin.finish,) if pin else ()),
            ),
            cache=CacheMeter(self.store, self.clock) if managed else None,
            ref=ref,
        )

    async def _fetch(self, path: str) -> Limits | None:
        if not path.startswith("db://codex/"):
            return await self.fetch(path)
        credential: Final = await self._account(path)
        headers: Final = get_chatgpt_default_headers(credential.access_token, credential.account_id)
        return await fetch_usage({**headers, "accept": "application/json"})

    async def _query(self, path: str) -> tuple[Limits | None, bool]:
        try:
            return await asyncio.wait_for(self._fetch(path), timeout=8), False
        except httpx.HTTPStatusError as error:
            return None, error.response.status_code in (401, 403) or (
                error.response.status_code == 400 and error.request.url.host == "auth.openai.com"
            )
        except Exception as exc:  # noqa: BLE001  # one failed account must not disable the group
            verbose_router_logger.warning("ChatGPT usage query failed (%s)", type(exc).__name__)
            return None, False

    async def _refresh(self, path: str, key: str, lease: str) -> Snapshot | None:
        limits, needs_auth = await self._query(path)
        now: Final = int(self.clock())
        result: Final = (
            Snapshot(limits=limits, check_at=limits.next_check(now))
            if limits is not None and _available(limits, now)
            else Snapshot(check_at=now + 15, needs_auth=needs_auth)
        )
        if await self.store.replace(key, lease, result.model_dump_json(), 600):
            return result
        return None

    async def _read(self, path: str) -> Snapshot | None:
        key: Final = _key(path)
        for delay in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
            if delay:
                await asyncio.sleep(delay)
            raw = await self.store.read(key)
            now = int(self.clock())
            state = _snapshot(raw)
            if state and state.check_at > now:
                if state.refreshing:
                    continue
                return state
            lease = Snapshot(check_at=now + 10, refreshing=True).model_dump_json()
            if await self.store.replace(key, raw, lease, 10):
                return await self._refresh(path, key, lease)
        return None

    async def status(self, path: str, *, cached_only: bool = False) -> Snapshot | None:
        try:
            if cached_only:
                return _snapshot(await self.store.read(_key(path)))
            return await self._read(path)
        except Exception as exc:  # noqa: BLE001  # exclude only the subscription with unknown quota
            verbose_router_logger.warning("ChatGPT quota store unavailable (%s)", type(exc).__name__)
            return None

    async def reset(self, ref: str, *, paused: bool = False) -> None:
        key: Final = _key(ref)
        for _ in range(4):
            raw = await self.store.read(key)
            current = _snapshot(raw)
            updated = Snapshot(
                limits=current.limits if paused and current else None,
                manual_pause=paused,
                check_at=int(self.clock()) + 600 if paused else 0,
            )
            if await self.store.replace(key, raw, updated.model_dump_json(), 600 if paused else 1):
                return
        raise RuntimeError("Concurrent Codex quota update")

    async def select(
        self,
        model: str,
        deployments: Sequence[Mapping[str, object]],
        request: Mapping[str, object],
        preferred: str | None,
        admission: Admission | None = None,
    ) -> tuple[frozenset[str], str | None]:
        paths: Final = {
            str((as_str_mapping(d.get("model_info")) or {}).get("id")): path
            for d in deployments
            if (path := _subscription(d)) is not None
        }
        if not paths or get_chatgpt_request_credential(request) is not None:
            return frozenset(), preferred
        unique: Final = tuple(dict.fromkeys(paths.values()))
        states: Final = dict(zip(unique, await asyncio.gather(*(self.status(p) for p in unique)), strict=True))
        weights: Final = {name: _weight(states[path]) for name, path in paths.items()}
        excluded: Final = frozenset(name for name, weight in weights.items() if not weight)
        if len(excluded) == len(deployments):
            if any(s is None or s.limits is None for s in states.values()):
                raise ServiceUnavailableError(
                    "ChatGPT subscription usage unavailable. Check shared storage and login.", "chatgpt", model
                )
            wait: Final = min(s.check_at for s in states.values() if s is not None) - int(self.clock())
            raise RateLimitError(
                "All eligible ChatGPT subscriptions are paused",
                "chatgpt",
                model,
                headers={"retry-after": str(max(1, wait))},
            )
        if len(paths) != len(deployments):
            return excluded, preferred
        if request.get("_target_order") is not None or any(
            (as_str_mapping(d.get("litellm_params")) or {}).get("order") is not None for d in deployments
        ):
            return excluded, preferred if preferred not in excluded else None
        failed: Final = deployment_ids_failed_in_request(request)
        eligible: Final = {name: weight for name, weight in weights.items() if weight > 0 and name not in failed}
        session: Final = CodexSession.for_request(self.store, model, request, self.affinity_ttl)
        adjusted: Final = await Capacity(self.store, self.clock).weights(eligible, paths, model)
        busy: Final[set[str]] = set()  # mutable-ok: exclude all deployments of a full account in this pick
        while remaining := {k: v for k, v in adjusted.items() if k not in busy}:
            if preferred in remaining:
                choice = preferred
            elif session:
                choice = await session.choose(remaining, self._pick)
            else:
                choice = self._pick(remaining)
            if choice is None or admission is None or not paths[choice].startswith("db://codex/"):
                return excluded | busy, choice
            if await admission.reserve(paths[choice], model):
                return excluded | busy, choice
            busy.update(name for name, path in paths.items() if path == paths[choice])
        if busy:
            raise full(model)
        return excluded, None

    def _pick(self, weights: Mapping[str, float]) -> str | None:
        ticket: Final = self.draw() * sum(weights.values())
        return next(
            (name for name, total in zip(weights, accumulate(weights.values()), strict=True) if ticket < total), None
        )

    async def observe(self, deployment: Mapping[str, object], request: Mapping[str, object], result: object) -> None:
        try:
            path: Final = _subscription(deployment)
            if path is None or get_chatgpt_request_credential(request) is not None:
                return
            headers: Final = response_headers(result)
            limited: Final = isinstance(result, RateLimitError)
            if not limited and not any(k.startswith("x-codex-") for k in headers):
                return
            await self._record(_key(path), headers, limited)
        except Exception as exc:  # noqa: BLE001  # accounting cannot turn a served response into a retry
            verbose_router_logger.warning("ChatGPT quota update failed (%s)", type(exc).__name__)

    async def _record(self, key: str, headers: Mapping[str, object], limited: bool) -> None:
        for _ in range(3):
            raw = await self.store.read(key)
            state = _snapshot(raw)
            if state is None or state.limits is None or state.manual_pause:
                return
            now = int(self.clock())
            limits = state.limits.with_headers(headers, now)
            if limits == state.limits and not limited:
                return
            check_at = now if limited and limits.remaining else min(state.check_at, limits.next_check(now))
            update = Snapshot(limits=limits, check_at=check_at)
            if await self.store.replace(key, raw, update.model_dump_json(), 600):
                return
