"""Shared KV and quota backends for multi-worker workspace governance."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Final, Protocol

from litellm.proxy.workspace_governance.models import QuotaCounterState


class SharedGovernanceBackendError(RuntimeError):
    """Raised when the shared governance state or quota backend is unreachable."""


class _RedisCacheProtocol(Protocol):
    """Minimal structural interface satisfied by LiteLLM RedisCache."""

    def get_cache(self, key: str) -> object:
        """Retrieve a value from Redis cache by key."""
        ...

    def set_cache(self, value: object, key: str, ttl: int | None = None) -> object:
        """Store a value in Redis cache under key."""
        ...

    def delete_cache(self, key: str) -> object:
        """Remove a key from Redis cache."""
        ...

    def ping(self) -> object:
        """Verify Redis backend connectivity."""
        ...


class SharedGovernanceKVBackend(Protocol):
    """Contract for persisting versioned governance configs and shared quota counters."""

    def get_json(self, key: str) -> Mapping[str, object] | None:
        """Fetch JSON object for key, returning None when absent."""
        ...

    def set_json(self, key: str, value: Mapping[str, object]) -> None:
        """Persist JSON object under key."""
        ...

    def delete_key(self, key: str) -> None:
        """Delete key from shared store."""
        ...

    def get_quota(self, workspace_id: str) -> QuotaCounterState:
        """Read current shared quota counter state for a workspace."""
        ...

    def atomic_consume_quota(
        self,
        *,
        workspace_id: str,
        add_spend_usd: float,
        add_requests: int,
        add_tokens: int,
        max_budget_usd: float | None,
        max_requests: int | None,
        max_tokens: int | None,
        deny_over_budget: bool,
    ) -> tuple[bool, QuotaCounterState, str | None]:
        """Atomically verify quota bounds and increment shared workspace usage counters."""
        ...

    def ping(self) -> bool:
        """Return True when the shared backend is reachable and healthy."""
        ...


def _to_json_mapping(raw: object) -> Mapping[str, object] | None:
    if isinstance(raw, bytes):
        decoded: Final[object] = json.loads(raw.decode("utf-8"))  # pyright: ignore[reportAny]  # json.loads returns Any
        return _to_json_mapping(decoded)
    if isinstance(raw, str):
        parsed: Final[object] = json.loads(raw)  # pyright: ignore[reportAny]  # json.loads returns Any
        return _to_json_mapping(parsed)
    if isinstance(raw, Mapping):
        return {
            str(k): v  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]  # JSON dict entry
            for k, v in raw.items()  # pyright: ignore[reportUnknownVariableType]  # JSON dict pair
        }
    return None


def _evaluate_quota_transition(
    *,
    current: QuotaCounterState,
    add_spend_usd: float,
    add_requests: int,
    add_tokens: int,
    max_budget_usd: float | None,
    max_requests: int | None,
    max_tokens: int | None,
    deny_over_budget: bool,
) -> tuple[bool, QuotaCounterState, str | None]:
    next_spend: Final[float] = current.spend_usd + add_spend_usd
    next_requests: Final[int] = current.request_count + add_requests
    next_tokens: Final[int] = current.token_count + add_tokens

    if deny_over_budget:
        if max_budget_usd is not None and next_spend > max_budget_usd + 1e-9:
            return (False, current, "workspace_budget_exceeded")
        if max_requests is not None and next_requests > max_requests:
            return (False, current, "workspace_request_quota_exceeded")
        if max_tokens is not None and next_tokens > max_tokens:
            return (False, current, "workspace_token_quota_exceeded")

    updated: Final[QuotaCounterState] = QuotaCounterState(
        workspace_id=current.workspace_id,
        spend_usd=next_spend,
        request_count=next_requests,
        token_count=next_tokens,
    )
    return (True, updated, None)


class InMemorySharedGovernanceBackend:
    """Thread-safe shared KV and atomic quota backend for single-node or multi-worker tests."""

    def __init__(self) -> None:
        self._lock: Final[threading.RLock] = threading.RLock()
        self._kv: Final[dict[str, str]] = {}  # mutable-ok: thread-locked KV map
        self._quotas: Final[dict[str, QuotaCounterState]] = {}  # mutable-ok: thread-locked counters
        self._healthy: bool = True

    def set_unhealthy(self, unhealthy: bool) -> None:
        """Toggle backend failure simulation for health-check and fail-closed tests."""
        with self._lock:
            self._healthy = not unhealthy

    def _ensure_healthy(self) -> None:
        if not self._healthy:
            raise SharedGovernanceBackendError("Shared governance backend is unavailable")

    def get_json(self, key: str) -> Mapping[str, object] | None:
        """Read and deserialize JSON payload by key."""
        with self._lock:
            self._ensure_healthy()
            raw: Final[str | None] = self._kv.get(key)
            if raw is None:
                return None
            return _to_json_mapping(raw)

    def set_json(self, key: str, value: Mapping[str, object]) -> None:
        """Serialize and store JSON payload by key."""
        with self._lock:
            self._ensure_healthy()
            self._kv[key] = json.dumps(dict(value), sort_keys=True)

    def delete_key(self, key: str) -> None:
        """Remove key if present."""
        with self._lock:
            self._ensure_healthy()
            self._kv.pop(key, None)

    def get_quota(self, workspace_id: str) -> QuotaCounterState:
        """Read current workspace quota usage counters."""
        with self._lock:
            self._ensure_healthy()
            existing: Final[QuotaCounterState | None] = self._quotas.get(workspace_id)
            if existing is not None:
                return existing
            return QuotaCounterState(workspace_id=workspace_id)

    def atomic_consume_quota(
        self,
        *,
        workspace_id: str,
        add_spend_usd: float,
        add_requests: int,
        add_tokens: int,
        max_budget_usd: float | None,
        max_requests: int | None,
        max_tokens: int | None,
        deny_over_budget: bool,
    ) -> tuple[bool, QuotaCounterState, str | None]:
        """Atomically verify limits and increment shared workspace usage counters."""
        with self._lock:
            self._ensure_healthy()
            current: Final[QuotaCounterState] = self.get_quota(workspace_id)
            allowed, next_state, reason = _evaluate_quota_transition(
                current=current,
                add_spend_usd=add_spend_usd,
                add_requests=add_requests,
                add_tokens=add_tokens,
                max_budget_usd=max_budget_usd,
                max_requests=max_requests,
                max_tokens=max_tokens,
                deny_over_budget=deny_over_budget,
            )
            if allowed:
                self._quotas[workspace_id] = next_state
            return (allowed, next_state, reason)

    def ping(self) -> bool:
        """Return connectivity status."""
        with self._lock:
            return self._healthy


class RedisCacheGovernanceBackend:
    """Shared governance KV and quota adapter backed by LiteLLM RedisCache."""

    def __init__(self, redis_cache: _RedisCacheProtocol) -> None:
        self._redis_cache: Final[_RedisCacheProtocol] = redis_cache
        self._lock: Final[threading.RLock] = threading.RLock()

    def get_json(self, key: str) -> Mapping[str, object] | None:
        """Fetch JSON object from RedisCache."""
        try:
            raw: Final[object] = self._redis_cache.get_cache(key)
        except Exception as exc:
            raise SharedGovernanceBackendError(f"Redis governance read failed: {exc}") from exc
        if raw is None:
            return None
        return _to_json_mapping(raw)

    def set_json(self, key: str, value: Mapping[str, object]) -> None:
        """Persist JSON object into RedisCache."""
        try:
            _ = self._redis_cache.set_cache(json.dumps(dict(value), sort_keys=True), key=key)
        except Exception as exc:
            raise SharedGovernanceBackendError(f"Redis governance write failed: {exc}") from exc

    def delete_key(self, key: str) -> None:
        """Delete key from RedisCache."""
        try:
            _ = self._redis_cache.delete_cache(key)
        except Exception as exc:
            raise SharedGovernanceBackendError(f"Redis governance delete failed: {exc}") from exc

    def get_quota(self, workspace_id: str) -> QuotaCounterState:
        """Fetch current workspace quota state from RedisCache."""
        raw: Final[Mapping[str, object] | None] = self.get_json(f"gov:quota:{workspace_id}")
        if raw is None:
            return QuotaCounterState(workspace_id=workspace_id)
        return QuotaCounterState.model_validate(raw)

    def atomic_consume_quota(
        self,
        *,
        workspace_id: str,
        add_spend_usd: float,
        add_requests: int,
        add_tokens: int,
        max_budget_usd: float | None,
        max_requests: int | None,
        max_tokens: int | None,
        deny_over_budget: bool,
    ) -> tuple[bool, QuotaCounterState, str | None]:
        """Consume workspace quota under process lock and persist to RedisCache."""
        with self._lock:
            current: Final[QuotaCounterState] = self.get_quota(workspace_id)
            allowed, next_state, reason = _evaluate_quota_transition(
                current=current,
                add_spend_usd=add_spend_usd,
                add_requests=add_requests,
                add_tokens=add_tokens,
                max_budget_usd=max_budget_usd,
                max_requests=max_requests,
                max_tokens=max_tokens,
                deny_over_budget=deny_over_budget,
            )
            if allowed:
                self.set_json(f"gov:quota:{workspace_id}", next_state.model_dump(mode="json"))
            return (allowed, next_state, reason)

    def ping(self) -> bool:
        """Verify RedisCache reachability."""
        try:
            result: Final[object] = self._redis_cache.ping()
        except (OSError, RuntimeError, ConnectionError, TimeoutError, ValueError):
            return False
        return bool(result) if result is not None else True
