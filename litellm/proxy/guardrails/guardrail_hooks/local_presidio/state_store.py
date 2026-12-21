from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import threading
import time
import uuid
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Final, Protocol

from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.attribute_shapes import has_attributes, require_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from .config import LocalPresidioConfig
from .lexicons import BASE_EXCLUDED_WORDS
from .models import GenderDetectorProtocol, PrivacyPolicyReceipt, RestoreMap, SpanTuple
from .notices import openclaw_runtime_session
from .recipient_policy import DeploymentRecipientProfile, RequestPrivacyConstraints
from .restorer import StreamRestoreState
from .surrogates import ConversationAnonymizer
from .tiered_policy import EffectiveRequestPolicy

_SESSION_CACHE_PREFIX: Final = "local_presidio:session:"


@dataclass(frozen=True, slots=True)
class InflightRequestSnapshot:
    protocol: str
    post_l4_texts: tuple[str, ...]
    detected_spans_per_segment: tuple[tuple[SpanTuple, ...], ...]
    detected_entity_types: frozenset[str]
    applied_allowed_raw_entities: frozenset[str]
    applied_no_retention: bool
    session_key: str
    rule_span_count: int
    semantic_span_count: int
    payload_version: str
    constraints: RequestPrivacyConstraints
    blocked_values: frozenset[str]
    allow_tool_restore: bool
    created_at: float
    effective_policy: EffectiveRequestPolicy | None = None
    policy_receipt: PrivacyPolicyReceipt | None = None


def _nonempty_str(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


class _SupportsModelDump(Protocol):
    def model_dump(self) -> object: ...


def _extract_auth_dict(auth_context: object) -> Mapping[str, object]:
    direct: Final = as_str_mapping(auth_context)
    if direct is not None:
        return direct
    if has_attributes(auth_context, _SupportsModelDump, "model_dump"):
        try:
            dumped: Final = as_str_mapping(auth_context.model_dump())
        except (TypeError, ValueError, RuntimeError, AttributeError):
            return {}
        return dumped if dumped is not None else {}
    return {}


def _first_nonempty(candidates: tuple[object, ...]) -> str:
    for item in candidates:
        cleaned = _nonempty_str(item)
        if cleaned:
            return cleaned
    return ""


def _ensure_metadata_dict(data: dict[str, object]) -> dict[str, object]:  # mutable-ok: attaches request metadata dict
    created: Final[dict[str, object]] = {}  # mutable-ok: request metadata dictionary
    data["metadata"] = created  # rebind-ok: attaches metadata dict to request payload
    return created


class _AsyncGetCacheProtocol(Protocol):
    async def async_get_cache(self, *, key: str) -> object: ...


async def _fetch_dual_cache(cache: DualCache | None, key: str) -> object:
    if cache is None:
        return None
    typed: Final = require_attributes(cache, _AsyncGetCacheProtocol, "async_get_cache")
    return await typed.async_get_cache(key=key)


class PresidioStateStore:
    def __init__(
        self,
        config: LocalPresidioConfig,
        *,
        dual_cache: DualCache | None = None,
        gender_detector: GenderDetectorProtocol | None = None,
    ) -> None:
        self._config: Final = config
        self._dual_cache: Final = dual_cache
        self._gender_detector: Final = gender_detector
        self._lock: Final = threading.RLock()
        self._restore_maps: Final[dict[str, RestoreMap]] = {}  # mutable-ok: in-flight non-streaming restore maps
        self._restore_created_at: Final[dict[str, float]] = {}  # mutable-ok: TTL timestamps
        self._inflight_snapshots: Final[dict[str, InflightRequestSnapshot]] = (  # mutable-ok: fallback re-check state
            {}
        )
        self._inflight_created_at: Final[dict[str, float]] = {}  # mutable-ok: TTL timestamps
        self._deployment_profiles: Final[dict[str, DeploymentRecipientProfile]] = (  # mutable-ok: cached profiles by id
            {}
        )
        self._stream_maps: Final[dict[str, RestoreMap]] = {}  # mutable-ok: per-request streaming restore maps
        self._stream_created_at: Final[dict[str, float]] = {}  # mutable-ok: TTL timestamps
        self._stream_states: Final[dict[str, StreamRestoreState]] = {}  # mutable-ok: per-request stream holdback state
        self._stream_fifo_queue: Final[list[RestoreMap]] = []  # mutable-ok: legacy fallback queue when no call_id
        self._active_fifo_state: StreamRestoreState | None = None
        self._last_fifo_map: RestoreMap | None = None
        self._session_anonymizers: Final[dict[str, ConversationAnonymizer]] = (  # mutable-ok: local session LRU store
            {}
        )
        self._session_last_seen: Final[dict[str, float]] = {}  # mutable-ok: session LRU timestamps
        self._pending_tool_notices: Final[dict[str, tuple[str, set[bytes]]]] = {}  # mutable-ok: tool notice state
        self._session_locks: Final[dict[str, asyncio.Lock]] = {}  # mutable-ok: per-session async mutexes

    def _excluded_words(self) -> AbstractSet[str]:
        return BASE_EXCLUDED_WORDS | self._config.extra_excluded_words

    def session_key(self, data: object, auth_context: object = None, *, for_analysis: bool = False) -> str:
        payload: Final = as_str_mapping(data)
        if payload is None:
            return ""
        metadata: Final = as_str_mapping(payload.get("metadata")) or {}
        req_meta: Final = as_str_mapping(metadata.get("requester_metadata")) or {}

        api_key_data: Final = _extract_auth_dict(auth_context)

        stable_session: Final = _first_nonempty(
            (
                payload.get("session_id"),
                payload.get("conversation_id"),
                metadata.get("session_id"),
                metadata.get("conversation_id"),
                req_meta.get("session_id"),
                req_meta.get("conversation_id"),
            )
        )
        runtime_session: Final = stable_session or openclaw_runtime_session(
            payload.get("messages") or payload.get("input")
        )
        session_val: Final = runtime_session or (
            ""
            if for_analysis
            else _first_nonempty((payload.get("litellm_trace_id"), metadata.get("trace_id"), req_meta.get("trace_id")))
        )
        if not session_val and not for_analysis:
            return ""

        auth_pairs: Final = (
            ("team", _first_nonempty((api_key_data.get("team_id"),))),
            ("org", _first_nonempty((api_key_data.get("organization_id"), api_key_data.get("org_id")))),
            ("user", _first_nonempty((api_key_data.get("user_id"),))),
            ("key", _first_nonempty((api_key_data.get("token"), api_key_data.get("api_key")))),
        )
        auth_tenant: Final = next((f"{ns}:{ident}" for ns, ident in auth_pairs if ident), "")
        if auth_context is not None and not auth_tenant:
            return ""

        if for_analysis and not session_val and not any(ident for ns, ident in auth_pairs if ns in ("user", "key")):
            return ""

        scope: Final = {
            "tenant": auth_tenant
            or _first_nonempty(
                (
                    payload.get("tenant_id"),
                    metadata.get("tenant_id"),
                    req_meta.get("tenant_id"),
                    metadata.get("team_id"),
                    metadata.get("org_id"),
                )
            ),
            "application": _first_nonempty(
                (payload.get("application_id"), metadata.get("application_id"), req_meta.get("application_id"))
            ),
            "purpose": _first_nonempty((payload.get("purpose"), metadata.get("purpose"), req_meta.get("purpose"))),
            "recipient": _first_nonempty(
                (
                    payload.get("recipient"),
                    metadata.get("recipient"),
                    metadata.get("target_endpoint"),
                    req_meta.get("recipient"),
                    payload.get("api_base"),
                    payload.get("model"),
                )
            ),
        }
        if for_analysis:
            scope.update(auth_pairs)
        if not any(scope.values()):
            return f"session:{session_val}"
        material: Final = json.dumps(
            {"session": session_val, **scope},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest: Final = hmac.new(self._config.scope_hash_key, material, hashlib.sha256).hexdigest()
        return f"scope:{digest[:32]}"

    def metadata_restore_key(
        self,
        data: dict[str, object],  # mutable-ok: writes restore correlation ID into request metadata
        *,
        create: bool = False,
    ) -> str:
        raw_meta: Final = data.get("metadata")
        if not is_str_keyed_dict(raw_meta) and not create:
            return ""
        target_meta: Final = raw_meta if is_str_keyed_dict(raw_meta) else _ensure_metadata_dict(data)

        id_key: Final = self._config.restore_id_metadata_key
        existing_id: Final = target_meta.get(id_key)
        if isinstance(existing_id, str) and existing_id:
            return f"metadata:{existing_id}"
        if not create:
            return ""
        generated_id: Final = str(uuid.uuid4())
        target_meta[id_key] = generated_id
        return f"metadata:{generated_id}"

    def stream_request_key(self, data: object, *, create: bool = False) -> str:
        if not is_str_keyed_dict(data):
            return ""
        direct_call: Final = _nonempty_str(data.get("litellm_call_id"))
        if direct_call:
            return f"call:{direct_call}"
        raw_meta: Final = as_str_mapping(data.get("metadata"))
        if raw_meta is not None:
            meta_call: Final = _nonempty_str(raw_meta.get("litellm_call_id"))
            if meta_call:
                return f"call:{meta_call}"
        return self.metadata_restore_key(data, create=create)

    def candidate_restore_keys(self, data: object, *, create: bool = False) -> tuple[str, ...]:
        meta_key: Final = self.metadata_restore_key(data, create=create) if is_str_keyed_dict(data) else ""
        obj_key: Final = f"object:{id(data)}"
        return (meta_key, obj_key) if meta_key and meta_key != obj_key else (obj_key,)

    def cleanup_stale_restore_maps(self) -> None:
        ttl: Final = self._config.restore_map_ttl_seconds
        if ttl <= 0:
            return
        now: Final = time.time()
        with self._lock:
            stale_client: Final = tuple(k for k, ts in self._restore_created_at.items() if now - ts > ttl)
            for k in stale_client:
                self._restore_maps.pop(k, None)
                self._restore_created_at.pop(k, None)
            stale_inflight: Final = tuple(k for k, ts in self._inflight_created_at.items() if now - ts > ttl)
            for k in stale_inflight:
                self._inflight_snapshots.pop(k, None)
                self._inflight_created_at.pop(k, None)
            stale_stream: Final = tuple(k for k, ts in self._stream_created_at.items() if now - ts > ttl)
            for k in stale_stream:
                self._stream_maps.pop(k, None)
                self._stream_created_at.pop(k, None)
                self._stream_states.pop(k, None)
            if stale_client or stale_inflight or stale_stream:
                verbose_proxy_logger.info(
                    "[LocalPresidio Restore Cleanup] client=%d | inflight=%d | stream=%d",
                    len(stale_client),
                    len(stale_inflight),
                    len(stale_stream),
                )

    def cleanup_sessions(self) -> None:
        now: Final = time.time()
        ttl: Final = self._config.session_map_ttl_seconds
        max_cap: Final = self._config.session_map_max
        with self._lock:
            if ttl > 0:
                stale: Final = tuple(k for k, ts in self._session_last_seen.items() if now - ts > ttl)
                for k in stale:
                    self._evict_session_locked(k)
            if max_cap > 0 and len(self._session_anonymizers) > max_cap:
                overflow: Final = len(self._session_anonymizers) - max_cap
                oldest: Final = sorted(self._session_last_seen, key=lambda k: self._session_last_seen.get(k, 0.0))[
                    :overflow
                ]
                for k in oldest:
                    self._evict_session_locked(k)

    def _evict_session_locked(self, key: str) -> None:
        self._session_anonymizers.pop(key, None)
        self._session_last_seen.pop(key, None)
        self._pending_tool_notices.pop(key, None)
        lock: Final = self._session_locks.get(key)
        if lock is not None and not lock.locked():
            self._session_locks.pop(key, None)

    def get_session_lock(self, session_key: str) -> asyncio.Lock:
        with self._lock:
            existing: Final = self._session_locks.get(session_key)
            if existing is not None:
                return existing
            created: Final = asyncio.Lock()
            self._session_locks[session_key] = created
            return created

    async def get_or_create_session_anonymizer(
        self,
        session_key: str,
        blocked_values: AbstractSet[str],
    ) -> ConversationAnonymizer:
        with self._lock:
            self.cleanup_sessions()
            local_hit: Final = self._session_anonymizers.get(session_key)
            if local_hit is not None:
                local_hit.allocator.block(blocked_values)
                self._session_last_seen[session_key] = time.time()
                return local_hit

        raw_cached: Final = await _fetch_dual_cache(self._dual_cache, f"{_SESSION_CACHE_PREFIX}{session_key}")
        cached_map: Final = as_str_mapping(raw_cached) if raw_cached is not None else None
        restored_from_cache: Final = (
            ConversationAnonymizer.from_state_dict(
                cached_map,
                hmac_key=self._config.scope_hash_key,
                excluded_words=self._excluded_words(),
                gender_detector=self._gender_detector,
            )
            if cached_map is not None
            else None
        )

        with self._lock:
            existing: Final = self._session_anonymizers.get(session_key)
            if existing is not None:
                existing.allocator.block(blocked_values)
                self._session_last_seen[session_key] = time.time()
                return existing
            chosen: Final = (
                restored_from_cache
                if restored_from_cache is not None
                else ConversationAnonymizer(
                    blocked_values,
                    hmac_key=self._config.scope_hash_key,
                    excluded_words=self._excluded_words(),
                    gender_detector=self._gender_detector,
                )
            )
            chosen.allocator.block(blocked_values)
            self._session_anonymizers[session_key] = chosen
            self._session_last_seen[session_key] = time.time()
            return chosen

    async def persist_session_anonymizer(self, session_key: str, anonymizer: ConversationAnonymizer) -> None:
        with self._lock:
            self._session_last_seen[session_key] = time.time()
        if self._dual_cache is not None and self._config.session_map_ttl_seconds > 0:
            await self._dual_cache.async_set_cache(  # pyright: ignore[reportUnknownMemberType]  # DualCache method is untyped
                key=f"{_SESSION_CACHE_PREFIX}{session_key}",
                value=anonymizer.to_state_dict(),
                ttl=self._config.session_map_ttl_seconds,
            )

    def session_restore_map(self, session_key: str) -> Mapping[str, str]:
        if not session_key:
            return {}
        with self._lock:
            self.cleanup_sessions()
            anonymizer: Final = self._session_anonymizers.get(session_key)
            if anonymizer is None:
                return {}
            self._session_last_seen[session_key] = time.time()
            return anonymizer.restore_map()

    def check_pending_tool_notice(self, session_key: str, turn_key: str) -> bool:
        if not session_key:
            return False
        with self._lock:
            pending: Final = self._pending_tool_notices.get(session_key)
            if not turn_key or pending is None:
                return False
            if pending[0] == turn_key:
                return True
            self._pending_tool_notices.pop(session_key, None)
            return False

    def merge_tool_notice_fingerprints(
        self,
        session_key: str,
        turn_key: str,
        fingerprints: AbstractSet[bytes],
    ) -> frozenset[bytes]:
        if not turn_key or not session_key:
            return frozenset(fingerprints)
        with self._lock:
            pending: Final = self._pending_tool_notices.get(session_key)
            if pending is not None and pending[0] == turn_key:
                pending[1].update(fingerprints)
                return frozenset(pending[1])
            if fingerprints:
                stored: Final[set[bytes]] = set(fingerprints)  # mutable-ok: accumulates turn tool notice digests
                self._pending_tool_notices[session_key] = (turn_key, stored)
                return frozenset(stored)
            return frozenset()

    def finish_tool_notice(self, restore_map: RestoreMap) -> None:
        turn: Final = restore_map.notice_turn
        if turn is None:
            return
        session_key, turn_key, values = turn
        with self._lock:
            pending: Final = self._pending_tool_notices.get(session_key)
            if pending is not None and pending[0] == turn_key and frozenset(pending[1]) == values:
                self._pending_tool_notices.pop(session_key, None)

    def save_request_restore_map(
        self,
        data: dict[str, object],  # mutable-ok: ensures correlation ID exists in request metadata
        restore_map: RestoreMap,
        *,
        requested_stream: bool,
    ) -> tuple[tuple[str, ...], str]:
        keys: Final = self.candidate_restore_keys(data, create=True)
        now: Final = time.time()
        with self._lock:
            if requested_stream:
                s_key: Final = self.stream_request_key(data, create=True)
                if s_key:
                    self._stream_maps[s_key] = restore_map
                    self._stream_created_at[s_key] = now
                    self._stream_states.pop(s_key, None)
                else:
                    self._stream_fifo_queue.append(restore_map)
                return keys, s_key
            for rk in keys:
                self._restore_maps[rk] = restore_map
                self._restore_created_at[rk] = now
            return keys, ""

    def _inflight_keys(self, data: object, *, create: bool) -> tuple[str, ...]:
        cand: Final = self.candidate_restore_keys(data, create=create)
        s_key: Final = self.stream_request_key(data, create=False)
        if s_key and s_key not in cand:
            return (*cand, s_key)
        return cand

    def save_inflight_snapshot(
        self,
        data: dict[str, object],  # mutable-ok: ensures metadata correlation ID exists
        snapshot: InflightRequestSnapshot,
    ) -> tuple[str, ...]:
        keys: Final = self._inflight_keys(data, create=True)
        now: Final = time.time()
        with self._lock:
            for key in keys:
                self._inflight_snapshots[key] = snapshot
                self._inflight_created_at[key] = now
        return keys

    def get_inflight_snapshot(self, data: object) -> InflightRequestSnapshot | None:
        self.cleanup_stale_restore_maps()
        keys: Final = self._inflight_keys(data, create=False)
        with self._lock:
            for key in keys:
                snap = self._inflight_snapshots.get(key)
                if snap is not None:
                    return snap
        return None

    def clear_inflight_snapshot(self, data: object) -> None:
        keys: Final = self._inflight_keys(data, create=False)
        with self._lock:
            for key in keys:
                self._inflight_snapshots.pop(key, None)
                self._inflight_created_at.pop(key, None)

    def cache_deployment_profile(self, profile: DeploymentRecipientProfile) -> None:
        if not profile.deployment_id:
            return
        with self._lock:
            self._deployment_profiles[profile.deployment_id] = profile

    def lookup_deployment_profile(self, deployment_id: str) -> DeploymentRecipientProfile | None:
        if not deployment_id:
            return None
        with self._lock:
            return self._deployment_profiles.get(deployment_id)

    def _pop_from(
        self,
        data: object,
        store: dict[str, RestoreMap],  # mutable-ok: target map store
        timestamps: dict[str, float],  # mutable-ok: target timestamp store
    ) -> tuple[RestoreMap | None, tuple[str, ...], str]:
        self.cleanup_stale_restore_maps()
        keys: Final = self.candidate_restore_keys(data, create=False)
        with self._lock:
            matched_key: Final = next((rk for rk in keys if rk in store), "")
            matched_map: Final = store.pop(matched_key) if matched_key else None
            if matched_key:
                timestamps.pop(matched_key, None)
            for rk in keys:
                if rk != matched_key:
                    store.pop(rk, None)
                    timestamps.pop(rk, None)
            return matched_map, keys, matched_key

    def pop_client_restore_map(self, data: object) -> tuple[RestoreMap | None, tuple[str, ...], str]:
        return self._pop_from(data, self._restore_maps, self._restore_created_at)

    def drop_pending_restore_map(self, data: object) -> None:
        self.pop_client_restore_map(data)
        self.clear_inflight_snapshot(data)
        s_key: Final = self.stream_request_key(data, create=False)
        with self._lock:
            if s_key:
                self._stream_maps.pop(s_key, None)
                self._stream_created_at.pop(s_key, None)
                self._stream_states.pop(s_key, None)
        if is_str_keyed_dict(data):
            meta: Final = data.get("metadata")
            if is_str_keyed_dict(meta):
                meta.pop(self._config.restore_id_metadata_key, None)

    def get_or_create_stream_state(self, request_data: object) -> tuple[StreamRestoreState | None, str]:
        s_key: Final = self.stream_request_key(request_data, create=False)
        with self._lock:
            if s_key:
                rmap: Final = self._stream_maps.get(s_key)
                if not rmap:
                    return None, s_key
                existing: Final = self._stream_states.get(s_key)
                if existing is not None:
                    return existing, s_key
                created: Final = StreamRestoreState(restore_map=rmap)
                self._stream_states[s_key] = created
                return created, s_key
            if self._active_fifo_state is None and self._stream_fifo_queue:
                popped: Final = self._stream_fifo_queue.pop(0)
                if popped:
                    self._active_fifo_state = StreamRestoreState(restore_map=popped)
                    self._last_fifo_map = popped
            return self._active_fifo_state, ""

    def complete_stream_state(self, request_key: str) -> None:
        with self._lock:
            if request_key:
                self._stream_maps.pop(request_key, None)
                self._stream_created_at.pop(request_key, None)
                self._stream_states.pop(request_key, None)
            else:
                self._active_fifo_state = None

    def stream_restore_map_for_request(self, request_data: object) -> Mapping[str, str]:
        s_key: Final = self.stream_request_key(request_data, create=False)
        with self._lock:
            if s_key:
                return self._stream_maps.get(s_key) or {}
            if self._active_fifo_state is not None:
                return self._active_fifo_state.restore_map
            return self._last_fifo_map or {}
