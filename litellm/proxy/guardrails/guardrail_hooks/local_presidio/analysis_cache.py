from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError

from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.attribute_shapes import require_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.guardrails.gateway_placeholders import analysis_parts

from .config import AttachmentVision, LocalPresidioConfig
from .detector_metrics import cache_hit
from .models import DetectedEntity

_PACKED_SUFFIX: Final = ":chat:v1"
_RESULT: Final = TypeAdapter(tuple[float, tuple[DetectedEntity, ...]])


class _SyncCache(Protocol):
    def get_cache(self, *, key: str) -> object: ...

    def set_cache(self, *, key: str, value: Mapping[str, str], ttl: int) -> None: ...


class _ChunkBatch(Protocol):
    def batch_get_cache(self, *, keys: Sequence[str]) -> Sequence[object] | None: ...


class _BatchCache(Protocol):
    async def async_batch_get_cache(self, *, keys: Sequence[str], throttle_redis: bool) -> Sequence[object] | None: ...

    async def async_set_cache(self, *, key: str, value: str, ttl: int) -> None: ...


@dataclass(slots=True)
class OnnxAnalysis:
    cached: tuple[DetectedEntity, ...] | None = None
    completed: tuple[DetectedEntity, ...] | None = None
    chunks: AnalysisCache | None = None
    excluded: tuple[tuple[int, int], ...] = ()
    window_scope: AnalysisCache | None = None
    prefetched: tuple[str, tuple[DetectedEntity, ...]] | None = None
    supplements: tuple[DetectedEntity, ...] = ()
    qwen_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def pending(self) -> bool:
        return self.cached is None and self.prefetched is None

    @property
    def preferred_spans(self) -> Mapping[tuple[int, int, str], DetectedEntity]:
        rows: Final = self.cached if self.cached is not None else self.completed or ()
        return {(row.start, row.end, row.entity_type): row for row in (*rows, *self.supplements)}

    def record(self, entities: tuple[DetectedEntity, ...], *, qwen_ranges: tuple[tuple[int, int], ...] = ()) -> None:
        self.completed = entities
        self.qwen_ranges = qwen_ranges


class AnalysisCache:
    def __init__(
        self, cache: DualCache, config: LocalPresidioConfig, scope: str, *, join_scope: str | None = None
    ) -> None:
        self._backend: Final = cache
        self._config: Final = config
        self._scope: Final = scope
        self._cache: Final = require_attributes(cache, _BatchCache, "async_batch_get_cache", "async_set_cache")
        self._ttl: Final = config.session_map_ttl_seconds
        identity: Final = scope if join_scope is None else join_scope
        self.join_scope: Final = identity if scope and self._ttl > 0 and not config.default_no_retention else ""
        context: Final = json.dumps(
            (
                scope,
                config.entities,
                config.detect_address,
                self._ttl,
                config.remote_analyzer_url,
                config.remote_analyzer_version,
                config.remote_analyzer_chunk_chars,
                config.remote_analyzer_api_key,
                config.policy_version,
            )
        ).encode()
        self._key: Final = hmac.digest(config.scope_hash_key, b"onnx:v1:" + context, "sha256")

    @cached_property
    def window_headers(self) -> Mapping[str, str]:
        if not self._scope or self._ttl <= 0 or self._config.default_no_retention:
            return {}
        return {
            "X-Presidio-Cache-Scope": hmac.digest(self._key, b"model-windows:v1", "sha256").hex(),
            "X-Presidio-Cache-TTL": str(min(self._ttl, 600)),
        }

    def cache_key(self, text: str) -> str:
        parts: Final = tuple(analysis_parts(text))
        material: Final = (
            (text, parts) if len(parts) > 1 and len(text) > self._config.remote_analyzer_chunk_chars else parts
        )
        payload: Final = json.dumps(material, ensure_ascii=False).encode("utf-8", "surrogatepass")
        return "local_presidio:onnx:" + hmac.digest(self._key, payload, "sha256").hex()

    def llm_key(self, text: str, endpoint: str, model: str, adapter: str) -> str:
        payload: Final = json.dumps((adapter, endpoint, model, text), ensure_ascii=False).encode(
            "utf-8", "surrogatepass"
        )
        return "local_presidio:llm:v1:" + hmac.digest(self._key, payload, "sha256").hex()

    @property
    def vision_ttl(self) -> int:
        return self._ttl if self.join_scope else 0

    def vision_key(self, png: bytes, text: str, endpoint: AttachmentVision, categories: Mapping[str, str]) -> str:
        # Bind offsets to both the pixels sent to the model and the exact local OCR transcript.
        payload: Final = json.dumps(
            (
                "vision:v2",
                endpoint.base_url,
                endpoint.endpoint_scope,
                endpoint.model,
                endpoint.api_key.get_secret_value(),
                tuple(categories.items()),
                hashlib.sha256(png).hexdigest(),
                text,
            )
        ).encode()
        return "local_presidio:vision:v1:" + hmac.digest(self._key, payload, "sha256").hex()

    @cached_property
    def _field_chunks(self) -> AnalysisCache:
        return AnalysisCache(self._backend, self._config, f"field-chunks:v1:{self._scope}")

    def for_field(self, text: str, analysis: OnnxAnalysis) -> OnnxAnalysis:
        if analysis.cached is not None:
            return analysis
        # Chunk workers cannot distinguish a trusted placeholder from a literal in the request context.
        if "[" in text and any(not isinstance(part, str) for part in analysis_parts(text)):
            return analysis
        chunks: Final = self._field_chunks if len(text) > self._config.remote_analyzer_chunk_chars else None
        return OnnxAnalysis(chunks=chunks, window_scope=self)

    def _signature(self, key: str, payload: str) -> str:
        return hmac.digest(self._key, (key + payload).encode("utf-8", "surrogatepass"), "sha256").hex()

    def _read(self, key: str, value: object) -> OnnxAnalysis:
        if not isinstance(value, str):
            return OnnxAnalysis()
        signature, _, payload = value.partition(":")
        if not signature.isascii() or not hmac.compare_digest(signature, self._signature(key, payload)):
            return OnnxAnalysis()
        try:
            expires, entities = _RESULT.validate_json(payload)
        except ValidationError:
            return OnnxAnalysis()

        return OnnxAnalysis(cached=entities) if time.time() < expires else OnnxAnalysis()

    async def load(self, texts: Sequence[str], *, dialogue: frozenset[str] = frozenset()) -> Mapping[str, OnnxAnalysis]:
        standalone: Final = {text: self.cache_key(text) for text in texts}
        packed: Final = {text: key + _PACKED_SUFFIX for text, key in standalone.items() if text in dialogue}
        keys: Final = [*standalone.values(), *packed.values()]
        values: Final = await self._cache.async_batch_get_cache(keys=keys, throttle_redis=False)
        if values is None or len(values) != len(keys):
            return {text: OnnxAnalysis() for text in texts}
        rows: Final = {key: self._read(key, value) for key, value in zip(keys, values, strict=True)}
        loaded: Final = {
            text: rows[key] if rows[key].cached is not None or text not in packed else rows[packed[text]]
            for text, key in standalone.items()
        }
        cache_hit("onnx", count=sum(row.cached is not None for row in loaded.values()))
        return loaded

    def _encode(self, key: str, entities: tuple[DetectedEntity, ...]) -> str:
        payload: Final = _RESULT.dump_json((time.time() + self._ttl, entities)).decode()
        return self._signature(key, payload) + ":" + payload

    def load_chunk(self, key: str) -> tuple[DetectedEntity, ...] | None:
        cache: Final = require_attributes(self._backend, _SyncCache, "get_cache", "set_cache")
        stored: Final = as_str_mapping(cache.get_cache(key=key))
        return self._read(key, stored.get("signed")).cached if stored else None

    def load_chunks(self, keys: Sequence[str]) -> Mapping[str, tuple[DetectedEntity, ...]]:
        unique: Final = list(dict.fromkeys(keys))
        if len(unique) < 2 or not hasattr(self._backend, "batch_get_cache"):
            return {key: rows for key in unique if (rows := self.load_chunk(key)) is not None}
        cache: Final = require_attributes(self._backend, _ChunkBatch, "batch_get_cache")
        values: Final = cache.batch_get_cache(keys=unique)
        if values is None or len(values) != len(unique):
            return {}
        hits: Final[dict[str, tuple[DetectedEntity, ...]]] = {}  # mutable-ok: verify each signed entry separately
        for key, value in zip(unique, values, strict=True):
            stored = as_str_mapping(value)
            if stored and (rows := self._read(key, stored.get("signed")).cached) is not None:
                hits[key] = rows
        return hits

    def save_chunk(self, key: str, entities: tuple[DetectedEntity, ...]) -> None:
        cache: Final = require_attributes(self._backend, _SyncCache, "get_cache", "set_cache")
        cache.set_cache(key=key, value={"signed": self._encode(key, entities)}, ttl=self._ttl)

    async def save(self, text: str, entities: tuple[DetectedEntity, ...], *, packed: bool = False) -> None:
        key: Final = self.cache_key(text) + (_PACKED_SUFFIX if packed else "")
        await self._cache.async_set_cache(key=key, value=self._encode(key, entities), ttl=self._ttl)
