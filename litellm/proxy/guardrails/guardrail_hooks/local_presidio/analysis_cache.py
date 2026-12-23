from __future__ import annotations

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

from .config import LocalPresidioConfig
from .models import DetectedEntity

_RESULT: Final = TypeAdapter(tuple[float, tuple[DetectedEntity, ...]])


class _SyncCache(Protocol):
    def get_cache(self, *, key: str) -> object: ...

    def set_cache(self, *, key: str, value: Mapping[str, str], ttl: int) -> None: ...


class _BatchCache(Protocol):
    async def async_batch_get_cache(self, *, keys: Sequence[str], throttle_redis: bool) -> Sequence[object] | None: ...

    async def async_set_cache(self, *, key: str, value: str, ttl: int) -> None: ...


@dataclass(slots=True)
class OnnxAnalysis:
    cached: tuple[DetectedEntity, ...] | None = None
    completed: tuple[DetectedEntity, ...] | None = None
    chunks: AnalysisCache | None = None
    excluded: tuple[tuple[int, int], ...] = ()

    def record(self, entities: tuple[DetectedEntity, ...]) -> None:
        self.completed = entities


class AnalysisCache:
    def __init__(self, cache: DualCache, config: LocalPresidioConfig, scope: str) -> None:
        self._backend: Final = cache
        self._config: Final = config
        self._scope: Final = scope
        self._cache: Final = require_attributes(cache, _BatchCache, "async_batch_get_cache", "async_set_cache")
        self._ttl: Final = config.session_map_ttl_seconds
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

    def cache_key(self, text: str) -> str:
        parts: Final = tuple(analysis_parts(text))
        material: Final = (
            (text, parts) if len(parts) > 1 and len(text) > self._config.remote_analyzer_chunk_chars else parts
        )
        payload: Final = json.dumps(material, ensure_ascii=False).encode("utf-8", "surrogatepass")
        return "local_presidio:onnx:" + hmac.digest(self._key, payload, "sha256").hex()

    @cached_property
    def _field_chunks(self) -> AnalysisCache:
        return AnalysisCache(self._backend, self._config, f"field-chunks:v1:{self._scope}")

    def for_field(self, text: str, analysis: OnnxAnalysis) -> OnnxAnalysis:
        if analysis.cached is not None or len(text) <= self._config.remote_analyzer_chunk_chars:
            return analysis
        # Chunk workers cannot distinguish a trusted placeholder from a literal in the request context.
        if "[" in text and any(not isinstance(part, str) for part in analysis_parts(text)):
            return analysis
        return OnnxAnalysis(chunks=self._field_chunks)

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

    async def load(self, texts: Sequence[str]) -> Mapping[str, OnnxAnalysis]:
        keys: Final = [self.cache_key(text) for text in texts]
        values: Final = await self._cache.async_batch_get_cache(keys=keys, throttle_redis=False)
        if values is None or len(values) != len(keys):
            return {text: OnnxAnalysis() for text in texts}
        return {text: self._read(key, value) for text, key, value in zip(texts, keys, values, strict=True)}

    def _encode(self, key: str, entities: tuple[DetectedEntity, ...]) -> str:
        payload: Final = _RESULT.dump_json((time.time() + self._ttl, entities)).decode()
        return self._signature(key, payload) + ":" + payload

    def load_chunk(self, key: str) -> tuple[DetectedEntity, ...] | None:
        cache: Final = require_attributes(self._backend, _SyncCache, "get_cache", "set_cache")
        stored: Final = as_str_mapping(cache.get_cache(key=key))
        return self._read(key, stored.get("signed")).cached if stored else None

    def save_chunk(self, key: str, entities: tuple[DetectedEntity, ...]) -> None:
        cache: Final = require_attributes(self._backend, _SyncCache, "get_cache", "set_cache")
        cache.set_cache(key=key, value={"signed": self._encode(key, entities)}, ttl=self._ttl)

    async def save(self, text: str, entities: tuple[DetectedEntity, ...]) -> None:
        key: Final = self.cache_key(text)
        await self._cache.async_set_cache(key=key, value=self._encode(key, entities), ttl=self._ttl)
