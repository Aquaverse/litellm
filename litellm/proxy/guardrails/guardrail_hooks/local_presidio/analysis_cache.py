from __future__ import annotations

import hmac
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError

from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.attribute_shapes import require_attributes
from litellm.proxy.guardrails.gateway_placeholders import analysis_parts

from .config import LocalPresidioConfig
from .models import DetectedEntity, SpanTuple


@dataclass(frozen=True, slots=True)
class CheckedText:
    language: str
    spans: tuple[SpanTuple, ...]
    rule_count: int
    semantic_count: int


_CHECKED: Final = TypeAdapter(tuple[float, CheckedText])
_RESULT: Final = TypeAdapter(tuple[float, tuple[DetectedEntity, ...]])


class _BatchCache(Protocol):
    async def async_batch_get_cache(self, *, keys: Sequence[str], throttle_redis: bool) -> Sequence[object] | None: ...

    async def async_set_cache(self, *, key: str, value: str, ttl: int) -> None: ...


@dataclass(slots=True)
class OnnxAnalysis:
    cached: tuple[DetectedEntity, ...] | None = None
    completed: tuple[DetectedEntity, ...] | None = None
    checked: CheckedText | None = None

    def record(self, entities: tuple[DetectedEntity, ...]) -> None:
        self.completed = entities


class AnalysisCache:
    def __init__(
        self, cache: DualCache, config: LocalPresidioConfig, scope: str, *, reuse_checks: bool = False
    ) -> None:
        self.reuse_checks: Final = reuse_checks
        self._cache: Final = require_attributes(cache, _BatchCache, "async_batch_get_cache", "async_set_cache")
        self._ttl: Final = config.session_map_ttl_seconds
        context: Final = json.dumps(
            (
                scope,
                config.entities,
                config.detect_address,
                self._ttl,
                config.remote_analyzer_url,
                config.remote_analyzer_chunk_chars,
                config.remote_analyzer_api_key,
                config.policy_version,
            )
        ).encode()
        settings: Final = (
            config.fingerprint(),
            config.dual_check_enabled,
            config.min_confidence_threshold,
            config.semantic_classifier_mode,
            config.analyzer_config_path,
            config.public_persons_path,
            sorted(config.extra_excluded_words),
            sorted(config.extra_zh_address_excluded_words),
            sorted(config.extra_zh_person_excluded_words),
        )
        prefix: Final = b"user:v1:" + json.dumps(settings).encode() if reuse_checks else b"onnx:v1:"
        self._key: Final = hmac.digest(config.scope_hash_key, prefix + context, "sha256")

    def cache_key(self, text: str) -> str:
        payload: Final = json.dumps(tuple(analysis_parts(text)), ensure_ascii=False).encode("utf-8", "surrogatepass")
        return "local_presidio:onnx:" + hmac.digest(self._key, payload, "sha256").hex()

    def _signature(self, key: str, payload: str) -> str:
        return hmac.digest(self._key, (key + payload).encode("utf-8", "surrogatepass"), "sha256").hex()

    def _read(self, key: str, value: object) -> OnnxAnalysis:
        if not isinstance(value, str):
            return OnnxAnalysis()
        signature, _, payload = value.partition(":")
        if not signature.isascii() or not hmac.compare_digest(signature, self._signature(key, payload)):
            return OnnxAnalysis()
        try:
            if self.reuse_checks:
                deadline, checked = _CHECKED.validate_json(payload)
                return OnnxAnalysis(checked=checked) if time.time() < deadline else OnnxAnalysis()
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

    async def save(self, text: str, entities: tuple[DetectedEntity, ...] | CheckedText) -> None:
        key: Final = self.cache_key(text)
        expires: Final = time.time() + self._ttl
        payload: Final = (
            _CHECKED.dump_json((expires, entities))
            if isinstance(entities, CheckedText)
            else _RESULT.dump_json((expires, entities))
        ).decode()
        await self._cache.async_set_cache(key=key, value=self._signature(key, payload) + ":" + payload, ttl=self._ttl)
