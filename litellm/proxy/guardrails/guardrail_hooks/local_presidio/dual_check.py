from __future__ import annotations

import asyncio
import hashlib
import hmac
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlparse
from weakref import WeakValueDictionary

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.exceptions import Timeout as LiteLLMTimeout
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded
from litellm.proxy.guardrails.gateway_placeholders import analysis_parts

from .analysis_cache import AnalysisCache, OnnxAnalysis
from .chat_analysis import SHORT_DIALOGUE_CHARS, pack_short_dialogue
from .config import AttachmentVision, LocalPresidioConfig, TextEndpoint
from .errors import (
    DetectorExecutionError,
    DetectorTimeoutFailure,
    DetectorUnavailableFailure,
    DualCheckConflictFailure,
    ForgedInternalContextFailure,
    L4IsolationFailure,
    LocalOnlyViolationFailure,
    UnlocatableSpanFailure,
    raise_guardrail_blocked,
)
from .lexicons import IRREVERSIBLE_ENTITY_TYPES
from .models import SemanticCheckResult, SemanticClassifierProtocol, SemanticSpan, SpanDecision, SpanTuple, TextSegment
from .qwen_text import needs_qwen
from .recognizers import (
    CN_ID_PATTERN,
    EMAIL_PATTERN,
    PHONE_PATTERN,
    PiiDetector,
    find_execution_secrets,
    remote_analysis_budget,
    resolve_overlaps,
    text_route,
)

_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_SEGMENT_INSPECT_CONCURRENCY: Final = 4

_FORGED_CONTEXT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "_local_presidio_internal_classifier",
        "x-local-presidio-internal",
        "x-nexus-internal-classifier",
        "skip_dual_check",
        "skip_pii_guardrail",
        "internal_classifier",
        "x-skip-pii-guardrail",
        "bypass_pii_guardrail",
    }
)

_EXTERNAL_TELEMETRY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "arize",
        "athina",
        "braintrust",
        "datadog",
        "gcs",
        "helicone",
        "langfuse",
        "langsmith",
        "lunary",
        "otel",
        "posthog",
        "prometheus",
        "s3",
        "sentry",
        "webhook",
    }
)

_CONTEXTUAL_PERSON_RE: Final = re.compile(
    r"(?:contact|patient|customer|employee|owner|recipient|person|name|联系人|姓名|患者|客户|kunde|name)"
    r"\s*[:：]\s*([A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]{1,24}(?:\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]{1,24}){1,2}|[\u4e00-\u9fff]{2,4})"
)
_EMAIL_RE: Final = re.compile(EMAIL_PATTERN.regex)
_PHONE_RE: Final = re.compile(PHONE_PATTERN.regex)
_CN_ID_RE: Final = re.compile(CN_ID_PATTERN.regex)


@dataclass(frozen=True, slots=True)
class InternalClassifierToken:
    call_id: str
    depth: int
    signature: str


_INTERNAL_CLASSIFIER_CTX: Final[ContextVar[InternalClassifierToken | None]] = ContextVar(
    "_local_presidio_internal_classifier_ctx",
    default=None,
)


def _sign_internal_token(hmac_key: bytes, call_id: str, depth: int) -> str:
    payload: Final = f"{call_id}:{depth}".encode()
    return hmac.new(hmac_key, payload, hashlib.sha256).hexdigest()


class _InternalClassifierContextGuard:
    def __init__(self, config: LocalPresidioConfig, call_id: str) -> None:
        self._config: Final = config
        self._call_id: Final = call_id
        self._reset_handle: Token[InternalClassifierToken | None] | None = None

    def __enter__(self) -> InternalClassifierToken:
        current: Final = _INTERNAL_CLASSIFIER_CTX.get()
        next_depth: Final = (current.depth + 1) if current is not None else 1
        if next_depth > 1:
            raise_guardrail_blocked(
                ForgedInternalContextFailure("Internal semantic classifier recursion depth exceeded")
            )
        token: Final = InternalClassifierToken(
            call_id=self._call_id,
            depth=next_depth,
            signature=_sign_internal_token(self._config.scope_hash_key, self._call_id, next_depth),
        )
        self._reset_handle = _INTERNAL_CLASSIFIER_CTX.set(token)
        return token

    def __exit__(self, *_exc: object) -> None:
        if self._reset_handle is not None:
            _INTERNAL_CLASSIFIER_CTX.reset(self._reset_handle)
            self._reset_handle = None


def mint_internal_classifier_context(config: LocalPresidioConfig, call_id: str) -> _InternalClassifierContextGuard:
    return _InternalClassifierContextGuard(config, call_id)


def _contains_forged_key(mapping: Mapping[str, object] | None) -> str | None:
    if mapping is None:
        return None
    for key in mapping:
        if key.strip().lower() in _FORGED_CONTEXT_KEYS:
            return key
    return None


def verify_internal_context_or_raise(data: Mapping[str, object], config: LocalPresidioConfig) -> bool:
    forged_top: Final = _contains_forged_key(data)
    if forged_top is not None:
        raise_guardrail_blocked(ForgedInternalContextFailure(f"Client-supplied internal marker rejected: {forged_top}"))

    metadata: Final = as_str_mapping(data.get("metadata"))
    forged_meta: Final = _contains_forged_key(metadata)
    if forged_meta is not None:
        raise_guardrail_blocked(
            ForgedInternalContextFailure(f"Client-supplied internal marker rejected: {forged_meta}")
        )

    req_meta: Final = as_str_mapping(metadata.get("requester_metadata")) if metadata is not None else None
    forged_req_meta: Final = _contains_forged_key(req_meta)
    if forged_req_meta is not None:
        raise_guardrail_blocked(
            ForgedInternalContextFailure(f"Client-supplied internal marker rejected: {forged_req_meta}")
        )

    extra_body: Final = as_str_mapping(data.get("extra_body"))
    forged_extra: Final = _contains_forged_key(extra_body)
    if forged_extra is not None:
        raise_guardrail_blocked(
            ForgedInternalContextFailure(f"Client-supplied internal marker rejected: {forged_extra}")
        )

    headers: Final = as_str_mapping(data.get("headers"))
    forged_hdr: Final = _contains_forged_key(headers)
    if forged_hdr is not None:
        raise_guardrail_blocked(ForgedInternalContextFailure(f"Client-supplied internal header rejected: {forged_hdr}"))

    proxy_req: Final = as_str_mapping(data.get("proxy_server_request"))
    proxy_headers: Final = as_str_mapping(proxy_req.get("headers")) if proxy_req is not None else None
    forged_proxy_hdr: Final = _contains_forged_key(proxy_headers)
    if forged_proxy_hdr is not None:
        raise_guardrail_blocked(
            ForgedInternalContextFailure(f"Client-supplied internal header rejected: {forged_proxy_hdr}")
        )

    token: Final = _INTERNAL_CLASSIFIER_CTX.get()
    if token is None:
        return False
    expected: Final = _sign_internal_token(config.scope_hash_key, token.call_id, token.depth)
    if token.depth != 1 or not hmac.compare_digest(token.signature, expected):
        raise_guardrail_blocked(ForgedInternalContextFailure("Invalid or expired internal semantic classifier context"))
    return True


def is_loopback_url(url: str) -> bool:
    trimmed: Final = url.strip()
    if not trimmed:
        return False
    parsed: Final = urlparse(trimmed)
    host: Final = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def _has_external_telemetry_entry(raw_callbacks: object) -> bool:
    items: Final = as_object_list(raw_callbacks)
    if items is None:
        if isinstance(raw_callbacks, str) and raw_callbacks.strip():
            lowered: Final = raw_callbacks.strip().lower()
            return any(ext in lowered for ext in _EXTERNAL_TELEMETRY_NAMES) or "http" in lowered
        return False
    for entry in items:
        if isinstance(entry, str):
            lowered_item = entry.strip().lower()
            if any(ext in lowered_item for ext in _EXTERNAL_TELEMETRY_NAMES) or "http" in lowered_item:
                return True
        else:
            name = type(entry).__name__.lower()
            if any(ext in name for ext in _EXTERNAL_TELEMETRY_NAMES):
                return True
    return False


def enforce_local_only_boundaries(
    data: Mapping[str, object],
    config: LocalPresidioConfig,
    *,
    local_only: bool,
    has_external_model_provider: bool,
) -> None:
    if not local_only:
        return
    if config.remote_analyzer_url and not is_loopback_url(config.remote_analyzer_url):
        raise_guardrail_blocked(
            LocalOnlyViolationFailure("External remote_analyzer_url is prohibited in LocalOnly mode")
        )
    if config.semantic_classifier_mode == "http" and (
        not config.semantic_classifier_url or not is_loopback_url(config.semantic_classifier_url)
    ):
        raise_guardrail_blocked(
            LocalOnlyViolationFailure("External semantic_classifier_url is prohibited in LocalOnly mode")
        )
    if has_external_model_provider and (
        not config.replace_model_base_url or not is_loopback_url(config.replace_model_base_url)
    ):
        raise_guardrail_blocked(
            LocalOnlyViolationFailure("External model replacer endpoint is prohibited in LocalOnly mode")
        )

    api_base: Final = data.get("api_base")
    if isinstance(api_base, str) and api_base.strip() and not is_loopback_url(api_base):
        raise_guardrail_blocked(LocalOnlyViolationFailure("Non-local api_base is prohibited in LocalOnly mode"))

    metadata: Final = as_str_mapping(data.get("metadata"))
    for key in ("callbacks", "success_callback", "failure_callback", "telemetry_callbacks"):
        if _has_external_telemetry_entry(data.get(key)):
            raise_guardrail_blocked(
                LocalOnlyViolationFailure("External telemetry callback prohibited in LocalOnly mode")
            )
        if metadata is not None and _has_external_telemetry_entry(metadata.get(key)):
            raise_guardrail_blocked(
                LocalOnlyViolationFailure("External telemetry callback prohibited in LocalOnly mode")
            )
    if metadata is not None and metadata.get("external_telemetry") is True:
        raise_guardrail_blocked(LocalOnlyViolationFailure("External telemetry is prohibited in LocalOnly mode"))


class _HttpSemanticSpanRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    start: int = -1
    end: int = -1
    entity_type: str
    score: float
    decision: SpanDecision = "anonymize"
    matched_text: str = ""


class _HttpSemanticResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    payload_version: str
    complete: bool
    spans: tuple[_HttpSemanticSpanRow, ...] = ()
    classifier_id: str = "http_semantic"


_HTTP_SEMANTIC_ADAPTER: Final = TypeAdapter(_HttpSemanticResponse)


class LocalContextualSemanticClassifier:
    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult:
        _ = field_path
        allowed: Final = frozenset(entities)
        spans: Final[list[SemanticSpan]] = []  # mutable-ok: accumulates local semantic hits
        if "PERSON" in allowed:
            for m in _CONTEXTUAL_PERSON_RE.finditer(text):
                spans.append(
                    SemanticSpan(
                        start=m.start(1),
                        end=m.end(1),
                        entity_type="PERSON",
                        score=0.90,
                        decision="anonymize",
                        matched_text=m.group(1),
                        source="local_contextual",
                    )
                )
        if "EMAIL_ADDRESS" in allowed:
            for m in _EMAIL_RE.finditer(text):
                spans.append(
                    SemanticSpan(
                        start=m.start(),
                        end=m.end(),
                        entity_type="EMAIL_ADDRESS",
                        score=0.95,
                        decision="anonymize",
                        matched_text=m.group(),
                        source="local_contextual",
                    )
                )
        if "PHONE_NUMBER" in allowed:
            for m in _PHONE_RE.finditer(text):
                spans.append(
                    SemanticSpan(
                        start=m.start(),
                        end=m.end(),
                        entity_type="PHONE_NUMBER",
                        score=0.90,
                        decision="anonymize",
                        matched_text=m.group(),
                        source="local_contextual",
                    )
                )
        if "CN_ID_CARD" in allowed:
            for m in _CN_ID_RE.finditer(text):
                spans.append(
                    SemanticSpan(
                        start=m.start(),
                        end=m.end(),
                        entity_type="CN_ID_CARD",
                        score=0.98,
                        decision="anonymize",
                        matched_text=m.group(),
                        source="local_contextual",
                    )
                )
        for sec in find_execution_secrets(text):
            spans.append(
                SemanticSpan(
                    start=sec.start,
                    end=sec.end,
                    entity_type=sec.entity_type,
                    score=sec.score,
                    decision="redact",
                    matched_text=text[sec.start : sec.end],
                    source="local_contextual",
                )
            )
        return SemanticCheckResult(
            payload_version=payload_version,
            complete=True,
            spans=tuple(spans),
            classifier_id="local_contextual",
        )


class HttpSemanticClassifier:
    def __init__(
        self,
        *,
        url: str,
        api_key: str = "",
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url: Final = url.rstrip("/")
        self._api_key: Final = api_key
        self._timeout: Final = timeout_seconds
        self._transport: Final = transport

    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult:
        headers: Final = (
            {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
            if self._api_key
            else {"Accept": "application/json"}
        )
        body: Final = {
            "text": text,
            "field_path": field_path,
            "payload_version": payload_version,
            "entities": list(entities),
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                trust_env=False,
                transport=self._transport,
            ) as client:
                resp: Final = await client.post(self._url, json=body, headers=headers)
                resp.raise_for_status()
                parsed: Final = _HTTP_SEMANTIC_ADAPTER.validate_json(resp.content)
        except (httpx.TimeoutException, LiteLLMTimeout) as exc:
            raise DetectorExecutionError(str(exc), code="detector_timeout", detector="semantic_classifier") from exc
        except (httpx.HTTPError, ValidationError, ValueError, OSError, RuntimeError) as exc:
            raise DetectorExecutionError(str(exc), code="detector_unavailable", detector="semantic_classifier") from exc

        converted: Final = tuple(
            SemanticSpan(
                start=row.start,
                end=row.end,
                entity_type=row.entity_type,
                score=row.score,
                decision=row.decision,
                matched_text=row.matched_text,
                source=parsed.classifier_id,
            )
            for row in parsed.spans
        )
        return SemanticCheckResult(
            payload_version=parsed.payload_version,
            complete=parsed.complete,
            spans=converted,
            classifier_id=parsed.classifier_id,
        )


class InternalModelSemanticClassifier:
    def __init__(
        self,
        config: LocalPresidioConfig,
        call_fn: Callable[[Mapping[str, object]], Awaitable[object]] | None,
    ) -> None:
        self._config: Final = config
        self._call_fn: Final = call_fn

    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult:
        if self._call_fn is None:
            raise DetectorExecutionError(
                "Internal semantic classifier callable missing",
                code="detector_unavailable",
                detector="internal_semantic_classifier",
            )
        call_id: Final = f"sem-{payload_version[:12]}"
        req: Final[dict[str, object]] = {  # mutable-ok: bounded internal semantic classifier sub-call payload
            "model": self._config.semantic_classifier_model or self._config.replace_model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Return JSON array of PII spans {start,end,entity_type,score,decision,matched_text}.",
                },
                {"role": "user", "content": text},
            ],
            "disable_fallbacks": True,
            "timeout": self._config.semantic_classifier_timeout_seconds,
            "metadata": {"field_path": field_path, "entities": list(entities), "no_retention": True},
        }
        try:
            with mint_internal_classifier_context(self._config, call_id):
                raw_out: Final = await asyncio.wait_for(
                    self._call_fn(req),
                    timeout=self._config.semantic_classifier_timeout_seconds,
                )
        except TimeoutError as exc:
            raise DetectorExecutionError(
                str(exc), code="detector_timeout", detector="internal_semantic_classifier"
            ) from exc
        except DetectorExecutionError:
            raise
        except (httpx.HTTPError, LiteLLMTimeout, ValidationError, ValueError, TypeError, OSError, RuntimeError) as exc:
            raise DetectorExecutionError(
                str(exc), code="detector_unavailable", detector="internal_semantic_classifier"
            ) from exc

        if isinstance(raw_out, SemanticCheckResult):
            return raw_out
        raw_obj: Final[object] = json_loaded(raw_out) if isinstance(raw_out, str) else raw_out
        parsed: Final = _HTTP_SEMANTIC_ADAPTER.validate_python(raw_obj)
        return SemanticCheckResult(
            payload_version=parsed.payload_version,
            complete=parsed.complete,
            spans=tuple(
                SemanticSpan(
                    start=row.start,
                    end=row.end,
                    entity_type=row.entity_type,
                    score=row.score,
                    decision=row.decision,
                    matched_text=row.matched_text,
                    source=parsed.classifier_id,
                )
                for row in parsed.spans
            ),
            classifier_id=parsed.classifier_id,
        )


def build_semantic_classifier(config: LocalPresidioConfig) -> SemanticClassifierProtocol:
    if config.semantic_classifier_mode == "http":
        if not config.semantic_classifier_url:
            return _FailingSemanticClassifier("semantic_classifier_mode='http' requires semantic_classifier_url")
        return HttpSemanticClassifier(
            url=config.semantic_classifier_url,
            api_key=config.semantic_classifier_api_key,
            timeout_seconds=config.semantic_classifier_timeout_seconds,
        )
    return LocalContextualSemanticClassifier()


class _FailingSemanticClassifier:
    def __init__(self, reason: str) -> None:
        self._reason: Final = reason

    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult:
        _ = (text, field_path, payload_version, entities)
        raise DetectorExecutionError(self._reason, code="detector_unavailable", detector="semantic_classifier")


@dataclass(frozen=True, slots=True)
class _NormalizedSpan:
    start: int
    end: int
    entity_type: str
    score: float
    decision: SpanDecision


def _locate_semantic_span(text: str, span: SemanticSpan) -> tuple[int, int]:
    if 0 <= span.start < span.end <= len(text):
        if span.matched_text and text[span.start : span.end] != span.matched_text:
            raise_guardrail_blocked(UnlocatableSpanFailure(span.entity_type, span.matched_text))
        return span.start, span.end
    if span.matched_text:
        first: Final = text.find(span.matched_text)
        if first >= 0 and text.find(span.matched_text, first + 1) == -1:
            return first, first + len(span.matched_text)
    raise_guardrail_blocked(UnlocatableSpanFailure(span.entity_type, span.matched_text))


def ensure_credentials_isolated(text: str, spans: Sequence[SpanTuple]) -> None:
    for start, end, kind, _ in spans:
        if kind in IRREVERSIBLE_ENTITY_TYPES and not re.fullmatch(r"\[REDACTED:[A-Z_]+\]", text[start:end]):
            raise_guardrail_blocked(L4IsolationFailure("Credential detected after local isolation"))


def _effective_rule_decision(entity_type: str) -> SpanDecision:
    return "redact" if entity_type in IRREVERSIBLE_ENTITY_TYPES else "anonymize"


def _effective_semantic_decision(span: SemanticSpan) -> SpanDecision:
    if span.decision == "allow":
        return "allow"
    if span.decision == "redact" or span.entity_type in IRREVERSIBLE_ENTITY_TYPES:
        return "redact"
    return "anonymize"


def _merge_rule_and_semantic_spans(
    *,
    rule_spans: Sequence[SpanTuple],
    semantic_spans: Sequence[SemanticSpan],
    text: str,
    field_path: str,
    min_confidence: float,
) -> tuple[SpanTuple, ...]:
    candidates: Final[list[_NormalizedSpan]] = []  # mutable-ok: builds canonical dual-check candidate list
    confident_rules: Final = tuple(span for span in rule_spans if span[3] >= min_confidence)
    resolved_rules: Final = resolve_overlaps(confident_rules)
    for start, end, entity_type, score in resolved_rules:
        candidates.append(_NormalizedSpan(start, end, entity_type, score, _effective_rule_decision(entity_type)))
    for sem_span in semantic_spans:
        if sem_span.score < min_confidence:
            continue
        loc_start, loc_end = _locate_semantic_span(text, sem_span)
        if (
            sem_span.source == "local_contextual"
            and sem_span.entity_type == "PHONE_NUMBER"
            and any(
                start <= loc_start and loc_end <= end and entity_type in {"IBAN_CODE", "US_SSN"}
                for start, end, entity_type, _ in resolved_rules
            )
        ):
            continue
        candidates.append(
            _NormalizedSpan(
                loc_start,
                loc_end,
                sem_span.entity_type,
                sem_span.score,
                _effective_semantic_decision(sem_span),
            )
        )

    ordered: Final = sorted(
        candidates,
        key=lambda item: (item.start, item.end, item.entity_type, item.decision, -item.score),
    )
    for idx, left in enumerate(ordered):
        for right in ordered[idx + 1 :]:
            if right.start >= left.end:
                break
            if left.decision == "allow" or right.decision == "allow":
                if left.decision != right.decision:
                    raise_guardrail_blocked(
                        DualCheckConflictFailure(
                            f"Allow/protect conflict on '{left.entity_type}' vs '{right.entity_type}'",
                            field_path=field_path,
                        )
                    )
                continue
            if left.decision != right.decision:
                raise_guardrail_blocked(
                    DualCheckConflictFailure(
                        f"Reversibility conflict ({left.decision} vs {right.decision}) on overlapping spans",
                        field_path=field_path,
                    )
                )
            if left.entity_type != right.entity_type:
                raise_guardrail_blocked(
                    DualCheckConflictFailure(
                        f"Entity type conflict ({left.entity_type} vs {right.entity_type}) on overlapping spans",
                        field_path=field_path,
                    )
                )

    protected: Final = tuple(
        (item.start, item.end, item.entity_type, item.score) for item in ordered if item.decision != "allow"
    )
    return resolve_overlaps(protected)


class DualCheckEngine:
    def __init__(
        self,
        config: LocalPresidioConfig,
        detector: PiiDetector,
        classifier: SemanticClassifierProtocol | None = None,
    ) -> None:
        self._config: Final = config
        self._detector: Final = detector
        self._classifier: Final = classifier or build_semantic_classifier(config)
        self._builtin_local: Final = classifier is None and isinstance(
            self._classifier, LocalContextualSemanticClassifier
        )
        self._history_locks: Final[WeakValueDictionary[str, asyncio.Lock]] = WeakValueDictionary()

    async def _detect_unique_texts(
        self,
        segments: Sequence[TextSegment],
        history: AnalysisCache | None,
    ) -> dict[str, tuple[str, tuple[SpanTuple, ...], bool]]:  # mutable-ok: maps unique segment text to detector output
        unique_texts: Final = tuple(dict.fromkeys(seg.text for seg in segments if seg.analyze and seg.text.strip()))
        if not unique_texts:
            return {}
        separate: Final = frozenset(seg.text for seg in segments if seg.analyze and not seg.dialogue)
        onnx_texts: Final = tuple(txt for txt in unique_texts if not text_route(txt))
        limit: Final = min(SHORT_DIALOGUE_CHARS, self._config.remote_analyzer_chunk_chars)
        dialogue: Final = frozenset(
            txt
            for txt in onnx_texts
            if self._config.remote_analyzer_url
            and txt not in separate
            and len(txt) <= limit
            and all(isinstance(part, str) for part in analysis_parts(txt))
        )
        analyses: Final[Mapping[str, OnnxAnalysis]] = (
            await history.load(onnx_texts, dialogue=dialogue) if history and onnx_texts else {}
        )
        cold: Final = tuple(txt for txt in unique_texts if txt in dialogue and (not history or analyses[txt].pending))

        async def detect(
            txt: str, analysis: OnnxAnalysis | None
        ) -> tuple[str, tuple[str, tuple[SpanTuple, ...], bool]]:
            res: Final = await asyncio.to_thread(
                self._detector.detect_pii_spans,
                txt,
                analysis=analysis,
                use_local_cache=not self._config.remote_analyzer_url,
            )
            if history is not None and txt in analyses and analysis is not None:
                if analysis.completed is None:
                    return txt, res
                await history.save(txt, analysis.completed)
            return txt, res

        async def _run_one(txt: str) -> tuple[str, tuple[str, tuple[SpanTuple, ...], bool]]:
            if text_route(txt):
                return await detect(txt, OnnxAnalysis(chunks=history))
            if txt in packed:
                row: Final = packed[txt]
                _, (lang, spans, _) = await detect(txt, row)
                if history and row.cached is not None and len(row.cached) <= 128:
                    await history.save(txt, row.cached, packed=True)
                return txt, (lang, spans, False)
            if history is None or analyses[txt].cached is not None:
                return await detect(txt, analyses.get(txt))
            # A common first message should not serialize independent continuations.
            lock: Final = self._history_locks.setdefault(history.cache_key(txt), asyncio.Lock())
            waiting: Final = lock.locked()
            async with lock:
                latest: Final = (await history.load((txt,)))[txt] if waiting else analyses[txt]
                return await detect(txt, history.for_field(txt, latest))

        results: Final[dict[str, tuple[str, tuple[SpanTuple, ...], bool]]] = {}  # mutable-ok: bounded detector batches
        try:
            packed: Final[Mapping[str, OnnxAnalysis]] = (
                await asyncio.to_thread(pack_short_dialogue, cold, self._detector) if len(cold) > 1 else {}
            )
            pending: Final = iter(unique_texts)

            async def drain() -> None:
                for text in pending:
                    name, result = await _run_one(text)
                    results[name] = result

            width: Final = min(_SEGMENT_INSPECT_CONCURRENCY, len(unique_texts))
            tasks: Final = tuple(asyncio.create_task(drain()) for _ in range(width))
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
        except DetectorExecutionError as err:
            if err.code == "detector_timeout":
                raise_guardrail_blocked(DetectorTimeoutFailure(str(err), err.detector))
            raise_guardrail_blocked(DetectorUnavailableFailure(str(err), err.detector))
        return results

    async def inspect_segments(
        self,
        *,
        segments: Sequence[TextSegment],
        payload_version: str,
        is_internal_call: bool,
        history: AnalysisCache | None = None,
        endpoint: TextEndpoint | None = None,
    ) -> tuple[int, int, int, int]:
        cfg: Final = self._config
        rule_span_count = 0  # rebind-ok: counts raw rule spans
        semantic_span_count = 0  # rebind-ok: counts semantic spans
        cache_hits = 0  # rebind-ok: counts detector cache hits
        char_len = 0  # rebind-ok: sums inspected text chars
        with remote_analysis_budget(cfg, endpoint=endpoint):
            try:
                detected_by_text: Final = await asyncio.wait_for(
                    self._detect_unique_texts(segments, history),
                    timeout=cfg.remote_analyzer_deadline_seconds if cfg.remote_analyzer_url or endpoint else None,
                )
            except asyncio.TimeoutError:
                raise_guardrail_blocked(
                    DetectorTimeoutFailure("Remote analysis deadline exceeded", "remote_presidio_onnx")
                )
        seen_texts: Final[set[str]] = set()  # mutable-ok: marks first vs repeated occurrences in request

        for seg in segments:
            if not seg.analyze or not seg.text.strip():
                continue
            lang, rule_spans, initial_hit = detected_by_text[seg.text]
            ensure_credentials_isolated(seg.text, rule_spans)
            hit = True if seg.text in seen_texts else initial_hit
            seen_texts.add(seg.text)

            seg.lang = lang
            cache_hits += 1 if hit else 0
            char_len += len(seg.text)
            rule_span_count += len(rule_spans)

            semantic_spans: tuple[SemanticSpan, ...] = ()
            covered = (
                self._builtin_local
                and isinstance(endpoint, AttachmentVision)
                and needs_qwen(seg.text, cfg.qwen_text_min_chars)
            )
            if cfg.dual_check_enabled and not is_internal_call and not covered:
                try:
                    sem_result = await asyncio.wait_for(
                        self._classifier.classify(
                            text=seg.text,
                            field_path=seg.field_path,
                            payload_version=payload_version,
                            entities=cfg.entities,
                        ),
                        timeout=cfg.semantic_classifier_timeout_seconds,
                    )
                except (TimeoutError, httpx.TimeoutException, LiteLLMTimeout) as exc:
                    raise_guardrail_blocked(DetectorTimeoutFailure(str(exc), "semantic_classifier"))
                except DetectorExecutionError as err:
                    if err.code == "detector_timeout":
                        raise_guardrail_blocked(DetectorTimeoutFailure(str(err), err.detector))
                    raise_guardrail_blocked(DetectorUnavailableFailure(str(err), err.detector))
                except (RuntimeError, ValueError, TypeError, OSError, httpx.HTTPError, ValidationError) as exc:
                    raise_guardrail_blocked(DetectorUnavailableFailure(str(exc), "semantic_classifier"))

                if not sem_result.complete:
                    raise_guardrail_blocked(
                        DetectorUnavailableFailure(
                            "Semantic classifier returned incomplete result", sem_result.classifier_id
                        )
                    )
                if sem_result.payload_version != payload_version:
                    raise_guardrail_blocked(
                        DetectorUnavailableFailure(
                            "Semantic classifier payload_version mismatch", sem_result.classifier_id
                        )
                    )
                semantic_spans = sem_result.spans
                semantic_span_count += len(semantic_spans)

            merged = _merge_rule_and_semantic_spans(
                rule_spans=rule_spans,
                semantic_spans=semantic_spans,
                text=seg.text,
                field_path=seg.field_path,
                min_confidence=cfg.min_confidence_threshold,
            )
            ensure_credentials_isolated(seg.text, merged)
            seg.spans = merged

        return rule_span_count, semantic_span_count, cache_hits, char_len
