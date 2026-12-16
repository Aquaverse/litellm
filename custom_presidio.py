"""Backward-compatible entry point re-exporting the modular ``local_presidio`` guardrail.

Existing ``callbacks: ["custom_presidio.presidio_hook"]`` configurations and direct imports
continue to work unchanged while delegating to ``litellm.proxy.guardrails.guardrail_hooks.local_presidio``.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Final

from litellm.proxy.guardrails.guardrail_hooks.local_presidio.address_rules import find_addresses
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import (
    NonTextContentBlocked,
    enforce_non_text_policy,
    redact_image_bytes,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.lexicons import (
    HIGH_RISK_ENTITY_TYPES,
    IGNORED_ENTITY_TYPES,
    IRREVERSIBLE_ENTITY_TYPES,
    MODEL_REPLACEMENT_ENTITY_TYPES,
    load_public_persons,
    normalize_name,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.model_replacer import (
    OpenAICompatibleReplacementProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    ModelReplacementProviderProtocol,
    OcrLine,
    RestoreMap,
    SpanTuple,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import (
    apply_mandatory_request_protection,
    build_replacement_notice,
    mask_for_log,
    pick_notice_lang,
    strip_notices_from_history,
    strip_replacement_notice,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import (
    redact_execution_secrets_in_messages as _redact_secrets_with_cfg,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.person_rules import (
    fix_misclassified_entities,
    german_person_bounds,
    german_person_span,
    infer_gender_from_context,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
    PiiDetector,
    analyzer_language,
    create_configured_analyzer,
    detect_language,
    language_profile,
    rapidocr_languages,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import (
    count_restore_hits,
    restore_sensitive_text,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.surrogates import (
    ConversationAnonymizer,
    FakeValueAllocator,
    dynamic_replace_with_gender,
)


class _UnsetProvider(Enum):
    UNSET = "UNSET"


_DEFAULT_DETECTOR_CACHE: Final[dict[str, PiiDetector]] = {}  # mutable-ok: memoizes PiiDetector by config fingerprint


def detect_pii_spans(text: str) -> tuple[str, list[SpanTuple], bool]:  # mutable-ok: backward-compatible public API
    cfg: Final = LocalPresidioConfig.from_env()
    key: Final = cfg.fingerprint()
    cached: Final = _DEFAULT_DETECTOR_CACHE.get(key)
    detector: Final = cached if cached is not None else _DEFAULT_DETECTOR_CACHE.setdefault(key, PiiDetector(cfg))
    lang, spans, hit = detector.detect_pii_spans(text)
    return lang, list(spans), hit


def redact_execution_secrets_in_messages(messages: Sequence[object]) -> int:
    return _redact_secrets_with_cfg(messages, LocalPresidioConfig.from_env())


class InMemoryPresidioGuardrail(LocalPresidioGuardrail):
    def __init__(
        self,
        model_replacement_provider: ModelReplacementProviderProtocol | None | _UnsetProvider = _UnsetProvider.UNSET,
        config: LocalPresidioConfig | None = None,
    ) -> None:
        resolved_cfg: Final = config or LocalPresidioConfig.from_env()
        deps: Final = (
            LocalPresidioDependencies()
            if isinstance(model_replacement_provider, _UnsetProvider)
            else LocalPresidioDependencies(model_replacement_provider=model_replacement_provider)
        )
        super().__init__(
            guardrail_name="local_presidio",
            default_on=True,
            config=resolved_cfg,
            dependencies=deps,
        )


def install_litellm_streaming_restore_patch() -> None:
    """No-op kept for backward compatibility; streaming restoration now uses native iterator hooks."""


def _create_presidio_hook() -> LocalPresidioGuardrail:
    return InMemoryPresidioGuardrail()


presidio_hook: Final = _create_presidio_hook()

__all__: Final = (
    "HIGH_RISK_ENTITY_TYPES",
    "IGNORED_ENTITY_TYPES",
    "IRREVERSIBLE_ENTITY_TYPES",
    "MODEL_REPLACEMENT_ENTITY_TYPES",
    "ConversationAnonymizer",
    "FakeValueAllocator",
    "InMemoryPresidioGuardrail",
    "LocalPresidioConfig",
    "LocalPresidioDependencies",
    "LocalPresidioGuardrail",
    "NonTextContentBlocked",
    "OcrLine",
    "OpenAICompatibleReplacementProvider",
    "PiiDetector",
    "RestoreMap",
    "analyzer_language",
    "apply_mandatory_request_protection",
    "build_replacement_notice",
    "count_restore_hits",
    "create_configured_analyzer",
    "detect_language",
    "detect_pii_spans",
    "dynamic_replace_with_gender",
    "enforce_non_text_policy",
    "find_addresses",
    "fix_misclassified_entities",
    "german_person_bounds",
    "german_person_span",
    "infer_gender_from_context",
    "install_litellm_streaming_restore_patch",
    "language_profile",
    "load_public_persons",
    "mask_for_log",
    "normalize_name",
    "pick_notice_lang",
    "presidio_hook",
    "rapidocr_languages",
    "redact_execution_secrets_in_messages",
    "redact_image_bytes",
    "restore_sensitive_text",
    "strip_notices_from_history",
    "strip_replacement_notice",
)
