from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.integrations.custom_guardrail import GuardrailSetupError
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.guardrails import SupportedGuardrailIntegrations

from .config import LocalPresidioConfig
from .errors import (
    DetectorExecutionError,
    GuardrailFailure,
    PdfInspectionFailure,
    PolicyRelaxationFailure,
    RecipientPolicyViolationError,
    TaskFidelityPausedFailure,
    UnsupportedModalityFailure,
)
from .guardrail import LocalPresidioDependencies, LocalPresidioGuardrail
from .models import (
    AuditSinkProtocol,
    GuardrailAuditRecord,
    PdfRendererProtocol,
    PrivacyPolicyReceipt,
    SemanticCheckResult,
    SemanticClassifierProtocol,
    SemanticSpan,
)
from .recognizers import RemotePresidioOnnxAnalyzer
from .tiered_policy import EffectiveRequestPolicy, PolicyAction, SensitivityLevel

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "pii_replace_enable",
    "pii_replace_metadata_key",
    "tool_restore_metadata_key",
    "entities",
    "detect_address",
    "detect_cn_id",
    "detect_de_id",
    "detect_de_person",
    "mixed_script_analysis",
    "doc_image_policy",
    "attachment_vision",
    "text_llm",
    "qwen_text_enabled",
    "qwen_text_min_chars",
    "image_font",
    "image_max_bytes",
    "non_text_policy",
    "ocr_engine",
    "ocr_langs",
    "show_replacements",
    "show_replacements_scope",
    "show_replacements_original",
    "use_model_replacement",
    "replace_model_api_key",
    "replace_model_base_url",
    "replace_model_name",
    "analyzer_config_path",
    "analysis_cache_size",
    "session_map_ttl_seconds",
    "remote_analyzer_url",
    "remote_analyzer_api_key",
    "remote_analyzer_timeout_seconds",
    "remote_analyzer_deadline_seconds",
    "remote_analyzer_concurrency",
    "remote_analyzer_version",
    "remote_analyzer_chunk_chars",
    "remote_analyzer_max_retries",
    "remote_analyzer_fallback_to_local",
    "public_persons_path",
    "local_only",
    "dual_check_enabled",
    "min_confidence_threshold",
    "semantic_classifier_mode",
    "semantic_classifier_url",
    "semantic_classifier_api_key",
    "semantic_classifier_model",
    "semantic_classifier_timeout_seconds",
    "retain_business_payload_in_logs",
    "default_no_retention",
    "audit_fail_closed",
    "allowed_recipients",
    "allowed_regions",
    "disallowed_entity_types",
    "allowed_raw_entities",
    "policy_version",
    "tenant_policy_json",
    "allow_ui_restore",
    "allow_tool_restore",
    "min_aggregation_group_size",
    "pdf_output_mode",
    "pdf_max_pages",
    "pdf_max_bytes",
    "pdf_min_ocr_chars",
    "pdf_min_ocr_confidence",
    "admitted_modalities",
)

_NO_EXTRAS: Final[Mapping[str, object]] = MappingProxyType({})


def _extract_config_overrides(litellm_params: LitellmParams) -> Mapping[str, object]:
    optional_params: Final[object] = getattr(litellm_params, "optional_params", None)
    extras: Final = litellm_params.model_extra or _NO_EXTRAS
    extracted: Final[dict[str, object]] = {}  # mutable-ok: builds frozen config override mapping
    for field_name in _CONFIG_FIELDS:
        opt_val = attribute_or_none(optional_params, field_name) if optional_params is not None else None
        top_val = getattr(litellm_params, field_name, None)
        extra_val = extras.get(field_name)
        chosen = opt_val if opt_val is not None else (top_val if top_val is not None else extra_val)
        if chosen is not None:
            extracted[field_name] = chosen
    return MappingProxyType(extracted)


def initialize_guardrail(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
) -> CustomGuardrail:
    import litellm

    try:
        overrides: Final = _extract_config_overrides(litellm_params)
        config: Final = LocalPresidioConfig.from_env(overrides)
        guardrail_name: Final = guardrail["guardrail_name"] or "local_presidio"
        callback: Final = LocalPresidioGuardrail(
            guardrail_name=guardrail_name,
            event_hook=litellm_params.mode,
            default_on=bool(litellm_params.default_on),
            config=config,
        )
    except (ValueError, TypeError, OSError, RuntimeError) as setup_error:
        raise GuardrailSetupError(str(setup_error)) from setup_error

    litellm.logging_callback_manager.add_litellm_callback(  # pyright: ignore[reportUnknownMemberType]  # callback manager is untyped
        callback
    )
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.LOCAL_PRESIDIO.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.LOCAL_PRESIDIO.value: LocalPresidioGuardrail,
}

__all__ = (
    "AuditSinkProtocol",
    "DetectorExecutionError",
    "EffectiveRequestPolicy",
    "GuardrailAuditRecord",
    "GuardrailFailure",
    "LocalPresidioConfig",
    "LocalPresidioDependencies",
    "LocalPresidioGuardrail",
    "PdfInspectionFailure",
    "PdfRendererProtocol",
    "PolicyAction",
    "PolicyRelaxationFailure",
    "PrivacyPolicyReceipt",
    "RecipientPolicyViolationError",
    "RemotePresidioOnnxAnalyzer",
    "SemanticCheckResult",
    "SemanticClassifierProtocol",
    "SemanticSpan",
    "SensitivityLevel",
    "TaskFidelityPausedFailure",
    "UnsupportedModalityFailure",
    "guardrail_class_registry",
    "guardrail_initializer_registry",
    "initialize_guardrail",
)
