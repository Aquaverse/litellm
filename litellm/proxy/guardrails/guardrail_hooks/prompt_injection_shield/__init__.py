"""Prompt Injection Shield guardrail initializer and auto-discovery registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.allowlist_policy import (
    evaluate_allowlist_intersection,
    filter_findings_with_allowlist,
    parse_caller_allowlist_from_request,
    to_object_tuple,
)
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.detectors import (
    BuiltInHeuristicInjectionClassifier,
    PromptInjectionClassifier,
    extract_channel_segments,
    run_classifiers_with_locality_guard,
)
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.guardrail import (
    PromptInjectionShieldGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.models import (
    AllowlistEvaluationResult,
    CallerAllowlistRequest,
    ClassifierLocality,
    InjectionAllowlistGrant,
    InjectionEnforcementMode,
    InjectionRuleCategory,
    InjectionRuleFinding,
    InjectionSourceChannel,
    PromptInjectionAuditEvent,
    PromptInjectionGovernanceError,
    TenantPromptInjectionPolicy,
)
from litellm.types.guardrails import GuardrailEventHooks, SupportedGuardrailIntegrations

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams

DEFAULT_EVENT_HOOKS: Final[tuple[str, ...]] = (GuardrailEventHooks.pre_call.value,)


def _read_guardrail_param(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
    key: str,
    default: object = None,
) -> object:
    attr_val: Final[object] = getattr(litellm_params, key, default)
    if attr_val is not None:
        return attr_val
    raw_params: Final[Mapping[str, object] | None] = as_str_mapping(guardrail.get("litellm_params"))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # Guardrail TypedDict litellm_params field
    if raw_params is not None and key in raw_params:
        return raw_params[key]
    return default


def _to_str_tuple_param(raw: object, fallback: tuple[str, ...] = ()) -> tuple[str, ...]:
    if raw is None or isinstance(raw, (str, bytes, bool, int, float)):
        return fallback
    return tuple(str(item) for item in to_object_tuple(raw) if item is not None)


def initialize_guardrail(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
) -> PromptInjectionShieldGuardrail:
    """Instantiate PromptInjectionShieldGuardrail from proxy guardrail configuration."""
    import litellm

    guardrail_name: Final[str | None] = guardrail.get("guardrail_name")  # pyright: ignore[reportUnknownMemberType]  # Guardrail TypedDict name field
    if not guardrail_name:
        raise ValueError("Prompt Injection Shield guardrail requires a guardrail_name")

    raw_mode: Final[object] = _read_guardrail_param(litellm_params, guardrail, "enforcement_mode", "block")
    raw_thresh: Final[object] = _read_guardrail_param(litellm_params, guardrail, "confidence_threshold", 0.7)
    confidence_threshold: Final[float] = (
        float(raw_thresh) if isinstance(raw_thresh, (int, float, str)) and not isinstance(raw_thresh, bool) else 0.7
    )
    local_only: Final[bool] = bool(_read_guardrail_param(litellm_params, guardrail, "local_only", False))
    mandatory_rules: Final[tuple[str, ...]] = _to_str_tuple_param(
        _read_guardrail_param(litellm_params, guardrail, "mandatory_non_exempt_rule_ids")
    )
    protected_pii: Final[tuple[str, ...]] = _to_str_tuple_param(
        _read_guardrail_param(litellm_params, guardrail, "protected_pii_guardrails"),
        fallback=("local_presidio", "presidio"),
    )
    default_on: Final[bool] = bool(_read_guardrail_param(litellm_params, guardrail, "default_on", False))

    instance: Final[PromptInjectionShieldGuardrail] = PromptInjectionShieldGuardrail(
        guardrail_name=guardrail_name,
        enforcement_mode=str(raw_mode),
        confidence_threshold=confidence_threshold,
        local_only=local_only,
        mandatory_non_exempt_rule_ids=mandatory_rules,
        protected_pii_guardrails=protected_pii,
        event_hook=DEFAULT_EVENT_HOOKS,
        default_on=default_on,
    )
    litellm.logging_callback_manager.add_litellm_callback(instance)
    return instance


guardrail_initializer_registry: Final[Mapping[str, Callable[..., CustomGuardrail]]] = {
    SupportedGuardrailIntegrations.PROMPT_INJECTION_SHIELD.value: initialize_guardrail,
}

guardrail_class_registry: Final[Mapping[str, type[CustomGuardrail]]] = {
    SupportedGuardrailIntegrations.PROMPT_INJECTION_SHIELD.value: PromptInjectionShieldGuardrail,
}

__all__ = [
    "DEFAULT_EVENT_HOOKS",
    "AllowlistEvaluationResult",
    "BuiltInHeuristicInjectionClassifier",
    "CallerAllowlistRequest",
    "ClassifierLocality",
    "InjectionAllowlistGrant",
    "InjectionEnforcementMode",
    "InjectionRuleCategory",
    "InjectionRuleFinding",
    "InjectionSourceChannel",
    "PromptInjectionAuditEvent",
    "PromptInjectionClassifier",
    "PromptInjectionGovernanceError",
    "PromptInjectionShieldGuardrail",
    "TenantPromptInjectionPolicy",
    "evaluate_allowlist_intersection",
    "extract_channel_segments",
    "filter_findings_with_allowlist",
    "guardrail_class_registry",
    "guardrail_initializer_registry",
    "initialize_guardrail",
    "parse_caller_allowlist_from_request",
    "run_classifiers_with_locality_guard",
]
