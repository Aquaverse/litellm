"""Independent Prompt Injection Shield guardrail decoupled from PII redaction."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.allowlist_policy import (
    evaluate_allowlist_intersection,
    filter_findings_with_allowlist,
    parse_caller_allowlist_from_request,
)
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.detectors import (
    BuiltInHeuristicInjectionClassifier,
    PromptInjectionClassifier,
    extract_channel_segments,
    run_classifiers_with_locality_guard,
)
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.models import (
    AllowlistEvaluationResult,
    CallerAllowlistRequest,
    InjectionEnforcementMode,
    InjectionRuleFinding,
    InjectionSourceChannel,
    PromptInjectionAuditEvent,
    PromptInjectionGovernanceError,
    TenantPromptInjectionPolicy,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.prompt_injection_shield import (
    PromptInjectionShieldGuardrailConfigModel,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.caching.caching import DualCache
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy._types import UserAPIKeyAuth


def _coerce_event_hooks(
    event_hook: GuardrailEventHooks | str | Sequence[GuardrailEventHooks | str] | None,
) -> list[GuardrailEventHooks] | GuardrailEventHooks:  # mutable-ok: CustomGuardrail expects list
    if event_hook is None:
        return [GuardrailEventHooks.pre_call]
    if isinstance(event_hook, (list, tuple)):
        return [h if isinstance(h, GuardrailEventHooks) else GuardrailEventHooks(h) for h in event_hook]
    return event_hook if isinstance(event_hook, GuardrailEventHooks) else GuardrailEventHooks(event_hook)


def _merge_policy_from_params(
    *,
    policy: TenantPromptInjectionPolicy | None,
    enforcement_mode: InjectionEnforcementMode | str | None,
    confidence_threshold: float | None,
    local_only: bool | None,
    mandatory_non_exempt_rule_ids: tuple[str, ...] | None,
    protected_pii_guardrails: tuple[str, ...] | None,
) -> TenantPromptInjectionPolicy:
    base: Final[TenantPromptInjectionPolicy] = policy or TenantPromptInjectionPolicy()
    updates: Final = dict[str, object]()
    if enforcement_mode is not None:
        updates["mode"] = InjectionEnforcementMode(enforcement_mode)
    if confidence_threshold is not None:
        updates["confidence_threshold"] = confidence_threshold
    if local_only is not None:
        updates["local_only"] = local_only
    if mandatory_non_exempt_rule_ids is not None:
        updates["mandatory_non_exempt_rule_ids"] = mandatory_non_exempt_rule_ids
    if protected_pii_guardrails is not None:
        updates["protected_pii_guardrails"] = protected_pii_guardrails
    return base.model_copy(update=updates) if updates else base


def _sorted_unique(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(frozenset(items)))


class PromptInjectionShieldGuardrail(CustomGuardrail):
    """Independent prompt injection guardrail with 4D allowlist intersection."""

    def __init__(
        self,
        guardrail_name: str | None = None,
        *,
        policy: TenantPromptInjectionPolicy | None = None,
        classifiers: Sequence[PromptInjectionClassifier] | None = None,
        audit_sink: Callable[[PromptInjectionAuditEvent], None] | None = None,
        enforcement_mode: InjectionEnforcementMode | str | None = None,
        confidence_threshold: float | None = None,
        local_only: bool | None = None,
        mandatory_non_exempt_rule_ids: tuple[str, ...] | None = None,
        protected_pii_guardrails: tuple[str, ...] | None = None,
        event_hook: GuardrailEventHooks | str | Sequence[GuardrailEventHooks | str] | None = None,
        default_on: bool = False,
        **kwargs: object,  # kwargs-ok: forwarded to CustomGuardrail base initializer
    ) -> None:
        resolved_name: Final[str] = guardrail_name or "prompt_injection_shield"
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.__init__ accepts untyped **kwargs
            guardrail_name=resolved_name,
            supported_event_hooks=self.get_supported_event_hooks(),
            event_hook=_coerce_event_hooks(event_hook),
            default_on=default_on,
            **kwargs,  # pyright: ignore[reportArgumentType]  # extra args forwarded dynamically to CustomLogger base
        )
        self._policy: Final[TenantPromptInjectionPolicy] = _merge_policy_from_params(
            policy=policy,
            enforcement_mode=enforcement_mode,
            confidence_threshold=confidence_threshold,
            local_only=local_only,
            mandatory_non_exempt_rule_ids=mandatory_non_exempt_rule_ids,
            protected_pii_guardrails=protected_pii_guardrails,
        )
        self._classifiers: Final[tuple[PromptInjectionClassifier, ...]] = (
            tuple(classifiers) if classifiers is not None else (BuiltInHeuristicInjectionClassifier(),)
        )
        self._audit_sink: Final[Callable[[PromptInjectionAuditEvent], None] | None] = audit_sink
        self._lock: Final[threading.RLock] = threading.RLock()
        self._audit_events: Final = list[PromptInjectionAuditEvent]()

    @staticmethod
    def get_config_model() -> type[PromptInjectionShieldGuardrailConfigModel]:
        """Return configuration model schema for Prompt Injection Shield."""
        return PromptInjectionShieldGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: CustomGuardrail return type
        """Return supported proxy guardrail lifecycle hooks."""
        return [GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call]

    @property
    def policy(self) -> TenantPromptInjectionPolicy:
        """Return active immutable tenant prompt injection policy."""
        return self._policy

    def get_audit_events(self) -> tuple[PromptInjectionAuditEvent, ...]:
        """Return redacted audit events recorded by this guardrail instance."""
        with self._lock:
            return tuple(self._audit_events)

    def _record_audit_event(self, event: PromptInjectionAuditEvent) -> None:
        with self._lock:
            self._audit_events.append(event)
        if self._audit_sink is not None:
            self._audit_sink(event)

    def evaluate_request(
        self,
        request_data: Mapping[str, object],
        *,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        fallback_texts: Sequence[str] = (),
    ) -> PromptInjectionAuditEvent:
        """Evaluate direct/indirect injection channels and 4D allowlist rules for a request."""
        caller_request: Final[CallerAllowlistRequest | None] = parse_caller_allowlist_from_request(
            request_data,
            user_api_key_dict=user_api_key_dict,
        )
        subject_id: Final[str | None] = caller_request.caller_subject_id if caller_request else None
        workspace_id: Final[str | None] = (
            caller_request.caller_workspace_id if caller_request else self._policy.workspace_id
        )

        try:
            allowlist_result: Final[AllowlistEvaluationResult] = evaluate_allowlist_intersection(
                policy=self._policy,
                caller_request=caller_request,
                guardrail_name=self.guardrail_name or "prompt_injection_shield",
            )
        except PromptInjectionGovernanceError as exc:
            self._record_audit_event(
                PromptInjectionAuditEvent(
                    event_id=f"pia_{uuid.uuid4().hex[:12]}",
                    guardrail_name=self.guardrail_name or "prompt_injection_shield",
                    workspace_id=workspace_id,
                    subject_id=subject_id,
                    mode=self._policy.mode,
                    decision="blocked",
                    error_code=exc.error_code,
                    timestamp_epoch=time.time(),
                )
            )
            raise

        if self._policy.mode == InjectionEnforcementMode.DISABLED:
            disabled_event: Final[PromptInjectionAuditEvent] = PromptInjectionAuditEvent(
                event_id=f"pia_{uuid.uuid4().hex[:12]}",
                guardrail_name=self.guardrail_name or "prompt_injection_shield",
                workspace_id=workspace_id,
                subject_id=subject_id,
                mode=self._policy.mode,
                decision="allow",
                timestamp_epoch=time.time(),
            )
            self._record_audit_event(disabled_event)
            return disabled_event

        segments: Final[tuple[tuple[InjectionSourceChannel, str], ...]] = extract_channel_segments(
            request_data,
            fallback_texts=fallback_texts,
        )
        findings: Final[tuple[InjectionRuleFinding, ...]] = run_classifiers_with_locality_guard(
            segments=segments,
            classifiers=self._classifiers,
            local_only=self._policy.local_only,
            confidence_threshold=self._policy.confidence_threshold,
            guardrail_name=self.guardrail_name or "prompt_injection_shield",
        )
        blocking_findings, exempted_findings = filter_findings_with_allowlist(
            findings=findings,
            allowlist_result=allowlist_result,
            grants=self._policy.admin_approved_allowlist_grants,
            caller_request=caller_request,
        )

        if blocking_findings and self._policy.mode == InjectionEnforcementMode.BLOCK:
            rule_ids: Final[tuple[str, ...]] = _sorted_unique([item.rule_id for item in blocking_findings])
            categories: Final[tuple[str, ...]] = _sorted_unique([item.category.value for item in blocking_findings])
            channels: Final[tuple[str, ...]] = _sorted_unique([item.source_channel.value for item in blocking_findings])
            fingerprints: Final[tuple[str, ...]] = _sorted_unique(
                [item.content_sha256_prefix for item in blocking_findings]
            )
            self._record_audit_event(
                PromptInjectionAuditEvent(
                    event_id=f"pia_{uuid.uuid4().hex[:12]}",
                    guardrail_name=self.guardrail_name or "prompt_injection_shield",
                    workspace_id=workspace_id,
                    subject_id=subject_id,
                    mode=self._policy.mode,
                    decision="blocked",
                    error_code="prompt_injection_detected",
                    triggered_rule_ids=rule_ids,
                    triggered_categories=categories,
                    source_channels=channels,
                    content_fingerprints=fingerprints,
                    timestamp_epoch=time.time(),
                )
            )
            raise PromptInjectionGovernanceError(
                status_code=400,
                code="prompt_injection_detected",
                guardrail_name=self.guardrail_name or "prompt_injection_shield",
                rule_ids=rule_ids,
                categories=categories,
                source_channels=channels,
                message=(
                    f"Request blocked by prompt injection policy ({', '.join(rule_ids)} on {', '.join(channels)})."
                ),
            )

        decision: Final[Literal["allow", "allow_with_audit_tag", "exempted_by_allowlist", "blocked"]] = (
            "allow_with_audit_tag"
            if blocking_findings and self._policy.mode == InjectionEnforcementMode.AUDIT_ONLY
            else "exempted_by_allowlist"
            if exempted_findings
            else "allow"
        )
        all_triggered: Final[tuple[InjectionRuleFinding, ...]] = (*blocking_findings, *exempted_findings)
        event: Final[PromptInjectionAuditEvent] = PromptInjectionAuditEvent(
            event_id=f"pia_{uuid.uuid4().hex[:12]}",
            guardrail_name=self.guardrail_name or "prompt_injection_shield",
            workspace_id=workspace_id,
            subject_id=subject_id,
            mode=self._policy.mode,
            decision=decision,
            triggered_rule_ids=_sorted_unique([item.rule_id for item in all_triggered]),
            triggered_categories=_sorted_unique([item.category.value for item in all_triggered]),
            source_channels=_sorted_unique([item.source_channel.value for item in all_triggered]),
            content_fingerprints=_sorted_unique([item.content_sha256_prefix for item in all_triggered]),
            timestamp_epoch=time.time(),
        )
        self._record_audit_event(event)
        return event

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],  # mutable-ok: overrides CustomLogger signature expecting mutable dict
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:  # mutable-ok: overrides CustomLogger return type
        """Evaluate prompt injection policy prior to upstream call dispatch."""
        _ = (cache, call_type)
        if data.get("_prompt_injection_shield_checked"):
            return data
        event: Final[PromptInjectionAuditEvent] = self.evaluate_request(
            data,
            user_api_key_dict=user_api_key_dict,
        )
        if event.decision == "allow_with_audit_tag":
            return {
                **data,
                "_prompt_injection_shield_checked": True,
                "prompt_injection_audit_tags": event.triggered_rule_ids,
            }
        return {**data, "_prompt_injection_shield_checked": True}

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: overrides CustomGuardrail signature
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        """Apply prompt injection shield through unified GenericGuardrailAPI interface."""
        _ = logging_obj
        if input_type != "request":
            return inputs
        texts: Final[list[str]] = inputs.get("texts", [])  # mutable-ok: TypedDict field from GenericGuardrailAPIInputs
        event: Final[PromptInjectionAuditEvent] = self.evaluate_request(
            request_data,
            fallback_texts=texts,
        )
        request_data["_prompt_injection_shield_checked"] = True  # rebind-ok: GenericGuardrailAPI stamps caller metadata
        if event.decision == "allow_with_audit_tag":
            audit_tags: Final = event.triggered_rule_ids
            request_data["prompt_injection_audit_tags"] = audit_tags  # rebind-ok: stamps audit tags
        return inputs
