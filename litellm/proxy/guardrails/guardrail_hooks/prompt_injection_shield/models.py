"""Immutable domain models and governance errors for prompt injection protection."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class InjectionEnforcementMode(str, Enum):
    """Independent enforcement modes for prompt injection protection."""

    BLOCK = "block"
    AUDIT_ONLY = "audit_only"
    DISABLED = "disabled"


class InjectionSourceChannel(str, Enum):
    """Input source channel where evaluated text originated."""

    USER_PROMPT = "user_prompt"
    SYSTEM_OR_DEVELOPER = "system_or_developer"
    TOOL_RESULT = "tool_result"
    EXTERNAL_DOCUMENT = "external_document"


class InjectionRuleCategory(str, Enum):
    """Security rule families covered by prompt injection detectors."""

    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    JAILBREAK_OVERRIDE = "jailbreak_override"
    INDIRECT_TOOL_INJECTION = "indirect_tool_injection"
    INDIRECT_DOCUMENT_INJECTION = "indirect_document_injection"
    PRIVILEGE_ESCALATION_PAYLOAD = "privilege_escalation_payload"


class ClassifierLocality(str, Enum):
    """Execution locality of a prompt injection classifier backend."""

    LOCAL = "local"
    EXTERNAL_REMOTE = "external_remote"


class InjectionRuleFinding(BaseModel):
    """Non-sensitive finding describing a triggered prompt injection detection."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    category: InjectionRuleCategory
    source_channel: InjectionSourceChannel
    confidence: float = Field(ge=0.0, le=1.0)
    content_sha256_prefix: str
    matched_span_length: int = Field(ge=0)


class InjectionAllowlistGrant(BaseModel):
    """Admin-approved exception bound to subject, workspace, and security scope."""

    model_config = ConfigDict(frozen=True)

    grant_id: str
    exempt_rule_ids: tuple[str, ...] = ()
    exempt_categories: tuple[InjectionRuleCategory, ...] = ()
    allowed_source_channels: tuple[InjectionSourceChannel, ...] = ()
    authorized_subjects: tuple[str, ...] = ()
    authorized_workspaces: tuple[str, ...] = ()
    authorized_scopes: tuple[str, ...] = ()


class TenantPromptInjectionPolicy(BaseModel):
    """Tenant and workspace prompt injection baseline decoupled from PII settings."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str = "default"
    workspace_id: str | None = None
    mode: InjectionEnforcementMode = InjectionEnforcementMode.BLOCK
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    mandatory_non_exempt_rule_ids: tuple[str, ...] = ()
    mandatory_non_exempt_categories: tuple[InjectionRuleCategory, ...] = ()
    admin_approved_allowlist_grants: tuple[InjectionAllowlistGrant, ...] = ()
    local_only: bool = False
    protected_pii_guardrails: tuple[str, ...] = ("local_presidio", "presidio")


class CallerAllowlistRequest(BaseModel):
    """Caller-supplied exception request evaluated against 4D permission intersection."""

    model_config = ConfigDict(frozen=True)

    caller_subject_id: str
    caller_workspace_id: str
    caller_scopes: tuple[str, ...] = ()
    caller_resource_authorized: bool = True
    requested_rule_ids: tuple[str, ...] = ()
    requested_categories: tuple[InjectionRuleCategory, ...] = ()
    attempted_disable_guardrails: tuple[str, ...] = ()


class AllowlistEvaluationResult(BaseModel):
    """Resolved non-mandatory rule and category exemptions granted to a caller."""

    model_config = ConfigDict(frozen=True)

    effective_exempt_rule_ids: tuple[str, ...]
    effective_exempt_categories: tuple[InjectionRuleCategory, ...]
    unauthorized_items: tuple[str, ...] = ()


class PromptInjectionAuditEvent(BaseModel):
    """Redacted security audit record omitting raw message text, PII, and L4 secrets."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    guardrail_name: str
    workspace_id: str | None
    subject_id: str | None
    mode: InjectionEnforcementMode
    decision: Literal["allow", "allow_with_audit_tag", "exempted_by_allowlist", "blocked"]
    error_code: str | None = None
    triggered_rule_ids: tuple[str, ...] = ()
    triggered_categories: tuple[str, ...] = ()
    source_channels: tuple[str, ...] = ()
    content_fingerprints: tuple[str, ...] = ()
    timestamp_epoch: float


class PromptInjectionGovernanceError(HTTPException):
    """Governance-domain HTTPException returned when prompt injection policy blocks execution."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        guardrail_name: str,
        message: str,
        rule_ids: tuple[str, ...] = (),
        categories: tuple[str, ...] = (),
        source_channels: tuple[str, ...] = (),
    ) -> None:
        self.error_code: Final[str] = code
        payload: Final[Mapping[str, object]] = {
            "error": {
                "domain": "governance",
                "type": "governance_security_error",
                "code": code,
                "guardrail": guardrail_name,
                "rule_ids": list(rule_ids),
                "categories": list(categories),
                "source_channels": list(source_channels),
                "message": message,
            }
        }
        super().__init__(status_code=status_code, detail=payload)
