"""Immutable domain models and HTTP helpers for workspace governance."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Final, NoReturn

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class GovernanceScopeTier(str, Enum):
    """Hierarchy level at which a governance policy layer is attached."""

    ORGANIZATION = "organization"
    WORKSPACE = "workspace"
    KEY = "key"


class CredentialKind(str, Enum):
    """Separated credential classes enforcing strict capability boundaries."""

    MANAGEMENT = "management"
    INFERENCE = "inference"
    ADMIN_VIEW_ONLY = "admin_view_only"


class HistoricalResourceType(str, Enum):
    """Five historical data classes governed by four-dimensional access intersection."""

    HISTORY_PAYLOAD = "history_payload"
    FILE = "file"
    BATCH = "batch"
    CACHE = "cache"
    EXPORT = "export"


class GovernanceDecisionOutcome(str, Enum):
    """Outcome emitted by policy and resource access evaluators."""

    ALLOW = "allow"
    DENY = "deny"


SENSITIVITY_ORDER: Final[Mapping[str, int]] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}

PII_MODE_STRICTNESS: Final[Mapping[str, int]] = {
    "off": 0,
    "detect_only": 1,
    "reversible": 2,
    "strict_block": 3,
}


class BudgetQuotaPolicySpec(BaseModel):
    """Decoupled budget and shared quota rule specification."""

    model_config = ConfigDict(frozen=True)

    max_budget_usd: float | None = Field(default=None, ge=0.0)
    max_requests: int | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=0)
    deny_over_budget: bool = True


class AdmissionPolicySpec(BaseModel):
    """Decoupled model, provider, and route admission specification (deny-first)."""

    model_config = ConfigDict(frozen=True)

    allowed_models: tuple[str, ...] = ()
    denied_models: tuple[str, ...] = ()
    models_allowlist_configured: bool = False
    allowed_providers: tuple[str, ...] = ()
    denied_providers: tuple[str, ...] = ()
    providers_allowlist_configured: bool = False
    allowed_routes: tuple[str, ...] = ()
    denied_routes: tuple[str, ...] = ()
    routes_allowlist_configured: bool = False


class ContentProtectionPolicySpec(BaseModel):
    """Decoupled content protection and redaction rule specification."""

    model_config = ConfigDict(frozen=True)

    require_guardrails: bool = False
    required_guardrails: tuple[str, ...] = ()
    prohibited_guardrails_bypass: bool = True
    pii_redaction_mode: str = "reversible"
    allow_unredacted_history: bool = False
    max_sensitivity_level: str = "confidential"


class PolicyLayerBundle(BaseModel):
    """Bundle holding decoupled budget, admission, and content rules for one tier."""

    model_config = ConfigDict(frozen=True)

    tier: GovernanceScopeTier
    budget: BudgetQuotaPolicySpec | None = None
    admission: AdmissionPolicySpec | None = None
    content: ContentProtectionPolicySpec | None = None


class EffectiveGovernancePolicy(BaseModel):
    """Resolved intersection across organization, workspace, and key policy layers."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    budget: BudgetQuotaPolicySpec
    admission: AdmissionPolicySpec
    content: ContentProtectionPolicySpec
    config_version: int = 1


class WorkspaceRecord(BaseModel):
    """Isolated workspace entity owning credentials, policies, quotas, and resources."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    organization_id: str
    name: str
    created_at_epoch: float
    budget_policy: BudgetQuotaPolicySpec | None = None
    admission_policy: AdmissionPolicySpec | None = None
    content_policy: ContentProtectionPolicySpec | None = None
    active: bool = True


class GovernanceKeyRecord(BaseModel):
    """Credential record binding a token hash to workspace, role, scopes, and history window."""

    model_config = ConfigDict(frozen=True)

    key_id: str
    token_hash: str
    key_kind: CredentialKind
    organization_id: str
    workspace_id: str
    subject_id: str
    created_at_epoch: float
    allowed_scopes: tuple[str, ...] = ()
    history_access_from_epoch: float
    inherit_history_from_epoch: float | None = None
    explicit_history_migration: bool = False
    rotated_from_key_id: str | None = None
    revoked: bool = False
    revoked_at_epoch: float | None = None
    budget_policy: BudgetQuotaPolicySpec | None = None
    admission_policy: AdmissionPolicySpec | None = None
    content_policy: ContentProtectionPolicySpec | None = None
    allowed_resource_ids: tuple[str, ...] = ()


class HistoricalResourceRecord(BaseModel):
    """Protected historical payload, file, batch, cache entry, or export artifact."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    resource_type: HistoricalResourceType
    organization_id: str
    workspace_id: str
    owner_subject_id: str
    grantor_key_id: str
    created_at_epoch: float
    authorized_subjects: tuple[str, ...] = ()
    authorized_key_ids: tuple[str, ...] = ()
    grant_revoked: bool = False
    sensitivity_level: str = "internal"
    metadata: Mapping[str, str] = Field(default_factory=dict)


class GovernanceAuditRecord(BaseModel):
    """Redacted control-plane audit entry recording configuration mutations and rollbacks."""

    model_config = ConfigDict(frozen=True)

    audit_id: str
    version: int
    actor_subject_id: str
    actor_key_id: str
    action: str
    target_workspace_id: str | None = None
    timestamp_epoch: float
    details: Mapping[str, object] = Field(default_factory=dict)


class GovernanceConfigSnapshot(BaseModel):
    """Versioned point-in-time snapshot persisted in the shared governance backend."""

    model_config = ConfigDict(frozen=True)

    version: int
    created_at_epoch: float
    created_by: str
    organization_policies: Mapping[str, PolicyLayerBundle] = Field(default_factory=dict)
    workspaces: Mapping[str, WorkspaceRecord] = Field(default_factory=dict)
    keys: Mapping[str, GovernanceKeyRecord] = Field(default_factory=dict)
    historical_resources: Mapping[str, HistoricalResourceRecord] = Field(default_factory=dict)
    config_secrets: Mapping[str, str] = Field(default_factory=dict)


class QuotaCounterState(BaseModel):
    """Shared atomic quota usage counters stored independently of config snapshots."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    spend_usd: float = 0.0
    request_count: int = 0
    token_count: int = 0


class WorkspaceUpsertRequest(BaseModel):
    """Request payload for creating or updating an isolated workspace."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    organization_id: str
    name: str
    active: bool = True
    budget_policy: BudgetQuotaPolicySpec | None = None
    admission_policy: AdmissionPolicySpec | None = None
    content_policy: ContentProtectionPolicySpec | None = None
    organization_policy: PolicyLayerBundle | None = None
    config_secrets: Mapping[str, str] = Field(default_factory=dict)


class WorkspacePolicyUpdateRequest(BaseModel):
    """Request payload for updating decoupled workspace or organization policy layers."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    organization_id: str | None = None
    budget_policy: BudgetQuotaPolicySpec | None = None
    admission_policy: AdmissionPolicySpec | None = None
    content_policy: ContentProtectionPolicySpec | None = None
    organization_policy: PolicyLayerBundle | None = None


class WorkspaceResponse(BaseModel):
    """Response model describing an isolated workspace and current config version."""

    model_config = ConfigDict(frozen=True)

    workspace: WorkspaceRecord
    config_version: int


class EffectivePolicyResponse(BaseModel):
    """Response model containing resolved effective policies for a workspace or key."""

    model_config = ConfigDict(frozen=True)

    effective_policy: EffectiveGovernancePolicy


class GovernanceKeyIssueRequest(BaseModel):
    """Request payload for issuing a management or inference credential."""

    model_config = ConfigDict(frozen=True)

    key_id: str
    raw_token: str | None = None
    key_kind: CredentialKind
    organization_id: str
    workspace_id: str
    subject_id: str
    allowed_scopes: tuple[str, ...] = ()
    created_at_epoch: float | None = None
    budget_policy: BudgetQuotaPolicySpec | None = None
    admission_policy: AdmissionPolicySpec | None = None
    content_policy: ContentProtectionPolicySpec | None = None
    allowed_resource_ids: tuple[str, ...] = ()


class GovernanceKeyRotateRequest(BaseModel):
    """Request payload for rotating a credential with explicit history migration control."""

    model_config = ConfigDict(frozen=True)

    source_key_id: str
    new_key_id: str
    new_raw_token: str | None = None
    actor_subject_id: str | None = None
    explicit_history_migration: bool = False
    allowed_scopes: tuple[str, ...] | None = None
    revoke_previous: bool = True
    rotated_at_epoch: float | None = None


class GovernanceKeyRevokeRequest(BaseModel):
    """Request payload for immediately revoking a workspace governance credential."""

    model_config = ConfigDict(frozen=True)

    key_id: str
    reason: str = "revoked_by_admin"


class GovernanceKeyResponse(BaseModel):
    """Response payload returning key metadata without exposing internal secret tables."""

    model_config = ConfigDict(frozen=True)

    key: GovernanceKeyRecord
    issued_token: str | None = None
    config_version: int


class HistoricalResourceRegisterRequest(BaseModel):
    """Request payload for registering a workspace-scoped historical resource."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    resource_type: HistoricalResourceType
    organization_id: str
    workspace_id: str
    owner_subject_id: str
    grantor_key_id: str
    created_at_epoch: float | None = None
    authorized_subjects: tuple[str, ...] = ()
    authorized_key_ids: tuple[str, ...] = ()
    grant_revoked: bool = False
    sensitivity_level: str = "internal"
    metadata: Mapping[str, str] = Field(default_factory=dict)


class HistoricalAccessCheckRequest(BaseModel):
    """Request payload for evaluating four-dimensional access to a historical resource."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    key_id: str
    actor_subject_id: str


class HistoricalAccessCheckResponse(BaseModel):
    """Result of evaluating subject, workspace, credential scope, and resource grant."""

    model_config = ConfigDict(frozen=True)

    outcome: GovernanceDecisionOutcome
    allowed: bool
    reason_code: str
    resource_id: str
    workspace_id: str
    key_id: str


class ConfigRollbackRequest(BaseModel):
    """Request payload for rolling back governance configuration to an earlier version."""

    model_config = ConfigDict(frozen=True)

    target_version: int
    reason: str = "operator_rollback"


class GovernanceConfigVersionResponse(BaseModel):
    """Response summarizing active configuration version after mutation or rollback."""

    model_config = ConfigDict(frozen=True)

    version: int
    rolled_back_from_version: int | None = None
    restored_from_version: int | None = None


class GovernanceAuditListResponse(BaseModel):
    """Response containing redacted governance audit records."""

    model_config = ConfigDict(frozen=True)

    entries: tuple[GovernanceAuditRecord, ...]
    current_version: int


class GovernanceHealthResponse(BaseModel):
    """Health status covering management control plane and shared KV backend."""

    model_config = ConfigDict(frozen=True)

    status: str
    backend_healthy: bool
    config_version: int
    workspace_count: int


WORKSPACE_GOVERNANCE_MANAGEMENT_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/governance/workspaces",
    "/management/v1/governance/workspaces/policies",
    "/management/v1/governance/workspaces/{workspace_id}",
    "/management/v1/governance/workspaces/{workspace_id}/effective-policy",
    "/management/v1/governance/keys",
    "/management/v1/governance/keys/rotate",
    "/management/v1/governance/keys/revoke",
    "/management/v1/governance/resources",
    "/management/v1/governance/resources/access",
    "/management/v1/governance/config/rollback",
    "/management/v1/governance/audit",
    "/management/v1/governance/health",
)

WORKSPACE_GOVERNANCE_VIEW_ONLY_BLOCKED_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/governance/workspaces",
    "/management/v1/governance/workspaces/policies",
    "/management/v1/governance/keys",
    "/management/v1/governance/keys/rotate",
    "/management/v1/governance/keys/revoke",
    "/management/v1/governance/resources",
    "/management/v1/governance/resources/access",
    "/management/v1/governance/config/rollback",
)


def raise_workspace_governance_http_error(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Mapping[str, object] | None = None,
) -> NoReturn:
    """Raise a structured machine-readable HTTPException for governance failures."""
    payload: Final[Mapping[str, object]] = {
        "error": {
            "code": code,
            "message": message,
            "type": "workspace_governance_error",
            "details": details or {},
        }
    }
    raise HTTPException(status_code=status_code, detail=payload)
