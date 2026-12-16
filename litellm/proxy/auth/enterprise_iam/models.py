"""Immutable domain models, role permission tables, and route constants for enterprise IAM."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from itertools import chain
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.workspace_governance.models import (
    GovernanceDecisionOutcome,
    GovernanceKeyRecord,
    HistoricalResourceType,
)

ENTERPRISE_IAM_TOKEN_EXCHANGE_ROUTE: Final[str] = "/v1/iam/oauth/token-exchange"

ENTERPRISE_IAM_MANAGEMENT_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/iam/workload-trust",
    "/management/v1/iam/workload-trust/{trust_id}",
    "/management/v1/iam/sso/sessions",
    "/management/v1/iam/scim/v2/users",
    "/management/v1/iam/scim/v2/users/{subject_id}",
    "/management/v1/iam/scim/v2/users/{subject_id}/sync",
    "/management/v1/iam/personal-keys",
    "/management/v1/iam/security-settings",
    "/management/v1/iam/security-settings/{workspace_id}",
    "/management/v1/iam/resources/access",
    "/management/v1/iam/audit",
)

ENTERPRISE_IAM_VIEW_ONLY_BLOCKED_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/iam/workload-trust",
    "/management/v1/iam/sso/sessions",
    "/management/v1/iam/scim/v2/users",
    "/management/v1/iam/scim/v2/users/{subject_id}/sync",
    "/management/v1/iam/personal-keys",
    "/management/v1/iam/security-settings",
)


class FederatedIdentityKind(str, Enum):
    """Supported enterprise identity and short-lived credential categories."""

    WORKLOAD_IDENTITY = "workload_identity"
    OAUTH_SHORT_LIVED = "oauth_short_lived"
    SSO_SESSION = "sso_session"
    SCIM_PERSONAL_KEY = "scim_personal_key"


class WorkspaceMemberRole(str, Enum):
    """Least-privilege workspace roles managed via SSO and SCIM lifecycle sync."""

    WORKSPACE_ADMIN = "workspace_admin"
    DEVELOPER = "developer"
    DATA_READER = "data_reader"
    INFERENCE_CALLER = "inference_caller"
    BILLING_VIEWER = "billing_viewer"
    SUSPENDED = "suspended"


ROLE_PERMISSIONS: Final[Mapping[WorkspaceMemberRole, frozenset[str]]] = MappingProxyType(
    {
        WorkspaceMemberRole.WORKSPACE_ADMIN: frozenset(
            {
                "management:read",
                "management:write",
            }
        ),
        WorkspaceMemberRole.DEVELOPER: frozenset(
            {
                "inference:chat",
                "inference:responses",
                "inference:messages",
                "inference:embeddings",
                "inference:images",
                "inference:audio",
                "inference:rerank",
                "inference:batch",
                "history:read",
                "resource:history_payload:read",
                "resource:file:read",
                "resource:batch:read",
                "resource:cache:read",
                "resource:export:read",
            }
        ),
        WorkspaceMemberRole.DATA_READER: frozenset(
            {
                "history:read",
                "resource:history_payload:read",
                "resource:file:read",
                "resource:batch:read",
                "resource:cache:read",
                "resource:export:read",
            }
        ),
        WorkspaceMemberRole.INFERENCE_CALLER: frozenset(
            {
                "inference:chat",
                "inference:responses",
                "inference:messages",
                "inference:embeddings",
            }
        ),
        WorkspaceMemberRole.BILLING_VIEWER: frozenset(
            {
                "billing:read",
                "management:read",
            }
        ),
        WorkspaceMemberRole.SUSPENDED: frozenset(),
    }
)

KNOWN_EXPLICIT_SCOPES: Final[frozenset[str]] = frozenset(chain.from_iterable(ROLE_PERMISSIONS.values()))


class WorkloadTrustPolicyUpsertRequest(BaseModel):
    """Request payload registering an issuer and application binding for workload tokens."""

    model_config = ConfigDict(frozen=True)

    trust_id: str
    organization_id: str
    workspace_id: str
    application_id: str
    issuer: str
    audience: str
    shared_hmac_secret: str = Field(min_length=16)
    allowed_subjects: tuple[str, ...] = Field(min_length=1)
    max_allowed_scopes: tuple[str, ...] = Field(min_length=1)
    max_token_ttl_seconds: int = Field(default=900, ge=30, le=86400)
    identity_kind: FederatedIdentityKind = FederatedIdentityKind.WORKLOAD_IDENTITY
    active: bool = True


class WorkloadTrustPolicyRecord(BaseModel):
    """Internal workload trust record retaining the verification HMAC secret."""

    model_config = ConfigDict(frozen=True)

    trust_id: str
    organization_id: str
    workspace_id: str
    application_id: str
    issuer: str
    audience: str
    shared_hmac_secret: str
    allowed_subjects: tuple[str, ...]
    max_allowed_scopes: tuple[str, ...]
    max_token_ttl_seconds: int
    identity_kind: FederatedIdentityKind
    active: bool
    updated_at_epoch: float


class WorkloadTrustPolicyView(BaseModel):
    """Public workload trust projection omitting all verification secrets."""

    model_config = ConfigDict(frozen=True)

    trust_id: str
    organization_id: str
    workspace_id: str
    application_id: str
    issuer: str
    audience: str
    allowed_subjects: tuple[str, ...]
    max_allowed_scopes: tuple[str, ...]
    max_token_ttl_seconds: int
    identity_kind: FederatedIdentityKind
    active: bool
    updated_at_epoch: float


class FederatedTokenExchangeRequest(BaseModel):
    """Request payload exchanging a signed OAuth or workload assertion for a gateway token."""

    model_config = ConfigDict(frozen=True)

    trust_id: str
    assertion_jwt: str
    application_id: str
    workspace_id: str
    requested_scopes: tuple[str, ...] = ()
    requested_ttl_seconds: int = Field(default=300, ge=30, le=86400)
    source_ip: str | None = None
    origin: str | None = None
    now_epoch: float | None = None


class FederatedTokenExchangeResponse(BaseModel):
    """Issued short-lived scoped credential returned from token exchange."""

    model_config = ConfigDict(frozen=True)

    credential_id: str
    governance_key_id: str
    access_token: str
    token_type: str = "Bearer"
    identity_kind: FederatedIdentityKind
    organization_id: str
    workspace_id: str
    application_id: str
    subject_id: str
    granted_scopes: tuple[str, ...]
    issued_at_epoch: float
    expires_at_epoch: float


class FederatedCredentialRecord(BaseModel):
    """Active or revoked federated credential metadata tracked by enterprise IAM."""

    model_config = ConfigDict(frozen=True)

    credential_id: str
    governance_key_id: str
    identity_kind: FederatedIdentityKind
    organization_id: str
    workspace_id: str
    subject_id: str
    application_id: str | None = None
    granted_scopes: tuple[str, ...]
    issued_at_epoch: float
    expires_at_epoch: float | None
    issuer: str | None = None
    audience: str | None = None
    jti: str | None = None
    revoked: bool = False
    revoked_at_epoch: float | None = None
    revoked_reason: str | None = None


class ScimWorkspaceMembership(BaseModel):
    """Workspace membership and role binding synced for an enterprise directory subject."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    role: WorkspaceMemberRole
    custom_scopes: tuple[str, ...] | None = None


class ScimUserUpsertRequest(BaseModel):
    """Request payload provisioning or updating a SCIM user and workspace memberships."""

    model_config = ConfigDict(frozen=True)

    subject_id: str
    organization_id: str
    external_id: str | None = None
    email: str | None = None
    active: bool = True
    workspace_memberships: tuple[ScimWorkspaceMembership, ...] = ()


class ScimUserSyncRequest(BaseModel):
    """Request payload applying incremental SCIM deactivation, removal, or role changes."""

    model_config = ConfigDict(frozen=True)

    active: bool
    workspace_memberships: tuple[ScimWorkspaceMembership, ...] = ()
    revoke_personal_keys_on_role_change: bool = True
    reason: str = "scim_lifecycle_sync"


class ScimUserRecord(BaseModel):
    """Authoritative SCIM user record evaluated dynamically during permission intersection."""

    model_config = ConfigDict(frozen=True)

    subject_id: str
    organization_id: str
    external_id: str | None = None
    email: str | None = None
    active: bool
    workspace_memberships: tuple[ScimWorkspaceMembership, ...]
    updated_at_epoch: float


class ScimSyncResponse(BaseModel):
    """Response summarizing SCIM sync changes and immediately revoked credentials."""

    model_config = ConfigDict(frozen=True)

    user: ScimUserRecord
    revoked_credential_ids: tuple[str, ...]
    revoked_governance_key_ids: tuple[str, ...]


class SsoSessionCreateRequest(BaseModel):
    """Request payload issuing a workspace-scoped SSO session token."""

    model_config = ConfigDict(frozen=True)

    subject_id: str
    workspace_id: str
    idp_issuer: str
    audience: str
    requested_scopes: tuple[str, ...]
    ttl_seconds: int = Field(default=1800, ge=30, le=86400)
    session_jti: str | None = None
    source_ip: str | None = None
    origin: str | None = None
    now_epoch: float | None = None


class ScimPersonalKeyIssueRequest(BaseModel):
    """Request payload issuing a SCIM-governed personal inference or resource key."""

    model_config = ConfigDict(frozen=True)

    key_id: str | None = None
    subject_id: str
    workspace_id: str
    requested_scopes: tuple[str, ...]
    ttl_seconds: int | None = 3600
    allowed_resource_ids: tuple[str, ...] = ()
    source_ip: str | None = None
    origin: str | None = None
    now_epoch: float | None = None


class FederatedCredentialIssueResponse(BaseModel):
    """Response payload returning a federated credential, raw token, and governance key."""

    model_config = ConfigDict(frozen=True)

    credential: FederatedCredentialRecord
    access_token: str
    governance_key: GovernanceKeyRecord


class AccountSecuritySettingsUpsertRequest(BaseModel):
    """Request payload configuring workspace-level credential lifetime and origin guardrails."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    organization_id: str
    require_credential_expiration: bool = True
    max_credential_ttl_seconds: int = Field(default=3600, ge=30, le=2592000)
    allowed_source_cidrs: tuple[str, ...] = ()
    denied_source_cidrs: tuple[str, ...] = ()
    require_source_ip_when_cidr_configured: bool = True
    allowed_origins: tuple[str, ...] = ()
    allowed_oidc_issuers: tuple[str, ...] = ()
    allowed_audiences: tuple[str, ...] = ()
    enforce_jti_replay_protection: bool = True
    block_static_long_lived_keys_for_workloads: bool = True


class AccountSecuritySettings(BaseModel):
    """Stored workspace account and credential security policy enforced at admission."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    organization_id: str
    require_credential_expiration: bool = True
    max_credential_ttl_seconds: int = 3600
    allowed_source_cidrs: tuple[str, ...] = ()
    denied_source_cidrs: tuple[str, ...] = ()
    require_source_ip_when_cidr_configured: bool = True
    allowed_origins: tuple[str, ...] = ()
    allowed_oidc_issuers: tuple[str, ...] = ()
    allowed_audiences: tuple[str, ...] = ()
    enforce_jti_replay_protection: bool = True
    block_static_long_lived_keys_for_workloads: bool = True
    updated_at_epoch: float


class FederatedResourceAccessRequest(BaseModel):
    """Request payload checking 4D resource access with live federated/SCIM state."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    key_id: str
    actor_subject_id: str
    application_id: str | None = None
    source_ip: str | None = None
    origin: str | None = None
    now_epoch: float | None = None


class FederatedResourceAccessResponse(BaseModel):
    """Response payload describing federated four-dimensional resource access verdict."""

    model_config = ConfigDict(frozen=True)

    outcome: GovernanceDecisionOutcome
    allowed: bool
    reason_code: str
    resource_id: str
    resource_type: HistoricalResourceType
    workspace_id: str
    key_id: str
    actor_subject_id: str
    effective_scopes: tuple[str, ...]


class EnterpriseIamAuditEvent(BaseModel):
    """Secret-free IAM admission, SCIM lifecycle, and security policy audit record."""

    model_config = ConfigDict(frozen=True)

    audit_id: str
    timestamp_epoch: float
    action: str
    outcome: GovernanceDecisionOutcome
    reason_code: str
    workspace_id: str | None = None
    subject_id: str | None = None
    application_id: str | None = None
    credential_id: str | None = None
    details: Mapping[str, object] = Field(default_factory=dict)


class EnterpriseIamAuditListResponse(BaseModel):
    """Response payload returning chronological enterprise IAM audit events."""

    model_config = ConfigDict(frozen=True)

    events: tuple[EnterpriseIamAuditEvent, ...]
