"""Frozen Pydantic v2 domain, auth, and HTTP contract models for AskPepio control plane."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final, Literal, TypeAlias

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

GRANT_TYPE_TOKEN_EXCHANGE: Final = "urn:ietf:params:oauth:grant-type:token-exchange"
GRANT_TYPE_CLIENT_CREDENTIALS: Final = "client_credentials"
CLIENT_ASSERTION_TYPE_JWT_BEARER: Final = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
SUBJECT_TOKEN_TYPE_JWT: Final = "urn:ietf:params:oauth:token-type:jwt"
ISSUED_TOKEN_TYPE_ACCESS_TOKEN: Final = "urn:ietf:params:oauth:token-type:access_token"

CONSOLE_CLIENT_ASSERTION_TYP: Final = "ap-client+jwt"
ADMIN_SUBJECT_TOKEN_TYP: Final = "ap-admin+jwt"
REVOKE_CLIENT_ASSERTION_TYP: Final = "ap-revoke+jwt"

PLATFORM_SCOPES: Final = frozenset({"org.create", "org.update", "team.manage", "org_admin.assign"})
CORE_SETUP_SCOPES: Final = frozenset(
    {
        "gateway.privacy.read",
        "gateway.privacy.write",
        "gateway.privacy.test",
        "gateway.models.read",
        "gateway.models.write",
    }
)
SETUP_SCOPES: Final = CORE_SETUP_SCOPES | frozenset(
    {
        "gateway.audit.read",
        "gateway.providers.read",
        "gateway.providers.write",
        "cost.read",
        "cost.export",
        "budget.read",
        "budget.write",
    }
)
DEFAULT_WORKSPACE_SCOPES: Final = CORE_SETUP_SCOPES | frozenset(
    {
        "gateway.providers.read",
        "gateway.providers.write",
        "cost.read",
        "budget.read",
        "budget.write",
        "gateway.audit.read",
    }
)
GATEWAY_SCOPES: Final = SETUP_SCOPES | frozenset({"usage.settings.write", "cost.reconcile"})
ORG_ADMIN_SCOPES: Final = frozenset({"usage.read", "member.manage", "instance.manage"}) | GATEWAY_SCOPES
CONSOLE_ALLOWED_SCOPES: Final = PLATFORM_SCOPES | ORG_ADMIN_SCOPES
PROVISION_ALLOWED_SCOPES: Final = frozenset(
    {"member.provision", "key.provision", "key.inspect", "key.status", "gateway.context", "gateway.preferences"}
)
INSTANCE_SCOPED_PROVISION_SCOPES: Final = frozenset(
    {"key.provision", "key.inspect", "key.status", "gateway.context", "gateway.preferences"}
)
FORBIDDEN_SCOPES: Final = frozenset({"platform_admin.manage", "proxy_admin", "master", "root"})

AdminRole: TypeAlias = Literal["platform_admin", "org_admin"]
AdminGrantStatus: TypeAlias = Literal["active", "disabled"]
OrganizationStatus: TypeAlias = Literal["active", "disabled"]
InstanceKeyLifecycleStatus: TypeAlias = Literal["active", "paused", "revoked"]
OrgAdminAction: TypeAlias = Literal["assign", "revoke"]
OperationStatus: TypeAlias = Literal["pending", "succeeded", "failed"]
UsageAlignment: TypeAlias = Literal["utc", "rolling"]
UsageBucketLiteral: TypeAlias = Literal["2h", "24h", "window"]
UsageGroupByLiteral: TypeAlias = Literal["member", "instance", "organization"]
UsageCoverageLiteral: TypeAlias = Literal["complete", "partial"]

_MODEL_BUDGET_RAW_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class ModelMaxBudgetEntry(BaseModel):
    """Frozen per-model budget entry compatible with LiteLLM's ``BudgetConfig``."""

    model_config = ConfigDict(frozen=True)

    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        mapped: Final = _MODEL_BUDGET_RAW_ADAPTER.validate_python(value)
        budget_val: Final = mapped.get("max_budget", mapped.get("budget_limit"))
        duration_val: Final = mapped.get("budget_duration", mapped.get("time_period"))
        return {
            **{k: v for k, v in mapped.items() if k not in ("budget_limit", "time_period")},
            **({"max_budget": budget_val} if budget_val is not None else {}),
            **({"budget_duration": duration_val} if duration_val is not None else {}),
        }


ModelMaxBudgetValue: TypeAlias = ModelMaxBudgetEntry | float


class UsageCursorPayload(BaseModel):
    """Position and report identity for a continuation request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: AwareDatetime
    query_digest: str
    bucket_start: AwareDatetime | None
    member_id: str | None
    instance_id: str | None
    report_calls: int = Field(ge=0)
    report_tokens: int


# ---------------------------------------------------------------------------
# Database / Store Domain Records
# ---------------------------------------------------------------------------


class AdminGrantRecord(BaseModel):
    """Persisted row in ``AskPepio_AdminGrant``."""

    model_config = ConfigDict(frozen=True)

    grant_id: str
    issuer: str
    subject: str
    litellm_user_id: str
    role: AdminRole
    scopes: tuple[str, ...] = ()
    status: AdminGrantStatus = "active"
    created_at: datetime
    updated_at: datetime


class MgmtSessionRecord(BaseModel):
    """Persisted row in ``AskPepio_MgmtSession``."""

    model_config = ConfigDict(frozen=True)

    token_hash: str = Field(repr=False)
    jti: str
    client_id: str
    issuer: str
    subject: str
    litellm_user_id: str
    sid: str
    org_id: str | None = None
    target_type: str | None = None
    target_org_id: str | None = None
    member_id: str | None = None
    instance_id: str | None = None
    scopes: tuple[str, ...] = ()
    is_revocation_marker: bool = False
    expires_at: datetime
    revoked_at: datetime | None = None
    created_at: datetime


class MgmtSessionCreate(BaseModel):
    """Input payload for inserting a row into ``AskPepio_MgmtSession``."""

    model_config = ConfigDict(frozen=True)

    token_hash: str = Field(repr=False)
    jti: str
    client_id: str
    issuer: str
    subject: str
    litellm_user_id: str
    sid: str
    org_id: str | None = None
    target_type: str | None = None
    target_org_id: str | None = None
    member_id: str | None = None
    instance_id: str | None = None
    scopes: tuple[str, ...] = ()
    is_revocation_marker: bool = False
    expires_at: datetime
    revoked_at: datetime | None = None


class InstanceKeyBindingRecord(BaseModel):
    """Persisted row in ``AskPepio_InstanceKeyBinding``."""

    model_config = ConfigDict(frozen=True)

    binding_id: str
    org_id: str
    member_id: str
    instance_id: str
    key_id: str
    binding_version: int
    is_current: bool = True
    status: InstanceKeyLifecycleStatus = "active"
    block_reason: str | None = None
    team_id: str | None = None
    created_at: datetime
    updated_at: datetime


class InstanceKeyBindingCreateInput(BaseModel):
    """Input payload for inserting a row into ``AskPepio_InstanceKeyBinding``."""

    model_config = ConfigDict(frozen=True)

    org_id: str
    member_id: str
    instance_id: str
    key_id: str
    binding_version: int
    is_current: bool = True
    status: InstanceKeyLifecycleStatus = "active"
    block_reason: str | None = None
    team_id: str | None = None


class InstanceKeyBindingUpdateInput(BaseModel):
    """Input payload for updating status or currentness on ``AskPepio_InstanceKeyBinding``."""

    model_config = ConfigDict(frozen=True)

    is_current: bool | None = None
    status: InstanceKeyLifecycleStatus | None = None
    block_reason: str | None = None
    clear_block_reason: bool = False


class MemberQuotaSyncInput(BaseModel):
    """Input payload for syncing shared member quota onto ``LiteLLM_UserTable`` and optional team membership."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    team_id: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    max_parallel_requests: int | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue] = Field(default_factory=dict)
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    allowed_cache_controls: tuple[str, ...] = ()
    actor: str


class OperationRecord(BaseModel):
    """Persisted row in ``AskPepio_Operation``."""

    model_config = ConfigDict(frozen=True)

    id: str
    caller: str
    org_id: str = ""
    action: str
    operation_id: str
    request_digest: str
    status: OperationStatus
    http_status: int | None = None
    response_summary: Mapping[str, object] | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class BudgetRecord(BaseModel):
    """Snapshot of ``LiteLLM_BudgetTable`` used by AskPepio control-plane operations."""

    model_config = ConfigDict(frozen=True)

    budget_id: str
    max_budget: float | None = None
    soft_budget: float | None = None
    max_parallel_requests: int | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue] | None = None
    model_tpm_limit: Mapping[str, int] | None = None
    model_rpm_limit: Mapping[str, int] | None = None
    budget_duration: str | None = None
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    created_by: str = "askpepio"
    updated_by: str = "askpepio"


class OrganizationRecord(BaseModel):
    """Snapshot of ``LiteLLM_OrganizationTable`` with optional attached budget."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    organization_alias: str
    budget_id: str
    metadata: Mapping[str, object] = Field(default_factory=dict)
    models: tuple[str, ...] = ()
    spend: float = 0.0
    created_by: str = "askpepio"
    updated_by: str = "askpepio"
    litellm_budget_table: BudgetRecord | None = None


class TeamRecord(BaseModel):
    """Snapshot of ``LiteLLM_TeamTable``."""

    model_config = ConfigDict(frozen=True)

    team_id: str
    team_alias: str | None = None
    organization_id: str | None = None
    metadata: Mapping[str, object] = Field(default_factory=dict)
    max_budget: float | None = None
    models: tuple[str, ...] = ()
    max_parallel_requests: int | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    budget_duration: str | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue] = Field(default_factory=dict)
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    blocked: bool = False


class UserRecord(BaseModel):
    """Snapshot of ``LiteLLM_UserTable``."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    user_alias: str | None = None
    organization_id: str | None = None
    team_id: str | None = None
    user_role: str | None = None
    user_email: str | None = None
    max_budget: float | None = None
    models: tuple[str, ...] = ()
    metadata: Mapping[str, object] = Field(default_factory=dict)
    max_parallel_requests: int | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    allowed_cache_controls: tuple[str, ...] = ()
    model_max_budget: Mapping[str, ModelMaxBudgetValue] = Field(default_factory=dict)
    budget_limits: tuple[Mapping[str, object], ...] | None = None


class OrganizationMembershipRecord(BaseModel):
    """Snapshot of ``LiteLLM_OrganizationMembership``."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    organization_id: str
    user_role: str | None = None
    spend: float | None = 0.0
    budget_id: str | None = None

    created_at: datetime | None = None
    setup_scopes: tuple[str, ...] | None = None
    setup_version: int = 0
    setup_extended: bool = False

    def assignment_id(self) -> str:
        # A re-created membership must not inherit an earlier assignment's permissions.
        identity: Final = f"{self.user_id}/{self.created_at}"
        return hashlib.sha256(identity.encode()).hexdigest()

    def access_resource(self) -> str:
        return "admin-access/" + self.assignment_id()

    def allowed_scopes(self, grant: AdminGrantRecord) -> frozenset[str]:
        base: Final = ORG_ADMIN_SCOPES - GATEWAY_SCOPES
        inherited: Final = frozenset(grant.scopes) | (
            base if grant.role != "org_admin" or not grant.scopes else frozenset[str]()
        )
        if self.setup_scopes is None:
            standard: Final = grant.role == "org_admin" and frozenset(grant.scopes) == base
            if standard and self.user_role == "org_admin" and os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") == "1":
                return inherited | DEFAULT_WORKSPACE_SCOPES
            return inherited
        managed: Final = SETUP_SCOPES if self.setup_extended else CORE_SETUP_SCOPES
        return (inherited - managed) | managed.intersection(self.setup_scopes)


class TeamMembershipRecord(BaseModel):
    """Snapshot of ``LiteLLM_TeamMembership``."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    team_id: str
    spend: float = 0.0
    total_spend: float = 0.0
    budget_id: str | None = None


class VerificationTokenRecord(BaseModel):
    """Snapshot of ``LiteLLM_VerificationToken``."""

    model_config = ConfigDict(frozen=True)

    token: str = Field(repr=False)
    key_id: str | None = None
    key_name: str | None = None
    key_alias: str | None = None
    models: tuple[str, ...] = ()
    user_id: str | None = None
    team_id: str | None = None
    organization_id: str | None = None
    max_parallel_requests: int | None = None
    metadata: Mapping[str, object] = Field(default_factory=dict)
    blocked: bool | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    allowed_cache_controls: tuple[str, ...] = ()
    allowed_routes: tuple[str, ...] = ()
    key_type: str | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue] = Field(default_factory=dict)
    budget_id: str | None = None
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ---------------------------------------------------------------------------
# Store Write Input Models
# ---------------------------------------------------------------------------


class OrganizationCreateInput(BaseModel):
    """Input payload to create an organization and its required budget row."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    organization_alias: str
    models: tuple[str, ...] = ()
    max_budget: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    metadata: Mapping[str, object] = Field(default_factory=dict)
    actor: str


class OrganizationUpdateInput(BaseModel):
    """Input payload to update an existing organization and its attached budget row."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    organization_alias: str
    budget_id: str | None = None
    models: tuple[str, ...] | None = None
    max_budget: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    metadata: Mapping[str, object] = Field(default_factory=dict)
    actor: str


class TeamUpsertInput(BaseModel):
    """Input payload to create or update a team inside an organization."""

    model_config = ConfigDict(frozen=True)

    team_id: str
    team_alias: str
    organization_id: str
    models: tuple[str, ...] | None = None
    max_budget: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    metadata: Mapping[str, object] | None = None


class UserUpsertInput(BaseModel):
    """Input payload to create or update a ``LiteLLM_UserTable`` row."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None = Field(default=None, repr=False)
    organization_id: str | None = None
    team_id: str | None = None
    user_role: str = "internal_user"
    models: tuple[str, ...] | None = None
    metadata: Mapping[str, object] | None = None


class VerificationTokenCreateInput(BaseModel):
    """Input payload to insert a projected ``LiteLLM_VerificationToken`` row."""

    model_config = ConfigDict(frozen=True)

    token: str = Field(repr=False)
    key_alias: str
    user_id: str
    organization_id: str
    team_id: str | None = None
    models: tuple[str, ...]
    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    max_parallel_requests: int | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue] = Field(default_factory=dict)
    allowed_cache_controls: tuple[str, ...] = ()
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    allowed_routes: tuple[str, ...] = ("llm_api_routes",)
    key_type: str = "llm_api"
    metadata: Mapping[str, object] = Field(default_factory=dict)
    created_by: str


class VerificationTokenUpdateInput(BaseModel):
    """Input payload to update fields on an existing ``LiteLLM_VerificationToken`` row."""

    model_config = ConfigDict(frozen=True)

    blocked: bool | None = None
    organization_id: str | None = None
    models: tuple[str, ...] | None = None
    key_type: str | None = None
    allowed_routes: tuple[str, ...] | None = None
    metadata: Mapping[str, object] | None = None
    updated_by: str


# ---------------------------------------------------------------------------
# JWT Verification & Management Session Contracts (§3.2, §3.3)
# ---------------------------------------------------------------------------


class VerifiedConsoleAssertion(BaseModel):
    """Verified ``ap-client+jwt`` assertion from ``askpepio-console``."""

    model_config = ConfigDict(frozen=True)

    kid: str
    jti: str
    iss: str
    sub: str
    aud: str
    iat: int
    exp: int


class VerifiedAdminSubjectToken(BaseModel):
    """Verified ``ap-admin+jwt`` subject token issued by the trusted AskPepio identity issuer."""

    model_config = ConfigDict(frozen=True)

    kid: str
    jti: str
    iss: str
    sub: str
    aud: str
    client_id: str
    sid: str
    scope: str
    scopes: tuple[str, ...]
    org_id: str | None = None
    target_type: str | None = None
    target_org_id: str | None = None
    iat: int
    exp: int


class VerifiedProvisionAssertion(BaseModel):
    """Verified ``ap-client+jwt`` assertion from ``askpepio-provision``."""

    model_config = ConfigDict(frozen=True)

    kid: str
    jti: str
    iss: str
    sub: str
    aud: str
    org_id: str
    member_id: str
    instance_id: str | None = None
    scope: str
    scopes: tuple[str, ...]
    iat: int
    exp: int


class VerifiedRevokeAssertion(BaseModel):
    """Verified ``ap-revoke+jwt`` assertion for session revocation."""

    model_config = ConfigDict(frozen=True)

    kid: str
    jti: str
    iss: str
    sub: str
    aud: str
    admin_id: str
    sid: str
    action: Literal["session.revoke"]
    iat: int
    exp: int


class AuthenticatedMgmtCaller(BaseModel):
    """Authenticated caller identity resolved from ``AskPepio_MgmtSession``."""

    model_config = ConfigDict(frozen=True)

    token_hash: str = Field(repr=False)
    client_id: str
    issuer: str
    subject: str
    litellm_user_id: str
    sid: str
    org_id: str | None = None
    target_type: str | None = None
    target_org_id: str | None = None
    member_id: str | None = None
    instance_id: str | None = None
    scopes: tuple[str, ...]
    expires_at: datetime


class TokenExchangeResponse(BaseModel):
    """OAuth 2.0 / RFC 8693 response for ``POST /management/v1/askpepio/token``."""

    model_config = ConfigDict(frozen=True)

    access_token: str = Field(repr=False)
    issued_token_type: Literal["urn:ietf:params:oauth:token-type:access_token"] = ISSUED_TOKEN_TYPE_ACCESS_TOKEN
    token_type: Literal["Bearer"] = "Bearer"
    expires_in: int
    scope: str


class OAuthErrorResponse(BaseModel):
    """Standard OAuth error response body."""

    model_config = ConfigDict(frozen=True)

    error: str
    error_description: str | None = None


# ---------------------------------------------------------------------------
# Restricted Control-Plane HTTP Contracts (§3.5, §3.6)
# ---------------------------------------------------------------------------


class AskPepioErrorResponse(BaseModel):
    """Error response returned by AskPepio management endpoints."""

    model_config = ConfigDict(frozen=True)

    error: str
    message: str | None = None


class OperationStatusResponse(BaseModel):
    """Response for ``GET /management/v1/askpepio/operations/{operation_id}``."""

    model_config = ConfigDict(frozen=True)

    operation_id: str
    action: str
    org_id: str
    status: OperationStatus
    http_status: int | None = None
    result: Mapping[str, object] | None = None
    error_code: str | None = None


class PlatformAdminPutRequest(BaseModel):
    """Request for ``PUT /management/v1/askpepio/platform-admins/{admin_id}``."""

    model_config = ConfigDict(frozen=True)

    issuer: str | None = None
    scopes: tuple[str, ...] = ()
    status: AdminGrantStatus = "active"


class PlatformAdminPutResponse(BaseModel):
    """Response for ``PUT /management/v1/askpepio/platform-admins/{admin_id}``."""

    model_config = ConfigDict(frozen=True)

    admin_id: str
    litellm_user_id: str
    scopes: tuple[str, ...]
    status: AdminGrantStatus


class OrganizationPutRequest(BaseModel):
    """Request for ``PUT /management/v1/askpepio/organizations/{org_id}``."""

    model_config = ConfigDict(frozen=True)

    organization_alias: str = Field(min_length=1)
    models: tuple[str, ...] | None = None
    max_budget: float | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    status: OrganizationStatus | None = None
    auto_provision_enabled: bool | None = None


class OrganizationPutResponse(BaseModel):
    """Response for ``PUT /management/v1/askpepio/organizations/{org_id}``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    organization_alias: str
    status: OrganizationStatus
    version: int
    models: tuple[str, ...]


class TeamPutRequest(BaseModel):
    """Request for ``PUT /management/v1/askpepio/organizations/{org_id}/teams/{team_id}``."""

    model_config = ConfigDict(frozen=True)

    team_alias: str = Field(min_length=1)
    models: tuple[str, ...] | None = None
    max_budget: float | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)


class TeamPutResponse(BaseModel):
    """Response for ``PUT /management/v1/askpepio/organizations/{org_id}/teams/{team_id}``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    team_id: str
    team_alias: str
    models: tuple[str, ...]


class OrgAdminPutRequest(BaseModel):
    """Request for ``PUT /management/v1/askpepio/organizations/{org_id}/admins/{admin_id}``."""

    model_config = ConfigDict(frozen=True)

    action: OrgAdminAction = "assign"
    scopes: tuple[str, ...] | None = None


class OrgAdminPutResponse(BaseModel):
    """Response for ``PUT /management/v1/askpepio/organizations/{org_id}/admins/{admin_id}``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    admin_id: str
    litellm_user_id: str
    user_role: str
    active: bool


class MemberProvisionRequest(BaseModel):
    """Request for ``PUT /management/v1/askpepio/organizations/{org_id}/members/{member_id}``."""

    model_config = ConfigDict(frozen=True)

    legacy_key_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$", repr=False)
    email_only: bool = False
    user_email: str | None = Field(default=None, max_length=254, pattern=r"^[^@\s]+@[^@\s]+$", repr=False)
    team_id: str | None = None
    models: tuple[str, ...] | None = None


class MemberProvisionResponse(BaseModel):
    """Response for ``PUT /management/v1/askpepio/organizations/{org_id}/members/{member_id}``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    user_id: str
    role: str
    legacy_key_verified: bool = False
    team_id: str | None = None


class ModelConfiguration(BaseModel):
    """Per-model capability metadata returned alongside provisioned/inspected instance keys."""

    model_config = ConfigDict(frozen=True)

    max_input_tokens: int | None = None


class InstanceKeyProvisionRequest(BaseModel):
    """Request for ``PUT .../instances/{instance_id}/key``."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(min_length=1, repr=False)
    key_id: str = Field(min_length=1)
    template_ref: str = "open-sol"
    team_id: str | None = None


class InstanceKeyResponse(BaseModel):
    """Response for ``PUT .../instances/{instance_id}/key``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    user_id: str
    instance_id: str
    team_id: str | None = None
    key_id: str
    binding_version: int = 1
    status: InstanceKeyLifecycleStatus = "active"
    active: bool
    models: tuple[str, ...]
    model_configurations: Mapping[str, ModelConfiguration]


class InstanceKeyInspectResponse(BaseModel):
    """Response for ``GET .../instances/{instance_id}/key`` (never includes plaintext key)."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    user_id: str
    instance_id: str
    team_id: str | None = None
    key_id: str
    binding_version: int = 1
    status: InstanceKeyLifecycleStatus = "active"
    block_reason: str | None = None
    active: bool
    blocked: bool
    member_email_missing: bool = False
    models: tuple[str, ...]
    model_configurations: Mapping[str, ModelConfiguration]


class InstanceKeyStatusPatchRequest(BaseModel):
    """Request for ``PATCH .../instances/{instance_id}/key/status``."""

    model_config = ConfigDict(frozen=True)

    key_id: str = Field(min_length=1)
    binding_version: int = Field(ge=1)
    status: InstanceKeyLifecycleStatus
    reason: str = Field(min_length=1)
    operation_id: str | None = None


class InstanceKeyStatusPatchResponse(BaseModel):
    """Response for ``PATCH .../instances/{instance_id}/key/status``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    member_id: str
    instance_id: str
    key_id: str
    binding_version: int
    status: InstanceKeyLifecycleStatus
    active: bool
    blocked: bool
    reason: str | None = None


class MemberStatusPatchRequest(BaseModel):
    """Request for ``PATCH /management/v1/askpepio/organizations/{org_id}/members/{member_id}/status``."""

    model_config = ConfigDict(frozen=True)

    status: OrganizationStatus
    reason: str | None = None
    unblock_key_ids: tuple[str, ...] = ()


class MemberStatusPatchResponse(BaseModel):
    """Response for ``PATCH /management/v1/askpepio/organizations/{org_id}/members/{member_id}/status``."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    member_id: str
    status: OrganizationStatus
    affected_key_ids: tuple[str, ...]


class UsageStoreQuery(BaseModel):
    """Validated query parameters passed to the SpendLogs usage store."""

    model_config = ConfigDict(frozen=True)

    organization_id: str
    start_at: datetime
    end_at: datetime
    as_of: datetime
    bucket: UsageBucketLiteral
    group_by: UsageGroupByLiteral
    limit: int = Field(default=100, ge=1, le=500)
    alignment: UsageAlignment = "utc"
    member_id: str | None = None
    instance_id: str | None = None
    after: UsageCursorPayload | None = None

    @model_validator(mode="after")
    def _validate_window(self) -> UsageStoreQuery:
        if self.end_at <= self.start_at:
            raise ValueError("'to' must be strictly greater than 'from'")
        if (self.end_at - self.start_at).total_seconds() > 30 * 86400:
            raise ValueError("Usage query window must not exceed 30 days")
        return self


class UsageRow(BaseModel):
    """Aggregated usage row returned by ``GET /organizations/{org_id}/usage``."""

    model_config = ConfigDict(frozen=True)

    bucket_start: datetime | None = None
    bucket_end: datetime | None = None
    organization_id: str | None = None
    member_id: str | None = None
    instance_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int
    calls: int


class UsageStoreResult(BaseModel):
    """Raw store result containing page rows, pagination flag, and unattributed-row indicator."""

    model_config = ConfigDict(frozen=True)

    rows: tuple[UsageRow, ...]
    has_more: bool
    has_unattributed_rows: bool
    report_calls: int
    report_tokens: int
    report_input: int | None = None
    report_output: int | None = None


class UsageTotals(BaseModel):
    model_config = ConfigDict(frozen=True)
    calls: int
    total_tokens: int
    input_tokens: int | None
    output_tokens: int | None


class UsageResponse(BaseModel):
    """Response for ``GET /management/v1/askpepio/organizations/{org_id}/usage``."""

    model_config = ConfigDict(frozen=True)

    as_of: datetime
    has_unattributed: bool = False
    totals: UsageTotals | None = None
    coverage: UsageCoverageLiteral
    rows: tuple[UsageRow, ...]
    next_cursor: str | None = None
