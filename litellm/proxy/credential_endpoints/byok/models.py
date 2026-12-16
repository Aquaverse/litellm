"""Immutable domain models, route constants, and exceptions for workspace BYOK governance."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Final, Never

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.spend_tracking.budget_quarantine.models import DeploymentBillingEdition

BYOK_MANAGEMENT_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/byok/credentials",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/rotate",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/revoke",
    "/management/v1/byok/bindings",
    "/management/v1/byok/bindings/{workspace_id}",
    "/management/v1/byok/ledger/{workspace_id}",
    "/management/v1/byok/audit",
)

BYOK_VIEW_ONLY_BLOCKED_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/byok/credentials",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/rotate",
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/revoke",
    "/management/v1/byok/bindings",
)


class ByokCredentialMode(str, Enum):
    """Execution credential fallback mode bound to a workspace scope and provider."""

    BYOK_ONLY = "byok_only"
    BYOK_THEN_PLATFORM = "byok_then_platform"


class ByokUnavailableReason(str, Enum):
    """Explicit unavailability classification separating transient failures from circuit-locking events."""

    NOT_CONFIGURED = "not_configured"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    ADMIN_REVOKED = "admin_revoked"
    ROTATION_FAILED = "rotation_failed"


class ByokBindingCircuitState(str, Enum):
    """Circuit state controlling whether a binding admits traffic or stays locked pending admin action."""

    ACTIVE = "active"
    CREDENTIAL_ACTION_REQUIRED = "credential_action_required"


class ByokCredentialStatus(str, Enum):
    """Lifecycle status of an encrypted workspace upstream provider credential."""

    ACTIVE = "active"
    ADMIN_REVOKED = "admin_revoked"
    ROTATION_FAILED = "rotation_failed"


class CredentialSourceKind(str, Enum):
    """Credential source recorded per attempt for accounting separation."""

    CUSTOMER_BYOK = "customer_byok"
    PLATFORM = "platform"


class ByokCredentialUpsertRequest(BaseModel):
    """Write-only payload to create or update a workspace upstream provider credential."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str = Field(min_length=1)
    credential_name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    api_key: str = Field(min_length=1, repr=False)
    api_base: str | None = None
    organization: str | None = None
    extra_headers: Mapping[str, str] = Field(default_factory=dict, repr=False)


class ByokCredentialRotateRequest(BaseModel):
    """Write-only payload to atomically rotate an encrypted workspace BYOK secret to a new version."""

    model_config = ConfigDict(frozen=True)

    new_api_key: str = Field(min_length=1, repr=False)
    new_api_base: str | None = None
    new_organization: str | None = None
    new_extra_headers: Mapping[str, str] | None = Field(default=None, repr=False)
    simulate_rotation_failure: bool = False
    failure_detail: str | None = None


class ByokCredentialRevokeRequest(BaseModel):
    """Request payload to actively revoke a workspace BYOK credential and lock bound traffic."""

    model_config = ConfigDict(frozen=True)

    reason: str = "admin_revoked"


class ByokCredentialPublicView(BaseModel):
    """Sanitized public view of a workspace BYOK credential containing zero plaintext secret material."""

    model_config = ConfigDict(frozen=True)

    credential_id: str
    workspace_id: str
    credential_name: str
    provider: str
    version: int
    masked_secret: str = "********"
    secret_fingerprint: str
    api_base: str | None = None
    organization: str | None = None
    status: ByokCredentialStatus
    unavailable_reason: ByokUnavailableReason | None = None
    created_at_epoch: float
    updated_at_epoch: float
    updated_by: str


class ByokCredentialListResponse(BaseModel):
    """Response listing sanitized workspace BYOK credentials without plaintext secrets."""

    model_config = ConfigDict(frozen=True)

    data: tuple[ByokCredentialPublicView, ...]


class ByokCredentialDeleteResponse(BaseModel):
    """Response confirming credential deletion and reporting any circuit-locked bindings."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    credential_name: str
    deleted: bool
    circuit_locked_bindings: int


class ByokBindingUpsertRequest(BaseModel):
    """Request configuring a workspace provider credential binding, edition, and fallback mode."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str = Field(min_length=1)
    scope_key: str = Field(default="default", min_length=1)
    provider: str = Field(min_length=1)
    credential_name: str | None = None
    edition: DeploymentBillingEdition = DeploymentBillingEdition.SAAS
    mode: ByokCredentialMode = ByokCredentialMode.BYOK_ONLY
    platform_billing_disclosure_accepted: bool = False
    acknowledge_action_required_recovery: bool = False
    billing_scope_id: str | None = None


class ByokBindingRecord(BaseModel):
    """Snapshot of a workspace scope provider binding and its revocation circuit breaker state."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    scope_key: str
    provider: str
    credential_name: str | None
    edition: DeploymentBillingEdition
    mode: ByokCredentialMode
    platform_billing_disclosure_accepted: bool
    disclosure_accepted_by: str | None
    disclosure_accepted_at_epoch: float | None
    circuit_state: ByokBindingCircuitState
    unavailable_reason: ByokUnavailableReason | None
    binding_epoch: int
    recovered_min_epoch: int
    billing_scope_id: str
    updated_at_epoch: float
    updated_by: str


class ByokBindingListResponse(BaseModel):
    """Response listing workspace BYOK bindings and circuit states."""

    model_config = ConfigDict(frozen=True)

    data: tuple[ByokBindingRecord, ...]


class ByokWorkSubmission(BaseModel):
    """Immutable admission token capturing the binding epoch when sync or batch work was submitted."""

    model_config = ConfigDict(frozen=True)

    work_id: str
    workspace_id: str
    scope_key: str
    provider: str
    submitted_binding_epoch: int
    is_queued_batch_item: bool = False


class ByokAttemptResolution(BaseModel):
    """Resolved credential source and secret handle for a single upstream attempt."""

    model_config = ConfigDict(frozen=True)

    work_id: str
    attempt_id: str
    attempt_index: int
    workspace_id: str
    scope_key: str
    provider: str
    edition: DeploymentBillingEdition
    source: CredentialSourceKind
    credential_name: str | None
    credential_version: int | None
    resolved_api_key: str | None = Field(default=None, repr=False)
    resolved_api_base: str | None = None
    resolved_organization: str | None = None
    resolved_extra_headers: Mapping[str, str] = Field(default_factory=dict, repr=False)
    source_switched: bool = False
    switch_reason: ByokUnavailableReason | None = None
    platform_reservation_attempt_id: str | None = None


class ByokSettlementRecord(BaseModel):
    """Dual-ledger cost record separating platform receivables from external vendor direct estimates."""

    model_config = ConfigDict(frozen=True)

    settlement_id: str
    request_id: str
    work_id: str
    attempt_id: str
    workspace_id: str
    provider: str
    edition: DeploymentBillingEdition
    credential_source: CredentialSourceKind
    credential_version: int | None
    platform_receivable_nanos: int
    external_vendor_direct_estimate_nanos: int
    credential_source_switch: bool
    switch_reason: str | None
    settled_at_epoch: float


class ByokWorkspaceLedgerSummary(BaseModel):
    """Aggregated workspace BYOK accounting summary separating platform and vendor-direct totals."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str
    edition: DeploymentBillingEdition | None
    total_platform_receivable_nanos: int
    total_external_vendor_direct_estimate_nanos: int
    byok_attempt_count: int
    platform_fallback_attempt_count: int
    blocked_attempt_count: int
    settlements: tuple[ByokSettlementRecord, ...]


class ByokAuditEvent(BaseModel):
    """Secret-free governance audit event covering credential lifecycle, switches, and circuit blocks."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    event_type: str
    workspace_id: str
    scope_key: str
    provider: str
    credential_name: str | None
    credential_version: int | None
    edition: str
    mode: str
    circuit_state: str
    reason: str | None
    actor_id: str
    work_id: str | None = None
    created_at_epoch: float


class ByokAuditListResponse(BaseModel):
    """Response listing secret-free BYOK audit events."""

    model_config = ConfigDict(frozen=True)

    data: tuple[ByokAuditEvent, ...]


class ByokCredentialUnavailableError(ValueError):
    """Domain error raised when no authorized credential can be used for an attempt."""

    def __init__(
        self,
        *,
        message: str,
        code: str = "credential_unavailable",
        status_code: int = 422,
        unavailable_reason: ByokUnavailableReason | None = None,
        circuit_state: ByokBindingCircuitState = ByokBindingCircuitState.ACTIVE,
        workspace_id: str = "",
        provider: str = "",
    ) -> None:
        super().__init__(message)
        self.message: Final[str] = message
        self.code: Final[str] = code
        self.status_code: Final[int] = status_code
        self.unavailable_reason: Final[ByokUnavailableReason | None] = unavailable_reason
        self.circuit_state: Final[ByokBindingCircuitState] = circuit_state
        self.workspace_id: Final[str] = workspace_id
        self.provider: Final[str] = provider


def raise_byok_http_error(
    *,
    code: str,
    message: str,
    status_code: int = 422,
    unavailable_reason: str | None = None,
    circuit_state: str | None = None,
) -> Never:
    """Raise a structured HTTPException matching proxy error envelope conventions."""
    payload: Final[dict[str, object]] = {  # mutable-ok: constructs OpenAI-style FastAPI error detail dict
        "code": code,
        "message": message,
        "type": "byok_credential_error",
    }
    if unavailable_reason is not None:
        payload["unavailable_reason"] = unavailable_reason
    if circuit_state is not None:
        payload["circuit_state"] = circuit_state
    raise HTTPException(status_code=status_code, detail={"error": payload})
