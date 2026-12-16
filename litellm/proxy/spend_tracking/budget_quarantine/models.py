"""Immutable domain models, route tuples, and exceptions for budget quarantine."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Final

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

BUDGET_QUARANTINE_MANAGEMENT_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/billing-quarantine/scopes",
    "/management/v1/billing-quarantine/scopes/{scope_id}",
    "/management/v1/billing-quarantine/reconcile",
    "/management/v1/billing-quarantine/write-off",
    "/management/v1/billing-quarantine/alerts",
    "/management/v1/billing-quarantine/adjustments",
)

BUDGET_QUARANTINE_VIEW_ONLY_BLOCKED_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/billing-quarantine/scopes",
    "/management/v1/billing-quarantine/reconcile",
    "/management/v1/billing-quarantine/write-off",
)


class DeploymentBillingEdition(str, Enum):
    """Commercial deployment mode controlling whether usage reservations incur receivables."""

    SAAS = "saas"
    ON_PREM_LICENSE = "on_prem_license"


class AttemptSlotPhase(str, Enum):
    """Lifecycle phase of a physical execution slot."""

    ACTIVE = "active"
    QUARANTINED = "quarantined"
    RELEASED = "released"


class AttemptLiabilityStatus(str, Enum):
    """Financial commitment state of an attempt execution."""

    RESERVED = "reserved"
    PENDING_RECONCILIATION = "pending_reconciliation"
    SETTLED = "settled"
    PLATFORM_WRITTEN_OFF = "platform_written_off"
    LICENSE_EXEMPT = "license_exempt"


class RefusalCategory(str, Enum):
    """Machine-readable refusal classes distinguishing budget, rate/slot, and quarantine saturation."""

    BUDGET_EXCEEDED = "budget_exceeded"
    REQUEST_MAX_COST_EXCEEDED = "request_max_cost_exceeded"
    CONCURRENCY_SLOT_EXHAUSTED = "concurrency_slot_exhausted"
    QUARANTINE_CAPACITY_EXHAUSTED = "quarantine_capacity_exhausted"
    LOCAL_QUOTA_EXCEEDED = "local_quota_exceeded"


class ScopeCapacityAndBudgetConfig(BaseModel):
    """Per-scope configuration separating edition, hard budget, local quotas, and slot bounds."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    edition: DeploymentBillingEdition = DeploymentBillingEdition.SAAS
    hard_budget_limit_nanos: int | None = Field(default=None, ge=0)
    local_token_quota_limit: int | None = Field(default=None, ge=0)
    max_logical_connections: int = Field(default=128, ge=1)
    max_active_execution_slots: int = Field(default=32, ge=1)
    max_quarantine_slots: int = Field(default=8, ge=0)
    migrate_to_quarantine_on_disconnect: bool = True
    quarantine_observation_sla_seconds: float = Field(default=300.0, gt=0.0)
    pricing_version: str = "v1"


class AttemptExecutionRecord(BaseModel):
    """Four-way tracked record for an individual upstream attempt."""

    model_config = ConfigDict(frozen=True)

    attempt_id: str
    request_id: str
    scope_id: str
    attempt_index: int = Field(default=1, ge=1)
    edition: DeploymentBillingEdition
    pricing_version: str
    logical_connection_open: bool
    slot_phase: AttemptSlotPhase
    liability_status: AttemptLiabilityStatus
    reserved_upper_bound_nanos: int = Field(default=0, ge=0)
    settled_receivable_nanos: int = Field(default=0, ge=0)
    released_refund_nanos: int = Field(default=0, ge=0)
    external_vendor_cost_estimate_nanos: int = Field(default=0, ge=0)
    reserved_tokens: int = Field(default=0, ge=0)
    created_at_monotonic: float
    quarantined_at_monotonic: float | None = None
    settled_at_monotonic: float | None = None
    reconciliation_id: str | None = None
    write_off_adjustment_id: str | None = None


class QuarantineAlertEvent(BaseModel):
    """Operational alert emitted on quarantine saturation or observation SLA exceedance."""

    model_config = ConfigDict(frozen=True)

    alert_id: str
    scope_id: str
    attempt_id: str | None = None
    reason_code: str
    active_slots_in_use: int
    quarantine_slots_in_use: int
    max_quarantine_slots: int
    timestamp_epoch: float
    message: str


class AccountingAdjustmentEntry(BaseModel):
    """Audited write-off ledger entry recorded prior to closing customer reservation liability."""

    model_config = ConfigDict(frozen=True)

    adjustment_id: str
    scope_id: str
    request_id: str
    attempt_id: str
    approver_id: str
    authorization_ref: str
    reason: str
    original_reserved_nanos: int
    customer_charged_nanos: int
    platform_absorbed_nanos: int
    created_at_epoch: float


class ReconciliationReceipt(BaseModel):
    """Idempotent result returned upon delayed or repeated upstream reconciliation."""

    model_config = ConfigDict(frozen=True)

    reconciliation_id: str
    attempt_id: str
    scope_id: str
    idempotent_replay: bool
    settled_receivable_nanos: int
    released_difference_nanos: int
    platform_overage_absorbed_nanos: int
    external_vendor_actual_nanos: int
    slot_phase: AttemptSlotPhase
    liability_status: AttemptLiabilityStatus


class ScopeLedgerSummary(BaseModel):
    """Point-in-time four-way snapshot of connections, slots, quarantine, and finances."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    edition: DeploymentBillingEdition
    logical_connections_open: int
    active_execution_slots_in_use: int
    quarantine_slots_in_use: int
    max_active_execution_slots: int
    max_quarantine_slots: int
    settled_spend_nanos: int
    pending_reserved_nanos: int
    hard_budget_limit_nanos: int | None
    platform_usage_receivable_nanos: int
    platform_refund_total_nanos: int
    external_vendor_cost_estimate_total_nanos: int
    platform_absorbed_write_off_total_nanos: int
    local_tokens_in_use: int
    alert_count: int


class ScopeConfigUpsertRequest(BaseModel):
    """Control-plane request creating or updating a billing and quarantine scope."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    edition: DeploymentBillingEdition = DeploymentBillingEdition.SAAS
    hard_budget_limit_nanos: int | None = Field(default=None, ge=0)
    local_token_quota_limit: int | None = Field(default=None, ge=0)
    max_logical_connections: int = Field(default=128, ge=1)
    max_active_execution_slots: int = Field(default=32, ge=1)
    max_quarantine_slots: int = Field(default=8, ge=0)
    migrate_to_quarantine_on_disconnect: bool = True
    quarantine_observation_sla_seconds: float = Field(default=300.0, gt=0.0)
    pricing_version: str = "v1"


class ScopeStateResponse(BaseModel):
    """Response wrapper containing scope configuration and live four-way ledger summary."""

    model_config = ConfigDict(frozen=True)

    config: ScopeCapacityAndBudgetConfig
    summary: ScopeLedgerSummary


class ReconcileAttemptRequest(BaseModel):
    """Control-plane request for idempotent upstream billing settlement of an attempt."""

    model_config = ConfigDict(frozen=True)

    attempt_id: str
    reconciliation_id: str
    actual_cost_nanos: int = Field(ge=0)
    upstream_confirmed_ended: bool = True


class PlatformWriteOffRequest(BaseModel):
    """Control-plane request authorizing a platform-absorbed liability write-off."""

    model_config = ConfigDict(frozen=True)

    adjustment_id: str
    attempt_id: str
    approver_id: str
    authorization_ref: str
    reason: str
    customer_charged_nanos: int = Field(default=0, ge=0)


class AlertsListResponse(BaseModel):
    """Response listing recorded quarantine saturation and SLA diagnostic alerts."""

    model_config = ConfigDict(frozen=True)

    entries: tuple[QuarantineAlertEvent, ...]


class AdjustmentsListResponse(BaseModel):
    """Response listing recorded audited platform write-off adjustment entries."""

    model_config = ConfigDict(frozen=True)

    entries: tuple[AccountingAdjustmentEntry, ...]


class BudgetQuarantineRefusalError(HTTPException):
    """Structured HTTPException carrying explicit budget vs concurrency vs quarantine category."""

    def __init__(
        self,
        *,
        status_code: int,
        category: RefusalCategory,
        message: str,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.category: Final[RefusalCategory] = category
        payload: Final[Mapping[str, object]] = {
            "error": {
                "code": category.value,
                "category": category.value,
                "message": message,
                "type": "budget_quarantine_error",
                "details": details or {},
            }
        }
        super().__init__(status_code=status_code, detail=payload)
