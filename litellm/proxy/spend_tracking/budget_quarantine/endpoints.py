"""Management HTTP endpoints for dual-edition budget quarantine and reconciliation."""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.budget_quarantine.ledger import (
    BudgetQuarantineCoordinator,
    get_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.budget_quarantine.models import (
    AccountingAdjustmentEntry,
    AdjustmentsListResponse,
    AlertsListResponse,
    PlatformWriteOffRequest,
    ReconcileAttemptRequest,
    ReconciliationReceipt,
    ScopeCapacityAndBudgetConfig,
    ScopeConfigUpsertRequest,
    ScopeLedgerSummary,
    ScopeStateResponse,
)
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

router: Final[APIRouter] = APIRouter(tags=["Budget & Quarantine"])


def _authorize_billing_admin(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    require_mutation: bool,
) -> None:
    is_admin: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    is_view_only: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
    is_mgmt_key: Final[bool] = user_api_key_dict.key_type == LiteLLMKeyType.MANAGEMENT

    if require_mutation:
        if is_view_only:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": {
                        "code": "admin_view_only_mutation_forbidden",
                        "message": "View-only admin credentials cannot mutate billing quarantine state.",
                    }
                },
            )
        if not (is_admin or is_mgmt_key):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": {
                        "code": "management_authorization_required",
                        "message": "Management admin authorization is required for billing quarantine mutations.",
                    }
                },
            )
    elif not (is_admin or is_view_only or is_mgmt_key):
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "code": "management_authorization_required",
                    "message": "Management admin authorization is required for billing quarantine inspection.",
                }
            },
        )


@router.post("/management/v1/billing-quarantine/scopes", response_model=ScopeStateResponse)
async def upsert_billing_quarantine_scope(
    request: ScopeConfigUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ScopeStateResponse:
    """Create or update commercial edition, hard budget, quota, and quarantine bounds for a scope."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    config: Final[ScopeCapacityAndBudgetConfig] = ScopeCapacityAndBudgetConfig(
        scope_id=request.scope_id,
        edition=request.edition,
        hard_budget_limit_nanos=request.hard_budget_limit_nanos,
        local_token_quota_limit=request.local_token_quota_limit,
        max_logical_connections=request.max_logical_connections,
        max_active_execution_slots=request.max_active_execution_slots,
        max_quarantine_slots=request.max_quarantine_slots,
        migrate_to_quarantine_on_disconnect=request.migrate_to_quarantine_on_disconnect,
        quarantine_observation_sla_seconds=request.quarantine_observation_sla_seconds,
        pricing_version=request.pricing_version,
    )
    summary: Final[ScopeLedgerSummary] = coordinator.configure_scope(config)
    return ScopeStateResponse(config=config, summary=summary)


@router.get("/management/v1/billing-quarantine/scopes/{scope_id}", response_model=ScopeStateResponse)
async def get_billing_quarantine_scope(
    scope_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ScopeStateResponse:
    """Retrieve four-way ledger summary and bounds for a configured billing quarantine scope."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=False)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    config: Final[ScopeCapacityAndBudgetConfig] = coordinator.get_config(scope_id)
    summary: Final[ScopeLedgerSummary] = coordinator.get_scope_summary(scope_id)
    return ScopeStateResponse(config=config, summary=summary)


@router.post("/management/v1/billing-quarantine/reconcile", response_model=ReconciliationReceipt)
async def reconcile_billing_quarantine_attempt(
    request: ReconcileAttemptRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ReconciliationReceipt:
    """Idempotently settle delayed upstream cost for a reserved or quarantined attempt."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    return coordinator.reconcile_attempt_settlement(
        request.reconciliation_id,
        attempt_id=request.attempt_id,
        actual_cost_nanos=request.actual_cost_nanos,
        upstream_confirmed_ended=request.upstream_confirmed_ended,
    )


@router.post("/management/v1/billing-quarantine/write-off", response_model=AccountingAdjustmentEntry)
async def write_off_billing_quarantine_attempt(
    request: PlatformWriteOffRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AccountingAdjustmentEntry:
    """Record an audited accounting write-off entry prior to closing customer reservation liability."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    return coordinator.authorize_platform_write_off(
        adjustment_id=request.adjustment_id,
        attempt_id=request.attempt_id,
        approver_id=request.approver_id,
        authorization_ref=request.authorization_ref,
        reason=request.reason,
        customer_charged_nanos=request.customer_charged_nanos,
    )


@router.get("/management/v1/billing-quarantine/alerts", response_model=AlertsListResponse)
async def list_billing_quarantine_alerts(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_id: str | None = None,
) -> AlertsListResponse:
    """List recorded quarantine saturation and observation SLA alerts."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=False)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    return AlertsListResponse(entries=coordinator.list_alerts(scope_id=scope_id))


@router.get("/management/v1/billing-quarantine/adjustments", response_model=AdjustmentsListResponse)
async def list_billing_quarantine_adjustments(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_id: str | None = None,
) -> AdjustmentsListResponse:
    """List recorded platform write-off accounting adjustment audit entries."""
    _authorize_billing_admin(user_api_key_dict=user_api_key_dict, require_mutation=False)
    coordinator: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    return AdjustmentsListResponse(entries=coordinator.list_adjustments(scope_id=scope_id))
