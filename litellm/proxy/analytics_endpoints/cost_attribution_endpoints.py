"""HTTP management and analytics endpoints for four-layer cost attribution and zero-output settlement."""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.cost_attribution.ledger import (
    CostAttributionCoordinator,
    get_cost_attribution_coordinator,
)
from litellm.proxy.spend_tracking.cost_attribution.models import (
    AttemptAttributionRecord,
    AttemptRecordCreateRequest,
    AttemptSettlementReceipt,
    AttemptSettleRequest,
    CostAttributionAnalyticsSummaryResponse,
    GenerationOutcomeUpdateRequest,
    InternalInspectionCostRecord,
    InternalInspectionRecordRequest,
    LocalObservabilityReceipt,
    LogicalGenerationCreateRequest,
    LogicalGenerationRecord,
    PlatformInspectionBudgetConfig,
    PlatformInspectionBudgetState,
    PreAdmissionRejectionCreateRequest,
    PreAdmissionRejectionRecord,
)
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

router: Final[APIRouter] = APIRouter(tags=["Budget & Spend Tracking"])


def _authorize_cost_analytics_caller(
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
                        "message": "View-only admin credentials cannot mutate cost attribution ledgers.",
                    }
                },
            )
        if not (is_admin or is_mgmt_key):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": {
                        "code": "management_authorization_required",
                        "message": "Management admin authorization is required for cost attribution mutations.",
                    }
                },
            )
    elif not (is_admin or is_view_only or is_mgmt_key):
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "code": "management_authorization_required",
                    "message": "Management admin authorization is required for cost attribution analytics.",
                }
            },
        )


@router.post(
    "/management/v1/cost-attribution/inspection-budgets",
    response_model=PlatformInspectionBudgetState,
)
async def upsert_cost_attribution_inspection_budget(
    request: PlatformInspectionBudgetConfig,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> PlatformInspectionBudgetState:
    """Configure platform internal classifier cost and call limits for pre-cache dual inspection."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.configure_inspection_budget(request)


@router.post(
    "/management/v1/cost-attribution/pre-admission-rejections",
    response_model=PreAdmissionRejectionRecord,
)
async def record_cost_attribution_pre_admission_rejection(
    request: PreAdmissionRejectionCreateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> PreAdmissionRejectionRecord:
    """Record a pre-admission refusal outside admitted logical generation denominator N."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.record_pre_admission_rejection(request)


@router.post(
    "/management/v1/cost-attribution/internal-inspections",
    response_model=InternalInspectionCostRecord,
)
async def record_cost_attribution_internal_inspection(
    request: InternalInspectionRecordRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> InternalInspectionCostRecord:
    """Execute or record a platform-borne internal inspection without adding customer attempts or N."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.execute_or_record_internal_inspection(request)


@router.post(
    "/management/v1/cost-attribution/generations",
    response_model=LogicalGenerationRecord,
)
async def create_cost_attribution_generation(
    request: LogicalGenerationCreateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> LogicalGenerationRecord:
    """Register one admitted logical generation counted once in analytics denominator N."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.create_logical_generation(request)


@router.post(
    "/management/v1/cost-attribution/generations/{generation_id}/outcome",
    response_model=LogicalGenerationRecord,
)
async def update_cost_attribution_generation_outcome(
    generation_id: str,
    request: GenerationOutcomeUpdateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> LogicalGenerationRecord:
    """Update outcome and strict-schema verification verdict for an admitted logical generation."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.update_generation_outcome(generation_id, request)


@router.get(
    "/management/v1/cost-attribution/generations/{generation_id}/receipt",
    response_model=LocalObservabilityReceipt,
)
async def get_cost_attribution_generation_receipt(
    generation_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> LocalObservabilityReceipt:
    """Retrieve a redacted metadata-only four-layer attribution receipt for generation_id."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=False)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.get_generation_receipt(generation_id)


@router.post(
    "/management/v1/cost-attribution/attempts",
    response_model=AttemptAttributionRecord,
)
async def record_cost_attribution_attempt(
    request: AttemptRecordCreateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AttemptAttributionRecord:
    """Record an upstream attempt under a logical generation in pending or confirmed settlement state."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.record_attempt(request)


@router.post(
    "/management/v1/cost-attribution/attempts/settle",
    response_model=AttemptSettlementReceipt,
)
async def settle_cost_attribution_attempt(
    request: AttemptSettleRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AttemptSettlementReceipt:
    """Idempotently settle confirmed attempt usage and apply per-attempt zero-output insurance."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=True)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.settle_attempt(request)


@router.get(
    "/management/v1/analytics/cost-attribution/summary",
    response_model=CostAttributionAnalyticsSummaryResponse,
)
async def get_cost_attribution_analytics_summary(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_id: str | None = None,
    window_start_epoch: float | None = None,
    window_end_epoch: float | None = None,
) -> CostAttributionAnalyticsSummaryResponse:
    """Compute four-layer cost attribution totals, refusal rates, and model/provider slices."""
    _authorize_cost_analytics_caller(user_api_key_dict=user_api_key_dict, require_mutation=False)
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.build_analytics_summary(
        scope_id=scope_id,
        window_start_epoch=window_start_epoch,
        window_end_epoch=window_end_epoch,
    )
