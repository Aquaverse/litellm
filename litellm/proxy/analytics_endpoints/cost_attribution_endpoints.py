"""HTTP management and analytics endpoints for four-layer cost attribution and zero-output settlement."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Final, NoReturn

from fastapi import APIRouter, Depends, HTTPException
from pydantic import TypeAdapter, ValidationError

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

_METADATA_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_SCOPE_METADATA_KEYS: Final[tuple[str, ...]] = (
    "billing_scope_id",
    "governance_workspace_id",
    "workspace_id",
    "cost_attribution_scope_id",
)


def _validated_token_metadata(raw: object) -> Mapping[str, object]:
    try:
        return _METADATA_ADAPTER.validate_python(raw or {})
    except ValidationError:
        return {}


def _caller_bound_scopes(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
    direct_scopes: Final[tuple[str, ...]] = tuple(
        val.strip()
        for val in (user_api_key_dict.team_id, user_api_key_dict.org_id)
        if isinstance(val, str) and val.strip()
    )
    metadata: Final[Mapping[str, object]] = _validated_token_metadata(
        user_api_key_dict.metadata  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # UserAPIKeyAuth.metadata is an untyped legacy dict
    )
    meta_scopes: Final[tuple[str, ...]] = tuple(
        raw.strip() for key in _SCOPE_METADATA_KEYS if isinstance((raw := metadata.get(key)), str) and raw.strip()
    )
    return frozenset((*direct_scopes, *meta_scopes))


def _raise_forbidden(code: str, message: str) -> NoReturn:
    raise HTTPException(
        status_code=403,
        detail={
            "error": {
                "code": code,
                "message": message,
                "type": "cost_attribution_error",
            }
        },
    )


def _authorize_cost_analytics_caller(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    require_mutation: bool,
    target_scope_id: str | None,
) -> None:
    is_admin: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    is_view_only: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
    if is_admin:
        return
    if is_view_only:
        if require_mutation:
            _raise_forbidden(
                "admin_view_only_mutation_forbidden",
                "View-only admin credentials cannot mutate cost attribution ledgers.",
            )
        return
    if user_api_key_dict.key_type != LiteLLMKeyType.MANAGEMENT:
        _raise_forbidden(
            "management_authorization_required",
            (
                "Management admin authorization is required for cost attribution mutations."
                if require_mutation
                else "Management admin authorization is required for cost attribution analytics."
            ),
        )
    bound_scopes: Final[frozenset[str]] = _caller_bound_scopes(user_api_key_dict)
    if not bound_scopes:
        _raise_forbidden(
            "management_scope_binding_required",
            "Non-admin management keys must be bound to a team, organization, or workspace scope.",
        )
    if target_scope_id is None or target_scope_id not in bound_scopes:
        _raise_forbidden(
            "cross_scope_access_forbidden",
            "Management key is not authorized for the requested cost attribution scope.",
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
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=request.scope_id,
    )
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
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=request.scope_id,
    )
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
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=request.scope_id,
    )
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
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=request.scope_id,
    )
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
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=coordinator.get_generation_scope_id(generation_id),
    )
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
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=False,
        target_scope_id=coordinator.get_generation_scope_id(generation_id),
    )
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
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=coordinator.get_generation_scope_id(request.generation_id),
    )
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
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=True,
        target_scope_id=coordinator.get_attempt_scope_id(request.attempt_id),
    )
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
    _authorize_cost_analytics_caller(
        user_api_key_dict=user_api_key_dict,
        require_mutation=False,
        target_scope_id=scope_id,
    )
    coordinator: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    return coordinator.build_analytics_summary(
        scope_id=scope_id,
        window_start_epoch=window_start_epoch,
        window_end_epoch=window_end_epoch,
    )
