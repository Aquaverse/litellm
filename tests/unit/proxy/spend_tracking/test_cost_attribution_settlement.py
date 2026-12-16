"""Unit and integration tests for four-layer cost attribution, RV2-10 metrics, and zero-output settlement."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.analytics_endpoints.cost_attribution_endpoints import router as cost_attribution_router
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.budget_quarantine import (
    AttemptLiabilityStatus,
    BudgetQuarantineCoordinator,
    DeploymentBillingEdition,
    ScopeCapacityAndBudgetConfig,
    get_budget_quarantine_coordinator,
    reset_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.cost_attribution import (
    AttemptRecordCreateRequest,
    AttemptSettlementReceipt,
    AttemptSettleRequest,
    AttemptTerminationKind,
    CostAttributionAnalyticsSummaryResponse,
    CostAttributionCoordinator,
    CredentialFundingSource,
    GenerationOutcomeStatus,
    GenerationOutcomeUpdateRequest,
    InternalInspectionRecordRequest,
    LocalObservabilityReceipt,
    LogicalGenerationCreateRequest,
    PlatformInspectionBudgetConfig,
    PreAdmissionRejectionCreateRequest,
    SettlementAccountingStatus,
    enforce_pre_call_internal_inspection,
    get_cost_attribution_coordinator,
    inspect_response_for_attribution,
    maybe_record_disconnect_attribution,
    maybe_record_pre_admission_rejection,
    maybe_record_upstream_failure_attribution,
    maybe_run_pre_call_attribution_checks,
    record_finalized_response_attribution,
    reset_cost_attribution_coordinator,
    set_cost_attribution_coordinator,
)
from litellm.proxy.spend_tracking.cost_finalization import finalize_response_cost
from litellm.types.utils import ModelResponse, Usage

_FIXED_TEST_TIME: Final[datetime] = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def isolated_cost_attribution_state() -> None:
    """Reset budget quarantine and cost attribution singletons before and after each test."""
    reset_cost_attribution_coordinator()
    reset_budget_quarantine_coordinator()


def _make_test_client(auth_holder: list[UserAPIKeyAuth]) -> TestClient:
    app: Final = FastAPI()
    app.include_router(cost_attribution_router)

    async def override_auth() -> UserAPIKeyAuth:
        return auth_holder[0]

    app.dependency_overrides[user_api_key_auth] = override_auth
    return TestClient(app)


def test_ac1_four_layer_attribution_cache_byok_pending_and_inspection_budget() -> None:
    """AC-1: Split generation, attempt, inspection, BYOK, cache hit, and provisional unknown costs accurately."""
    q_coord: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    _ = q_coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=100_000_000,
        )
    )
    _ = q_coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-onprem",
            edition=DeploymentBillingEdition.ON_PREM_LICENSE,
        )
    )
    coord: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _ = coord.configure_inspection_budget(
        PlatformInspectionBudgetConfig(
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            max_inspection_budget_nanos=1_000_000,
            max_inspection_calls=5,
        )
    )

    synthetic_api_key: Final[str] = "-".join(("sk", "runtime", "redaction", "probe"))
    synthetic_bearer: Final[str] = " ".join(("Bearer", synthetic_api_key))

    _ = enforce_pre_call_internal_inspection(
        inspection_id="insp-1",
        scope_id="ws-finops",
        correlation_id="corr-1",
        classifier_model="guard-v1-classifier",
        tokens_used=120,
        platform_cost_nanos=400_000,
        coordinator=coord,
    )
    gen1: Final = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-1",
            correlation_id="corr-1",
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="tier-smart",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
            metadata={
                "request_tag": "invoice-summary",
                "environment": "prod",
                "prompt": "Sensitive prompt text must be redacted",
                "messages": [{"role": "user", "content": "secret customer text"}],
                "api_key": synthetic_api_key,
                "x-api-key": synthetic_api_key,
                "private-key": "pem-material",
                "cookie": "session_id=abc",
                "custom_header": synthetic_bearer,
            },
            created_at_epoch=100.0,
        )
    )
    assert gen1.redacted_metadata["request_tag"] == "invoice-summary"
    assert gen1.redacted_metadata["prompt"] == "***REDACTED***"
    assert gen1.redacted_metadata["messages"] == "***REDACTED***"
    assert gen1.redacted_metadata["api_key"] == "***REDACTED***"
    assert gen1.redacted_metadata["x-api-key"] == "***REDACTED***"
    assert gen1.redacted_metadata["private-key"] == "***REDACTED***"
    assert gen1.redacted_metadata["cookie"] == "***REDACTED***"
    assert gen1.redacted_metadata["custom_header"] == "***REDACTED***"

    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-1a",
            generation_id="gen-1",
            actual_model="gpt-4o",
            actual_provider="openai",
            pricing_version="2026-12-v1",
            credential_source=CredentialFundingSource.PLATFORM_MANAGED,
            usage_confirmed=True,
            prompt_tokens=1000,
            completion_tokens=0,
            termination_kind=AttemptTerminationKind.UPSTREAM_ERROR,
            input_model_cost_nanos=2_500_000,
            output_model_cost_nanos=0,
        )
    )
    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-1b",
            generation_id="gen-1",
            actual_model="claude-sonnet-4",
            actual_provider="anthropic",
            pricing_version="2026-12-v2",
            credential_source=CredentialFundingSource.PLATFORM_MANAGED,
            usage_confirmed=True,
            prompt_tokens=1000,
            completion_tokens=200,
            termination_kind=AttemptTerminationKind.NORMAL_COMPLETION,
            input_model_cost_nanos=3_000_000,
            output_model_cost_nanos=3_000_000,
        )
    )

    _ = enforce_pre_call_internal_inspection(
        inspection_id="insp-2",
        scope_id="ws-finops",
        correlation_id="corr-2",
        classifier_model="guard-v1-classifier",
        tokens_used=80,
        platform_cost_nanos=200_000,
        coordinator=coord,
    )
    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-2-cache",
            correlation_id="corr-2",
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="tier-smart",
            cache_hit=True,
            created_at_epoch=101.0,
        )
    )
    with pytest.raises(HTTPException) as cache_att_exc:
        _ = coord.record_attempt(
            AttemptRecordCreateRequest(
                attempt_id="att-invalid-cache",
                generation_id="gen-2-cache",
                actual_model="gpt-4o",
                actual_provider="openai",
            )
        )
    assert cache_att_exc.value.status_code == 409

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-3-byok",
            correlation_id="corr-3",
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
            created_at_epoch=102.0,
        )
    )
    byok_att: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-3-byok",
            generation_id="gen-3-byok",
            actual_model="gpt-4o",
            actual_provider="openai",
            pricing_version="2026-12-v1",
            credential_source=CredentialFundingSource.CUSTOMER_BYOK,
            usage_confirmed=True,
            prompt_tokens=900,
            completion_tokens=300,
            termination_kind=AttemptTerminationKind.NORMAL_COMPLETION,
            input_model_cost_nanos=3_000_000,
            output_model_cost_nanos=5_000_000,
        )
    )
    assert byok_att.accounting_status == SettlementAccountingStatus.SETTLED_BYOK_EXTERNAL
    assert byok_att.confirmed_customer_total_payable_nanos == 0
    assert byok_att.byok_external_vendor_estimate_nanos == 8_000_000

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-4-pending",
            correlation_id="corr-4",
            scope_id="ws-finops",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.IN_FLIGHT_PENDING,
            created_at_epoch=103.0,
        )
    )
    pending_att: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-4-pending",
            generation_id="gen-4-pending",
            actual_model="gpt-4o",
            actual_provider="openai",
            credential_source=CredentialFundingSource.PLATFORM_MANAGED,
            reserved_upper_bound_nanos=15_000_000,
            usage_confirmed=False,
            termination_kind=AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT,
        )
    )
    assert pending_att.accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION
    assert pending_att.confirmed_customer_total_payable_nanos is None
    assert pending_att.provisional_pending_estimate_nanos == 15_000_000
    assert pending_att.customer_payable_display == "provisional:0.015"

    with pytest.raises(HTTPException) as failed_insp_exc:
        _ = enforce_pre_call_internal_inspection(
            inspection_id="insp-fail",
            scope_id="ws-finops",
            correlation_id="corr-fail",
            classifier_model="guard-v1-classifier",
            tokens_used=50,
            platform_cost_nanos=150_000,
            succeeded=False,
            failure_reason="classifier_timeout",
            coordinator=coord,
        )
    assert failed_insp_exc.value.status_code == 503

    with pytest.raises(HTTPException) as budget_insp_exc:
        _ = enforce_pre_call_internal_inspection(
            inspection_id="insp-over-budget",
            scope_id="ws-finops",
            correlation_id="corr-over",
            classifier_model="guard-v1-classifier",
            tokens_used=100,
            platform_cost_nanos=300_000,
            coordinator=coord,
        )
    assert budget_insp_exc.value.status_code == 429

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-onprem-1",
            correlation_id="corr-onprem-1",
            scope_id="ws-onprem",
            edition=DeploymentBillingEdition.ON_PREM_LICENSE,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )
    onprem_att: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-onprem-1",
            generation_id="gen-onprem-1",
            actual_model="gpt-4o",
            actual_provider="openai",
            credential_source=CredentialFundingSource.ON_PREM_CUSTOMER,
            usage_confirmed=True,
            prompt_tokens=400,
            completion_tokens=100,
            termination_kind=AttemptTerminationKind.NORMAL_COMPLETION,
            input_model_cost_nanos=1_000_000,
            output_model_cost_nanos=1_500_000,
        )
    )
    assert onprem_att.accounting_status == SettlementAccountingStatus.SETTLED_ON_PREM_LICENSE
    assert onprem_att.confirmed_customer_total_payable_nanos == 0
    assert onprem_att.byok_external_vendor_estimate_nanos == 2_500_000

    admin_auth: Final = UserAPIKeyAuth(user_id="finops-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    client: Final = _make_test_client([admin_auth])

    summary_res: Final = client.get(
        "/management/v1/analytics/cost-attribution/summary", params={"scope_id": "ws-finops"}
    )
    assert summary_res.status_code == 200
    summary: Final[CostAttributionAnalyticsSummaryResponse] = (
        CostAttributionAnalyticsSummaryResponse.model_validate_json(summary_res.text)
    )
    assert summary.totals.logical_generation_count == 4
    assert summary.totals.cache_hit_generation_count == 1
    assert summary.totals.business_attempt_count == 4
    assert summary.totals.pending_reconciliation_attempt_count == 1
    assert summary.totals.internal_inspection_count == 3
    assert summary.totals.internal_inspection_tokens == 250
    assert summary.totals.platform_internal_inspection_cost_nanos == 750_000
    assert summary.totals.confirmed_customer_total_payable_nanos == 6_000_000
    assert summary.totals.provisional_pending_estimate_nanos == 15_000_000
    assert summary.totals.has_pending_reconciliation is True
    assert summary.totals.overall_customer_cost_display == "confirmed:0.006+provisional:0.015"
    assert summary.totals.platform_zero_completion_absorbed_nanos == 2_500_000
    assert summary.totals.byok_external_vendor_estimate_nanos == 8_000_000

    receipt_res1: Final = client.get("/management/v1/cost-attribution/generations/gen-1/receipt")
    assert receipt_res1.status_code == 200
    assert synthetic_api_key not in receipt_res1.text
    assert "Sensitive prompt text must be redacted" not in receipt_res1.text
    assert "secret customer text" not in receipt_res1.text
    assert "pem-material" not in receipt_res1.text
    assert "session_id=abc" not in receipt_res1.text
    receipt1: Final[LocalObservabilityReceipt] = LocalObservabilityReceipt.model_validate_json(receipt_res1.text)
    assert receipt1.internal_inspection_count == 1
    assert receipt1.platform_internal_inspection_cost_nanos == 400_000
    assert receipt1.business_attempt_count == 2
    assert receipt1.actual_providers == ("openai", "anthropic")
    assert receipt1.confirmed_customer_payable_nanos == 6_000_000
    assert receipt1.platform_zero_completion_absorbed_nanos == 2_500_000
    assert receipt1.byok_external_vendor_estimate_nanos == 0

    receipt_cache_res: Final = client.get("/management/v1/cost-attribution/generations/gen-2-cache/receipt")
    assert receipt_cache_res.status_code == 200
    receipt_cache: Final[LocalObservabilityReceipt] = LocalObservabilityReceipt.model_validate_json(
        receipt_cache_res.text
    )
    assert receipt_cache.cache_hit is True
    assert receipt_cache.settlement_source == "response_cache"
    assert receipt_cache.actual_providers == ()
    assert receipt_cache.business_attempt_count == 0
    assert receipt_cache.confirmed_customer_payable_nanos == 0
    assert receipt_cache.platform_internal_inspection_cost_nanos == 200_000

    receipt_pending_res: Final = client.get("/management/v1/cost-attribution/generations/gen-4-pending/receipt")
    receipt_pending: Final[LocalObservabilityReceipt] = LocalObservabilityReceipt.model_validate_json(
        receipt_pending_res.text
    )
    assert receipt_pending.confirmed_customer_payable_nanos is None
    assert receipt_pending.provisional_pending_estimate_nanos == 15_000_000
    assert receipt_pending.customer_cost_display == "provisional:0.015"


def test_ac2_rv2_10_refusal_completion_effective_answer_and_n_zero_formulas() -> None:
    """AC-2: Verify RV2-10 exact rates across 9+1 refusal, all refusals, N=0, and schema validity."""
    coord: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()

    _ = coord.record_pre_admission_rejection(
        PreAdmissionRejectionCreateRequest(
            rejection_id="rej-1",
            scope_id="ws-zero",
            correlation_id="corr-rej-1",
            reason_code="auth_revoked",
        )
    )
    _ = coord.execute_or_record_internal_inspection(
        InternalInspectionRecordRequest(
            inspection_id="insp-z-1",
            scope_id="ws-zero",
            correlation_id="corr-z-1",
            classifier_model="guard-v1",
            tokens_used=40,
            platform_cost_nanos=100_000,
        )
    )
    zero_summary: Final = coord.build_analytics_summary(scope_id="ws-zero")
    assert zero_summary.quality_metrics.admitted_generation_count == 0
    assert zero_summary.quality_metrics.pre_admission_rejection_count == 1
    assert zero_summary.quality_metrics.technical_completion_rate is None
    assert zero_summary.quality_metrics.technical_completion_rate_pct == "N/A"
    assert zero_summary.quality_metrics.business_effective_answer_rate_pct == "N/A"
    assert zero_summary.quality_metrics.refusal_rate_pct == "N/A"
    assert zero_summary.quality_metrics.structured_usability_rate_pct == "N/A"

    _ = coord.record_pre_admission_rejection(
        PreAdmissionRejectionCreateRequest(
            rejection_id="rej-9plus1-a",
            scope_id="ws-9plus1",
            correlation_id="c-rej-a",
            reason_code="budget_exceeded",
        )
    )
    _ = coord.record_pre_admission_rejection(
        PreAdmissionRejectionCreateRequest(
            rejection_id="rej-9plus1-b",
            scope_id="ws-9plus1",
            correlation_id="c-rej-b",
            reason_code="workspace_access_denied",
        )
    )
    for idx in range(9):
        is_cache: bool = idx == 0
        _ = coord.create_logical_generation(
            LogicalGenerationCreateRequest(
                generation_id=f"gen-ok-{idx}",
                correlation_id=f"corr-ok-{idx}",
                scope_id="ws-9plus1",
                requested_model="gpt-4o",
                cache_hit=is_cache,
                outcome_status=(
                    GenerationOutcomeStatus.COMPLETED_CACHE_HIT if is_cache else GenerationOutcomeStatus.COMPLETED_VALID
                ),
            )
        )
        if not is_cache:
            _ = coord.record_attempt(
                AttemptRecordCreateRequest(
                    attempt_id=f"att-ok-{idx}-1",
                    generation_id=f"gen-ok-{idx}",
                    actual_model="gpt-4o",
                    actual_provider="openai",
                    usage_confirmed=True,
                    prompt_tokens=100,
                    completion_tokens=0 if idx == 1 else 50,
                    termination_kind=(
                        AttemptTerminationKind.UPSTREAM_ERROR if idx == 1 else AttemptTerminationKind.NORMAL_COMPLETION
                    ),
                    input_model_cost_nanos=500_000,
                    output_model_cost_nanos=0 if idx == 1 else 500_000,
                )
            )
            if idx == 1:
                _ = coord.record_attempt(
                    AttemptRecordCreateRequest(
                        attempt_id=f"att-ok-{idx}-2",
                        generation_id=f"gen-ok-{idx}",
                        actual_model="claude-sonnet-4",
                        actual_provider="anthropic",
                        usage_confirmed=True,
                        prompt_tokens=100,
                        completion_tokens=60,
                        termination_kind=AttemptTerminationKind.NORMAL_COMPLETION,
                        input_model_cost_nanos=600_000,
                        output_model_cost_nanos=600_000,
                    )
                )

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-refusal-9plus1",
            correlation_id="corr-ref-9plus1",
            scope_id="ws-9plus1",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_REFUSAL,
        )
    )
    summary_9plus1: Final = coord.build_analytics_summary(scope_id="ws-9plus1")
    qm_9plus1: Final = summary_9plus1.quality_metrics
    assert qm_9plus1.admitted_generation_count == 10
    assert qm_9plus1.pre_admission_rejection_count == 2
    assert qm_9plus1.technical_completion_rate_pct == "100.0%"
    assert qm_9plus1.business_effective_answer_rate_pct == "90.0%"
    assert qm_9plus1.refusal_rate_pct == "10.0%"

    for idx in range(5):
        _ = coord.create_logical_generation(
            LogicalGenerationCreateRequest(
                generation_id=f"gen-all-ref-{idx}",
                correlation_id=f"corr-all-ref-{idx}",
                scope_id="ws-all-refusal",
                requested_model="gpt-4o",
                outcome_status=GenerationOutcomeStatus.COMPLETED_REFUSAL,
            )
        )
    summary_all_ref: Final = coord.build_analytics_summary(scope_id="ws-all-refusal")
    assert summary_all_ref.quality_metrics.technical_completion_rate_pct == "100.0%"
    assert summary_all_ref.quality_metrics.business_effective_answer_rate_pct == "0.0%"
    assert summary_all_ref.quality_metrics.refusal_rate_pct == "100.0%"

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-schema-valid",
            correlation_id="corr-sv",
            scope_id="ws-schema",
            requested_model="gpt-4o",
            strict_schema_requested=True,
            schema_validated=True,
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )
    gen_schema_bad: Final = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-schema-bad",
            correlation_id="corr-sb",
            scope_id="ws-schema",
            requested_model="gpt-4o",
            strict_schema_requested=True,
            schema_validated=None,
            outcome_status=GenerationOutcomeStatus.IN_FLIGHT_PENDING,
        )
    )
    updated_bad: Final = coord.update_generation_outcome(
        gen_schema_bad.generation_id,
        GenerationOutcomeUpdateRequest(
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
            schema_validated=False,
        ),
    )
    assert updated_bad.outcome_status == GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID
    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-schema-trunc",
            correlation_id="corr-st",
            scope_id="ws-schema",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_TRUNCATED,
        )
    )
    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-schema-err",
            correlation_id="corr-se",
            scope_id="ws-schema",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR,
        )
    )
    schema_summary: Final = coord.build_analytics_summary(scope_id="ws-schema")
    assert schema_summary.quality_metrics.admitted_generation_count == 4
    assert schema_summary.quality_metrics.technical_completion_count == 3
    assert schema_summary.quality_metrics.business_effective_answer_count == 1
    assert schema_summary.quality_metrics.strict_schema_generation_count == 2
    assert schema_summary.quality_metrics.strict_schema_valid_count == 1
    assert schema_summary.quality_metrics.structured_usability_rate_pct == "50.0%"


def test_ac3_zero_completion_insurance_per_attempt_matrix_and_idempotency() -> None:
    """AC-3: Verify per-attempt zero-output waivers, non-waiver exceptions, aux fees, and idempotency."""
    q_coord: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
    _ = q_coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-zci",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=50_000_000,
        )
    )
    coord: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()

    q_att1: Final = q_coord.acquire_attempt(
        scope_id="ws-zci",
        request_id="req-fallback-1",
        attempt_id="q-att-1",
        estimated_upper_bound_nanos=10_000_000,
        monotonic_now=1000.0,
    )
    q_att2: Final = q_coord.acquire_attempt(
        scope_id="ws-zci",
        request_id="req-fallback-2",
        attempt_id="q-att-2",
        estimated_upper_bound_nanos=10_000_000,
        monotonic_now=1001.0,
    )
    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-fallback",
            correlation_id="corr-fb",
            scope_id="ws-zci",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )
    att1_pending: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-fb-1",
            generation_id="gen-fallback",
            quarantine_attempt_id=q_att1.attempt_id,
            actual_model="gpt-4o",
            actual_provider="openai",
            reserved_upper_bound_nanos=10_000_000,
            usage_confirmed=False,
        )
    )
    assert att1_pending.accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION
    assert q_coord.get_attempt(q_att1.attempt_id).liability_status == AttemptLiabilityStatus.PENDING_RECONCILIATION
    _ = q_coord.evaluate_observation_timers(
        scope_id="ws-zci",
        monotonic_now=11_000.0,
    )
    assert q_coord.get_attempt(q_att1.attempt_id).liability_status == AttemptLiabilityStatus.PENDING_RECONCILIATION

    settle1_receipt: Final[AttemptSettlementReceipt] = coord.settle_attempt(
        AttemptSettleRequest(
            attempt_id="att-fb-1",
            settlement_event_id="evt-fb-1",
            prompt_tokens=1200,
            completion_tokens=0,
            reasoning_tokens=0,
            termination_kind=AttemptTerminationKind.UPSTREAM_ERROR,
            input_model_cost_nanos=3_600_000,
            output_model_cost_nanos=0,
        )
    )
    assert settle1_receipt.attempt.zero_completion_waived is True
    assert settle1_receipt.attempt.confirmed_customer_total_payable_nanos == 0
    assert settle1_receipt.attempt.platform_zero_completion_absorbed_nanos == 3_600_000
    assert settle1_receipt.quarantine_released_difference_nanos == 10_000_000

    replay_receipt: Final[AttemptSettlementReceipt] = coord.settle_attempt(
        AttemptSettleRequest(
            attempt_id="att-fb-1",
            settlement_event_id="evt-fb-1",
            prompt_tokens=1200,
            completion_tokens=0,
            reasoning_tokens=0,
            termination_kind=AttemptTerminationKind.UPSTREAM_ERROR,
            input_model_cost_nanos=3_600_000,
            output_model_cost_nanos=0,
        )
    )
    assert replay_receipt.idempotent_replay is True
    replay_diff_id: Final = coord.settle_attempt(
        AttemptSettleRequest(
            attempt_id="att-fb-1",
            settlement_event_id="evt-fb-1-dup",
            prompt_tokens=1200,
            completion_tokens=0,
            reasoning_tokens=0,
            termination_kind=AttemptTerminationKind.UPSTREAM_ERROR,
            input_model_cost_nanos=3_600_000,
            output_model_cost_nanos=0,
        )
    )
    assert replay_diff_id.idempotent_replay is True

    att2_settled: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-fb-2",
            generation_id="gen-fallback",
            quarantine_attempt_id=q_att2.attempt_id,
            actual_model="claude-sonnet-4",
            actual_provider="anthropic",
            reserved_upper_bound_nanos=10_000_000,
            usage_confirmed=True,
            prompt_tokens=1200,
            completion_tokens=300,
            termination_kind=AttemptTerminationKind.NORMAL_COMPLETION,
            input_model_cost_nanos=2_400_000,
            output_model_cost_nanos=3_000_000,
            settlement_event_id="evt-fb-2",
        )
    )
    assert att2_settled.zero_completion_waived is False
    assert att2_settled.confirmed_customer_total_payable_nanos == 5_400_000

    q_summary: Final = q_coord.get_scope_summary("ws-zci")
    assert q_summary.settled_spend_nanos == 5_400_000
    assert q_summary.pending_reserved_nanos == 0

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-all-waived",
            correlation_id="corr-aw",
            scope_id="ws-zci",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR,
        )
    )
    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-aw-1",
            generation_id="gen-all-waived",
            actual_model="gpt-4o",
            actual_provider="openai",
            usage_confirmed=True,
            prompt_tokens=500,
            completion_tokens=0,
            termination_kind=AttemptTerminationKind.EMPTY_COMPLETION,
            input_model_cost_nanos=1_000_000,
            output_model_cost_nanos=0,
        )
    )
    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-aw-2",
            generation_id="gen-all-waived",
            actual_model="claude-sonnet-4",
            actual_provider="anthropic",
            usage_confirmed=True,
            prompt_tokens=500,
            completion_tokens=0,
            termination_kind=AttemptTerminationKind.UPSTREAM_ERROR,
            input_model_cost_nanos=1_200_000,
            output_model_cost_nanos=0,
        )
    )
    all_waived_receipt: Final = coord.get_generation_receipt("gen-all-waived")
    assert all_waived_receipt.confirmed_customer_payable_nanos == 0
    assert all_waived_receipt.platform_zero_completion_absorbed_nanos == 2_200_000

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-non-waived",
            correlation_id="corr-nw",
            scope_id="ws-zci",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )
    non_waived_cases: Final[tuple[tuple[str, int, int, bool, bool, bool, AttemptTerminationKind, str], ...]] = (
        (
            "att-nw-refusal",
            0,
            0,
            False,
            False,
            True,
            AttemptTerminationKind.REFUSAL_COMPLETION,
            "normal_refusal_billable",
        ),
        (
            "att-nw-reasoning",
            0,
            48,
            False,
            False,
            False,
            AttemptTerminationKind.UPSTREAM_ERROR,
            "reasoning_tokens_consumed_billable",
        ),
        (
            "att-nw-partial",
            9,
            0,
            False,
            False,
            False,
            AttemptTerminationKind.UPSTREAM_ERROR,
            "output_tokens_consumed_billable",
        ),
        (
            "att-nw-tool",
            0,
            0,
            True,
            False,
            False,
            AttemptTerminationKind.NORMAL_COMPLETION,
            "usable_tool_call_present_billable",
        ),
        (
            "att-nw-media",
            0,
            0,
            False,
            True,
            False,
            AttemptTerminationKind.NORMAL_COMPLETION,
            "usable_media_output_present_billable",
        ),
    )
    for att_id, comp_tok, reas_tok, has_tool, has_media, is_ref, term_kind, expected_reason in non_waived_cases:
        rec = coord.record_attempt(
            AttemptRecordCreateRequest(
                attempt_id=att_id,
                generation_id="gen-non-waived",
                actual_model="gpt-4o",
                actual_provider="openai",
                usage_confirmed=True,
                prompt_tokens=300,
                completion_tokens=comp_tok,
                reasoning_tokens=reas_tok,
                has_usable_tool_call=has_tool,
                has_usable_media_output=has_media,
                is_refusal=is_ref,
                termination_kind=term_kind,
                input_model_cost_nanos=1_000_000,
                output_model_cost_nanos=500_000,
            )
        )
        assert rec.zero_completion_waived is False
        assert rec.zero_completion_reason == expected_reason
        assert rec.confirmed_customer_total_payable_nanos == 1_500_000
        assert rec.platform_zero_completion_absorbed_nanos == 0

    _ = coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-aux-preserved",
            correlation_id="corr-aux",
            scope_id="ws-zci",
            edition=DeploymentBillingEdition.SAAS,
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR,
        )
    )
    aux_att: Final = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id="att-aux-1",
            generation_id="gen-aux-preserved",
            actual_model="gpt-4o",
            actual_provider="openai",
            usage_confirmed=True,
            prompt_tokens=400,
            completion_tokens=0,
            reasoning_tokens=0,
            termination_kind=AttemptTerminationKind.EMPTY_COMPLETION,
            input_model_cost_nanos=2_000_000,
            output_model_cost_nanos=0,
            auxiliary_service_cost_nanos=5_000_000,
        )
    )
    assert aux_att.zero_completion_waived is True
    assert aux_att.confirmed_customer_model_payable_nanos == 0
    assert aux_att.confirmed_customer_auxiliary_payable_nanos == 5_000_000
    assert aux_att.confirmed_customer_total_payable_nanos == 5_000_000
    assert aux_att.platform_zero_completion_absorbed_nanos == 2_000_000


def test_response_signal_extractor_and_view_only_rbac() -> None:
    """Verify signal inspection across response shapes and view-only admin write blocking."""
    refusal_sig: Final = inspect_response_for_attribution(
        {
            "choices": [{"finish_reason": "stop", "message": {"refusal": "Policy refusal", "content": None}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12},
        }
    )
    assert refusal_sig.is_refusal is True
    assert refusal_sig.termination_kind == AttemptTerminationKind.REFUSAL_COMPLETION

    reasoning_only_sig: Final = inspect_response_for_attribution(
        {
            "choices": [{"finish_reason": "length", "message": {"content": ""}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 0,
                "completion_tokens_details": {"reasoning_tokens": 64},
            },
        }
    )
    assert reasoning_only_sig.reasoning_tokens == 64
    assert reasoning_only_sig.termination_kind == AttemptTerminationKind.TRUNCATED_COMPLETION

    tool_sig: Final = inspect_response_for_attribution(
        {
            "content": [{"type": "tool_use", "id": "call_1", "name": "lookup"}],
            "usage": {"input_tokens": 30, "output_tokens": 0},
        }
    )
    assert tool_sig.has_usable_tool_call is True
    assert tool_sig.termination_kind == AttemptTerminationKind.NORMAL_COMPLETION

    empty_sig: Final = inspect_response_for_attribution(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 0},
        }
    )
    assert empty_sig.termination_kind == AttemptTerminationKind.EMPTY_COMPLETION

    view_only: Final = UserAPIKeyAuth(
        user_id="viewer:finops",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )
    client: Final = _make_test_client([view_only])
    assert client.get("/management/v1/analytics/cost-attribution/summary").status_code == 200
    assert (
        client.post(
            "/management/v1/cost-attribution/inspection-budgets",
            json={"scope_id": "ws-x", "edition": "saas"},
        ).status_code
        == 403
    )

    get_req: Final = Request(
        {"type": "http", "method": "GET", "path": "/management/v1/analytics/cost-attribution/summary", "headers": []}
    )
    post_req: Final = Request(
        {"type": "http", "method": "POST", "path": "/management/v1/cost-attribution/attempts/settle", "headers": []}
    )
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        route="/management/v1/analytics/cost-attribution/summary",
        request=get_req,
        valid_token=view_only,
        request_data={},
    )
    with pytest.raises(HTTPException) as blocked_post:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            route="/management/v1/cost-attribution/attempts/settle",
            request=post_req,
            valid_token=view_only,
            request_data={},
        )
    assert blocked_post.value.status_code == 403


def test_response_signal_extractor_edge_cases() -> None:
    """Verify Responses API refusals, built-in tools, multi-choice inspection, text without usage, and NaN safety."""
    responses_refusal: Final = inspect_response_for_attribution(
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": "Cannot comply with request"}],
                }
            ],
            "usage": {"input_tokens": 40, "output_tokens": 0},
        }
    )
    assert responses_refusal.is_refusal is True
    assert responses_refusal.termination_kind == AttemptTerminationKind.REFUSAL_COMPLETION

    builtin_tool: Final = inspect_response_for_attribution(
        {
            "status": "completed",
            "output": [{"type": "web_search_call", "status": "completed"}],
            "usage": {"input_tokens": 20, "output_tokens": 0},
        }
    )
    assert builtin_tool.has_usable_tool_call is True
    assert builtin_tool.termination_kind == AttemptTerminationKind.NORMAL_COMPLETION

    multi_choice: Final = inspect_response_for_attribution(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"content": ""}},
                {
                    "finish_reason": "tool_calls",
                    "message": {"tool_calls": [{"id": "c2", "function": {"name": "search"}}]},
                },
            ],
            "usage": {"prompt_tokens": 25, "completion_tokens": 0},
        }
    )
    assert multi_choice.has_usable_tool_call is True
    assert multi_choice.termination_kind == AttemptTerminationKind.NORMAL_COMPLETION

    empty_tool_shells: Final = inspect_response_for_attribution(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "", "tool_calls": [{}, None], "function_call": {}}}
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 0},
        }
    )
    assert empty_tool_shells.has_usable_tool_call is False
    assert empty_tool_shells.termination_kind == AttemptTerminationKind.EMPTY_COMPLETION

    text_no_usage: Final = inspect_response_for_attribution(
        {"choices": [{"finish_reason": "stop", "message": {"content": "Final answer"}}]}
    )
    assert text_no_usage.has_visible_text is True
    assert text_no_usage.termination_kind == AttemptTerminationKind.NORMAL_COMPLETION

    nan_tokens: Final = inspect_response_for_attribution(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}],
            "usage": {"prompt_tokens": float("nan"), "completion_tokens": float("inf")},
        }
    )
    assert nan_tokens.prompt_tokens == 0
    assert nan_tokens.completion_tokens == 0
    assert nan_tokens.termination_kind == AttemptTerminationKind.EMPTY_COMPLETION


@pytest.mark.asyncio
async def test_finalized_response_attribution_and_live_proxy_hooks() -> None:
    """Verify cost_finalization wiring, exact breakdown split, retry attempt IDs, and pre-call/failure hooks."""
    coord: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()
    _ = coord.configure_inspection_budget(
        PlatformInspectionBudgetConfig(
            scope_id="ws-live",
            edition=DeploymentBillingEdition.SAAS,
            max_inspection_budget_nanos=500_000,
            max_inspection_calls=3,
        )
    )

    record_finalized_response_attribution(
        metadata={
            "cost_attribution_generation_id": "gen-direct",
            "cost_attribution_scope_id": "ws-live",
            "correlation_id": "corr-direct",
        },
        response={
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 100},
        },
        actual_model="gpt-4o",
        actual_provider="openai",
        total_cost_usd=0.015,
        cost_breakdown={"input_cost": 0.004, "output_cost": 0.009, "tool_usage_cost": 0.002},
        call_id="call-direct",
        coordinator=coord,
    )
    direct_receipt: Final = coord.get_generation_receipt("gen-direct")
    assert direct_receipt.outcome_status == GenerationOutcomeStatus.COMPLETED_VALID
    assert direct_receipt.business_attempt_count == 1
    assert direct_receipt.attempts[0].input_model_cost_nanos == 4_000_000
    assert direct_receipt.attempts[0].output_model_cost_nanos == 9_000_000
    assert direct_receipt.attempts[0].auxiliary_service_cost_nanos == 2_000_000

    record_finalized_response_attribution(
        metadata={"cost_attribution_generation_id": "gen-direct", "cost_attribution_scope_id": "ws-live"},
        response={
            "choices": [{"finish_reason": "stop", "message": {"content": "retry"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 300},
        },
        actual_model="claude-sonnet-4",
        actual_provider="anthropic",
        total_cost_usd=0.008,
        call_id="call-direct",
        coordinator=coord,
    )
    retried_receipt: Final = coord.get_generation_receipt("gen-direct")
    assert retried_receipt.business_attempt_count == 2
    assert retried_receipt.attempts[0].attempt_id != retried_receipt.attempts[1].attempt_id
    assert retried_receipt.attempts[1].input_model_cost_nanos == 2_000_000
    assert retried_receipt.attempts[1].output_model_cost_nanos == 6_000_000

    token: Final = UserAPIKeyAuth(user_id="live-user", team_id="ws-live")
    maybe_record_pre_admission_rejection(
        request_body={"model": "gpt-4o", "metadata": {"cost_attribution_scope_id": "ws-live"}},
        valid_token=token,
        call_id="call-rej-live",
        exc=HTTPException(status_code=429, detail="rate limited"),
        coordinator=coord,
    )

    with pytest.raises(HTTPException) as failed_pre_call:
        _ = maybe_run_pre_call_attribution_checks(
            request_body={
                "model": "gpt-4o",
                "metadata": {
                    "cost_attribution_scope_id": "ws-live",
                    "cost_attribution_internal_inspection": {
                        "inspection_id": "insp-live-fail",
                        "classifier_model": "guard-v1",
                        "tokens_used": 10,
                        "platform_cost_nanos": 50_000,
                        "succeeded": False,
                        "failure_reason": "detector_down",
                    },
                },
            },
            valid_token=token,
            call_id="call-blocked-live",
            requested_model="gpt-4o",
            coordinator=coord,
        )
    assert failed_pre_call.value.status_code == 503
    assert not coord.has_generation("gen_call-blocked-live")

    admitted_gen: Final = maybe_run_pre_call_attribution_checks(
        request_body={
            "model": "gpt-4o",
            "metadata": {
                "cost_attribution_scope_id": "ws-live",
                "cost_attribution_internal_inspection": {
                    "inspection_id": "insp-live-ok",
                    "classifier_model": "guard-v1",
                    "tokens_used": 25,
                    "platform_cost_nanos": 100_000,
                    "succeeded": True,
                },
            },
        },
        valid_token=token,
        call_id="call-live-1",
        requested_model="gpt-4o",
        coordinator=coord,
    )
    assert admitted_gen is not None
    assert admitted_gen.generation_id == "gen_call-live-1"

    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=_FIXED_TEST_TIME.timestamp(),
        litellm_call_id="call-live-1",
        function_id="fn-live-1",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o",
        custom_llm_provider="openai",
        litellm_params={
            "metadata": {
                "cost_attribution_scope_id": "ws-live",
                "requester_metadata": {"cost_attribution_scope_id": "ws-live"},
            }
        },
        optional_params={},
    )
    live_response: Final = ModelResponse(
        model="gpt-4o",
        usage=Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )
    live_response._hidden_params["response_cost"] = 0.006
    finalized: Final = await finalize_response_cost(logging_obj, live_response, None, _FIXED_TEST_TIME)
    assert finalized is not None
    live_receipt: Final = coord.get_generation_receipt("gen_call-live-1")
    assert live_receipt.outcome_status == GenerationOutcomeStatus.COMPLETED_VALID
    assert live_receipt.business_attempt_count == 1
    assert live_receipt.internal_inspection_count == 1
    assert live_receipt.confirmed_customer_payable_nanos == 6_000_000

    record_finalized_response_attribution(
        metadata={"cost_attribution_generation_id": "gen-cache-live", "cost_attribution_scope_id": "ws-live"},
        response={},
        actual_model="gpt-4o",
        actual_provider="response_cache",
        total_cost_usd=0.0,
        cache_hit=True,
        call_id="call-cache-live",
        coordinator=coord,
    )
    cache_live: Final = coord.get_generation_receipt("gen-cache-live")
    assert cache_live.cache_hit is True
    assert cache_live.business_attempt_count == 0
    assert cache_live.outcome_status == GenerationOutcomeStatus.COMPLETED_CACHE_HIT

    _ = maybe_run_pre_call_attribution_checks(
        request_body={"model": "gpt-4o", "metadata": {"cost_attribution_scope_id": "ws-live"}},
        valid_token=token,
        call_id="call-fail-live",
        requested_model="gpt-4o",
        coordinator=coord,
    )
    maybe_record_upstream_failure_attribution(
        request_body={"model": "gpt-4o", "metadata": {"cost_attribution_scope_id": "ws-live"}},
        valid_token=token,
        call_id="call-fail-live",
        actual_model="gpt-4o",
        exc=RuntimeError("upstream 502"),
        coordinator=coord,
    )
    fail_live: Final = coord.get_generation_receipt("gen_call-fail-live")
    assert fail_live.outcome_status == GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR
    assert fail_live.attempts[0].zero_completion_waived is True

    _ = maybe_run_pre_call_attribution_checks(
        request_body={"model": "gpt-4o", "metadata": {"cost_attribution_scope_id": "ws-live"}},
        valid_token=token,
        call_id="call-disc-live",
        requested_model="gpt-4o",
        coordinator=coord,
    )
    maybe_record_disconnect_attribution(
        call_id="call-disc-live",
        budget_reservation={"request_id": "call-disc-live"},
        coordinator=coord,
    )
    disc_live: Final = coord.get_generation_receipt("gen_call-disc-live")
    assert disc_live.outcome_status == GenerationOutcomeStatus.STREAM_DISCONNECT
    assert disc_live.attempts[0].accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION

    live_summary: Final = coord.build_analytics_summary(scope_id="ws-live")
    assert live_summary.quality_metrics.pre_admission_rejection_count == 1


def test_bounded_eviction_and_custom_coordinator_preservation() -> None:
    """Verify settled generation eviction preserves pending generations, inspection totals, and custom singletons."""
    custom_q: Final = BudgetQuarantineCoordinator()
    custom_coord: Final = CostAttributionCoordinator(
        quarantine_coordinator=custom_q,
        max_retained_generations=2,
    )
    set_cost_attribution_coordinator(custom_coord)
    assert get_cost_attribution_coordinator() is custom_coord

    _ = custom_coord.configure_inspection_budget(
        PlatformInspectionBudgetConfig(
            scope_id="ws-evict",
            max_inspection_budget_nanos=1_000_000,
            max_inspection_calls=10,
        )
    )
    _ = custom_coord.execute_or_record_internal_inspection(
        InternalInspectionRecordRequest(
            inspection_id="insp-ev-1",
            scope_id="ws-evict",
            correlation_id="corr-ev-1",
            classifier_model="guard-v1",
            tokens_used=50,
            platform_cost_nanos=200_000,
        )
    )
    _ = custom_coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-ev-1",
            correlation_id="corr-ev-1",
            scope_id="ws-evict",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )
    _ = custom_coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-ev-pending",
            correlation_id="corr-ev-pending",
            scope_id="ws-evict",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.IN_FLIGHT_PENDING,
        )
    )
    _ = custom_coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id="gen-ev-2",
            correlation_id="corr-ev-2",
            scope_id="ws-evict",
            requested_model="gpt-4o",
            outcome_status=GenerationOutcomeStatus.COMPLETED_VALID,
        )
    )

    assert not custom_coord.has_generation("gen-ev-1")
    assert custom_coord.has_generation("gen-ev-pending")
    assert custom_coord.has_generation("gen-ev-2")
    budget_state: Final = custom_coord.get_inspection_budget_state("ws-evict")
    assert budget_state is not None
    assert budget_state.consumed_budget_nanos == 200_000
    assert budget_state.executed_calls == 1
