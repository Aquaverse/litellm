"""Unit and integration tests for four-layer cost attribution, RV2-10 metrics, and zero-output settlement."""

from __future__ import annotations

from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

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
    reset_cost_attribution_coordinator,
)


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

    # Gen 1: V1 internal inspection + primary failure + fallback success -> 1 generation, 2 attempts, 1 inspection.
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
                "api_key": "sk-secret-value-never-log",
            },
            created_at_epoch=100.0,
        )
    )
    assert gen1.redacted_metadata["request_tag"] == "invoice-summary"
    assert gen1.redacted_metadata["prompt"] == "***REDACTED***"
    assert gen1.redacted_metadata["api_key"] == "***REDACTED***"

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

    # Gen 2: V1 internal inspection + Response Cache Hit -> 0 business attempts, 0 customer charge, 0 upstream tokens.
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

    # Gen 3: Customer BYOK call -> $0 gateway customer charge, $0.0080 external vendor estimate.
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

    # Gen 4: Timeout / unknown reconciliation -> provisional estimate (NEVER 0) in pending_reconciliation.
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

    # Detector failure and platform inspection budget exhaustion fail closed prior to cache/model.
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

    # On-Prem License edition records 0 gateway payable while tracking vendor estimate cleanly.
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
    assert summary.totals.byok_external_vendor_estimate_nanos == 8_500_000 + 8_000_000

    # Verify HTTP receipts strip sensitive prompt/api_key fields while separating layer totals.
    receipt_res1: Final = client.get("/management/v1/cost-attribution/generations/gen-1/receipt")
    assert receipt_res1.status_code == 200
    assert "sk-secret-value-never-log" not in receipt_res1.text
    assert "Sensitive prompt text must be redacted" not in receipt_res1.text
    receipt1: Final[LocalObservabilityReceipt] = LocalObservabilityReceipt.model_validate_json(receipt_res1.text)
    assert receipt1.internal_inspection_count == 1
    assert receipt1.platform_internal_inspection_cost_nanos == 400_000
    assert receipt1.business_attempt_count == 2
    assert receipt1.actual_providers == ("openai", "anthropic")
    assert receipt1.confirmed_customer_payable_nanos == 6_000_000
    assert receipt1.platform_zero_completion_absorbed_nanos == 2_500_000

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

    # Case A: N = 0 with only pre-admission rejections and internal inspections -> N/A.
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

    # Case B: 9 valid answers (including retry + cache hit) + 1 normal refusal + 2 pre-admission rejections -> 100/90/10.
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
        gen: object = coord.create_logical_generation(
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
        _ = gen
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

    # Case C: All refusals -> 100% / 0% / 100%.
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

    # Case D: Strict Schema usability + truncation + upstream error + pending window-end.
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

    # Scenario 1: Attempt 1 zero-output error + Attempt 2 fallback success -> ONLY Attempt 1 waived & hold released.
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
    # Even after observation SLA window passes, unknown-cost hold stays pending until confirmation arrives.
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

    # Replay duplicate settlement webhook -> completely idempotent, zero counter mutation.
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

    # Scenario 2: All attempts qualify -> customer payable 0 across generation.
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

    # Scenario 3: Non-qualifying matrix (refusal, reasoning-only, partial output error, tool call, media output).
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

    # Scenario 4: Zero-output waives model fee (input+output) ONLY, preserving executed auxiliary service fee.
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
