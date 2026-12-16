"""Unit and HTTP authorization tests for four-layer cost attribution endpoints."""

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
    DeploymentBillingEdition,
    ScopeCapacityAndBudgetConfig,
    get_budget_quarantine_coordinator,
    reset_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.cost_attribution import (
    COST_ATTRIBUTION_VIEW_ONLY_BLOCKED_ROUTES,
    CostAttributionAnalyticsSummaryResponse,
    CostAttributionCoordinator,
    GenerationOutcomeStatus,
    LocalObservabilityReceipt,
    get_cost_attribution_coordinator,
    reset_cost_attribution_coordinator,
)
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType


@pytest.fixture(autouse=True)
def isolated_endpoint_state() -> None:
    """Reset cost attribution and budget quarantine singletons around each test."""
    reset_cost_attribution_coordinator()
    reset_budget_quarantine_coordinator()


def _make_client(auth_holder: list[UserAPIKeyAuth]) -> TestClient:
    app: Final = FastAPI()
    app.include_router(cost_attribution_router)

    async def override_auth() -> UserAPIKeyAuth:
        return auth_holder[0]

    app.dependency_overrides[user_api_key_auth] = override_auth
    return TestClient(app)


def test_http_endpoints_full_lifecycle_and_window_filtering() -> None:
    """Exercise all 9 cost attribution HTTP routes end-to-end with cohort window filtering."""
    admin_auth: Final = UserAPIKeyAuth(user_id="proxy-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    client: Final = _make_client([admin_auth])

    budget_res: Final = client.post(
        "/management/v1/cost-attribution/inspection-budgets",
        json={
            "scope_id": "ws-http",
            "edition": "saas",
            "max_inspection_budget_nanos": 1_000_000,
            "max_inspection_calls": 4,
        },
    )
    assert budget_res.status_code == 200

    rej_res: Final = client.post(
        "/management/v1/cost-attribution/pre-admission-rejections",
        json={
            "rejection_id": "http-rej-1",
            "scope_id": "ws-http",
            "correlation_id": "corr-rej",
            "reason_code": "budget_exceeded",
            "timestamp_epoch": 100.0,
        },
    )
    assert rej_res.status_code == 200

    insp_res: Final = client.post(
        "/management/v1/cost-attribution/internal-inspections",
        json={
            "inspection_id": "http-insp-1",
            "scope_id": "ws-http",
            "correlation_id": "corr-http-1",
            "classifier_model": "guard-v1",
            "tokens_used": 60,
            "platform_cost_nanos": 150_000,
            "succeeded": True,
            "timestamp_epoch": 99.5,
        },
    )
    assert insp_res.status_code == 200

    gen_res: Final = client.post(
        "/management/v1/cost-attribution/generations",
        json={
            "generation_id": "http-gen-1",
            "correlation_id": "corr-http-1",
            "scope_id": "ws-http",
            "edition": "saas",
            "requested_model": "gpt-4o",
            "strict_schema_requested": True,
            "created_at_epoch": 100.0,
        },
    )
    assert gen_res.status_code == 200

    att_res: Final = client.post(
        "/management/v1/cost-attribution/attempts",
        json={
            "attempt_id": "http-att-1",
            "generation_id": "http-gen-1",
            "actual_model": "gpt-4o",
            "actual_provider": "openai",
            "reserved_upper_bound_nanos": 5_000_000,
            "usage_confirmed": False,
            "created_at_epoch": 100.2,
        },
    )
    assert att_res.status_code == 200

    settle_res: Final = client.post(
        "/management/v1/cost-attribution/attempts/settle",
        json={
            "attempt_id": "http-att-1",
            "settlement_event_id": "http-evt-1",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "termination_kind": "normal_completion",
            "input_model_cost_nanos": 1_000_000,
            "output_model_cost_nanos": 2_000_000,
            "settled_at_epoch": 100.5,
        },
    )
    assert settle_res.status_code == 200

    outcome_res: Final = client.post(
        "/management/v1/cost-attribution/generations/http-gen-1/outcome",
        json={
            "outcome_status": "completed_valid",
            "schema_validated": False,
            "updated_at_epoch": 100.6,
        },
    )
    assert outcome_res.status_code == 200
    assert outcome_res.json()["outcome_status"] == GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID.value

    sticky_outcome: Final = client.post(
        "/management/v1/cost-attribution/generations/http-gen-1/outcome",
        json={
            "outcome_status": "completed_valid",
            "schema_validated": None,
            "updated_at_epoch": 100.7,
        },
    )
    assert sticky_outcome.status_code == 200
    assert sticky_outcome.json()["outcome_status"] == GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID.value

    receipt_res: Final = client.get("/management/v1/cost-attribution/generations/http-gen-1/receipt")
    assert receipt_res.status_code == 200
    receipt: Final[LocalObservabilityReceipt] = LocalObservabilityReceipt.model_validate_json(receipt_res.text)
    assert receipt.internal_inspection_count == 1
    assert receipt.confirmed_customer_payable_nanos == 3_000_000

    summary_res: Final = client.get(
        "/management/v1/analytics/cost-attribution/summary",
        params={"scope_id": "ws-http", "window_start_epoch": 100.0, "window_end_epoch": 110.0},
    )
    assert summary_res.status_code == 200
    summary: Final[CostAttributionAnalyticsSummaryResponse] = (
        CostAttributionAnalyticsSummaryResponse.model_validate_json(summary_res.text)
    )
    assert summary.totals.logical_generation_count == 1
    assert summary.totals.internal_inspection_count == 1
    assert summary.totals.confirmed_customer_total_payable_nanos == 3_000_000

    bad_window: Final = client.get(
        "/management/v1/analytics/cost-attribution/summary",
        params={"scope_id": "ws-http", "window_start_epoch": 200.0, "window_end_epoch": 100.0},
    )
    assert bad_window.status_code == 400


def test_http_fail_closed_inspection_retry_idempotency_and_quarantine_invariants() -> None:
    """Verify failed inspection retries stay 503, settlement flag conflicts return 409, and quarantine caps match."""
    q_coord: Final = get_budget_quarantine_coordinator()
    _ = q_coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-inv",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=100_000_000,
        )
    )
    _ = q_coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-other",
            edition=DeploymentBillingEdition.ON_PREM_LICENSE,
        )
    )
    q_att: Final = q_coord.acquire_attempt(
        scope_id="ws-inv",
        request_id="req-cap",
        attempt_id="q-cap-1",
        estimated_upper_bound_nanos=4_000_000,
        monotonic_now=100.0,
    )
    q_other: Final = q_coord.acquire_attempt(
        scope_id="ws-other",
        request_id="req-other",
        attempt_id="q-other-1",
        estimated_upper_bound_nanos=1_000_000,
        monotonic_now=101.0,
    )

    admin_auth: Final = UserAPIKeyAuth(user_id="proxy-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    client: Final = _make_client([admin_auth])
    coord: Final[CostAttributionCoordinator] = get_cost_attribution_coordinator()

    fail_payload: Final = {
        "inspection_id": "insp-fail-retry",
        "scope_id": "ws-inv",
        "correlation_id": "corr-fail-retry",
        "classifier_model": "guard-v1",
        "tokens_used": 25,
        "platform_cost_nanos": 100_000,
        "succeeded": False,
        "failure_reason": "timeout",
    }
    first_fail: Final = client.post("/management/v1/cost-attribution/internal-inspections", json=fail_payload)
    second_fail: Final = client.post("/management/v1/cost-attribution/internal-inspections", json=fail_payload)
    assert first_fail.status_code == 503
    assert second_fail.status_code == 503

    conflict_insp: Final = client.post(
        "/management/v1/cost-attribution/internal-inspections",
        json={**fail_payload, "succeeded": True},
    )
    assert conflict_insp.status_code == 409

    edition_mismatch: Final = client.post(
        "/management/v1/cost-attribution/generations",
        json={
            "generation_id": "gen-bad-edition",
            "correlation_id": "corr-bad-edition",
            "scope_id": "ws-inv",
            "edition": "on_prem_license",
            "requested_model": "gpt-4o",
        },
    )
    assert edition_mismatch.status_code == 409

    _ = client.post(
        "/management/v1/cost-attribution/generations",
        json={
            "generation_id": "gen-inv",
            "correlation_id": "corr-shared",
            "scope_id": "ws-inv",
            "requested_model": "gpt-4o",
        },
    )
    _ = client.post(
        "/management/v1/cost-attribution/generations",
        json={
            "generation_id": "gen-other",
            "correlation_id": "corr-shared",
            "scope_id": "ws-other",
            "requested_model": "gpt-4o",
        },
    )
    _ = client.post(
        "/management/v1/cost-attribution/internal-inspections",
        json={
            "inspection_id": "insp-other-shared",
            "scope_id": "ws-other",
            "correlation_id": "corr-shared",
            "classifier_model": "guard-v1",
            "tokens_used": 10,
            "platform_cost_nanos": 50_000,
            "succeeded": True,
        },
    )
    inv_receipt: Final = LocalObservabilityReceipt.model_validate_json(
        client.get("/management/v1/cost-attribution/generations/gen-inv/receipt").text
    )
    assert inv_receipt.internal_inspection_count == 0

    wrong_q_scope: Final = client.post(
        "/management/v1/cost-attribution/attempts",
        json={
            "attempt_id": "att-bad-q",
            "generation_id": "gen-inv",
            "quarantine_attempt_id": q_other.attempt_id,
            "actual_model": "gpt-4o",
            "actual_provider": "openai",
        },
    )
    assert wrong_q_scope.status_code == 409

    missing_q: Final = client.post(
        "/management/v1/cost-attribution/attempts",
        json={
            "attempt_id": "att-missing-q",
            "generation_id": "gen-inv",
            "quarantine_attempt_id": "q-does-not-exist",
            "actual_model": "gpt-4o",
            "actual_provider": "openai",
        },
    )
    assert missing_q.status_code == 404

    _ = client.post(
        "/management/v1/cost-attribution/attempts",
        json={
            "attempt_id": "att-cap-1",
            "generation_id": "gen-inv",
            "quarantine_attempt_id": q_att.attempt_id,
            "actual_model": "gpt-4o",
            "actual_provider": "openai",
            "usage_confirmed": False,
        },
    )
    settled_cap: Final = client.post(
        "/management/v1/cost-attribution/attempts/settle",
        json={
            "attempt_id": "att-cap-1",
            "settlement_event_id": "evt-cap-1",
            "prompt_tokens": 100,
            "completion_tokens": 0,
            "is_refusal": False,
            "termination_kind": "normal_completion",
            "input_model_cost_nanos": 5_000_000,
            "output_model_cost_nanos": 2_000_000,
        },
    )
    assert settled_cap.status_code == 200
    assert settled_cap.json()["attempt"]["confirmed_customer_total_payable_nanos"] == 4_000_000
    assert q_coord.get_scope_summary("ws-inv").settled_spend_nanos == 4_000_000

    waiver_flag_conflict: Final = client.post(
        "/management/v1/cost-attribution/attempts/settle",
        json={
            "attempt_id": "att-cap-1",
            "settlement_event_id": "evt-cap-1",
            "prompt_tokens": 100,
            "completion_tokens": 0,
            "is_refusal": True,
            "termination_kind": "normal_completion",
            "input_model_cost_nanos": 5_000_000,
            "output_model_cost_nanos": 2_000_000,
        },
    )
    assert waiver_flag_conflict.status_code == 409

    onprem_unconfirmed: Final = client.post(
        "/management/v1/cost-attribution/attempts",
        json={
            "attempt_id": "att-onprem-pending",
            "generation_id": "gen-other",
            "actual_model": "gpt-4o",
            "actual_provider": "openai",
            "credential_source": "on_prem_customer",
            "usage_confirmed": False,
        },
    )
    assert onprem_unconfirmed.status_code == 200
    assert onprem_unconfirmed.json()["provisional_pending_estimate_nanos"] == 0

    invalid_empty_id: Final = client.post(
        "/management/v1/cost-attribution/generations",
        json={
            "generation_id": "   ",
            "correlation_id": "corr-empty",
            "scope_id": "ws-inv",
            "requested_model": "gpt-4o",
        },
    )
    assert invalid_empty_id.status_code == 422
    assert coord.has_generation("gen-inv")


def test_http_rbac_scoped_management_keys_and_templated_route_checks() -> None:
    """Verify tenant-scoped MANAGEMENT keys, non-admin 403 error envelopes, and templated RouteChecks."""
    auth_holder: Final = [UserAPIKeyAuth(user_id="regular-user", user_role=LitellmUserRoles.INTERNAL_USER)]
    client: Final = _make_client(auth_holder)

    denied_summary: Final = client.get("/management/v1/analytics/cost-attribution/summary")
    assert denied_summary.status_code == 403
    assert denied_summary.json()["detail"]["error"]["type"] == "cost_attribution_error"

    unscoped_mgmt: Final = UserAPIKeyAuth(
        user_id="org-admin-unscoped",
        user_role=LitellmUserRoles.INTERNAL_USER,
        key_type=LiteLLMKeyType.MANAGEMENT,
    )
    auth_holder[0] = unscoped_mgmt
    assert (
        client.post(
            "/management/v1/cost-attribution/generations",
            json={
                "generation_id": "gen-unscoped",
                "correlation_id": "corr-unscoped",
                "scope_id": "ws-a",
                "requested_model": "gpt-4o",
            },
        ).status_code
        == 403
    )

    scoped_mgmt_a: Final = UserAPIKeyAuth(
        user_id="team-admin-a",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="ws-a",
        key_type=LiteLLMKeyType.MANAGEMENT,
    )
    auth_holder[0] = scoped_mgmt_a
    assert (
        client.post(
            "/management/v1/cost-attribution/generations",
            json={
                "generation_id": "gen-team-a",
                "correlation_id": "corr-team-a",
                "scope_id": "ws-a",
                "requested_model": "gpt-4o",
            },
        ).status_code
        == 200
    )
    assert (
        client.get("/management/v1/analytics/cost-attribution/summary", params={"scope_id": "ws-a"}).status_code == 200
    )
    assert (
        client.post(
            "/management/v1/cost-attribution/generations",
            json={
                "generation_id": "gen-team-b",
                "correlation_id": "corr-team-b",
                "scope_id": "ws-b",
                "requested_model": "gpt-4o",
            },
        ).status_code
        == 403
    )
    assert (
        client.get("/management/v1/analytics/cost-attribution/summary", params={"scope_id": "ws-b"}).status_code == 403
    )
    assert client.get("/management/v1/analytics/cost-attribution/summary").status_code == 403

    admin_auth: Final = UserAPIKeyAuth(user_id="proxy-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    auth_holder[0] = admin_auth
    assert (
        client.post(
            "/management/v1/cost-attribution/generations",
            json={
                "generation_id": "gen-team-b",
                "correlation_id": "corr-team-b",
                "scope_id": "ws-b",
                "requested_model": "gpt-4o",
            },
        ).status_code
        == 200
    )
    auth_holder[0] = scoped_mgmt_a
    assert client.get("/management/v1/cost-attribution/generations/gen-team-b/receipt").status_code == 403
    assert client.get("/management/v1/cost-attribution/generations/gen-team-a/receipt").status_code == 200

    view_only: Final = UserAPIKeyAuth(
        user_id="viewer:cost",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )
    auth_holder[0] = view_only
    for route in COST_ATTRIBUTION_VIEW_ONLY_BLOCKED_ROUTES:
        resolved_route: str = route.replace("{generation_id}", "gen-team-a")
        req: Request = Request({"type": "http", "method": "POST", "path": resolved_route, "headers": []})
        with pytest.raises(HTTPException) as blocked_exc:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
                route=resolved_route,
                request=req,
                valid_token=view_only,
                request_data={},
            )
        assert blocked_exc.value.status_code == 403

    receipt_req: Final = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/management/v1/cost-attribution/generations/gen-team-a/receipt",
            "headers": [],
        }
    )
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        route="/management/v1/cost-attribution/generations/gen-team-a/receipt",
        request=receipt_req,
        valid_token=view_only,
        request_data={},
    )
