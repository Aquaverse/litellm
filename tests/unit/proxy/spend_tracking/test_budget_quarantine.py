"""Behavioral tests for dual-edition budget reservation, four-way accounting, and quarantine."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from decimal import Decimal
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.budget_quarantine import (
    BUDGET_QUARANTINE_VIEW_ONLY_BLOCKED_ROUTES,
    AttemptLiabilityStatus,
    AttemptSlotPhase,
    BudgetQuarantineCoordinator,
    BudgetQuarantineRefusalError,
    DeploymentBillingEdition,
    QuarantineAlertEvent,
    RefusalCategory,
    ScopeCapacityAndBudgetConfig,
    acquire_scoped_attempt_for_request,
    extract_request_max_cost_nanos,
    nanos_to_float,
    nanos_to_usd_str,
    reset_budget_quarantine_coordinator,
    set_budget_quarantine_coordinator,
    usd_to_nanos_ceil,
    usd_to_nanos_exact,
)
from litellm.proxy.spend_tracking.budget_quarantine.endpoints import router as budget_quarantine_router
from litellm.proxy.spend_tracking.budget_reservation import release_budget_reservation_on_cancel


def _make_auth(
    *,
    user_id: str = "admin-1",
    role: LitellmUserRoles = LitellmUserRoles.PROXY_ADMIN,
    metadata: dict[str, object] | None = None,
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_id=user_id,
        user_role=role,
        metadata=metadata if metadata is not None else {},
    )


@pytest.fixture(autouse=True)
def _isolated_quarantine_coordinator() -> Iterator[None]:
    reset_budget_quarantine_coordinator()
    yield
    reset_budget_quarantine_coordinator()


def test_fixed_point_precision_and_max_cost_validation() -> None:
    exact_10c: Final[int] = usd_to_nanos_exact("0.10")
    tiny_over: Final[int] = usd_to_nanos_ceil("0.100000001")
    assert exact_10c == 100_000_000
    assert tiny_over == 100_000_001
    assert tiny_over > exact_10c
    assert nanos_to_usd_str(exact_10c) == "0.1"
    assert nanos_to_float(exact_10c) == pytest.approx(0.1)

    assert extract_request_max_cost_nanos({"max_cost": Decimal("0.25")}) == 250_000_000
    assert extract_request_max_cost_nanos({"metadata": {"max_cost": "1.50"}}) == 1_500_000_000
    assert extract_request_max_cost_nanos({"model": "gpt-4o"}) is None

    for bad_payload in (
        {"max_cost": True},
        {"max_cost": -0.01},
        {"max_cost": "NaN"},
        {"max_cost": "not-a-number"},
    ):
        with pytest.raises(HTTPException) as exc:
            _ = extract_request_max_cost_nanos(bad_payload)
        assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_saas_concurrent_hard_budget_and_slot_distinction() -> None:
    coordinator: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator()
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-saas-conc",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=usd_to_nanos_exact("10.00"),
            max_active_execution_slots=10,
            max_quarantine_slots=4,
        )
    )

    per_call_nanos: Final[int] = usd_to_nanos_ceil("2.50")

    async def _attempt_call(idx: int) -> str:
        try:
            _ = coordinator.acquire_attempt(
                scope_id="scope-saas-conc",
                request_id=f"req-{idx}",
                attempt_id=f"att-{idx}",
                estimated_upper_bound_nanos=per_call_nanos,
            )
        except BudgetQuarantineRefusalError as exc:
            return f"refused:{exc.category.value}:{exc.status_code}"
        return "admitted"

    outcomes: Final[list[str]] = await asyncio.gather(*(_attempt_call(i) for i in range(20)))
    assert outcomes.count("admitted") == 4
    assert outcomes.count("refused:budget_exceeded:402") == 16

    summary: Final = coordinator.get_scope_summary("scope-saas-conc")
    assert summary.pending_reserved_nanos == usd_to_nanos_exact("10.00")
    assert summary.active_execution_slots_in_use == 4

    # Distinguish active concurrency slot exhaustion (429) from budget exhaustion (402).
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-slot-cap",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=usd_to_nanos_exact("1000.00"),
            max_active_execution_slots=2,
            max_quarantine_slots=4,
        )
    )
    _ = coordinator.acquire_attempt(
        scope_id="scope-slot-cap",
        request_id="req-s1",
        attempt_id="att-s1",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("1.00"),
    )
    _ = coordinator.acquire_attempt(
        scope_id="scope-slot-cap",
        request_id="req-s2",
        attempt_id="att-s2",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("1.00"),
    )
    with pytest.raises(BudgetQuarantineRefusalError) as exc_slot:
        _ = coordinator.acquire_attempt(
            scope_id="scope-slot-cap",
            request_id="req-s3",
            attempt_id="att-s3",
            estimated_upper_bound_nanos=usd_to_nanos_ceil("1.00"),
        )
    assert exc_slot.value.status_code == 429
    assert exc_slot.value.category == RefusalCategory.CONCURRENCY_SLOT_EXHAUSTED


def test_fallback_retains_pending_liability_and_enforces_request_max_cost() -> None:
    coordinator: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator()
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-fallback",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=usd_to_nanos_exact("10.00"),
            max_active_execution_slots=8,
            max_quarantine_slots=4,
        )
    )

    primary = coordinator.acquire_attempt(
        scope_id="scope-fallback",
        request_id="req-fb-1",
        attempt_id="att-fb-1",
        attempt_index=1,
        estimated_upper_bound_nanos=usd_to_nanos_ceil("6.00"),
        request_max_cost_nanos=usd_to_nanos_exact("12.00"),
    )
    # Primary times out / client disconnects; upstream state unconfirmed.
    quarantined = coordinator.transition_on_disconnect_or_unknown(
        attempt_id=primary.attempt_id,
        client_disconnected=True,
        upstream_confirmed_ended=False,
    )
    assert quarantined.liability_status == AttemptLiabilityStatus.PENDING_RECONCILIATION
    assert quarantined.reserved_upper_bound_nanos == usd_to_nanos_exact("6.00")

    # Costlier backup attempt ($5.00) must account for the retained $6.00 pending liability -> 6 + 5 > 10.
    with pytest.raises(BudgetQuarantineRefusalError) as exc_fb:
        _ = coordinator.acquire_attempt(
            scope_id="scope-fallback",
            request_id="req-fb-1",
            attempt_id="att-fb-2",
            attempt_index=2,
            estimated_upper_bound_nanos=usd_to_nanos_ceil("5.00"),
            request_max_cost_nanos=usd_to_nanos_exact("12.00"),
        )
    assert exc_fb.value.status_code == 402
    assert exc_fb.value.category == RefusalCategory.BUDGET_EXCEEDED

    # Raise scope hard budget to $12.00; now test caller-level max_cost enforcement ($8.00 ceiling).
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-fallback",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=usd_to_nanos_exact("12.00"),
            max_active_execution_slots=8,
            max_quarantine_slots=4,
        )
    )
    with pytest.raises(BudgetQuarantineRefusalError) as exc_max_cost:
        _ = coordinator.acquire_attempt(
            scope_id="scope-fallback",
            request_id="req-fb-1",
            attempt_id="att-fb-2",
            attempt_index=2,
            estimated_upper_bound_nanos=usd_to_nanos_ceil("5.00"),
            request_max_cost_nanos=usd_to_nanos_exact("8.00"),
        )
    assert exc_max_cost.value.status_code == 400
    assert exc_max_cost.value.category == RefusalCategory.REQUEST_MAX_COST_EXCEEDED

    # Within both scope limit ($12.00) and request max_cost ($12.00): fallback succeeds holding $11.00.
    backup = acquire_scoped_attempt_for_request(
        request_body={"model": "gpt-4o", "max_cost": "12.00", "billing_scope_id": "scope-fallback"},
        valid_token=None,
        estimated_cost_usd="5.00",
        request_id="req-fb-1",
        attempt_id="att-fb-2",
        attempt_index=2,
        coordinator=coordinator,
    )
    assert backup is not None
    assert coordinator.get_scope_summary("scope-fallback").pending_reserved_nanos == usd_to_nanos_exact("11.00")


def test_on_prem_license_edition_has_zero_usage_receivables_and_enforces_local_quota() -> None:
    coordinator: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator()
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-onprem",
            edition=DeploymentBillingEdition.ON_PREM_LICENSE,
            local_token_quota_limit=1000,
            max_active_execution_slots=4,
            max_quarantine_slots=2,
        )
    )

    rec = coordinator.acquire_attempt(
        scope_id="scope-onprem",
        request_id="req-op-1",
        attempt_id="att-op-1",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("12.34"),
        estimated_tokens=600,
    )
    assert rec.liability_status == AttemptLiabilityStatus.LICENSE_EXEMPT
    assert rec.reserved_upper_bound_nanos == 0
    assert rec.external_vendor_cost_estimate_nanos == usd_to_nanos_exact("12.34")

    _ = coordinator.transition_on_disconnect_or_unknown(
        attempt_id="att-op-1",
        client_disconnected=True,
        upstream_confirmed_ended=False,
    )
    receipt = coordinator.reconcile_attempt_settlement(
        "recon-op-1",
        attempt_id="att-op-1",
        actual_cost_nanos=usd_to_nanos_exact("9.87"),
        upstream_confirmed_ended=True,
    )
    assert receipt.settled_receivable_nanos == 0
    assert receipt.released_difference_nanos == 0
    assert receipt.external_vendor_actual_nanos == usd_to_nanos_exact("9.87")

    summary: Final = coordinator.get_scope_summary("scope-onprem")
    assert summary.platform_usage_receivable_nanos == 0
    assert summary.platform_refund_total_nanos == 0
    assert summary.settled_spend_nanos == 0
    assert summary.pending_reserved_nanos == 0
    assert summary.external_vendor_cost_estimate_total_nanos == usd_to_nanos_exact("9.87")

    # Local token quota is still enforced on on-prem license deployments.
    with pytest.raises(BudgetQuarantineRefusalError) as exc_quota:
        _ = coordinator.acquire_attempt(
            scope_id="scope-onprem",
            request_id="req-op-2",
            attempt_id="att-op-2",
            estimated_upper_bound_nanos=usd_to_nanos_ceil("1.00"),
            estimated_tokens=500,
        )
    assert exc_quota.value.status_code == 429
    assert exc_quota.value.category == RefusalCategory.LOCAL_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_client_disconnect_quarantine_saturation_and_no_auto_zero_over_time() -> None:
    emitted_alerts: Final[list[QuarantineAlertEvent]] = []
    coordinator: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator(alert_callback=emitted_alerts.append)
    set_budget_quarantine_coordinator(coordinator)
    _ = coordinator.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="scope-quarantine",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=usd_to_nanos_exact("50.00"),
            max_active_execution_slots=4,
            max_quarantine_slots=2,
            quarantine_observation_sla_seconds=60.0,
        )
    )

    # Attempt 1 disconnects via release_budget_reservation_on_cancel hook.
    _ = coordinator.acquire_attempt(
        scope_id="scope-quarantine",
        request_id="req-q1",
        attempt_id="att-q1",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("3.00"),
        monotonic_now=100.0,
    )
    await release_budget_reservation_on_cancel({"quarantine_attempt_id": "att-q1", "finalized": False})

    att_q1: Final = coordinator.get_attempt("att-q1")
    assert att_q1.logical_connection_open is False
    assert att_q1.slot_phase == AttemptSlotPhase.QUARANTINED
    assert att_q1.liability_status == AttemptLiabilityStatus.PENDING_RECONCILIATION
    assert coordinator.get_scope_summary("scope-quarantine").logical_connections_open == 0
    assert coordinator.get_scope_summary("scope-quarantine").active_execution_slots_in_use == 0
    assert coordinator.get_scope_summary("scope-quarantine").quarantine_slots_in_use == 1

    # Attempt 2 also disconnects unconfirmed -> fills quarantine pool (2/2) and triggers alert.
    _ = coordinator.acquire_attempt(
        scope_id="scope-quarantine",
        request_id="req-q2",
        attempt_id="att-q2",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("4.00"),
        monotonic_now=110.0,
    )
    await release_budget_reservation_on_cancel({"quarantine_attempt_id": "att-q2", "finalized": False})
    assert coordinator.get_scope_summary("scope-quarantine").quarantine_slots_in_use == 2

    # Attempt 3 is rejected when quarantine pool is saturated, emitting operational alert.
    with pytest.raises(BudgetQuarantineRefusalError) as exc_sat:
        _ = coordinator.acquire_attempt(
            scope_id="scope-quarantine",
            request_id="req-q3",
            attempt_id="att-q3",
            estimated_upper_bound_nanos=usd_to_nanos_ceil("1.00"),
            monotonic_now=120.0,
        )
    assert exc_sat.value.status_code == 503
    assert exc_sat.value.category == RefusalCategory.QUARANTINE_CAPACITY_EXHAUSTED
    assert any(alert.reason_code == "quarantine_capacity_exhausted" for alert in emitted_alerts)

    # Advancing monotonic time arbitrarily (+86400s) emits SLA alerts without clearing pending funds or slots.
    sla_alerts: Final = coordinator.evaluate_observation_timers(
        scope_id="scope-quarantine",
        monotonic_now=time.monotonic() + 86500.0,
    )
    assert len(sla_alerts) == 2
    assert all(alert.reason_code == "quarantine_observation_sla_exceeded" for alert in sla_alerts)
    summary_after_wait: Final = coordinator.get_scope_summary("scope-quarantine")
    assert summary_after_wait.quarantine_slots_in_use == 2
    assert summary_after_wait.pending_reserved_nanos == usd_to_nanos_exact("7.00")


def test_idempotent_reconciliation_write_off_audit_and_control_plane_auth() -> None:
    coordinator: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator()
    set_budget_quarantine_coordinator(coordinator)

    current_auth: dict[str, UserAPIKeyAuth] = {
        "caller": _make_auth(user_id="admin-1", role=LitellmUserRoles.PROXY_ADMIN)
    }

    async def _override_auth() -> UserAPIKeyAuth:
        return current_auth["caller"]

    app: Final[FastAPI] = FastAPI()
    app.include_router(budget_quarantine_router)
    app.dependency_overrides[user_api_key_auth] = _override_auth
    client: Final[TestClient] = TestClient(app)

    # View-only admin and plain user blocked from write operations; RouteChecks blocks write routes.
    current_auth["caller"] = _make_auth(user_id="viewer", role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    assert (
        client.post(
            "/management/v1/billing-quarantine/scopes",
            json={"scope_id": "ws-settle", "edition": "saas"},
        ).status_code
        == 403
    )
    for blocked_route in BUDGET_QUARANTINE_VIEW_ONLY_BLOCKED_ROUTES:
        with pytest.raises(HTTPException) as exc_view:
            RouteChecks._check_proxy_admin_viewer_access(  # pyright: ignore[reportPrivateUsage]  # verifying view-only blocklist registration
                route=blocked_route,
                _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
                request_data={},
            )
        assert exc_view.value.status_code == 403

    current_auth["caller"] = _make_auth(user_id="admin-1", role=LitellmUserRoles.PROXY_ADMIN)
    resp_scope = client.post(
        "/management/v1/billing-quarantine/scopes",
        json={
            "scope_id": "ws-settle",
            "edition": "saas",
            "hard_budget_limit_nanos": usd_to_nanos_exact("20.00"),
            "max_active_execution_slots": 4,
            "max_quarantine_slots": 2,
        },
    )
    assert resp_scope.status_code == 200

    # Quarantined attempt 1: reserved $4.00, delayed actual invoice $1.25 -> idempotent settle.
    _ = coordinator.acquire_attempt(
        scope_id="ws-settle",
        request_id="req-s1",
        attempt_id="att-s1",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("4.00"),
    )
    _ = coordinator.transition_on_disconnect_or_unknown(
        attempt_id="att-s1",
        client_disconnected=True,
        upstream_confirmed_ended=False,
    )

    first_recon = client.post(
        "/management/v1/billing-quarantine/reconcile",
        json={
            "attempt_id": "att-s1",
            "reconciliation_id": "inv-001",
            "actual_cost_nanos": usd_to_nanos_exact("1.25"),
            "upstream_confirmed_ended": True,
        },
    )
    assert first_recon.status_code == 200
    assert first_recon.json()["idempotent_replay"] is False
    assert first_recon.json()["settled_receivable_nanos"] == usd_to_nanos_exact("1.25")
    assert first_recon.json()["released_difference_nanos"] == usd_to_nanos_exact("2.75")

    # Duplicate reconciliation callbacks must be idempotent with zero double-charging.
    for _ in range(3):
        dup_recon = client.post(
            "/management/v1/billing-quarantine/reconcile",
            json={
                "attempt_id": "att-s1",
                "reconciliation_id": "inv-001",
                "actual_cost_nanos": usd_to_nanos_exact("1.25"),
                "upstream_confirmed_ended": True,
            },
        )
        assert dup_recon.status_code == 200
        assert dup_recon.json()["idempotent_replay"] is True

    summary_after_s1: Final = coordinator.get_scope_summary("ws-settle")
    assert summary_after_s1.settled_spend_nanos == usd_to_nanos_exact("1.25")
    assert summary_after_s1.platform_refund_total_nanos == usd_to_nanos_exact("2.75")
    assert summary_after_s1.quarantine_slots_in_use == 0

    # Quarantined attempt 2: actual overage ($2.40 vs $2.00 reserved) caps customer charge at $2.00.
    _ = coordinator.acquire_attempt(
        scope_id="ws-settle",
        request_id="req-s2",
        attempt_id="att-s2",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("2.00"),
    )
    overage_recon = coordinator.reconcile_attempt_settlement(
        "inv-002",
        attempt_id="att-s2",
        actual_cost_nanos=usd_to_nanos_exact("2.40"),
        upstream_confirmed_ended=True,
    )
    assert overage_recon.settled_receivable_nanos == usd_to_nanos_exact("2.00")
    assert overage_recon.platform_overage_absorbed_nanos == usd_to_nanos_exact("0.40")

    # Quarantined attempt 3: platform write-off requires valid authorization and writes audit entry first.
    _ = coordinator.acquire_attempt(
        scope_id="ws-settle",
        request_id="req-s3",
        attempt_id="att-s3",
        estimated_upper_bound_nanos=usd_to_nanos_ceil("3.00"),
    )
    _ = coordinator.transition_on_disconnect_or_unknown(
        attempt_id="att-s3",
        client_disconnected=True,
        upstream_confirmed_ended=False,
    )
    bad_wo = client.post(
        "/management/v1/billing-quarantine/write-off",
        json={
            "adjustment_id": "adj-bad",
            "attempt_id": "att-s3",
            "approver_id": "finance-lead",
            "authorization_ref": "AUTH-2026-01",
            "reason": "over_cap_attempt",
            "customer_charged_nanos": usd_to_nanos_exact("3.50"),
        },
    )
    assert bad_wo.status_code == 400

    good_wo = client.post(
        "/management/v1/billing-quarantine/write-off",
        json={
            "adjustment_id": "adj-001",
            "attempt_id": "att-s3",
            "approver_id": "finance-lead",
            "authorization_ref": "AUTH-2026-02",
            "reason": "upstream_unreconciled_sla_write_off",
            "customer_charged_nanos": usd_to_nanos_exact("0.50"),
        },
    )
    assert good_wo.status_code == 200
    assert good_wo.json()["customer_charged_nanos"] == usd_to_nanos_exact("0.50")
    assert good_wo.json()["platform_absorbed_nanos"] == usd_to_nanos_exact("2.50")

    adjustments_resp = client.get("/management/v1/billing-quarantine/adjustments?scope_id=ws-settle")
    assert adjustments_resp.status_code == 200
    assert len(adjustments_resp.json()["entries"]) == 1
    assert adjustments_resp.json()["entries"][0]["adjustment_id"] == "adj-001"
    assert coordinator.get_attempt("att-s3").liability_status == AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF
    assert coordinator.get_scope_summary("ws-settle").pending_reserved_nanos == 0
    assert coordinator.get_scope_summary("ws-settle").quarantine_slots_in_use == 0
