"""Thread-safe four-way ledger and quarantine slot coordinator."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Final

from fastapi import HTTPException

from litellm.proxy.spend_tracking.budget_quarantine.models import (
    AccountingAdjustmentEntry,
    AttemptExecutionRecord,
    AttemptLiabilityStatus,
    AttemptSlotPhase,
    BudgetQuarantineRefusalError,
    DeploymentBillingEdition,
    QuarantineAlertEvent,
    ReconciliationReceipt,
    RefusalCategory,
    ScopeCapacityAndBudgetConfig,
    ScopeLedgerSummary,
)


class _ScopeCounters:
    def __init__(self) -> None:
        self.settled_spend_nanos: int = 0
        self.platform_usage_receivable_nanos: int = 0
        self.platform_refund_total_nanos: int = 0
        self.external_vendor_cost_estimate_total_nanos: int = 0
        self.platform_absorbed_write_off_total_nanos: int = 0
        self.local_tokens_in_use: int = 0
        self.open_request_connections: Final = set[str]()


def _require_non_empty_field(value: str, field_name: str) -> str:
    stripped: Final[str] = value.strip()
    if not stripped:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "invalid_write_off_authorization",
                    "message": f"Field '{field_name}' must be non-empty for write-off approval.",
                }
            },
        )
    return stripped


def _elapsed_quarantine_seconds(record: AttemptExecutionRecord, monotonic_now: float) -> float | None:
    if record.slot_phase != AttemptSlotPhase.QUARANTINED or record.quarantined_at_monotonic is None:
        return None
    return monotonic_now - record.quarantined_at_monotonic


class BudgetQuarantineCoordinator:
    """Thread-safe coordinator separating connections, execution slots, quarantine, and finances."""

    def __init__(
        self,
        *,
        alert_callback: Callable[[QuarantineAlertEvent], None] | None = None,
    ) -> None:
        self._lock: Final[threading.RLock] = threading.RLock()
        self._configs: Final = dict[str, ScopeCapacityAndBudgetConfig]()
        self._counters: Final = dict[str, _ScopeCounters]()
        self._attempts: Final = dict[str, AttemptExecutionRecord]()
        self._alerts: Final = list[QuarantineAlertEvent]()
        self._adjustments: Final = list[AccountingAdjustmentEntry]()
        self._reconcile_receipts: Final = dict[tuple[str, str], ReconciliationReceipt]()
        self._sla_alerted_attempts: Final = set[str]()
        self._alert_callback: Final[Callable[[QuarantineAlertEvent], None] | None] = alert_callback

    def _scope_attempts(self, scope_id: str) -> tuple[AttemptExecutionRecord, ...]:
        return tuple(record for record in self._attempts.values() if record.scope_id == scope_id)

    def _live_metrics(self, scope_id: str) -> tuple[int, int, int]:
        attempts: Final[tuple[AttemptExecutionRecord, ...]] = self._scope_attempts(scope_id)
        active_slots: Final[int] = sum(1 for item in attempts if item.slot_phase == AttemptSlotPhase.ACTIVE)
        quarantine_slots: Final[int] = sum(1 for item in attempts if item.slot_phase == AttemptSlotPhase.QUARANTINED)
        pending_nanos: Final[int] = sum(
            item.reserved_upper_bound_nanos
            for item in attempts
            if item.liability_status in {AttemptLiabilityStatus.RESERVED, AttemptLiabilityStatus.PENDING_RECONCILIATION}
        )
        return (active_slots, quarantine_slots, pending_nanos)

    def _emit_alert(
        self,
        *,
        scope_id: str,
        attempt_id: str | None,
        reason_code: str,
        active_slots: int,
        quarantine_slots: int,
        max_quarantine_slots: int,
        message: str,
    ) -> QuarantineAlertEvent:
        alert: Final[QuarantineAlertEvent] = QuarantineAlertEvent(
            alert_id=f"qalert_{uuid.uuid4().hex[:12]}",
            scope_id=scope_id,
            attempt_id=attempt_id,
            reason_code=reason_code,
            active_slots_in_use=active_slots,
            quarantine_slots_in_use=quarantine_slots,
            max_quarantine_slots=max_quarantine_slots,
            timestamp_epoch=time.time(),
            message=message,
        )
        self._alerts.append(alert)
        if self._alert_callback is not None:
            self._alert_callback(alert)
        return alert

    def has_scope(self, scope_id: str) -> bool:
        """Return True when scope_id has an explicit billing/quarantine configuration."""
        with self._lock:
            return scope_id in self._configs

    def configure_scope(self, config: ScopeCapacityAndBudgetConfig) -> ScopeLedgerSummary:
        """Register or update scope edition, budget, quota, and slot capacity bounds."""
        with self._lock:
            self._configs[config.scope_id] = config
            if config.scope_id not in self._counters:
                self._counters[config.scope_id] = _ScopeCounters()
            return self.get_scope_summary(config.scope_id)

    def get_config(self, scope_id: str) -> ScopeCapacityAndBudgetConfig:
        """Return configured ScopeCapacityAndBudgetConfig or raise HTTP 404."""
        with self._lock:
            config: Final[ScopeCapacityAndBudgetConfig | None] = self._configs.get(scope_id)
            if config is None:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "scope_not_found", "message": f"Scope '{scope_id}' not configured."}},
                )
            return config

    def has_attempt(self, attempt_id: str) -> bool:
        """Return True when attempt_id exists in the coordinator ledger."""
        with self._lock:
            return attempt_id in self._attempts

    def get_attempt(self, attempt_id: str) -> AttemptExecutionRecord:
        """Return AttemptExecutionRecord by attempt_id or raise HTTP 404."""
        with self._lock:
            record: Final[AttemptExecutionRecord | None] = self._attempts.get(attempt_id)
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "attempt_not_found", "message": f"Attempt '{attempt_id}' not found."}},
                )
            return record

    def get_scope_summary(self, scope_id: str) -> ScopeLedgerSummary:
        """Build a live four-way accounting summary for scope_id."""
        with self._lock:
            config: Final[ScopeCapacityAndBudgetConfig] = self.get_config(scope_id)
            counters: Final[_ScopeCounters] = self._counters[scope_id]
            active_slots, quarantine_slots, pending_nanos = self._live_metrics(scope_id)
            alert_count: Final[int] = sum(1 for item in self._alerts if item.scope_id == scope_id)
            return ScopeLedgerSummary(
                scope_id=scope_id,
                edition=config.edition,
                logical_connections_open=len(counters.open_request_connections),
                active_execution_slots_in_use=active_slots,
                quarantine_slots_in_use=quarantine_slots,
                max_active_execution_slots=config.max_active_execution_slots,
                max_quarantine_slots=config.max_quarantine_slots,
                settled_spend_nanos=counters.settled_spend_nanos,
                pending_reserved_nanos=pending_nanos,
                hard_budget_limit_nanos=config.hard_budget_limit_nanos,
                platform_usage_receivable_nanos=counters.platform_usage_receivable_nanos,
                platform_refund_total_nanos=counters.platform_refund_total_nanos,
                external_vendor_cost_estimate_total_nanos=counters.external_vendor_cost_estimate_total_nanos,
                platform_absorbed_write_off_total_nanos=counters.platform_absorbed_write_off_total_nanos,
                local_tokens_in_use=counters.local_tokens_in_use,
                alert_count=alert_count,
            )

    def acquire_attempt(
        self,
        *,
        scope_id: str,
        request_id: str,
        attempt_id: str,
        attempt_index: int = 1,
        estimated_upper_bound_nanos: int,
        estimated_tokens: int = 0,
        request_max_cost_nanos: int | None = None,
        open_logical_connection: bool = True,
        monotonic_now: float | None = None,
    ) -> AttemptExecutionRecord:
        """Atomically admit an execution attempt, reserving capacity and budget upper bound."""
        if estimated_upper_bound_nanos < 0 or estimated_tokens < 0:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_reservation_amount", "message": "Reservation cannot be negative."}},
            )

        with self._lock:
            config: Final[ScopeCapacityAndBudgetConfig] = self.get_config(scope_id)
            counters: Final[_ScopeCounters] = self._counters[scope_id]
            active_slots, quarantine_slots, pending_nanos = self._live_metrics(scope_id)

            if config.max_quarantine_slots > 0 and quarantine_slots >= config.max_quarantine_slots:
                _ = self._emit_alert(
                    scope_id=scope_id,
                    attempt_id=attempt_id,
                    reason_code="quarantine_capacity_exhausted",
                    active_slots=active_slots,
                    quarantine_slots=quarantine_slots,
                    max_quarantine_slots=config.max_quarantine_slots,
                    message=f"Quarantine pool exhausted for scope '{scope_id}' ({quarantine_slots}/{config.max_quarantine_slots}).",
                )
                raise BudgetQuarantineRefusalError(
                    status_code=503,
                    category=RefusalCategory.QUARANTINE_CAPACITY_EXHAUSTED,
                    message=f"Quarantine capacity exhausted for scope '{scope_id}'.",
                    details={"scope_id": scope_id, "quarantine_slots_in_use": quarantine_slots},
                )

            if (
                open_logical_connection
                and request_id not in counters.open_request_connections
                and len(counters.open_request_connections) + 1 > config.max_logical_connections
            ):
                raise BudgetQuarantineRefusalError(
                    status_code=429,
                    category=RefusalCategory.CONCURRENCY_SLOT_EXHAUSTED,
                    message=f"Logical connection limit reached for scope '{scope_id}'.",
                    details={"scope_id": scope_id, "max_logical_connections": config.max_logical_connections},
                )

            if active_slots + 1 > config.max_active_execution_slots:
                raise BudgetQuarantineRefusalError(
                    status_code=429,
                    category=RefusalCategory.CONCURRENCY_SLOT_EXHAUSTED,
                    message=f"Active execution slot limit reached for scope '{scope_id}'.",
                    details={"scope_id": scope_id, "max_active_execution_slots": config.max_active_execution_slots},
                )

            if (
                config.local_token_quota_limit is not None
                and counters.local_tokens_in_use + estimated_tokens > config.local_token_quota_limit
            ):
                raise BudgetQuarantineRefusalError(
                    status_code=429,
                    category=RefusalCategory.LOCAL_QUOTA_EXCEEDED,
                    message=f"Local token quota exhausted for scope '{scope_id}'.",
                    details={"scope_id": scope_id, "local_token_quota_limit": config.local_token_quota_limit},
                )

            now_mono: Final[float] = monotonic_now if monotonic_now is not None else time.monotonic()

            if config.edition == DeploymentBillingEdition.ON_PREM_LICENSE:
                if open_logical_connection:
                    counters.open_request_connections.add(request_id)
                counters.local_tokens_in_use += estimated_tokens
                counters.external_vendor_cost_estimate_total_nanos += estimated_upper_bound_nanos
                record_on_prem: Final[AttemptExecutionRecord] = AttemptExecutionRecord(
                    attempt_id=attempt_id,
                    request_id=request_id,
                    scope_id=scope_id,
                    attempt_index=attempt_index,
                    edition=config.edition,
                    pricing_version=config.pricing_version,
                    logical_connection_open=open_logical_connection,
                    slot_phase=AttemptSlotPhase.ACTIVE,
                    liability_status=AttemptLiabilityStatus.LICENSE_EXEMPT,
                    reserved_upper_bound_nanos=0,
                    settled_receivable_nanos=0,
                    released_refund_nanos=0,
                    external_vendor_cost_estimate_nanos=estimated_upper_bound_nanos,
                    reserved_tokens=estimated_tokens,
                    created_at_monotonic=now_mono,
                )
                self._attempts[attempt_id] = record_on_prem
                return record_on_prem

            # SaaS edition: enforce cumulative request_max_cost and workspace hard_budget_limit.
            prior_request_committed_nanos: Final[int] = sum(
                (
                    item.settled_receivable_nanos
                    if item.liability_status == AttemptLiabilityStatus.SETTLED
                    else item.reserved_upper_bound_nanos
                )
                for item in self._scope_attempts(scope_id)
                if item.request_id == request_id
                and item.liability_status != AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF
            )
            if (
                request_max_cost_nanos is not None
                and prior_request_committed_nanos + estimated_upper_bound_nanos > request_max_cost_nanos
            ):
                raise BudgetQuarantineRefusalError(
                    status_code=400,
                    category=RefusalCategory.REQUEST_MAX_COST_EXCEEDED,
                    message="Cumulative request upper bound exceeds caller max_cost limit.",
                    details={
                        "request_id": request_id,
                        "prior_request_nanos": prior_request_committed_nanos,
                        "new_attempt_nanos": estimated_upper_bound_nanos,
                        "max_cost_nanos": request_max_cost_nanos,
                    },
                )

            if (
                config.hard_budget_limit_nanos is not None
                and counters.settled_spend_nanos + pending_nanos + estimated_upper_bound_nanos
                > config.hard_budget_limit_nanos
            ):
                raise BudgetQuarantineRefusalError(
                    status_code=402,
                    category=RefusalCategory.BUDGET_EXCEEDED,
                    message=f"Scope '{scope_id}' hard budget exhausted with pending reservations retained.",
                    details={
                        "scope_id": scope_id,
                        "settled_spend_nanos": counters.settled_spend_nanos,
                        "pending_reserved_nanos": pending_nanos,
                        "new_attempt_nanos": estimated_upper_bound_nanos,
                        "hard_budget_limit_nanos": config.hard_budget_limit_nanos,
                    },
                )

            if open_logical_connection:
                counters.open_request_connections.add(request_id)
            counters.local_tokens_in_use += estimated_tokens
            counters.external_vendor_cost_estimate_total_nanos += estimated_upper_bound_nanos
            record_saas: Final[AttemptExecutionRecord] = AttemptExecutionRecord(
                attempt_id=attempt_id,
                request_id=request_id,
                scope_id=scope_id,
                attempt_index=attempt_index,
                edition=config.edition,
                pricing_version=config.pricing_version,
                logical_connection_open=open_logical_connection,
                slot_phase=AttemptSlotPhase.ACTIVE,
                liability_status=AttemptLiabilityStatus.RESERVED,
                reserved_upper_bound_nanos=estimated_upper_bound_nanos,
                settled_receivable_nanos=0,
                released_refund_nanos=0,
                external_vendor_cost_estimate_nanos=estimated_upper_bound_nanos,
                reserved_tokens=estimated_tokens,
                created_at_monotonic=now_mono,
            )
            self._attempts[attempt_id] = record_saas
            return record_saas

    def transition_on_disconnect_or_unknown(
        self,
        *,
        attempt_id: str,
        client_disconnected: bool = True,
        upstream_confirmed_ended: bool = False,
        monotonic_now: float | None = None,
    ) -> AttemptExecutionRecord:
        """Close logical connection cleanly without releasing unconfirmed slots or pending funds."""
        with self._lock:
            attempt: Final[AttemptExecutionRecord] = self.get_attempt(attempt_id)
            config: Final[ScopeCapacityAndBudgetConfig] = self.get_config(attempt.scope_id)
            counters: Final[_ScopeCounters] = self._counters[attempt.scope_id]

            if client_disconnected:
                counters.open_request_connections.discard(attempt.request_id)

            next_connection_open: Final[bool] = False if client_disconnected else attempt.logical_connection_open

            if upstream_confirmed_ended:
                updated_ended: Final[AttemptExecutionRecord] = attempt.model_copy(
                    update={"logical_connection_open": next_connection_open}
                )
                self._attempts[attempt_id] = updated_ended
                return updated_ended

            if attempt.liability_status in {
                AttemptLiabilityStatus.SETTLED,
                AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF,
            }:
                updated_terminal: Final[AttemptExecutionRecord] = attempt.model_copy(
                    update={"logical_connection_open": next_connection_open}
                )
                self._attempts[attempt_id] = updated_terminal
                return updated_terminal

            next_liability: Final[AttemptLiabilityStatus] = (
                AttemptLiabilityStatus.LICENSE_EXEMPT
                if attempt.liability_status == AttemptLiabilityStatus.LICENSE_EXEMPT
                else AttemptLiabilityStatus.PENDING_RECONCILIATION
            )
            now_mono: Final[float] = monotonic_now if monotonic_now is not None else time.monotonic()

            if attempt.slot_phase == AttemptSlotPhase.ACTIVE and config.migrate_to_quarantine_on_disconnect:
                active_slots, quarantine_slots, _ = self._live_metrics(attempt.scope_id)
                if quarantine_slots < config.max_quarantine_slots:
                    updated_quarantined: Final[AttemptExecutionRecord] = attempt.model_copy(
                        update={
                            "logical_connection_open": next_connection_open,
                            "slot_phase": AttemptSlotPhase.QUARANTINED,
                            "liability_status": next_liability,
                            "quarantined_at_monotonic": now_mono,
                        }
                    )
                    self._attempts[attempt_id] = updated_quarantined
                    new_quarantine_count: Final[int] = quarantine_slots + 1
                    if config.max_quarantine_slots > 0 and new_quarantine_count >= config.max_quarantine_slots:
                        _ = self._emit_alert(
                            scope_id=attempt.scope_id,
                            attempt_id=attempt_id,
                            reason_code="quarantine_capacity_exhausted",
                            active_slots=max(0, active_slots - 1),
                            quarantine_slots=new_quarantine_count,
                            max_quarantine_slots=config.max_quarantine_slots,
                            message=(
                                f"Quarantine pool reached capacity ({new_quarantine_count}/"
                                f"{config.max_quarantine_slots}) in scope '{attempt.scope_id}'."
                            ),
                        )
                    return updated_quarantined

                _ = self._emit_alert(
                    scope_id=attempt.scope_id,
                    attempt_id=attempt_id,
                    reason_code="quarantine_capacity_exhausted",
                    active_slots=active_slots,
                    quarantine_slots=quarantine_slots,
                    max_quarantine_slots=config.max_quarantine_slots,
                    message=f"Quarantine pool full in scope '{attempt.scope_id}'; retaining slot in active phase.",
                )

            updated_active: Final[AttemptExecutionRecord] = attempt.model_copy(
                update={
                    "logical_connection_open": next_connection_open,
                    "liability_status": next_liability,
                }
            )
            self._attempts[attempt_id] = updated_active
            return updated_active

    def evaluate_observation_timers(
        self,
        *,
        scope_id: str,
        monotonic_now: float,
    ) -> tuple[QuarantineAlertEvent, ...]:
        """Emit SLA diagnostic alerts without releasing quarantine slots or pending liabilities."""
        with self._lock:
            config: Final[ScopeCapacityAndBudgetConfig] = self.get_config(scope_id)
            active_slots, quarantine_slots, _ = self._live_metrics(scope_id)
            emitted: Final = list[QuarantineAlertEvent]()
            for record in self._scope_attempts(scope_id):
                elapsed_or_none = _elapsed_quarantine_seconds(record, monotonic_now)
                if (
                    elapsed_or_none is not None
                    and elapsed_or_none >= config.quarantine_observation_sla_seconds
                    and record.attempt_id not in self._sla_alerted_attempts
                ):
                    self._sla_alerted_attempts.add(record.attempt_id)
                    emitted.append(
                        self._emit_alert(
                            scope_id=scope_id,
                            attempt_id=record.attempt_id,
                            reason_code="quarantine_observation_sla_exceeded",
                            active_slots=active_slots,
                            quarantine_slots=quarantine_slots,
                            max_quarantine_slots=config.max_quarantine_slots,
                            message=(
                                f"Attempt '{record.attempt_id}' remained unconfirmed in quarantine for "
                                f"{elapsed_or_none:.1f}s; liability remains frozen pending reconciliation."
                            ),
                        )
                    )
            return tuple(emitted)

    def reconcile_attempt_settlement(
        self,
        request_id_or_reconcile_id: str,
        *,
        attempt_id: str,
        actual_cost_nanos: int,
        upstream_confirmed_ended: bool = True,
        monotonic_now: float | None = None,
    ) -> ReconciliationReceipt:
        """Idempotently settle confirmed upstream usage and release unused reservation difference."""
        if actual_cost_nanos < 0:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_actual_cost", "message": "Actual cost cannot be negative."}},
            )

        with self._lock:
            replay_key: Final[tuple[str, str]] = (attempt_id, request_id_or_reconcile_id)
            cached: Final[ReconciliationReceipt | None] = self._reconcile_receipts.get(replay_key)
            if cached is not None:
                return cached.model_copy(update={"idempotent_replay": True})

            attempt: Final[AttemptExecutionRecord] = self.get_attempt(attempt_id)
            if attempt.liability_status == AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": {
                            "code": "attempt_already_written_off",
                            "message": f"Attempt '{attempt_id}' was already closed by platform write-off.",
                        }
                    },
                )

            if attempt.liability_status == AttemptLiabilityStatus.SETTLED:
                return ReconciliationReceipt(
                    reconciliation_id=attempt.reconciliation_id or request_id_or_reconcile_id,
                    attempt_id=attempt_id,
                    scope_id=attempt.scope_id,
                    idempotent_replay=True,
                    settled_receivable_nanos=attempt.settled_receivable_nanos,
                    released_difference_nanos=attempt.released_refund_nanos,
                    platform_overage_absorbed_nanos=0,
                    external_vendor_actual_nanos=attempt.external_vendor_cost_estimate_nanos,
                    slot_phase=attempt.slot_phase,
                    liability_status=attempt.liability_status,
                )

            counters: Final[_ScopeCounters] = self._counters[attempt.scope_id]
            counters.open_request_connections.discard(attempt.request_id)
            next_slot_phase: Final[AttemptSlotPhase] = (
                AttemptSlotPhase.RELEASED if upstream_confirmed_ended else attempt.slot_phase
            )
            now_mono: Final[float] = monotonic_now if monotonic_now is not None else time.monotonic()

            if attempt.edition == DeploymentBillingEdition.ON_PREM_LICENSE:
                if upstream_confirmed_ended and attempt.slot_phase == AttemptSlotPhase.RELEASED:
                    return ReconciliationReceipt(
                        reconciliation_id=attempt.reconciliation_id or request_id_or_reconcile_id,
                        attempt_id=attempt_id,
                        scope_id=attempt.scope_id,
                        idempotent_replay=True,
                        settled_receivable_nanos=0,
                        released_difference_nanos=0,
                        platform_overage_absorbed_nanos=0,
                        external_vendor_actual_nanos=attempt.external_vendor_cost_estimate_nanos,
                        slot_phase=attempt.slot_phase,
                        liability_status=attempt.liability_status,
                    )
                estimate_delta: Final[int] = actual_cost_nanos - attempt.external_vendor_cost_estimate_nanos
                counters.external_vendor_cost_estimate_total_nanos += estimate_delta
                updated_on_prem: Final[AttemptExecutionRecord] = attempt.model_copy(
                    update={
                        "logical_connection_open": False,
                        "slot_phase": next_slot_phase,
                        "settled_receivable_nanos": 0,
                        "released_refund_nanos": 0,
                        "external_vendor_cost_estimate_nanos": actual_cost_nanos,
                        "settled_at_monotonic": now_mono if upstream_confirmed_ended else attempt.settled_at_monotonic,
                        "reconciliation_id": request_id_or_reconcile_id,
                    }
                )
                self._attempts[attempt_id] = updated_on_prem
                receipt_on_prem: Final[ReconciliationReceipt] = ReconciliationReceipt(
                    reconciliation_id=request_id_or_reconcile_id,
                    attempt_id=attempt_id,
                    scope_id=attempt.scope_id,
                    idempotent_replay=False,
                    settled_receivable_nanos=0,
                    released_difference_nanos=0,
                    platform_overage_absorbed_nanos=0,
                    external_vendor_actual_nanos=actual_cost_nanos,
                    slot_phase=next_slot_phase,
                    liability_status=AttemptLiabilityStatus.LICENSE_EXEMPT,
                )
                self._reconcile_receipts[replay_key] = receipt_on_prem
                return receipt_on_prem

            customer_settled: Final[int] = min(actual_cost_nanos, attempt.reserved_upper_bound_nanos)
            released_diff: Final[int] = max(0, attempt.reserved_upper_bound_nanos - actual_cost_nanos)
            overage_absorbed: Final[int] = max(0, actual_cost_nanos - attempt.reserved_upper_bound_nanos)

            counters.settled_spend_nanos += customer_settled
            counters.platform_usage_receivable_nanos += customer_settled
            counters.platform_refund_total_nanos += released_diff
            counters.platform_absorbed_write_off_total_nanos += overage_absorbed
            counters.external_vendor_cost_estimate_total_nanos += (
                actual_cost_nanos - attempt.external_vendor_cost_estimate_nanos
            )

            updated_saas: Final[AttemptExecutionRecord] = attempt.model_copy(
                update={
                    "logical_connection_open": False,
                    "slot_phase": next_slot_phase,
                    "liability_status": AttemptLiabilityStatus.SETTLED,
                    "settled_receivable_nanos": customer_settled,
                    "released_refund_nanos": released_diff,
                    "external_vendor_cost_estimate_nanos": actual_cost_nanos,
                    "settled_at_monotonic": now_mono,
                    "reconciliation_id": request_id_or_reconcile_id,
                }
            )
            self._attempts[attempt_id] = updated_saas
            receipt_saas: Final[ReconciliationReceipt] = ReconciliationReceipt(
                reconciliation_id=request_id_or_reconcile_id,
                attempt_id=attempt_id,
                scope_id=attempt.scope_id,
                idempotent_replay=False,
                settled_receivable_nanos=customer_settled,
                released_difference_nanos=released_diff,
                platform_overage_absorbed_nanos=overage_absorbed,
                external_vendor_actual_nanos=actual_cost_nanos,
                slot_phase=next_slot_phase,
                liability_status=AttemptLiabilityStatus.SETTLED,
            )
            self._reconcile_receipts[replay_key] = receipt_saas
            return receipt_saas

    def authorize_platform_write_off(
        self,
        *,
        adjustment_id: str,
        attempt_id: str,
        approver_id: str,
        authorization_ref: str,
        reason: str,
        customer_charged_nanos: int = 0,
    ) -> AccountingAdjustmentEntry:
        """Write an audited accounting adjustment before closing pending customer liability."""
        clean_approver: Final[str] = _require_non_empty_field(approver_id, "approver_id")
        clean_auth_ref: Final[str] = _require_non_empty_field(authorization_ref, "authorization_ref")
        clean_reason: Final[str] = _require_non_empty_field(reason, "reason")

        with self._lock:
            attempt: Final[AttemptExecutionRecord] = self.get_attempt(attempt_id)
            if attempt.write_off_adjustment_id == adjustment_id:
                existing: Final[AccountingAdjustmentEntry | None] = next(
                    (entry for entry in self._adjustments if entry.adjustment_id == adjustment_id),
                    None,
                )
                if existing is not None:
                    return existing

            if attempt.liability_status in {
                AttemptLiabilityStatus.SETTLED,
                AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF,
            }:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": {
                            "code": "attempt_already_closed",
                            "message": f"Attempt '{attempt_id}' is already closed.",
                        }
                    },
                )

            if customer_charged_nanos < 0 or customer_charged_nanos > attempt.reserved_upper_bound_nanos:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "code": "write_off_exceeds_committed_reservation",
                            "message": "Customer charge during write-off cannot exceed reserved upper bound.",
                        }
                    },
                )

            platform_absorbed: Final[int] = attempt.reserved_upper_bound_nanos - customer_charged_nanos
            entry: Final[AccountingAdjustmentEntry] = AccountingAdjustmentEntry(
                adjustment_id=adjustment_id,
                scope_id=attempt.scope_id,
                request_id=attempt.request_id,
                attempt_id=attempt.attempt_id,
                approver_id=clean_approver,
                authorization_ref=clean_auth_ref,
                reason=clean_reason,
                original_reserved_nanos=attempt.reserved_upper_bound_nanos,
                customer_charged_nanos=customer_charged_nanos,
                platform_absorbed_nanos=platform_absorbed,
                created_at_epoch=time.time(),
            )
            # Persist audit entry strictly prior to closing the pending customer liability.
            self._adjustments.append(entry)

            counters: Final[_ScopeCounters] = self._counters[attempt.scope_id]
            counters.open_request_connections.discard(attempt.request_id)
            counters.settled_spend_nanos += customer_charged_nanos
            counters.platform_usage_receivable_nanos += customer_charged_nanos
            counters.platform_absorbed_write_off_total_nanos += platform_absorbed
            self._attempts[attempt_id] = attempt.model_copy(
                update={
                    "logical_connection_open": False,
                    "slot_phase": AttemptSlotPhase.RELEASED,
                    "liability_status": AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF,
                    "settled_receivable_nanos": customer_charged_nanos,
                    "released_refund_nanos": platform_absorbed,
                    "settled_at_monotonic": time.monotonic(),
                    "write_off_adjustment_id": adjustment_id,
                }
            )
            return entry

    def list_alerts(self, scope_id: str | None = None) -> tuple[QuarantineAlertEvent, ...]:
        """List recorded quarantine saturation and SLA alerts."""
        with self._lock:
            if scope_id is None:
                return tuple(self._alerts)
            return tuple(item for item in self._alerts if item.scope_id == scope_id)

    def list_adjustments(self, scope_id: str | None = None) -> tuple[AccountingAdjustmentEntry, ...]:
        """List recorded platform write-off adjustment audit entries."""
        with self._lock:
            if scope_id is None:
                return tuple(self._adjustments)
            return tuple(item for item in self._adjustments if item.scope_id == scope_id)


_COORDINATOR_LOCK: Final[threading.RLock] = threading.RLock()
_COORDINATOR_HOLDER: Final = dict[str, BudgetQuarantineCoordinator]()


def get_budget_quarantine_coordinator() -> BudgetQuarantineCoordinator:
    """Return process-wide BudgetQuarantineCoordinator singleton."""
    with _COORDINATOR_LOCK:
        existing: Final[BudgetQuarantineCoordinator | None] = _COORDINATOR_HOLDER.get("default")
        if existing is not None:
            return existing
        created: Final[BudgetQuarantineCoordinator] = BudgetQuarantineCoordinator()
        _COORDINATOR_HOLDER["default"] = created
        return created


def set_budget_quarantine_coordinator(coordinator: BudgetQuarantineCoordinator) -> None:
    """Install a custom BudgetQuarantineCoordinator instance."""
    with _COORDINATOR_LOCK:
        _COORDINATOR_HOLDER["default"] = coordinator


def reset_budget_quarantine_coordinator() -> None:
    """Reset singleton state for isolated tests."""
    with _COORDINATOR_LOCK:
        _COORDINATOR_HOLDER.pop("default", None)
