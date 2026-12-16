"""Thread-safe four-layer cost attribution ledger, inspection guardrails, and settlement engine."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Final, NoReturn

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.spend_tracking.budget_quarantine.fixed_point import nanos_to_usd_str
from litellm.proxy.spend_tracking.budget_quarantine.ledger import (
    BudgetQuarantineCoordinator,
    get_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.budget_quarantine.models import (
    AttemptExecutionRecord,
    AttemptLiabilityStatus,
    DeploymentBillingEdition,
)
from litellm.proxy.spend_tracking.cost_attribution.metrics import compute_quality_and_refusal_metrics
from litellm.proxy.spend_tracking.cost_attribution.models import (
    AttemptAttributionRecord,
    AttemptRecordCreateRequest,
    AttemptSettlementReceipt,
    AttemptSettleRequest,
    AttemptTerminationKind,
    CostAttributionAnalyticsSummaryResponse,
    CredentialFundingSource,
    FourLayerLedgerTotals,
    GenerationOutcomeStatus,
    GenerationOutcomeUpdateRequest,
    InternalInspectionCostRecord,
    InternalInspectionRecordRequest,
    LocalObservabilityReceipt,
    LogicalGenerationCreateRequest,
    LogicalGenerationRecord,
    ModelProviderAttributionSlice,
    PlatformInspectionBudgetConfig,
    PlatformInspectionBudgetState,
    PreAdmissionRejectionCreateRequest,
    PreAdmissionRejectionRecord,
    QualityAndRefusalMetrics,
    SettlementAccountingStatus,
)
from litellm.proxy.spend_tracking.cost_attribution.zero_completion import (
    ZeroCompletionDecision,
    evaluate_zero_completion_settlement,
)

_SENSITIVE_METADATA_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(prompt|completion|messages|input|output|content|body|secret|token|api[-_]?key|password|passwd"
    r"|authorization|auth[-_]?header|bearer|cookie|set[-_]?cookie|private[-_]?key|client[-_]?secret"
    r"|access[-_]?key|session[-_]?key|credential)",
    re.IGNORECASE,
)
_REDACTED_VALUE: Final[str] = "***REDACTED***"
_PROVISIONAL_FALLBACK_ESTIMATE_NANOS: Final[int] = 1
_DEFAULT_MAX_RETAINED_RECORDS: Final[int] = 10_000

_OBJECT_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_OBJECT_TUPLE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_STR_KEYED_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _looks_like_bearer_or_basic_secret(value: object) -> bool:
    if not isinstance(value, str):
        return False
    lowered: Final[str] = value.strip().lower()
    return lowered.startswith(("bearer ", "basic "))


def _sanitize_metadata_value(value: object) -> object:
    if isinstance(value, Mapping):
        try:
            validated_map: Final[Mapping[object, object]] = _OBJECT_MAPPING_ADAPTER.validate_python(value)
        except ValidationError:
            return {}
        return {
            str(key): (
                _REDACTED_VALUE
                if _SENSITIVE_METADATA_PATTERN.search(str(key)) or _looks_like_bearer_or_basic_secret(item)
                else _sanitize_metadata_value(item)
            )
            for key, item in validated_map.items()
        }
    if isinstance(value, (list, tuple)):
        try:
            validated_items: Final[tuple[object, ...]] = _OBJECT_TUPLE_ADAPTER.validate_python(value)
        except ValidationError:
            return ()
        return tuple(
            _REDACTED_VALUE if _looks_like_bearer_or_basic_secret(item) else _sanitize_metadata_value(item)
            for item in validated_items
        )
    return _REDACTED_VALUE if _looks_like_bearer_or_basic_secret(value) else value


def sanitize_attribution_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    """Redact body payload and credential entries before persisting observability metadata."""
    sanitized: Final[object] = _sanitize_metadata_value(metadata)
    if isinstance(sanitized, Mapping):
        try:
            return _STR_KEYED_MAPPING_ADAPTER.validate_python(sanitized)
        except ValidationError:
            return {}
    return {}


def _format_customer_cost_display(*, confirmed_nanos: int, provisional_nanos: int) -> str:
    if provisional_nanos > 0 and confirmed_nanos > 0:
        return f"confirmed:{nanos_to_usd_str(confirmed_nanos)}+provisional:{nanos_to_usd_str(provisional_nanos)}"
    if provisional_nanos > 0:
        return f"provisional:{nanos_to_usd_str(provisional_nanos)}"
    return nanos_to_usd_str(confirmed_nanos)


def _settlement_source_for_generation(
    *,
    generation: LogicalGenerationRecord,
    attempts: Sequence[AttemptAttributionRecord],
) -> str:
    if generation.cache_hit:
        return "response_cache"
    if not attempts:
        return "none"
    statuses: Final[frozenset[SettlementAccountingStatus]] = frozenset(a.accounting_status for a in attempts)
    if SettlementAccountingStatus.PENDING_RECONCILIATION in statuses:
        return "pending_reconciliation"
    sources: Final[frozenset[CredentialFundingSource]] = frozenset(a.credential_source for a in attempts)
    if sources == frozenset({CredentialFundingSource.CUSTOMER_BYOK}):
        return "customer_byok"
    if sources == frozenset({CredentialFundingSource.ON_PREM_CUSTOMER}):
        return "on_prem_license"
    return "mixed" if len(sources) > 1 else "platform_managed"


def _compute_generation_aggregates(
    attempts: Sequence[AttemptAttributionRecord],
) -> tuple[int | None, int, int, int]:
    """Return (confirmed_payable_or_none, provisional_pending, platform_waived, byok_estimate)."""
    provisional_sum: Final[int] = sum(a.provisional_pending_estimate_nanos for a in attempts)
    has_pending: Final[bool] = any(
        a.accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION for a in attempts
    )
    confirmed_sum: Final[int] = sum(a.confirmed_customer_total_payable_nanos or 0 for a in attempts)
    waived_sum: Final[int] = sum(a.platform_zero_completion_absorbed_nanos for a in attempts)
    byok_sum: Final[int] = sum(a.byok_external_vendor_estimate_nanos for a in attempts)
    return (None if has_pending else confirmed_sum, provisional_sum, waived_sum, byok_sum)


def _group_attempts_by_slice(
    attempts: Sequence[AttemptAttributionRecord],
) -> tuple[ModelProviderAttributionSlice, ...]:
    keys: Final[tuple[tuple[str, str, str, CredentialFundingSource], ...]] = tuple(
        dict.fromkeys((a.actual_model, a.actual_provider, a.pricing_version, a.credential_source) for a in attempts)
    )
    return tuple(_build_single_slice(key, attempts) for key in sorted(keys))


def _build_single_slice(
    slice_key: tuple[str, str, str, CredentialFundingSource],
    attempts: Sequence[AttemptAttributionRecord],
) -> ModelProviderAttributionSlice:
    actual_model, actual_provider, pricing_version, cred_source = slice_key
    matching: Final[tuple[AttemptAttributionRecord, ...]] = tuple(
        a for a in attempts if (a.actual_model, a.actual_provider, a.pricing_version, a.credential_source) == slice_key
    )
    return ModelProviderAttributionSlice(
        actual_model=actual_model,
        actual_provider=actual_provider,
        pricing_version=pricing_version,
        credential_source=cred_source,
        attempt_count=len(matching),
        prompt_tokens=sum(a.prompt_tokens for a in matching),
        completion_tokens=sum(a.completion_tokens for a in matching),
        reasoning_tokens=sum(a.reasoning_tokens for a in matching),
        cached_prompt_tokens=sum(a.cached_prompt_tokens for a in matching),
        confirmed_customer_payable_nanos=sum(a.confirmed_customer_total_payable_nanos or 0 for a in matching),
        provisional_pending_estimate_nanos=sum(a.provisional_pending_estimate_nanos for a in matching),
        pending_attempt_count=sum(
            1 for a in matching if a.accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION
        ),
        platform_zero_completion_absorbed_nanos=sum(a.platform_zero_completion_absorbed_nanos for a in matching),
        zero_completion_waived_attempt_count=sum(1 for a in matching if a.zero_completion_waived),
        byok_external_vendor_estimate_nanos=sum(a.byok_external_vendor_estimate_nanos for a in matching),
    )


def _cap_payable_to_reservation(
    *,
    model_payable: int,
    aux_payable: int,
    reserved_upper_bound_nanos: int,
) -> tuple[int, int, int]:
    uncapped_total: Final[int] = model_payable + aux_payable
    if reserved_upper_bound_nanos <= 0 or uncapped_total <= reserved_upper_bound_nanos:
        return (model_payable, aux_payable, uncapped_total)
    capped_aux: Final[int] = min(aux_payable, reserved_upper_bound_nanos)
    capped_model: Final[int] = reserved_upper_bound_nanos - capped_aux
    return (capped_model, capped_aux, reserved_upper_bound_nanos)


def _raise_attribution_http_error(status_code: int, code: str, message: str) -> NoReturn:
    raise HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "code": code,
                "message": message,
                "type": "cost_attribution_error",
            }
        },
    )


class CostAttributionCoordinator:
    """Tracks logical generations, upstream attempts, internal dual-check costs, and zero-output waivers."""

    def __init__(
        self,
        quarantine_coordinator: BudgetQuarantineCoordinator | None = None,
        *,
        max_retained_generations: int = _DEFAULT_MAX_RETAINED_RECORDS,
        max_retained_rejections: int = _DEFAULT_MAX_RETAINED_RECORDS,
        max_retained_orphan_inspections: int = _DEFAULT_MAX_RETAINED_RECORDS,
    ) -> None:
        self._quarantine_coordinator: Final[BudgetQuarantineCoordinator] = (
            quarantine_coordinator if quarantine_coordinator is not None else get_budget_quarantine_coordinator()
        )
        self._max_retained_generations: Final[int] = max(1, max_retained_generations)
        self._max_retained_rejections: Final[int] = max(1, max_retained_rejections)
        self._max_retained_orphan_inspections: Final[int] = max(1, max_retained_orphan_inspections)
        self._lock: Final[threading.RLock] = threading.RLock()
        self._inspection_budgets: Final = dict[str, PlatformInspectionBudgetConfig]()
        self._inspection_consumed_nanos: Final = dict[str, int]()
        self._inspection_executed_calls: Final = dict[str, int]()
        self._pre_admission_rejections: Final = dict[str, PreAdmissionRejectionRecord]()
        self._inspections: Final = dict[str, InternalInspectionCostRecord]()
        self._generations: Final = dict[str, LogicalGenerationRecord]()
        self._attempts: Final = dict[str, AttemptAttributionRecord]()
        self._generation_attempt_ids: Final = dict[str, tuple[str, ...]]()
        self._settlement_receipts: Final = dict[tuple[str, str], AttemptSettlementReceipt]()

    @property
    def quarantine_coordinator(self) -> BudgetQuarantineCoordinator:
        """Return the paired BudgetQuarantineCoordinator instance."""
        return self._quarantine_coordinator

    def is_scope_configured(self, scope_id: str) -> bool:
        """Return True when scope_id has an inspection budget or quarantine scope config."""
        with self._lock:
            return scope_id in self._inspection_budgets or self._quarantine_coordinator.has_scope(scope_id)

    def has_generation(self, generation_id: str) -> bool:
        """Return True when generation_id exists in the attribution ledger."""
        with self._lock:
            return generation_id in self._generations

    def get_generation_scope_id(self, generation_id: str) -> str | None:
        """Return scope_id owning generation_id, or None when absent."""
        with self._lock:
            gen: Final[LogicalGenerationRecord | None] = self._generations.get(generation_id)
            return gen.scope_id if gen is not None else None

    def get_attempt_scope_id(self, attempt_id: str) -> str | None:
        """Return scope_id owning attempt_id, or None when absent."""
        with self._lock:
            att: Final[AttemptAttributionRecord | None] = self._attempts.get(attempt_id)
            return att.scope_id if att is not None else None

    def next_attempt_index(self, generation_id: str) -> int:
        """Return the 1-based next attempt index for generation_id."""
        with self._lock:
            return len(self._generation_attempt_ids.get(generation_id, ())) + 1

    def _is_generation_evictable_locked(self, generation_id: str) -> bool:
        gen: Final[LogicalGenerationRecord | None] = self._generations.get(generation_id)
        if gen is None or gen.outcome_status == GenerationOutcomeStatus.IN_FLIGHT_PENDING:
            return False
        attempt_ids: Final[tuple[str, ...]] = self._generation_attempt_ids.get(generation_id, ())
        return all(
            self._attempts[aid].accounting_status != SettlementAccountingStatus.PENDING_RECONCILIATION
            for aid in attempt_ids
            if aid in self._attempts
        )

    def _evict_settled_generations_if_needed_locked(self) -> None:
        while len(self._generations) > self._max_retained_generations:
            evict_id: str | None = None
            for candidate_id in self._generations:
                if self._is_generation_evictable_locked(candidate_id):
                    evict_id = candidate_id
                    break
            if evict_id is None:
                break
            _ = self._generations.pop(evict_id, None)
            attempt_ids = self._generation_attempt_ids.pop(evict_id, ())
            for aid in attempt_ids:
                _ = self._attempts.pop(aid, None)
            stale_receipt_keys = tuple(key for key in self._settlement_receipts if key[0] in attempt_ids)
            for key in stale_receipt_keys:
                _ = self._settlement_receipts.pop(key, None)
            stale_inspections = tuple(
                insp_id for insp_id, rec in self._inspections.items() if rec.generation_id == evict_id
            )
            for insp_id in stale_inspections:
                _ = self._inspections.pop(insp_id, None)

    def _evict_rejections_if_needed_locked(self) -> None:
        while len(self._pre_admission_rejections) > self._max_retained_rejections:
            oldest_key = next(iter(self._pre_admission_rejections))
            _ = self._pre_admission_rejections.pop(oldest_key, None)

    def _evict_orphan_inspections_if_needed_locked(self) -> None:
        orphan_ids: Final[tuple[str, ...]] = tuple(
            insp_id for insp_id, rec in self._inspections.items() if rec.generation_id is None
        )
        excess: Final[int] = len(orphan_ids) - self._max_retained_orphan_inspections
        if excess <= 0:
            return
        for insp_id in orphan_ids[:excess]:
            _ = self._inspections.pop(insp_id, None)

    def _resolve_and_validate_scope_edition_locked(
        self,
        *,
        scope_id: str,
        requested_edition: DeploymentBillingEdition,
        explicit: bool,
    ) -> DeploymentBillingEdition:
        q_edition: Final[DeploymentBillingEdition | None] = (
            self._quarantine_coordinator.get_config(scope_id).edition
            if self._quarantine_coordinator.has_scope(scope_id)
            else None
        )
        budget_cfg: Final[PlatformInspectionBudgetConfig | None] = self._inspection_budgets.get(scope_id)
        budget_edition: Final[DeploymentBillingEdition | None] = budget_cfg.edition if budget_cfg is not None else None
        configured: Final[DeploymentBillingEdition | None] = q_edition if q_edition is not None else budget_edition
        if configured is not None:
            if explicit and requested_edition != configured:
                _raise_attribution_http_error(
                    409,
                    "edition_mismatch_with_configured_scope",
                    f"Scope '{scope_id}' is configured as '{configured.value}', not '{requested_edition.value}'.",
                )
            return configured
        return requested_edition

    def configure_inspection_budget(
        self,
        config: PlatformInspectionBudgetConfig,
    ) -> PlatformInspectionBudgetState:
        """Configure platform internal classifier call and cost ceilings for scope_id."""
        with self._lock:
            resolved_edition: Final[DeploymentBillingEdition] = self._resolve_and_validate_scope_edition_locked(
                scope_id=config.scope_id,
                requested_edition=config.edition,
                explicit="edition" in config.model_fields_set,
            )
            effective_cfg: Final[PlatformInspectionBudgetConfig] = (
                config
                if config.edition == resolved_edition
                else config.model_copy(update={"edition": resolved_edition})
            )
            self._inspection_budgets[effective_cfg.scope_id] = effective_cfg
            consumed: Final[int] = self._inspection_consumed_nanos.get(effective_cfg.scope_id, 0)
            calls: Final[int] = self._inspection_executed_calls.get(effective_cfg.scope_id, 0)
            return PlatformInspectionBudgetState(
                config=effective_cfg,
                consumed_budget_nanos=consumed,
                executed_calls=calls,
            )

    def get_inspection_budget_state(self, scope_id: str) -> PlatformInspectionBudgetState | None:
        """Return current platform inspection budget configuration and consumed totals if present."""
        with self._lock:
            config: Final[PlatformInspectionBudgetConfig | None] = self._inspection_budgets.get(scope_id)
            if config is None:
                return None
            return PlatformInspectionBudgetState(
                config=config,
                consumed_budget_nanos=self._inspection_consumed_nanos.get(scope_id, 0),
                executed_calls=self._inspection_executed_calls.get(scope_id, 0),
            )

    def record_pre_admission_rejection(
        self,
        request: PreAdmissionRejectionCreateRequest,
    ) -> PreAdmissionRejectionRecord:
        """Record an auth, governance, or budget refusal prior to admitting logical generation N."""
        with self._lock:
            existing: Final[PreAdmissionRejectionRecord | None] = self._pre_admission_rejections.get(
                request.rejection_id
            )
            if existing is not None:
                if (existing.scope_id, existing.correlation_id, existing.reason_code, existing.stage) != (
                    request.scope_id,
                    request.correlation_id,
                    request.reason_code,
                    request.stage,
                ):
                    _raise_attribution_http_error(
                        409,
                        "rejection_id_conflict",
                        f"Rejection '{request.rejection_id}' already exists with different attributes.",
                    )
                return existing
            record: Final[PreAdmissionRejectionRecord] = PreAdmissionRejectionRecord(
                rejection_id=request.rejection_id,
                scope_id=request.scope_id,
                correlation_id=request.correlation_id,
                reason_code=request.reason_code,
                stage=request.stage,
                timestamp_epoch=request.timestamp_epoch if request.timestamp_epoch is not None else time.time(),
            )
            self._pre_admission_rejections[record.rejection_id] = record
            self._evict_rejections_if_needed_locked()
            return record

    def _resolve_inspection_generation_id_locked(
        self,
        *,
        requested_generation_id: str | None,
        scope_id: str,
        correlation_id: str,
    ) -> str | None:
        if requested_generation_id is not None:
            return requested_generation_id
        for candidate in self._generations.values():
            if candidate.scope_id == scope_id and candidate.correlation_id == correlation_id:
                return candidate.generation_id
        return None

    @staticmethod
    def _normalize_generation_outcome(
        *,
        existing: LogicalGenerationRecord,
        requested_outcome: GenerationOutcomeStatus,
        effective_schema_validated: bool | None,
        requested_schema_validated: bool | None,
    ) -> GenerationOutcomeStatus:
        if existing.cache_hit and requested_outcome == GenerationOutcomeStatus.COMPLETED_VALID:
            return GenerationOutcomeStatus.COMPLETED_CACHE_HIT
        prior_invalid_held: Final[bool] = (
            existing.outcome_status == GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID
            and requested_schema_validated is not True
        )
        schema_failed: Final[bool] = effective_schema_validated is False or prior_invalid_held
        if (
            existing.strict_schema_requested
            and requested_outcome == GenerationOutcomeStatus.COMPLETED_VALID
            and schema_failed
        ):
            return GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID
        return requested_outcome

    @staticmethod
    def _is_finite_optional_timestamp(value: float | None) -> bool:
        return value is None or math.isfinite(value)

    def execute_or_record_internal_inspection(
        self,
        request: InternalInspectionRecordRequest,
    ) -> InternalInspectionCostRecord:
        """Verify platform internal classifier capacity and record Layer-3 inspection execution."""
        now_epoch: Final[float] = request.timestamp_epoch if request.timestamp_epoch is not None else time.time()
        with self._lock:
            existing: Final[InternalInspectionCostRecord | None] = self._inspections.get(request.inspection_id)
            if existing is not None:
                matches_payload: Final[bool] = (
                    existing.scope_id,
                    existing.correlation_id,
                    existing.stage,
                    existing.classifier_model,
                    existing.tokens_used,
                    existing.platform_cost_nanos,
                    existing.succeeded,
                    existing.failure_reason,
                ) == (
                    request.scope_id,
                    request.correlation_id,
                    request.stage,
                    request.classifier_model,
                    request.tokens_used,
                    request.platform_cost_nanos,
                    request.succeeded,
                    request.failure_reason,
                ) and request.generation_id in (None, existing.generation_id)
                if not matches_payload:
                    _raise_attribution_http_error(
                        409,
                        "inspection_id_conflict",
                        f"Inspection '{request.inspection_id}' already exists with different payload.",
                    )
                if not existing.succeeded:
                    _raise_attribution_http_error(
                        503,
                        "internal_inspection_failed",
                        existing.failure_reason or "Internal dual-check inspection failed closed.",
                    )
                return existing

            if request.generation_id is not None:
                linked_gen: Final[LogicalGenerationRecord | None] = self._generations.get(request.generation_id)
                if linked_gen is not None and linked_gen.scope_id != request.scope_id:
                    _raise_attribution_http_error(
                        409,
                        "inspection_scope_mismatch",
                        f"Generation '{request.generation_id}' belongs to scope '{linked_gen.scope_id}'.",
                    )

            effective_gen_id: Final[str | None] = self._resolve_inspection_generation_id_locked(
                requested_generation_id=request.generation_id,
                scope_id=request.scope_id,
                correlation_id=request.correlation_id,
            )

            budget_cfg: Final[PlatformInspectionBudgetConfig | None] = self._inspection_budgets.get(request.scope_id)
            current_calls: Final[int] = self._inspection_executed_calls.get(request.scope_id, 0)
            current_nanos: Final[int] = self._inspection_consumed_nanos.get(request.scope_id, 0)
            if budget_cfg is not None:
                if budget_cfg.max_inspection_calls is not None and current_calls + 1 > budget_cfg.max_inspection_calls:
                    _raise_attribution_http_error(
                        429,
                        "platform_inspection_capacity_exhausted",
                        "Platform internal inspection capacity ceiling reached; blocking request before cache/model.",
                    )
                if (
                    budget_cfg.max_inspection_budget_nanos is not None
                    and current_nanos + request.platform_cost_nanos > budget_cfg.max_inspection_budget_nanos
                ):
                    _raise_attribution_http_error(
                        429,
                        "platform_inspection_budget_exhausted",
                        "Platform internal inspection budget ceiling reached; blocking request before cache/model.",
                    )

            record: Final[InternalInspectionCostRecord] = InternalInspectionCostRecord(
                inspection_id=request.inspection_id,
                scope_id=request.scope_id,
                correlation_id=request.correlation_id,
                generation_id=effective_gen_id,
                stage=request.stage,
                classifier_model=request.classifier_model,
                tokens_used=request.tokens_used,
                platform_cost_nanos=request.platform_cost_nanos,
                succeeded=request.succeeded,
                failure_reason=request.failure_reason,
                timestamp_epoch=now_epoch,
            )
            self._inspections[record.inspection_id] = record
            self._inspection_executed_calls[request.scope_id] = current_calls + 1
            self._inspection_consumed_nanos[request.scope_id] = current_nanos + request.platform_cost_nanos
            self._evict_orphan_inspections_if_needed_locked()

        if not request.succeeded:
            _raise_attribution_http_error(
                503,
                "internal_inspection_failed",
                request.failure_reason or "Internal dual-check inspection failed closed.",
            )
        return record

    def _link_inspections_for_correlation(
        self,
        *,
        scope_id: str,
        correlation_id: str,
        generation_id: str,
    ) -> None:
        to_update: Final[tuple[tuple[str, InternalInspectionCostRecord], ...]] = tuple(
            (key, rec.model_copy(update={"generation_id": generation_id}))
            for key, rec in self._inspections.items()
            if rec.scope_id == scope_id and rec.correlation_id == correlation_id and rec.generation_id is None
        )
        for key, updated in to_update:
            self._inspections[key] = updated

    def create_logical_generation(
        self,
        request: LogicalGenerationCreateRequest,
    ) -> LogicalGenerationRecord:
        """Register one admitted logical generation and correlate any prior internal inspection records."""
        now_epoch: Final[float] = request.created_at_epoch if request.created_at_epoch is not None else time.time()
        effective_outcome: Final[GenerationOutcomeStatus] = (
            GenerationOutcomeStatus.COMPLETED_CACHE_HIT
            if request.cache_hit and request.outcome_status == GenerationOutcomeStatus.IN_FLIGHT_PENDING
            else request.outcome_status
        )
        normalized_outcome: Final[GenerationOutcomeStatus] = (
            GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID
            if request.strict_schema_requested
            and request.schema_validated is False
            and effective_outcome == GenerationOutcomeStatus.COMPLETED_VALID
            else effective_outcome
        )
        with self._lock:
            resolved_edition: Final[DeploymentBillingEdition] = self._resolve_and_validate_scope_edition_locked(
                scope_id=request.scope_id,
                requested_edition=request.edition,
                explicit="edition" in request.model_fields_set,
            )
            existing: Final[LogicalGenerationRecord | None] = self._generations.get(request.generation_id)
            if existing is not None:
                matches_existing: Final[bool] = (
                    existing.scope_id,
                    existing.correlation_id,
                    existing.edition,
                    existing.requested_model,
                    existing.strict_schema_requested,
                    existing.cache_hit,
                ) == (
                    request.scope_id,
                    request.correlation_id,
                    resolved_edition,
                    request.requested_model,
                    request.strict_schema_requested,
                    request.cache_hit,
                )
                if not matches_existing:
                    _raise_attribution_http_error(
                        409,
                        "generation_id_conflict",
                        f"Logical generation '{request.generation_id}' already exists with different attributes.",
                    )
                return existing

            record: Final[LogicalGenerationRecord] = LogicalGenerationRecord(
                generation_id=request.generation_id,
                correlation_id=request.correlation_id,
                scope_id=request.scope_id,
                edition=resolved_edition,
                requested_model=request.requested_model,
                strict_schema_requested=request.strict_schema_requested,
                cache_hit=request.cache_hit,
                schema_validated=request.schema_validated,
                outcome_status=normalized_outcome,
                redacted_metadata=sanitize_attribution_metadata(request.metadata),
                created_at_epoch=now_epoch,
                updated_at_epoch=now_epoch,
            )
            self._generations[record.generation_id] = record
            self._generation_attempt_ids[record.generation_id] = ()
            self._link_inspections_for_correlation(
                scope_id=record.scope_id,
                correlation_id=record.correlation_id,
                generation_id=record.generation_id,
            )
            self._evict_settled_generations_if_needed_locked()
            return record

    def update_generation_outcome(
        self,
        generation_id: str,
        request: GenerationOutcomeUpdateRequest,
    ) -> LogicalGenerationRecord:
        """Update terminal outcome and schema validation verdict for a logical generation."""
        now_epoch: Final[float] = request.updated_at_epoch if request.updated_at_epoch is not None else time.time()
        with self._lock:
            existing: Final[LogicalGenerationRecord | None] = self._generations.get(generation_id)
            if existing is None:
                _raise_attribution_http_error(
                    404,
                    "generation_not_found",
                    f"Logical generation '{generation_id}' does not exist.",
                )
            effective_schema_validated: Final[bool | None] = (
                request.schema_validated if request.schema_validated is not None else existing.schema_validated
            )
            normalized_outcome: Final[GenerationOutcomeStatus] = self._normalize_generation_outcome(
                existing=existing,
                requested_outcome=request.outcome_status,
                effective_schema_validated=effective_schema_validated,
                requested_schema_validated=request.schema_validated,
            )

            next_cache_hit: Final[bool] = existing.cache_hit or (
                normalized_outcome == GenerationOutcomeStatus.COMPLETED_CACHE_HIT
                and not self._generation_attempt_ids.get(generation_id)
            )
            updated: Final[LogicalGenerationRecord] = existing.model_copy(
                update={
                    "cache_hit": next_cache_hit,
                    "outcome_status": normalized_outcome,
                    "schema_validated": effective_schema_validated,
                    "updated_at_epoch": now_epoch,
                }
            )
            self._generations[generation_id] = updated
            self._evict_settled_generations_if_needed_locked()
            return updated

    def _validate_quarantine_attempt_locked(
        self,
        *,
        quarantine_attempt_id: str | None,
        expected_scope_id: str,
    ) -> AttemptExecutionRecord | None:
        if quarantine_attempt_id is None:
            return None
        if not self._quarantine_coordinator.has_attempt(quarantine_attempt_id):
            _raise_attribution_http_error(
                404,
                "quarantine_attempt_not_found",
                f"Quarantine attempt '{quarantine_attempt_id}' does not exist.",
            )
        q_rec: Final[AttemptExecutionRecord] = self._quarantine_coordinator.get_attempt(quarantine_attempt_id)
        if q_rec.scope_id != expected_scope_id:
            _raise_attribution_http_error(
                409,
                "quarantine_scope_mismatch",
                f"Quarantine attempt '{quarantine_attempt_id}' belongs to scope '{q_rec.scope_id}', "
                f"not '{expected_scope_id}'.",
            )
        return q_rec

    def _sync_quarantine_for_pending_attempt(self, q_rec: AttemptExecutionRecord | None) -> None:
        if q_rec is None:
            return
        if q_rec.liability_status == AttemptLiabilityStatus.RESERVED:
            _ = self._quarantine_coordinator.transition_on_disconnect_or_unknown(
                attempt_id=q_rec.attempt_id,
                client_disconnected=False,
                upstream_confirmed_ended=False,
            )

    def _reconcile_quarantine_for_settled_attempt(
        self,
        *,
        q_rec: AttemptExecutionRecord | None,
        settlement_event_id: str,
        customer_total_payable_nanos: int,
    ) -> int:
        if q_rec is None:
            return 0
        q_receipt: Final = self._quarantine_coordinator.reconcile_attempt_settlement(
            settlement_event_id,
            attempt_id=q_rec.attempt_id,
            actual_cost_nanos=customer_total_payable_nanos,
            upstream_confirmed_ended=True,
        )
        return q_receipt.released_difference_nanos

    @staticmethod
    def _matches_existing_attempt_request(
        existing: AttemptAttributionRecord,
        request: AttemptRecordCreateRequest,
        *,
        is_unconfirmed: bool,
    ) -> bool:
        identity_matches: Final[bool] = (
            existing.generation_id,
            existing.quarantine_attempt_id,
            existing.actual_model,
            existing.actual_provider,
            existing.pricing_version,
            existing.credential_source,
        ) == (
            request.generation_id,
            request.quarantine_attempt_id,
            request.actual_model,
            request.actual_provider,
            request.pricing_version,
            request.credential_source,
        )
        if not identity_matches:
            return False
        if is_unconfirmed:
            return True
        if not existing.usage_confirmed:
            return False
        return (
            existing.prompt_tokens,
            existing.completion_tokens,
            existing.reasoning_tokens,
            existing.cached_prompt_tokens,
            existing.has_usable_tool_call,
            existing.has_usable_media_output,
            existing.is_refusal,
            existing.termination_kind,
            existing.input_model_cost_nanos,
            existing.output_model_cost_nanos,
            existing.auxiliary_service_cost_nanos,
        ) == (
            request.prompt_tokens,
            request.completion_tokens,
            request.reasoning_tokens,
            request.cached_prompt_tokens,
            request.has_usable_tool_call,
            request.has_usable_media_output,
            request.is_refusal,
            request.termination_kind,
            request.input_model_cost_nanos,
            request.output_model_cost_nanos,
            request.auxiliary_service_cost_nanos,
        )

    def record_attempt(self, request: AttemptRecordCreateRequest) -> AttemptAttributionRecord:
        """Register an upstream business attempt under generation_id, either pending or immediately settled."""
        now_epoch: Final[float] = request.created_at_epoch if request.created_at_epoch is not None else time.time()
        is_unconfirmed: Final[bool] = (
            (not request.usage_confirmed)
            or request.input_model_cost_nanos is None
            or request.output_model_cost_nanos is None
            or request.termination_kind == AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT
        )
        with self._lock:
            existing: Final[AttemptAttributionRecord | None] = self._attempts.get(request.attempt_id)
            if existing is not None:
                if not self._matches_existing_attempt_request(existing, request, is_unconfirmed=is_unconfirmed):
                    _raise_attribution_http_error(
                        409,
                        "attempt_id_conflict",
                        f"Attempt '{request.attempt_id}' already exists with different attributes.",
                    )
                return existing

            generation: Final[LogicalGenerationRecord | None] = self._generations.get(request.generation_id)
            if generation is None:
                _raise_attribution_http_error(
                    404,
                    "generation_not_found",
                    f"Logical generation '{request.generation_id}' does not exist.",
                )
            if generation.cache_hit:
                _raise_attribution_http_error(
                    409,
                    "cache_hit_generation_forbids_upstream_attempts",
                    "Response cache hit generations cannot record upstream business attempts.",
                )

            q_rec: Final[AttemptExecutionRecord | None] = self._validate_quarantine_attempt_locked(
                quarantine_attempt_id=request.quarantine_attempt_id,
                expected_scope_id=generation.scope_id,
            )
            effective_reserved_nanos: Final[int] = (
                request.reserved_upper_bound_nanos
                if request.reserved_upper_bound_nanos > 0
                else (q_rec.reserved_upper_bound_nanos if q_rec is not None else 0)
            )

            attempt_ids: Final[tuple[str, ...]] = self._generation_attempt_ids[generation.generation_id]
            attempt_index: Final[int] = len(attempt_ids) + 1

            if is_unconfirmed:
                known_component: Final[int] = (
                    (request.input_model_cost_nanos or 0)
                    + (request.output_model_cost_nanos or 0)
                    + request.auxiliary_service_cost_nanos
                )
                is_on_prem: Final[bool] = (
                    generation.edition == DeploymentBillingEdition.ON_PREM_LICENSE
                    or request.credential_source == CredentialFundingSource.ON_PREM_CUSTOMER
                )
                provisional_nanos: Final[int] = (
                    0
                    if is_on_prem
                    else max(
                        effective_reserved_nanos,
                        known_component,
                        _PROVISIONAL_FALLBACK_ESTIMATE_NANOS,
                    )
                )
                display_str: Final[str] = "0" if is_on_prem else f"provisional:{nanos_to_usd_str(provisional_nanos)}"
                self._sync_quarantine_for_pending_attempt(q_rec)
                pending_record: Final[AttemptAttributionRecord] = AttemptAttributionRecord(
                    attempt_id=request.attempt_id,
                    generation_id=generation.generation_id,
                    attempt_index=attempt_index,
                    scope_id=generation.scope_id,
                    edition=generation.edition,
                    quarantine_attempt_id=request.quarantine_attempt_id,
                    actual_model=request.actual_model,
                    actual_provider=request.actual_provider,
                    pricing_version=request.pricing_version,
                    credential_source=request.credential_source,
                    reserved_upper_bound_nanos=effective_reserved_nanos,
                    usage_confirmed=False,
                    prompt_tokens=request.prompt_tokens,
                    completion_tokens=request.completion_tokens,
                    reasoning_tokens=request.reasoning_tokens,
                    cached_prompt_tokens=request.cached_prompt_tokens,
                    has_usable_tool_call=request.has_usable_tool_call,
                    has_usable_media_output=request.has_usable_media_output,
                    is_refusal=request.is_refusal,
                    termination_kind=request.termination_kind,
                    input_model_cost_nanos=request.input_model_cost_nanos,
                    output_model_cost_nanos=request.output_model_cost_nanos,
                    auxiliary_service_cost_nanos=request.auxiliary_service_cost_nanos,
                    accounting_status=SettlementAccountingStatus.PENDING_RECONCILIATION,
                    zero_completion_waived=False,
                    zero_completion_reason="pending_upstream_reconciliation",
                    confirmed_customer_model_payable_nanos=None,
                    confirmed_customer_auxiliary_payable_nanos=None,
                    confirmed_customer_total_payable_nanos=None,
                    provisional_pending_estimate_nanos=provisional_nanos,
                    platform_zero_completion_absorbed_nanos=0,
                    byok_external_vendor_estimate_nanos=0,
                    customer_payable_display=display_str,
                    settlement_event_id=None,
                    created_at_epoch=now_epoch,
                    settled_at_epoch=None,
                )
                self._attempts[pending_record.attempt_id] = pending_record
                self._generation_attempt_ids[generation.generation_id] = (*attempt_ids, pending_record.attempt_id)
                return pending_record

            input_cost: Final[int] = request.input_model_cost_nanos or 0
            output_cost: Final[int] = request.output_model_cost_nanos or 0
            decision: Final[ZeroCompletionDecision] = evaluate_zero_completion_settlement(
                edition=generation.edition,
                credential_source=request.credential_source,
                completion_tokens=request.completion_tokens,
                reasoning_tokens=request.reasoning_tokens,
                has_usable_tool_call=request.has_usable_tool_call,
                has_usable_media_output=request.has_usable_media_output,
                is_refusal=request.is_refusal,
                termination_kind=request.termination_kind,
                input_model_cost_nanos=input_cost,
                output_model_cost_nanos=output_cost,
                auxiliary_service_cost_nanos=request.auxiliary_service_cost_nanos,
            )
            capped_model, capped_aux, capped_total = _cap_payable_to_reservation(
                model_payable=decision.confirmed_customer_model_payable_nanos,
                aux_payable=decision.confirmed_customer_auxiliary_payable_nanos,
                reserved_upper_bound_nanos=effective_reserved_nanos,
            )
            event_id: Final[str] = request.settlement_event_id or f"settle_{request.attempt_id}"
            _ = self._reconcile_quarantine_for_settled_attempt(
                q_rec=q_rec,
                settlement_event_id=event_id,
                customer_total_payable_nanos=capped_total,
            )
            settled_record: Final[AttemptAttributionRecord] = AttemptAttributionRecord(
                attempt_id=request.attempt_id,
                generation_id=generation.generation_id,
                attempt_index=attempt_index,
                scope_id=generation.scope_id,
                edition=generation.edition,
                quarantine_attempt_id=request.quarantine_attempt_id,
                actual_model=request.actual_model,
                actual_provider=request.actual_provider,
                pricing_version=request.pricing_version,
                credential_source=request.credential_source,
                reserved_upper_bound_nanos=effective_reserved_nanos,
                usage_confirmed=True,
                prompt_tokens=request.prompt_tokens,
                completion_tokens=request.completion_tokens,
                reasoning_tokens=request.reasoning_tokens,
                cached_prompt_tokens=request.cached_prompt_tokens,
                has_usable_tool_call=request.has_usable_tool_call,
                has_usable_media_output=request.has_usable_media_output,
                is_refusal=request.is_refusal,
                termination_kind=request.termination_kind,
                input_model_cost_nanos=input_cost,
                output_model_cost_nanos=output_cost,
                auxiliary_service_cost_nanos=request.auxiliary_service_cost_nanos,
                accounting_status=decision.accounting_status,
                zero_completion_waived=decision.waived,
                zero_completion_reason=decision.reason_code,
                confirmed_customer_model_payable_nanos=capped_model,
                confirmed_customer_auxiliary_payable_nanos=capped_aux,
                confirmed_customer_total_payable_nanos=capped_total,
                provisional_pending_estimate_nanos=0,
                platform_zero_completion_absorbed_nanos=decision.platform_zero_completion_absorbed_nanos,
                byok_external_vendor_estimate_nanos=decision.byok_external_vendor_estimate_nanos,
                customer_payable_display=nanos_to_usd_str(capped_total),
                settlement_event_id=event_id,
                created_at_epoch=now_epoch,
                settled_at_epoch=now_epoch,
            )
            self._attempts[settled_record.attempt_id] = settled_record
            self._generation_attempt_ids[generation.generation_id] = (*attempt_ids, settled_record.attempt_id)
            self._evict_settled_generations_if_needed_locked()
            return settled_record

    def _build_settlement_receipt_locked(
        self,
        *,
        settlement_event_id: str,
        attempt: AttemptAttributionRecord,
        idempotent_replay: bool,
        quarantine_released_diff: int,
    ) -> AttemptSettlementReceipt:
        generation_attempts: Final[tuple[AttemptAttributionRecord, ...]] = tuple(
            self._attempts[aid] for aid in self._generation_attempt_ids[attempt.generation_id]
        )
        gen_confirmed, gen_provisional, gen_waived, _gen_byok = _compute_generation_aggregates(generation_attempts)
        return AttemptSettlementReceipt(
            settlement_event_id=settlement_event_id,
            attempt_id=attempt.attempt_id,
            generation_id=attempt.generation_id,
            scope_id=attempt.scope_id,
            idempotent_replay=idempotent_replay,
            attempt=attempt,
            quarantine_released_difference_nanos=quarantine_released_diff,
            generation_confirmed_customer_payable_nanos=gen_confirmed,
            generation_provisional_pending_nanos=gen_provisional,
            generation_platform_zero_completion_absorbed_nanos=gen_waived,
        )

    @staticmethod
    def _matches_already_settled(existing: AttemptAttributionRecord, request: AttemptSettleRequest) -> bool:
        return (
            existing.prompt_tokens == request.prompt_tokens
            and existing.completion_tokens == request.completion_tokens
            and existing.reasoning_tokens == request.reasoning_tokens
            and existing.cached_prompt_tokens == request.cached_prompt_tokens
            and existing.has_usable_tool_call == request.has_usable_tool_call
            and existing.has_usable_media_output == request.has_usable_media_output
            and existing.is_refusal == request.is_refusal
            and existing.input_model_cost_nanos == request.input_model_cost_nanos
            and existing.output_model_cost_nanos == request.output_model_cost_nanos
            and existing.auxiliary_service_cost_nanos == request.auxiliary_service_cost_nanos
            and existing.termination_kind == request.termination_kind
        )

    def settle_attempt(self, request: AttemptSettleRequest) -> AttemptSettlementReceipt:
        """Idempotently settle confirmed attempt usage, applying per-attempt zero-output waivers."""
        now_epoch: Final[float] = request.settled_at_epoch if request.settled_at_epoch is not None else time.time()
        with self._lock:
            existing: Final[AttemptAttributionRecord | None] = self._attempts.get(request.attempt_id)
            if existing is None:
                _raise_attribution_http_error(
                    404,
                    "attempt_not_found",
                    f"Attempt '{request.attempt_id}' does not exist.",
                )

            replay_key: Final[tuple[str, str]] = (request.attempt_id, request.settlement_event_id)
            cached: Final[AttemptSettlementReceipt | None] = self._settlement_receipts.get(replay_key)
            if cached is not None:
                if not self._matches_already_settled(existing, request):
                    _raise_attribution_http_error(
                        409,
                        "attempt_already_settled_conflict",
                        f"Attempt '{request.attempt_id}' was already settled with different figures.",
                    )
                return self._build_settlement_receipt_locked(
                    settlement_event_id=cached.settlement_event_id,
                    attempt=existing,
                    idempotent_replay=True,
                    quarantine_released_diff=cached.quarantine_released_difference_nanos,
                )

            if existing.accounting_status != SettlementAccountingStatus.PENDING_RECONCILIATION:
                if not self._matches_already_settled(existing, request):
                    _raise_attribution_http_error(
                        409,
                        "attempt_already_settled_conflict",
                        f"Attempt '{request.attempt_id}' was already settled with different figures.",
                    )
                replay_receipt: Final[AttemptSettlementReceipt] = self._build_settlement_receipt_locked(
                    settlement_event_id=existing.settlement_event_id or request.settlement_event_id,
                    attempt=existing,
                    idempotent_replay=True,
                    quarantine_released_diff=0,
                )
                self._settlement_receipts[replay_key] = replay_receipt
                return replay_receipt

            q_rec: Final[AttemptExecutionRecord | None] = self._validate_quarantine_attempt_locked(
                quarantine_attempt_id=existing.quarantine_attempt_id,
                expected_scope_id=existing.scope_id,
            )
            decision: Final[ZeroCompletionDecision] = evaluate_zero_completion_settlement(
                edition=existing.edition,
                credential_source=existing.credential_source,
                completion_tokens=request.completion_tokens,
                reasoning_tokens=request.reasoning_tokens,
                has_usable_tool_call=request.has_usable_tool_call,
                has_usable_media_output=request.has_usable_media_output,
                is_refusal=request.is_refusal,
                termination_kind=request.termination_kind,
                input_model_cost_nanos=request.input_model_cost_nanos,
                output_model_cost_nanos=request.output_model_cost_nanos,
                auxiliary_service_cost_nanos=request.auxiliary_service_cost_nanos,
            )
            capped_model, capped_aux, capped_total = _cap_payable_to_reservation(
                model_payable=decision.confirmed_customer_model_payable_nanos,
                aux_payable=decision.confirmed_customer_auxiliary_payable_nanos,
                reserved_upper_bound_nanos=existing.reserved_upper_bound_nanos,
            )
            released_diff: Final[int] = self._reconcile_quarantine_for_settled_attempt(
                q_rec=q_rec,
                settlement_event_id=request.settlement_event_id,
                customer_total_payable_nanos=capped_total,
            )
            updated: Final[AttemptAttributionRecord] = existing.model_copy(
                update={
                    "usage_confirmed": True,
                    "prompt_tokens": request.prompt_tokens,
                    "completion_tokens": request.completion_tokens,
                    "reasoning_tokens": request.reasoning_tokens,
                    "cached_prompt_tokens": request.cached_prompt_tokens,
                    "has_usable_tool_call": request.has_usable_tool_call,
                    "has_usable_media_output": request.has_usable_media_output,
                    "is_refusal": request.is_refusal,
                    "termination_kind": request.termination_kind,
                    "input_model_cost_nanos": request.input_model_cost_nanos,
                    "output_model_cost_nanos": request.output_model_cost_nanos,
                    "auxiliary_service_cost_nanos": request.auxiliary_service_cost_nanos,
                    "accounting_status": decision.accounting_status,
                    "zero_completion_waived": decision.waived,
                    "zero_completion_reason": decision.reason_code,
                    "confirmed_customer_model_payable_nanos": capped_model,
                    "confirmed_customer_auxiliary_payable_nanos": capped_aux,
                    "confirmed_customer_total_payable_nanos": capped_total,
                    "provisional_pending_estimate_nanos": 0,
                    "platform_zero_completion_absorbed_nanos": decision.platform_zero_completion_absorbed_nanos,
                    "byok_external_vendor_estimate_nanos": decision.byok_external_vendor_estimate_nanos,
                    "customer_payable_display": nanos_to_usd_str(capped_total),
                    "settlement_event_id": request.settlement_event_id,
                    "settled_at_epoch": now_epoch,
                }
            )
            self._attempts[updated.attempt_id] = updated
            receipt: Final[AttemptSettlementReceipt] = self._build_settlement_receipt_locked(
                settlement_event_id=request.settlement_event_id,
                attempt=updated,
                idempotent_replay=False,
                quarantine_released_diff=released_diff,
            )
            self._settlement_receipts[replay_key] = receipt
            self._evict_settled_generations_if_needed_locked()
            return receipt

    def get_generation_receipt(self, generation_id: str) -> LocalObservabilityReceipt:
        """Return redacted metadata-only four-layer attribution receipt for generation_id."""
        with self._lock:
            generation: Final[LogicalGenerationRecord | None] = self._generations.get(generation_id)
            if generation is None:
                _raise_attribution_http_error(
                    404,
                    "generation_not_found",
                    f"Logical generation '{generation_id}' does not exist.",
                )
            attempts: Final[tuple[AttemptAttributionRecord, ...]] = tuple(
                self._attempts[aid] for aid in self._generation_attempt_ids[generation_id]
            )
            linked_inspections: Final[tuple[InternalInspectionCostRecord, ...]] = tuple(
                rec
                for rec in self._inspections.values()
                if rec.scope_id == generation.scope_id
                and (rec.generation_id == generation_id or rec.correlation_id == generation.correlation_id)
            )
            confirmed_or_none, provisional_sum, waived_sum, byok_sum = _compute_generation_aggregates(attempts)
            confirmed_raw: Final[int] = sum(a.confirmed_customer_total_payable_nanos or 0 for a in attempts)
            return LocalObservabilityReceipt(
                generation_id=generation.generation_id,
                correlation_id=generation.correlation_id,
                scope_id=generation.scope_id,
                edition=generation.edition,
                requested_model=generation.requested_model,
                outcome_status=generation.outcome_status,
                cache_hit=generation.cache_hit,
                settlement_source=_settlement_source_for_generation(generation=generation, attempts=attempts),
                actual_providers=tuple(dict.fromkeys(a.actual_provider for a in attempts)),
                business_attempt_count=len(attempts),
                attempts=attempts,
                internal_inspection_count=len(linked_inspections),
                platform_internal_inspection_cost_nanos=sum(i.platform_cost_nanos for i in linked_inspections),
                confirmed_customer_payable_nanos=confirmed_or_none,
                provisional_pending_estimate_nanos=provisional_sum,
                customer_cost_display=_format_customer_cost_display(
                    confirmed_nanos=confirmed_raw,
                    provisional_nanos=provisional_sum,
                ),
                platform_zero_completion_absorbed_nanos=waived_sum,
                byok_external_vendor_estimate_nanos=byok_sum,
                redacted_metadata=generation.redacted_metadata,
            )

    @staticmethod
    def _in_window(ts: float, *, start_epoch: float | None, end_epoch: float | None) -> bool:
        after_start: Final[bool] = start_epoch is None or ts >= start_epoch
        before_end: Final[bool] = end_epoch is None or ts <= end_epoch
        return after_start and before_end

    def build_analytics_summary(
        self,
        *,
        scope_id: str | None = None,
        window_start_epoch: float | None = None,
        window_end_epoch: float | None = None,
    ) -> CostAttributionAnalyticsSummaryResponse:
        """Compute four-layer totals, quality/refusal rates (RV2-10), and model/provider attribution slices."""
        if not (
            self._is_finite_optional_timestamp(window_start_epoch)
            and self._is_finite_optional_timestamp(window_end_epoch)
        ):
            _raise_attribution_http_error(
                400,
                "invalid_analytics_window",
                "Analytics window bounds must be finite timestamps.",
            )
        if window_start_epoch is not None and window_end_epoch is not None and window_start_epoch > window_end_epoch:
            _raise_attribution_http_error(
                400,
                "invalid_analytics_window",
                "window_start_epoch must be less than or equal to window_end_epoch.",
            )

        with self._lock:
            generations: Final[tuple[LogicalGenerationRecord, ...]] = tuple(
                g
                for g in self._generations.values()
                if (scope_id is None or g.scope_id == scope_id)
                and self._in_window(g.created_at_epoch, start_epoch=window_start_epoch, end_epoch=window_end_epoch)
            )
            generation_ids: Final[frozenset[str]] = frozenset(g.generation_id for g in generations)
            attempts: Final[tuple[AttemptAttributionRecord, ...]] = tuple(
                a for a in self._attempts.values() if a.generation_id in generation_ids
            )
            rejections: Final[tuple[PreAdmissionRejectionRecord, ...]] = tuple(
                r
                for r in self._pre_admission_rejections.values()
                if (scope_id is None or r.scope_id == scope_id)
                and self._in_window(r.timestamp_epoch, start_epoch=window_start_epoch, end_epoch=window_end_epoch)
            )
            inspections: Final[tuple[InternalInspectionCostRecord, ...]] = tuple(
                i
                for i in self._inspections.values()
                if (scope_id is None or i.scope_id == scope_id)
                and (
                    i.generation_id in generation_ids
                    if i.generation_id is not None
                    else self._in_window(i.timestamp_epoch, start_epoch=window_start_epoch, end_epoch=window_end_epoch)
                )
            )

        confirmed_model: Final[int] = sum(a.confirmed_customer_model_payable_nanos or 0 for a in attempts)
        confirmed_aux: Final[int] = sum(a.confirmed_customer_auxiliary_payable_nanos or 0 for a in attempts)
        confirmed_total: Final[int] = sum(a.confirmed_customer_total_payable_nanos or 0 for a in attempts)
        provisional_total: Final[int] = sum(a.provisional_pending_estimate_nanos for a in attempts)
        pending_attempts: Final[int] = sum(
            1 for a in attempts if a.accounting_status == SettlementAccountingStatus.PENDING_RECONCILIATION
        )
        totals: Final[FourLayerLedgerTotals] = FourLayerLedgerTotals(
            logical_generation_count=len(generations),
            cache_hit_generation_count=sum(1 for g in generations if g.cache_hit),
            business_attempt_count=len(attempts),
            pending_reconciliation_attempt_count=pending_attempts,
            internal_inspection_count=len(inspections),
            internal_inspection_tokens=sum(i.tokens_used for i in inspections),
            platform_internal_inspection_cost_nanos=sum(i.platform_cost_nanos for i in inspections),
            confirmed_customer_model_payable_nanos=confirmed_model,
            confirmed_customer_auxiliary_payable_nanos=confirmed_aux,
            confirmed_customer_total_payable_nanos=confirmed_total,
            provisional_pending_estimate_nanos=provisional_total,
            has_pending_reconciliation=pending_attempts > 0,
            overall_customer_cost_display=_format_customer_cost_display(
                confirmed_nanos=confirmed_total,
                provisional_nanos=provisional_total,
            ),
            platform_zero_completion_absorbed_nanos=sum(a.platform_zero_completion_absorbed_nanos for a in attempts),
            byok_external_vendor_estimate_nanos=sum(a.byok_external_vendor_estimate_nanos for a in attempts),
        )
        quality_metrics: Final[QualityAndRefusalMetrics] = compute_quality_and_refusal_metrics(
            generations,
            rejections,
        )
        return CostAttributionAnalyticsSummaryResponse(
            scope_id=scope_id,
            totals=totals,
            quality_metrics=quality_metrics,
            by_model_provider=_group_attempts_by_slice(attempts),
        )


class _CoordinatorSlot:
    def __init__(self) -> None:
        self.coordinator: CostAttributionCoordinator | None = None
        self.custom_installed: bool = False


_ATTRIBUTION_LOCK: Final[threading.RLock] = threading.RLock()
_ATTRIBUTION_SLOT: Final[_CoordinatorSlot] = _CoordinatorSlot()


def get_cost_attribution_coordinator() -> CostAttributionCoordinator:
    """Return the process-wide CostAttributionCoordinator paired with current quarantine coordinator."""
    with _ATTRIBUTION_LOCK:
        existing: Final[CostAttributionCoordinator | None] = _ATTRIBUTION_SLOT.coordinator
        if _ATTRIBUTION_SLOT.custom_installed and existing is not None:
            return existing
        q_coord: Final[BudgetQuarantineCoordinator] = get_budget_quarantine_coordinator()
        if existing is not None and existing.quarantine_coordinator is q_coord:
            return existing
        created: Final[CostAttributionCoordinator] = CostAttributionCoordinator(quarantine_coordinator=q_coord)
        _ATTRIBUTION_SLOT.coordinator = created
        _ATTRIBUTION_SLOT.custom_installed = False
        return created


def set_cost_attribution_coordinator(coordinator: CostAttributionCoordinator) -> None:
    """Install a custom CostAttributionCoordinator instance for tests or deployments."""
    with _ATTRIBUTION_LOCK:
        _ATTRIBUTION_SLOT.coordinator = coordinator
        _ATTRIBUTION_SLOT.custom_installed = True


def reset_cost_attribution_coordinator() -> None:
    """Reset the singleton CostAttributionCoordinator for isolated tests."""
    with _ATTRIBUTION_LOCK:
        _ATTRIBUTION_SLOT.coordinator = None
        _ATTRIBUTION_SLOT.custom_installed = False
