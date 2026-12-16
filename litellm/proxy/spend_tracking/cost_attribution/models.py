"""Immutable domain models, enums, and route constants for four-layer cost attribution."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from litellm.proxy.spend_tracking.budget_quarantine.models import DeploymentBillingEdition

NonEmptyStr: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FiniteEpoch: TypeAlias = Annotated[float, Field(allow_inf_nan=False, ge=0.0)]

COST_ATTRIBUTION_MANAGEMENT_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/cost-attribution/inspection-budgets",
    "/management/v1/cost-attribution/pre-admission-rejections",
    "/management/v1/cost-attribution/internal-inspections",
    "/management/v1/cost-attribution/generations",
    "/management/v1/cost-attribution/generations/{generation_id}/outcome",
    "/management/v1/cost-attribution/generations/{generation_id}/receipt",
    "/management/v1/cost-attribution/attempts",
    "/management/v1/cost-attribution/attempts/settle",
    "/management/v1/analytics/cost-attribution/summary",
)

COST_ATTRIBUTION_VIEW_ONLY_BLOCKED_ROUTES: Final[tuple[str, ...]] = (
    "/management/v1/cost-attribution/inspection-budgets",
    "/management/v1/cost-attribution/pre-admission-rejections",
    "/management/v1/cost-attribution/internal-inspections",
    "/management/v1/cost-attribution/generations",
    "/management/v1/cost-attribution/generations/{generation_id}/outcome",
    "/management/v1/cost-attribution/attempts",
    "/management/v1/cost-attribution/attempts/settle",
)


class CredentialFundingSource(str, Enum):
    """Funding origin distinguishing platform-managed, BYOK, and on-prem credentials."""

    PLATFORM_MANAGED = "platform_managed"
    CUSTOMER_BYOK = "customer_byok"
    ON_PREM_CUSTOMER = "on_prem_customer"


class GenerationOutcomeStatus(str, Enum):
    """Final or pending outcome classification for an admitted logical generation."""

    IN_FLIGHT_PENDING = "in_flight_pending"
    COMPLETED_VALID = "completed_valid"
    COMPLETED_REFUSAL = "completed_refusal"
    COMPLETED_CACHE_HIT = "completed_cache_hit"
    COMPLETED_TRUNCATED = "completed_truncated"
    COMPLETED_SCHEMA_INVALID = "completed_schema_invalid"
    UPSTREAM_FILTER_OR_ERROR = "upstream_filter_or_error"
    STREAM_DISCONNECT = "stream_disconnect"


class AttemptTerminationKind(str, Enum):
    """Per-attempt termination category driving zero-completion settlement eligibility."""

    NORMAL_COMPLETION = "normal_completion"
    REFUSAL_COMPLETION = "refusal_completion"
    TRUNCATED_COMPLETION = "truncated_completion"
    EMPTY_COMPLETION = "empty_completion"
    UPSTREAM_ERROR = "upstream_error"
    UNCONFIRMED_TIMEOUT_OR_DISCONNECT = "unconfirmed_timeout_or_disconnect"


class SettlementAccountingStatus(str, Enum):
    """Accounting status for an execution attempt separating confirmed, waived, and pending states."""

    PENDING_RECONCILIATION = "pending_reconciliation"
    SETTLED_CHARGED = "settled_charged"
    SETTLED_ZERO_COMPLETION_WAIVED = "settled_zero_completion_waived"
    SETTLED_BYOK_EXTERNAL = "settled_byok_external"
    SETTLED_ON_PREM_LICENSE = "settled_on_prem_license"
    SETTLED_CACHE_HIT_FREE = "settled_cache_hit_free"


class PlatformInspectionBudgetConfig(BaseModel):
    """Internal platform classifier budget and call ceiling for pre-cache dual inspection."""

    model_config = ConfigDict(frozen=True)

    scope_id: NonEmptyStr
    edition: DeploymentBillingEdition = DeploymentBillingEdition.SAAS
    max_inspection_budget_nanos: int | None = Field(default=None, ge=0)
    max_inspection_calls: int | None = Field(default=None, ge=0)


class PlatformInspectionBudgetState(BaseModel):
    """Current consumed inspection budget and call counts against configured platform bounds."""

    model_config = ConfigDict(frozen=True)

    config: PlatformInspectionBudgetConfig
    consumed_budget_nanos: int
    executed_calls: int


class PreAdmissionRejectionCreateRequest(BaseModel):
    """Request recording a pre-admission auth, governance, or budget refusal outside denominator N."""

    model_config = ConfigDict(frozen=True)

    rejection_id: NonEmptyStr
    scope_id: NonEmptyStr
    correlation_id: NonEmptyStr
    reason_code: NonEmptyStr
    stage: NonEmptyStr = "pre_admission"
    timestamp_epoch: FiniteEpoch | None = None


class PreAdmissionRejectionRecord(BaseModel):
    """Recorded pre-admission refusal excluded from admitted logical generation denominator N."""

    model_config = ConfigDict(frozen=True)

    rejection_id: str
    scope_id: str
    correlation_id: str
    reason_code: str
    stage: str
    timestamp_epoch: float


class InternalInspectionRecordRequest(BaseModel):
    """Request executing or recording a platform-borne internal dual-check classifier run."""

    model_config = ConfigDict(frozen=True)

    inspection_id: NonEmptyStr
    scope_id: NonEmptyStr
    correlation_id: NonEmptyStr
    generation_id: NonEmptyStr | None = None
    stage: NonEmptyStr = "pre_call_dual_check"
    classifier_model: NonEmptyStr
    tokens_used: int = Field(ge=0)
    platform_cost_nanos: int = Field(ge=0)
    succeeded: bool = True
    failure_reason: NonEmptyStr | None = None
    timestamp_epoch: FiniteEpoch | None = None


class InternalInspectionCostRecord(BaseModel):
    """Layer-3 internal classifier cost record billed exclusively to platform capacity."""

    model_config = ConfigDict(frozen=True)

    inspection_id: str
    scope_id: str
    correlation_id: str
    generation_id: str | None = None
    stage: str
    classifier_model: str
    tokens_used: int
    platform_cost_nanos: int
    succeeded: bool
    failure_reason: str | None = None
    timestamp_epoch: float


class LogicalGenerationCreateRequest(BaseModel):
    """Request creating one admitted logical generation counted once in denominator N."""

    model_config = ConfigDict(frozen=True)

    generation_id: NonEmptyStr
    correlation_id: NonEmptyStr
    scope_id: NonEmptyStr
    edition: DeploymentBillingEdition = DeploymentBillingEdition.SAAS
    requested_model: NonEmptyStr
    strict_schema_requested: bool = False
    cache_hit: bool = False
    schema_validated: bool | None = None
    outcome_status: GenerationOutcomeStatus = GenerationOutcomeStatus.IN_FLIGHT_PENDING
    metadata: Mapping[str, object] = Field(default_factory=dict)
    created_at_epoch: FiniteEpoch | None = None


class LogicalGenerationRecord(BaseModel):
    """Layer-1 logical generation record decoupled from retry attempts and internal checks."""

    model_config = ConfigDict(frozen=True)

    generation_id: str
    correlation_id: str
    scope_id: str
    edition: DeploymentBillingEdition
    requested_model: str
    strict_schema_requested: bool
    cache_hit: bool
    schema_validated: bool | None = None
    outcome_status: GenerationOutcomeStatus
    redacted_metadata: Mapping[str, object] = Field(default_factory=dict)
    created_at_epoch: float
    updated_at_epoch: float


class GenerationOutcomeUpdateRequest(BaseModel):
    """Request updating the outcome and schema validation verdict of a logical generation."""

    model_config = ConfigDict(frozen=True)

    outcome_status: GenerationOutcomeStatus
    schema_validated: bool | None = None
    updated_at_epoch: FiniteEpoch | None = None


class AttemptRecordCreateRequest(BaseModel):
    """Request registering an actual upstream attempt under a logical generation."""

    model_config = ConfigDict(frozen=True)

    attempt_id: NonEmptyStr
    generation_id: NonEmptyStr
    quarantine_attempt_id: NonEmptyStr | None = None
    actual_model: NonEmptyStr
    actual_provider: NonEmptyStr
    pricing_version: NonEmptyStr = "v1"
    credential_source: CredentialFundingSource = CredentialFundingSource.PLATFORM_MANAGED
    reserved_upper_bound_nanos: int = Field(default=0, ge=0)
    usage_confirmed: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)
    has_usable_tool_call: bool = False
    has_usable_media_output: bool = False
    is_refusal: bool = False
    termination_kind: AttemptTerminationKind = AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT
    input_model_cost_nanos: int | None = Field(default=None, ge=0)
    output_model_cost_nanos: int | None = Field(default=None, ge=0)
    auxiliary_service_cost_nanos: int = Field(default=0, ge=0)
    settlement_event_id: NonEmptyStr | None = None
    created_at_epoch: FiniteEpoch | None = None


class AttemptSettleRequest(BaseModel):
    """Request idempotently settling a pending or completed attempt with confirmed usage and costs."""

    model_config = ConfigDict(frozen=True)

    attempt_id: NonEmptyStr
    settlement_event_id: NonEmptyStr
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)
    has_usable_tool_call: bool = False
    has_usable_media_output: bool = False
    is_refusal: bool = False
    termination_kind: AttemptTerminationKind
    input_model_cost_nanos: int = Field(ge=0)
    output_model_cost_nanos: int = Field(ge=0)
    auxiliary_service_cost_nanos: int = Field(default=0, ge=0)
    settled_at_epoch: FiniteEpoch | None = None


class AttemptAttributionRecord(BaseModel):
    """Layer-2 and Layer-4 per-attempt usage, model/provider attribution, and settlement ledger."""

    model_config = ConfigDict(frozen=True)

    attempt_id: str
    generation_id: str
    attempt_index: int
    scope_id: str
    edition: DeploymentBillingEdition
    quarantine_attempt_id: str | None = None
    actual_model: str
    actual_provider: str
    pricing_version: str
    credential_source: CredentialFundingSource
    reserved_upper_bound_nanos: int
    usage_confirmed: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_prompt_tokens: int
    has_usable_tool_call: bool
    has_usable_media_output: bool
    is_refusal: bool
    termination_kind: AttemptTerminationKind
    input_model_cost_nanos: int | None = None
    output_model_cost_nanos: int | None = None
    auxiliary_service_cost_nanos: int
    accounting_status: SettlementAccountingStatus
    zero_completion_waived: bool
    zero_completion_reason: str
    confirmed_customer_model_payable_nanos: int | None = None
    confirmed_customer_auxiliary_payable_nanos: int | None = None
    confirmed_customer_total_payable_nanos: int | None = None
    provisional_pending_estimate_nanos: int
    platform_zero_completion_absorbed_nanos: int
    byok_external_vendor_estimate_nanos: int
    customer_payable_display: str
    settlement_event_id: str | None = None
    created_at_epoch: float
    settled_at_epoch: float | None = None


class AttemptSettlementReceipt(BaseModel):
    """Idempotent settlement receipt summarizing attempt waiver, quarantine release, and net generation cost."""

    model_config = ConfigDict(frozen=True)

    settlement_event_id: str
    attempt_id: str
    generation_id: str
    scope_id: str
    idempotent_replay: bool
    attempt: AttemptAttributionRecord
    quarantine_released_difference_nanos: int
    generation_confirmed_customer_payable_nanos: int | None = None
    generation_provisional_pending_nanos: int
    generation_platform_zero_completion_absorbed_nanos: int


class LocalObservabilityReceipt(BaseModel):
    """Redacted local audit and attribution receipt per logical generation."""

    model_config = ConfigDict(frozen=True)

    generation_id: str
    correlation_id: str
    scope_id: str
    edition: DeploymentBillingEdition
    requested_model: str
    outcome_status: GenerationOutcomeStatus
    cache_hit: bool
    settlement_source: str
    actual_providers: tuple[str, ...]
    business_attempt_count: int
    attempts: tuple[AttemptAttributionRecord, ...]
    internal_inspection_count: int
    platform_internal_inspection_cost_nanos: int
    confirmed_customer_payable_nanos: int | None = None
    provisional_pending_estimate_nanos: int
    customer_cost_display: str
    platform_zero_completion_absorbed_nanos: int
    byok_external_vendor_estimate_nanos: int
    redacted_metadata: Mapping[str, object] = Field(default_factory=dict)


class QualityAndRefusalMetrics(BaseModel):
    """Refusal, technical completion, business effective answer, and structured usability rates."""

    model_config = ConfigDict(frozen=True)

    admitted_generation_count: int
    pre_admission_rejection_count: int
    pre_admission_rejections_by_reason: Mapping[str, int] = Field(default_factory=dict)
    cache_hit_generation_count: int
    pending_generation_count: int
    upstream_error_or_disconnect_count: int
    technical_completion_count: int
    business_effective_answer_count: int
    refusal_count: int
    strict_schema_generation_count: int
    strict_schema_valid_count: int
    technical_completion_rate: float | None = None
    technical_completion_rate_pct: str
    business_effective_answer_rate: float | None = None
    business_effective_answer_rate_pct: str
    refusal_rate: float | None = None
    refusal_rate_pct: str
    structured_usability_rate: float | None = None
    structured_usability_rate_pct: str


class ModelProviderAttributionSlice(BaseModel):
    """Per-model, per-provider, per-pricing-version attribution rollup over business attempts."""

    model_config = ConfigDict(frozen=True)

    actual_model: str
    actual_provider: str
    pricing_version: str
    credential_source: CredentialFundingSource
    attempt_count: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_prompt_tokens: int
    confirmed_customer_payable_nanos: int
    provisional_pending_estimate_nanos: int
    pending_attempt_count: int
    platform_zero_completion_absorbed_nanos: int
    zero_completion_waived_attempt_count: int
    byok_external_vendor_estimate_nanos: int


class FourLayerLedgerTotals(BaseModel):
    """Four-layer financial and count summary separating generation, attempt, inspection, and settlement."""

    model_config = ConfigDict(frozen=True)

    logical_generation_count: int
    cache_hit_generation_count: int
    business_attempt_count: int
    pending_reconciliation_attempt_count: int
    internal_inspection_count: int
    internal_inspection_tokens: int
    platform_internal_inspection_cost_nanos: int
    confirmed_customer_model_payable_nanos: int
    confirmed_customer_auxiliary_payable_nanos: int
    confirmed_customer_total_payable_nanos: int
    provisional_pending_estimate_nanos: int
    has_pending_reconciliation: bool
    overall_customer_cost_display: str
    platform_zero_completion_absorbed_nanos: int
    byok_external_vendor_estimate_nanos: int


class CostAttributionAnalyticsSummaryResponse(BaseModel):
    """Combined analytics summary reporting four-layer ledger totals, quality metrics, and slices."""

    model_config = ConfigDict(frozen=True)

    scope_id: str | None = None
    totals: FourLayerLedgerTotals
    quality_metrics: QualityAndRefusalMetrics
    by_model_provider: tuple[ModelProviderAttributionSlice, ...]
