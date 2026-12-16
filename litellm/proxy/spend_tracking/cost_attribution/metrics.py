"""Exact refusal rate, technical completion, business effective answer, and schema usability formulas."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final

from litellm.proxy.spend_tracking.cost_attribution.models import (
    GenerationOutcomeStatus,
    LogicalGenerationRecord,
    PreAdmissionRejectionRecord,
    QualityAndRefusalMetrics,
)

_TECHNICAL_COMPLETION_STATUSES: Final[frozenset[GenerationOutcomeStatus]] = frozenset(
    {
        GenerationOutcomeStatus.COMPLETED_VALID,
        GenerationOutcomeStatus.COMPLETED_REFUSAL,
        GenerationOutcomeStatus.COMPLETED_CACHE_HIT,
        GenerationOutcomeStatus.COMPLETED_TRUNCATED,
        GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID,
    }
)

_EFFECTIVE_ANSWER_STATUSES: Final[frozenset[GenerationOutcomeStatus]] = frozenset(
    {
        GenerationOutcomeStatus.COMPLETED_VALID,
        GenerationOutcomeStatus.COMPLETED_CACHE_HIT,
    }
)

_ERROR_OR_DISCONNECT_STATUSES: Final[frozenset[GenerationOutcomeStatus]] = frozenset(
    {
        GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR,
        GenerationOutcomeStatus.STREAM_DISCONNECT,
    }
)


def _format_rate(numerator: int, denominator: int) -> tuple[float | None, str]:
    if denominator <= 0:
        return (None, "N/A")
    rate: Final[float] = float(numerator) / float(denominator)
    return (rate, f"{rate * 100.0:.1f}%")


def _is_strict_schema_valid(gen: LogicalGenerationRecord) -> bool:
    return (
        gen.strict_schema_requested
        and gen.outcome_status in _EFFECTIVE_ANSWER_STATUSES
        and gen.schema_validated is True
    )


def compute_quality_and_refusal_metrics(
    generations: Sequence[LogicalGenerationRecord],
    pre_admission_rejections: Sequence[PreAdmissionRejectionRecord],
) -> QualityAndRefusalMetrics:
    """Compute technical completion, business effective answer, refusal, and structured usability rates."""
    admitted_n: Final[int] = len(generations)
    rejection_counts: Final[Mapping[str, int]] = dict(Counter(item.reason_code for item in pre_admission_rejections))
    cache_hits: Final[int] = sum(1 for item in generations if item.cache_hit)
    pending_count: Final[int] = sum(
        1 for item in generations if item.outcome_status == GenerationOutcomeStatus.IN_FLIGHT_PENDING
    )
    upstream_errors: Final[int] = sum(1 for item in generations if item.outcome_status in _ERROR_OR_DISCONNECT_STATUSES)
    tech_completed: Final[int] = sum(1 for item in generations if item.outcome_status in _TECHNICAL_COMPLETION_STATUSES)
    effective_answers: Final[int] = sum(1 for item in generations if item.outcome_status in _EFFECTIVE_ANSWER_STATUSES)
    refusals: Final[int] = sum(
        1 for item in generations if item.outcome_status == GenerationOutcomeStatus.COMPLETED_REFUSAL
    )
    strict_total: Final[int] = sum(1 for item in generations if item.strict_schema_requested)
    strict_valid: Final[int] = sum(1 for item in generations if _is_strict_schema_valid(item))

    tech_rate, tech_pct = _format_rate(tech_completed, admitted_n)
    eff_rate, eff_pct = _format_rate(effective_answers, admitted_n)
    ref_rate, ref_pct = _format_rate(refusals, admitted_n)
    struct_rate, struct_pct = _format_rate(strict_valid, strict_total)

    return QualityAndRefusalMetrics(
        admitted_generation_count=admitted_n,
        pre_admission_rejection_count=len(pre_admission_rejections),
        pre_admission_rejections_by_reason=rejection_counts,
        cache_hit_generation_count=cache_hits,
        pending_generation_count=pending_count,
        upstream_error_or_disconnect_count=upstream_errors,
        technical_completion_count=tech_completed,
        business_effective_answer_count=effective_answers,
        refusal_count=refusals,
        strict_schema_generation_count=strict_total,
        strict_schema_valid_count=strict_valid,
        technical_completion_rate=tech_rate,
        technical_completion_rate_pct=tech_pct,
        business_effective_answer_rate=eff_rate,
        business_effective_answer_rate_pct=eff_pct,
        refusal_rate=ref_rate,
        refusal_rate_pct=ref_pct,
        structured_usability_rate=struct_rate,
        structured_usability_rate_pct=struct_pct,
    )
