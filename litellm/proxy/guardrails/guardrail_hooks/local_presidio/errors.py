from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Never, TypeAlias, assert_never

from fastapi import HTTPException


@dataclass(frozen=True, slots=True)
class DetectorUnavailableFailure:
    reason: str
    detector: str = "presidio"


@dataclass(frozen=True, slots=True)
class DetectorTimeoutFailure:
    reason: str
    detector: str = "presidio"


@dataclass(frozen=True, slots=True)
class LowConfidenceDetectionFailure:
    entity_type: str
    score: float
    threshold: float


@dataclass(frozen=True, slots=True)
class DualCheckConflictFailure:
    reason: str
    field_path: str = ""


@dataclass(frozen=True, slots=True)
class UnlocatableSpanFailure:
    entity_type: str
    surface: str = ""


@dataclass(frozen=True, slots=True)
class L4IsolationFailure:
    reason: str


@dataclass(frozen=True, slots=True)
class ForgedInternalContextFailure:
    reason: str


@dataclass(frozen=True, slots=True)
class LocalOnlyViolationFailure:
    reason: str


@dataclass(frozen=True, slots=True)
class RecipientPolicyViolationFailure:
    reason: str


@dataclass(frozen=True, slots=True)
class AuditWriteFailure:
    reason: str


@dataclass(frozen=True, slots=True)
class UnsupportedProtocolPayloadFailure:
    reason: str


GuardrailFailure: TypeAlias = (
    DetectorUnavailableFailure
    | DetectorTimeoutFailure
    | LowConfidenceDetectionFailure
    | DualCheckConflictFailure
    | UnlocatableSpanFailure
    | L4IsolationFailure
    | ForgedInternalContextFailure
    | LocalOnlyViolationFailure
    | RecipientPolicyViolationFailure
    | AuditWriteFailure
    | UnsupportedProtocolPayloadFailure
)


class DetectorExecutionError(RuntimeError):
    def __init__(self, message: str, *, code: str = "detector_unavailable", detector: str = "presidio") -> None:
        super().__init__(message)
        self.code = code
        self.detector = detector


class RecipientPolicyViolationError(ValueError):
    def __init__(self, message: str, *, code: str = "recipient_policy_violation") -> None:
        super().__init__(message)
        self.code = code


def describe_guardrail_failure(failure: GuardrailFailure) -> tuple[int, str, str, str]:
    match failure:
        case DetectorUnavailableFailure(reason=reason, detector=detector):
            return 400, "detector_unavailable", "paused", f"{detector} unavailable: {reason}"
        case DetectorTimeoutFailure(reason=reason, detector=detector):
            return 400, "detector_timeout", "paused", f"{detector} timed out: {reason}"
        case LowConfidenceDetectionFailure(entity_type=entity_type, score=score, threshold=threshold):
            return (
                400,
                "low_confidence_detection",
                "paused",
                f"Low-confidence {entity_type} score {score:.2f} below {threshold:.2f}",
            )
        case DualCheckConflictFailure(reason=reason, field_path=field_path):
            prefix: Final = f"{field_path}: " if field_path else ""
            return 400, "dual_check_conflict", "paused", f"{prefix}{reason}"
        case UnlocatableSpanFailure(entity_type=entity_type, surface=surface):
            suffix: Final = f" ({surface})" if surface else ""
            return 400, "unlocatable_span", "paused", f"Unlocatable semantic span for {entity_type}{suffix}"
        case L4IsolationFailure(reason=reason):
            return 400, "l4_isolation_failed", "paused", reason
        case ForgedInternalContextFailure(reason=reason):
            return 403, "forged_internal_context", "blocked", reason
        case LocalOnlyViolationFailure(reason=reason):
            return 403, "local_only_violation", "blocked", reason
        case RecipientPolicyViolationFailure(reason=reason):
            return 403, "recipient_policy_violation", "blocked", reason
        case AuditWriteFailure(reason=reason):
            return 400, "audit_write_failed", "paused", reason
        case UnsupportedProtocolPayloadFailure(reason=reason):
            return 400, "unsupported_protocol_payload", "paused", reason
        case _:
            assert_never(failure)


def raise_guardrail_blocked(failure: GuardrailFailure) -> Never:
    http_status, code, status, message = describe_guardrail_failure(failure)
    raise HTTPException(
        status_code=http_status,
        detail={
            "error": "Violated guardrail policy",
            "code": code,
            "status": status,
            "reason": message,
            "guardrail": "local_presidio",
        },
    )
