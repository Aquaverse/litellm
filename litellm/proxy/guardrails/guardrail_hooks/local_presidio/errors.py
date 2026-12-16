from __future__ import annotations

from collections.abc import Sequence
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


@dataclass(frozen=True, slots=True)
class PolicyRelaxationFailure:
    reason: str
    field_path: str = ""
    policy_version: str = ""


@dataclass(frozen=True, slots=True)
class TaskFidelityPausedFailure:
    reason: str
    field_path: str = ""
    policy_version: str = ""


@dataclass(frozen=True, slots=True)
class UnsupportedModalityFailure:
    modality: str
    attachment_id: str = ""
    policy_version: str = ""


@dataclass(frozen=True, slots=True)
class PdfInspectionFailure:
    code: str
    reason: str
    attachment_id: str = ""
    page: int = 0
    policy_version: str = ""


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
    | PolicyRelaxationFailure
    | TaskFidelityPausedFailure
    | UnsupportedModalityFailure
    | PdfInspectionFailure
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


def _describe_wave1_failure(
    failure: (PolicyRelaxationFailure | TaskFidelityPausedFailure | UnsupportedModalityFailure | PdfInspectionFailure),
) -> tuple[int, str, str, str]:
    match failure:
        case PolicyRelaxationFailure(reason=reason):
            return 403, "policy_relaxation_blocked", "paused", reason
        case TaskFidelityPausedFailure(reason=reason):
            return 400, "task_fidelity_paused", "paused", reason
        case UnsupportedModalityFailure(modality=modality):
            return 400, "unsupported_modality", "paused", f"Unsupported attachment modality: {modality}"
        case PdfInspectionFailure(code=code, reason=reason):
            return 400, code, "paused", reason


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
        case (
            PolicyRelaxationFailure()
            | TaskFidelityPausedFailure()
            | UnsupportedModalityFailure()
            | PdfInspectionFailure()
        ):
            return _describe_wave1_failure(failure)
        case _:
            assert_never(failure)


def _failure_context(
    failure: GuardrailFailure,
    *,
    policy_version: str,
    field_paths: Sequence[str],
) -> tuple[str, tuple[str, ...], str, int]:
    match failure:
        case PolicyRelaxationFailure(field_path=fp, policy_version=pv):
            return pv or policy_version, tuple(field_paths) or ((fp,) if fp else ()), "", 0
        case TaskFidelityPausedFailure(field_path=fp, policy_version=pv):
            return pv or policy_version, tuple(field_paths) or ((fp,) if fp else ()), "", 0
        case DualCheckConflictFailure(field_path=fp):
            return policy_version, tuple(field_paths) or ((fp,) if fp else ()), "", 0
        case UnsupportedModalityFailure(attachment_id=aid, policy_version=pv):
            return pv or policy_version, tuple(field_paths), aid, 0
        case PdfInspectionFailure(attachment_id=aid, page=page, policy_version=pv):
            return pv or policy_version, tuple(field_paths), aid, page
        case _:
            return policy_version, tuple(field_paths), "", 0


def raise_guardrail_blocked(
    failure: GuardrailFailure,
    *,
    policy_version: str = "",
    field_paths: Sequence[str] = (),
) -> Never:
    http_status, code, status, message = describe_guardrail_failure(failure)
    eff_pv, eff_paths, attachment_id, page = _failure_context(
        failure, policy_version=policy_version, field_paths=field_paths
    )
    detail: Final[dict[str, object]] = {  # mutable-ok: structured HTTP error payload
        "error": "Violated guardrail policy",
        "code": code,
        "status": status,
        "decision_state": "paused",
        "reason": message,
        "guardrail": "local_presidio",
        "policy_version": eff_pv or "v1-default",
        "field_paths": list(eff_paths),
    }
    if attachment_id:
        detail["attachment_id"] = attachment_id
    if page > 0:
        detail["page"] = page
    raise HTTPException(status_code=http_status, detail=detail)
