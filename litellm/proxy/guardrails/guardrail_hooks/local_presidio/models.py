from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol, TypeAlias

# Bound the text scanned for privacy independently of model and billing limits.
MAX_CHAT_CHARS: Final = 1_200_000
MAX_ARGUMENT_CHARS: Final = 200_000
MAX_TOOL_CALLS: Final = 128

PrivacyNotice: TypeAlias = Mapping[str, object]
SpanTuple: TypeAlias = tuple[int, int, str, float]
BoundingBox: TypeAlias = tuple[float, float, float, float]
OcrWordBox: TypeAlias = tuple[int, int, BoundingBox]
ReplacementEdit: TypeAlias = tuple[int, int, str]
SpanDecision: TypeAlias = Literal["allow", "anonymize", "redact"]
DecisionState: TypeAlias = Literal["allow_raw", "allow_transformed", "paused"]


@dataclass(frozen=True, slots=True)
class PatternSpec:
    name: str
    regex: str
    score: float


@dataclass(frozen=True, slots=True)
class DetectedEntity:
    start: int
    end: int
    entity_type: str
    score: float
    lexicon_validated: bool = False
    context_validated: bool = False


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    words: tuple[OcrWordBox, ...]

    def __init__(self, text: str, words: Sequence[OcrWordBox]) -> None:
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "words", tuple(words))


@dataclass(slots=True)
class TextSegment:
    role: str
    text: str
    setter: Callable[[str], None] | None
    analyze: bool
    lang: str = "en"
    spans: tuple[SpanTuple, ...] = ()
    msg_index: int = -1
    field_path: str = ""
    dialogue: bool = False


@dataclass(frozen=True, slots=True)
class SemanticSpan:
    start: int
    end: int
    entity_type: str
    score: float
    decision: SpanDecision = "anonymize"
    matched_text: str = ""
    source: str = "semantic_classifier"


@dataclass(frozen=True, slots=True)
class SemanticCheckResult:
    payload_version: str
    complete: bool
    spans: tuple[SemanticSpan, ...]
    classifier_id: str = "local_contextual"


@dataclass(frozen=True, slots=True)
class GuardrailAuditRecord:
    request_id: str
    protocol: str
    payload_version: str
    session_scope_hash: str
    recipient_id: str
    region: str
    no_retention: bool
    local_only: bool
    rule_span_count: int
    semantic_span_count: int
    decision: str
    blocked_code: str = ""
    created_at: float = 0.0


@dataclass(slots=True)
class ImageJob:
    msg_index: int
    part: dict[str, object]  # mutable-ok: message content part dict mutated in place with redacted data URL
    raw: bytes | None = None
    lines: tuple[OcrLine, ...] | None = None
    edits: tuple[tuple[OcrLine, tuple[ReplacementEdit, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class PrivacyPolicyReceipt:
    decision_state: DecisionState
    policy_version: str
    applied_actions: tuple[str, ...]
    triggered_field_paths: tuple[str, ...]
    reason_code: str = "ok"
    ui_restore_authorized: bool = True
    tool_restore_authorized: bool = True
    recipient_id: str = ""

    def to_dict(self) -> dict[str, object]:  # mutable-ok: serializes receipt for response payloads
        return {
            "decision_state": self.decision_state,
            "policy_version": self.policy_version,
            "applied_actions": list(self.applied_actions),
            "triggered_field_paths": list(self.triggered_field_paths),
            "reason_code": self.reason_code,
            "ui_restore_authorized": self.ui_restore_authorized,
            "tool_restore_authorized": self.tool_restore_authorized,
            "recipient_id": self.recipient_id,
        }


class RestoreMap(dict[str, str]):
    notice: str
    allow_tool_restore: bool
    allow_ui_restore: bool
    receipt: PrivacyPolicyReceipt | None

    def __init__(
        self,
        mapping: Mapping[str, str] | None = None,
        *,
        notice: str = "",
        reply_filter: Callable[[str], str] | None = None,
        privacy_notice: PrivacyNotice | None = None,
        allow_tool_restore: bool = True,
        allow_ui_restore: bool = True,
        receipt: PrivacyPolicyReceipt | None = None,
    ) -> None:
        super().__init__(mapping or {})
        self.notice = notice
        self.reply_filter = reply_filter
        self.privacy_notice = privacy_notice
        self.allow_tool_restore = allow_tool_restore
        self.allow_ui_restore = allow_ui_restore
        self.receipt = receipt


class RecognizerResultProtocol(Protocol):
    @property
    def start(self) -> int: ...

    @property
    def end(self) -> int: ...

    @property
    def entity_type(self) -> str: ...

    @property
    def score(self) -> float: ...


class AnalyzerProtocol(Protocol):
    def analyze(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches presidio AnalyzerEngine.analyze signature
    ) -> Sequence[RecognizerResultProtocol]: ...


class GenderDetectorProtocol(Protocol):
    def get_gender(self, name: str) -> str: ...


class ModelReplacementProviderProtocol(Protocol):
    @property
    def timeout_seconds(self) -> float: ...

    async def generate(
        self,
        items: Sequence[Mapping[str, str]],
        existing_mappings: Sequence[Mapping[str, str]],
    ) -> Mapping[str, str]: ...


class OcrBackendProtocol(Protocol):
    def __call__(self, image: object, /) -> Sequence[OcrLine]: ...


class SemanticClassifierProtocol(Protocol):
    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult: ...


class AuditSinkProtocol(Protocol):
    async def write_pre_call_audit(self, record: GuardrailAuditRecord) -> None: ...


class PdfRendererProtocol(Protocol):
    def __call__(self, pdf_bytes: bytes, page_index: int, /) -> bytes: ...
