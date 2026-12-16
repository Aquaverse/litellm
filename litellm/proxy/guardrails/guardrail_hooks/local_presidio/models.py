from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias

SpanTuple: TypeAlias = tuple[int, int, str, float]
BoundingBox: TypeAlias = tuple[float, float, float, float]
OcrWordBox: TypeAlias = tuple[int, int, BoundingBox]
ReplacementEdit: TypeAlias = tuple[int, int, str]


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


@dataclass(slots=True)
class ImageJob:
    msg_index: int
    part: dict[str, object]  # mutable-ok: message content part dict mutated in place with redacted data URL
    raw: bytes | None = None
    lines: tuple[OcrLine, ...] | None = None
    edits: tuple[tuple[OcrLine, tuple[ReplacementEdit, ...]], ...] = ()


class RestoreMap(dict[str, str]):
    notice: str
    notice_turn: tuple[str, str, frozenset[bytes]] | None
    allow_tool_restore: bool

    def __init__(
        self,
        mapping: Mapping[str, str] | None = None,
        *,
        notice: str = "",
        notice_turn: tuple[str, str, frozenset[bytes]] | None = None,
        allow_tool_restore: bool = True,
    ) -> None:
        super().__init__(mapping or {})
        self.notice = notice
        self.notice_turn = notice_turn
        self.allow_tool_restore = allow_tool_restore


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
