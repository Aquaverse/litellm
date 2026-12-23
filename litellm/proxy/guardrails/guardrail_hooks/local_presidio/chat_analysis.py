"""Packing of opted-in desktop messages and tool definitions for the remote analyzer."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.caching.dual_cache import DualCache

from .analysis_cache import AnalysisCache, OnnxAnalysis
from .models import DetectedEntity
from .recognizers import (
    PiiDetector,
    catalog_metadata_ranges,
    iter_non_metadata_intervals,
)

_SCHEMA_WORDS: Final = frozenset(
    (
        "type",
        "properties",
        "items",
        "required",
        "description",
        "additionalProperties",
        "object",
        "string",
        "number",
        "integer",
        "array",
        "boolean",
        "enum",
        "null",
    )
)


@dataclass(frozen=True, slots=True)
class ManagedSession:
    digest: str | None
    cache: DualCache | None = None
    tool_digest: str | None = None


@dataclass(frozen=True, slots=True)
class ScanContext:
    session: ManagedSession | None = None
    symbols: frozenset[int] = frozenset()
    definitions: range = range(0)
    trusted: frozenset[int] = frozenset()
    instructions: frozenset[int] = frozenset()
    dialogue: frozenset[int] = frozenset()
    users: frozenset[int] = frozenset()
    notice_users: frozenset[int] = frozenset()
    tool_inputs: frozenset[int] = frozenset()
    acknowledgements: frozenset[int] = frozenset()


class _Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)
    instructions: frozenset[str]
    tools: Mapping[str, frozenset[str]]
    file_delivery: tuple[str, str] | None = None


@lru_cache(maxsize=1)
def _catalog() -> _Catalog:
    try:
        return _Catalog.model_validate_json(Path(__file__).with_name("gateway_static.json").read_bytes())
    except (OSError, ValidationError):
        return _Catalog(instructions=frozenset(), tools={})


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def trusted_tool(name: str, description: str | None, parameters: object) -> bool:
    expected: Final = _catalog().tools.get(name)
    if not expected:
        return False
    payload: Final = json.dumps((description, parameters), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _digest(payload) in expected


# Only the build identifier varies in a bundled location. The entire line, including
# the skill path, must still match a fingerprint from the reviewed OpenClaw checkout.
_BUILD: Final = re.compile(
    r"(?<=^    <location>~/\.askpepio/runtime/)"
    r"[0-9]{4}\.[0-9]{1,2}\.[0-9]{1,2}-[0-9a-f]{12}-[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}\.[0-9]{3}Z"
    r"(?=/lib/node_modules/openclaw/)"
)


def _instruction_ranges(text: str) -> Iterator[tuple[int, int]]:
    known: Final = _catalog()
    for match in re.finditer(r"(?m)^[^\r\n]+", text):
        line = match.group()
        if _digest(_BUILD.sub("{build}", line)) in known.instructions:
            yield match.span()
        elif known.file_delivery and line.startswith("When delivering a file "):
            left, right = line.find('"'), line.rfind('"')
            if 0 < left < right and (_digest(line[:left]), _digest(line[right + 1 :])) == known.file_delivery:
                yield match.start(), match.start() + left
                yield match.start() + right + 1, match.end()


def static_lines(text: str) -> tuple[tuple[int, int], ...]:
    return tuple(_instruction_ranges(text))


def tool_analyses(
    fields: Mapping[str, str], detector: PiiDetector, history: AnalysisCache | None
) -> Mapping[str, OnnxAnalysis]:
    known: Final = {text: OnnxAnalysis(cached=()) for text in fields if text in _SCHEMA_WORDS}
    pieces: Final = tuple(
        _Piece(text, 0, sample)
        for text, sample in fields.items()
        if text not in known
        and len(sample) <= detector.config.remote_analyzer_chunk_chars
        and sample.strip()
        and not catalog_metadata_ranges(sample)
    )
    if len(pieces) < 2:
        return known
    joined: Final = "\n\n".join(p.content for p in pieces)
    if catalog_metadata_ranges(joined):
        return known
    # Send distinct fields through the analyzer's bounded chunk scheduler. It can then pack whole fields,
    # rescan ambiguous spans at separators and run independent chunks concurrently under one deadline.
    separators: Final = tuple((end, end + 2) for _, end in _offsets(pieces[:-1]))
    spans: Final = detector.analyze_packed_fields(joined, history, excluded=separators)
    return {**known, **_unpack(pieces, spans)} if spans is not None else known


@dataclass(frozen=True, slots=True)
class _Piece:
    field: str
    offset: int
    content: str


def _offsets(pieces: tuple[_Piece, ...]) -> Iterator[tuple[int, int]]:
    start = 0  # rebind-ok: cursor in the packed ONNX input
    for piece in pieces:
        end = start + len(piece.content)
        yield start, end
        start = end + 2


def _unpack(pieces: tuple[_Piece, ...], spans: tuple[DetectedEntity, ...]) -> Mapping[str, OnnxAnalysis]:
    rows: Final[dict[str, list[DetectedEntity]]] = {}  # mutable-ok: reconstruct original message offsets
    cursor = 0  # rebind-ok: merge the analyzer's sorted spans with the ordered fields in one pass
    for piece, (start, end) in zip(pieces, _offsets(pieces), strict=True):
        shift = piece.offset - start
        hits = rows.setdefault(piece.field, [])
        while cursor < len(spans) and spans[cursor].start < end:
            span = spans[cursor]
            if not start <= span.start < span.end <= end:
                return {}  # Ambiguous separator. Recheck the original fields independently.
            hits.append(replace(span, start=span.start + shift, end=span.end + shift))
            cursor += 1
    if cursor != len(spans):
        return {}
    return {text: OnnxAnalysis(cached=tuple(hits)) for text, hits in rows.items()}


def _pieces(
    fields: Mapping[str, str],
    exclusions: Mapping[str, tuple[tuple[int, int], ...]],
    cached: Mapping[str, OnnxAnalysis],
) -> Iterator[_Piece]:
    for text, sample in fields.items():
        if text not in cached:
            for start, end in iter_non_metadata_intervals(sample, exclusions.get(text, ())):
                yield _Piece(text, start, sample[start:end])


def _repeated_body(text: str, spans: tuple[DetectedEntity, ...]) -> tuple[str, OnnxAnalysis] | None:
    body, _, runtime = text.rpartition("\n\n")
    if not body.strip() or not runtime.startswith("Runtime: agent=") or " | session=" not in runtime:
        return None
    if "\n" in runtime or any(s.start < len(body) + 2 and s.end > len(body) for s in spans):
        return None
    return body, OnnxAnalysis(cached=tuple(s for s in spans if s.end <= len(body)))


def dialogue_analyses(
    fields: Mapping[str, str],
    exclusions: Mapping[str, tuple[tuple[int, int], ...]],
    detector: PiiDetector,
    history: AnalysisCache | None,
    users: frozenset[str],
    acknowledgements: frozenset[str],
) -> Mapping[str, OnnxAnalysis]:
    # Keep derived rows separate from standalone chunks, including tool results and mandatory scans.
    # Include the exclusions so the same text in a different role cannot reuse a partial scan.
    keys: Final = {
        text: history.cache_key(_digest(sample) + repr(exclusions.get(text, ()))) + ":dialogue:v1"
        for text, sample in fields.items()
        if history
    }
    results: Final[dict[str, OnnxAnalysis]] = {  # mutable-ok: add successful cold scans to prior message hits
        text: OnnxAnalysis(cached=cached)
        for text, key in keys.items()
        if history and (cached := history.load_chunk(key)) is not None
    }
    if results:
        # Only reuse the visible first turn while its full, checked message is still present.
        # A new body/Runtime combination always needs a joint scan for cross-boundary entities.
        for text, row in tuple(results.items()):
            if text not in users or fields[text] != text or row.cached is None:
                continue
            repeat = _repeated_body(text, row.cached)
            if repeat and repeat[0] in users and fields.get(repeat[0]) == repeat[0]:
                results.setdefault(*repeat)
        for text in acknowledgements.intersection(fields):
            results.setdefault(text, OnnxAnalysis(cached=()))
    pieces: Final = tuple(_pieces(fields, exclusions, results))
    if not pieces or sum(len(p.content) + 2 for p in pieces) - 2 > detector.config.remote_analyzer_chunk_chars:
        return results
    joined: Final = "\n\n".join(p.content for p in pieces)
    if catalog_metadata_ranges(joined):
        return results
    spans: Final = detector.analyze_packed_fields(joined, history)
    if spans is None:
        return results
    fresh: Final = _unpack(pieces, spans)
    if not fresh:
        # Dropping the exclusions also prevents rejoining the same two fragments of a single message.
        return {**results, **{p.field: OnnxAnalysis(chunks=history) for p in pieces}}
    if history and len(spans) <= 128:
        for text, analysis in fresh.items():
            if analysis.cached is not None:
                history.save_chunk(keys[text], analysis.cached)
    results.update(fresh)
    return results
