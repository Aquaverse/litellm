"""Packing of dialogue messages for the remote analyzer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.caching.dual_cache import DualCache

from .analysis_cache import AnalysisCache, OnnxAnalysis
from .detector_metrics import cache_hit
from .input_sources import InputRanges
from .models import DetectedEntity, SpanTuple
from .recognizers import (
    PiiDetector,
    catalog_metadata_ranges,
)

if TYPE_CHECKING:
    from .attachment_vision import PageBatch
    from .privacy import Category

SHORT_DIALOGUE_CHARS: Final = 384


@dataclass(frozen=True, slots=True)
class ManagedSession:
    digest: str | None
    cache: DualCache | None = None


@dataclass(frozen=True, slots=True)
class ScanContext:
    pending_pages: PageBatch | None = None
    visual: Mapping[int, tuple[SpanTuple, ...]] = field(default_factory=dict[int, tuple[SpanTuple, ...]])
    session: ManagedSession | None = None
    symbols: frozenset[int] = frozenset()
    numeric_call_ids: frozenset[int] = frozenset()
    local_fields: frozenset[int] = frozenset()
    trusted: frozenset[int] = frozenset()
    instructions: frozenset[int] = frozenset()
    dialogue: frozenset[int] = frozenset()
    completed_tool_turns: frozenset[int] = frozenset()
    users: frozenset[int] = frozenset()
    input_ranges: Mapping[int, InputRanges] = field(default_factory=dict[int, InputRanges])
    notice_users: frozenset[int] = frozenset()
    tool_inputs: frozenset[int] = frozenset()
    acknowledgements: frozenset[int] = frozenset()
    blocked_pages: tuple[Category, ...] = ()
    ocr_fields: range = range(0)
    ocr_ranges: Mapping[int, InputRanges] = field(default_factory=dict[int, InputRanges])
    unreadable_image: bool = False
    login_fields: frozenset[int] = frozenset()


class _Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)
    tools: Mapping[str, frozenset[str]]


@lru_cache(maxsize=1)
def _catalog() -> _Catalog:
    try:
        return _Catalog.model_validate_json(Path(__file__).with_name("gateway_static.json").read_bytes())
    except (OSError, ValidationError):
        return _Catalog(tools={})


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def trusted_tool(name: str, description: str | None, parameters: object) -> bool:
    expected: Final = _catalog().tools.get(name)
    if not expected:
        return False
    payload: Final = json.dumps((description, parameters), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _digest(payload) in expected


@dataclass(frozen=True, slots=True)
class _Piece:
    field: str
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
        hits = rows.setdefault(piece.field, [])
        while cursor < len(spans) and spans[cursor].start < end:
            span = spans[cursor]
            if not start <= span.start < span.end <= end:
                return {}  # Ambiguous separator. Recheck the original fields independently.
            hits.append(replace(span, start=span.start - start, end=span.end - start))
            cursor += 1
    if cursor != len(spans):
        return {}
    return {text: OnnxAnalysis(cached=tuple(hits)) for text, hits in rows.items()}


def pack_short_dialogue(texts: tuple[str, ...], detector: PiiDetector) -> Mapping[str, OnnxAnalysis]:
    limit: Final = min(SHORT_DIALOGUE_CHARS, detector.config.remote_analyzer_chunk_chars)
    results: Final[dict[str, OnnxAnalysis]] = {}  # mutable-ok: collect unambiguous per-message rows across batches
    batch: Final[dict[str, str]] = {}  # mutable-ok: bounded batch of uncached dialogue
    size = 0  # rebind-ok: character count including separators

    def flush() -> None:
        if len(batch) > 1:
            rows: Final = dialogue_analyses(batch, detector, None, frozenset())
            results.update((text, row) for text, row in rows.items() if row.cached is not None)
        batch.clear()

    for text in texts:
        if len(text) > limit:
            continue
        if batch and size + 2 + len(text) > limit:
            flush()
            size = 0
        size += len(text) + (2 if batch else 0)
        batch[text] = text
    flush()
    return results


def dialogue_analyses(
    fields: Mapping[str, str],
    detector: PiiDetector,
    history: AnalysisCache | None,
    acknowledgements: frozenset[str],
) -> Mapping[str, OnnxAnalysis]:
    # Keep derived rows separate from standalone chunks, including tool results and mandatory scans.
    keys: Final = {
        text: history.cache_key(_digest(sample)) + ":dialogue:v2" for text, sample in fields.items() if history
    }
    # A long conversation may previously have been scanned one message at a time.
    standalone: Final = {
        text: history.cache_key(sample)
        for text, sample in fields.items()
        if history and len(sample) <= detector.config.remote_analyzer_chunk_chars
    }
    hits: Final[Mapping[str, tuple[DetectedEntity, ...]]] = (
        history.load_chunks((*keys.values(), *standalone.values())) if history else {}
    )
    results: Final[dict[str, OnnxAnalysis]] = {  # mutable-ok: add successful cold scans to prior message hits
        text: OnnxAnalysis(cached=hits[key]) for text, key in keys.items() if key in hits
    }
    cache_hit("onnx", count=len(results))
    for text, key in standalone.items():
        if text not in results and key in hits:
            results[text] = OnnxAnalysis(chunks=history, prefetched=(key, hits[key]))
    if results:
        for text in acknowledgements.intersection(fields):
            results.setdefault(text, OnnxAnalysis(cached=()))
    pieces: Final = tuple(_Piece(text, sample) for text, sample in fields.items() if text not in results)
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
        return {**results, **{p.field: OnnxAnalysis(chunks=history) for p in pieces}}
    if history and len(spans) <= 128:
        for text, analysis in fresh.items():
            if analysis.cached is not None:
                history.save_chunk(keys[text], analysis.cached)
    results.update(fresh)
    return results
