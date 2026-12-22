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
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import AnalysisCache, OnnxAnalysis
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import DetectedEntity
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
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
    digest: str
    cache: DualCache | None = None


@dataclass(frozen=True, slots=True)
class ScanContext:
    session: ManagedSession | None = None
    definitions: range = range(0)
    trusted: frozenset[int] = frozenset()
    instructions: frozenset[int] = frozenset()
    dialogue: frozenset[int] = frozenset()


class _Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)
    instructions: frozenset[str]
    tools: Mapping[str, frozenset[str]]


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


def static_lines(text: str) -> tuple[tuple[int, int], ...]:
    known: Final = _catalog().instructions
    return tuple(
        m.span() for m in re.finditer(r"(?m)^[^\r\n]+", text) if _digest(_BUILD.sub("{build}", m.group())) in known
    )


def _groups(fields: Mapping[str, str], limit: int) -> Iterator[tuple[str, ...]]:
    pending: Final[list[str]] = []  # mutable-ok: flush a bounded group in definition order
    length = 0  # rebind-ok: packed character count including separators
    for text, sample in fields.items():
        if text in _SCHEMA_WORDS or not sample.strip() or len(sample) > limit:
            continue
        if catalog_metadata_ranges(sample):
            continue
        if pending and length + len(sample) > limit:
            yield tuple(pending)
            pending.clear()
            length = 0
        pending.append(text)
        length += len(sample) + 2
    if pending:
        yield tuple(pending)


def tool_analyses(
    fields: Mapping[str, str], detector: PiiDetector, history: AnalysisCache | None
) -> Mapping[str, OnnxAnalysis]:
    results: Final[dict[str, OnnxAnalysis]] = {  # mutable-ok: map packed offsets to individual fields
        text: OnnxAnalysis(cached=()) for text in fields if text in _SCHEMA_WORDS
    }
    for group in _groups(fields, detector.config.remote_analyzer_chunk_chars):
        if len(group) == 1:
            continue
        joined = "\n\n".join(fields[text] for text in group)
        if catalog_metadata_ranges(joined):
            continue
        spans = detector.analyze_packed_fields(joined, history)
        if spans is None:
            continue
        start = 0
        for name in group:
            end = start + len(name)
            overlaps = tuple(s for s in spans if s.start < end and s.end > start)
            # A match crossing a separator requires an independent scan of each affected field.
            if all(start <= s.start < s.end <= end for s in overlaps):
                results[name] = OnnxAnalysis(
                    cached=tuple(replace(s, start=s.start - start, end=s.end - start) for s in overlaps)
                )
            start = end + 2
    return results


@dataclass(frozen=True, slots=True)
class _Piece:
    field: str
    offset: int
    content: str


def _unpack(pieces: tuple[_Piece, ...], spans: tuple[DetectedEntity, ...]) -> Mapping[str, OnnxAnalysis]:
    rows: Final[dict[str, list[DetectedEntity]]] = {}  # mutable-ok: reconstruct original message offsets
    start = 0  # rebind-ok: cursor in the packed ONNX input
    for piece in pieces:
        end = start + len(piece.content)
        shift = piece.offset - start
        rows.setdefault(piece.field, []).extend(
            replace(s, start=s.start + shift, end=s.end + shift) for s in spans if start <= s.start < s.end <= end
        )
        start = end + 2
    # A span on or across a separator is ambiguous. Recheck the original fields independently.
    if sum(map(len, rows.values())) != len(spans):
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


def dialogue_analyses(
    fields: Mapping[str, str],
    exclusions: Mapping[str, tuple[tuple[int, int], ...]],
    detector: PiiDetector,
    history: AnalysisCache | None,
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
