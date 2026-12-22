"""Request-local packing of opted-in tool definitions for the remote analyzer."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Final

from litellm.caching.dual_cache import DualCache
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import AnalysisCache, OnnxAnalysis
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, catalog_metadata_ranges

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
        spans = detector.analyze_tool_fields(joined, history)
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
