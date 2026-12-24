"""Validate OpenClaw input provenance against the final chat messages."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

InputRanges: TypeAlias = tuple[tuple[int, int], ...]


def without_ranges(ranges: InputRanges, excluded: InputRanges) -> Iterator[tuple[int, int]]:
    for start, end in ranges:
        cursor = start
        for left, right in excluded:
            if left >= end:
                break
            if right <= cursor:
                continue
            if cursor < left:
                yield cursor, left
            cursor = right
        if cursor < end:
            yield cursor, end


def session_choices(metadata: Mapping[str, object] | None) -> tuple[bool, bool] | None:
    if not metadata:
        return None
    body: Final = metadata.get("pii_replace_body")
    attachment: Final = metadata.get("pii_replace_attachment")
    return (body, attachment) if isinstance(body, bool) and isinstance(attachment, bool) else None


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    index: StrictInt
    sha256: str
    # Bound per-match range checks to the number of parts supported by a managed message.
    ranges: tuple[tuple[StrictInt, StrictInt], ...] = Field(max_length=64)


class _Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    version: StrictInt
    messages: tuple[_Message, ...] = Field(max_length=512)


def _validated_ranges(message: _Message, text: str) -> InputRanges | None:
    try:
        digest: Final = hashlib.sha256(text.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None
    if message.sha256 != digest:
        return None
    merged: Final[list[tuple[int, int]]] = []  # mutable-ok: combine contiguous user text before detection
    for start, end in message.ranges:
        if not 0 <= start < end <= len(text) or (merged and start < merged[-1][1]):
            return None
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def openclaw_input_ranges(
    metadata: Mapping[str, object] | None, user_texts: Mapping[int, str]
) -> Mapping[int, InputRanges]:
    raw: Final = metadata.get("openclaw_input") if metadata else None
    if raw is None:
        return {}
    try:
        data: Final = _Input.model_validate(raw)
    except ValidationError:
        return {}
    if data.version != 1 or len(data.messages) > len(user_texts):
        return {}
    indexes: Final = frozenset(entry.index for entry in data.messages)
    if len(indexes) != len(data.messages) or not indexes.issubset(user_texts):
        return {}
    return MappingProxyType(
        {
            entry.index: ranges
            for entry in data.messages
            if (ranges := _validated_ranges(entry, user_texts[entry.index])) is not None
        }
    )


def input_range_slice(ranges: InputRanges, offset: int, length: int) -> InputRanges:
    return tuple(
        (max(start - offset, 0), min(end - offset, length))
        for start, end in ranges
        if length and start < offset + length and end > offset
    )
