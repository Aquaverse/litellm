"""Request-local byte framing for the streaming privacy restorer."""

from __future__ import annotations

import codecs
import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Final

_LOG: Final = logging.getLogger(__name__)
_MAX_PARTIAL: Final = 8 * 1024 * 1024


def _incomplete(record: bytearray) -> bool:
    if not record:
        return False
    if b"data:".startswith(record):
        return True
    if not record.startswith((b"data:", b"{", b"[")):
        return False
    if not record.rstrip().endswith((b"}", b"]")):
        return True
    payload: Final = record.removeprefix(b"data:").strip()
    if payload == b"[DONE]":
        return False
    try:
        json.loads(payload)
    except ValueError:
        return True
    return False


@dataclass(slots=True)
class StreamBytes:
    decoder: codecs.IncrementalDecoder = field(default_factory=codecs.getincrementaldecoder("utf-8"))
    pending: bytearray = field(default_factory=bytearray)

    def feed(self, data: bytes, *, final: bool = False) -> str:
        # Match the provider stream's decode failure contract without exposing raw bytes.
        result: Final = self._decode(data, final=final)
        if isinstance(result, ValueError):
            raise result
        return result

    def _decode(self, data: bytes, *, final: bool) -> str | ValueError:
        # Don't feed a partial SSE line into the raw fallback or split a JSON escape.
        self.pending.extend(data)
        cut: Final = self.pending.rfind(b"\n") + 1
        if len(self.pending) - cut > _MAX_PARTIAL:
            return ValueError("Streaming privacy record exceeds the size limit")
        partial: Final = _incomplete(self.pending[cut:] if cut else self.pending)
        if partial and final and self.pending.strip().startswith(b"data:"):
            return ValueError("Incomplete streaming privacy event")
        end: Final = cut if not final and partial else len(self.pending)
        block: Final = bytes(self.pending[:end])
        del self.pending[:end]
        try:
            return self.decoder.decode(block, final=final)
        except UnicodeDecodeError:
            _LOG.warning("stream_utf8 stage=before_restore malformed=true final=%s bytes=%d", final, len(block))
            return UnicodeDecodeError("utf-8", b"", 0, 0, "invalid streaming UTF-8")


async def provider_lines(source: AsyncIterator[str | bytes]) -> AsyncIterator[str]:
    """Keep one choice event per restore pass even when HTTP reads coalesce."""
    stream: Final = StreamBytes()
    async for chunk in source:
        text = stream.feed(chunk if isinstance(chunk, bytes) else chunk.encode())
        if not text:
            continue
        start = 0  # rebind-ok: retain the original delimiters on each event
        for match in re.finditer(r"\n(?=[^\r\n])", text):
            yield text[start : match.end()]
            start = match.end()
        if text[start:]:
            yield text[start:]
    if tail := stream.feed(b"", final=True):
        yield tail
