"""Exercise the transport without loading the proxy or a native PII model."""

import asyncio
import importlib.util
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

src = Path(__file__).resolve().parents[5] / "litellm/proxy/guardrails/guardrail_hooks/local_presidio/stream_bytes.py"
spec = importlib.util.spec_from_file_location("pepio_bytes", src)
assert spec and spec.loader
transport = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = transport
try:
    spec.loader.exec_module(transport)
finally:
    del sys.modules[spec.name]


def test_stream_every_boundary() -> None:
    text = 'data: {"choices":[{"delta":{"content":"中文🙂"}}]}\r\n\r\ndata: [DONE]\n\n'
    raw = text.encode()

    async def run(cut: int) -> None:
        async def source() -> AsyncIterator[bytes]:
            yield raw[:cut]
            yield raw[cut:]

        events = [x async for x in transport.provider_lines(source())]
        assert "".join(events) == text
        assert all(event.count("data:") <= 1 for event in events)

    for i in range(len(raw) + 1):
        asyncio.run(run(i))


def test_interleaved_streams_and_incomplete_end() -> None:
    first, second = transport.StreamBytes(), transport.StreamBytes()
    assert first.feed(b"\xe8\xaf") == ""
    assert second.feed("中文".encode()) == "中文"
    assert first.feed(b"\x95") == "试"
    first.feed(b"\xe8")
    with pytest.raises(UnicodeDecodeError):
        first.feed(b"", final=True)
    assert second.feed(b'data: {"choices":') == ""
    with pytest.raises(ValueError, match="Incomplete"):
        second.feed(b"", final=True)


def test_stop_then_partial_usage_and_keepalive() -> None:
    async def source() -> AsyncIterator[str | bytes]:
        yield b'data: {"choices":[{"finish_reason":"stop"}]}\n\n: keepalive\n\ndata: {"us'
        yield 'age":{}}\n\ndata: [DO'
        yield b"NE]\n\n"

    async def run() -> None:
        events = [x async for x in transport.provider_lines(source())]
        assert events == [
            'data: {"choices":[{"finish_reason":"stop"}]}\n\n',
            ": keepalive\n\n",
            'data: {"usage":{}}\n\n',
            "data: [DONE]\n\n",
        ]

    asyncio.run(run())
