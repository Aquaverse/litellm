from __future__ import annotations

import re
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

_CODES: Final[ContextVar[frozenset[str]]] = ContextVar("gateway_placeholders", default=frozenset())
_CODE: Final = re.compile(r"\[([A-Z]+)_[0-9a-f]{20}_\d+\]")


@contextmanager
def gateway_placeholders(codes: Iterable[str]) -> Generator[None]:
    token: Final = _CODES.set(frozenset(codes))
    try:
        yield
    finally:
        _CODES.reset(token)


def analysis_parts(text: str) -> Iterator[str | tuple[str, int]]:
    codes: Final = _CODES.get()
    cursor = 0  # rebind-ok: track the start of each literal slice
    if codes and "[" in text:
        for match in _CODE.finditer(text):
            if match[0] in codes:
                yield text[cursor : match.start()]
                yield match[1], len(match[0])
                cursor = match.end()
    yield text[cursor:]
