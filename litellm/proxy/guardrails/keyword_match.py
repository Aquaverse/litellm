"""Literal matches in normalized copies with source offsets for safe replacement."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

_CLUSTER: Final = re.compile(r".(?:[\u0300-\u036f\u3099\u309a\uff9e\uff9f]*)", re.DOTALL)
_ONE_TO_ONE: Final = re.compile(r"[!-~\r\n\u3001\u3002\u4e00-\u9fff\uff01-\uff5e]*")


def literal_matches(text: str, key: str) -> Iterator[tuple[int, int]]:
    if not key:
        return
    index = text.find(key)  # rebind-ok: next overlapping occurrence
    while index >= 0:
        yield index, index + len(key)
        index = text.find(key, index + 1)


@dataclass(frozen=True, slots=True)
class SearchText:
    text: str
    offsets: tuple[tuple[int, int], ...]

    @classmethod
    def from_text(cls, original: str) -> SearchText:
        if _ONE_TO_ONE.fullmatch(original):
            return cls(unicodedata.normalize("NFKC", original).casefold(), ())

        def units() -> Iterator[tuple[str, tuple[int, int]]]:
            for m in _CLUSTER.finditer(original):
                for c in unicodedata.normalize("NFKC", m[0]).casefold():
                    if c not in (" ", "\t", "\u200b", "\ufeff"):
                        yield c, m.span()

        chars: Final = tuple(units())
        return cls("".join(c for c, _ in chars), tuple(offset for _, offset in chars))

    def matches(self, word: str) -> Iterator[tuple[int, int]]:
        return self.matches_key(self.from_text(word).text)

    def matches_key(self, key: str) -> Iterator[tuple[int, int]]:
        short: Final = len(key) <= 3 and key.isascii() and key.isalnum()
        for left, right in literal_matches(self.text, key):
            if short and not (self._boundary(left) and self._boundary(right)):
                continue
            yield (self.offsets[left][0], self.offsets[right - 1][1]) if self.offsets else (left, right)

    def _boundary(self, pos: int) -> bool:
        if pos == 0 or pos == len(self.text):
            return True
        if self.offsets and self.offsets[pos - 1][1] < self.offsets[pos][0]:
            return True
        pair: Final = self.text[pos - 1 : pos + 1]
        return not (pair.isascii() and pair.isalnum())
