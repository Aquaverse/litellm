"""Literal matches in normalized copies with source offsets for safe replacement."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

_CLUSTER: Final = re.compile(r".(?:[\u0300-\u036f\u3099\u309a\uff9e\uff9f]*)", re.DOTALL)


@dataclass(frozen=True, slots=True)
class SearchText:
    text: str
    offsets: tuple[tuple[int, int], ...]

    @classmethod
    def from_text(cls, original: str) -> SearchText:
        def units() -> Iterator[tuple[str, tuple[int, int]]]:
            for m in _CLUSTER.finditer(original):
                for c in unicodedata.normalize("NFKC", m[0]).casefold():
                    if c not in (" ", "\t", "\u200b", "\ufeff"):
                        yield c, m.span()

        chars: Final = tuple(units())
        return cls("".join(c for c, _ in chars), tuple(offset for _, offset in chars))

    def matches(self, word: str) -> Iterator[tuple[int, int]]:
        key: Final = self.from_text(word).text
        if not key:
            return
        short: Final = len(key) <= 3 and key.isascii() and key.isalnum()
        index = self.text.find(key)  # rebind-ok: next overlapping occurrence
        while index >= 0:
            right = index + len(key)
            left_bound = (
                index == 0
                or self.offsets[index - 1][1] < self.offsets[index][0]
                or not self.text[index - 1].isascii()
                or not self.text[index - 1].isalnum()
            )
            right_bound = (
                right == len(self.text)
                or self.offsets[right - 1][1] < self.offsets[right][0]
                or not self.text[right].isascii()
                or not self.text[right].isalnum()
            )
            if not short or (left_bound and right_bound):
                yield self.offsets[index][0], self.offsets[right - 1][1]
            index = self.text.find(key, index + 1)
