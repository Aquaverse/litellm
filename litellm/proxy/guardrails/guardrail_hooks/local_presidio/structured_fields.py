from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date
from typing import Final

from .models import DetectedEntity

_WIDTH: Final = str.maketrans("０１２３４５６７８９Ｘｘ＠．＋－", "0123456789Xx@.+-")
_SPACE: Final = r"[ \t\u00a0\u202f\u3000\u200b]"
_BREAK: Final = r"(?:\r\n|[\r\n\u2028])"
_FOLD: Final = rf"{_SPACE}{{0,4}}{_BREAK}{_SPACE}{{0,4}}"
_GAP: Final = rf"(?:{_SPACE}{{0,4}}|{_FOLD})"
_SEPARATOR: Final = rf"(?:{_SPACE}{{0,2}}[-—]{_SPACE}{{0,2}}|{_GAP})"
_ID: Final = re.compile(
    rf"(?<![A-Za-z0-9_])[1-9][0-9]{{5}}{_SEPARATOR}(?:18|19|20)[0-9]{{2}}"
    rf"{_GAP}[0-9]{{4}}{_SEPARATOR}[0-9]{{3}}[0-9Xx](?![A-Za-z0-9_])"
)
_MOBILE: Final = re.compile(
    rf"(?<![A-Za-z0-9_])(?:(?:\+?86|0086){_SEPARATOR})?1[3-9][0-9]{_SEPARATOR}"
    rf"[0-9]{{4}}{_SEPARATOR}[0-9]{{4}}(?![A-Za-z0-9_@])"
)
_EMAIL: Final = re.compile(r"[a-zA-Z0-9_%+-]+(?:\.[a-zA-Z0-9_%+-]+)*@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,63}")
_MAIL_GAP: Final = re.compile(rf"(?:{_FOLD}|{_SPACE}{{1,4}})")
_MAIL_START: Final = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9_%+-]")
_MAIL_END: Final = re.compile(r"(?![A-Za-z0-9_@]|\.[A-Za-z0-9])")
_WEIGHTS: Final = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)


def cn_check_digit(body: str) -> str:
    return "10X98765432"[sum(int(d) * w for d, w in zip(body, _WEIGHTS, strict=True)) % 11]


def _valid_id(compact: str) -> bool:
    try:
        date.fromisoformat(compact[6:14])
    except ValueError:
        return False
    return cn_check_digit(compact[:17]) == compact[-1].upper()


def _valid_layout(raw: str, kind: str) -> bool:
    lines: Final = re.split(_BREAK, raw)
    if kind == "PHONE_NUMBER":
        return len(lines) <= 2
    if len(lines) > 2 and tuple(len(part.strip()) for part in lines) != (6, 8, 4):
        return False
    return _valid_id(_compact_number(raw))


def formatted_numbers(text: str, *, mobile: bool, identity: bool) -> Iterator[DetectedEntity]:
    if not (mobile or identity) or not re.search(r"[０-９Ｘｘ＋－\r\n\u2028\u200b— \t\u00a0\u202f\u3000-]", text):
        return
    source: Final = text.translate(_WIDTH) if re.search("[０-９Ｘｘ＋－]", text) else text
    for enabled, kind, pattern in ((identity, "CN_ID_CARD", _ID), (mobile, "PHONE_NUMBER", _MOBILE)):
        if not enabled:
            continue
        for match in pattern.finditer(source):
            if _valid_layout(match[0], kind):
                yield DetectedEntity(*match.span(), kind, 1.0)


def _mailbox_end(source: str, start: int, target: str) -> int | None:
    cursor = start + 1  # rebind-ok: retain original offsets through the physical wrap
    for left, right in zip(target, target[1:]):
        if gap := _MAIL_GAP.match(source, cursor):
            if left not in ".@" and right not in ".@" and not re.search(_BREAK, gap[0]):
                return None
            cursor = gap.end()
        if not source.startswith(right, cursor):
            return None
        cursor += 1
    if _MAIL_END.match(source, cursor) and len(re.findall(_BREAK, source[start:cursor])) <= 1:
        return cursor
    return None


def folded_mailboxes(text: str, value: str) -> Iterator[tuple[int, int]]:
    target: Final = re.sub(_SPACE, "", value.translate(_WIDTH))
    if len(target) > 254 or not _EMAIL.fullmatch(target) or len(target.partition("@")[0]) > 64:
        return
    source: Final = text.translate(_WIDTH)
    for match in _MAIL_START.finditer(source):
        if match[0] == target[0] and (end := _mailbox_end(source, match.start(), target)):
            yield match.start(), end


def aligned_number(text: str, value: str, kind: str) -> Iterator[tuple[int, int]]:
    target: Final = _compact_number(value.translate(_WIDTH))
    for row in formatted_numbers(text, mobile=kind == "PHONE_NUMBER", identity=kind == "CN_ID_CARD"):
        if _compact_number(text[row.start : row.end].translate(_WIDTH)) == target:
            yield row.start, row.end


def _compact_number(value: str) -> str:
    return re.sub(r"[\s\u200b—-]", "", value)
