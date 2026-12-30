"""Keep protected contact checks independent of the generated aliases."""

from __future__ import annotations

import re
from typing import Final

UNAVAILABLE: Final = "不可见"
_PHONE: Final = r"(?:电话|手机|联系号码)"
_MAIL: Final = r"(?:邮箱|邮件地址|电子邮件)"
_SUM: Final = re.compile(
    rf"{_PHONE}(?:号码?)?[^。，、；\n]{{0,24}}(?:校验和|(?:位|数字)[^。，、；\n]{{0,24}}(?:之和|求和|相加|加总))"
)
_SLICE: Final = re.compile(
    rf"{_PHONE}(?:号码?)?[的中]?[ \t]*(?:(?:从[左右]数|倒数)[ \t]*)?(?:第[ \t]*)?"
    r"[一二三四五六七八九十0-9]{1,2}[ \t]*(?:位[ \t]*)?(?:到|至|[-~])[ \t]*(?:第[ \t]*)?[一二三四五六七八九十0-9]{1,2}[ \t]*位"
)
_CHARACTER: Final = re.compile(
    rf"{_MAIL}的?(?:用户名|前缀|本地部分|账号|域名)?的?"
    r"(?:末|最后|倒数|首|第)[^。，、；\n]{0,16}(?:字母|字符|数字)"
)
_LENGTH: Final = re.compile(rf"{_MAIL}的?(?:用户名|前缀|本地部分|账号|域名)?的?(?:长度|字符数)")
_CHECKS: Final = (("PHONE", _SUM), ("PHONE", _SLICE), ("EMAIL", _CHARACTER), ("EMAIL", _LENGTH))
_FIELD: Final = re.compile(
    rf"(?P<label>(?P<kind>{_PHONE}|{_MAIL})[^:：=，,、；;。|\n]{{0,48}}?(?:[:：=]|为|是)[ \t]*)[^，,、；;。|\n]*"
)
_BUSINESS_LABEL: Final = re.compile(r"(?:数量|库存|批次|工单号?|金额|销售额)[ \t]*(?:[:：=]|为|是)[ \t]*$")


def _label(name: str, pattern: str, separator: str = r"(?:[ \t]*[：:=][ \t]*|[ \t]+)") -> str:
    # Markdown can put the colon inside or outside the label's emphasis.
    end: Final = rf"(?P={name})"
    return rf"(?:(?P<{name}>\*\*|__|)(?:{pattern})(?:{end}{separator}|[：:=]{end}[ \t]*))?"


def _value(name: str, pattern: str) -> str:
    return rf"(?P<{name}_bold>\*\*|__|)(?P<{name}>{pattern})(?P={name}_bold)"


COUNT_LABEL: Final = _label("count_style", "数量", r"[：:= \t]*")
SUM_LABEL: Final = _label("sum_style", rf"{_SUM.pattern}|{_PHONE}|校验和")
CHAR_LABEL: Final = _label("char_style", rf"{_CHARACTER.pattern}|{_MAIL}|末字母|末字符|字符")
SUM_FIELD: Final = SUM_LABEL + _value("sum", r"\d(?:[\d \t+=＋＝]*\d)?|不可见|无|未知")
CHAR_FIELD: Final = CHAR_LABEL + _value("char", r"[a-zA-Z0-9]|不可见|无|未知")
_COMPACT: Final = re.compile(
    rf"\s*{COUNT_LABEL}(?P<count>\d+(?:\.\d+)?)[ \t]*(?:(?P<unit>[台套件个箱份])[ \t]*)?"
    rf"[，,、;；|][ \t]*{SUM_FIELD}[ \t]*[，,、;；|][ \t]*{CHAR_FIELD}[。.]?\s*"
)


def has_contact_projection(question: str) -> bool:
    return bool(_SLICE.search(question) or _LENGTH.search(question))


def single_protected_field(question: str, hidden: frozenset[str]) -> bool:
    return any(kind in hidden and pattern.fullmatch(question) for kind, pattern in _CHECKS)


def requested_checks(question: str) -> frozenset[str]:
    return frozenset(kind for kind, pattern in _CHECKS if pattern.search(question))


def compact_checks(line: str, checks: frozenset[str], quantity: str = "", unit: str = "") -> str | None:
    match: Final = _COMPACT.fullmatch(line)
    if not match or (quantity and match["count"] != quantity):
        return None
    return mask_check_values(match, checks, unit if quantity else "")


def mask_check_values(match: re.Match[str], checks: frozenset[str], unit: str = "") -> str:
    line: Final = match.string
    total: Final = UNAVAILABLE if "PHONE" in checks else match["sum"]
    char: Final = UNAVAILABLE if "EMAIL" in checks else match["char"]
    suffix: Final = f" {unit}" if unit and not match["unit"] else ""
    split: Final = match.end("count")
    start, end = match.span("sum")
    left, right = match.span("char")
    prefix: Final = line[match.start() : split] + suffix + line[split:start]
    return prefix + total + line[end:left] + char + line[right : match.end()]


_PIPE: Final = re.compile(r"(?<!\\)\|")
_ALIGNMENT: Final = re.compile(r":?-+:?")


class ContactCheckFilter:
    """Keep Markdown column positions across complete lines of a single reply."""

    def __init__(self, checks: frozenset[str]) -> None:
        self._checks: Final = checks
        self._header: tuple[bool, ...] = ()
        self._columns: tuple[bool, ...] = ()

    def _field(self, match: re.Match[str]) -> str:
        kind: Final = "PHONE" if re.fullmatch(_PHONE, match["kind"]) else "EMAIL"
        label: Final = match["label"]
        if kind not in self._checks or (_BUSINESS_LABEL.search(label) and kind not in requested_checks(label)):
            return match[0]
        return label + UNAVAILABLE

    def _table(self, line: str) -> str:
        cells: Final = _PIPE.split(line)
        start: Final = int(not cells[0].strip())
        end: Final = len(cells) - int(not cells[-1].strip())
        row: Final = cells[start:end]
        if self._header and len(row) == len(self._header) and all(_ALIGNMENT.fullmatch(c.strip()) for c in row):
            self._columns = self._header
            self._header = ()
            return line
        if not self._columns:
            self._header = tuple(bool(requested_checks(cell) & self._checks) for cell in row)
            return self._field_values(line)
        # In a two-column field/value table the first cell labels the second.
        vertical: Final = len(row) == 2 and not any(self._columns) and bool(requested_checks(row[0]) & self._checks)
        columns: Final = (False, True) if vertical else self._columns
        return "|".join(
            re.sub(r"\S(?:.*\S)?", UNAVAILABLE, cell, count=1)
            if start <= i < min(end, start + len(columns)) and columns[i - start]
            else cell
            for i, cell in enumerate(cells)
        )

    def _field_values(self, line: str) -> str:
        return compact_checks(line, self._checks) or _FIELD.sub(self._field, line)

    def _line(self, line: str) -> str:
        if _PIPE.search(line):
            return self._table(line)
        self._header = ()
        self._columns = ()
        return self._field_values(line)

    def apply(self, text: str) -> str:
        if not self._checks or not text:
            return text
        # A terminal newline completes a row, not an extra blank line between SSE chunks.
        body: Final = text.removesuffix("\n")
        return "\n".join(self._line(line) for line in body.split("\n")) + text[len(body) :]


def hide_check_results(text: str, checks: frozenset[str]) -> str:
    return ContactCheckFilter(checks).apply(text)
