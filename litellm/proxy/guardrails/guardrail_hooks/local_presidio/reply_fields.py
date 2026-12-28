"""Validate bounded, explicitly requested text replies using sanitized user fields."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

from .contact_checks import UNAVAILABLE, requested_checks

MAX_REPLY_CHARS: Final = 4096
WORKFLOW_STATUS: Final = r"(?:待复核|待处理|已确认)(?=[\s;；。,.，]|$)"
_STATUS: Final = re.compile(WORKFLOW_STATUS)
_UNITS: Final = "台套件个箱份"
_QUANTITY: Final = re.compile(rf"(?<![A-Za-z0-9.+-])([0-9]{{1,9}})[ \t]*([{_UNITS}])")
_SHORT: Final = re.compile(
    rf"只(?:写|答|返回|输出)[^。？！\n]{{0,32}}?(?:多少|几)([{_UNITS}])[^。？！\n]{{0,8}}[。？?]?$"
)
_FINAL_COUNT: Final = re.compile(
    rf"(?:[\u4e00-\u9fff]{{1,16}}(?:还有|剩余|剩下|为|是)[：:]?\s*)?([0-9]{{1,9}})\s*([{_UNITS}]?)(?:待办)?[。.]?"
)
_CONTACTS: Final = frozenset(("PHONE", "EMAIL"))
_ABSENT: Final = re.compile(r"(?:无|未提供|没有)(?:联系方式|(?:回访)?电话(?:和|及|、)邮箱)(?:[。；;，,！\n]|$)")
_CHECK_COLUMNS: Final = re.compile(
    r"数量[、，,](?P<phone>[\u4e00-\u9fff0-9]{2,32}?)(?:以及|及|和|、|，|,)"
    r"(?P<mail>(?:电子)?邮[\u4e00-\u9fff0-9]{1,31})(?=[。？！；;\n]|$)"
)


@dataclass(frozen=True, slots=True)
class ReplyFields:
    record: str = field(default="", repr=False)
    aliases: tuple[str, ...] = field(default=(), repr=False)
    quantity: str = ""
    phone_label: str = ""
    mail_label: str = ""
    unit: str = ""

    def validate(self, text: str) -> str:
        if not text.strip() or len(text) > MAX_REPLY_CHARS:
            return text
        if self.record:
            if self.record not in text and _STATUS.search(text) and any(alias in text for alias in self.aliases):
                return self.record
            return text
        if self.quantity:
            return self._check_quantity(text)
        return self._short_answer(text)

    def _check_quantity(self, text: str) -> str:
        if UNAVAILABLE not in text and not re.fullmatch(
            rf"(?:数量[：:]?\s*)?{self.quantity}\s*{self.unit}?[。.]?", text.strip()
        ):
            return text
        if self.quantity in re.findall(r"(?<![A-Za-z0-9.+-])\d+(?![\d.])", text) and text.count(UNAVAILABLE) >= 2:
            return text
        return f"数量：{self.quantity} {self.unit}\n{self.phone_label}：{UNAVAILABLE}\n{self.mail_label}：{UNAVAILABLE}"

    def _short_answer(self, text: str) -> str:
        working, _, last = text.strip().rpartition("\n")
        plain: Final = last.replace("**", "").strip()
        answer: Final = _FINAL_COUNT.fullmatch(plain)
        if not answer or answer[2] not in ("", self.unit):
            return text
        if working and not re.search(rf"[=＝]\s*{answer[1]}\s*{self.unit}?\s*$", working.rstrip()):
            return text
        return plain


def _ordered_record(text: str, aliases: tuple[str, ...]) -> ReplyFields | None:
    instruction, _, record = text.partition("\n")
    if not 2 <= len(aliases) <= 32 or "原样" not in instruction or "记录" not in instruction:
        return None
    tail = record.strip()  # rebind-ok: consume the ordered fields from left to right
    for alias in aliases:
        if not tail.startswith(alias):
            return None
        status = _STATUS.match(tail[len(alias) :].lstrip())
        if not status:
            return None
        tail = tail[len(alias) :].lstrip()[status.end() :].lstrip(" \t\n，,；;")
        tail = tail.removeprefix("改为").lstrip()
    if tail:
        return None
    return ReplyFields(record=record.strip(), aliases=aliases)


def requested_fields(text: str, aliases: tuple[str, ...], hidden: frozenset[str]) -> ReplyFields | None:
    if len(text) > MAX_REPLY_CHARS:
        return None
    if aliases and "原样" in text:
        return _ordered_record(text, aliases)
    if short := _SHORT.search(text.strip()):
        return ReplyFields(unit=short[1])
    columns: Final = _CHECK_COLUMNS.search(text)
    if (
        not columns
        or "PHONE" not in requested_checks(columns["phone"])
        or "EMAIL" not in requested_checks(columns["mail"])
    ):
        return None
    if hidden != _CONTACTS and (hidden or not _ABSENT.search(text)):
        return None
    quantities: Final = tuple(_QUANTITY.finditer(text))
    if len(quantities) != 1:
        return None
    return ReplyFields(
        quantity=quantities[0][1], unit=quantities[0][2], phone_label=columns["phone"], mail_label=columns["mail"]
    )
