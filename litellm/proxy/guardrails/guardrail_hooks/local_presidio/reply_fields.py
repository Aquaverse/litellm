"""Validate bounded, explicitly requested text replies using sanitized user fields."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .contact_checks import (
    CHAR_FIELD,
    COUNT_LABEL,
    SUM_FIELD,
    SUM_LABEL,
    UNAVAILABLE,
    compact_checks,
    has_contact_projection,
    mask_check_values,
    requested_checks,
    single_protected_field,
)
from .notices import direct_user_notice_ranges
from .recognizers import EMAIL_PATTERN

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


def _check_row(index: int, value: str) -> str:
    marker: Final = rf"[ \t]*(?:(?:[-+*]|{index}[.)])[ \t]+)?"
    return rf"{marker}(?P<bold{index}>\*\*|__|){value}(?P=bold{index})"


_ROW_BREAK: Final = r"(?:[ \t]*\r?\n)+"
_COUNT_ROW: Final = _check_row(1, rf"{COUNT_LABEL}(?P<count>\d{{1,9}})(?:[ \t]*(?P<unit>[{_UNITS}]))?")
_SUM_ROW: Final = _check_row(2, SUM_FIELD)
_CHAR_ROW: Final = _check_row(3, CHAR_FIELD)
_CHECK_ROWS: Final = re.compile(
    rf"^{_COUNT_ROW}{_ROW_BREAK}{_SUM_ROW}{_ROW_BREAK}{_CHAR_ROW}(?=[。.]?[ \t]*\r?$)",
    re.MULTILINE,
)
_LENGTH_SEPARATOR: Final = r"[ \t]*(?:[，,、;；]|\r?\n)[ \t]*"
_LENGTH_RESULTS: Final = re.compile(
    rf"(?P<prefix>\s*{COUNT_LABEL}\d{{1,9}}(?:[ \t]*[{_UNITS}])?{_LENGTH_SEPARATOR}{SUM_LABEL})"
    r"(?:\d+|不可见)"
    rf"(?:{_LENGTH_SEPARATOR}(?:(?:邮箱)?(?:用户名|域名)长度[：:][ \t]*)?(?:\d+|不可见)){{2}}[。.]?\s*"
)


@dataclass(frozen=True, slots=True)
class ReplyFields:
    resolved: str = field(default="", repr=False)
    record: str = field(default="", repr=False)
    aliases: tuple[str, ...] = field(default=(), repr=False)
    quantity: str = ""
    phone_label: str = ""
    mail_label: str = ""
    unit: str = ""
    after_tools: bool = False
    mail_lengths: bool = False
    prior_count: tuple[str, str] | None = None
    partial_checks: frozenset[str] = frozenset()

    def with_prior_count(self, facts: str) -> ReplyFields:
        """Restore a missing unit only when a short reply repeats the one count from the previous user turn."""
        if len(facts) > MAX_REPLY_CHARS or "<file " in facts or requested_checks(facts):
            return self
        if direct_user_notice_ranges(facts) != ((0, len(facts)),):
            return self
        counts: Final = tuple(_QUANTITY.finditer(facts))
        return replace(self, prior_count=(counts[0][1], counts[0][2])) if len(counts) == 1 else self

    def validate(self, text: str) -> str:
        if not text.strip() or len(text) > MAX_REPLY_CHARS:
            return text
        if self.resolved:
            return self.resolved
        if self.record:
            if self.record not in text and _STATUS.search(text) and any(alias in text for alias in self.aliases):
                return self.record
            return text
        if self.phone_label or self.partial_checks:
            if self.prior_count and (compact := compact_checks(text, _CONTACTS, *self.prior_count)):
                return compact
            if self.mail_lengths and (lengths := _LENGTH_RESULTS.fullmatch(text)):
                return lengths["prefix"] + re.sub(r"\d+", UNAVAILABLE, text[lengths.end("prefix") :])
            masked: Final = _CHECK_ROWS.sub(self._mask_check_rows, text)
            if not self.quantity or masked != text:
                return masked
        if self.quantity:
            return self._check_quantity(text)
        return self._short_answer(text)

    def _mask_check_rows(self, match: re.Match[str]) -> str:
        text: Final = match.string
        quantity, unit = self.prior_count or (self.quantity, self.unit)
        complete: Final = not text[: match.start()].strip() and text[match.end() :].strip() in ("", "。", ".")
        suffix: Final = unit if complete and quantity == match["count"] else ""
        return mask_check_values(match, self.partial_checks or _CONTACTS, suffix)

    def _check_quantity(self, text: str) -> str:
        if compact := compact_checks(text, _CONTACTS, self.quantity, self.unit):
            return compact
        if not self.phone_label:
            return f"数量：{self.quantity} {self.unit}\n电话：{UNAVAILABLE}\n邮箱：{UNAVAILABLE}"
        # Some replies echo both requested labels as empty list items after the count.
        empty_labels: Final = re.search(
            rf"(?m)^[ \t]*[-*] 数量[：:] *{self.quantity} *{self.unit}?[ \t]*\r?\n"
            rf"[ \t]*[-*] {re.escape(self.phone_label)}[ \t]*\r?\n"
            rf"[ \t]*[-*] {re.escape(self.mail_label)}[ \t]*\r?$",
            text,
        )
        if (
            not (self.after_tools or empty_labels)
            and UNAVAILABLE not in text
            and not re.fullmatch(rf"(?:数量[：:]?\s*)?{self.quantity}\s*{self.unit}?[。.]?", text.strip())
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


_ROLE_LABEL: Final = r"[\u4e00-\u9fff]{2,8}"
_ROLE_FIELD: Final = re.compile(rf"({_ROLE_LABEL})[：:]\s*([^\s，,。；;]{{1,128}})")
_MAIL_ROLE_SEPARATOR: Final = rf"[;；,，、]\s*|[\r\n\t](?= *{_ROLE_LABEL}[：:])"
_NOTIFY: Final = re.compile(
    r"(?:如|若)?改期(?:时)?通知\s*([^\s，,。；;]{1,128})[。；;]\s*(?:改期通知哪个岗位[？?])?只(?:写|答|给|输出|返回)岗位[。.]?"
)
_ORDINAL_DIGITS: Final = "一二三四五六七八九十"
_MAIL_POSITION: Final = re.compile(rf"第([1-9][0-9]?|[{_ORDINAL_DIGITS}])个邮箱")
_DIRECT_MAIL_ROLE: Final = re.compile(rf"只(?:写|答|给|输出|返回)({_MAIL_POSITION.pattern})的岗位[。.]?")
_BATCH_TASK: Final = re.compile(r"只(?:写|答|输出|返回)批次(?:和|及|、)箱数(?:，不写联系方式)?[。.]?")
_BATCH_ROW: Final = re.compile(
    r"批次(?:[：:]\s*|[ \t]+)([^。；;，,\r\n]{1,96})(?:[。；;，,]|\r?\n)\s*"
    r"(?:到货|共|(?:数量|箱数)[：:])?\s*([0-9]{1,9})\s*箱"
    r"[。.]?(?:回访邮箱\s*[^@\s]+@[^@\s。]+。?)?"
)
_BATCH_CODE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")


def _notification_role(text: str, emails: tuple[str, ...]) -> str:
    fields, _, question = text.partition("。")
    target: Final = _NOTIFY.fullmatch(question.strip()) or _DIRECT_MAIL_ROLE.fullmatch(question.strip())
    if not target or target[1] in ("[REDACTED]", UNAVAILABLE):
        return ""
    position: Final = _MAIL_POSITION.fullmatch(target[1])
    separator: Final = _MAIL_ROLE_SEPARATOR if position or target[1] in emails else "[;；]"
    rows: Final = tuple(_ROLE_FIELD.fullmatch(part.strip()) for part in re.split(separator, fields))
    if not 2 <= len(rows) <= 16 or len({row[1] for row in rows if row}) != len(rows):
        return ""
    if position:
        if len(set(emails)) != len(rows) or tuple(row[2] for row in rows if row) != emails:
            return ""
        value: Final = position[1]
        index: Final = int(value) - 1 if value.isdecimal() else _ORDINAL_DIGITS.index(value)
        selected: Final = rows[index] if index < len(rows) else None
        return selected[1] if selected else ""
    matches: Final = tuple(row[1] for row in rows if row and row[2] == target[1])
    return matches[0] if len(matches) == 1 else ""


def direct_mailbox_role(data: Mapping[str, object], aliases: Mapping[str, str]) -> str:
    """Resolve an explicit position only from the current sanitized chat turn."""
    if len(aliases) < 2 or data.get("n") not in (None, 1):
        return ""
    if any(data.get(key) for key in ("response_format", "tools", "functions")):
        return ""
    messages: Final = as_object_list(data.get("messages"))
    last: Final = as_str_mapping(messages[-1]) if messages else None
    if not last or last.get("role") != "user":
        return ""
    text: Final = last.get("content")
    if not isinstance(text, str) or len(text) > MAX_REPLY_CHARS or "岗位" not in text:
        return ""
    if not _DIRECT_MAIL_ROLE.fullmatch(text.partition("。")[2].strip()):
        return ""
    emails: Final = tuple(m[0] for m in re.finditer(EMAIL_PATTERN.regex, text) if m[0] in aliases)
    return _notification_role(text.strip(), emails)


def batch_fields(task: str, facts: str, aliases: tuple[str, ...]) -> ReplyFields | None:
    if len(task) + len(facts) > MAX_REPLY_CHARS or not _BATCH_TASK.fullmatch(task.strip()):
        return None
    row: Final = _BATCH_ROW.fullmatch(facts.strip())
    if not row or not (_BATCH_CODE.fullmatch(row[1]) or row[1] in aliases):
        return None
    return ReplyFields(resolved=f"批次：{row[1]}\n箱数：{row[2]} 箱")


def _protected_fields(text: str, hidden: frozenset[str]) -> ReplyFields | None:
    if not hidden or "|" in text or "表格" in text:
        return None
    instruction: Final = re.search(r"(?:^|。|\n)\s*只(?:写|答|给|返回|输出)\s*([^。\n]{1,128})[。]?", text)
    if not instruction:
        return None
    request: Final = instruction[1].strip()
    if single_protected_field(request, hidden):
        return ReplyFields(resolved=UNAVAILABLE)
    if hidden != _CONTACTS or not request.startswith("数量、"):
        return None
    if not has_contact_projection(request) or requested_checks(request) != _CONTACTS:
        return None
    # The character positions in the instruction are not inventory counts.
    counts: Final = tuple(_QUANTITY.finditer(text, 0, instruction.start()))
    if len(counts) != 1:
        return ReplyFields(phone_label="电话", mail_label="邮箱", mail_lengths="域名长度" in request)
    return ReplyFields(quantity=counts[0][1], unit=counts[0][2])


def requested_fields(
    text: str, aliases: tuple[str, ...], hidden: frozenset[str], emails: tuple[str, ...] = ()
) -> ReplyFields | None:
    if len(text) > MAX_REPLY_CHARS:
        return None
    if aliases and "原样" in text:
        return _ordered_record(text, aliases)
    if short := _SHORT.search(text.strip()):
        return ReplyFields(unit=short[1])
    if "岗位" in text and (role := _notification_role(text.strip(), emails)):
        return ReplyFields(resolved=role)
    return contact_fields(text, hidden)


def contact_fields(text: str, hidden: frozenset[str], *, after_tools: bool = False) -> ReplyFields | None:
    if len(text) > MAX_REPLY_CHARS:
        return None
    if protected := _protected_fields(text, hidden):
        return protected if not after_tools or protected.quantity else None
    columns: Final = _CHECK_COLUMNS.search(text)
    if (
        not columns
        or "PHONE" not in requested_checks(columns["phone"])
        or "EMAIL" not in requested_checks(columns["mail"])
    ):
        return None
    if hidden and hidden != _CONTACTS:
        # Only hide the requested protected column. The other contact may be visible under policy.
        return None if after_tools else ReplyFields(partial_checks=hidden)
    if not hidden and not _ABSENT.search(text):
        return None
    quantities: Final = tuple(m for m in _QUANTITY.finditer(text) if not columns.start() <= m.start() < columns.end())
    if len(quantities) != 1:
        if hidden == _CONTACTS and not after_tools:
            return ReplyFields(phone_label=columns["phone"], mail_label=columns["mail"])
        return None
    tabular: Final = "表格" in text or "|" in text
    if after_tools and (tabular or not re.search(r"只(?:写|答|返回|输出)\s*$", text[: columns.start()])):
        return None
    return ReplyFields(
        quantity=quantities[0][1],
        unit=quantities[0][2],
        phone_label=columns["phone"],
        mail_label=columns["mail"],
        after_tools=after_tools,
    )
