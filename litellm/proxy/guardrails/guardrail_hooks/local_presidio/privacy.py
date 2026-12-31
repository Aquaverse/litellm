"""Enterprise policy applied to extracted content and structured chat fields."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from itertools import chain, groupby, islice
from queue import Empty, SimpleQueue
from threading import Event
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy.guardrails.keyword_match import SearchText, literal_matches
from litellm.rust_bridge import _rust

from .address_rules import remote_address_end, split_address_list
from .analysis_cache import AnalysisCache, OnnxAnalysis
from .attachment_vision import (
    Page,
    PageBatch,
    is_ocr_footer,
    ocr_credential_labels,
    ocr_credentials,
    prepare_pages,
    restrict_external,
    text_endpoint,
)
from .business_context import is_generic_unit
from .chat_analysis import ManagedSession, ScanContext, dialogue_analyses
from .config import LocalPresidioConfig
from .contact_checks import UNAVAILABLE, requested_checks
from .dual_check import enforce_local_only_boundaries
from .errors import DetectorExecutionError
from .guardrail import LocalPresidioGuardrail
from .input_sources import InputRanges, session_choices, without_ranges
from .lexicons import BASE_ZH_PERSON_EXCLUDED_WORDS, IRREVERSIBLE_ENTITY_TYPES
from .models import DetectedEntity, PrivacyNotice, ReplacementEdit, SpanTuple
from .notices import (
    DESKTOP_FILE_RE,
    NoticeEntry,
    direct_user_notice_ranges,
    has_openclaw_user_wrapper,
    range_is_within_any,
    structured_notice,
    turn_notice,
    user_replacements,
)
from .person_rules import (
    PAREN_CONTACT_RE,
    chinese_contact_intro,
    chinese_name_end,
    find_labeled_chinese_name_ranges,
    is_ocr_layout_label,
    is_plausible_chinese_name,
)
from .recipient_policy import extract_privacy_constraints
from .recognizers import (
    CN_ID_PATTERN,
    CN_MOBILE_RE,
    EMAIL_AT,
    HSPACE,
    LINE_BREAK_RE,
    USERNAME_FIELD,
    PiiDetector,
    canonical_email,
    detect_language,
    is_non_entity_label,
    iter_execution_secret_candidates,
    remote_analysis_budget,
    text_route,
)
from .reply_fields import WORKFLOW_STATUS, ReplyFields, batch_fields, contact_fields, requested_fields
from .restorer import stream_restorer
from .surrogates import ConversationAnonymizer, request_anonymizer
from .tiered_policy import EffectiveRequestPolicy, evaluate_policy_intersection, tool_restore_authorized
from .vision_pixels import compact

Identifier: TypeAlias = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[\w.:-]+$")]
Action: TypeAlias = Literal["replace", "mask", "block", "off"]
ClientCategory: TypeAlias = Literal[
    "EMAIL", "PHONE", "ID", "CARD", "IP", "SECRET", "ACCOUNT", "PUBLIC_KEY", "PRIVATE_KEY"
]
Category: TypeAlias = Literal[
    "EMAIL",
    "PHONE",
    "PERSON",
    "ID",
    "CARD",
    "ADDRESS",
    "IP",
    "SECRET",
    "ACCOUNT",
    "PUBLIC_KEY",
    "PRIVATE_KEY",
    "TERM",
    "ORGANIZATION",
    "DATE_OF_BIRTH",
    "WECHAT_ID",
    "US_BANK_NUMBER",
    "US_DRIVER_LICENSE",
    "US_SSN",
    "DE_TAX_ID",
    "DE_SV_NUMBER",
    "IBAN_CODE",
    "OTHER_IP",
]
_CREDENTIALS: Final[Mapping[str, Category]] = MappingProxyType(
    {"LOGIN_ACCOUNT": "ACCOUNT", "PUBLIC_KEY": "PUBLIC_KEY", "PRIVATE_KEY": "PRIVATE_KEY"}
)
_MASK_ONLY: Final = frozenset(("SECRET", *_CREDENTIALS.values()))
_ARITHMETIC: Final = re.compile(
    r"^\s*(?:请)?(?:计算|算一下|求值|calculate)\s*[:：]?\s*(\d+)\s*[-+*/×÷]\s*(\d+)(?=\s*(?:的结果|等于|[。?？=]|$))",
    re.I,
)
Source: TypeAlias = Literal["body", "attachment"]
_Fields: TypeAlias = tuple[tuple[tuple[int, str], ...], ...]
_ENTITIES: Final[Mapping[Category, str]] = MappingProxyType(
    {
        "EMAIL": "EMAIL_ADDRESS",
        "PHONE": "PHONE_NUMBER",
        "PERSON": "PERSON",
        "ORGANIZATION": "ORGANIZATION",
        "DATE_OF_BIRTH": "DATE_OF_BIRTH",
        "ID": "CN_ID_CARD",
        "CARD": "CREDIT_CARD",
        "ADDRESS": "STREET_ADDRESS",
        "WECHAT_ID": "WECHAT_ID",
        "US_BANK_NUMBER": "US_BANK_NUMBER",
        "US_DRIVER_LICENSE": "US_DRIVER_LICENSE",
        "US_SSN": "US_SSN",
        "DE_TAX_ID": "DE_TAX_ID",
        "DE_SV_NUMBER": "DE_SV_NUMBER",
        "IBAN_CODE": "IBAN_CODE",
        "OTHER_IP": "IP_ADDRESS",
        "IP": "IP_ADDRESS",
        "TERM": "ENTERPRISE_TERM",
    }
)
_CATEGORIES: Final[Mapping[str, Category]] = MappingProxyType(
    {**{kind: cat for cat, kind in _ENTITIES.items() if cat != "OTHER_IP"}, "DE_BIRTHDATE": "DATE_OF_BIRTH"}
)
_OCTET: Final = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_NON_POSTAL_LABEL: Final = re.compile(r"(?:(?<![A-Za-z0-9_])ip(?:v[46])?|内网|公网|邮箱|电子邮件|邮件)[ \t]*\Z", re.I)
_EMPTY_FIELD: Final = re.compile(r"(?:未|待|暂未|请(?:在.{1,12})?)(?:填写|提供|设置|录入|补充)")
_CONTACT_ROLE: Final = re.compile(r"(?:我|他|她|您|你)(?:一下|本人)|负责人|技术支持|客户服务|客服|管理员|工作人员")
_NEXT_FIELD: Final = (
    r"(?:[ \t]|[(（][ \t]*)(?:手机(?:号码?)?|电话|联系电话|收件人|联系人|姓名|邮箱|邮编|地址)[ \t]*[：:]"
)
_MAX_FILE_BLOCKS: Final = 512
_CARD_SEPARATOR: Final = r"(?:[ \t\u00a0\u202f\u3000]+|[-\u2010\u2011\uff0d])"
_CARD_QUADS: Final = rf"(?:\d{{4}}{_CARD_SEPARATOR}){{3}}\d{{4}}"
_FOLLOWING_CARD: Final = re.compile(rf"{_CARD_SEPARATOR}{_CARD_QUADS}")
_HAN: Final = r"[\u3400-\u4dbf\u4e00-\u9fff]"
_EMAIL_DOMAIN: Final = rf"(?:[\w.-]{{1,253}}?\.[a-zA-Z]{{2,}}(?={_HAN})|[\w.-]{{1,253}}\.[a-zA-Z]{{2,}})"
_MAILBOX_CHAR: Final = re.compile(r"[a-zA-Z0-9._%+-]")
_ASCII_LOCAL: Final = rf"{_MAILBOX_CHAR.pattern}{{1,64}}"
_MAILBOX_BOUNDARY: Final = re.compile(rf"{_HAN}+(?=[a-zA-Z0-9_]{_MAILBOX_CHAR.pattern}*\Z)")
_CONTACT_JOIN: Final = r"以及|或者|还有|[和与及或]"
_CONTACT_GAP: Final = re.compile(rf"\s*(?:{_CONTACT_JOIN}|and|or|[,，;；、_/|&])\s*|\s+", re.I)
_CONTACT_TYPES: Final = frozenset(("EMAIL", "PHONE", "CARD", "ID", "IP", "ADDRESS", "PERSON"))
_MASKED_MOBILE: Final = re.compile(r"(?:\+?86)?1[3-9][0-9]\*{4}[0-9]{4}")
_EMAIL_CONNECTOR: Final = re.compile(
    rf"(?:(?P<domain>(?<=[\w.%+-]){EMAIL_AT}{_EMAIL_DOMAIN})|(?<=[\dXx]))[ \t]*(?P<join>{_CONTACT_JOIN})"
    rf"(?={_ASCII_LOCAL}{EMAIL_AT}{_EMAIL_DOMAIN})"
)
_TEAM_FIELD: Final = re.compile(
    r"(?:^|[\n,，、;；:：|])[ \t]{0,8}(?P<team>[\u4e00-\u9fff]{2,30}(?:组|团队|部门))(?=[\s,，、;；。|]|$)"
)
_SEMANTIC_PATTERNS: Final[Mapping[Category, re.Pattern[str]]] = MappingProxyType(
    {
        "PERSON": re.compile(
            r"(?:(?:姓名|联系人|收件人|负责人)[ \t]*[：:是为]|联系)[ \t]*"
            r"(?P<name>[\u4e00-\u9fff]{2,4}?)(?=先生|女士|老师|经理|确认|核实|处理|跟进|[，,。；;！？!?\s]|$)"
        ),
        "ADDRESS": re.compile(rf"地址[ \t]*[：:][ \t]*(?P<address>(?:(?!{_NEXT_FIELD})[^\r\n，,；;。]){{3,100}})"),
        "ORGANIZATION": _TEAM_FIELD,
    }
)
SEMANTIC_ENTITIES: Final = frozenset(_ENTITIES[kind] for kind in _SEMANTIC_PATTERNS)
_PATTERNS: Final[Mapping[Category, re.Pattern[str]]] = MappingProxyType(
    {
        "EMAIL": re.compile(rf"(?P<local>[\w.%+-]{{1,64}}){EMAIL_AT}{_EMAIL_DOMAIN}"),
        "PHONE": CN_MOBILE_RE,
        "ID": re.compile(CN_ID_PATTERN.regex),
        "CARD": re.compile(
            rf"(?<!\d)(?P<quads>{_CARD_QUADS})"
            rf"(?:\d{{1,3}}|{_CARD_SEPARATOR}(?P<tail>\d{{1,3}})(?!\.\d|[ \t]*[元％%]))?(?!\d)"
            rf"|(?<!\d)\d{{6}}{_CARD_SEPARATOR}\d{{10}}{_CARD_SEPARATOR}\d{{1,3}}(?!\d)"
            r"|(?<!\d)\d{16,19}(?![\dXx])"
        ),
        "IP": re.compile(
            rf"(?<![\d.])(?:10\.{_OCTET}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.{_OCTET}){{2}}(?!\d|\.\d)"
        ),
        "SECRET": re.compile(
            r"(?<![A-Za-z0-9_])(?:api[_ -]?key|password|密码)[ \t]*[:：=][ \t]*[^\s,，;；。'\"“]+", re.I
        ),
    }
)


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)


class Keyword(Contract):
    rule_id: Identifier
    term: str = Field(min_length=1, max_length=80)
    action: Literal["replace", "mask", "block"] | None = None
    enabled: bool = True
    mandatory: bool = False
    match: Literal["standard", "exact"] = "standard"
    client_enabled: bool = Field(default=False, strict=True)


class IdentifierRule(Contract):
    rule_id: Identifier
    prefix: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
    digits: int = Field(ge=1, le=32, strict=True)
    enabled: bool = Field(default=True, strict=True)
    client_enabled: bool = Field(default=False, strict=True)

    def matches(self, text: str) -> Iterator[tuple[int, int]]:
        for start, offset in literal_matches(text, self.prefix):
            end = offset + self.digits
            if end <= len(text) and (end == len(text) or not "0" <= text[end] <= "9"):
                suffix = text[offset:end]
                if suffix.isascii() and suffix.isdigit():
                    yield start, end


class Preferences(Contract):
    body_opt_in: bool = False
    attachment_opt_in: bool = False


class PrivacyRules(Contract):
    scope: Literal["user", "attachments", "all"] = "user"
    rules: Mapping[Category, Action] = Field(default_factory=dict[Category, Action])


class Privacy(PrivacyRules):
    members: Mapping[Identifier, PrivacyRules] = Field(default_factory=dict[Identifier, PrivacyRules], max_length=5000)
    keywords: tuple[Keyword, ...] = Field(default=(), max_length=200)
    client_categories: tuple[ClientCategory, ...] = Field(default=(), max_length=9)
    identifiers: tuple[IdentifierRule, ...] = Field(default=(), max_length=50)

    @model_validator(mode="after")
    def unique(self) -> Self:
        terms: Final = frozenset(SearchText.from_text(k.term).text for k in self.keywords)
        if "" in terms or len(terms) != len(self.keywords):
            raise ValueError("Empty or conflicting keyword")
        if len({r.rule_id for r in (*self.keywords, *self.identifiers)}) != len(self.keywords) + len(self.identifiers):
            raise ValueError("Duplicate privacy rule ID")
        if len({(r.prefix, r.digits) for r in self.identifiers}) != len(self.identifiers):
            raise ValueError("Duplicate identifier template")
        if len(set(self.client_categories)) != len(self.client_categories):
            raise ValueError("Duplicate client category")
        return self

    def for_member(self, member: str | None) -> Self:
        override: Final = self.members.get(member) if member else None
        if not override:
            return self
        rules: Final = {**self.rules, **override.rules, "TERM": self.mode("TERM")}
        return self.model_copy(update={"scope": override.scope, "rules": rules})

    def enabled(self, source: Source, prefs: Preferences) -> bool:
        return self.scope == "all" or (
            self.scope == "attachments" or prefs.attachment_opt_in if source == "attachment" else prefs.body_opt_in
        )

    def keyword_action(self, keyword: Keyword, enabled: bool) -> Action:
        if not keyword.enabled:
            return "off"
        default: Final = self.mode("TERM")
        if "block" in (default, keyword.action):
            return "block"
        if not (enabled or keyword.mandatory):
            return "off"
        return "mask" if "mask" in (default, keyword.action) else keyword.action or default

    def requires_attachment_scan(self, prefs: Preferences) -> bool:
        if any(rule.enabled for rule in self.identifiers):
            return True
        enabled: Final = self.enabled("attachment", prefs)
        return any(
            self.mode(category) == "block" or (enabled and self.mode(category) != "off")
            for category in (*_ENTITIES, *_MASK_ONLY)
            if category != "TERM"
        ) or any(self.keyword_action(keyword, enabled) != "off" for keyword in self.keywords)

    def mode(self, category: Category) -> Action:
        if category == "OTHER_IP" and category not in self.rules:
            # Respect existing opt-outs and masks without widening the private-network block rule.
            inherited: Final = self.rules.get("IP", "replace")
            return "replace" if inherited == "block" else inherited
        if category not in _MASK_ONLY:
            return self.rules.get(category, "replace")
        action: Final = self.rules.get(category, "block")
        return "mask" if action == "replace" else action


BlockReason: TypeAlias = tuple[Source, Category]


class PrivacyBlocked(HTTPException):
    def __init__(self, reasons: tuple[BlockReason, ...]) -> None:
        super().__init__(403, "privacy_blocked")
        self.reasons: Final = tuple(dict.fromkeys(reasons))
        entries: Final = [{"source": src, "category": cat} for src, cat in self.reasons]
        self.provider_specific_fields: Final = {"privacy_block": {"reasons": entries}}


class Hit(Contract):
    source: Source
    category: Category
    rule_id: str
    placeholder: str
    action: Action
    count: int
    masked: str = "***"


@dataclass(frozen=True, slots=True)
class Match:
    start: int
    end: int
    category: Category
    rule: str
    action: Action
    embedded: bool = False
    preferred: bool = False
    workflow_record: bool = False


@dataclass(frozen=True, slots=True)
class _FieldDetection:
    matches: tuple[Match, ...]
    qwen_ranges: InputRanges


@dataclass(frozen=True, slots=True)
class Protection:
    texts: tuple[str, ...] = field(repr=False)
    hits: tuple[Hit, ...]
    restore: Mapping[str, str] = field(repr=False)
    blocked: bool
    edits: tuple[tuple[ReplacementEdit, ...], ...] = field(default=(), repr=False)
    tool_restore: Mapping[str, str] = field(default_factory=dict[str, str], repr=False)
    notice: str = field(default="", repr=False)
    privacy_notice: PrivacyNotice | None = field(default=None, repr=False)

    hidden_checks: frozenset[str] = frozenset()
    reply_fields: ReplyFields | None = field(default=None, repr=False)
    block_reasons: tuple[BlockReason, ...] = ()
    allow_message_logging: bool = False
    mask_logs_separately: bool = False
    workflow_texts: Mapping[int, str] = field(default_factory=dict[int, str], repr=False)

    def block_error(self) -> HTTPException:
        reasons: Final = self.block_reasons or tuple((hit.source, hit.category) for hit in self.hits)
        return PrivacyBlocked(reasons) if reasons else HTTPException(403, "privacy_blocked")

    def can_restore_phone_tail(self) -> bool:
        replaced: Final = frozenset(h.category for h in self.hits if h.action == "replace")
        return "PHONE" in replaced and not replaced.intersection(_NUMERIC_IDENTIFIERS)


@lru_cache(maxsize=1)
def _default_guardrail() -> LocalPresidioGuardrail:
    return LocalPresidioGuardrail()


def gateway_guardrail() -> LocalPresidioGuardrail:
    callbacks: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(LocalPresidioGuardrail)
    configured: Final = tuple(c for c in callbacks if isinstance(c, LocalPresidioGuardrail))
    # default_on controls hook scheduling. Explicit admission must still use the configured guardrail.
    active: Final = tuple(c for c in configured if c.default_on) or configured
    if len(active) > 1:
        raise HTTPException(503, "ambiguous_privacy_detector")
    return active[0] if active else _default_guardrail()


def gateway_detector() -> PiiDetector:
    return gateway_guardrail().managed_detector


def _card_spans(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    cursor = start  # rebind-ok: resume at the boundary of each complete number
    while m := _PATTERNS["CARD"].search(text, cursor, end):
        # A 3-4-4 mobile's last two groups can look like the first half of a card.
        prefix = m.start() - 4
        phone = CN_MOBILE_RE.match(text, prefix, end) if prefix >= cursor and m["quads"] else None
        if phone and _FOLLOWING_CARD.match(text, phone.end(), end):
            cursor = phone.end()
            continue
        # A tail like 138 can start a mobile or precede another complete card.
        tail = m.start("tail")
        if tail >= 0 and CN_MOBILE_RE.match(text, tail, end) and not _FOLLOWING_CARD.match(text, m.end(), end):
            cursor = m.end("quads")
        else:
            cursor = m.end()
        if not _PATTERNS["ID"].fullmatch(m[0]):
            yield m.start(), cursor


def _email_bounds(m: re.Match[str]) -> tuple[int, int]:
    if m.start() and m.string[m.start() - 1] == "<" and m.string.startswith(">", m.end()):
        return m.span()
    boundary: Final = _MAILBOX_BOUNDARY.search(m.string, m.start(), m.end("local"))
    # Only _email_ranges can establish a conjunction between two complete contacts.
    if not boundary or _CONTACT_GAP.fullmatch(boundary[0]):
        return m.span()
    return boundary.end(), m.end()


def _detected_email(text: str, start: int, end: int, action: Action) -> Match:
    email: Final = _PATTERNS["EMAIL"].fullmatch(text, start, end)
    bounds: Final = _email_bounds(email) if email else (start, end)
    return Match(*bounds, "EMAIL", "EMAIL", action)


def _bounds(cat: Category, m: re.Match[str]) -> tuple[int, int] | None:
    if cat == "EMAIL":
        return _email_bounds(m)
    if cat == "PERSON":
        name: Final = m["name"]
        start, end = m.span("name")
        if name in BASE_ZH_PERSON_EXCLUDED_WORDS or is_non_entity_label(m.string, start, end, name):
            return None
        if _EMPTY_FIELD.fullmatch(name) or name.endswith(("部门", "团队", "公司")):
            return None
        if _CONTACT_ROLE.fullmatch(name):
            return None
        return start, chinese_name_end(m.string, start, end, m.endpos)
    if cat == "ADDRESS":
        if _NON_POSTAL_LABEL.search(m.string, max(0, m.start() - 16), m.start()):
            return None
        address: Final = m["address"].rstrip()
        contact: Final = PAREN_CONTACT_RE.search(address)
        value: Final = (
            address[: contact.start()].rstrip()
            if contact and contact.end() == len(address) and is_plausible_chinese_name(contact[1])
            else address
        )
        if not value or _EMPTY_FIELD.fullmatch(value):
            return None
        return m.start("address"), m.start("address") + len(value)
    if cat == "ORGANIZATION":
        if not (_RECORD_STATUS.match(m.string, m.end()) or _TEAM_VALUE.match(m.string, m.end())):
            return None
        return m.span("team")
    return m.span()


@dataclass(frozen=True, slots=True)
class _Term:
    rule: str
    key: str
    action: Action
    exact: bool
    mandatory: bool


@dataclass(frozen=True)
class _Terms:
    rules: tuple[_Term, ...]

    @cached_property
    def index(self) -> _rust.PresidioTextIndex | None:
        keys: Final = tuple(rule.key for rule in self.rules if not rule.exact)
        try:
            return _rust.PresidioTextIndex(keys) if keys else None
        except UnicodeEncodeError:
            return None

    def _standard(self, text: str) -> Iterator[Iterable[tuple[int, int]]]:
        if len(text) >= 128 and self.index is not None:
            try:
                batches: Final = self.index.keywords(text)
            except UnicodeEncodeError:
                pass
            else:
                if batches is not None:
                    yield from batches
                    return
        search: Final = SearchText.from_text(text)
        yield from (search.matches_key(rule.key) for rule in self.rules if not rule.exact)

    def matches(self, text: str) -> Iterator[tuple[_Term, int, int]]:
        standard: Final = self._standard(text)
        for rule in self.rules:
            positions = literal_matches(text, rule.key) if rule.exact else next(standard)
            for start, end in positions:
                yield rule, start, end


def _terms(policy: Privacy, enabled: bool) -> _Terms:
    rules: Final = tuple(
        _Term(
            k.rule_id,
            k.term if k.match == "exact" else SearchText.from_text(k.term).text,
            action,
            k.match == "exact",
            k.mandatory or action == "block",
        )
        for k in policy.keywords
        if (action := policy.keyword_action(k, enabled)) != "off"
    )
    return _Terms(rules)


def _number_ends_at(text: str, start: int, end: int) -> bool:
    # Only a complete number can delimit a mailbox. Keep digits in ordinary internationalized local parts.
    for category in ("PHONE", "ID", "CARD", "IP"):
        for m in _PATTERNS[category].finditer(text, max(start, end - 64), end):
            if m.end() == end and (m.start() == start or not _MAILBOX_CHAR.match(text, m.start() - 1)):
                return True
    return False


def _email_ranges(text: str, ranges: InputRanges) -> Iterator[tuple[int, int]]:
    # Unicode \w can absorb the conjunction into the next local part, or even the first domain if the next name has dots.
    for start, end in ranges:
        joins = tuple(
            m.span("join")
            for m in _EMAIL_CONNECTOR.finditer(text, start, end)
            if m["domain"] or _number_ends_at(text, start, m.start())
        )
        yield from without_ranges(((start, end),), joins)


def _pattern_matches(text: str, policy: Privacy, enabled: bool, ranges: InputRanges) -> Iterator[Match]:
    for cat, pattern in _PATTERNS.items():
        action = policy.mode(cat)
        if action == "off" or not (enabled or action == "block"):
            continue
        if cat == "EMAIL" and "@" not in text:
            continue
        windows = ((0, len(text)),) if action == "block" or cat in _MASK_ONLY else ranges
        for start, end in _email_ranges(text, windows) if cat == "EMAIL" else windows:
            if cat == "CARD":
                for left, right in _card_spans(text, start, end):
                    yield Match(left, right, cat, cat, action)
                continue
            for match in pattern.finditer(text, start, end):
                if bounds := _bounds(cat, match):
                    yield Match(*bounds, cat, cat, action)


def _semantic_matches(text: str, category: Category, action: Action, ranges: InputRanges) -> Iterator[Match]:
    pattern: Final = _SEMANTIC_PATTERNS[category]
    if category == "ORGANIZATION":
        for team in pattern.finditer(text):
            if (bounds := _bounds(category, team)) and range_is_within_any(*bounds, ranges):
                yield Match(*bounds, category, category, action)
        return
    for start, end in ranges:
        if category == "PERSON":
            for left, right in find_labeled_chinese_name_ranges(text, start, end):
                yield Match(left, right, category, category, action)
        for match in pattern.finditer(text, start, end):
            bounds = _bounds(category, match)
            if not bounds:
                continue
            if category == "ADDRESS" and action == "block":
                for left, right in split_address_list(text, *bounds):
                    yield Match(left, right, category, category, action)
            else:
                hit = Match(*bounds, category, category, action)
                if not _storage_label(text, hit):
                    yield hit


# Only a structured workflow record qualifies for reversible protection. Keep the
# original credential scan intact so the value is still isolated from remote NER.
_WORKFLOW_ID: Final = re.compile(r"[A-Za-z][A-Za-z0-9]{1,31}-[A-Z]{2,12}-[0-9]{1,12}")
_WORKFLOW_LABEL: Final = re.compile(rf"(?i:Account)(?={HSPACE}*={HSPACE}*\Z)")
_WORKFLOW_ACCOUNT: Final = re.compile(
    rf"(?:^|[：:；;。]|{LINE_BREAK_RE.pattern}){HSPACE}*(?i:Account){HSPACE}*={HSPACE}*"
    rf"(?P<account>{_WORKFLOW_ID.pattern})"
    rf"{HSPACE}*[;；]{HSPACE}*(?:{LINE_BREAK_RE.pattern}{HSPACE}*)?"
    rf"(?i:Status){HSPACE}*={HSPACE}*{WORKFLOW_STATUS}",
)
_AUTH_CONTEXT: Final = re.compile(
    r"登录|登陆|认证|凭据|密码|口令|验证码|密钥|log[ _-]?in|sign[ _-]?in|password|credential|"
    rf"auth(?!or{HSPACE}*[:：=])|token|username|"
    rf"(?:{USERNAME_FIELD})(?={HSPACE}*(?:[:：=是为]|{LINE_BREAK_RE.pattern}|$))",
    re.I,
)


def has_login_context(text: str) -> bool:
    return _AUTH_CONTEXT.search(text) is not None


def _workflow_category(text: str, login_context: bool) -> Category | None:
    if not _WORKFLOW_ID.search(text):
        return None
    return "ACCOUNT" if login_context or has_login_context(text) else "TERM"


def _workflow_accounts(
    text: str, credentials: tuple[DetectedEntity, ...], enabled: bool, inline: InputRanges
) -> Iterator[tuple[int, int]]:
    if not credentials or any(c.entity_type not in ("LOGIN_ACCOUNT", "SECRET_ECHO") for c in credentials):
        return
    if enabled:
        yield from (m.span("account") for m in _WORKFLOW_ACCOUNT.finditer(text))
    # Evaluate the same record boundaries as the attachment scan before a whole-message
    # credential block can win. Keep the full message for authentication context.
    for start, end in inline:
        for match in _WORKFLOW_ACCOUNT.finditer(text[start:end]):
            yield start + match.start("account"), start + match.end("account")


def _matches(
    text: str,
    policy: Privacy,
    enabled: bool,
    terms: _Terms,
    credentials: tuple[DetectedEntity, ...],
    ranges: InputRanges,
    inline: InputRanges = (),
    login_context: bool = False,
) -> tuple[Match, ...]:
    def candidates() -> Iterator[Match]:
        for rule in policy.identifiers:
            if rule.enabled:
                for start, end in rule.matches(text):
                    yield Match(start, end, "TERM", rule.rule_id, "block")
        yield from _pattern_matches(text, policy, enabled, ranges)
        for category in _SEMANTIC_PATTERNS:
            if policy.mode(category) == "block":
                yield from _semantic_matches(text, category, "block", ((0, len(text)),))
        workflow: Final = _workflow_category(text, login_context)
        yield from _business_fields(text, policy, enabled, ranges, workflow)
        accounts: Final[frozenset[tuple[int, int]]] = (
            frozenset(_workflow_accounts(text, credentials, enabled, inline)) if workflow == "TERM" else frozenset()
        )
        for item in credentials:
            if (
                item.entity_type == "LOGIN_ACCOUNT"
                and (item.start, item.end) in accounts
                and policy.mode("TERM") != "off"
            ):
                yield Match(item.start, item.end, "TERM", "BUSINESS_ACCOUNT", policy.mode("TERM"), workflow_record=True)
                continue
            category = _CREDENTIALS.get(item.entity_type, "SECRET")
            mode = policy.mode(category)
            if mode == "block" or (enabled and mode != "off"):
                yield Match(item.start, item.end, category, category, mode)
        for term, start, end in terms.matches(text):
            if term.mandatory or range_is_within_any(start, end, ranges):
                yield Match(start, end, "TERM", term.rule, term.action)

    return tuple(dict.fromkeys(candidates()))


def _crosses_card_boundary(text: str, card: Match, phone: Match, following: Match) -> bool:
    # A phone recognizer can join a card's last three digits to the next number.
    # Keep both complete numbers only when they cover every digit of that guess.
    return (
        card.category == "CARD"
        and phone.category == "PHONE"
        and following.category in ("PHONE", "CARD")
        and card.action == phone.action == following.action == "replace"
        and card.end <= following.start < phone.end <= following.end
        and text[card.end : following.start].isspace()
    )


_NUMERIC_IDENTIFIERS: Final = frozenset(
    ("CARD", "ID", "US_SSN", "US_DRIVER_LICENSE", "US_BANK_NUMBER", "DE_TAX_ID", "DE_SV_NUMBER", "IBAN_CODE")
)
_NESTED_REPLACEMENTS: Final = frozenset(
    (
        ("EMAIL", "PERSON"),
        ("CARD", "PHONE"),
        ("IBAN_CODE", "CARD"),
        ("IBAN_CODE", "PHONE"),
        ("WECHAT_ID", "PERSON"),
        ("ADDRESS", "ORGANIZATION"),
        ("ORGANIZATION", "PERSON"),
    )
)


def _nested_replacement(outer: Match, inner: Match) -> bool:
    if inner.end > outer.end or outer.action != "replace" or inner.action != "replace":
        return False
    if (outer.category, inner.category) in _NESTED_REPLACEMENTS:
        return True
    return (
        outer.preferred
        and (not inner.preferred or outer.category == "ORGANIZATION")
        and inner.category == "ADDRESS"
        and outer.category in {"PERSON", "ORGANIZATION", "IP", "OTHER_IP"}
    )


def _merge(text: str, matches: tuple[Match, ...]) -> tuple[Match, ...]:
    result: Final[list[Match]] = []  # mutable-ok: coalesce sorted overlaps in place
    ordered: Final = sorted(
        matches,
        key=lambda m: (
            m.start,
            -m.end,
            m.category not in _MASK_ONLY,
            not m.preferred,
            m.category == "PERSON",
            m.category == "ADDRESS",
        ),
    )
    for index, item in enumerate(ordered):
        if result and result[-1].end > item.start:
            prev = result[-1]
            if index + 1 < len(ordered) and _crosses_card_boundary(text, prev, item, ordered[index + 1]):
                continue
            if _nested_replacement(prev, item):
                continue
            if item.end > prev.end or item.action == "mask" or item.category != prev.category:
                result[-1] = Match(prev.start, max(prev.end, item.end), prev.category, prev.rule, "mask", prev.embedded)
        else:
            result.append(item)
    return tuple(result)


def _sample(text: str, credentials: tuple[DetectedEntity, ...]) -> str:
    # Keep offsets stable without disclosing execution secrets to a configured analyzer.
    protected: Final = list(text) if credentials else []
    for item in credentials:
        protected[item.start : item.end] = " " * (item.end - item.start)
    return _PATTERNS["SECRET"].sub(lambda m: " " * len(m[0]), "".join(protected) if credentials else text)


def _detected(text: str, sample: str, detector: PiiDetector, analysis: OnnxAnalysis) -> tuple[Match, ...]:
    spans: Final = detector.detect_managed_spans(sample, analysis)
    remote: Final = analysis.preferred_spans

    def mapped() -> Iterator[Match]:
        for start, end, kind, _ in spans:
            if kind in IRREVERSIBLE_ENTITY_TYPES:
                secret_category = _CREDENTIALS.get(kind, "SECRET")
                yield Match(start, end, secret_category, secret_category, "mask")
                continue
            category = _CATEGORIES.get(kind)
            if category is None or category == "TERM":
                continue
            if category == "EMAIL":
                yield _detected_email(text, start, end, "replace")
                continue
            row = remote.get((start, end, kind))
            if category in {"ADDRESS", "ORGANIZATION"}:
                yield Match(start, end, category, category, "replace", preferred=row is not None)
                continue
            if category == "PERSON":
                confirmed = row is not None and row.context_validated
                name_end = end if confirmed else chinese_name_end(text, start, end, len(text))
                yield Match(start, name_end, category, category, "replace", preferred=confirmed)
                continue
            raw = text[start:end]
            if category == "IP" and not _PATTERNS["IP"].fullmatch(raw):
                # IP policy historically covers private IPv4 only. Other valid addresses have their own policy.
                try:
                    address = ipaddress.ip_address(raw)
                except ValueError:
                    continue
                if not address.is_unspecified:
                    yield Match(start, end, "OTHER_IP", "OTHER_IP", "replace", preferred=row is not None)
                continue
            if category in {"ID", "CARD"} and _PATTERNS["ID"].fullmatch(raw):
                yield Match(start, end, "ID", "ID", "replace")
            else:
                yield Match(start, end, category, category, "replace", preferred=row is not None)

    return tuple(mapped())


@lru_cache(maxsize=4)
def _local_history(size: int) -> DualCache:
    return DualCache(in_memory_cache=InMemoryCache(max_size_in_memory=size))


def _remote_history(
    detector: PiiDetector, session: ManagedSession | None, tier: EffectiveRequestPolicy
) -> AnalysisCache | None:
    config: Final = detector.config
    if not config.remote_analyzer_url and not config.text_llm:
        return None
    enforce_local_only_boundaries(
        {}, config, local_only=config.local_only or tier.local_only, has_external_model_provider=False
    )
    return _session_history(config, session, tier)


def _session_history(
    config: LocalPresidioConfig, session: ManagedSession | None, tier: EffectiveRequestPolicy
) -> AnalysisCache | None:
    if not session or any((tier.no_retention, config.default_no_retention, config.session_map_ttl_seconds <= 0)):
        return None
    digest: Final = session.digest
    if not digest:
        return None
    shared: Final = None if config.local_only or tier.local_only else session.cache
    cache: Final = shared or _local_history(config.analysis_cache_size)
    return AnalysisCache(cache, config, f"managed-chunks:v1:{digest}:{tier.policy_version}")


def _field_workers(cfg: LocalPresidioConfig, needed: Mapping[str, str], pending: tuple[str, ...]) -> int:
    if len(pending) < 2 or not cfg.remote_analyzer_url:
        return 1
    if cfg.qwen_text_enabled and cfg.attachment_vision and all(text_route(needed[text]) for text in pending):
        return min(len(pending), cfg.attachment_vision.concurrency)
    if cfg.remote_analyzer_concurrency >= 2 and not cfg.remote_analyzer_fallback_to_local:
        return 2
    return 1


def _detect_fields(
    detector: PiiDetector, needed: Mapping[str, str], analyses: Mapping[str, OnnxAnalysis]
) -> Mapping[str, tuple[Match, ...]]:
    def detect(fields: tuple[str, ...]) -> Mapping[str, tuple[Match, ...]]:
        return {text: _detected(text, needed[text], detector, analyses[text]) for text in fields}

    pending: Final = tuple(text for text, analysis in analyses.items() if analysis.pending)
    width: Final = _field_workers(detector.config, needed, pending)
    if width == 1:
        return detect(tuple(needed))

    queue: Final = SimpleQueue[str]()
    for field_text in pending:
        queue.put(field_text)
    stopped: Final = Event()

    def fields() -> Iterator[str]:
        while not stopped.is_set():
            try:
                yield queue.get_nowait()
            except Empty:
                return

    def drain() -> Mapping[str, tuple[Match, ...]]:
        try:
            return {text: _detected(text, needed[text], detector, analyses[text]) for text in fields()}
        except BaseException:
            stopped.set()
            raise

    cached: Final = tuple(text for text, analysis in analyses.items() if not analysis.pending)
    with ThreadPoolExecutor(max_workers=width - 1, thread_name_prefix="presidio-fields") as worker:
        others: Final = tuple(worker.submit(copy_context().run, drain) for _ in range(width - 1))
        completed: Final = dict(drain())
        for task in others:
            completed.update(task.result())
        completed.update(detect(cached))
        return completed


def _analyze_fields(
    fields: _Fields,
    secrets: Mapping[str, tuple[DetectedEntity, ...]],
    detector: PiiDetector,
    context: ScanContext,
    tier: EffectiveRequestPolicy,
    *,
    optional: bool,
    body_enabled: bool,
) -> Mapping[str, _FieldDetection]:
    def texts(indexes: frozenset[int] | range, *, exclude: bool = False) -> Iterator[str]:
        for index, slices in enumerate(fields):
            if (index in indexes) != exclude:
                yield from (text for _, text in slices)

    needed: Final = {
        text: _sample(text, secrets[text]) if text in secrets else text
        for text in dict.fromkeys(texts(range(len(fields))))
    }
    history: Final = _remote_history(detector, context.session, tier)
    pack: Final = detector.config.remote_analyzer_url and optional
    separate: Final = frozenset(texts(context.dialogue, exclude=True))
    dialogue: Final = (
        {text: sample for text, sample in needed.items() if text not in separate and not text_route(sample)}
        if pack and body_enabled and context.instructions
        else {}
    )
    try:
        acknowledgements: Final = frozenset(texts(context.acknowledgements)) - frozenset(
            texts(context.acknowledgements, exclude=True)
        )
        prepared: Final[Mapping[str, OnnxAnalysis]] = (
            dialogue_analyses(dialogue, detector, history, acknowledgements) if dialogue else {}
        )
        # A standalone field may still be split around metadata. Recheck its exact chunk key in the analyzer.
        keys: Final = {
            text: history.cache_key(sample)
            for text, sample in needed.items()
            if history
            and text not in prepared
            and not text_route(sample)
            and len(sample) <= detector.config.remote_analyzer_chunk_chars
        }
        hits: Final[Mapping[str, tuple[DetectedEntity, ...]]] = (
            history.load_chunks(tuple(keys.values())) if history and len(keys) > 1 else {}
        )

        def analysis_for(text: str) -> OnnxAnalysis:
            if text in prepared:
                return prepared[text]
            key: Final = keys.get(text)
            return OnnxAnalysis(
                chunks=history,
                prefetched=(key, hits[key]) if key and key in hits else None,
            )

        analyses: Final = {text: analysis_for(text) for text in needed}
        detected: Final = _detect_fields(detector, needed, analyses)
        return {text: _FieldDetection(items, analyses[text].qwen_ranges) for text, items in detected.items()}
    except DetectorExecutionError:
        raise HTTPException(503, "privacy_detector_unavailable") from None


def _covers_contact_list(text: str, guess: Match, contacts: Mapping[int, Match], ends: frozenset[int]) -> bool:
    if guess.category not in _CONTACT_TYPES:
        return False
    leading: Final = _CONTACT_GAP.match(text, guess.start, guess.end) if guess.start in ends else None
    cursor = leading.end() if leading else guess.start  # rebind-ok: advance past each complete contact and separator
    while item := contacts.get(cursor):
        if item.end >= guess.end:
            return item.end == guess.end and cursor > guess.start
        separator = _CONTACT_GAP.match(text, item.end, guess.end)
        if not separator:
            return False
        cursor = separator.end()
    return False


_FIELD_CODE: Final = re.compile(r"[A-Z]{1,8}-?[0-9]{1,12}(?=[\s,，;；。]|$)")
_SHORT_CODE: Final = re.compile(r"[A-Z]{1,3}-?[0-9]{1,4}[A-Z]?")
_RECORD_HEADING: Final = re.compile(
    rf"(?m)^[ \t]{{0,8}}(?P<code>{_SHORT_CODE.pattern})[:：][ \t]{{0,8}}"
    r"(?=(?:[\u4e00-\u9fff]{0,16}(?:登记|受理|处理|完成|收到|签收|核对|发放|入库|出库)[\u4e00-\u9fff]{0,12}"
    r"[ \t]{0,8}[0-9]{1,9}[ \t]{0,8}[件台套个箱份场条张单批项次册辆](?=[\s,，;；。]|$)"
    r"|(?i:(?:[a-z][a-z -]{0,40} )?(?:received|processed|completed|registered|shipped|delivered)"
    r"[ \t]{1,8}[0-9]{1,9}[ \t]{1,8}[a-z])))"
)
_RECORD_QUANTITY: Final = r"[0-9]{1,9}[ \t]*[件台套个箱份](?=[\s,，;；。]|$)"
_RECORD_CONTENT: Final = re.compile(rf"[:：][^。；;\r\n]{{0,48}}?(?<![A-Za-z0-9]){_RECORD_QUANTITY}")
_RECORD_TITLE: Final = re.compile(r"【(?:虚拟|模拟)?(?:演练|测试|用例|示例)[ \t]{1,8}")
_RECORD_LABEL: Final = r"[ \t]{0,8}(?:标记|题号|批次号?)[ \t:：]{1,8}"
_RECORD_FIELD: Final = re.compile(rf"(?:^|[\n,，;；。]){_RECORD_LABEL}\Z")
_RECORD_LINE: Final = re.compile(rf"{_RECORD_LABEL}{_SHORT_CODE.pattern}(?=[\r\n]|$)")
_RECORD_END: Final = re.compile(r"(?:$|[\r\n,，;；。]|[ \t]{1,8}(?:仓位|库位|货位|联系人)[ \t:：])")
_RECORD_STATUS: Final = re.compile(rf"[ \t]+{WORKFLOW_STATUS}")

_BARE_WORKFLOW: Final = re.compile(rf"(?<![A-Za-z0-9_-]){_WORKFLOW_ID.pattern}(?={_RECORD_STATUS.pattern})")
_TEAM_VALUE: Final = re.compile(rf"[ \t]+{_RECORD_QUANTITY}")


def _business_fields(
    text: str, policy: Privacy, enabled: bool, ranges: InputRanges, category: Category | None
) -> Iterator[Match]:
    if category is None:
        return
    action: Final = policy.mode(category)
    if action == "off" or not (enabled or action == "block"):
        return
    rule: Final = "BUSINESS_ACCOUNT" if category == "TERM" else "ACCOUNT"
    for record in _BARE_WORKFLOW.finditer(text):
        if action == "block" or range_is_within_any(*record.span(), ranges):
            yield Match(*record.span(), category, rule, action)


def _storage_label(text: str, item: Match) -> bool:
    if item.category != "PERSON" or item.action != "replace":
        return False
    if text[item.start : item.end] not in {"仓位", "库位", "货位", "工位"}:
        return False
    before: Final = text[max(0, item.start - 12) : item.start].rstrip(" \t")
    after: Final = text[item.end : item.end + 32].lstrip(" \t")
    return before.endswith("联系") and _FIELD_CODE.match(after) is not None


def _short_record_code(text: str, item: Match) -> bool:
    if item.action != "replace" or not item.preferred:
        return False
    if item.category == "ORGANIZATION":
        line_start: Final = text.rfind("\n", max(0, item.start - 18), item.start) + 1
        heading: Final = _RECORD_HEADING.match(text, line_start)
        return heading is not None and heading.start("code") < item.start and heading.end("code") == item.end
    if item.category != "ADDRESS":
        return False
    if not _SHORT_CODE.fullmatch(text, item.start, item.end):
        return False
    if item.start == 0:
        return text[item.end - 1].isalpha() and _RECORD_CONTENT.match(text, item.end) is not None
    if text.startswith("】", item.end):
        return _RECORD_TITLE.fullmatch(text, 0, item.start) is not None
    label: Final = _RECORD_FIELD.search(text, max(0, item.start - 20), item.start)
    return label is not None and _RECORD_END.match(text, item.end) is not None


def _trim_address_at_record(text: str, item: Match) -> Match:
    if item.category != "ADDRESS" or item.action != "replace" or not item.preferred:
        return item
    split: Final = text.rfind("\n", max(item.start + 1, item.end - 64), item.end)
    if split < 0:
        return item
    boundary: Final = split - 1 if text[split - 1] == "\r" else split
    if boundary <= item.start:
        return item
    heading: Final = _RECORD_HEADING.match(text, split + 1)
    if heading:
        if item.end < heading.end("code"):
            return item
        if item.end > heading.end() and not is_generic_unit(text, heading.end(), item.end):
            return item
    elif not is_generic_unit(text, split + 1, item.end):
        label: Final = _RECORD_LINE.match(text, split + 1)
        if not label or label.end() != item.end:
            return item
    return Match(item.start, boundary, item.category, item.rule, item.action, preferred=True)


def _organization_field(text: str, item: Match, policy: Privacy, reviewed: InputRanges) -> Match | None:
    if item.category != "ORGANIZATION" or item.action != "replace":
        return item
    before: Final = text[max(0, item.start - 16) : item.start].rstrip(" \t:：")
    if before.endswith(("订单", "工单", "售后单", "运单", "单号")):
        code: Final = _FIELD_CODE.match(text, item.start)
        if code and code.end() == item.end:
            return None
    if _WORKFLOW_ID.fullmatch(text, item.start, item.end) and _RECORD_STATUS.match(text, item.end):
        action: Final = policy.mode("TERM")
        if action != "off" and not has_login_context(before):
            return Match(item.start, item.end, "TERM", "BUSINESS_ACCOUNT", action)
    if range_is_within_any(item.start, item.end, reviewed):
        return item
    for field_match in _TEAM_FIELD.finditer(text, max(0, item.start - 41), min(len(text), item.end + 33)):
        left, right = field_match.span("team")
        if left <= item.start and item.end <= right:
            return Match(left, right, item.category, item.rule, item.action, preferred=item.preferred)
    return item


def _operational_role(text: str, item: Match) -> bool:
    candidate: Final = item.category in {"ORGANIZATION", "PERSON"} or (item.category == "ADDRESS" and item.preferred)
    return candidate and item.action == "replace" and is_generic_unit(text, item.start, item.end)


def _field_matches(
    text: str, extra: Iterable[Match], policy: Privacy, ranges: InputRanges | None, reviewed_orgs: InputRanges
) -> Iterator[Match]:
    for item in extra:
        if _operational_role(text, item):
            continue
        candidate = _organization_field(text, item, policy, reviewed_orgs)
        if candidate is None or _short_record_code(text, candidate):
            continue
        if ranges is not None and not range_is_within_any(candidate.start, candidate.end, ranges):
            yield item
        else:
            yield _trim_address_at_record(text, candidate)


def _remote_addresses(text: str, matches: tuple[Match, ...]) -> Iterator[Match]:
    starts: Final = frozenset(m.start for m in matches if m.category == "ADDRESS")
    for item in matches:
        if item.category != "ADDRESS" or not item.preferred:
            continue
        boundary = remote_address_end(text, item.end, starts)
        for left, right in split_address_list(text, item.start, boundary, remote=True):
            yield Match(left, right, item.category, item.rule, item.action, preferred=True)


def _contact_introductions(text: str, matches: tuple[Match, ...]) -> Iterator[tuple[int, Match]]:
    for item in matches:
        if item.preferred and item.category in {"PERSON", "ORGANIZATION"}:
            for offset in range(chinese_contact_intro(text, item.start), item.start):
                yield offset, item


def _address_matches(text: str, matches: tuple[Match, ...]) -> Iterator[Match]:
    introductions: Final = dict(_contact_introductions(text, matches))
    preferred: Final = tuple(_remote_addresses(text, matches))
    protected: Final = tuple(sorted((m.start, m.end) for m in preferred))
    primary: Final = {m.start: m for m in preferred}
    ends: Final = frozenset(m.end for m in primary.values())
    yield from preferred
    for item in matches:
        if item.category != "ADDRESS":
            yield item
            continue
        if item.preferred:
            continue
        if item.start in primary and primary[item.start].end >= item.end:
            continue
        if primary and _covers_contact_list(text, item, primary, ends):
            continue
        for left, right in split_address_list(text, item.start, item.end, protected=protected):
            if left in primary and primary[left].end >= right:
                continue
            contact = introductions.get(left)
            start = contact.start if contact and contact.start < right <= contact.end else left
            yield Match(start, right, item.category, item.rule, item.action)


def _visual_matches(text: str, policy: Privacy, spans: tuple[SpanTuple, ...], enabled: bool) -> Iterator[Match]:
    for start, end, kind, _ in spans:
        category = _CATEGORIES.get(kind)
        if category is not None:
            action = policy.mode(category)
            if action == "replace" and category == "PHONE" and _MASKED_MOBILE.fullmatch(compact(text[start:end])):
                continue
            if action == "block" or (enabled and action != "off"):
                if category == "EMAIL":
                    yield _detected_email(text, start, end, action)
                else:
                    yield Match(start, end, category, category, action)


def _ocr_value(match: Match, labels: Mapping[int, DetectedEntity]) -> Match:
    # The legacy secret pattern can cover a field whose value was also matched separately.
    if match.category == "SECRET" and match.action == "mask":
        value: Final = labels.get(match.start)
        if value and value.start < match.end <= value.end:
            return replace(match, start=value.start)
    return match


def _ocr_masks(text: str, matches: tuple[Match, ...], labels: Mapping[int, DetectedEntity]) -> Iterator[Match]:
    # A repeated label can itself look like the preceding field's value. Require a separate mask for the real value.
    repeated: Final = {
        (item.start, item.end, _CREDENTIALS.get(item.entity_type, "SECRET")): value
        for item in labels.values()
        if (value := labels.get(item.start))
        and value.entity_type == item.entity_type
        and text[item.start - 1] in " \t"
        and item.end <= value.end
        and not re.search(r"[:：=＝\s]", text[value.start : value.end])
    }
    confirmed: Final[frozenset[Match]] = frozenset(matches) if repeated else frozenset()
    for match in matches:
        narrowed = _ocr_value(match, labels)
        target = repeated.get((narrowed.start, narrowed.end, narrowed.category))
        if target and narrowed.action == "mask" and replace(narrowed, start=target.start, end=target.end) in confirmed:
            continue
        yield narrowed


def _ocr_layout_match(text: str, match: Match, local: Match | None) -> bool:
    if match.action != "replace" or match.category not in {"PERSON", "ADDRESS"}:
        return False
    address: Final = match.category == "ADDRESS"
    if is_ocr_layout_label(text, match.start, match.end, address=address):
        return True
    if not address or not match.preferred or not local:
        return False
    return local.category == "ADDRESS" and is_ocr_footer(text, local.end, match.end)


_WORD_COLUMN: Final = re.compile(
    rf"[\t\n](?:(?:业务|部署|服务|运行|任务|发布)?状态|(?:维护|停机|服务|预计|计划)?时长)(?={HSPACE}+\S)"
)


@dataclass(frozen=True, slots=True)
class _WordView:
    source: int
    compact: int
    positions: tuple[int, ...]

    def project(self, matches: tuple[Match, ...], visible: tuple[Match, ...], text: str) -> Iterator[Match]:
        # A complete mailbox in its own column wins over one joined to a neighboring order code.
        mailboxes: Final = frozenset(
            chain.from_iterable(range(m.start, m.end) for m in visible if m.category == "EMAIL")
        )
        folded: Final = (
            {m.end("local"): _email_bounds(m) for m in _PATTERNS["EMAIL"].finditer(text.replace("@\t", "@\n"))}
            if "@\t" in text
            else {}
        )
        # A joined mask may append the next column label to an already protected value. Keep any other extension.
        columns: Final = {
            (m.start, column.end())
            for m in visible
            if m.category == "SECRET" and m.action == "mask" and (column := _WORD_COLUMN.match(text, m.end))
        }
        for match in matches:
            start, end = self.positions[match.start], self.positions[match.end - 1] + 1
            if match.category == "SECRET" and match.action == "mask" and (start, end) in columns:
                continue
            if match.category == "EMAIL" and match.action != "block":
                at = text.find("@", start, end)
                if at in mailboxes:
                    continue
                if at in folded:
                    left, right = folded[at]
                    yield replace(match, start=left, end=right)
                    continue
                if end - 1 in mailboxes:
                    continue
            yield replace(match, start=start, end=end)


def _field_sample(text: str, credentials: tuple[DetectedEntity, ...], labels: Mapping[int, DetectedEntity]) -> str:
    # Hide the label too. A blanked value can otherwise make the analyzer read the next field as a credential.
    fields: Final = tuple(replace(item, start=start) for start, item in labels.items())
    return _sample(text, (*credentials, *fields))


def _word_samples(
    views: tuple[_WordView, ...],
    parts: tuple[tuple[Source, str], ...],
    secrets: Mapping[str, tuple[DetectedEntity, ...]],
) -> Iterator[tuple[int, str]]:
    def sample(content: str) -> str:
        items: Final = secrets.get(content, ())
        labels: Final[Mapping[int, DetectedEntity]] = ocr_credential_labels(content, items) if items else {}
        return _field_sample(content, items, labels)

    # A credential visible in either layout must be hidden in both before any remote analysis.
    for view in views:
        text = parts[view.source][1]
        joined = parts[view.compact][1]
        visible = list(sample(text))
        compact = sample(joined)
        for pos, char in zip(view.positions, compact, strict=True):
            if char != visible[pos]:
                visible[pos] = " "
        yield view.source, "".join(visible)
        yield view.compact, "".join(visible[pos] for pos in view.positions)


_ECHO_TOKEN: Final = re.compile(r"(?<![A-Za-z0-9_.~+/@-])[A-Za-z0-9._~+/-]{16,}={0,2}(?![A-Za-z0-9_.~+/@=-])")


def _strong_tokens(values: Iterable[str]) -> frozenset[str]:
    return frozenset(
        value
        for value in values
        if _ECHO_TOKEN.fullmatch(value) and not value.isalpha() and re.search(r"[A-Za-z]", value)
    )


def _token_copies(text: str, values: frozenset[str], known: frozenset[tuple[int, int]]) -> Iterator[DetectedEntity]:
    if not values:
        return
    for match in _ECHO_TOKEN.finditer(text):
        if match[0] in values and match.span() not in known:
            yield DetectedEntity(*match.span(), "SECRET_ECHO", 1.0)


def _credential_echoes(
    candidates: Mapping[str, tuple[DetectedEntity, ...]], enabled: frozenset[str]
) -> Mapping[str, tuple[DetectedEntity, ...]]:
    # Match whole, case-sensitive tokens once per field. Never propagate short codes, numbers or ordinary words.
    def tokens() -> Iterator[str]:
        for text in enabled:
            for item in candidates[text]:
                if item.entity_type in ("API_KEY", "SECRET"):
                    yield text[item.start : item.end]

    values: Final = _strong_tokens(tokens())
    if not values:
        return candidates

    def echoes(text: str, items: tuple[DetectedEntity, ...]) -> Iterator[DetectedEntity]:
        known: Final = frozenset((item.start, item.end) for item in items if item.entity_type in ("API_KEY", "SECRET"))
        yield from _token_copies(text, values, known)

    return {text: (*items, *echoes(text, items)) if text in enabled else items for text, items in candidates.items()}


def _page_credentials(page: str) -> tuple[DetectedEntity, ...]:
    # The native text and OCR can contain the same password, with a label in only one layer.
    items: Final = ocr_credentials(page)
    passwords: Final = frozenset((item.start, item.end) for item in items if item.entity_type == "PASSWORD")
    if not passwords:
        return items
    values: Final = _strong_tokens(page[start:end] for start, end in passwords)
    return (*items, *_token_copies(page, values, passwords))


def _document_credentials(text: str, ranges: InputRanges) -> tuple[DetectedEntity, ...]:
    if not ranges:
        return tuple(iter_execution_secret_candidates(text))

    def detected() -> Iterator[DetectedEntity]:
        yield from iter_execution_secret_candidates(text)
        for start, end in ranges:
            for item in _page_credentials(text[start:end]):
                yield replace(item, start=start + item.start, end=start + item.end)

    return tuple(dict.fromkeys(detected()))


def _qwen_coverage(
    fields: tuple[tuple[int, str], ...], cache: Mapping[str, _FieldDetection], cfg: LocalPresidioConfig
) -> Mapping[Category, InputRanges]:
    def absolute_ranges() -> Iterator[tuple[int, int]]:
        for offset, value in fields:
            for start, end in cache[value].qwen_ranges:
                yield offset + start, offset + end

    intervals: Final = tuple(absolute_ranges())
    if not intervals:
        return {}
    return {
        category: intervals
        for category in _SEMANTIC_PATTERNS
        if (cfg.detect_address if category == "ADDRESS" else _ENTITIES[category] in cfg.entities)
    }


def _unreviewed_matches(
    text: str, policy: Privacy, ranges: InputRanges, covered: Mapping[Category, InputRanges]
) -> Iterator[Match]:
    for category in _SEMANTIC_PATTERNS:
        action = policy.mode(category)
        if action in ("off", "block"):
            continue
        reviewed = covered.get(category, ())
        if reviewed and all(range_is_within_any(start, end, reviewed) for start, end in ranges):
            continue
        # A match straddling a hidden region still needs local protection.
        for item in _semantic_matches(text, category, action, ranges):
            if not range_is_within_any(item.start, item.end, reviewed):
                yield item


class PageTextChanged(Exception):
    """Local high-resolution retry changed the field text, invalidating its earlier offsets."""


def _inspect_fields(
    context: ScanContext,
    parts: tuple[tuple[Source, str], ...],
    has_text: bool,
    analyze: Callable[[], Mapping[str, _FieldDetection]],
) -> tuple[Mapping[int, tuple[SpanTuple, ...]], Mapping[str, _FieldDetection]]:
    pending: Final = context.pending_pages
    if pending is None:
        return {}, analyze() if has_text else {}

    def classify() -> Mapping[int, tuple[SpanTuple, ...]]:
        pages: Final = dict(zip(context.ocr_fields, pending.classified, strict=True))
        if any(parts[i][1] != page.scan.text for i, page in pages.items()):
            raise PageTextChanged
        return {i: page.spans for i, page in pages.items()}

    if not has_text:
        return classify(), {}
    # Do not start either provider until all local body and page checks succeed.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="presidio-body") as pool:
        future: Final = pool.submit(copy_context().run, analyze)
        return classify(), future.result()


def _scan_fields(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    detector: PiiDetector,
    context: ScanContext,
    tier: EffectiveRequestPolicy,
    ranges: Mapping[int, InputRanges],
    model_ranges: Mapping[int, InputRanges],
    inline: Mapping[int, InputRanges],
    views: tuple[_WordView, ...],
) -> tuple[tuple[Match, ...], ...]:
    active: Final[frozenset[Category]] = frozenset(c for c in _ENTITIES if c != "TERM" and policy.mode(c) != "off")
    blocking: Final = any(policy.mode(c) == "block" for c in active)
    keys: Final = tuple(
        (text, policy.enabled(src, prefs), ranges.get(i, ((0, len(text)),))) for i, (src, text) in enumerate(parts)
    )
    terms: Final = {enabled: _terms(policy, enabled) for enabled in frozenset(flag for _, flag, _ in keys)}
    always_scan: Final = blocking or any(policy.mode(kind) == "block" for kind in _MASK_ONLY)
    ocr_texts: Final = frozenset(parts[i][1] for i in context.ocr_fields)
    document_ocr: Final[dict[str, InputRanges]] = {}  # mutable-ok: collect every layout before caching by text
    for i, windows in context.ocr_ranges.items():
        content = parts[i][1]
        document_ocr[content] = tuple(dict.fromkeys((*document_ocr.get(content, ()), *windows)))
    candidates: Final = {
        text: _page_credentials(text) if text in ocr_texts else _document_credentials(text, document_ocr.get(text, ()))
        for text in dict.fromkeys(text for text, enabled, _ in keys if enabled or always_scan)
    }
    secrets: Final = (
        _credential_echoes(candidates, frozenset(text for text, enabled, _ in keys if enabled))
        if policy.mode("SECRET") == "mask"
        else candidates
    )
    match_keys: Final = tuple((*key, inline.get(i, ()), i in context.login_fields) for i, key in enumerate(keys))
    matches_by_key: Final = {
        (text, enabled, windows, files, login): _matches(
            text, policy, enabled, terms[enabled], secrets.get(text, ()), windows, files, login
        )
        for text, enabled, windows, files, login in dict.fromkeys(match_keys)
    }

    labels: Final = {
        i: ocr_credential_labels(parts[i][1], items) for i in context.ocr_fields if (items := secrets.get(parts[i][1]))
    }

    local: Final = tuple(
        (
            *(_ocr_masks(key[0], matches_by_key[key], labels[i]) if i in labels else matches_by_key[key]),
            *_visual_matches(key[0], policy, context.visual.get(i, ()), key[1]),
        )
        for i, key in enumerate(match_keys)
    )
    if (
        context.unreadable_image
        or context.blocked_pages
        or any(any(m.action == "block" for m in matches) for matches in local)
    ):
        return local
    if not active or not (blocking or any(enabled for _, enabled, _ in keys)):
        return local

    samples: Final = dict(_word_samples(views, parts, secrets))

    def segments(index: int, text: str, enabled: bool) -> tuple[tuple[int, str], ...]:
        if index in context.visual or not text.strip() or not (blocking or enabled):
            return ()
        if index not in model_ranges and not labels.get(index):
            return ((0, samples.get(index, text)),)
        windows: Final = model_ranges.get(index, ((0, len(text)),))
        if not windows:
            return ()
        sample: Final = _field_sample(text, secrets[text], labels.get(index, {}))
        return tuple((start, sample[start:end]) for start, end in windows if sample[start:end].strip())

    fields: Final = tuple(segments(i, text, enabled) for i, (text, enabled, _) in enumerate(keys))
    # Keep local recognizers on whole mandatory fields, including text excluded from inference.
    local_samples: Final = {
        i: text
        for i, (text, enabled, windows) in enumerate(keys)
        if i in model_ranges and (blocking or (enabled and windows != model_ranges[i])) and text.strip()
    }
    local_hits: Final = {
        text: _detected(text, _sample(text, secrets.get(text, ())), detector, OnnxAnalysis(cached=()))
        for text in dict.fromkeys(local_samples.values())
    }
    optional: Final = policy.scope != "all" and not blocking

    visual, cache = _inspect_fields(
        context,
        parts,
        any(fields),
        lambda: _analyze_fields(
            fields, secrets, detector, context, tier, optional=optional, body_enabled=prefs.body_opt_in
        ),
    )

    def detected(index: int, covered: Mapping[Category, InputRanges]) -> Iterator[Match]:
        if index in local_samples:
            for hit in local_hits[local_samples[index]]:
                action = policy.mode(hit.category)
                if action == "block" or not range_is_within_any(hit.start, hit.end, covered.get(hit.category, ())):
                    yield Match(hit.start, hit.end, hit.category, hit.rule, action)
        for offset, text in fields[index]:
            for item in cache[text].matches:
                yield Match(
                    offset + item.start,
                    offset + item.end,
                    item.category,
                    item.rule,
                    policy.mode(item.category),
                    preferred=item.preferred,
                )

    def scan(index: int, src: Source, preflight: tuple[Match, ...]) -> tuple[Match, ...]:
        text, enabled, windows = keys[index]
        # Visual placeholders also mark filenames, which have no page classification.
        covered: Final[Mapping[Category, InputRanges]] = (
            dict.fromkeys(_SEMANTIC_PATTERNS, ((0, len(text)),))
            if index in context.ocr_fields and index in context.visual
            else _qwen_coverage(fields[index], cache, detector.config)
        )
        fallback: Final = _unreviewed_matches(text, policy, windows, covered) if enabled else ()
        baseline: Final = (*preflight, *fallback)
        contacts: Final = {m.start: m for m in baseline if m.category in _CONTACT_TYPES}
        ends: Final = frozenset(m.end for m in contacts.values())

        extra: Final = (
            m
            for m in detected(index, covered)
            if (m.category in active or m.category in _MASK_ONLY)
            and policy.mode(m.category) != "off"
            and (enabled or m.action == "block")
            and not (index in context.ocr_fields and _ocr_layout_match(text, m, contacts.get(m.start)))
            and not (m.action == "replace" and _covers_contact_list(parts[index][1], m, contacts, ends))
            and (
                index not in ranges
                or m.action == "block"
                or m.category in _MASK_ONLY
                or range_is_within_any(m.start, m.end, ranges[index])
            )
            # Only discard fuzzy replacement guesses at this position. The same text can also be a user value.
            and not (
                optional
                and src == "body"
                and index in context.symbols
                and m.category in {"PERSON", "ADDRESS", "ORGANIZATION"}
                and policy.mode(m.category) == "replace"
            )
        )
        resolved: Final = _field_matches(text, extra, policy, ranges.get(index), covered.get("ORGANIZATION", ()))
        return tuple(dict.fromkeys(_address_matches(text, (*baseline, *resolved))))

    return tuple(
        scan(i, src, (*matches, *_visual_matches(text, policy, visual[i], keys[i][1])) if i in visual else matches)
        for i, ((src, text), matches) in enumerate(zip(parts, local, strict=True))
    )


def _inline_files(text: str, direct: InputRanges) -> Iterator[re.Match[str]]:
    # A pasted opening tag must not consume the rest of the user's input or an appended attachment.
    for start, end in without_ranges(((0, len(text)),), direct):
        yield from DESKTOP_FILE_RE.finditer(text, start, end)


def _body_hits(matches: tuple[Match, ...], excluded: InputRanges) -> tuple[Match, ...]:
    # Credential masks bypass input ranges to protect generated context, but still respect the file choice.
    if not excluded:
        return matches
    return tuple(
        m
        for m in matches
        if m.category not in _MASK_ONLY
        or m.action == "block"
        or not any(left <= m.start < right for left, right in excluded)
    )


def _scan(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    detector: PiiDetector,
    context: ScanContext,
    tier: EffectiveRequestPolicy,
    ranges: Mapping[int, InputRanges],
    model_ranges: Mapping[int, InputRanges],
    word_breaks: Mapping[int, frozenset[int]],
    inline: Mapping[int, InputRanges] = MappingProxyType({}),
) -> tuple[tuple[Match, ...], ...]:
    if not word_breaks:
        return _scan_fields(parts, policy, prefs, detector, context, tier, ranges, model_ranges, inline, ())

    def view(index: int, offset: int) -> _WordView:
        positions: Final = tuple(i for i in range(len(parts[index][1])) if i not in word_breaks[index])
        return _WordView(index, offset, positions)

    views: Final = tuple(view(i, offset) for offset, i in enumerate(word_breaks, len(parts)))
    extra: Final[tuple[tuple[Source, str], ...]] = tuple(
        ("attachment", "".join(map(parts[v.source][1].__getitem__, v.positions))) for v in views
    )
    login: Final = context.login_fields.union(v.compact for v in views if v.source in context.login_fields)
    scanned: Final = _scan_fields(
        parts + extra,
        policy,
        prefs,
        detector,
        replace(context, login_fields=login),
        tier,
        ranges,
        model_ranges,
        inline,
        views,
    )
    combined: Final = list(scanned[: len(parts)])
    for v in views:
        direct = scanned[v.source]
        projected = v.project(scanned[v.compact], direct, parts[v.source][1])
        combined[v.source] = tuple(dict.fromkeys(chain(direct, projected)))
    return tuple(combined)


def _scan_with_files(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    detector: PiiDetector,
    context: ScanContext,
    tier: EffectiveRequestPolicy,
    *,
    split_sources: bool,
    word_breaks: Mapping[int, frozenset[int]],
) -> tuple[tuple[Match, ...], ...]:
    # Keep whole fields for mandatory checks. Optional analysis only sees the allowed slices at each position.
    users: Final = {
        **{
            i: direct_user_notice_ranges(parts[i][1])
            for i in context.users
            if i not in context.input_ranges and has_openclaw_user_wrapper(parts[i][1])
        },
        **context.input_ranges,
    }
    ranges: Final[Mapping[int, InputRanges]] = (
        {} if policy.scope == "all" else {**dict.fromkeys(context.trusted | context.instructions, ()), **users}
    )
    model_ranges: Final = {**dict.fromkeys(context.local_fields, ()), **users}

    # An example file in an instruction must not re-enter the detector via attachment extraction.
    def files() -> Iterator[tuple[int, re.Match[str]]]:
        for index, (source, text) in enumerate(parts):
            if source == "body" and "<file " in text:
                direct = context.input_ranges.get(index, ()) if split_sources else ()
                for block in _inline_files(text, direct):
                    if (
                        index not in ranges
                        or index in context.input_ranges
                        or range_is_within_any(block.start(), block.end(), ranges[index])
                    ):
                        yield index, block

    blocks: Final = tuple(islice(files(), _MAX_FILE_BLOCKS + 1))
    body_only: Final = split_sources and prefs.body_opt_in
    scan_files: Final = bool(blocks) and policy.requires_attachment_scan(prefs)
    if not blocks or not (scan_files or body_only):
        return _scan(parts, policy, prefs, detector, context, tier, ranges, model_ranges, word_breaks)
    if len(blocks) > _MAX_FILE_BLOCKS:
        raise HTTPException(422, "too_many_parts")

    # A fragment cut from a credential loses the context that masks it before remote recognition.
    samples: Final = {
        text: _sample(text, tuple(iter_execution_secret_candidates(text)))
        for text in dict.fromkeys(parts[index][1] for index, _ in blocks)
    }

    def fragments() -> Iterator[tuple[int, int, str]]:
        for index, block in blocks:
            sample = samples[parts[index][1]]
            if sample[block.start()] != "<" or sample[block.end(1) - 1] != ">":
                raise HTTPException(422, "ambiguous_attachment")
            for group in (1, 2):
                if block[group]:
                    yield index, block.start(group), block[group]

    fields: Final = tuple(fragments()) if scan_files else ()
    extra: Final[tuple[tuple[Source, str], ...]] = tuple(("attachment", value) for _, _, value in fields)
    # A truncated file still needs attachment checks, but without provenance it may be literal body text.
    excluded: Final = (
        {
            i: tuple(block.span() for _, block in group if i in context.input_ranges or block.end() < len(parts[i][1]))
            for i, group in groupby(blocks, key=lambda item: item[0])
        }
        if body_only
        else {}
    )
    windows: Final = {
        **ranges,
        **{i: tuple(without_ranges(ranges.get(i, ((0, len(parts[i][1])),)), files)) for i, files in excluded.items()},
    }
    model_windows: Final = {
        **model_ranges,
        **{i: windows[i] for i in excluded if i not in context.local_fields},
        **{
            len(parts) + j: ()
            for j, (i, offset, value) in enumerate(fields)
            if i in context.local_fields
            or (
                i in users
                and i not in context.input_ranges
                and not range_is_within_any(offset, offset + len(value), users[i])
            )
        },
    }
    inline: Final = {
        i: tuple(block.span(2) for _, block in group)
        for i, group in groupby(blocks, key=lambda item: item[0])
        if scan_files and policy.enabled("attachment", prefs)
    }
    spans: Final = _scan(
        parts + extra, policy, prefs, detector, context, tier, windows, model_windows, word_breaks, inline
    )
    embedded: Final[dict[int, list[Match]]] = {}  # mutable-ok: map file-local offsets back to the original message
    for (index, offset, _), matches in zip(fields, spans[len(parts) :], strict=True):
        embedded.setdefault(index, []).extend(
            replace(m, start=offset + m.start, end=offset + m.end, embedded=True) for m in matches
        )

    return tuple(
        (*embedded.get(i, ()), *_body_hits(hits, excluded.get(i, ()))) for i, hits in enumerate(spans[: len(parts)])
    )


def _tool_aliases(
    inputs: frozenset[int],
    matches: tuple[tuple[Match, ...], ...],
    edits: tuple[tuple[ReplacementEdit, ...], ...],
    restore: Mapping[str, str],
) -> Mapping[str, str]:
    # Only values from user content or tool results can authorize an alias. Never export enterprise terms.
    def eligible() -> Iterator[tuple[str, str]]:
        for i in inputs:
            for match, (_, _, alias) in zip(matches[i], edits[i], strict=True):
                if match.category != "TERM" and alias in restore:
                    yield alias, restore[alias]

    return MappingProxyType(dict(eligible()))


def _notice(
    cfg: LocalPresidioConfig,
    context: ScanContext,
    parts: tuple[tuple[Source, str], ...],
    matches: tuple[tuple[Match, ...], ...],
    edits: tuple[tuple[ReplacementEdit, ...], ...],
    restore: Mapping[str, str],
    engine: ConversationAnonymizer,
    requested: bool,
) -> tuple[str, PrivacyNotice | None]:
    if not restore or not (cfg.show_replacements or requested) or not context.notice_users:
        return "", None

    def entries() -> Iterator[NoticeEntry]:
        for i in sorted(context.notice_users):
            source, text = parts[i]
            direct = context.input_ranges.get(i)
            ranges = direct if direct is not None else direct_user_notice_ranges(text)
            for match, (start, end, alias) in zip(matches[i], edits[i], strict=True):
                if alias not in restore:
                    continue
                if (
                    source == "body"
                    and not (match.embedded and direct is not None)
                    and not range_is_within_any(start, end, ranges)
                ):
                    continue
                yield NoticeEntry(
                    "attachment" if match.embedded else source,
                    engine.replacement_key(text[start:end]),
                    alias,
                    match.category,
                )

    if requested:
        return "", structured_notice(cfg, entries())
    text, shown = user_replacements(
        (
            (
                parts[i][1],
                tuple(
                    edit for m, edit in zip(matches[i], edits[i], strict=True) if not m.embedded and edit[2] in restore
                ),
                context.input_ranges.get(i),
            )
            for i in sorted(context.notice_users)
            if parts[i][0] == "body"
        ),
        engine,
    )
    return turn_notice(cfg, text, shown), None


def _merge_for_text(text: str, matches: tuple[Match, ...]) -> tuple[Match, ...]:
    expression: Final = _ARITHMETIC.match(text)
    if not expression:
        return _merge(text, matches)
    operands: Final = (expression.span(1), expression.span(2))
    return _merge(
        text,
        tuple(
            m for m in matches if not (m.category == "PHONE" and m.action == "replace" and (m.start, m.end) in operands)
        ),
    )


def _merge_replacements(
    parts: tuple[tuple[Source, str], ...],
    spans: tuple[tuple[Match, ...], ...],
    policy: Privacy,
    scan: ScanContext,
) -> tuple[tuple[Match, ...], ...]:
    # A masked login cannot acquire a reversible alias from a different record in the same request.
    def masked_logins() -> Iterator[str]:
        for (_, text), matches in zip(parts, spans, strict=True):
            yield from (text[m.start : m.end] for m in matches if m.category == "ACCOUNT" and m.action == "mask")

    masked_accounts: Final = frozenset(masked_logins())

    def replacements(index: int, source: Source, text: str, matches: tuple[Match, ...]) -> tuple[Match, ...]:
        safe: Final = (
            tuple(
                replace(m, action="mask")
                if m.rule == "BUSINESS_ACCOUNT" and m.action == "replace" and text[m.start : m.end] in masked_accounts
                else m
                for m in matches
            )
            if masked_accounts
            else matches
        )
        # The provider needs the same call ID on both sides of a tool exchange. Its numeric suffix can look like a card.
        if source == "body" and policy.scope != "all" and index in scan.numeric_call_ids:
            return _merge(text, tuple(m for m in safe if not (m.category == "CARD" and m.action == "replace")))
        return _merge_for_text(text, safe)

    return tuple(
        replacements(i, src, text, matches) for i, ((src, text), matches) in enumerate(zip(parts, spans, strict=True))
    )


def managed_tier(cfg: LocalPresidioConfig, metadata: Mapping[str, object] | None) -> EffectiveRequestPolicy:
    # The caller may restrict access, but must not override the configured tenant policy.
    restrictions: Final = {
        k: v
        for k, v in (metadata or {}).items()
        if k in ("privacy_policy", "request_privacy_policy", "app_privacy_policy")
    }
    return evaluate_policy_intersection({"metadata": restrictions}, cfg)


def mask_spend_texts(texts: tuple[str, ...], policy: Privacy, detector: PiiDetector) -> tuple[str, ...]:
    categories: Final[tuple[Category, ...]] = (*_ENTITIES, "SECRET", *_CREDENTIALS.values())
    masking: Final = Privacy(
        scope="all",
        rules={category: "mask" for category in categories},
        keywords=policy.keywords,
        identifiers=policy.identifiers,
    )
    checked: Final = protect(
        tuple(("body", text) for text in texts), masking, Preferences(), detector=detector, allow_text_llm=False
    )
    if checked.blocked or not checked.allow_message_logging:
        return ()
    if not checked.hits:
        return checked.texts

    # A reply may repeat a name or credential without the label that identified it in the request.
    def values() -> Iterator[str]:
        for text, edits in zip(texts, checked.edits, strict=True):
            if edits:
                yield from (text[start:end] for start, end, _ in edits)
                yield from (text[hit.start : hit.end] for hit in iter_execution_secret_candidates(text))

    matcher: Final = stream_restorer(dict.fromkeys(values(), "[REDACTED]"))
    return tuple(matcher.feed("", text, True)[0] for text in checked.texts)


def vision_categories(kinds: tuple[str, ...]) -> Mapping[str, str]:
    return {c: k for c, k in _ENTITIES.items() if c not in ("TERM", "OTHER_IP") and k in kinds}


def managed_pages(
    inputs: tuple[tuple[bytes, str], ...],
    policy: Privacy,
    prefs: Preferences,
    metadata: Mapping[str, object] | None,
    deadline: float,
    session: ManagedSession,
) -> tuple[tuple[Page, ...], PageBatch | None, tuple[Category, ...]] | None:
    cfg: Final = gateway_detector().config
    vision: Final = cfg.attachment_vision
    if not vision:
        raise HTTPException(503, "attachment_vision_unavailable")
    tier: Final = managed_tier(cfg, metadata)
    enabled: Final = policy.enabled("attachment", prefs)
    terms: Final = _terms(policy, enabled)
    categories: Final = vision_categories(
        tuple(k for c, k in _ENTITIES.items() if policy.mode(c) == "block" or (enabled and policy.mode(c) != "off"))
    )

    blocked: Final[dict[Category, None]] = {}  # mutable-ok: collect local OCR categories across pages

    def reject_blocked_pages(kinds: tuple[str, ...]) -> None:
        # Never send credentials to vision, even when the text policy allows masking or opt-out.
        if kinds or blocked:
            categories: Final[tuple[Category, ...]] = tuple(_CREDENTIALS.get(kind, "SECRET") for kind in kinds)
            raise PrivacyBlocked(tuple(("attachment", category) for category in (*categories, *blocked)))

    def check(text: str) -> tuple[SpanTuple, ...]:
        hits: Final = _matches(text, policy, enabled, terms, (), ((0, len(text)),))
        for hit in hits:
            if hit.action == "block":
                blocked[hit.category] = None
        return ()

    constraints: Final = extract_privacy_constraints({"metadata": metadata or {}}, cfg)
    restricted: Final = tier.local_only or tier.no_retention or restrict_external(cfg, constraints)
    try:
        batch: Final = prepare_pages(
            vision,
            inputs,
            categories,
            check,
            restricted=restricted,
            deadline=deadline,
            before_classify=reject_blocked_pages,
            history=None if restricted else _session_history(cfg, session, tier),
        )
        # A model-detected block must stop the body before it can leave the gateway.
        blocking: Final = any(policy.mode(c) == "block" for c in _ENTITIES if c != "TERM")
        eligible: Final = categories and vision.concurrency > 1 and policy.enabled("body", prefs)
        if eligible and not blocking and text_endpoint(cfg, constraints, tier):
            return batch.pages, batch, ()
        final_pages: Final = batch.classified
    except PrivacyBlocked as exc:
        return (), None, tuple(category for _, category in exc.reasons)
    except HTTPException as exc:
        if exc.status_code == 422 and exc.detail == "no_image_text":
            # Complete the local body checks before reporting an unreadable attachment.
            return None
        raise
    return final_pages, None, ()


def _blocked_protection(
    parts: tuple[tuple[Source, str], ...],
    spans: tuple[tuple[Match, ...], ...],
    blocked_pages: tuple[Category, ...],
) -> Protection | None:
    # Auditing coalesces overlapping spans. Capture distinct categories before merging.
    reasons: Final[dict[BlockReason, None]] = {}  # mutable-ok: ordered source/category set across parts
    hits: Final[list[Hit]] = []  # mutable-ok: collect coalesced audit spans
    for (src, text), matches in zip(parts, spans, strict=True):
        blocked = tuple(m for m in matches if m.action == "block")
        for m in sorted(blocked, key=lambda item: (item.start, -item.end)):
            reasons["attachment" if m.embedded else src, m.category] = None
        for m in _merge(text, blocked):
            hits.append(
                Hit(
                    source="attachment" if m.embedded else src,
                    category=m.category,
                    rule_id=m.rule,
                    action="block",
                    placeholder="",
                    count=1,
                )
            )
    if blocked_pages:
        raise PrivacyBlocked((*reasons, *(("attachment", cat) for cat in blocked_pages)))
    if not hits:
        return None
    return Protection((), tuple(hits), MappingProxyType({}), True, block_reasons=tuple(reasons))


def _hidden_checks(
    parts: tuple[tuple[Source, str], ...], merged: tuple[tuple[Match, ...], ...], context: ScanContext | None
) -> frozenset[str]:
    # Apply the current question to contacts throughout the resent conversation.
    # Files, tool results and earlier questions cannot request a check.
    contacts: Final = frozenset(m.category for m in chain.from_iterable(merged) if m.category in ("PHONE", "EMAIL"))
    if not contacts:
        return frozenset()
    users: Final = context.users & context.notice_users if context else frozenset(range(len(parts)))

    def questions() -> Iterator[str]:
        for i in sorted(users):
            source, text = parts[i]
            if source != "body":
                continue
            direct = context.input_ranges.get(i) if context else None
            ranges = direct if direct is not None else direct_user_notice_ranges(text)
            files = tuple(m.span() for m in DESKTOP_FILE_RE.finditer(text)) if "<file " in text else ()
            for start, end in without_ranges(ranges, files):
                yield text[start:end]

    return requested_checks("\n".join(questions())) & contacts


def _batch_reply_fields(question: str, attachment: str | None, organizations: tuple[str, ...]) -> ReplyFields | None:
    if attachment is not None:
        return batch_fields(question, attachment.partition("\n")[2], organizations)
    if question.startswith("批次"):
        text: Final = question.removesuffix("。")
        boundary: Final = max(text.rfind("。"), text.rfind("\n"))
        if boundary < 0:
            return None
        return batch_fields(text[boundary + 1 :], text[:boundary], organizations)
    parts: Final = re.split(r"[。\n]", question, maxsplit=1)
    return batch_fields(parts[0], parts[1], organizations) if len(parts) == 2 else None


def _reply_fields(
    parts: tuple[tuple[Source, str], ...],
    scan: ScanContext,
    output: Sequence[str],
    matches: tuple[tuple[Match, ...], ...],
    edits: tuple[tuple[ReplacementEdit, ...], ...],
    hidden: frozenset[str],
) -> ReplyFields | None:
    current: Final = scan.notice_users & scan.users
    # Tool definitions authorize argument restoration, not a tool turn. Actual tool
    # calls are excluded by the response handlers, including fragmented deltas.
    if len(current) != 1:
        return None
    index: Final = next(iter(current))
    source, text = parts[index]
    if source != "body" or "<file " in text:
        return None
    trailing: Final = frozenset(i for i in scan.dialogue if i > index)
    if any(i not in scan.users or scan.input_ranges.get(i) != () for i in trailing - scan.completed_tool_turns):
        return None
    explicit: Final = scan.input_ranges.get(index)
    direct: Final = explicit if explicit is not None else direct_user_notice_ranges(text)
    if len(direct) != 1:
        return None
    start, end = direct[0]

    # Input offsets refer to the original wire message. Project both boundaries
    # into the sanitized text without slicing through a replacement.
    def projected(offset: int) -> int | None:
        shift = 0  # rebind-ok: accumulate length differences before this boundary
        for left, right, replacement in edits[index]:
            if left >= offset:
                break
            if right > offset:
                return None
            shift += len(replacement) - (right - left)
        return offset + shift

    first, last = projected(start), projected(end)
    if first is None or last is None:
        return None
    question: Final = output[index][first:last].strip()
    if trailing & scan.completed_tool_turns:
        return contact_fields(question, hidden, after_tools=True)
    if "批次" in question and "箱数" in question:
        files: Final = scan.notice_users - current
        if len(files) > 1:
            return None
        record: Final = next(iter(files), index)
        if files and (parts[record][0] != "attachment" or record in scan.visual):
            return None
        organizations: Final = tuple(
            change[2]
            for match, change in zip(matches[record], edits[record], strict=True)
            if match.category == "ORGANIZATION" and match.action == "replace" and change[2] != "[REDACTED]"
        )
        return _batch_reply_fields(question, output[record] if files else None, organizations)
    aliases: Final = tuple(
        edit[2]
        for item, edit in zip(matches[index], edits[index], strict=True)
        if item.rule == "BUSINESS_ACCOUNT" and item.action == "replace" and edit[2] != "[REDACTED]"
    )
    emails: Final = (
        tuple(
            edit[2]
            for item, edit in zip(matches[index], edits[index], strict=True)
            if item.category == "EMAIL"
            and item.action == "replace"
            and edit[2] not in ("[REDACTED]", UNAVAILABLE)
            and start <= edit[0] < edit[1] <= end
        )
        if "岗位" in question and scan.notice_users == current
        else ()
    )
    fields: Final = requested_fields(question, aliases, hidden, emails)
    return _with_prior_count(fields, scan, output, index)


def _with_prior_count(
    fields: ReplyFields | None, scan: ScanContext, output: Sequence[str], index: int
) -> ReplyFields | None:
    if not fields or fields.quantity or not fields.phone_label:
        return fields
    previous: Final = index - 2
    if previous not in scan.users or previous in scan.input_ranges:
        return fields
    if index - 1 not in scan.dialogue - scan.users - scan.completed_tool_turns:
        return fields
    return fields.with_prior_count(output[previous])


def protect(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    *,
    detector: PiiDetector | None = None,
    context: ScanContext | None = None,
    metadata: Mapping[str, object] | None = None,
    word_breaks: Mapping[int, frozenset[int]] = MappingProxyType({}),
    ocr_ranges: Mapping[int, InputRanges] = MappingProxyType({}),
    allow_text_llm: bool = True,
) -> Protection:
    analyzer: Final = detector or gateway_detector()
    cfg: Final = analyzer.config
    policy_tier: Final = managed_tier(cfg, metadata)
    base: Final = context or ScanContext()
    scan: Final = replace(base, ocr_ranges=ocr_ranges) if ocr_ranges else base
    limits: Final = extract_privacy_constraints({"metadata": metadata or {}}, cfg)
    tier: Final = replace(
        policy_tier,
        local_only=policy_tier.local_only or limits.local_only,
        no_retention=policy_tier.no_retention or limits.no_retention,
    )
    endpoint: Final = text_endpoint(cfg, limits, tier) if allow_text_llm else None
    with remote_analysis_budget(cfg, endpoint=endpoint):
        spans: Final = _scan_with_files(
            parts,
            policy,
            prefs,
            analyzer,
            scan,
            tier,
            word_breaks=word_breaks,
            split_sources=(
                policy.scope == "user"
                and prefs.body_opt_in != prefs.attachment_opt_in
                and session_choices(metadata) is not None
            ),
        )

    rejection: Final = _blocked_protection(parts, spans, scan.blocked_pages)
    if rejection:
        return rejection
    if scan.unreadable_image:
        raise HTTPException(422, "no_image_text")

    merged: Final = _merge_replacements(parts, spans, policy, scan)
    hidden: Final = _hidden_checks(parts, merged, context)
    mask_only: Final = _MASK_ONLY | hidden

    def original(text: str, match: Match) -> str:
        value: Final = text[match.start : match.end]
        return canonical_email(value) if match.category == "EMAIL" else value

    def originals() -> Iterator[str]:
        for (_, text), matches in zip(parts, merged, strict=True):
            yield from (original(text, m) for m in matches)

    def segments() -> Iterator[tuple[str, tuple[SpanTuple, ...], str]]:
        for (_, text), matches in zip(parts, merged, strict=True):
            replace = tuple(
                (m.start, m.end, _ENTITIES[m.category], 1.0)
                for m in matches
                if m.action == "replace" and m.category not in mask_only
            )
            if replace:
                yield text, replace, detect_language(text)

    session: Final = scan.session if not tier.no_retention and cfg.session_map_ttl_seconds > 0 else None
    unscoped: Final = None if scan.session is None and not tier.no_retention else ""
    engine: Final = request_anonymizer(
        cfg,
        originals(),
        segments(),
        visual=bool(scan.visual),
        alias_scope=f"{session.digest}:{tier.policy_version}" if session and session.digest else unscoped,
        alias_cache=session.cache if session and session.digest and not (cfg.local_only or tier.local_only) else None,
    )
    restore: Final[dict[str, str]] = {}  # mutable-ok: only aliases actually emitted may be restored
    counts: Final[dict[tuple[Source, Category, str, str, Action], int]] = {}  # mutable-ok: count hits
    edits: Final[list[tuple[ReplacementEdit, ...]]] = []  # mutable-ok: offsets for rendering image regions
    output: Final[list[str]] = []  # mutable-ok: collect rewritten parts in input order
    workflow_texts: Final[dict[int, str]] = {}  # mutable-ok: separate provider copy for typed workflow records
    for (source, text), matches in zip(parts, merged, strict=True):
        changes: list[ReplacementEdit] = []  # mutable-ok: collect one part’s substitutions
        chunks: list[str] = []  # mutable-ok: assemble non-overlapping source slices
        labels: list[int] = []  # mutable-ok: only labels of successfully replaced workflow fields
        cursor = 0
        for m in matches:
            raw = original(text, m)
            origin: Source = "attachment" if m.embedded else source
            alias = (
                engine.entity_map.get(engine.replacement_key(raw))
                if m.action == "replace" and m.category not in mask_only
                else None
            )
            if alias and alias != raw and restore.get(alias, raw) == raw:
                restore[alias] = raw
                if m.workflow_record:
                    labels.append(len(chunks))
                changes.append((m.start, m.end, alias))
                key = (origin, m.category, m.rule, "[REPLACED]", "replace")
            else:
                changes.append((m.start, m.end, UNAVAILABLE if m.category in hidden else "[REDACTED]"))
                key = (origin, m.category, m.rule, "[REDACTED]", "mask")
            chunks.extend((text[cursor : m.start], changes[-1][2]))
            cursor = m.end
            counts[key] = counts.get(key, 0) + 1
        edits.append(tuple(changes))
        chunks.append(text[cursor:])
        output.append("".join(chunks))
        if labels:
            # The next mandatory credential scan treats Account= as a login, even for a business alias.
            for index in labels:
                chunks[index] = _WORKFLOW_LABEL.sub("业务账号标识", chunks[index])
            workflow_texts[len(output) - 1] = "".join(chunks)
    hits: Final = tuple(
        Hit(source=src, category=cat, rule_id=rule, placeholder=code, action=act, count=count)
        for (src, cat, rule, code, act), count in counts.items()
    )
    changes_by_part: Final = tuple(edits)
    mapping: Final = MappingProxyType(restore if tier.allow_ui_restore else {})
    tool_inputs: Final = scan.tool_inputs if tool_restore_authorized(metadata, cfg, tier) else frozenset[int]()
    notice, privacy_notice = _notice(
        cfg,
        scan,
        parts,
        merged,
        changes_by_part,
        mapping,
        engine,
        requested=(metadata or {}).get("pii_show_replacements") is True,
    )
    return Protection(
        tuple(output),
        hits,
        mapping,
        False,
        changes_by_part,
        workflow_texts=MappingProxyType(workflow_texts),
        tool_restore=_tool_aliases(tool_inputs, merged, changes_by_part, restore),
        notice=notice,
        privacy_notice=privacy_notice,
        hidden_checks=hidden,
        reply_fields=_reply_fields(parts, scan, output, merged, changes_by_part, hidden),
        mask_logs_separately=(
            not tier.no_retention and not policy.enabled("body", prefs) and not policy.enabled("attachment", prefs)
        ),
        allow_message_logging=not tier.no_retention and policy.enabled("body", prefs),
    )
