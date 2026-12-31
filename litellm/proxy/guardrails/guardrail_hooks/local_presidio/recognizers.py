from __future__ import annotations

import hashlib
import importlib
import importlib.util
import ipaddress
import json
import os
import re
import sys
import threading
import time
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from enum import Enum
from functools import cache
from itertools import chain, product
from types import MappingProxyType
from typing import Final, NamedTuple, Protocol, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import Timeout as LiteLLMTimeout
from litellm.litellm_core_utils.attribute_shapes import has_attributes, require_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.rust_bridge import _rust

from .address_rules import address_index, is_non_address_word, iter_address_matches, trim_address_span
from .analysis_cache import AnalysisCache, OnnxAnalysis
from .config import (
    DEFAULT_PII_ENTITIES,
    DEFAULT_REMOTE_ANALYZER_CHUNK_CHARS,
    DEFAULT_REMOTE_ANALYZER_CONCURRENCY,
    DEFAULT_REMOTE_ANALYZER_DEADLINE_SECONDS,
    AttachmentVision,
    LocalPresidioConfig,
    TextEndpoint,
    TextLLM,
)
from .detector_metrics import cache_hit, detector_call, detector_phase
from .errors import DetectorExecutionError
from .input_sources import InputRanges, without_ranges
from .lexicons import (
    BASE_EXCLUDED_WORDS,
    BASE_ZH_PERSON_EXCLUDED_WORDS,
    COMMON_PINYIN_SURNAMES,
    FREEFORM_PII_TYPES,
    IGNORED_ENTITY_TYPES,
    IRREVERSIBLE_ENTITY_TYPES,
    LANGUAGE_ALIASES,
    LANGUAGE_PROFILES,
    NER_NON_ENTITY_LABELS,
    LanguageProfile,
    load_public_persons,
    normalize_name,
)
from .models import (
    AnalyzerProtocol,
    DetectedEntity,
    GenderDetectorProtocol,
    PatternSpec,
    RecognizerResultProtocol,
    SpanTuple,
)
from .person_rules import (
    CHINESE_NAME_PATTERNS,
    CJK_CHAR_RE,
    DE_ADDRESS_VERBS,
    DE_LATIN_CONTEXT_TRIGGER,
    DE_PERSON_PATTERNS,
    LATIN_CONTEXT_TRIGGER,
    LATIN_NAMEISH_RE,
    ORG_DESIGNATOR_RE,
    ZH_LATIN_CONTEXT_TRIGGER,
    clean_latin_person_span,
    extend_cjk_name_left,
    extend_latin_name_right,
    find_contextual_chinese_names,
    find_contextual_single_latin_names,
    find_de_names,
    fix_misclassified_entities,
    german_person_bounds,
    german_person_span,
    has_chinese_person_evidence,
    has_explicit_chinese_name_context,
    has_german_person_label,
    is_german_name_span,
    is_plausible_chinese_name,
    looks_like_place,
    supplemental_chinese_names,
)
from .qwen_text import analyze_text, labeled_birthdates, needs_qwen
from .structured_fields import formatted_numbers

_REDACTION_RE: Final = re.compile(r"\[REDACTED(?::[A-Z_]+)?\]")
_OAUTH_RE: Final = re.compile(r"(?<![a-z0-9_])oauth(?:2(?:\.0)?)?(?![a-z0-9_])", re.IGNORECASE | re.ASCII)
_REDACTION_MARKERS: Final = frozenset(f"[REDACTED:{kind}]" for kind in IRREVERSIBLE_ENTITY_TYPES)
LINE_BREAK_RE: Final = re.compile(r"(?:\r\n?|[\n\u2028])")
HORIZONTAL_WHITESPACE: Final = r"[ \t\u00a0\u202f]+"
HORIZONTAL_WHITESPACE_RE: Final = re.compile(HORIZONTAL_WHITESPACE)
ORG_EDUCATION_RE: Final = re.compile(
    r"\b(?P<en>university|college|school|polytechnic|universität|hochschule)\b"
    r"|(?P<zh>大学|学院|学校|中学|小学)",
    re.IGNORECASE,
)
ORG_LEGAL_SUFFIX_RE: Final = re.compile(
    r"(?:\b(?:Co\.,?\s*Ltd\.?|GmbH|Inc\.?|Corp(?:oration)?\.?|LLC|Ltd\.?|Limited|AG|KG)\s*$"
    r"|(?:股份有限公司|有限责任公司|有限公司)\s*$)",
    re.IGNORECASE,
)
SKILL_INSTRUCTION_HEADER_RE: Final = re.compile(
    r"Skill location: [^\r\n]+?(?:\r?\n|\\+n)"
    r"Resolve relative resource paths from the directory containing this SKILL\.md\."
)


def _cn_mobile(first_gap: str, second_gap: str) -> str:
    return rf"1[3-9]\d{first_gap}(?:\d{{4}}{second_gap}\d{{4}}|\d{{3}}{second_gap}\d{{5}})"


_MOBILE_GAP: Final = r"[ \t\u00a0\u202f\u3000.-]"
_MOBILE_PREFIX: Final = rf"(?:(?:\+?86|0086){_MOBILE_GAP}?)?"
_PHONE_CN_IOT: Final = rf"{_MOBILE_PREFIX}14[0-4]{_MOBILE_GAP}?\d{{5}}{_MOBILE_GAP}?\d{{5}}"
_CN_ID: Final = r"[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]"
_CN_MOBILE: Final = _MOBILE_PREFIX + _cn_mobile(_MOBILE_GAP + "?", _MOBILE_GAP + "?")
# Only treat a word character as a separator next to another number. Python lookbehinds need fixed widths.
_PRECEDING_NUMBERS: Final = (
    _CN_ID,
    *(_cn_mobile(left, right) for left, right in product(("", _MOBILE_GAP), repeat=2)),
    *(rf"(?<!\d)\d{{{width}}}" for width in range(16, 20)),
)
_AFTER_NUMBER: Final = "|".join(
    rf"(?<={previous}{join})" for previous, join in product(_PRECEDING_NUMBERS, ("_", "(?i:and)", "(?i:or)"))
)
_BEFORE_NUMBER: Final = rf"(?=(?i:_|and|or)(?:{_CN_ID}|{_CN_MOBILE}|\d{{16,19}})(?!\d))"


def _joined_number(number: str) -> str:
    return rf"(?:(?<![A-Za-z0-9_])|{_AFTER_NUMBER}){number}(?:(?![A-Za-z0-9_])|{_BEFORE_NUMBER})"


_PHONE_CN: Final = _joined_number(_CN_MOBILE)
_PHONE_US: Final = (
    r"(?:(?:\+?1|001)[ \t.-]?)?\(?[2-9]\d{2}\)?[ \t.-]?\d{3}[ \t.-]\d{4}"
    r"|(?:(?:\+?1|001)[ \t.-]?)?[2-9]\d{2}-\d{4}"
)
_PHONE_INTL: Final = r"\+\d{1,3}(?:[ \t.-]?\d){7,14}"
_PHONE_DE: Final = r"0[1-9]\d{0,3}(?:[ \t/-]\d{4,8}){1,2}"
_CN_CONTACT_MOBILE: Final = rf"(?:(?<![A-Za-z0-9_]){_PHONE_CN_IOT}(?![A-Za-z0-9_])|{_PHONE_CN})(?!@)"
CN_MOBILE_RE: Final = re.compile(rf"(?<!\d)(?=[+018])(?:{_CN_CONTACT_MOBILE}|1[3-9]\d{{9}}(?!\d))")

PHONE_PATTERN: Final = PatternSpec(
    name="general_phone_pattern",
    regex=(
        rf"(?<!\d)(?=[0-9(+])(?:{_CN_CONTACT_MOBILE}|"
        rf"(?<![A-Za-z0-9_])(?:{_PHONE_US}|{_PHONE_INTL}|{_PHONE_DE})(?![A-Za-z0-9_]))"
    ),
    score=1.0,
)
# A copied address may have horizontal padding around @ and a single line break after it.
HSPACE: Final = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_EMAIL_LAYOUT_RE: Final = re.compile(rf"{LINE_BREAK_RE.pattern}|{HSPACE}@|@{HSPACE}")
_EMAIL_GAP: Final = rf"(?:{HSPACE}*{LINE_BREAK_RE.pattern}{HSPACE}*|{HSPACE}+)"
# After a gap, a dotted mailbox must not be consumed as the preceding address's domain.
_NEXT_MAILBOX: Final = rf"[a-zA-Z0-9._%+-]{{1,64}}{HSPACE}*@{_EMAIL_GAP}?[\w.-]{{1,253}}\.[a-zA-Z]{{2,}}"
EMAIL_AT: Final = rf"{HSPACE}*@(?:{_EMAIL_GAP}(?!{_NEXT_MAILBOX}))?"


def canonical_email(value: str) -> str:
    if not _EMAIL_LAYOUT_RE.search(value) or not re.fullmatch(EMAIL_PATTERN.regex, value):
        return value
    local, _, domain = value.partition("@")
    return f"{local.rstrip()}@{domain.lstrip()}"


EMAIL_PATTERN: Final = PatternSpec(
    name="general_email_pattern",
    regex=(
        rf"(?<![a-zA-Z0-9._%+-])[a-zA-Z0-9._%+-]+{EMAIL_AT}"
        r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?![a-zA-Z0-9_])"
    ),
    score=1.0,
)
_LABELED_MOBILE_RE: Final = re.compile(
    r"(?:手机(?:号码?)?|电话(?:号码?)?)\s*(?:是|为)?\s*[:：,，]?\s*(1\d{10})(?![A-Za-z0-9_@])"
)
CN_ID_PATTERN: Final = PatternSpec(
    name="cn_id_card_pattern",
    regex=r"(?<!\d)(?=[1-9])" + _joined_number(_CN_ID),
    score=1.0,
)
DE_TAX_ID_PATTERN: Final = PatternSpec(
    name="de_tax_id_pattern",
    regex=r"(?<![0-9A-Za-z_])[1-9]\d{10}(?![0-9A-Za-z_])",
    score=1.0,
)
DE_SV_NUMBER_PATTERN: Final = PatternSpec(
    name="de_sv_number_pattern",
    regex=r"(?<![0-9A-Za-z_])\d{8}[A-Z]\d{3}(?![0-9A-Za-z_])",
    score=1.0,
)
DE_BIRTHDATE_PATTERN: Final = PatternSpec(
    name="de_birthdate_pattern",
    regex=r"(?<=Geburtsdatum)[.\s:]*?(\d{2}\.\d{2}\.\d{4})",
    score=1.0,
)
DE_IBAN_PATTERN: Final = PatternSpec(
    name="de_iban_pattern",
    regex=r"DE\d{2}(?:[ ]?[A-Z0-9]{4}){4}[ ]?[A-Z0-9]{2}(?![A-Za-z0-9])",
    score=1.0,
)

PHONE_CONTEXT: Final[tuple[str, ...]] = (
    "phone",
    "number",
    "call",
    "mobile",
    "cell",
    "telephone",
    "tel",
    "contact",
    "phone number",
    "mobile number",
    "telephone number",
    "电话号码",
    "电话",
    "手机",
    "手机号",
    "手机号码",
    "联系电话",
)

_PEM_DASHES: Final = "-" * 5
_PEM_HEADER: Final = _PEM_DASHES + "BEGIN"
_PEM_FOOTER: Final = _PEM_DASHES + "END"
USERNAME_FIELD: Final = r"用户名|user[ _-]?name"
_ENV_PREFIX: Final = r"(?:[a-z][a-z0-9_-]{0,62}[_-])?"
_TOKEN_FIELD: Final = (
    rf"(?!(?:max|input|output|total|order|invoice|tracking)[_-]token){_ENV_PREFIX}(?:token|secret(?:[ _-]?key)?)"
    r"|(?:access|refresh|auth|session|api|bearer|id)[ ]?token|(?:访问|刷新|认证)?令牌"
)
_ZH_OTP_FIELD: Final = r"(?:短信|手机|登录|支付|一次性)?(?:验证码|动态码|动态口令)"
_OTP_FIELD: Final = r"otp|one[ _-]?time[ _-]?password|verification[ _-]?code"
# Copied headers may contain nonbreaking or ideographic spaces. Never join neighboring lines.
_KEY_JOIN: Final = rf"(?:{HSPACE}+|[_-])?"
_CREDENTIAL_FIELDS: Final = (
    (
        "LOGIN_ACCOUNT",
        rf"登录账[户号]|账[户号]|帐号|登录名|{USERNAME_FIELD}|login[ _-]?(?:id|name)|account",
        ("账", "帐", "用户名", "登录名", "user", "login", "account"),
    ),
    ("PUBLIC_KEY", r"公钥|public[ _-]?key", ("公钥", "public")),
    ("PRIVATE_KEY", r"私钥|private[ _-]?key", ("私钥", "private")),
    (
        "PASSWORD",
        rf"密码|口令|pgpassword|{_ENV_PREFIX}(?:password|passwd|pwd|(?:db|mysql|postgres|redis)[_-]pass)",
        ("密码", "口令", "pass", "pwd"),
    ),
    (
        "API_KEY",
        rf"密钥|{_ENV_PREFIX}(?:(?:api|access){_KEY_JOIN}key|client{_KEY_JOIN}secret)",
        ("密钥", "api", "access", "client"),
    ),
    ("SECRET", rf"(?<![?&#])(?:{_TOKEN_FIELD})", ("token", "secret", "令牌")),
)
CREDENTIAL_FIELD_RE: Final = re.compile(
    "|".join(
        f"(?P<{kind}>{expr})" for kind, expr, _ in (*_CREDENTIAL_FIELDS, ("OTP", rf"{_ZH_OTP_FIELD}|{_OTP_FIELD}", ()))
    ),
    re.I,
)


def _credential_value(kind: str) -> str:
    separator: Final = "[:：=＝]" if kind == "API_KEY" else "[:：=]"
    return (
        rf"""["']?{HSPACE}*(?:{separator}|(?:是(?!否|什么)|为)(?:{HSPACE}*[:：])?){HSPACE}*"""
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|“[^”]*”|[^\s,，;；。'"“]+)"""
    )


_PASSWORD_CONTINUATION: Final = re.compile(r"(?:[ \t]+(?![^\s,，;；。:：=]+[ \t]*[:：=])[^\s,，;；。]+)+")
_OTP_CUES: Final = ("otp", "one", "verification")


class _SecretRule(NamedTuple):
    """Every match must contain at least one cue. Leave cues empty to always run the rule."""

    entity_type: str
    pattern: re.Pattern[str]
    group: int
    cues: tuple[str, ...] = ()


_PEM_PATTERNS: Final = tuple(
    _SecretRule(
        f"{kind}_KEY",
        re.compile(
            rf"{_PEM_HEADER}(?P<label>(?: [A-Z0-9]+)* {kind} KEY){_PEM_DASHES}"
            rf".*?(?:{_PEM_FOOTER}(?P=label){_PEM_DASHES}|\Z)",
            re.DOTALL,
        ),
        0,
        (_PEM_HEADER,),
    )
    for kind in ("PRIVATE", "PUBLIC")
)

_SECRET_RULES: Final[tuple[_SecretRule, ...]] = (
    *_PEM_PATTERNS,
    *(
        _SecretRule(kind, re.compile(rf"(?<![a-zA-Z0-9_])(?:{expr}){_credential_value(kind)}", re.I), 1, cues)
        for kind, expr, cues in _CREDENTIAL_FIELDS
    ),
    _SecretRule(
        "PUBLIC_KEY",
        re.compile(r"(?<![\w-])(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-\S+)[ \t]+[A-Za-z0-9+/]{16,}={0,2}"),
        0,
        ("ssh-", "ecdsa-"),
    ),
    _SecretRule(
        "JWT",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
        0,
        ("eyj",),
    ),
    _SecretRule(
        "API_KEY",
        re.compile(r"(?<![A-Za-z0-9_-])(?:sk|rk|pk)-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"),
        0,
        ("sk-", "rk-", "pk-"),
    ),
    _SecretRule(
        "API_KEY",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}"
            r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|npm_[A-Za-z0-9]{20,})(?![A-Za-z0-9_])"
        ),
        0,
        ("github_pat_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "xox", "aiza", "sk_", "rk_", "npm_"),
    ),
    _SecretRule("API_KEY", re.compile(r"(?<![A-Z0-9])AKIA[A-Z0-9]{16}(?![A-Z0-9])"), 0, ("akia",)),
    # Han prose can touch the scheme directly. Both sides are word characters in Unicode.
    _SecretRule(
        "SECRET",
        re.compile(rf"(?i)(?:\b|(?<=[\u3400-\u4dbf\u4e00-\u9fff]))Bearer{HSPACE}+([A-Za-z0-9._~+/=-]{{8,}})"),
        1,
        ("bearer",),
    ),
    _SecretRule(
        "SECRET",
        re.compile(
            rf"(?i)[?&#](?:{_TOKEN_FIELD}|"
            r"sig|signature|x-amz-signature|x-amz-security-token|x-goog-signature)"
            r"""=([^&#\s<>"']+)"""
        ),
        1,
        ("?", "&", "#"),
    ),
    _SecretRule(
        "OTP",
        re.compile(
            rf"""(?i)(?<![a-z0-9_])(?:{_OTP_FIELD})['"]?[ \t]*[:：=][ \t]*['"“]?"""
            r"([A-Za-z0-9-]{3,16})(?![A-Za-z0-9_-])"
        ),
        1,
        _OTP_CUES,
    ),
    _SecretRule(
        "OTP",
        re.compile(rf"(?i)(?<![a-z0-9_])(?:{_OTP_FIELD})[ \t]+(?:is[ \t]+)?(\d{{4,8}})(?![a-z0-9_-])"),
        1,
        _OTP_CUES,
    ),
    _SecretRule(
        "OTP",
        re.compile(
            rf"""{_ZH_OTP_FIELD}['"]?[^\S\r\n]*(?:[是为][^\S\r\n]*)?(?:[:：=][^\S\r\n]*)?['"“「【(（]?"""
            r"(\d{3,4}[ -]\d{3,4}|(?=[A-Za-z]{0,7}\d)[A-Za-z\d]{4,8})"
            r"(?![A-Za-z\d_-]|[./]\d|[ \t]*(?:年|月|秒|分钟|小时|毫秒|位数))"
        ),
        1,
        ("验证码", "动态码", "动态口令"),
    ),
    _SecretRule("CVV_CVC", re.compile(r"(?i)\b(?:cvv|cvc)['\"]?[ \t]*[:=][ \t]*['\"]?(\d{3,4})"), 1, ("cvv", "cvc")),
    _SecretRule("PIN", re.compile(r"(?i)\bpin['\"]?[ \t]*[:=][ \t]*['\"]?(\d{4,12})"), 1, ("pin",)),
    _SecretRule(
        "RECOVERY_CODE",
        re.compile(r"(?i)\b(?:recovery|backup)[ -]?code['\"]?[ \t]*[:=][ \t]*['\"]?([A-Za-z0-9-]{6,32})"),
        1,
        ("recovery", "backup"),
    ),
)
EXECUTION_SECRET_PATTERNS: Final = tuple((rule.entity_type, rule.pattern, rule.group) for rule in _SECRET_RULES)


_PASSWORD_SCHEMA_RE: Final = re.compile(r'\{\s*(?:\}|"(?:type|description|title|format|anyOf|oneOf|\$ref)"\s*:)')
_WECHAT_ID_RE: Final = re.compile(
    r"(?i)(?:(?<![a-z0-9_])wechat(?:[ _-]?id)?|微信(?:号|ID)?)"
    r"""["']?[ \t]*[:：=][ \t]*["']?([a-z][a-z0-9_-]{5,19})(?![a-z0-9_@-])"""
)
_US_SSN_SHAPE_RE: Final = re.compile(r"(?<!\d)\d{3}([-. ])\d{2}\1\d{4}(?!\d)")
_US_ONLY_ENTITIES: Final[frozenset[str]] = frozenset({"US_DRIVER_LICENSE", "US_SSN"})
_US_LICENSE_LABEL: Final = r"\b(?:u\.?s\.?[ \t]+)?(?:driver(?:'s)?|driving)[ \t]+(?:licen[cs]e|permit)\b"
_US_DRIVER_LICENSE_CTX_RE: Final = re.compile(_US_LICENSE_LABEL, re.IGNORECASE)
_US_SSN_CTX_RE: Final = re.compile(r"(?i)\b(?:ssn|social(?:\s|-)+security(?:(?:\s|-)+number)?)\b")
_US_ENTITY_CONTEXT_GAP_RE: Final = re.compile(r"^[\s:：#=()\[\]{},;,.\-—–]*$")
_NON_SSN_CONTEXT_RE: Final = re.compile(
    r"(?i)(?:\b(?:order|invoice|tracking|reference|account)(?:\s+(?:number|no\.?))?|订单(?:号|编号)?|流水号|账号)"
    r"[ \t:：#=.-]*$"
)
_NUMBER_SEPARATOR: Final = r"[ \t]*(?:is\b[ \t]*)?(?:[:：=#][ \t]*)?"
_BANK_ACCOUNT_LINE: Final = re.compile(
    r"^[ \t]*(?:US[ \t]+)?bank[ \t]+account[ \t]*[:：=][ \t]*([0-9]{8,17})[ \t]*\r?$",
    re.I | re.MULTILINE,
)
_LABELED_US_BANK: Final = re.compile(
    rf"\bbank[ \t]+(?:account\b(?:[ \t]+(?:number\b|no\b\.?))?|number\b|no\b\.?)"
    rf"{_NUMBER_SEPARATOR}([0-9]{{8,17}})(?![A-Za-z0-9_@-])",
    re.I,
)
_LABELED_US_LICENSE: Final = re.compile(
    rf"{_US_LICENSE_LABEL}(?:[ \t]+(?:number\b|no\b\.?))?{_NUMBER_SEPARATOR}"
    r"((?=[A-Z0-9]{0,17}\d)[A-Z0-9]{5,18})(?![A-Z0-9_@-])",
    re.I,
)
_LABELED_PHONE: Final = re.compile(
    r"(?:\b(?:call(?:[ \t]+me)?(?:[ \t]+at)?|phone|tel(?:ephone|efon)?|mobile|cell)\b(?:[ \t]+number)?"
    rf"|电话(?:号码)?|手机(?:号码)?|座机){_NUMBER_SEPARATOR}({_PHONE_US}|{_PHONE_INTL}|{_PHONE_DE})(?![A-Za-z0-9_])",
    re.I,
)
_LABELED_DE_TAX: Final = re.compile(
    rf"\b(?:steuer[ -]?id|steueridentifikationsnummer|steuer[ -]?nummer){_NUMBER_SEPARATOR}"
    rf"({DE_TAX_ID_PATTERN.regex})",
    re.I,
)
_LABELED_DE_SV: Final = re.compile(
    rf"\b(?:SV[ -]?(?:Nummer|Nr\.?)|(?:Sozial|Renten)?versicherungsnummer){_NUMBER_SEPARATOR}"
    rf"({DE_SV_NUMBER_PATTERN.regex})",
    re.I,
)
_IBAN_LABEL: Final = re.compile(r"\bIBAN[ \t]*[:：=#]?[ \t]*[a-zäöüß]{0,32}$", re.I)
_STRUCTURED_IBAN: Final = re.compile(
    r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?(?![A-Z0-9])"
)
_FALLBACK_STRUCTURED_PATTERNS: Final[tuple[tuple[str, re.Pattern[str], int, str], ...]] = (
    ("US_SSN", _US_SSN_SHAPE_RE, 0, r"\d{4}"),
    (
        "US_SSN",
        re.compile(r"(?i)(?:\bssn\b|social security number|社会安全号码)\s*[:：#]?\s*(\d{9})(?!\d)"),
        1,
        r"\d{6}",
    ),
    (
        "US_PASSPORT",
        re.compile(r"(?i)(?:\bpassport(?:\s+(?:number|no\.?))?|护照(?:号码|号)?)\s*[:：#]?\s*([A-Z]?\d{8,9})(?!\w)"),
        1,
        r"\d{6}",
    ),
    (
        "US_DRIVER_LICENSE",
        re.compile(
            r"(?i)(?:\bdriver(?:'s)?\s+licen[cs]e(?:\s+(?:number|no\.?))?|驾照(?:号码|号)?|驾驶证(?:号码|号)?)"
            r"\s*[:：#]?\s*((?=[A-Z0-9]*\d)[A-Z0-9]{5,18})(?!\w)"
        ),
        1,
        r"(?i:driver)|驾照|驾驶证",
    ),
    ("IP_ADDRESS", re.compile(r"(?<![\w:])(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?(?![\w:])"), 0, r"\d\.\d"),
    (
        "IP_ADDRESS",
        re.compile(r"(?<![\w:])(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9:.]{0,39}(?:/\d{1,3})?(?![\w:])"),
        0,
        r":[a-fA-F0-9]{0,4}:",
    ),
    (
        "MAC_ADDRESS",
        re.compile(r"(?i)\b[0-9a-f]{2}([:-])(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}\b"),
        0,
        r"[0-9a-fA-F]{2}[:-][0-9a-fA-F]{2}[:-]",
    ),
    ("MAC_ADDRESS", re.compile(r"(?i)\b[0-9a-f]{4}(?:\.[0-9a-f]{4}){2}\b"), 0, r"[0-9a-fA-F]{4}\."),
    ("URL", re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'，。；、！？）]+"), 0, r"(?i:https?://|www\.)"),
    ("IBAN_CODE", _STRUCTURED_IBAN, 0, r"[A-Z]{2}\d\d"),
)
_DE_DOCUMENT_ENTITIES: Final[frozenset[str]] = frozenset({"DE_TAX_ID"})

_DE_LANGUAGE_HINTS: Final = (
    r"der|die|das|den|dem|des|ein|eine|einen|einem|einer|und|oder|aber|ist|sind|"
    r"war|waren|für|fur|von|vom|zu|zum|zur|mit|auf|im|aus|bei|nach|vor|über|uber|"
    r"unter|durch|um|an|als|wie|nicht|kein|keine|sich|dass|wird|werden|wurde|"
    r"haben|hat|habe|kann|können|konnen|muss|müssen|mussen|soll|sollte|darf|"
    r"möchte|mochte|bitte|danke|sehr|guten|hallo|herr|herrn|frau|name|straße|"
    r"strasse|geburtsdatum|steuer|versicherung|arbeit|gehalt|mitarbeiter|anlage|"
    r"stand|jahr|monat|tag|euro|summe|bezüge|bezuge|abzüge|abzuge|bescheinigung|"
    r"krankenversicherung|rentenversicherung|lohn|steuerklasse|nummer|telefon|"
    r"adresse|wohnort"
)
_EN_LANGUAGE_HINTS: Final = (
    r"the|and|for|with|is|are|was|were|to|of|in|on|at|by|from|as|that|this|"
    r"it|you|we|they|not|have|has|will|can|would|should|please|hello|thanks|"
    r"name|phone|email|address|dear|mr|mrs|ms"
)
_DE_DOCUMENT_HINTS: Final = (
    r"steuerklasse|steuer[ -]?id|steueridentifikationsnummer|steuer[ -]?nummer|geburtsdatum|"
    r"krankenkasse|krankenversicherung|rentenversicherung|sozialversicherung|"
    r"versicherungsnummer|arbeitgeber|arbeitnehmer|bruttolohn|nettolohn|"
    r"gehaltsabrechnung|lohnsteuer|personalnummer|mitarbeiter-?nr|pers\.-?nr|"
    r"bezüge|bezuge|abzüge|abzuge|solidaritätszuschlag|kirchensteuer|"
    r"bezeichnung[ \t]+einheit[ \t]+menge|"
    rf"(?:{DE_ADDRESS_VERBS})[ \t]+Sie"
)


_JSON_STRING_RE: Final = re.compile(r'"(?:[^"\\]|\\.)*"')
_JSON_KEY_SUFFIX_RE: Final = re.compile(r"\s*:")
_EMBEDDED_JSON_FIELD_BOUNDARY_RE: Final = re.compile(r'\\*"\s*,\s*\\*"[^"\\\r\n]{1,80}\\*"\s*:')
_CATALOG_PATH_RE: Final = re.compile(r"(?i)(?:^|[\s\"'])/(?:Users|home|app)(?:/|\b)")
_SKILL_PROMPT_CATALOG_RE: Final = re.compile(r"<available_skills>(.*?)</available_skills>", re.DOTALL)
_SKILL_PROMPT_DESCRIPTION_RE: Final = re.compile(
    r"<skill>\s*<name>[^<]*</name>\s*<description>([^<]*)</description>\s*<location>[^<]*SKILL\.md</location>"
)
_COMPACTED_TRANSCRIPT_RE: Final = re.compile(r"<conversation>(.*?)</conversation>", re.IGNORECASE | re.DOTALL)
_COMPACTED_RECORD_MARKER_RE: Final = re.compile(
    r"^\[(?P<label>user|assistant|system|developer|tool|function|internal system input|"
    r"synthetic input|operator input|unknown-origin input|"
    r"[^\]\r\n]{1,48}\s+(?:result|tool calls))\](?:\s+sender=\{[^\r\n]*\})?:[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_FIXED_COMPACTED_LABELS: Final[frozenset[str]] = frozenset({"system", "developer", "internal system input"})
_SWIFT_SYNTAX_RE: Final = re.compile(
    r"(?:['\";{}][ \t]*import[ \t]+(?P<module>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
    r"|=[ \t]*(?P<constructor>[A-Za-z_]\w*\([ \t]*[A-Za-z_]\w*[ \t]*)(?=:))"
)
_RESUME_MONTH: Final = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_ORG_RESUME_DATE_RE: Final = re.compile(
    rf"\b(?:19|20)\d{{2}}(?=[ \t]*[-–—])|\b{_RESUME_MONTH}\.?[ \t]+(?:19|20)\d{{2}}\b",
    re.IGNORECASE,
)
_TRAILING_RESUME_MONTH_RE: Final = re.compile(rf"[ \t]+{_RESUME_MONTH}\.?$", re.IGNORECASE)
_RESUME_LINE_BREAK: Final = r"(?:\r?\n|\\+n)"
_RESUME_DEGREE_LINE_RE: Final = re.compile(
    rf"{_RESUME_LINE_BREAK}[ \t]*(?:(?:[BM]\.[A-Z]\.|[BM]Sc\.?|Ph\.D\.)(?=[ \t]|$)|(?:Bachelor|Master|Doctorate)\b)",
    re.IGNORECASE,
)
_RESUME_NAME_HEADER_RE: Final = re.compile(
    rf"(?:\bR[eé]sum[eé]\b(?:[^\r\n\\]{{0,40}})?|(?i:page)[ \t]+1)"
    rf"[ \t]*{_RESUME_LINE_BREAK}(?:[ \t]*{_RESUME_LINE_BREAK})?"
    rf"[ \t]*(?P<name>(?-i:[A-Z]{{2,12}}(?:[ \t]+[A-Z]{{2,12}}){{1,2}}))"
    rf"[ \t]*(?={_RESUME_LINE_BREAK})",
    re.IGNORECASE,
)
_RESUME_CONTACT_RE: Final = re.compile(
    r"(?:\b|(?<=\\n))(?:phone|mobile|tel|email|contact)[ \t]*:"
    r"[ \t]*(?:[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\+?\d[\d ().-]{6,})",
    re.IGNORECASE,
)
_PLATFORM_LIST_END_RE: Final = re.compile(r"^[^.!?。！？]{0,100}\band\s+other\s+platforms\b", re.IGNORECASE)
_GOOGLE_SERVICE_CONTEXT_RE: Final = re.compile(
    rf"{HORIZONTAL_WHITESPACE}(?:workspace|slides|drive|account)\b", re.IGNORECASE
)


def _catalog_patterns(
    escape_depth: int,
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    slash_count: Final = 1 << escape_depth
    quote: Final = re.escape("\\" * (slash_count - 1) + '"')
    slash: Final = re.escape("\\" * slash_count)
    unicode_escape: Final = "|".join(re.escape("\\" * (1 << lv)) + r"u[0-9a-fA-F]{4}" for lv in range(escape_depth + 1))
    string_body: Final = rf'(?:[^"\\\x00-\x1f]|{slash}(?:{quote}|{slash}|[/bfnrt])|{unicode_escape})*'
    string: Final = rf"{quote}{string_body}{quote}"
    spaces: Final = (r"\s", *(re.escape("\\" * (1 << lv)) + r"[rnt]" for lv in range(escape_depth)))
    ws: Final = rf"(?:{'|'.join(spaces)})*"
    sep: Final = rf"{ws},{ws}"
    colon: Final = rf"{ws}:{ws}"
    name: Final = rf"{quote}name{quote}{colon}{string}{sep}"
    label: Final = rf"{quote}label{quote}{colon}{string}{sep}"
    input_field: Final = (
        rf"{quote}input{quote}{colon}(?P<input>{string})"
        rf"(?:{sep}{quote}parameters{quote}{colon}(?P<parameters>\{{))?"
    )
    skill_loc: Final = rf"{quote}location{quote}{colon}{quote}{string_body}SKILL\.md{quote}"
    catalog: Final = re.compile(
        rf"{name}(?P<tool>{label})?{quote}description{quote}{colon}"
        rf"(?P<description>{string}){sep}(?(tool){input_field}|{skill_loc})"
    )
    skill_text: Final = re.compile(
        rf"{quote}text{quote}{colon}(?P<content>{quote}(?P<body>Skill location: {string_body}){quote})"
    )
    swift_cmd: Final = re.compile(
        rf"{quote}command{quote}{colon}{quote}(?P<body>swift[ \t]+-e[ \t]+(?:'|{slash}{quote}){string_body}){quote}"
    )
    return catalog, re.compile(rf"{string}|[{{}}\[\]]"), skill_text, swift_cmd


_CATALOG_PATTERNS: Final = tuple(_catalog_patterns(depth) for depth in range(3))


def _word_ranges() -> Iterator[str]:
    """Build the running interpreter's word class once, in bounded chunks."""
    chunk_size: Final = 8192
    for start in range(0, sys.maxunicode + 1, chunk_size):
        block = "".join(map(chr, range(start, min(start + chunk_size, sys.maxunicode + 1))))
        for match in re.finditer(r"\w+", block):
            yield f"{block[match.start()]}-{block[match.end() - 1]}"


@cache
def _scanner() -> _rust.PresidioScanner:
    return _rust.PresidioScanner(
        (_DE_LANGUAGE_HINTS.split("|"), _EN_LANGUAGE_HINTS.split("|")),
        _DE_DOCUMENT_HINTS,
        "".join(_word_ranges()),
        tuple(rule.cues for rule in _SECRET_RULES),
        tuple(signal.value for signal in _SIGNALS),
        tuple(cue for _, _, _, cue in _FALLBACK_SPECS) + tuple(cue for _, _, _, cue in _FALLBACK_STRUCTURED_PATTERNS),
    )


def looks_german_document(text: str) -> bool:
    return _scanner().language(text)[1]


def detect_language(text: str) -> str:
    return _scanner().language(text)[0]


def language_profile(tag: str) -> LanguageProfile:
    normalized: Final = (tag or "").strip().lower().replace("_", "-")
    key: Final = LANGUAGE_ALIASES.get(normalized, normalized)
    return LANGUAGE_PROFILES.get(key, LANGUAGE_PROFILES["en"])


def analyzer_language(tag: str) -> str:
    return language_profile(tag).analyzer


def _iter_rapidocr_langs() -> Iterator[str]:
    for profile in LANGUAGE_PROFILES.values():
        if profile.rapidocr:
            yield from profile.ocr


def rapidocr_languages() -> frozenset[str]:
    return frozenset(_iter_rapidocr_langs())


def _iter_compacted_ranges(text: str) -> Iterator[tuple[int, int]]:
    for conversation in _COMPACTED_TRANSCRIPT_RE.finditer(text):
        base_start, end = conversation.span(1)
        markers = tuple(_COMPACTED_RECORD_MARKER_RE.finditer(text[base_start:end]))
        for index, marker in enumerate(markers):
            block_end = (base_start + markers[index + 1].start()) if index + 1 < len(markers) else end
            if marker.group("label").lower() in _FIXED_COMPACTED_LABELS:
                yield base_start + marker.start(), block_end


def _append_catalog_entry_ranges(
    text: str,
    catalog: re.Pattern[str],
    tokens: re.Pattern[str],
    ranges: list[tuple[int, int]],  # mutable-ok: appends matched catalog entry ranges
) -> None:
    for match in catalog.finditer(text):
        ranges.append(match.span("description"))
        if match.group("input") is not None:
            ranges.append(match.span("input"))
        if match.group("parameters") is not None:
            param_start = match.start("parameters")
            depth = 0
            for tok in tokens.finditer(text, param_start):
                val = tok.group()
                if val in {"{", "["}:
                    depth += 1
                elif val in {"}", "]"}:
                    depth -= 1
                    if depth == 0:
                        ranges.append((param_start, tok.end()))
                        break


def catalog_metadata_ranges(text: str) -> tuple[tuple[int, int], ...]:
    ranges: Final[list[tuple[int, int]]] = list(_iter_compacted_ranges(text))  # mutable-ok: local accumulator
    has_catalog: Final = '"description' in text and ('"location' in text or '"input' in text)
    has_skill: Final = "Skill location: " in text and '"text' in text
    has_swift: Final = "swift" in text and "-e" in text and '"command' in text
    if has_catalog or has_skill or has_swift:
        for catalog, tokens, skill_text, swift_cmd in _CATALOG_PATTERNS:
            if has_swift:
                for cmd in swift_cmd.finditer(text):
                    for syntax in _SWIFT_SYNTAX_RE.finditer(text, *cmd.span("body")):
                        if syntax.lastgroup:
                            ranges.append(syntax.span(syntax.lastgroup))
            if has_skill:
                for match in skill_text.finditer(text):
                    if SKILL_INSTRUCTION_HEADER_RE.match(text, match.start("body"), match.end("body")):
                        ranges.append(match.span("content"))
            if has_catalog:
                _append_catalog_entry_ranges(text, catalog, tokens, ranges)
    for cat in _SKILL_PROMPT_CATALOG_RE.finditer(text):
        for match in _SKILL_PROMPT_DESCRIPTION_RE.finditer(text, cat.start(1), cat.end(1)):
            ranges.append(match.span(1))
    return tuple(ranges)


def json_value_ranges(text: str) -> tuple[tuple[int, int], ...] | None:
    if not text.lstrip().startswith(("{", "[")):
        return None
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return None
    return tuple(
        (match.start() + 1, match.end() - 1)
        for match in _JSON_STRING_RE.finditer(text)
        if not _JSON_KEY_SUFFIX_RE.match(text, match.end())
    )


def freeform_span_in_field(
    text: str,
    start: int,
    end: int,
    ranges: Sequence[tuple[int, int]] | None,
) -> bool:
    value: Final = text[start:end]
    if "|" in value or _EMBEDDED_JSON_FIELD_BOUNDARY_RE.search(value) or _CATALOG_PATH_RE.search(value):
        return False
    if ranges is None:
        return True
    index: Final = bisect_right(list(ranges), (start, len(text))) - 1
    return index >= 0 and end <= ranges[index][1]


def overlaps_ranges(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(start < right and end > left for left, right in ranges)


def redaction_ranges(text: str) -> InputRanges:
    return tuple(m.span() for m in _REDACTION_RE.finditer(text))


def is_non_entity_label(text: str, start: int, end: int, value: str) -> bool:
    label: Final = value.strip(" \t:：")
    if label in {"方式", "联系方式"} and text[max(0, start - 2) : end].endswith("联系方式"):
        return True
    if label.strip("<>") in NER_NON_ENTITY_LABELS:
        return True
    if label == "oa" and _OAUTH_RE.match(text, start):
        return True
    if label == "google" and _GOOGLE_SERVICE_CONTEXT_RE.match(text, end, end + 40):
        return True
    if label not in {"dayu", "qimao", "xiaohongshu"} or text[end : end + 1] != ",":
        return False
    return _PLATFORM_LIST_END_RE.match(text[end : end + 130]) is not None


_EMAIL_PASSWORD_LINE: Final = re.compile(
    r"^[ \t\u3000]*(?:(?:(?P<login>(?:请)?(?:帮我)?(?:登录|登陆)|login)|邮箱|email)[:： \t][ \t]*)?"
    rf"{EMAIL_PATTERN.regex}[ \t\u00a0\u3000]+"
    r"(?P<value>[!-~]{8,128})(?:[ \t，,]+(?P<action>(?:请)?(?:帮我)?(?:登录|登陆)))?。?[ \t\u3000]*\r?$",
    re.MULTILINE | re.IGNORECASE | re.ASCII,
)
_CONTACT_REFERENCE: Final = re.compile(
    r"[A-Z]{2,}\d+[A-Z]*|[A-Za-z]+(?:19|20)\d{2}(?:\d{4}|[Qq][1-4])?"
    r"|(?i:order|invoice|ticket|issue|tracking|ref|build|version|report|room|project)[-_]?\d+\w*"
)


def _looks_like_password(pair: re.Match[str]) -> bool:
    value: Final = pair["value"]
    if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
        return False
    if re.search(EMAIL_PATTERN.regex, value) or "://" in value or re.search(r"\.[A-Za-z]\w*$", value):
        return False
    if pair["login"] or pair["action"]:
        return True
    if _CONTACT_REFERENCE.fullmatch(value):
        return False
    return bool(re.search(r"[!@#$%^&*?~+]|[A-Za-z]\d{2,}[A-Za-z]", value) or re.fullmatch(r"[A-Za-z]{2,}\d{3,}", value))


def iter_execution_secret_candidates(text: str) -> Iterator[DetectedEntity]:
    return _execution_candidates(text, _scanner().credentials(text))


def _execution_candidates(text: str, candidates: Sequence[int]) -> Iterator[DetectedEntity]:
    if "@" in text:
        for pair in _EMAIL_PASSWORD_LINE.finditer(text):
            if _looks_like_password(pair):
                yield DetectedEntity(*pair.span("value"), "PASSWORD", 1.0)
    for index in candidates:
        entity_type, pattern, group = EXECUTION_SECRET_PATTERNS[index]
        for match in pattern.finditer(text):
            raw_start, raw_end = match.span(group)
            if (
                entity_type == "LOGIN_ACCOUNT"
                and (bank_field := _BANK_ACCOUNT_LINE.match(text, text.rfind("\n", 0, match.start()) + 1))
                and bank_field.span(1) == (raw_start, raw_end)
            ):
                continue
            if text[raw_start] == "{" and _PASSWORD_SCHEMA_RE.match(text, raw_start):
                continue
            quoted = text[raw_start] in {"'", '"', "“"}
            trimmed_start = raw_start + int(quoted)
            continuation = (
                _PASSWORD_CONTINUATION.match(text, raw_end)
                if entity_type == "PASSWORD" and not quoted and not text.startswith("[REDACTED:", raw_start)
                else None
            )
            trimmed_end = continuation.end() if continuation else raw_end - int(quoted)
            if trimmed_start >= trimmed_end or re.fullmatch(r"\[REDACTED:[A-Z_]+\]", text[trimmed_start:trimmed_end]):
                continue
            yield DetectedEntity(trimmed_start, trimmed_end, entity_type, 1.0)


def find_execution_secrets(text: str) -> tuple[DetectedEntity, ...]:
    return _execution_secrets(text, _scanner().credentials(text))


def _execution_secrets(text: str, candidates: Sequence[int]) -> tuple[DetectedEntity, ...]:
    ordered: Final = sorted(_execution_candidates(text, candidates), key=lambda v: (v.start, -(v.end - v.start)))
    selected: Final[list[DetectedEntity]] = []  # mutable-ok: merges overlapping secret spans
    for item in ordered:
        if selected and item.start < selected[-1].end:
            prev = selected[-1]
            selected[-1] = DetectedEntity(prev.start, max(prev.end, item.end), prev.entity_type, prev.score)
        else:
            selected.append(item)
    return tuple(selected)


def redact_execution_secrets_text(text: str) -> tuple[str, int]:
    spans: Final = find_execution_secrets(text)
    result = text  # rebind-ok: applies secret replacements back-to-front
    for item in reversed(spans):
        result = result[: item.start] + f"[REDACTED:{item.entity_type}]" + result[item.end :]
    return result, len(spans)


def has_explicit_us_entity_context(text: str, start: int, entity_type: str, end: int | None = None) -> bool:
    pattern: Final = (
        _US_DRIVER_LICENSE_CTX_RE
        if entity_type == "US_DRIVER_LICENSE"
        else (_US_SSN_CTX_RE if entity_type == "US_SSN" else None)
    )
    if pattern is None:
        return False
    actual_end: Final = start if end is None else end
    before: Final = text[max(0, start - 64) : start]
    for match in pattern.finditer(before):
        if _US_ENTITY_CONTEXT_GAP_RE.fullmatch(before[match.end() :]):
            return True
    after: Final = text[actual_end : min(len(text), actual_end + 64)]
    for match in pattern.finditer(after):
        if _US_ENTITY_CONTEXT_GAP_RE.fullmatch(after[: match.start()]):
            return True
    return False


def find_labeled_us_ssn(text: str, entities: Sequence[str]) -> tuple[DetectedEntity, ...]:
    if "US_SSN" not in entities:
        return ()
    return tuple(
        DetectedEntity(match.start(), match.end(), "US_SSN", 0.85)
        for match in _US_SSN_SHAPE_RE.finditer(text)
        if has_explicit_us_entity_context(text, match.start(), "US_SSN", match.end())
    )


def _is_inside_us_ssn_shape(text: str, start: int, end: int) -> bool:
    for match in _US_SSN_SHAPE_RE.finditer(text, max(0, start - 12), min(len(text), end + 12)):
        if match.start() <= start and end <= match.end():
            return True
    return False


def normalize_spans(text: str, results: Sequence[RecognizerResultProtocol]) -> tuple[SpanTuple, ...]:
    seen: Final[set[tuple[int, int, str]]] = set()  # mutable-ok: deduplicates span coordinates
    spans: Final[list[SpanTuple]] = []  # mutable-ok: local accumulator converted immediately to tuple
    ranges: Final = json_value_ranges(text)
    metadata_ranges: Final = catalog_metadata_ranges(text)
    markers: Final = redaction_ranges(text)
    irreversible_ranges: Final = (
        *((res.start, res.end) for res in results if res.entity_type in IRREVERSIBLE_ENTITY_TYPES),
        *((left, right) for left, right in markers if text.startswith("[REDACTED:", left)),
    )
    for res in results:
        if res.entity_type in FREEFORM_PII_TYPES and is_non_entity_label(
            text, res.start, res.end, text[res.start : res.end].lower()
        ):
            continue
        if res.entity_type in IGNORED_ENTITY_TYPES:
            continue
        if res.entity_type == "URL" and overlaps_ranges(res.start, res.end, irreversible_ranges):
            continue
        excluded = markers if res.entity_type in FREEFORM_PII_TYPES else ()
        for start, end in without_ranges(((res.start, res.end),), excluded):
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end:
                continue
            # A remote recognizer can flag a placeholder in an assignment such as MY_APP_TOKEN=...
            if res.entity_type in IRREVERSIBLE_ENTITY_TYPES and text[start:end] in _REDACTION_MARKERS:
                continue
            if res.entity_type not in IRREVERSIBLE_ENTITY_TYPES and overlaps_ranges(start, end, metadata_ranges):
                continue
            if res.entity_type in FREEFORM_PII_TYPES and not freeform_span_in_field(text, start, end, ranges):
                continue
            key = (start, end, res.entity_type)
            if key not in seen:
                seen.add(key)
                spans.append((start, end, res.entity_type, float(res.score)))
    return tuple(spans)


def resolve_overlaps(spans: Sequence[SpanTuple]) -> tuple[SpanTuple, ...]:
    ordered: Final = sorted(spans, key=lambda s: (-(s[1] - s[0]), -s[3], s[0]))
    starts: Final[list[int]] = []  # mutable-ok: sorted index of accepted intervals
    chosen: Final[list[SpanTuple]] = []  # mutable-ok: greedy non-overlapping span selector
    for span in ordered:
        start, end, _, _ = span
        pos = bisect_right(starts, start)
        if pos and chosen[pos - 1][1] > start and chosen[pos - 1][0] < end:
            continue
        if pos < len(starts) and starts[pos] < end:
            continue
        starts.insert(pos, start)
        chosen.insert(pos, span)
    return tuple(chosen)


def _dedupe_entities(results: Sequence[DetectedEntity]) -> tuple[DetectedEntity, ...]:
    unique: Final[dict[tuple[int, int, str], DetectedEntity]] = {}  # mutable-ok: preserves first span order
    for res in results:
        key = (res.start, res.end, res.entity_type)
        current = unique.get(key)
        if current is None or (
            res.entity_type in {"US_BANK_NUMBER", "US_DRIVER_LICENSE", "IBAN_CODE"} and res.score > current.score
        ):
            unique[key] = res
    return tuple(unique.values())


def _find_installed_spacy_model(candidates: Sequence[str]) -> str | None:
    for model_name in candidates:
        if importlib.util.find_spec(model_name) is not None:
            return model_name
    return None


def _default_nlp_configuration() -> dict[str, object]:  # mutable-ok: presidio NlpEngineProvider requires dict config
    en_model: Final = _find_installed_spacy_model(("en_core_web_lg", "en_core_web_md", "en_core_web_sm"))
    zh_model: Final = _find_installed_spacy_model(("zh_core_web_lg", "zh_core_web_md", "zh_core_web_sm"))
    models: Final[list[dict[str, str]]] = []  # mutable-ok: presidio config schema
    if en_model:
        models.append({"lang_code": "en", "model_name": en_model})
    if zh_model:
        models.append({"lang_code": "zh", "model_name": zh_model})
    if not models:
        raise RuntimeError(
            "No SpaCy language model found for LocalPresidio. Install en_core_web_sm / zh_core_web_sm "
            "or provide analyzer_config_path."
        )
    return {"nlp_engine_name": "spacy", "models": models}


class _PresidioNerConfig(Protocol):
    labels_to_ignore: list[str]  # mutable-ok: presidio NerModelConfiguration attribute


class _PresidioNlpWithMap(Protocol):
    @property
    def nlp(self) -> Mapping[str, object]: ...


class _PresidioNlpEngine(Protocol):
    @property
    def ner_model_configuration(self) -> _PresidioNerConfig: ...


class _PresidioNlpProvider(Protocol):
    def create_engine(self) -> _PresidioNlpEngine: ...


class _PresidioNlpModule(Protocol):
    def NlpEngineProvider(
        self,
        *,
        conf_file: str | None = None,
        nlp_configuration: Mapping[str, object] | None = None,
    ) -> _PresidioNlpProvider: ...


class _PresidioRegistry(Protocol):
    recognizers: list[object]  # mutable-ok: presidio RecognizerRegistry attribute

    def add_recognizer(self, recognizer: object) -> None: ...


class _PresidioAnalyzerInstance(AnalyzerProtocol, Protocol):
    @property
    def registry(self) -> _PresidioRegistry: ...


class _PresidioModule(Protocol):
    def AnalyzerEngine(
        self,
        *,
        nlp_engine: _PresidioNlpEngine,
        supported_languages: Sequence[str],
    ) -> _PresidioAnalyzerInstance: ...

    def PatternRecognizer(
        self,
        *,
        supported_entity: str,
        patterns: Sequence[object],
        supported_language: str,
        context: Sequence[str] | None = None,
    ) -> object: ...

    def Pattern(self, *, name: str, regex: str, score: float) -> object: ...


def create_configured_analyzer(config_path: str = "") -> AnalyzerProtocol:
    t_start: Final = time.perf_counter()
    presidio_mod: Final = require_attributes(
        importlib.import_module("presidio_analyzer"),
        _PresidioModule,
        "AnalyzerEngine",
        "PatternRecognizer",
        "Pattern",
    )
    nlp_mod: Final = require_attributes(
        importlib.import_module("presidio_analyzer.nlp_engine"),
        _PresidioNlpModule,
        "NlpEngineProvider",
    )

    resolved_path: Final = config_path if config_path and os.path.exists(config_path) else ""
    provider: Final = (
        nlp_mod.NlpEngineProvider(conf_file=resolved_path)
        if resolved_path
        else nlp_mod.NlpEngineProvider(nlp_configuration=_default_nlp_configuration())
    )
    nlp_engine: Final = provider.create_engine()
    ner_cfg: Final = nlp_engine.ner_model_configuration
    ner_cfg.labels_to_ignore = [label for label in ner_cfg.labels_to_ignore if label not in {"ORG", "ORGANIZATION"}]
    supported_langs: Final = (
        list(nlp_engine.nlp.keys()) if has_attributes(nlp_engine, _PresidioNlpWithMap, "nlp") else ["en", "zh"]
    )
    analyzer_inst: Final = presidio_mod.AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=supported_langs)

    removed_names: Final = frozenset({"PhoneRecognizer", "EmailRecognizer"})
    analyzer_inst.registry.recognizers = [
        rec for rec in analyzer_inst.registry.recognizers if type(rec).__name__ not in removed_names
    ]

    def to_presidio_patterns(specs: Sequence[PatternSpec]) -> list[object]:  # mutable-ok: presidio API expects list
        return [presidio_mod.Pattern(name=spec.name, regex=spec.regex, score=spec.score) for spec in specs]

    for lang in supported_langs:
        analyzer_inst.registry.add_recognizer(
            presidio_mod.PatternRecognizer(
                supported_entity="PHONE_NUMBER",
                patterns=to_presidio_patterns((PHONE_PATTERN,)),
                supported_language=lang,
                context=list(PHONE_CONTEXT),
            )
        )
        analyzer_inst.registry.add_recognizer(
            presidio_mod.PatternRecognizer(
                supported_entity="CN_ID_CARD",
                patterns=to_presidio_patterns((CN_ID_PATTERN,)),
                supported_language=lang,
            )
        )
        analyzer_inst.registry.add_recognizer(
            presidio_mod.PatternRecognizer(
                supported_entity="EMAIL_ADDRESS",
                patterns=to_presidio_patterns((EMAIL_PATTERN,)),
                supported_language=lang,
            )
        )
        for entity_type, spec in (
            ("DE_TAX_ID", DE_TAX_ID_PATTERN),
            ("DE_SV_NUMBER", DE_SV_NUMBER_PATTERN),
            ("DE_BIRTHDATE", DE_BIRTHDATE_PATTERN),
            ("IBAN_CODE", DE_IBAN_PATTERN),
        ):
            analyzer_inst.registry.add_recognizer(
                presidio_mod.PatternRecognizer(
                    supported_entity=entity_type,
                    patterns=to_presidio_patterns((spec,)),
                    supported_language=lang,
                )
            )
        analyzer_inst.registry.add_recognizer(
            presidio_mod.PatternRecognizer(
                supported_entity="PERSON",
                patterns=to_presidio_patterns(DE_PERSON_PATTERNS),
                supported_language=lang,
            )
        )

    if "zh" in supported_langs:
        analyzer_inst.registry.add_recognizer(
            presidio_mod.PatternRecognizer(
                supported_entity="PERSON",
                patterns=to_presidio_patterns(CHINESE_NAME_PATTERNS),
                supported_language="zh",
            )
        )

    elapsed_ms: Final = (time.perf_counter() - t_start) * 1000
    verbose_proxy_logger.info("[LocalPresidio Init] Engine loaded in %.2f ms", elapsed_ms)
    return analyzer_inst


def _valid_fallback_structured_value(entity_type: str, value: str) -> bool:
    if entity_type == "IP_ADDRESS":
        try:
            address: Final = ipaddress.ip_interface(value)
        except ValueError:
            return False
        return not address.ip.is_unspecified
    if entity_type == "IBAN_CODE":
        compact: Final = re.sub(r"[ -]", "", value).upper()
        if not 15 <= len(compact) <= 34:
            return False
        digits: Final = "".join(str(int(char, 36)) for char in compact[4:] + compact[:4])
        return int(digits) % 97 == 1
    if entity_type == "US_SSN":
        ssn: Final = re.sub(r"\D", "", value)
        return len(ssn) == 9 and 0 < int(ssn[:3]) < 900 and ssn[:3] != "666" and ssn[3:5] != "00" and ssn[5:] != "0000"
    if entity_type == "US_PASSPORT":
        return re.fullmatch(r"(?:[A-Z]\d{8}|\d{9})", value, re.IGNORECASE) is not None
    return True


_NAME_LINE: Final = re.compile(
    r"^[ \t]*(?:(?:[Nn]ame|[Cc]ontact|[Oo]wner|姓名|联系人)[ \t]*[：:][ \t]*)?"
    r"([A-Z][a-z]{1,24}[ \t]+[A-Z][a-z]{1,24}|[\u4e00-\u9fff]{3,4})[ \t]*$",
    re.MULTILINE,
)


class _Signal(Enum):
    """Necessary conditions only. The original patterns still produce all spans."""

    IDENTIFIER = r"(?i:bank|driv|steuer|versicherungsnummer|sv[ -]?n|iban)|[A-Z]{2}\d\d"
    CHINESE_NAME = r"我叫|我是|本人叫|寄给|姓|联|收|负|客户|患者|员工|通知|先生|女士|(?i:contact|full_name|user|name)"
    NAME_LINE = "(?m)" + _NAME_LINE.pattern
    PHONE = r"\d{3}|\+"
    CN_ID = r"\d{6}"
    SUPPLEMENT = (
        r"我叫|本人叫|请通知|请联系|先生|女士|[和与及]|公司名称|单位名称|工作单位|所属公司|供职于|任职于|就职于|我在"
    )
    LATIN_NAME = LATIN_CONTEXT_TRIGGER
    ZH_LATIN_NAME = ZH_LATIN_CONTEXT_TRIGGER
    DE_LATIN_NAME = DE_LATIN_CONTEXT_TRIGGER


_SIGNALS: Final = tuple(_Signal)
_PERSON_CUES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "chinese_name_after_wo_shi": "我是",
        "chinese_name_after_wo_jiao": "我叫",
        "chinese_name_after_xing_ming": "姓名|本人叫|联系|用户|同事|朋友|通知",
        "chinese_name_after_label": "姓名|联系人|收件人|负责人|客户|患者|员工",
        "chinese_name_before_title": "先生|女士|老师|博士|教授|主任|经理",
        "de_person_after_title": "Herr|Frau",
        "de_person_after_label": "Name:|Mitarbeiter:|Angestellter:",
    }
)
_FALLBACK_SPECS: Final[tuple[tuple[str, PatternSpec, int, str], ...]] = (
    ("PHONE_NUMBER", PHONE_PATTERN, 0, r"\d{3}|\+"),
    ("EMAIL_ADDRESS", EMAIL_PATTERN, 0, "@"),
    ("CN_ID_CARD", CN_ID_PATTERN, 0, r"\d{6}"),
    ("DE_TAX_ID", DE_TAX_ID_PATTERN, 0, r"\d{6}"),
    ("DE_SV_NUMBER", DE_SV_NUMBER_PATTERN, 0, r"\d{6}"),
    ("DE_BIRTHDATE", DE_BIRTHDATE_PATTERN, 0, "Geburtsdatum"),
    ("IBAN_CODE", DE_IBAN_PATTERN, re.IGNORECASE, r"(?i:DE)\d\d"),
    *(("PERSON", spec, 0, _PERSON_CUES.get(spec.name, "")) for spec in (*CHINESE_NAME_PATTERNS, *DE_PERSON_PATTERNS)),
)


class RegexFallbackAnalyzer:
    """Pattern analyzer for environments without presidio_analyzer or spaCy."""

    def analyze(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches AnalyzerProtocol signature
    ) -> Sequence[RecognizerResultProtocol]:
        return self.analyze_candidates(text, score_threshold, entities, _scanner().fallback(text))

    def analyze_candidates(
        self, text: str, score_threshold: float, entities: Sequence[str], candidates: Sequence[int]
    ) -> tuple[DetectedEntity, ...]:
        allowed: Final = frozenset(entities)
        found: Final[list[DetectedEntity]] = []  # mutable-ok: local accumulator
        split: Final = bisect_left(candidates, len(_FALLBACK_SPECS))
        for index in candidates[:split]:
            entity_type, spec, flags, _ = _FALLBACK_SPECS[index]
            if entity_type not in allowed or spec.score < score_threshold:
                continue
            for match in re.finditer(spec.regex, text, flags):
                if match.end() > match.start():
                    found.append(
                        DetectedEntity(
                            match.start(),
                            match.end(),
                            entity_type,
                            spec.score,
                            context_validated=(entity_type == "PERSON"),
                        )
                    )
        for index in candidates[split:]:
            entity_type, pattern, group, _ = _FALLBACK_STRUCTURED_PATTERNS[index - len(_FALLBACK_SPECS)]
            if entity_type not in allowed or score_threshold > 0.85:
                continue
            for match in pattern.finditer(text):
                start, raw_end = match.span(group)
                if entity_type == "US_SSN" and _NON_SSN_CONTEXT_RE.search(text[max(0, start - 40) : start]):
                    continue
                raw_value = text[start:raw_end]
                value = raw_value.rstrip(".,;:!?)]") if entity_type == "URL" else raw_value
                end = start + len(value)
                if end > start and _valid_fallback_structured_value(entity_type, value):
                    found.append(DetectedEntity(start, end, entity_type, 0.85))
        return tuple(found)


class _RemoteAnalyzeRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    start: int
    end: int
    entity_type: str
    score: float


_ChunkRows: TypeAlias = Sequence[_RemoteAnalyzeRow | DetectedEntity]
_REMOTE_ANALYZE_ADAPTER: Final = TypeAdapter(tuple[_RemoteAnalyzeRow, ...])
_DEFAULT_FALLBACK_COOLDOWN_SECONDS: Final = 30.0
_REMOTE_TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})
_CHUNK_BREAK_CHARS: Final = " \t。！？.!?;；,，"


@dataclass(frozen=True, slots=True)
class _RemoteBudget:
    deadline: float
    cancelled: threading.Event
    endpoint: TextEndpoint | None
    threshold: int


_REMOTE_BUDGET: Final[ContextVar[_RemoteBudget | None]] = ContextVar("presidio_remote_budget", default=None)


@dataclass(frozen=True, slots=True)
class TextLLMAdapter:
    endpoint: TextEndpoint
    deadline: float
    cancelled: threading.Event

    def analyze(
        self,
        text: str,
        entities: Sequence[str],
        analysis: OnnxAnalysis | None,
        *,
        credentials: tuple[DetectedEntity, ...] | None = None,
    ) -> tuple[DetectedEntity, ...]:
        if analysis is not None and analysis.cached is not None:
            return analysis.cached
        model: Final = self.endpoint.model if isinstance(self.endpoint, AttachmentVision) else ""
        with detector_phase("llm", model, "preprocess"):
            excluded: Final = analysis.excluded if analysis else ()
            protected: Final = credentials if credentials is not None else find_execution_secrets(text)
            secrets: Final = tuple((hit.start, hit.end) for hit in protected)
            intervals: Final = _active_text_intervals(text, skip_metadata=True, excluded=(*excluded, *secrets))
            sample: Final = _masked_intervals(text, intervals)
        rows: Final = analyze_text(
            sample, self.endpoint, entities, analysis.chunks if analysis else None, self.deadline, self.cancelled
        )
        if model and sample is not text and any(text[r.start : r.end] != sample[r.start : r.end] for r in rows):
            raise DetectorExecutionError("Text entity crosses excluded data", detector="qwen_text")
        if analysis is not None:
            # A successful empty response also covers its input, including on cache hits.
            analysis.record(rows, qwen_ranges=intervals if isinstance(self.endpoint, AttachmentVision) else ())
        return rows


def text_route(text: str) -> TextLLMAdapter | None:
    budget: Final = _REMOTE_BUDGET.get()
    if not budget or not budget.endpoint:
        return None
    endpoint: Final = budget.endpoint
    selected: Final = (
        len(text) >= endpoint.min_chars if isinstance(endpoint, TextLLM) else needs_qwen(text, budget.threshold)
    )
    return TextLLMAdapter(endpoint, budget.deadline, budget.cancelled) if selected else None


@contextmanager
def remote_analysis_budget(
    config: LocalPresidioConfig, *, endpoint: TextEndpoint | None = None
) -> Generator[None, None, None]:
    if not config.remote_analyzer_url and not endpoint:
        yield
        return
    outer: Final = _REMOTE_BUDGET.get()
    limit: Final = time.monotonic() + config.remote_analyzer_deadline_seconds
    budget: Final = _RemoteBudget(
        min(outer.deadline, limit) if outer else limit,
        outer.cancelled if outer else threading.Event(),
        endpoint,
        config.qwen_text_min_chars,
    )
    token: Final = _REMOTE_BUDGET.set(budget)
    try:
        yield
    except BaseException:
        budget.cancelled.set()
        raise
    finally:
        _REMOTE_BUDGET.reset(token)


@dataclass(frozen=True, slots=True)
class _ChunkSlice:
    packed_start: int
    packed_end: int
    orig_start: int
    cut_left: bool = False
    cut_right: bool = False


@dataclass(frozen=True, slots=True)
class _PackedChunk:
    text: str
    slices: tuple[_ChunkSlice, ...]


def iter_non_metadata_intervals(text: str, raw_meta: Sequence[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    text_len: Final = len(text)
    ordered: Final = sorted(raw_meta)
    cursor = 0  # rebind-ok: advances past merged metadata ranges
    for raw_start, raw_end in ordered:
        start = max(0, min(text_len, raw_start))
        end = max(start, min(text_len, raw_end))
        if start >= end:
            continue
        if start > cursor and text[cursor:start].strip():
            yield cursor, start
        cursor = max(cursor, end)
    if cursor < text_len and text[cursor:text_len].strip():
        yield cursor, text_len


def _active_text_intervals(
    text: str, *, skip_metadata: bool, excluded: tuple[tuple[int, int], ...] = ()
) -> tuple[tuple[int, int], ...]:
    if not text.strip():
        return ()
    raw_meta: Final = excluded + catalog_metadata_ranges(text) if skip_metadata else excluded
    if not raw_meta:
        return ((0, len(text)),)
    return tuple(iter_non_metadata_intervals(text, raw_meta))


def _find_chunk_break(text: str, floor: int, window_end: int) -> tuple[int, bool]:
    nl_idx: Final = text.rfind("\n", floor, window_end)
    if nl_idx >= floor:
        return nl_idx + 1, True
    for idx in range(window_end - 1, floor - 1, -1):
        if text[idx] in _CHUNK_BREAK_CHARS:
            return idx + 1, False
    return window_end, False


def _iter_interval_pieces(
    text: str,
    seg_start: int,
    seg_end: int,
    max_chars: int,
) -> Iterator[tuple[int, int, bool, bool]]:
    if seg_end - seg_start <= max_chars:
        yield seg_start, seg_end, False, False
        return
    overlap: Final = min(128, max(32, max_chars // 10))
    cursor = seg_start  # rebind-ok: advances sliding chunk start
    cut_left = False  # rebind-ok: tracks overlap cut on left boundary
    while cursor < seg_end:
        if seg_end - cursor <= max_chars:
            yield cursor, seg_end, cut_left, False
            return
        floor = cursor + (max_chars // 2)
        window_end = cursor + max_chars
        sub_end, clean_nl = _find_chunk_break(text, floor, window_end)
        yield cursor, sub_end, cut_left, not clean_nl
        raw_back = max(cursor + 1, sub_end - overlap)
        if clean_nl:
            prev_nl = text.rfind("\n", raw_back, sub_end - 1)
            cursor = (prev_nl + 1) if prev_nl >= raw_back else raw_back
            cut_left = prev_nl < raw_back
        else:
            cursor = raw_back
            cut_left = True


def _flush_packed_buffer(
    text: str,
    buffer: Sequence[tuple[int, int, bool, bool]],
) -> _PackedChunk:
    if len(buffer) == 1:
        p_start, p_end, c_left, c_right = buffer[0]
        piece_text: Final = text if (p_start == 0 and p_end == len(text)) else text[p_start:p_end]
        return _PackedChunk(
            text=piece_text,
            slices=(_ChunkSlice(0, len(piece_text), p_start, c_left, c_right),),
        )
    parts: Final[list[str]] = []  # mutable-ok: joins non-overlapping gap substrings
    slices: Final[list[_ChunkSlice]] = []  # mutable-ok: builds packed slice offset table
    offset = 0  # rebind-ok: tracks cumulative offset in packed chunk text
    for idx, (p_start, p_end, c_left, c_right) in enumerate(buffer):
        if idx > 0:
            parts.append("\n\n")
            offset += 2
        piece_len = p_end - p_start
        parts.append(text[p_start:p_end])
        slices.append(_ChunkSlice(offset, offset + piece_len, p_start, c_left, c_right))
        offset += piece_len
    return _PackedChunk(text="".join(parts), slices=tuple(slices))


def _iter_packed_chunks(
    text: str,
    pieces: Sequence[tuple[int, int, bool, bool]],
    max_chars: int,
) -> Iterator[_PackedChunk]:
    buffer: Final[list[tuple[int, int, bool, bool]]] = []  # mutable-ok: batches adjacent non-overlapping gaps
    packed_len = 0  # rebind-ok: tracks current batch character count
    prev_end = -1  # rebind-ok: tracks end offset of previous piece in batch
    for piece in pieces:
        p_start, p_end, _, _ = piece
        piece_len = p_end - p_start
        can_append = bool(buffer) and p_start >= prev_end and (packed_len + 2 + piece_len <= max_chars)
        if buffer and not can_append:
            yield _flush_packed_buffer(text, buffer)
            buffer.clear()
            packed_len = 0
        packed_len = (packed_len + 2 + piece_len) if buffer else piece_len
        buffer.append(piece)
        prev_end = p_end
    if buffer:
        yield _flush_packed_buffer(text, buffer)


def _build_remote_chunks(
    text: str, max_chars: int, *, skip_metadata: bool, excluded: tuple[tuple[int, int], ...] = ()
) -> tuple[_PackedChunk, ...]:
    eff_max: Final = max(256, max_chars)
    intervals: Final = _active_text_intervals(text, skip_metadata=skip_metadata, excluded=excluded)
    if not intervals:
        return ()
    pieces: Final[list[tuple[int, int, bool, bool]]] = []  # mutable-ok: collects split interval pieces
    for seg_start, seg_end in intervals:
        pieces.extend(_iter_interval_pieces(text, seg_start, seg_end, eff_max))
    return tuple(_iter_packed_chunks(text, pieces, eff_max))


def _within_slice(row: _RemoteAnalyzeRow | DetectedEntity, slices: Sequence[_ChunkSlice]) -> bool:
    return any(sl.packed_start <= row.start and row.end <= sl.packed_end for sl in slices)


def _rescan_slices(chunk: _PackedChunk, rows: _ChunkRows, fetch: Callable[[_PackedChunk], _ChunkRows]) -> _ChunkRows:
    # A span crossing an artificial separator has no unique mapping to the original text.
    ambiguous: Final = tuple(row for row in rows if not _within_slice(row, chunk.slices))
    if not ambiguous:
        return rows
    recovered: Final[list[_RemoteAnalyzeRow | DetectedEntity]] = [  # mutable-ok: retain unambiguous detections
        row for row in rows if _within_slice(row, chunk.slices)
    ]
    for sl in chunk.slices:
        if not any(row.start <= sl.packed_end and sl.packed_start <= row.end for row in ambiguous):
            continue
        text = chunk.text[sl.packed_start : sl.packed_end]
        isolated = _PackedChunk(text, (_ChunkSlice(0, len(text), sl.packed_start),))
        recovered.extend(row for row, _ in _map_chunk_rows(isolated, fetch(isolated)))
    return tuple(recovered)


def _map_chunk_rows(
    chunk: _PackedChunk,
    rows: Sequence[_RemoteAnalyzeRow | DetectedEntity],
) -> Iterator[tuple[DetectedEntity, bool]]:
    chunk_len: Final = len(chunk.text)
    for row in rows:
        if not (0 <= row.start < row.end <= chunk_len):
            raise DetectorExecutionError(
                "Invalid analyzer offsets", code="detector_unavailable", detector="remote_presidio_onnx"
            )
        for sl in chunk.slices:
            if sl.packed_start <= row.start and row.end <= sl.packed_end:
                touches_cut = (sl.cut_left and row.start == sl.packed_start) or (
                    sl.cut_right and row.end == sl.packed_end
                )
                yield (
                    DetectedEntity(
                        start=sl.orig_start + (row.start - sl.packed_start),
                        end=sl.orig_start + (row.end - sl.packed_start),
                        entity_type=row.entity_type,
                        score=row.score,
                        context_validated=(row.score >= 0.7),
                    ),
                    touches_cut,
                )
                break


def _is_strictly_covered(ent: DetectedEntity, candidates: Sequence[tuple[DetectedEntity, bool]]) -> bool:
    ent_len: Final = ent.end - ent.start
    return any(
        other.start <= ent.start and ent.end <= other.end and (other.end - other.start) > ent_len
        for other, _ in candidates
    )


def _merge_chunk_entities(tagged: Sequence[tuple[DetectedEntity, bool]]) -> tuple[DetectedEntity, ...]:
    best: Final[dict[tuple[int, int, str], DetectedEntity]] = {}  # mutable-ok: deduplicates overlapping chunk hits
    for ent, touches_cut in tagged:
        if touches_cut and ent.entity_type not in IRREVERSIBLE_ENTITY_TYPES and _is_strictly_covered(ent, tagged):
            continue
        key = (ent.start, ent.end, ent.entity_type)
        existing = best.get(key)
        if existing is None or ent.score > existing.score:
            best[key] = ent
    return tuple(sorted(best.values(), key=lambda item: (item.start, item.end)))


def _fallback_languages(text: str, language: str, *, mixed_script: bool) -> tuple[str, ...]:
    if language != "auto":
        return (language,)
    detected, german_doc = _scanner().language(text)
    eff_lang: Final = "de" if german_doc and detected == "en" else detected
    primary: Final = analyzer_language(eff_lang)
    if mixed_script and primary == "zh" and bool(LATIN_NAMEISH_RE.search(text)):
        return (primary, "en")
    return (primary,)


def _build_local_analyzer(config_path: str) -> AnalyzerProtocol:
    if config_path and not os.path.exists(config_path):
        raise DetectorExecutionError(
            f"Configured analyzer_config_path does not exist: {config_path}",
            code="detector_unavailable",
            detector="local_presidio",
        )
    try:
        return create_configured_analyzer(config_path)
    except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError) as exc:
        if config_path:
            raise DetectorExecutionError(str(exc), code="detector_unavailable", detector="local_presidio") from exc
        verbose_proxy_logger.warning(
            "[LocalPresidio] Presidio/SpaCy engine unavailable (%s); falling back to regex analyzer", exc
        )
        return RegexFallbackAnalyzer()


class _LazyLocalFallbackAnalyzer:
    def __init__(self, config_path: str = "") -> None:
        self._config_path: Final = config_path
        self._lock: Final = threading.Lock()
        self._engine: AnalyzerProtocol | None = None

    def _get_engine(self) -> AnalyzerProtocol:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            resolved: Final = _build_local_analyzer(self._config_path)
            self._engine = resolved
            return resolved

    def analyze(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches AnalyzerProtocol signature
    ) -> Sequence[RecognizerResultProtocol]:
        return self._get_engine().analyze(
            text=text,
            language=language,
            score_threshold=score_threshold,
            entities=entities,
        )


class _RemoteAnalysisRejected(DetectorExecutionError):
    @classmethod
    def check(cls, response: httpx.Response) -> None:
        if response.status_code in (401, 403) or response.is_redirect:
            raise cls("Analyzer authentication or redirect rejected", detector="remote_presidio_onnx")
        if response.status_code not in (422, 503):
            return
        payload: Final = loads_json_object(response.content)
        detail: Final = as_str_mapping(payload.get("detail")) if payload else None
        code: Final = detail.get("code") if detail else None
        if isinstance(code, str) and code in ("analysis_incomplete", "analysis_busy", "analysis_failed"):
            raise cls(code, detector="remote_presidio_onnx")


class _RemoteAnalysisCancelled(_RemoteAnalysisRejected):
    def __init__(self) -> None:
        super().__init__("Remote analysis cancelled", detector="remote_presidio_onnx")


def _deadline_exceeded() -> _RemoteAnalysisRejected:
    return _RemoteAnalysisRejected(
        "Remote analysis deadline exceeded", code="detector_timeout", detector="remote_presidio_onnx"
    )


class RemotePresidioOnnxAnalyzer:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 10.0,
        deadline_seconds: float = DEFAULT_REMOTE_ANALYZER_DEADLINE_SECONDS,
        concurrency: int = DEFAULT_REMOTE_ANALYZER_CONCURRENCY,
        max_chunk_chars: int = DEFAULT_REMOTE_ANALYZER_CHUNK_CHARS,
        max_retries: int = 0,
        allow_fallback: bool = False,
        fallback_cooldown_seconds: float = _DEFAULT_FALLBACK_COOLDOWN_SECONDS,
        mixed_script_analysis: bool = True,
        fallback: AnalyzerProtocol | None = None,
        http_client: HTTPHandler | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._endpoint: Final = f"{base_url.rstrip('/')}/analyze"
        self._api_key: Final = api_key
        self._timeout: Final = timeout_seconds
        if not 0 < deadline_seconds <= threading.TIMEOUT_MAX or concurrency < 1:
            raise ValueError("Invalid remote analyzer deadline or concurrency")
        self._deadline_seconds: Final = deadline_seconds
        self._concurrency: Final = concurrency
        self._max_chunk_chars: Final = max(256, max_chunk_chars)
        self._max_retries: Final = max(0, max_retries)
        self._allow_fallback: Final = allow_fallback
        self._fallback_cooldown: Final = max(0.0, fallback_cooldown_seconds)
        self._mixed_script_analysis: Final = mixed_script_analysis
        self._fallback: Final = fallback
        self._client: Final = http_client or HTTPHandler(timeout=timeout_seconds, follow_redirects=False)
        self._inflight_sem: Final = threading.BoundedSemaphore(concurrency)
        self._pool: Final = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="presidio-remote")
        self._pending_lock: Final = threading.Lock()
        self._pending: Final[dict[str, Future[_ChunkRows]]] = {}  # mutable-ok: in-flight requests only
        self._clock: Final = clock
        self._fallback_until: float = 0.0

    def _remaining(self, deadline: float) -> float:
        remaining: Final = deadline - self._clock()
        if remaining <= 0:
            raise _deadline_exceeded()
        return remaining

    def _post_chunk(
        self,
        *,
        chunk_text: str,
        window_scope: AnalysisCache | None,
        deadline: float,
        cancelled: threading.Event,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: JSON request payload list matching AnalyzerProtocol
    ) -> tuple[_RemoteAnalyzeRow, ...]:
        headers: Final = (
            {
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
                **(window_scope.window_headers if window_scope else {}),
            }
            if self._api_key
            else {"Accept": "application/json"}
        )
        payload: Final = {
            "text": chunk_text,
            "language": language,
            "score_threshold": score_threshold,
            "entities": entities,
        }
        total_attempts: Final = 1 + self._max_retries
        for attempt in range(total_attempts):
            if cancelled.is_set():
                raise _RemoteAnalysisCancelled()
            is_last = (attempt + 1) >= total_attempts
            try:
                timeout = min(self._timeout, self._remaining(deadline))
                with detector_call("onnx") as call:
                    resp = self._client.client.post(
                        self._endpoint,
                        json=payload,
                        headers=headers,
                        timeout=timeout,
                        follow_redirects=False,
                    )
                    self._remaining(deadline)
                    _RemoteAnalysisRejected.check(resp)
                    if resp.status_code in _REMOTE_TRANSIENT_STATUS_CODES and not is_last:
                        call.failed = True
                        continue
                    resp.raise_for_status()
                    return _REMOTE_ANALYZE_ADAPTER.validate_json(resp.content)
            except _RemoteAnalysisRejected:
                raise
            except (httpx.TimeoutException, LiteLLMTimeout) as exc:
                if not is_last:
                    continue
                raise DetectorExecutionError(
                    str(exc), code="detector_timeout", detector="remote_presidio_onnx"
                ) from exc
            except httpx.TransportError as exc:
                if not is_last:
                    continue
                raise DetectorExecutionError(
                    str(exc), code="detector_unavailable", detector="remote_presidio_onnx"
                ) from exc
            except ValidationError:
                raise _RemoteAnalysisRejected("Invalid analyzer response", detector="remote_presidio_onnx") from None
            except (httpx.HTTPError, ValueError, OSError, RuntimeError) as exc:
                raise DetectorExecutionError(
                    str(exc), code="detector_unavailable", detector="remote_presidio_onnx"
                ) from exc
        return ()

    def _shared_chunk(
        self,
        key: str,
        load: Callable[[], _ChunkRows],
        deadline: float,
    ) -> Sequence[_RemoteAnalyzeRow | DetectedEntity]:
        task: Final = Future[_ChunkRows]()
        with self._pending_lock:
            existing: Final = self._pending.setdefault(key, task)
        if existing is not task:
            try:
                return existing.result(timeout=self._remaining(deadline))
            except _RemoteAnalysisCancelled:
                # Another request may have owned this shared operation and cancelled its own retry.
                return load()
            except TimeoutError as exc:
                raise _deadline_exceeded() from exc
        try:
            result: Final = load()
        except BaseException as exc:
            task.set_exception(exc)
            raise
        else:
            task.set_result(result)
            return result
        finally:
            with self._pending_lock:
                del self._pending[key]

    def _can_fallback(self, error: BaseException) -> bool:
        return (
            self._allow_fallback
            and self._fallback is not None
            and isinstance(error, DetectorExecutionError)
            and not isinstance(error, _RemoteAnalysisRejected)
        )

    def _fetch_wave(
        self,
        chunks: Sequence[_PackedChunk],
        fetch: Callable[[_PackedChunk], _ChunkRows],
        deadline: float,
        cancelled: threading.Event,
    ) -> tuple[_ChunkRows, ...]:
        def release(task: Future[_ChunkRows]) -> None:
            # Signal peers before releasing the slot to a waiting segment of the same request.
            error: Final = None if task.cancelled() else task.exception()
            if error is not None and not self._can_fallback(error):
                cancelled.set()
            self._inflight_sem.release()

        futures: Final[list[Future[_ChunkRows]]] = []  # mutable-ok: track partially submitted work for cancellation
        try:
            for chunk in chunks:
                if cancelled.is_set():
                    break
                if not self._inflight_sem.acquire(timeout=self._remaining(deadline)):
                    raise _deadline_exceeded()
                if cancelled.is_set():
                    self._inflight_sem.release()
                    break
                try:
                    task = self._pool.submit(copy_context().run, fetch, chunk)
                except BaseException:
                    self._inflight_sem.release()
                    raise
                task.add_done_callback(release)
                futures.append(task)
            for completed in as_completed(futures, timeout=self._remaining(deadline)):
                error = completed.exception()
                # With local fallback enabled, a transient failure cannot hide another worker's explicit rejection.
                if error is not None and not self._can_fallback(error):
                    raise error
            if cancelled.is_set():
                raise _RemoteAnalysisCancelled()
            return tuple(future.result() for future in futures)
        except TimeoutError as exc:
            raise _deadline_exceeded() from exc
        finally:
            for future in futures:
                future.cancel()

    def _analyze_remote(
        self,
        *,
        text: str,
        analysis: OnnxAnalysis | None,
        packed: bool,
        deadline: float,
        cancelled: threading.Event,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches AnalyzerProtocol signature
    ) -> tuple[DetectedEntity, ...]:
        history: Final = analysis.chunks if analysis else None
        excluded: Final = analysis.excluded if analysis else ()
        requested: Final = frozenset(entities)
        # Default runs already isolate credentials locally. Keep explicit secret scans over all metadata.
        skip_metadata: Final = requested.isdisjoint(IRREVERSIBLE_ENTITY_TYPES) or requested.issuperset(
            DEFAULT_PII_ENTITIES
        )
        chunks: Final = _build_remote_chunks(
            text, self._max_chunk_chars, skip_metadata=skip_metadata, excluded=excluded
        )
        if not chunks:
            return ()

        def valid(chunk: _PackedChunk, rows: _ChunkRows) -> bool:
            return all(
                0 <= r.start < r.end <= len(chunk.text) and r.entity_type in entities and 0 <= r.score <= 1
                for r in rows
            )

        def load(chunk: _PackedChunk, key: str) -> Sequence[_RemoteAnalyzeRow | DetectedEntity]:
            cached: Final = history.load_chunk(key) if history else None
            if cached is not None:
                cache_hit("onnx")
                return cached
            rows: Final = self._post_chunk(
                chunk_text=chunk.text,
                window_scope=analysis.window_scope if analysis and analysis.window_scope else history,
                language=language,
                score_threshold=score_threshold,
                entities=entities,
                deadline=deadline,
                cancelled=cancelled,
            )
            if history and len(rows) <= 128 and valid(chunk, rows):
                history.save_chunk(key, tuple(DetectedEntity(r.start, r.end, r.entity_type, r.score) for r in rows))
            return rows

        def validate(chunk: _PackedChunk, rows: _ChunkRows) -> None:
            # Check before mapping: dropped rows would become signed negative results for individual fields.
            if not valid(chunk, rows):
                raise _RemoteAnalysisRejected(
                    "Invalid packed analyzer result" if packed else "Invalid analyzer result",
                    detector="remote_presidio_onnx",
                )

        keys: Final = {c.text: history.cache_key(c.text) for c in chunks if history}
        prefetched: Final = analysis.prefetched if analysis else None
        hits: Final = (
            {prefetched[0]: prefetched[1]}
            if prefetched and len(keys) == 1 and prefetched[0] in keys.values()
            else history.load_chunks(tuple(keys.values()))
            if history
            else {}
        )

        def fetch(chunk: _PackedChunk) -> _ChunkRows:
            if not history:
                return load(chunk, "")
            key: Final = keys.get(chunk.text) or history.cache_key(chunk.text)
            if key in hits:
                return hits[key]
            return self._shared_chunk(key, lambda: load(chunk, key), deadline)

        def checked(chunk: _PackedChunk) -> _ChunkRows:
            rows: Final = fetch(chunk)
            validate(chunk, rows)
            return _rescan_slices(chunk, rows, checked) if len(chunk.slices) > 1 else rows

        return self._dispatch_chunks(chunks, keys, hits, validate, checked, deadline, cancelled)

    def _dispatch_chunks(
        self,
        chunks: Sequence[_PackedChunk],
        keys: Mapping[str, str],
        hits: Mapping[str, _ChunkRows],
        validate: Callable[[_PackedChunk, _ChunkRows], None],
        checked: Callable[[_PackedChunk], _ChunkRows],
        deadline: float,
        cancelled: threading.Event,
    ) -> tuple[DetectedEntity, ...]:
        # Identical single-slice requests share raw rows. Packed separators require their own ambiguity checks.
        def identity(chunk: _PackedChunk) -> str | _PackedChunk:
            return chunk.text if len(chunk.slices) == 1 else chunk

        ready: Final[dict[str | _PackedChunk, _ChunkRows]] = {}  # mutable-ok: validated hits and completed waves
        pending: Final[dict[str | _PackedChunk, _PackedChunk]] = {}  # mutable-ok: deduplicate misses in source order
        tagged: Final[list[tuple[DetectedEntity, bool]]] = []  # mutable-ok: collects mapped spans across chunks
        try:
            for chunk in chunks:
                cached = hits.get(keys.get(chunk.text, ""))
                if cached is not None and (
                    len(chunk.slices) == 1 or all(_within_slice(r, chunk.slices) for r in cached)
                ):
                    validate(chunk, cached)
                    cache_hit("onnx")
                    ready[identity(chunk)] = cached
                else:
                    pending.setdefault(identity(chunk), chunk)
            misses: Final = tuple(pending.values())
            for start in range(0, len(misses), self._concurrency):
                wave = misses[start : start + self._concurrency]
                results = self._fetch_wave(wave, checked, deadline, cancelled)
                for part, rows in zip(wave, results, strict=True):
                    ready[identity(part)] = rows
            if cancelled.is_set():
                raise _RemoteAnalysisCancelled()
            for original in chunks:
                tagged.extend(_map_chunk_rows(original, ready[identity(original)]))
        except BaseException as exc:
            if not self._can_fallback(exc):
                cancelled.set()
            raise
        return _merge_chunk_entities(tagged)

    def _analyze_with_fallback(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches AnalyzerProtocol signature
    ) -> Sequence[RecognizerResultProtocol]:
        if self._fallback is None:
            return ()
        fallback_entities: Final[list[str]] = (  # mutable-ok: AnalyzerProtocol signature requires list[str]
            [ent for ent in entities if ent != "STREET_ADDRESS"] or entities
        )
        langs: Final = _fallback_languages(text, language, mixed_script=self._mixed_script_analysis)
        collected: Final[list[RecognizerResultProtocol]] = []  # mutable-ok: accumulates fallback analyzer passes
        for index, f_lang in enumerate(langs):
            try:
                part = self._fallback.analyze(
                    text=text,
                    language=f_lang,
                    score_threshold=score_threshold,
                    entities=fallback_entities,
                )
            except DetectorExecutionError:
                raise
            except (httpx.TimeoutException, LiteLLMTimeout) as exc:
                raise DetectorExecutionError(str(exc), code="detector_timeout", detector="local_presidio") from exc
            except (RuntimeError, ValueError, TypeError, OSError, httpx.HTTPError, ValidationError) as exc:
                raise DetectorExecutionError(str(exc), code="detector_unavailable", detector="local_presidio") from exc
            if index:
                collected.extend(r for r in part if not CJK_CHAR_RE.search(text[r.start : r.end]))
            else:
                collected.extend(part)
        return tuple(collected)

    def analyze(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],  # mutable-ok: matches AnalyzerProtocol signature
        analysis: OnnxAnalysis | None = None,
        packed: bool = False,
    ) -> Sequence[RecognizerResultProtocol]:
        started: Final = self._clock()
        outer: Final = _REMOTE_BUDGET.get()
        cancelled: Final = outer.cancelled if outer else threading.Event()
        if cancelled.is_set():
            raise _RemoteAnalysisCancelled()
        budget: Final = (
            self._deadline_seconds if outer is None else min(self._deadline_seconds, outer.deadline - time.monotonic())
        )
        deadline: Final = started + budget
        self._remaining(deadline)
        if analysis is not None and analysis.cached is not None:
            return analysis.cached
        if self._allow_fallback and self._fallback is not None and self._clock() < self._fallback_until:
            return self._analyze_with_fallback(
                text=text,
                language=language,
                score_threshold=score_threshold,
                entities=entities,
            )
        try:
            remote: Final = self._analyze_remote(
                analysis=analysis,
                deadline=deadline,
                cancelled=cancelled,
                packed=packed,
                text=text,
                language=language,
                score_threshold=score_threshold,
                entities=entities,
            )
        except _RemoteAnalysisRejected:
            raise
        except DetectorExecutionError as exc:
            self._remaining(deadline)
            if self._allow_fallback and self._fallback is not None:
                if self._fallback_cooldown > 0:
                    self._fallback_until = self._clock() + self._fallback_cooldown
                verbose_proxy_logger.warning(
                    "[LocalPresidio] Remote ONNX analyzer %s; falling back to local analyzer",
                    exc.code,
                )
                return self._analyze_with_fallback(
                    text=text,
                    language=language,
                    score_threshold=score_threshold,
                    entities=entities,
                )
            raise
        self._remaining(deadline)
        if analysis is not None:
            analysis.record(remote)
        return remote


def _masked_intervals(text: str, intervals: tuple[tuple[int, int], ...]) -> str:
    if intervals == ((0, len(text)),):
        return text
    parts: Final[list[str]] = []  # mutable-ok: preserve absolute positions while removing excluded content
    start = 0  # rebind-ok: cursor through disjoint intervals
    for left, right in intervals:
        parts.extend((" " * (left - start), text[left:right]))
        start = right
    return "".join(parts).ljust(len(text))


def _analyzer_entities(
    cfg: LocalPresidioConfig,
    *,
    is_remote: bool,
) -> list[str]:  # mutable-ok: AnalyzerProtocol signature requires list[str]
    if is_remote and cfg.detect_address and "STREET_ADDRESS" not in cfg.entities:
        return [*cfg.entities, "STREET_ADDRESS"]
    return list(cfg.entities)


def _local_identifier_candidates(text: str, cfg: LocalPresidioConfig, *, is_remote: bool) -> Iterator[DetectedEntity]:
    for kind, pattern in (("US_BANK_NUMBER", _LABELED_US_BANK), ("US_DRIVER_LICENSE", _LABELED_US_LICENSE)):
        if kind in cfg.entities:
            for match in pattern.finditer(text):
                yield DetectedEntity(*match.span(1), kind, 0.9)
    if not is_remote:
        return
    if cfg.detect_de_id:
        for kind, pattern in (("DE_TAX_ID", _LABELED_DE_TAX), ("DE_SV_NUMBER", _LABELED_DE_SV)):
            if kind in cfg.entities:
                for match in pattern.finditer(text):
                    yield DetectedEntity(*match.span(1), kind, 1.0)
    if "IBAN_CODE" in cfg.entities:
        for match in _STRUCTURED_IBAN.finditer(text):
            if _valid_fallback_structured_value("IBAN_CODE", match[0]):
                yield DetectedEntity(*match.span(), "IBAN_CODE", 0.85)
        if cfg.detect_de_id:
            for match in re.finditer(DE_IBAN_PATTERN.regex, text, re.I):
                if _IBAN_LABEL.search(text[max(0, match.start() - 64) : match.start()]):
                    yield DetectedEntity(*match.span(), "IBAN_CODE", DE_IBAN_PATTERN.score)


_ZH_COMPANY_SUFFIX: Final = r"(?:有限责任公司|有限公司|股份公司)"
_ZH_EMPLOYER: Final = (
    rf"[\u4e00-\u9fff]{{2,32}}?(?:{_ZH_COMPANY_SUFFIX}|医院|购物中心|学校|小学|中学|大学|街道办事处|人民政府)"
)
_ZH_EMPLOYER_PATTERNS: Final = (
    re.compile(rf"(?:(?:公司名称|单位名称|工作单位|所属公司)[：:]|供职于|任职于|就职于)[ \t]*({_ZH_EMPLOYER})"),
    re.compile(rf"我在({_ZH_EMPLOYER})(?=工作|任职|上班)"),
    re.compile(rf"请联系([\u4e00-\u9fff]{{2,32}}?{_ZH_COMPANY_SUFFIX})"),
)


def _supplement_contacts(
    text: str, rows: Sequence[DetectedEntity], cfg: LocalPresidioConfig
) -> Iterator[DetectedEntity]:
    if "PERSON" in cfg.entities:
        yield from supplemental_chinese_names(text, rows)
    if "ORGANIZATION" not in cfg.entities:
        return
    organizations: Final = {r.start: r.end for r in rows if r.entity_type == "ORGANIZATION"}
    people: Final = frozenset(r.start for r in rows if r.entity_type == "PERSON")
    boundaries: Final = frozenset(organizations.values())
    for pattern in _ZH_EMPLOYER_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span(1)
            if organizations.get(start, 0) >= end or not people.isdisjoint(range(start, end)):
                continue
            if any(organizations.get(i, 0) > end for i in range(start + 1, end)):
                continue
            if any(i in boundaries and text[i] in "和与及" and i + 1 in organizations for i in range(start, end)):
                continue
            yield DetectedEntity(start, end, "ORGANIZATION", 0.95, context_validated=True)


def _phone_candidates(text: str, *, is_remote: bool) -> Iterator[DetectedEntity]:
    for match in _LABELED_MOBILE_RE.finditer(text):
        yield DetectedEntity(*match.span(1), "PHONE_NUMBER", 1.0)
    if is_remote:
        for match in re.finditer(rf"(?<!\d)(?=[+018]){_CN_CONTACT_MOBILE}", text):
            yield DetectedEntity(*match.span(), "PHONE_NUMBER", PHONE_PATTERN.score)
        for match in _LABELED_PHONE.finditer(text):
            yield DetectedEntity(*match.span(1), "PHONE_NUMBER", PHONE_PATTERN.score)


def _in_reference(text: str, start: int, end: int) -> bool:
    return bool(
        re.match(r"-[A-Za-z0-9_]", text[end : end + 2]) or re.search(r"[A-Za-z0-9_]-$", text[max(0, start - 2) : start])
    )


def _qwen_numbers(text: str, *, phone: bool, identity: bool) -> Iterator[DetectedEntity]:
    if phone:
        for match in _LABELED_MOBILE_RE.finditer(text):
            yield DetectedEntity(*match.span(1), "PHONE_NUMBER", 1.0)
        for match in re.finditer(PHONE_PATTERN.regex, text):
            if not _in_reference(text, *match.span()):
                yield DetectedEntity(*match.span(), "PHONE_NUMBER", PHONE_PATTERN.score)
    for row in formatted_numbers(text, mobile=phone, identity=identity):
        if row.entity_type != "PHONE_NUMBER" or not _in_reference(text, row.start, row.end):
            yield row


def _structured_candidates(
    text: str, cfg: LocalPresidioConfig, *, signals: frozenset[_Signal], is_remote: bool, qwen: bool
) -> Iterator[DetectedEntity]:
    if (cfg.qwen_text_enabled or cfg.text_llm) and "DATE_OF_BIRTH" in cfg.entities:
        yield from labeled_birthdates(text)
    if _Signal.IDENTIFIER in signals:
        yield from _local_identifier_candidates(text, cfg, is_remote=is_remote)
    phone: Final = "PHONE_NUMBER" in cfg.entities
    identity: Final = cfg.detect_cn_id and "CN_ID_CARD" in cfg.entities
    if _Signal.PHONE in signals:
        if qwen:
            yield from _qwen_numbers(text, phone=phone, identity=identity)
        elif phone:
            yield from _phone_candidates(text, is_remote=is_remote)
    if not is_remote:
        return
    check_email: Final = "EMAIL_ADDRESS" in cfg.entities and "@" in text
    if check_email:
        yield from _email_candidates(text, qwen=qwen)
    if _Signal.CN_ID in signals and identity:
        for match in re.finditer(CN_ID_PATTERN.regex, text):
            yield DetectedEntity(*match.span(), "CN_ID_CARD", CN_ID_PATTERN.score)


def _email_candidates(text: str, *, qwen: bool) -> Iterator[DetectedEntity]:
    if qwen or _EMAIL_LAYOUT_RE.search(text) or CJK_CHAR_RE.search(text):
        for match in re.finditer(EMAIL_PATTERN.regex, text):
            yield DetectedEntity(*match.span(), "EMAIL_ADDRESS", EMAIL_PATTERN.score)


def _local_contact_candidates(
    text: str, cfg: LocalPresidioConfig, *, name_lines: bool, is_remote: bool, signals: frozenset[_Signal]
) -> Iterator[DetectedEntity]:
    yield from _structured_candidates(text, cfg, signals=signals, is_remote=is_remote, qwen=False)
    if "PERSON" in cfg.entities:
        if _Signal.CHINESE_NAME in signals:
            yield from find_contextual_chinese_names(text)
        if name_lines and _Signal.NAME_LINE in signals:
            for match in _NAME_LINE.finditer(text):
                yield DetectedEntity(*match.span(1), "PERSON", 0.85)


def _local_safeguards(text: str, cfg: LocalPresidioConfig) -> Iterator[DetectedEntity]:
    yield from find_labeled_us_ssn(text, cfg.entities)
    for match in _WECHAT_ID_RE.finditer(text):
        yield DetectedEntity(*match.span(1), "WECHAT_ID", 1.0)


@contextmanager
def _analysis_errors(detector: str) -> Generator[None, None, None]:
    try:
        yield
    except DetectorExecutionError:
        raise
    except (httpx.TimeoutException, LiteLLMTimeout) as exc:
        raise DetectorExecutionError(str(exc), code="detector_timeout", detector=detector) from exc
    except (RuntimeError, ValueError, TypeError, OSError, httpx.HTTPError, ValidationError) as exc:
        raise DetectorExecutionError(str(exc), code="detector_unavailable", detector=detector) from exc


def _analyze_pass(
    engine: AnalyzerProtocol | TextLLMAdapter,
    text: str,
    language: str,
    entities: list[str],  # mutable-ok: AnalyzerProtocol signature requires list[str]
    analysis: OnnxAnalysis | None,
    fallback: Sequence[int],
) -> Sequence[RecognizerResultProtocol]:
    with _analysis_errors("presidio"):
        if isinstance(engine, TextLLMAdapter):
            return engine.analyze(text, entities, analysis)
        if type(engine) is RegexFallbackAnalyzer:
            return engine.analyze_candidates(text, 0.35, entities, fallback)
        if isinstance(engine, RemotePresidioOnnxAnalyzer):
            return engine.analyze(
                text=text, language=language, score_threshold=0.35, entities=entities, analysis=analysis
            )
        return engine.analyze(text=text, language=language, score_threshold=0.35, entities=entities)


class PiiDetector:
    def __init__(
        self,
        config: LocalPresidioConfig,
        *,
        analyzer: AnalyzerProtocol | None = None,
        gender_detector: GenderDetectorProtocol | None = None,
    ) -> None:
        self._config: Final = config
        self._injected_analyzer: Final = analyzer
        self._lazy_analyzer: AnalyzerProtocol | None = None
        self._analyzer_lock: Final = threading.Lock()
        self._gender_detector: Final = gender_detector
        self._public_persons: Final = load_public_persons(config.public_persons_path)
        self._cache: Final[OrderedDict[str, tuple[str, tuple[SpanTuple, ...]]]] = (  # mutable-ok: bounded LRU cache
            OrderedDict()
        )
        self._cache_lock: Final = threading.Lock()

    @property
    def config(self) -> LocalPresidioConfig:
        return self._config

    def _create_default_analyzer(self) -> AnalyzerProtocol:
        if self._config.remote_analyzer_url:
            fallback_engine: Final[AnalyzerProtocol | None] = (
                _LazyLocalFallbackAnalyzer(self._config.analyzer_config_path)
                if self._config.remote_analyzer_fallback_to_local
                else None
            )
            return RemotePresidioOnnxAnalyzer(
                base_url=self._config.remote_analyzer_url,
                api_key=self._config.remote_analyzer_api_key,
                timeout_seconds=self._config.remote_analyzer_timeout_seconds,
                deadline_seconds=self._config.remote_analyzer_deadline_seconds,
                concurrency=self._config.remote_analyzer_concurrency,
                max_chunk_chars=self._config.remote_analyzer_chunk_chars,
                max_retries=self._config.remote_analyzer_max_retries,
                allow_fallback=self._config.remote_analyzer_fallback_to_local,
                mixed_script_analysis=self._config.mixed_script_analysis,
                fallback=fallback_engine,
            )
        return _build_local_analyzer(self._config.analyzer_config_path)

    def _get_analyzer(self) -> AnalyzerProtocol:
        if self._injected_analyzer is not None:
            return self._injected_analyzer
        if self._lazy_analyzer is not None:
            return self._lazy_analyzer
        with self._analyzer_lock:
            if self._lazy_analyzer is not None:
                return self._lazy_analyzer
            resolved: Final = self._create_default_analyzer()
            self._lazy_analyzer = resolved
            return resolved

    def _resolve_unvalidated_person_bounds(
        self,
        res: DetectedEntity,
        text: str,
        *,
        german_person: bool,
        excluded_words: AbstractSet[str],
    ) -> tuple[int, int] | None:
        if res.lexicon_validated:
            return res.start, res.end
        if res.context_validated:
            return extend_cjk_name_left(text, res.start, res.end)
        cleaned: Final = clean_latin_person_span(text, res.start, res.end, excluded_words, self._gender_detector)
        if cleaned is not None:
            return extend_cjk_name_left(text, cleaned[0], cleaned[1])
        if has_german_person_label(text, res.start) or (
            german_person and is_german_name_span(text, res.start, res.end)
        ):
            return res.start, res.end
        return None

    def _filter_person(
        self,
        res: DetectedEntity,
        text: str,
        *,
        german_document: bool,
        german_person: bool,
        excluded_words: AbstractSet[str],
        remote: DetectedEntity | None,
    ) -> DetectedEntity | None:
        if res.start >= res.end or (german_document and not self._config.detect_de_person):
            return None
        zh_excluded: Final = BASE_ZH_PERSON_EXCLUDED_WORDS | self._config.extra_zh_person_excluded_words
        if remote and remote.context_validated and has_explicit_chinese_name_context(text, res.start, res.end):
            return None if text[res.start : res.end] in zh_excluded else remote
        initial_bounds: Final = self._resolve_unvalidated_person_bounds(
            res, text, german_person=german_person, excluded_words=excluded_words
        )
        if initial_bounds is None:
            return None
        ext_start, ext_end = extend_latin_name_right(text, initial_bounds[0], initial_bounds[1], excluded_words)
        has_cjk: Final = bool(CJK_CHAR_RE.search(text[ext_start:ext_end]))
        final_bounds: Final = (
            german_person_span(text, ext_start, ext_end, excluded_words, self._gender_detector)
            if german_person and not has_cjk and not res.context_validated
            else (ext_start, ext_end)
        )
        if final_bounds is None:
            return None
        p_start, p_end = final_bounds
        cjk_span: Final = text[p_start:p_end].strip()
        if re.search(r"[\u4e00-\u9fff]", cjk_span) and not (
            (res.context_validated and is_plausible_chinese_name(cjk_span))
            or has_chinese_person_evidence(text, p_start, p_end)
        ):
            return None
        if looks_like_place(text, p_start, p_end):
            return None
        if text[p_start:p_end].strip() in zh_excluded:
            return None
        return DetectedEntity(
            p_start,
            p_end,
            res.entity_type,
            res.score,
            lexicon_validated=res.lexicon_validated,
            context_validated=res.context_validated,
        )

    def _filter_organization(
        self,
        res: DetectedEntity,
        text: str,
        *,
        german_document: bool,
    ) -> DetectedEntity | None:
        degree: Final = _RESUME_DEGREE_LINE_RE.search(text, res.start, res.end + 12)
        institution: Final = text[res.start : degree.start()].rstrip() if degree and degree.start() < res.end else ""
        deg_end: Final = (
            res.start + len(institution)
            if degree and degree.start() < res.end and ORG_EDUCATION_RE.search(institution)
            else res.end
        )
        raw: Final = text[res.start : deg_end]
        date_match: Final = _ORG_RESUME_DATE_RE.search(text[res.start : deg_end + 12])
        if date_match and date_match.start() < len(raw):
            name: Final = raw[: date_match.start()].rstrip(" \t,-–—")
            if not (ORG_EDUCATION_RE.search(name) or ORG_LEGAL_SUFFIX_RE.search(name)):
                return None
        else:
            without_month: Final = _TRAILING_RESUME_MONTH_RE.sub(
                "", HORIZONTAL_WHITESPACE_RE.sub(" ", raw.strip().lower())
            )
            if without_month in NER_NON_ENTITY_LABELS:
                return None
        final_end: Final = (
            res.start + len(raw[: date_match.start()].rstrip(" \t,-–—"))
            if date_match and date_match.start() < len(raw)
            else deg_end
        )
        matched_text: Final = text[res.start : final_end].strip().lower()
        if re.fullmatch(r"[\u4e00-\u9fff]{2,12}(?:省|市|区|县|镇|乡|街道)", matched_text):
            return None
        if " " not in matched_text and re.match(
            r"[ \t]+is[ \t]+an?[ \t]+(?:amino acid|chemical element)\b",
            text[final_end:],
            re.IGNORECASE,
        ):
            return None
        admin_match: Final = re.fullmatch(r"(?:the )?(.+) administration", matched_text)
        if admin_match and normalize_name(admin_match[1]) in self._public_persons:
            return None
        if german_document and not ORG_DESIGNATOR_RE.search(matched_text):
            return None
        return DetectedEntity(res.start, final_end, res.entity_type, res.score)

    def _narrow_address_or_birthdate(
        self,
        res: DetectedEntity,
        text: str,
        *,
        german_document: bool,
        remote_address: bool,
    ) -> DetectedEntity | None:
        if res.entity_type == "STREET_ADDRESS":
            if remote_address and CJK_CHAR_RE.search(text, res.start, res.end):
                if is_non_address_word(text, res.start, res.end, self._config.extra_zh_address_excluded_words):
                    return None
                return res
            addr_start, addr_end = trim_address_span(
                text, res.start, res.end, self._config.extra_zh_address_excluded_words
            )
            if addr_start >= addr_end:
                return None
            if german_document:
                addr_text: Final = text[addr_start:addr_end].strip()
                if not re.search(r"[A-Za-zÄÖÜäöüß]{3,}", addr_text):
                    return None
                if re.fullmatch(
                    r"(?i:(?:str|str\.|strasse|straße|weg|platz|allee|gasse|damm|ring)\.?[ \t]*\d{1,4}[a-z]?)",
                    addr_text,
                ):
                    return None
            return DetectedEntity(addr_start, addr_end, "STREET_ADDRESS", res.score)
        if res.entity_type == "DE_BIRTHDATE":
            date_match: Final = re.search(r"\d{2}\.\d{2}\.\d{4}", text[res.start : res.end])
            if date_match:
                b_start: Final = res.start + date_match.start()
                return DetectedEntity(b_start, b_start + len(date_match.group()), "DE_BIRTHDATE", res.score)
        return res

    def _filter_entity(
        self,
        res: DetectedEntity,
        text: str,
        *,
        german_document: bool,
        german_person: bool,
        excluded_words: AbstractSet[str],
        remote: DetectedEntity | None,
        managed: bool,
    ) -> DetectedEntity | None:
        cfg: Final = self._config
        if res.entity_type == "CN_ID_CARD" and not cfg.detect_cn_id:
            return None
        if res.entity_type in {"DE_TAX_ID", "DE_SV_NUMBER", "DE_BIRTHDATE"} and not cfg.detect_de_id:
            return None
        if (
            res.entity_type == "IBAN_CODE"
            and not cfg.detect_de_id
            and re.sub(r"\s+", "", text[res.start : res.end]).upper().startswith("DE")
        ):
            return None

        after_person: Final = (
            self._filter_person(
                res,
                text,
                german_document=german_document,
                german_person=german_person,
                excluded_words=excluded_words,
                remote=remote,
            )
            if res.entity_type == "PERSON"
            else res
        )
        if after_person is None:
            return None

        narrowed: Final = self._narrow_address_or_birthdate(
            after_person, text, german_document=german_document, remote_address=managed and remote is not None
        )
        if narrowed is None:
            return None

        if narrowed.entity_type == "PHONE_NUMBER":
            if _is_inside_us_ssn_shape(text, narrowed.start, narrowed.end):
                return None
            line_start: Final = text.rfind("\n", 0, narrowed.start) + 1
            if re.search(r"[A-Z]{2}\d{2}[ \t][A-Z0-9]{4}", text[line_start : narrowed.start]):
                return None

        if (
            german_document
            and narrowed.entity_type in _US_ONLY_ENTITIES
            and not has_explicit_us_entity_context(text, narrowed.start, narrowed.entity_type, narrowed.end)
        ):
            return None

        pre_org_lower: Final = text[narrowed.start : narrowed.end].strip().lower()
        if narrowed.entity_type in {"PERSON", "ORGANIZATION"}:
            normalized_label: Final = HORIZONTAL_WHITESPACE_RE.sub(" ", pre_org_lower)
            if (
                is_non_entity_label(text, narrowed.start, narrowed.end, normalized_label)
                or "@" in pre_org_lower
                or not any(ch.isalpha() for ch in pre_org_lower)
            ):
                return None

        final_cand: Final = (
            self._filter_organization(narrowed, text, german_document=german_document)
            if narrowed.entity_type == "ORGANIZATION"
            else narrowed
        )
        if final_cand is None:
            return None

        matched_lower: Final = text[final_cand.start : final_cand.end].strip().lower()
        if matched_lower in excluded_words or final_cand.entity_type in IGNORED_ENTITY_TYPES:
            return None
        if (
            final_cand.entity_type == "PERSON"
            and matched_lower
            and normalize_name(matched_lower) in self._public_persons
        ):
            return None
        return final_cand

    def detect_pii_spans(
        self, text: str, *, analysis: OnnxAnalysis | None = None, use_local_cache: bool = True
    ) -> tuple[str, tuple[SpanTuple, ...], bool]:
        if analysis is not None or not use_local_cache or text_route(text):
            language, detected = self._detect(text, analysis)
            return language, detected, analysis is not None and analysis.cached is not None
        cfg: Final = self._config
        cache_key: Final = hashlib.sha1(
            (cfg.fingerprint() + "\x00" + text).encode("utf-8", "surrogatepass")
        ).hexdigest()
        with self._cache_lock:
            cached: Final = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached[0], cached[1], True

        lang, spans = self._detect(text, None)
        with self._cache_lock:
            self._cache[cache_key] = (lang, spans)
            while len(self._cache) > max(cfg.analysis_cache_size, 1):
                self._cache.popitem(last=False)
        return lang, spans, False

    def analyze_packed_fields(
        self, text: str, history: AnalysisCache | None, *, excluded: tuple[tuple[int, int], ...] = ()
    ) -> tuple[DetectedEntity, ...] | None:
        engine: Final = self._get_analyzer()
        if not isinstance(engine, RemotePresidioOnnxAnalyzer):
            return None
        analysis: Final = OnnxAnalysis(chunks=history, excluded=excluded)
        engine.analyze(
            text=text,
            language="auto",
            score_threshold=0.35,
            entities=_analyzer_entities(self._config, is_remote=True),
            analysis=analysis,
            packed=True,
        )
        return analysis.completed

    def detect_managed_spans(self, text: str, analysis: OnnxAnalysis | None = None) -> tuple[SpanTuple, ...]:
        _, spans = self._detect(text, analysis, managed=True)
        return spans

    def _qwen_entity_allowed(self, text: str, row: DetectedEntity, german: bool, excluded: AbstractSet[str]) -> bool:
        cfg: Final = self._config
        kind: Final = row.entity_type
        value: Final = text[row.start : row.end].strip()
        if kind == "PERSON":
            return (
                (not german or cfg.detect_de_person)
                and value not in BASE_ZH_PERSON_EXCLUDED_WORDS
                and value not in cfg.extra_zh_person_excluded_words
                and value.lower() not in excluded
                and normalize_name(value) not in self._public_persons
            )
        if kind == "STREET_ADDRESS":
            return (
                cfg.detect_address
                and value not in cfg.extra_zh_address_excluded_words
                and value.lower() not in excluded
            )
        if kind == "ORGANIZATION":
            return value.lower() not in excluded
        return (
            self._filter_entity(
                row,
                text,
                german_document=german,
                german_person=False,
                excluded_words=excluded,
                remote=None,
                managed=False,
            )
            is not None
        )

    def _detect_qwen(
        self, text: str, engine: TextLLMAdapter, analysis: OnnxAnalysis | None
    ) -> tuple[str, tuple[SpanTuple, ...]]:
        cfg: Final = self._config
        language, german, _, credentials, signal_ids, _ = _scanner().scan(text, None, False)
        signals: Final = frozenset(_SIGNALS[i] for i in signal_ids)
        secrets: Final = _execution_secrets(text, credentials)
        with _analysis_errors("qwen_text"):
            rows: Final = engine.analyze(text, _analyzer_entities(cfg, is_remote=True), analysis, credentials=secrets)
        excluded: Final = BASE_EXCLUDED_WORDS | cfg.extra_excluded_words
        candidates: Final = chain(
            rows,
            _structured_candidates(text, cfg, signals=signals, is_remote=True, qwen=True),
            _local_safeguards(text, cfg),
            secrets,
        )
        allowed: Final = tuple(row for row in candidates if self._qwen_entity_allowed(text, row, german, excluded))
        return "de" if german and language == "en" else language, normalize_spans(text, allowed)

    def _detect(
        self, text: str, analysis: OnnxAnalysis | None, *, managed: bool = False
    ) -> tuple[str, tuple[SpanTuple, ...]]:
        cfg: Final = self._config
        engine: Final = text_route(text) or self._get_analyzer()
        inference: Final = analysis is None or analysis.cached is None
        if inference and isinstance(engine, TextLLMAdapter) and isinstance(engine.endpoint, AttachmentVision):
            return self._detect_qwen(text, engine, analysis)
        detected_lang, german_doc, addresses, credentials, signal_ids, fallback = _scanner().scan(
            text, address_index() if cfg.detect_address else None, type(engine) is RegexFallbackAnalyzer
        )
        signals: Final = frozenset(_SIGNALS[i] for i in signal_ids)
        lang: Final = "de" if german_doc and detected_lang == "en" else detected_lang
        german_person: Final = german_doc and cfg.detect_de_person
        primary_lang: Final = analyzer_language(lang)
        run_en_second: Final = (
            cfg.mixed_script_analysis and primary_lang == "zh" and bool(LATIN_NAMEISH_RE.search(text))
        )
        is_remote_engine: Final = isinstance(engine, (RemotePresidioOnnxAnalyzer, TextLLMAdapter))
        analyzer_langs: Final = (
            ("auto",) if is_remote_engine else ((primary_lang, "en") if run_en_second else (primary_lang,))
        )
        collected: Final[list[RecognizerResultProtocol]] = []  # mutable-ok: accumulates analyzer passes
        onnx: Final = (analysis or OnnxAnalysis()) if is_remote_engine else None
        collected.extend(
            _local_contact_candidates(text, cfg, name_lines=managed, is_remote=is_remote_engine, signals=signals)
        )
        entities_arg: Final = _analyzer_entities(cfg, is_remote=is_remote_engine)
        for index, a_lang in enumerate(analyzer_langs):
            part = _analyze_pass(engine, text, a_lang, entities_arg, onnx, fallback)
            if index:
                collected.extend(r for r in part if not CJK_CHAR_RE.search(text[r.start : r.end]))
            else:
                collected.extend(part)

        if onnx and managed and CJK_CHAR_RE.search(text):
            rows: Final = onnx.cached if onnx.cached is not None else onnx.completed
            if rows is not None:
                onnx.supplements = tuple(_supplement_contacts(text, rows, cfg)) if _Signal.SUPPLEMENT in signals else ()
                collected.extend(onnx.supplements)
        restored_names: Final = (r for r in (onnx.supplements if onnx else ()) if r.entity_type == "PERSON")
        completed_names: Final = frozenset(chain.from_iterable(range(r.start, r.end) for r in restored_names))
        excluded_words: Final = BASE_EXCLUDED_WORDS | cfg.extra_excluded_words
        deduped: Final = _dedupe_entities(fix_misclassified_entities(collected, text, self._gender_detector))
        allow_zh: Final = cfg.mixed_script_analysis and primary_lang == "zh"
        contextual: Final = (
            find_contextual_single_latin_names(
                text,
                allow_zh=allow_zh,
                allow_de=german_person,
                excluded_words=excluded_words,
                detector=self._gender_detector,
            )
            if (
                _Signal.LATIN_NAME in signals
                or (allow_zh and _Signal.ZH_LATIN_NAME in signals)
                or (german_person and _Signal.DE_LATIN_NAME in signals)
            )
            else ()
        )
        with_de_names: Final = (
            (*deduped, *contextual, *find_de_names(text, enabled=cfg.detect_de_person))
            if german_person
            else (
                tuple(r for r in (*deduped, *contextual) if r.entity_type not in _DE_DOCUMENT_ENTITIES)
                if not german_doc
                else (*deduped, *contextual)
            )
        )

        adjusted_persons: Final = (
            tuple(
                DetectedEntity(
                    *german_person_bounds(text, r.start, r.end),
                    r.entity_type,
                    r.score,
                    lexicon_validated=r.lexicon_validated,
                    context_validated=r.context_validated,
                )
                if r.entity_type == "PERSON"
                else r
                for r in with_de_names
            )
            if german_doc
            else with_de_names
        )
        person_ranges: Final = tuple(
            (r.start, r.end) for r in adjusted_persons if r.entity_type == "PERSON" and r.start < r.end
        )
        combined: Final = (
            *adjusted_persons,
            *iter_address_matches(text, addresses),
            *_local_safeguards(text, cfg),
            *_execution_secrets(text, credentials),
        )

        remote: Final[Mapping[tuple[int, int, str], DetectedEntity]] = onnx.preferred_spans if onnx else {}
        trimmed_addresses: Final[list[DetectedEntity]] = []  # mutable-ok: trims address overlap with preceding person
        for res in combined:
            if res.entity_type != "STREET_ADDRESS" or (managed and (res.start, res.end, res.entity_type) in remote):
                trimmed_addresses.append(res)
                continue
            new_start = res.start
            for ps, pe in person_ranges:
                if ps <= new_start < pe:
                    new_start = pe
                    break
            trimmed_addresses.append(DetectedEntity(new_start, res.end, res.entity_type, res.score))

        filtered: Final[list[DetectedEntity]] = []  # mutable-ok: accumulates validated entities
        for res in trimmed_addresses:
            if res.entity_type == "PERSON" and res.end - res.start == 1 and res.start in completed_names:
                continue
            kept = self._filter_entity(
                res,
                text,
                german_document=german_doc,
                german_person=german_person,
                excluded_words=excluded_words,
                remote=remote.get((res.start, res.end, res.entity_type)),
                managed=managed,
            )
            if kept is not None:
                filtered.append(kept)

        ctx_people: Final = {
            res.start: res.end for res in filtered if res.entity_type == "PERSON" and res.context_validated
        }
        after_ctx: Final = (
            [res for res in filtered if res.entity_type != "ORGANIZATION" or ctx_people.get(res.start, -1) < res.end]
            if ctx_people
            else filtered
        )

        resume_names: Final = (
            tuple(
                DetectedEntity(*match.span("name"), "PERSON", 0.95)
                for match in _RESUME_NAME_HEADER_RE.finditer(text)
                if match.group("name").split()[0].title() in COMMON_PINYIN_SURNAMES
                and _RESUME_CONTACT_RE.search(text, match.end("name"), match.end("name") + 160)
            )
            if "PERSON" in cfg.entities and (not german_doc or cfg.detect_de_person)
            else ()
        )
        name_ranges: Final = tuple((n.start, n.end) for n in resume_names)
        final_entities: Final[Sequence[DetectedEntity]] = (
            (
                *resume_names,
                *(
                    res
                    for res in after_ctx
                    if res.entity_type not in {"PERSON", "ORGANIZATION"}
                    or not overlaps_ranges(res.start, res.end, name_ranges)
                ),
            )
            if resume_names
            else after_ctx
        )

        return lang, normalize_spans(text, final_entities)
