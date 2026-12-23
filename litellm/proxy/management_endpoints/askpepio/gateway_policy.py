"""Enterprise policy applied to extracted content and structured chat fields."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from itertools import islice
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
    DetectorExecutionError,
    LocalPresidioConfig,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import AnalysisCache, OnnxAnalysis
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.dual_check import enforce_local_only_boundaries
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.lexicons import BASE_ZH_PERSON_EXCLUDED_WORDS
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import DetectedEntity, ReplacementEdit
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import with_gmail_alias_context
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
    CN_ID_PATTERN,
    PiiDetector,
    detect_language,
    is_non_entity_label,
    iter_execution_secret_candidates,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.surrogates import ConversationAnonymizer
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.tiered_policy import evaluate_policy_intersection
from litellm.proxy.guardrails.keyword_match import SearchText, literal_matches

from .gateway_analysis import ManagedSession, ScanContext, dialogue_analyses, static_lines, tool_analyses

Identifier: TypeAlias = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[\w.:-]+$")]
Action: TypeAlias = Literal["replace", "mask", "block", "off"]
ClientCategory: TypeAlias = Literal[
    "EMAIL", "PHONE", "ID", "CARD", "IP", "SECRET", "ACCOUNT", "PUBLIC_KEY", "PRIVATE_KEY"
]
Category: TypeAlias = Literal[
    "EMAIL", "PHONE", "PERSON", "ID", "CARD", "ADDRESS", "IP", "SECRET", "ACCOUNT", "PUBLIC_KEY", "PRIVATE_KEY", "TERM"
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
_ENTITIES: Final[Mapping[Category, str]] = MappingProxyType(
    {
        "EMAIL": "EMAIL_ADDRESS",
        "PHONE": "PHONE_NUMBER",
        "PERSON": "PERSON",
        "ID": "CN_ID_CARD",
        "CARD": "CREDIT_CARD",
        "ADDRESS": "STREET_ADDRESS",
        "IP": "IP_ADDRESS",
        "TERM": "ENTERPRISE_TERM",
    }
)
_CATEGORIES: Final[Mapping[str, Category]] = MappingProxyType({kind: cat for cat, kind in _ENTITIES.items()})
_OCTET: Final = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_EMPTY_FIELD: Final = re.compile(r"(?:未|待|暂未|请(?:在.{1,12})?)(?:填写|提供|设置|录入|补充)")
_CONTACT_ROLE: Final = re.compile(r"(?:我|他|她|您|你)(?:一下|本人)|负责人|技术支持|客户服务|客服|管理员|工作人员")
_NEXT_FIELD: Final = r"[ \t](?:手机(?:号码?)?|电话|联系电话|收件人|联系人|姓名|邮箱|邮编|地址)[ \t]*[：:]"
_DESKTOP_FILE: Final = re.compile(r'(<file name="[^"\r\n]*"(?: mime="[^"\r\n]*")?>)(.*?)(?=</file>|\Z)', re.DOTALL)
_MAX_FILE_BLOCKS: Final = 512
_PATTERNS: Final[Mapping[Category, re.Pattern[str]]] = MappingProxyType(
    {
        "EMAIL": re.compile(
            r"(?:[\u4e00-\u9fff]{0,40}(?:给|是|为|将|把|发到|发往|联系|邮箱(?:地址)?|收件人|记下|记住|抄送|密送)"
            r"(?=[a-zA-Z0-9]))?"
            r"(?P<email>[\w.%+-]{1,64}@[\w.-]{1,253}\.[a-zA-Z]{2,})"
        ),
        "PHONE": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        "PERSON": re.compile(
            r"(?:(?:姓名|联系人|收件人|负责人)[ \t]*[：:是为]|联系)[ \t]*"
            r"(?P<name>[\u4e00-\u9fff]{2,4}?)(?=先生|女士|老师|经理|确认|核实|处理|跟进|[，,。；;！？!?\s]|$)"
        ),
        "ID": re.compile(CN_ID_PATTERN.regex),
        "CARD": re.compile(r"(?<!\d)(?:\d{4}[ -]){3}\d{4}(?!\d)|(?<!\d)\d{16,19}(?![\dXx])"),
        "ADDRESS": re.compile(rf"地址[ \t]*[：:][ \t]*(?P<address>(?:(?!{_NEXT_FIELD})[^\r\n，,；;。]){{3,100}})"),
        "IP": re.compile(
            rf"(?<![\d.])(?:10\.{_OCTET}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.{_OCTET}){{2}}(?!\d|\.\d)"
        ),
        "SECRET": re.compile(r"(?:api[_ -]?key|password|密码)[ \t]*[:：=][ \t]*[^\s,，;；。'\"“]+", re.I),
    }
)


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)


class Revision(Contract):
    operation_id: Identifier
    expected_version: int = Field(ge=0)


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
            for category in (*_PATTERNS, *_CREDENTIALS.values())
        ) or any(self.keyword_action(keyword, enabled) != "off" for keyword in self.keywords)

    def mode(self, category: Category) -> Action:
        if category not in _MASK_ONLY:
            return self.rules.get(category, "replace")
        action: Final = self.rules.get(category, "block")
        return "mask" if action == "replace" else action


class ModelRule(Contract):
    model: str = Field(min_length=1, max_length=256, pattern=r"^\S+$")
    name: str = Field(min_length=1, max_length=180)
    enabled: bool = True
    members: tuple[Identifier, ...] | None = None
    provider_id: Identifier | None = None
    code: str | None = Field(default=None, min_length=1, max_length=180, pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._:/-]*$")
    daily_limit: int = Field(default=0, ge=0, le=999999999)

    def allows(self, member: str) -> bool:
        return self.enabled and (self.members is None or member in self.members)


class Catalog(Contract):
    default: str
    models: tuple[ModelRule, ...] = Field(min_length=1, max_length=500)
    member_providers: Mapping[Identifier, tuple[Identifier, ...]] = Field(
        default_factory=dict[Identifier, tuple[Identifier, ...]], max_length=5000
    )

    def permits_providers(self, member: str, providers: tuple[str, ...]) -> bool:
        allowed: Final = self.member_providers.get(member)
        return allowed is None or (bool(providers) and set(allowed).issuperset(providers))

    @model_validator(mode="after")
    def valid(self) -> Self:
        if len({m.model for m in self.models}) != len(self.models) or not any(
            m.model == self.default and m.enabled for m in self.models
        ):
            raise ValueError("Expected unique models and one enabled default")
        if any(bool(m.provider_id) != bool(m.code) for m in self.models):
            raise ValueError("Provider and code must be supplied together")
        bindings: Final = tuple((m.provider_id, m.code) for m in self.models if m.provider_id)
        if len(set(bindings)) != len(bindings):
            raise ValueError("Duplicate provider model")
        if any(m.members == () for m in self.models):
            raise ValueError("Select at least one member")
        return self


class Budget(Contract):
    scope: Literal["organization", "member", "model"]
    target: str | None = Field(default=None, min_length=1, max_length=256)
    period: Literal["daily", "monthly"]
    amount_micros: int = Field(ge=10000, le=100000000000000, multiple_of=10000)
    threshold: int = Field(default=80, ge=1, le=100)
    mode: Literal["warn", "block"]

    @model_validator(mode="after")
    def valid(self) -> Self:
        if (self.target is None) != (self.scope == "organization"):
            raise ValueError("Invalid budget target")
        return self

    def applies(self, member: str, model: str) -> bool:
        return self.scope == "organization" or self.target == (member if self.scope == "member" else model)


class Budgets(Contract):
    rules: tuple[Budget, ...] = Field(max_length=1000)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({(r.scope, r.target, r.period) for r in self.rules}) != len(self.rules):
            raise ValueError("Duplicate budget")
        return self


class Rate(Contract):
    version: Identifier
    provider: str = Field(min_length=1, max_length=180)
    input_price: Decimal = Field(ge=0, le=1000000, decimal_places=6)
    output_price: Decimal = Field(ge=0, le=1000000, decimal_places=6)
    input_limit: int | None = Field(gt=0)
    output_limit: int | None = Field(gt=0)

    def price(self, prompt: int, completion: int) -> int:
        return int(
            (prompt * self.input_price + completion * self.output_price).to_integral_value(rounding=ROUND_HALF_UP)
        )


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


@dataclass(frozen=True, slots=True)
class Protection:
    texts: tuple[str, ...]
    hits: tuple[Hit, ...]
    restore: Mapping[str, str]
    blocked: bool
    edits: tuple[tuple[ReplacementEdit, ...], ...] = field(default=(), repr=False)


@lru_cache(maxsize=1)
def _default_detector() -> PiiDetector:
    return PiiDetector(LocalPresidioConfig.from_env())


def gateway_detector() -> PiiDetector:
    callbacks: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(LocalPresidioGuardrail)
    active: Final = tuple(c for c in callbacks if isinstance(c, LocalPresidioGuardrail) and c.default_on)
    if len(active) > 1:
        raise HTTPException(503, "ambiguous_privacy_detector")
    return active[0].managed_detector if active else _default_detector()


def _bounds(cat: Category, m: re.Match[str]) -> tuple[int, int] | None:
    if cat == "CARD" and _PATTERNS["ID"].fullmatch(m[0]):
        return None
    if cat == "EMAIL":
        return m.span("email")
    if cat == "PERSON":
        name: Final = m["name"]
        start, end = m.span("name")
        if name in BASE_ZH_PERSON_EXCLUDED_WORDS or is_non_entity_label(m.string, start, end, name):
            return None
        if _EMPTY_FIELD.fullmatch(name) or name.endswith(("部门", "团队", "公司")):
            return None
        if _CONTACT_ROLE.fullmatch(name):
            return None
        return start, end
    if cat == "ADDRESS":
        value: Final = m["address"].rstrip()
        if not value or _EMPTY_FIELD.fullmatch(value):
            return None
        return m.start("address"), m.start("address") + len(value)
    return m.span()


@dataclass(frozen=True, slots=True)
class _Term:
    rule: str
    key: str
    action: Action
    exact: bool


def _terms(policy: Privacy, enabled: bool) -> tuple[_Term, ...]:
    return tuple(
        _Term(
            k.rule_id, k.term if k.match == "exact" else SearchText.from_text(k.term).text, action, k.match == "exact"
        )
        for k in policy.keywords
        if (action := policy.keyword_action(k, enabled)) != "off"
    )


def _matches(
    text: str, policy: Privacy, enabled: bool, terms: tuple[_Term, ...], credentials: tuple[DetectedEntity, ...]
) -> tuple[Match, ...]:
    def candidates() -> Iterator[Match]:
        for rule in policy.identifiers:
            if rule.enabled:
                for start, end in rule.matches(text):
                    yield Match(start, end, "TERM", rule.rule_id, "block")
        for cat, pattern in _PATTERNS.items():
            action = policy.mode(cat)
            if action == "off" or not (enabled or action == "block"):
                continue
            if cat == "EMAIL" and "@" not in text:
                continue
            for m in pattern.finditer(text):
                if bounds := _bounds(cat, m):
                    yield Match(*bounds, cat, cat, action)
        for item in credentials:
            category = _CREDENTIALS.get(item.entity_type, "SECRET")
            mode = policy.mode(category)
            if mode == "block" or (enabled and mode != "off"):
                yield Match(item.start, item.end, category, category, mode)
        search: Final = SearchText.from_text(text) if any(not term.exact for term in terms) else None
        for term in terms:
            positions = search.matches_key(term.key) if search and not term.exact else literal_matches(text, term.key)
            for start, end in positions:
                yield Match(start, end, "TERM", term.rule, term.action)

    return tuple(dict.fromkeys(candidates()))


def _merge(matches: tuple[Match, ...]) -> tuple[Match, ...]:
    result: Final[list[Match]] = []  # mutable-ok: coalesce sorted overlaps in place
    for item in sorted(matches, key=lambda m: (m.start, -m.end, m.category not in _MASK_ONLY)):
        if result and result[-1].end > item.start:
            prev = result[-1]
            if (
                (prev.category, item.category) == ("EMAIL", "PERSON")
                and item.end <= prev.end
                and prev.action == item.action == "replace"
            ):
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

    def mapped() -> Iterator[Match]:
        for start, end, kind, _ in spans:
            category = _CATEGORIES.get(kind)
            if category is None or category == "TERM":
                continue
            if category == "EMAIL" and (email := _PATTERNS["EMAIL"].fullmatch(text, start, end)):
                yield Match(*email.span("email"), category, category, "replace")
                continue
            raw = text[start:end]
            if category == "IP" and not _PATTERNS["IP"].fullmatch(raw):
                continue
            if category in {"ID", "CARD"} and _PATTERNS["ID"].fullmatch(raw):
                yield Match(start, end, "ID", "ID", "replace")
            else:
                yield Match(start, end, category, category, "replace")

    return tuple(mapped())


@lru_cache(maxsize=4)
def _local_history(size: int) -> DualCache:
    return DualCache(in_memory_cache=InMemoryCache(max_size_in_memory=size))


def _remote_history(detector: PiiDetector, session: ManagedSession | None) -> AnalysisCache | None:
    config: Final = detector.config
    if not config.remote_analyzer_url:
        return None
    tier: Final = evaluate_policy_intersection({}, config)
    enforce_local_only_boundaries(
        {}, config, local_only=config.local_only or tier.local_only, has_external_model_provider=False
    )
    if not session or tier.no_retention or config.session_map_ttl_seconds <= 0:
        return None
    shared: Final = None if config.local_only or tier.local_only else session.cache
    cache: Final = shared or _local_history(config.analysis_cache_size)
    return AnalysisCache(cache, config, f"managed-chunks:v1:{session.digest}:{tier.policy_version}")


def _scan(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    detector: PiiDetector,
    context: ScanContext,
) -> tuple[tuple[Match, ...], ...]:
    active: Final[frozenset[Category]] = frozenset(c for c in _ENTITIES if c != "TERM" and policy.mode(c) != "off")
    blocking: Final = any(policy.mode(c) == "block" for c in active)
    optional: Final = policy.scope == "user" and not blocking
    trusted: Final = context.trusted if optional else frozenset[int]()
    keys: Final = tuple(dict.fromkeys((text, policy.enabled(src, prefs)) for src, text in parts))
    terms: Final = {enabled: _terms(policy, enabled) for enabled in frozenset(flag for _, flag in keys)}
    always_scan: Final = blocking or any(policy.mode(kind) == "block" for kind in _MASK_ONLY)
    secrets: Final = {
        text: tuple(iter_execution_secret_candidates(text))
        for text in dict.fromkeys(text for text, enabled in keys if enabled or always_scan)
    }
    matches_by_key: Final = {
        (text, enabled): _matches(text, policy, enabled, terms[enabled], secrets.get(text, ()))
        for text, enabled in keys
    }

    def baseline(index: int, src: Source, text: str) -> tuple[Match, ...]:
        matches: Final = matches_by_key[text, policy.enabled(src, prefs)]
        if index not in trusted:
            return matches
        return tuple(m for m in matches if m.action == "block" or m.category == "TERM" or m.category in _MASK_ONLY)

    local: Final = tuple(baseline(i, src, text) for i, (src, text) in enumerate(parts))
    if any(any(m.action == "block" for m in matches) for matches in local):
        return local
    if not active or not (blocking or any(policy.enabled(src, prefs) for src, _ in parts)):
        return local
    history: Final = _remote_history(detector, context.session)
    needed: Final = {
        text: _sample(text, secrets[text])
        for text in dict.fromkeys(
            text
            for i, (src, text) in enumerate(parts)
            if i not in trusted and text.strip() and (blocking or policy.enabled(src, prefs))
        )
    }
    pack: Final = detector.config.remote_analyzer_url and not blocking and policy.scope != "all"
    standalone: Final = frozenset(text for i, (_, text) in enumerate(parts) if i not in context.definitions)

    def exclusive(indexes: frozenset[int]) -> frozenset[str]:
        if not indexes:
            return frozenset()
        others: Final = frozenset(text for i, (_, text) in enumerate(parts) if i not in indexes)
        return frozenset(parts[i][1] for i in indexes) - others

    instructions: Final = exclusive(context.instructions)
    definitions: Final = {text: sample for text, sample in needed.items() if pack and text not in standalone}
    exclusions: Final = {text: static_lines(text) for text in instructions if optional and text in needed}
    # Only pack opted-in desktop dialogue. Never borrow a partial scan for a tool or attachment with identical text.
    separate: Final = frozenset(text for i, (_, text) in enumerate(parts) if i not in context.dialogue)
    dialogue: Final = (
        {text: sample for text, sample in needed.items() if text not in separate}
        if pack and prefs.body_opt_in and any(exclusions.values())
        else {}
    )
    try:
        prepared: Final = {
            **(tool_analyses(definitions, detector, history) if definitions else {}),
            **(
                dialogue_analyses(
                    dialogue,
                    exclusions,
                    detector,
                    history,
                    exclusive(context.users),
                    exclusive(context.acknowledgements),
                )
                if dialogue
                else {}
            ),
        }
        cache: Final = {
            text: _detected(
                text,
                sample,
                detector,
                prepared.get(text) or OnnxAnalysis(chunks=history, excluded=exclusions.get(text, ())),
            )
            for text, sample in needed.items()
        }
    except DetectorExecutionError:
        raise HTTPException(503, "privacy_detector_unavailable") from None

    def scan(src: Source, text: str, baseline: tuple[Match, ...]) -> tuple[Match, ...]:
        enabled: Final = policy.enabled(src, prefs)
        if not text.strip() or not (enabled or blocking):
            return baseline
        extra: Final = (
            Match(m.start, m.end, m.category, m.rule, policy.mode(m.category))
            for m in cache[text]
            if m.category in active and (enabled or policy.mode(m.category) == "block")
        )
        return tuple(dict.fromkeys((*baseline, *extra)))

    return tuple(
        matches if i in trusted else scan(src, text, matches)
        for i, ((src, text), matches) in enumerate(zip(parts, local, strict=True))
    )


def _scan_with_files(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    detector: PiiDetector,
    context: ScanContext,
) -> tuple[tuple[Match, ...], ...]:
    # OpenClaw renders extracted files inline. Keep original fields intact for mandatory rules across boundaries.
    def files() -> Iterator[tuple[int, re.Match[str]]]:
        for index, (source, text) in enumerate(parts):
            if source == "body" and "<file " in text:
                for block in _DESKTOP_FILE.finditer(text):
                    yield index, block

    blocks: Final = tuple(islice(files(), _MAX_FILE_BLOCKS + 1))
    if not blocks or not policy.requires_attachment_scan(prefs):
        return _scan(parts, policy, prefs, detector, context)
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

    fields: Final = tuple(fragments())
    extra: Final[tuple[tuple[Source, str], ...]] = tuple(("attachment", value) for _, _, value in fields)
    spans: Final = _scan(parts + extra, policy, prefs, detector, context)
    embedded: Final[dict[int, list[Match]]] = {}  # mutable-ok: map file-local offsets back to the original message
    for (index, offset, _), matches in zip(fields, spans[len(parts) :], strict=True):
        embedded.setdefault(index, []).extend(
            Match(offset + m.start, offset + m.end, m.category, m.rule, m.action, True) for m in matches
        )
    return tuple((*embedded.get(i, ()), *matches) for i, matches in enumerate(spans[: len(parts)]))


_EMAIL_COMPARISON: Final = re.compile(r"区别|不同之处|差异|比较|对比|\b(?:compare|differences?|differ)\b", re.I)
_EMAIL_LABELS: Final = ("[EMAIL_A]", "[EMAIL_B]")


def _component_difference(first: str, second: str, zh: bool) -> str:
    if first == second:
        return "相同" if zh else "match"
    if len(first) != len(second):
        return "不同，长度不同" if zh else "differ in length"
    positions: Final = tuple(i for i, char in enumerate(first) if char != second[i])
    if len(positions) == 2:
        i, j = positions
        if first[i] == second[j] and first[j] == second[i]:
            if zh:
                return f"仅第{i + 1}、{j + 1}个字符互换了位置"
            return f"differ only by a swap at positions {i + 1} and {j + 1}"
    return f"不同，首个差异在第{positions[0] + 1}个字符" if zh else f"first differ at position {positions[0] + 1}"


def _email_comparison(
    parts: tuple[tuple[Source, str], ...],
    merged: tuple[tuple[Match, ...], ...],
    index: int,
) -> tuple[Mapping[int, str], str]:
    if index < 0:
        return {}, ""
    text: Final = parts[index][1]
    emails: Final = tuple(
        m for m in merged[index] if m.category == "EMAIL" and m.action == "replace" and not m.embedded
    )
    if len(emails) != 2:
        return {}, ""
    outside: Final = " ".join((text[: emails[0].start], text[emails[0].end : emails[1].start], text[emails[1].end :]))
    comparison: Final = _EMAIL_COMPARISON.search(outside)
    if not comparison:
        return {}, ""
    if any(any(label in part for label in _EMAIL_LABELS) for _, part in parts):
        return {}, ""
    first, second = (text[m.start : m.end] for m in emails)
    if first == second or first.count("@") != 1 or second.count("@") != 1:
        return {}, ""
    first_local, first_domain = first.split("@")
    second_local, second_domain = second.split("@")
    # A comparison of two generated addresses would describe the aliases instead of the input.
    zh: Final = not comparison[0].isascii()
    local: Final = _component_difference(first_local, second_local, zh)
    domain: Final = _component_difference(first_domain, second_domain, zh)
    note: Final = (
        f"\n（两个邮箱已用占位符表示。请完整保留占位符，不要比较占位符本身。原邮箱的用户名{local}，域名{domain}。）"
        if zh
        else f"\n(Keep both email placeholders intact. The original local parts {local}. The domains {domain}.)"
    )
    return {emails[0].start: _EMAIL_LABELS[0], emails[1].start: _EMAIL_LABELS[1]}, note


def protect(
    parts: tuple[tuple[Source, str], ...],
    policy: Privacy,
    prefs: Preferences,
    *,
    detector: PiiDetector | None = None,
    context: ScanContext | None = None,
) -> Protection:
    analyzer: Final = detector or gateway_detector()
    spans: Final = _scan_with_files(parts, policy, prefs, analyzer, context or ScanContext())

    def blocks() -> Iterator[Hit]:
        for (src, _), matches in zip(parts, spans, strict=True):
            blocked = tuple(m for m in matches if m.action == "block")
            for m in _merge(blocked):
                yield Hit(
                    source="attachment" if m.embedded else src,
                    category=m.category,
                    rule_id=m.rule,
                    action="block",
                    placeholder="",
                    count=1,
                )

    rejected: Final = tuple(blocks())
    if rejected:
        return Protection((), rejected, MappingProxyType({}), True)

    def merge(text: str, matches: tuple[Match, ...]) -> tuple[Match, ...]:
        expression: Final = _ARITHMETIC.match(text)
        if not expression:
            return _merge(matches)
        operands: Final = (expression.span(1), expression.span(2))
        return _merge(
            tuple(
                m
                for m in matches
                if not (m.category == "PHONE" and m.action == "replace" and (m.start, m.end) in operands)
            )
        )

    merged: Final = tuple(merge(text, matches) for (_, text), matches in zip(parts, spans, strict=True))

    def originals() -> Iterator[str]:
        for (_, text), matches in zip(parts, merged, strict=True):
            yield from (text[m.start : m.end] for m in matches)

    engine: Final = ConversationAnonymizer(blocked_values=originals(), hmac_key=analyzer.config.scope_hash_key)
    for (_, text), matches in zip(parts, merged, strict=True):
        replace = tuple(
            (m.start, m.end, _ENTITIES[m.category], 1.0)
            for m in matches
            if m.action == "replace" and m.category not in _MASK_ONLY
        )
        if replace:
            engine.register(text, replace, detect_language(text))

    restore: Final[dict[str, str]] = {}  # mutable-ok: only aliases actually emitted may be restored
    counts: Final[dict[tuple[Source, Category, str, str, Action], int]] = {}  # mutable-ok: count hits
    edits: Final[list[tuple[ReplacementEdit, ...]]] = []  # mutable-ok: offsets for rendering image regions
    output: Final[list[str]] = []  # mutable-ok: collect rewritten parts in input order
    latest: Final = max(context.users, default=-1) if context and analyzer.config.allow_ui_restore else -1
    labels, note = _email_comparison(parts, merged, latest)
    for index, ((source, text), matches) in enumerate(zip(parts, merged, strict=True)):
        changes: list[ReplacementEdit] = []  # mutable-ok: collect one part’s substitutions
        chunks: list[str] = []  # mutable-ok: assemble non-overlapping source slices
        cursor = 0
        for m in matches:
            raw = text[m.start : m.end]
            origin: Source = "attachment" if m.embedded else source
            label = labels.get(m.start) if index == latest else None
            alias = (
                label or engine.entity_map.get(engine.replacement_key(raw))
                if m.action == "replace" and m.category not in _MASK_ONLY
                else None
            )
            if alias and alias != raw and restore.get(alias, raw) == raw:
                restore[alias] = raw
                changes.append((m.start, m.end, alias))
                key = (origin, m.category, m.rule, "[REPLACED]", "replace")
            else:
                changes.append((m.start, m.end, "[REDACTED]"))
                key = (origin, m.category, m.rule, "[REDACTED]", "mask")
            chunks.extend((text[cursor : m.start], changes[-1][2]))
            cursor = m.end
            counts[key] = counts.get(key, 0) + 1
        edits.append(tuple(changes))
        output.append("".join((*chunks, text[cursor:], note if index == latest else "")))
    if latest >= 0 and not note:
        emails: Final = (
            parts[latest][1][m.start : m.end]
            for m in merged[latest]
            if m.category == "EMAIL" and m.action == "replace" and not m.embedded
        )
        output[latest] = with_gmail_alias_context(output[latest], emails, engine)
    hits: Final = tuple(
        Hit(source=src, category=cat, rule_id=rule, placeholder=code, action=act, count=count)
        for (src, cat, rule, code, act), count in counts.items()
    )
    mapping: Final = MappingProxyType(restore if analyzer.config.allow_ui_restore else {})
    return Protection(tuple(output), hits, mapping, False, tuple(edits))
