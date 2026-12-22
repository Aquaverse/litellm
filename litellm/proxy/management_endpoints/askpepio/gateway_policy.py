"""Text-only enterprise rules and price snapshots for managed chat."""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from litellm.proxy.guardrails.keyword_match import SearchText

Identifier: TypeAlias = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[\w.:-]+$")]
Action: TypeAlias = Literal["replace", "mask", "block", "off"]
Category: TypeAlias = Literal["EMAIL", "PHONE", "PERSON", "ID", "CARD", "ADDRESS", "IP", "SECRET", "TERM"]
Source: TypeAlias = Literal["body", "attachment"]
_PATTERNS: Final[Mapping[Category, re.Pattern[str]]] = MappingProxyType(
    {
        "EMAIL": re.compile(r"[\w.+-]{1,64}@[\w.-]{1,253}\.[a-zA-Z]{2,}"),
        "PHONE": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        "PERSON": re.compile(r"(?:(?<=联系)|(?<=姓名[：:])|(?<=收件人[：:]))[\u4e00-\u9fff]{2,4}(?=[，,。；;\s]|$)"),
        "ID": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
        "CARD": re.compile(r"(?<!\d)\d{16,19}(?![\dXx])"),
        "ADDRESS": re.compile(r"(?<=地址[：:])[^\n，,；;。]{3,100}"),
        "IP": re.compile(r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}(?![\d.])"),
        "SECRET": re.compile(r"(?:api[_ -]?key|password|密码)\s*[:：=]\s*[^\s,，;；。]+", re.I),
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


class Preferences(Contract):
    body_opt_in: bool = False
    attachment_opt_in: bool = False


class PrivacyRules(Contract):
    scope: Literal["user", "attachments", "all"] = "user"
    rules: Mapping[Category, Action] = Field(default_factory=dict[Category, Action])


class Privacy(PrivacyRules):
    members: Mapping[Identifier, PrivacyRules] = Field(default_factory=dict[Identifier, PrivacyRules], max_length=5000)
    keywords: tuple[Keyword, ...] = Field(default=(), max_length=200)

    @model_validator(mode="after")
    def unique(self) -> Self:
        terms: Final = frozenset(SearchText.from_text(k.term).text for k in self.keywords)
        if "" in terms or len(terms) != len(self.keywords) or len({k.rule_id for k in self.keywords}) != len(terms):
            raise ValueError("Empty or conflicting keyword")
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

    def mode(self, category: Category) -> Action:
        return self.rules.get(category, "block" if category == "SECRET" else "replace")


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


@dataclass(frozen=True, slots=True)
class Protection:
    texts: tuple[str, ...]
    hits: tuple[Hit, ...]
    restore: Mapping[str, str]
    blocked: bool


def has_builtin_match(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PATTERNS.values())


def _matches(text: str, policy: Privacy, enabled: bool) -> tuple[Match, ...]:
    def candidates() -> Iterator[Match]:
        for cat, pattern in _PATTERNS.items():
            action = policy.mode(cat)
            if action != "off" and (enabled or action == "block"):
                for m in pattern.finditer(text):
                    yield Match(m.start(), m.end(), cat, cat, action)
        if policy.keywords:
            search: Final = SearchText.from_text(text)
            for k in policy.keywords:
                if not k.enabled:
                    continue
                default: Action = policy.mode("TERM")
                mode = (
                    "block"
                    if "block" in (default, k.action)
                    else "mask"
                    if "mask" in (default, k.action)
                    else k.action or default
                )
                if mode == "off":
                    continue
                if enabled or k.mandatory or mode == "block":
                    positions = (
                        search.matches(k.term)
                        if k.match == "standard"
                        else (m.span() for m in re.finditer(re.escape(k.term), text))
                    )
                    for start, end in positions:
                        yield Match(start, end, "TERM", k.rule_id, mode)

    return tuple(candidates())


def _merge(matches: tuple[Match, ...]) -> tuple[Match, ...]:
    result: Final[list[Match]] = []  # mutable-ok: coalesce sorted overlaps in place
    for item in sorted(matches, key=lambda m: (m.start, -m.end)):
        if result and result[-1].end > item.start:
            prev = result[-1]
            if item.end > prev.end or item.action == "mask" or item.category == "SECRET":
                result[-1] = Match(prev.start, max(prev.end, item.end), prev.category, prev.rule, "mask")
        else:
            result.append(item)
    return tuple(result)


def protect(parts: tuple[tuple[Source, str], ...], policy: Privacy, prefs: Preferences) -> Protection:
    spans: Final = tuple(_matches(text, policy, policy.enabled(source, prefs)) for source, text in parts)

    def blocks() -> Iterator[Hit]:
        for (src, _), matches in zip(parts, spans, strict=True):
            for m in matches:
                if m.action == "block":
                    yield Hit(source=src, category=m.category, rule_id=m.rule, action="block", placeholder="", count=1)

    rejected: Final = tuple(blocks())
    if rejected:
        return Protection((), rejected, MappingProxyType({}), True)
    nonce: Final = secrets.token_hex(10)
    codes: Final[dict[tuple[str, str], str]] = {}  # mutable-ok: request-local aliases
    counts: Final[dict[tuple[Source, Category, str, str, Action], int]] = {}  # mutable-ok: count hits
    output: Final[list[str]] = []  # mutable-ok: collect rewritten parts in input order
    for (source, text), matches in zip(parts, spans, strict=True):
        chunks: list[str] = []  # mutable-ok: assemble non-overlapping source slices
        cursor = 0
        for m in _merge(matches):
            raw = text[m.start : m.end]
            action: Action = "mask" if m.category == "SECRET" else m.action
            code = (
                "[REDACTED]"
                if action == "mask"
                else codes.setdefault((m.rule, raw), f"[{m.category}_{nonce}_{len(codes)}]")
            )
            chunks.extend((text[cursor : m.start], code))
            cursor = m.end
            key = (source, m.category, m.rule, code, action)
            counts[key] = counts.get(key, 0) + 1
        output.append("".join((*chunks, text[cursor:])))
    hits: Final = tuple(
        Hit(source=src, category=cat, rule_id=rule, placeholder=code, action=act, count=count)
        for (src, cat, rule, code, act), count in counts.items()
    )
    return Protection(tuple(output), hits, MappingProxyType({code: raw for (_, raw), code in codes.items()}), False)
