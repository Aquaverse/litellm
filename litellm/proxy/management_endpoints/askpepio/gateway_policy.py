"""Gateway configuration contracts. Privacy rules and processing live in local_presidio."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import (
    Action,
    Category,
    ClientCategory,
    Contract,
    Hit,
    Identifier,
    IdentifierRule,
    Keyword,
    Preferences,
    Privacy,
    PrivacyRules,
    Protection,
    Source,
    gateway_detector,
    protect,
)

__all__ = (
    "Action",
    "Budget",
    "Budgets",
    "Catalog",
    "Category",
    "ClientCategory",
    "Contract",
    "Hit",
    "Identifier",
    "IdentifierRule",
    "Keyword",
    "ModelRule",
    "Preferences",
    "Privacy",
    "PrivacyRules",
    "Protection",
    "Rate",
    "Revision",
    "Source",
    "gateway_detector",
    "protect",
)


class Revision(Contract):
    operation_id: Identifier
    expected_version: int = Field(ge=0)


def _is_none(value: object) -> bool:
    return value is None


class ModelRule(Contract):
    model: str = Field(min_length=1, max_length=256, pattern=r"^\S+$")
    name: str = Field(min_length=1, max_length=180)
    enabled: bool = True
    members: tuple[Identifier, ...] | None = None
    provider_id: Identifier | None = None
    code: str | None = Field(default=None, min_length=1, max_length=180, pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._:/-]*$")
    daily_limit: int = Field(default=0, ge=0, le=999999999)

    fallback_model: str | None = Field(
        default=None, min_length=1, max_length=256, pattern=r"^\S+$", exclude_if=_is_none
    )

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
        targets: Final = {row.model: row for row in self.models}
        for row in self.models:
            if row.fallback_model is None:
                continue
            target = targets.get(row.fallback_model)
            if target is None or not target.enabled:
                raise ValueError("Unknown or disabled backup model")
            if target.fallback_model or target.provider_id != row.provider_id:
                raise ValueError("Select one enabled backup from the same provider without a fallback chain")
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
    source: Literal["openai_api"] | None = Field(default=None, exclude_if=_is_none)
    input_price: Decimal = Field(ge=0, le=1000000, decimal_places=6)
    output_price: Decimal = Field(ge=0, le=1000000, decimal_places=6)
    input_limit: int | None = Field(gt=0)
    output_limit: int | None = Field(gt=0)

    def price(self, prompt: int, completion: int) -> int:
        return int(
            (prompt * self.input_price + completion * self.output_price).to_integral_value(rounding=ROUND_HALF_UP)
        )
