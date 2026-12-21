"""Organization-owned provider bindings constrained by an operator's route approvals."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Final, Literal, Self
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import Field, TypeAdapter, ValidationError, model_validator

from .gateway_policy import Catalog, Contract, Identifier, ModelRule


class Destination(Contract):
    protocol: Literal["openai", "anthropic", "gemini"]
    endpoint: str = Field(min_length=9, max_length=512)
    credential: str = Field(pattern=r"^[A-Z_][A-Z_0-9]{0,79}$")

    @model_validator(mode="after")
    def https(self) -> Self:
        if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]+)?(?:/[a-zA-Z0-9._~-]+)*/?", self.endpoint):
            raise ValueError("Expected an HTTPS base URL without credentials, query, or fragment")
        url: Final = urlsplit(self.endpoint)
        if not url.hostname or url.port == 0 or set(url.path.split("/")) & {".", ".."}:
            raise ValueError("Invalid provider URL")
        return self


class Approval(Destination):
    org_id: str
    version: Identifier
    models: Mapping[str, str]


@lru_cache(maxsize=1)
def _approvals(raw: str) -> tuple[Approval, ...]:
    try:
        return TypeAdapter(tuple[Approval, ...]).validate_json(raw)
    except ValidationError:
        raise HTTPException(503, "invalid_provider_approvals") from None


def approvals_for(org: str) -> tuple[Approval, ...]:
    return tuple(a for a in _approvals(os.getenv("ASKPEPIO_PROVIDER_APPROVALS", "[]")) if a.org_id == org)


class Provider(Destination):
    provider_id: Identifier
    name: str = Field(min_length=1, max_length=180)
    enabled: bool = True

    def approval(self, org: str) -> Approval:
        rules: Final = approvals_for(org)
        matches: Final = tuple(
            rule
            for rule in rules
            if (rule.org_id, rule.protocol, rule.endpoint, rule.credential)
            == (org, self.protocol, self.endpoint, self.credential)
        )
        if len(matches) != 1:
            raise HTTPException(403, "provider_not_approved")
        if not os.getenv(self.credential, "").strip():
            raise HTTPException(503, "provider_credential_unavailable")
        return matches[0]


class Providers(Contract):
    items: tuple[Provider, ...] = Field(default=(), max_length=100)

    @model_validator(mode="after")
    def unique(self) -> Self:
        names: Final = frozenset(p.name.strip().casefold() for p in self.items)
        if "" in names or len(names) != len(self.items) or len({p.provider_id for p in self.items}) != len(self.items):
            raise ValueError("Expected distinct provider IDs and names")
        return self

    def lookup(self, key: str) -> Provider:
        for item in self.items:
            if item.provider_id == key:
                return item
        raise HTTPException(422, "unknown_provider")

    def verify(self, org: str, catalog: Catalog | None) -> None:
        for item in self.items:
            if item.enabled:
                item.approval(org)
        if catalog:
            for model in catalog.models:
                if model.provider_id and self.lookup(model.provider_id).enabled:
                    self.route(org, model)

    def available(self, org: str, model: ModelRule) -> bool:
        if not model.provider_id:
            return True
        try:
            self.route(org, model)
        except HTTPException:
            return False
        return True

    def route(self, org: str, model: ModelRule) -> ProviderRoute:
        item: Final = self.lookup(model.provider_id or "")
        if not item.enabled:
            raise HTTPException(403, "provider_disabled")
        approval: Final = item.approval(org)
        if not model.code or approval.models.get(model.model) != model.code:
            raise HTTPException(403, "provider_model_not_approved")
        identity: Final = (org, item.provider_id, approval.version, model.model, model.code)
        return ProviderRoute(
            provider=item,
            version=approval.version,
            code=model.code,
            group=model.model,
            deployment_id=hashlib.sha256(repr(identity).encode()).hexdigest(),
        )


class ProviderRoute(Contract):
    provider: Provider
    version: str
    code: str
    group: str
    deployment_id: str

    def router_config(self) -> Mapping[str, object]:
        # LiteLLM resolves the environment reference inside the private router.
        return {
            "model_list": [
                {
                    "model_name": self.group,
                    "model_info": {"id": self.deployment_id},
                    "litellm_params": {
                        "model": f"{self.provider.protocol}/{self.code}",
                        "api_base": self.provider.endpoint,
                        "api_key": "os.environ/" + self.provider.credential,
                    },
                }
            ],
            "num_retries": 0,
            "cache_responses": False,
        }
