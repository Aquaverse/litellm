"""Public catalog and price snapshots from the active LiteLLM router."""

from __future__ import annotations

import hashlib
import os
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self
from uuid import UUID

from fastapi import HTTPException
from pydantic import Field, HttpUrl, TypeAdapter, ValidationError, field_validator, model_validator

from litellm.litellm_core_utils.core_helpers import as_str_mapping, coerce_token_limit, finite_cost
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.proxy.auth.model_checks import run_model_listing

from .gateway_policy import Contract, ModelRule, Rate

if TYPE_CHECKING:
    from litellm.router import Router

_FX: Final[TypeAdapter[Decimal]] = TypeAdapter(
    Annotated[Decimal, Field(gt=0, le=1000, decimal_places=6, allow_inf_nan=False)]
)


def usd_cny_rate() -> Decimal:
    try:
        return _FX.validate_python(os.getenv("ASKPEPIO_USD_CNY_RATE", "7.2"))
    except ValidationError:
        raise HTTPException(503, "invalid_usd_cny_rate") from None


def live_router() -> Router | None:
    from litellm.proxy import proxy_server

    return proxy_server.llm_router


class ProviderProfile(Contract):
    """Organization directory metadata. Never resolve references or route traffic from this record."""

    id: UUID
    name: str = Field(min_length=1, max_length=180, pattern=r"^[^\x00-\x1f]+$")
    source: str | None = Field(default=None, min_length=1, max_length=180, pattern=r"^\S+$")
    protocol: Literal["openai", "anthropic", "gemini"]
    endpoint: str = Field(max_length=180, pattern=r"^https://[^\s@?#\\]+$")
    credential: str = Field(pattern=r"^[A-Z_][A-Z0-9_]{0,79}$")

    @field_validator("endpoint")
    @classmethod
    def https_base(cls, value: str) -> str:
        parsed: Final = HttpUrl(value)
        if not parsed.host or value.startswith("https:///"):
            raise ValueError("Expected an HTTPS base URL")
        return value

    @field_validator("name")
    @classmethod
    def trimmed(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty provider name")
        return value.strip()


class ProviderProfiles(Contract):
    items: tuple[ProviderProfile, ...] = Field(max_length=500)

    @model_validator(mode="after")
    def unique(self) -> Self:
        sources: Final = tuple(item.source for item in self.items if item.source)
        if (
            len({item.id for item in self.items}) != len(self.items)
            or len({item.name.casefold() for item in self.items}) != len(self.items)
            or len(set(sources)) != len(sources)
        ):
            raise ValueError("Duplicate provider name, ID, or source")
        return self


class Provider(Contract):
    provider_id: str
    name: str
    protocol: str
    endpoint: str
    credential: str = Field(repr=False)
    enabled: bool = True


class Providers(Contract):
    """Existing bindings constrain routing until the corresponding LiteLLM deployments match."""

    items: tuple[Provider, ...] = ()

    def available(self, model: ModelRule) -> bool:
        if not model.provider_id:
            return True
        supplier: Final = next((p for p in self.items if p.provider_id == model.provider_id), None)
        router: Final = live_router()
        if not router or not model.code:
            return False
        if not supplier or not supplier.enabled:
            return False
        deployments: Final = router.registry().deployments(model.model, source="routable")
        return bool(deployments) and all(self._matches(supplier, model.code, d["litellm_params"]) for d in deployments)

    @staticmethod
    def _matches(supplier: Provider, code: str, params: object) -> bool:
        values: Final = as_str_mapping(params)
        if not values:
            return False
        endpoint: Final = values.get("api_base") or values.get("base_url")
        if not isinstance(endpoint, str) or endpoint.rstrip("/") != supplier.endpoint.rstrip("/"):
            return False
        return values.get("model") == f"{supplier.protocol}/{code}" and values.get("custom_llm_provider") in (
            None,
            supplier.protocol,
        )


class RouterModel(Contract):
    model: str
    providers: tuple[str, ...] = ()
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    rate: Rate | None = None
    variable_price: bool = False


def _per_million(cost: float, fx: Decimal) -> Decimal:
    return (Decimal(str(cost)) * fx * 1_000_000).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)


async def router_models(names: tuple[str, ...], fx: Decimal) -> tuple[RouterModel, ...]:
    return await run_model_listing(lambda: tuple(router_model(name, fx) for name in names))


def _subscription_costs(upstreams: frozenset[tuple[str, str | None]]) -> tuple[float, float] | None:
    if len(upstreams) != 1:
        return None
    upstream, provider = next(iter(upstreams))
    if provider != "chatgpt":
        return None
    api_model: Final = GetModelCostMap.loaded_model_cost_map().get(upstream.removeprefix("chatgpt/"))
    if not api_model or api_model.get("litellm_provider") != "openai":
        return None
    prompt: Final = finite_cost(api_model.get("input_cost_per_token"))
    completion: Final = finite_cost(api_model.get("output_cost_per_token"))
    return (prompt, completion) if prompt is not None and completion is not None else None


def router_model(name: str, fx: Decimal) -> RouterModel:
    router: Final = live_router()
    if not router:
        return RouterModel(model=name)
    registry: Final = router.registry()
    info: Final = registry.group(name, field="info")
    if not info:
        return RouterModel(model=name)
    model: Final = RouterModel(
        model=name,
        providers=tuple(sorted(set(info.providers))),
        max_input_tokens=coerce_token_limit(info.max_input_tokens),
        max_output_tokens=coerce_token_limit(info.max_output_tokens),
    )
    deployments: Final = registry.group(name, field="deployment_model_info")
    provider, separator, _ = name.partition("/")
    if not deployments and not (separator and f"{provider}/*" in registry.names(kind="groups")):
        return model
    pricing: Final = tuple(p.costs for p in info.deployment_pricing)
    entries: Final = (*deployments, *pricing)
    if pricing and all(
        entry and entry.get("input_cost_per_token") is not None and entry.get("output_cost_per_token") is not None
        for entry in entries
    ):
        prices: Final = frozenset((p["input_cost_per_token"], p["output_cost_per_token"]) for p in pricing)
        return _priced_model(model, fx, prices)
    if model.providers != ("chatgpt",):
        return model
    costs: Final = _subscription_costs(frozenset(registry.resolve(name, kind="upstreams")))
    if costs is None or any(
        entry.get("input_cost_per_token") not in (None, costs[0])
        or entry.get("output_cost_per_token") not in (None, costs[1])
        for entry in entries
        if entry
    ):
        return model
    return _priced_model(model, fx, frozenset((costs,)), source="openai_api")


def _priced_model(
    model: RouterModel,
    fx: Decimal,
    prices: frozenset[tuple[float, float]],
    *,
    source: Literal["openai_api"] | None = None,
) -> RouterModel:
    if not prices or any(min(pair) < 0 for pair in prices):
        return model
    # The deployment is selected after admission. Reserve the highest base price and settle from the receipt.
    prompt: Final = _per_million(max(pair[0] for pair in prices), fx)
    completion: Final = _per_million(max(pair[1] for pair in prices), fx)
    if max(prompt, completion) > 1_000_000:
        return model
    identity: Final = (
        model.model,
        fx,
        prompt,
        completion,
        model.providers,
        model.max_input_tokens,
        model.max_output_tokens,
    )
    rate: Final = Rate(
        version=(source or "litellm") + "-" + hashlib.sha256(repr(identity).encode()).hexdigest()[:24],
        provider=", ".join(model.providers)[:180] or "LiteLLM",
        source=source,
        input_price=prompt,
        output_price=completion,
        input_limit=model.max_input_tokens,
        output_limit=model.max_output_tokens,
    )
    return model.model_copy(update={"rate": rate, "variable_price": len(prices) > 1})
