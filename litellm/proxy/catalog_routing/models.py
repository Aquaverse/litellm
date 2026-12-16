from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, Never

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict


class CatalogPricingInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt: float | None = None
    completion: float | None = None
    input_cache_read: float | None = None
    request: float | None = None
    prompt_per_1m: float | None = None
    completion_per_1m: float | None = None
    currency: str = "USD"


class CatalogArchitectureInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    modality: str = "text->text"
    input_modalities: tuple[str, ...] = ("text",)
    output_modalities: tuple[str, ...] = ("text",)


class CatalogCapabilitiesInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    supports_function_calling: bool = False
    supports_parallel_function_calling: bool = False
    supports_response_schema: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    supports_prompt_caching: bool = False


class CatalogEndpointSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    region: str = ""
    retention_category: Literal["no_retention", "zdr_only", "provider_default"] = "provider_default"
    no_retention_verified: bool = False
    tool_retention_verified: bool = False
    data_collection: Literal["allow", "deny"] = "allow"
    quantization: str | None = None
    context_length: int | None = None
    max_completion_tokens: int | None = None
    supported_parameters: tuple[str, ...] = ()
    pricing: CatalogPricingInfo
    status: Literal["active", "cooldown"] = "active"
    jurisdiction: str = ""
    private_endpoint: bool = False
    endpoint_kind: Literal["public", "enterprise_private", "local_on_prem"] = "public"
    workspace_id: str | None = None


class CatalogModelEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    mode: str = "chat"
    context_length: int | None = None
    max_completion_tokens: int | None = None
    pricing: CatalogPricingInfo
    architecture: CatalogArchitectureInfo
    capabilities: CatalogCapabilitiesInfo
    supported_parameters: tuple[str, ...] = ()
    endpoints: tuple[CatalogEndpointSummary, ...] = ()
    is_dedicated_router: bool = False
    is_latest_alias: bool = False
    resolves_to: str | None = None


class CatalogModelsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    object: Literal["list"] = "list"
    view: Literal["public", "callable"]
    catalog_version: str
    pricing_version: str
    data: tuple[CatalogModelEntry, ...]


class RoutingAttemptRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    attempt: int
    model: str
    provider: str
    deployment_id: str = ""
    outcome: Literal["selected", "succeeded", "filtered_out", "upstream_failed_fallback_triggered"]
    reason: str = ""
    retention_category: str = ""
    no_retention_verified: bool = False
    v1_policy_rechecked: bool = False


class SanitizedRoutingReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    requested_model: str
    served_model: str
    served_provider: str
    served_deployment_id: str = ""
    retention_category: str = "provider_default"
    no_retention_verified: bool = False
    attempt_count: int
    attempts: tuple[RoutingAttemptRecord, ...] = ()
    adapted_legacy_fields: tuple[str, ...] = ()
    catalog_version: str
    pricing_version: str
    policy_version: str
    resolved_model: str = ""
    router_profile: str = ""
    in_region: str = ""
    private_endpoint_used: bool = False
    latest_readmission_verified: bool = False


@dataclass(frozen=True, slots=True)
class MaxPriceSpec:
    prompt_per_1m: float | None = None
    completion_per_1m: float | None = None
    request_cost: float | None = None


@dataclass(frozen=True, slots=True)
class ProviderRoutingPreferences:
    order: tuple[str, ...] = ()
    only: frozenset[str] = field(default_factory=frozenset)
    ignore: frozenset[str] = field(default_factory=frozenset)
    allow_fallbacks: bool = True
    require_parameters: bool = True
    max_price: MaxPriceSpec | None = None
    zdr: bool = False
    no_retention: bool = False
    data_collection: Literal["allow", "deny"] | None = None
    quantizations: frozenset[str] = field(default_factory=frozenset)
    sort: Literal["price", "latency", "throughput"] | None = None
    in_region: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, slots=True)
class ParsedCatalogRoutingSpec:
    routing_request_id: str
    primary_model: str
    fallback_models: tuple[str, ...]
    provider_preferences: ProviderRoutingPreferences
    required_parameters: frozenset[str]
    requires_tools: bool
    requires_response_schema: bool
    requires_reasoning: bool
    requires_vision: bool
    adapted_legacy_fields: tuple[str, ...]
    catalog_version: str
    pricing_version: str
    policy_version: str
    explicit_catalog_routing: bool
    original_requested_model: str = ""
    resolved_primary_model: str = ""
    router_profile: str = ""
    effective_in_region: frozenset[str] = field(default_factory=frozenset)
    caller_workspace_id: str | None = None
    caller_is_admin: bool = False
    latest_readmission_verified: bool = False


class NoEligibleDeploymentError(ValueError):
    def __init__(
        self,
        *,
        model: str,
        reasons: Sequence[str],
        code: str = "no_eligible_deployment",
        status_code: int = 422,
    ) -> None:
        reason_tuple: Final[tuple[str, ...]] = tuple(reasons)
        summary: Final = "; ".join(reason_tuple[:3]) or "No eligible deployment satisfies routing constraints"
        super().__init__(summary)
        self.code: Final = code
        self.status_code: Final = status_code
        self.model: Final = model
        self.reasons: Final[tuple[str, ...]] = reason_tuple


def raise_catalog_routing_http_error(
    *,
    code: str,
    message: str,
    param: str | None = None,
    status_code: int = 400,
    reasons: Sequence[str] = (),
) -> Never:
    err_type: Final = "invalid_request_error" if status_code < 422 else "routing_error"
    payload: Final[dict[str, object]] = {  # mutable-ok: builds OpenAI-style FastAPI HTTPException detail
        "message": message,
        "type": err_type,
        "param": param,
        "code": code,
    }
    if reasons:
        payload["reasons"] = list(reasons)
    raise HTTPException(status_code=status_code, detail={"error": payload})
