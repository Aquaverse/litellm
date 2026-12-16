from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Final, Literal, Protocol

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import object_items
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth

from .models import (
    CatalogArchitectureInfo,
    CatalogCapabilitiesInfo,
    CatalogEndpointSummary,
    CatalogModelEntry,
    CatalogModelsResponse,
    CatalogPricingInfo,
)
from .private_endpoints import (
    can_workspace_access_deployment,
    inspect_private_endpoint,
    resolve_authenticated_workspace_id,
)
from .region_policy import infer_jurisdiction

_TRUE_STRINGS: Final[frozenset[str]] = frozenset({"true", "1", "yes"})
_FALSE_STRINGS: Final[frozenset[str]] = frozenset({"false", "0", "no"})


class _HasHealthReader(Protocol):
    def health(self) -> object: ...


class _HasHealthBlockedChecks(Protocol):
    def is_blocked(self, deployment: object) -> bool: ...


class _HasCooldownChecks(Protocol):
    def is_model_in_cooldown(self, model_id: str) -> bool: ...


class _HasModelCostLookup(Protocol):
    model_cost: Mapping[str, object]


class _HasSupportedOpenAIParams(Protocol):
    def get_supported_openai_params(self, model: str, custom_llm_provider: str | None = None) -> object: ...


def _pick_bool(key: str, sources: Sequence[Mapping[str, object] | None], default: bool | None = None) -> bool | None:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in _TRUE_STRINGS:
                return True
            if low in _FALSE_STRINGS:
                return False
    return default


def _pick_float(key: str, sources: Sequence[Mapping[str, object] | None]) -> float | None:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, str):
            try:
                return float(raw.strip())
            except ValueError:
                continue
    return None


def _pick_int(key: str, sources: Sequence[Mapping[str, object] | None]) -> int | None:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, bool):
            continue
        if isinstance(raw, int):
            return raw
        if isinstance(raw, float) and raw.is_integer():
            return int(raw)
    return None


def _pick_str(key: str, sources: Sequence[Mapping[str, object] | None]) -> str:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _pick_str_tuple(key: str, sources: Sequence[Mapping[str, object] | None]) -> tuple[str, ...]:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, str):
            return tuple(part.strip() for part in raw.split(",") if part.strip())
        items = object_items(raw)
        if items:
            return tuple(str(item).strip() for item in items if str(item).strip())
    return ()


def deployment_mapping_sources(
    deployment: Mapping[str, object],
) -> tuple[Mapping[str, object], Mapping[str, object] | None, Mapping[str, object] | None]:
    model_info: Final = as_str_mapping(deployment.get("model_info"))
    litellm_params: Final = as_str_mapping(deployment.get("litellm_params"))
    return deployment, model_info, litellm_params


def resolve_deployment_provider(deployment: Mapping[str, object]) -> str:
    _, model_info, litellm_params = deployment_mapping_sources(deployment)
    sources: Final = (model_info, litellm_params, deployment)
    explicit: Final = _pick_str("provider", sources) or _pick_str("recipient_id", sources)
    if explicit:
        return explicit.lower()
    custom: Final = _pick_str("custom_llm_provider", sources)
    if custom:
        return custom.lower()
    upstream_model: Final = _pick_str("model", (litellm_params, deployment))
    if "/" in upstream_model:
        return upstream_model.split("/", 1)[0].strip().lower()
    return "unknown"


def resolve_deployment_region(deployment: Mapping[str, object]) -> str:
    _, model_info, litellm_params = deployment_mapping_sources(deployment)
    sources: Final = (model_info, litellm_params, deployment)
    for key in ("region", "aws_region_name", "vertex_location", "location"):
        val = _pick_str(key, sources)
        if val:
            return val.lower()
    return ""


def inspect_endpoint_retention(
    deployment: Mapping[str, object],
) -> tuple[Literal["no_retention", "zdr_only", "provider_default"], bool, bool, Literal["allow", "deny"]]:
    _, model_info, litellm_params = deployment_mapping_sources(deployment)
    sources: Final = (model_info, litellm_params, deployment)

    retention_policy: Final = _pick_str("retention_policy", sources).lower()
    explicit_no_ret: Final = _pick_bool("no_retention", sources, None)
    retention_exceptions: Final = _pick_str_tuple("retention_exceptions", sources)
    no_ret_claimed: Final = explicit_no_ret is True or retention_policy == "no_retention"
    no_ret_verified: Final = no_ret_claimed and explicit_no_ret is not False and not retention_exceptions

    zdr_flag: Final = _pick_bool("zdr", sources, False) is True or _pick_bool("zero_data_retention", sources, False)
    retention_category: Final[Literal["no_retention", "zdr_only", "provider_default"]] = (
        "no_retention" if no_ret_verified else ("zdr_only" if zdr_flag else "provider_default")
    )

    tool_ret_flag: Final = _pick_bool("tool_retention_verified", sources, None)
    tool_ret_policy: Final = _pick_str("tool_retention_policy", sources).lower()
    tool_ret_verified: Final = (
        no_ret_verified
        and tool_ret_flag is not False
        and tool_ret_policy not in {"retained", "provider_default", "logged"}
    )

    data_coll_raw: Final = _pick_str("data_collection", sources).lower()
    data_collection: Final[Literal["allow", "deny"]] = (
        "deny" if (data_coll_raw == "deny" or no_ret_verified or zdr_flag) else "allow"
    )
    return retention_category, no_ret_verified, tool_ret_verified, data_collection


def _cost_map_entry(upstream_model: str, base_model_group: str) -> Mapping[str, object] | None:
    if not has_attributes(litellm, _HasModelCostLookup, "model_cost"):
        return None
    cost_map: Final = as_str_mapping(litellm.model_cost)
    if cost_map is None:
        return None
    for candidate in (upstream_model, upstream_model.split("/", 1)[-1] if upstream_model else "", base_model_group):
        if candidate and (entry := as_str_mapping(cost_map.get(candidate))) is not None:
            return entry
    return None


def _per_1m(per_token: float | None) -> float | None:
    return round(per_token * 1_000_000.0, 6) if per_token is not None else None


def resolve_deployment_pricing(deployment: Mapping[str, object]) -> CatalogPricingInfo:
    _, model_info, litellm_params = deployment_mapping_sources(deployment)
    model_group: Final = _pick_str("model_name", (deployment,)) or _pick_str("model", (litellm_params, deployment))
    upstream_model: Final = _pick_str("model", (litellm_params, deployment))
    cost_entry: Final = _cost_map_entry(upstream_model, model_group)
    sources: Final = (model_info, litellm_params, deployment, cost_entry)

    prompt: Final = _pick_float("input_cost_per_token", sources) or _pick_float("prompt_cost_per_token", sources)
    completion: Final = _pick_float("output_cost_per_token", sources) or _pick_float(
        "completion_cost_per_token", sources
    )
    cache_read: Final = _pick_float("cache_read_input_token_cost", sources)
    req_cost: Final = _pick_float("input_cost_per_request", sources)
    return CatalogPricingInfo(
        prompt=prompt,
        completion=completion,
        input_cache_read=cache_read,
        request=req_cost,
        prompt_per_1m=_per_1m(prompt),
        completion_per_1m=_per_1m(completion),
        currency="USD",
    )


def resolve_deployment_capabilities(
    deployment: Mapping[str, object],
) -> tuple[CatalogCapabilitiesInfo, tuple[str, ...], int | None, int | None, str]:
    _, model_info, litellm_params = deployment_mapping_sources(deployment)
    model_group: Final = _pick_str("model_name", (deployment,)) or _pick_str("model", (litellm_params, deployment))
    upstream_model: Final = _pick_str("model", (litellm_params, deployment))
    provider: Final = resolve_deployment_provider(deployment)
    cost_entry: Final = _cost_map_entry(upstream_model, model_group)
    sources: Final = (model_info, litellm_params, deployment, cost_entry)

    probe_model: Final = upstream_model or model_group
    probe_provider: Final = provider if provider != "unknown" else None

    fn_call: Final = bool(
        _pick_bool("supports_function_calling", sources, None)
        if _pick_bool("supports_function_calling", sources, None) is not None
        else (litellm.supports_function_calling(model=probe_model) if probe_model else False)
    )
    parallel_fn: Final = bool(_pick_bool("supports_parallel_function_calling", sources, False))
    resp_schema: Final = bool(
        _pick_bool("supports_response_schema", sources, None)
        if _pick_bool("supports_response_schema", sources, None) is not None
        else (
            litellm.supports_response_schema(model=probe_model, custom_llm_provider=probe_provider)
            if probe_model
            else False
        )
    )
    vision: Final = bool(
        _pick_bool("supports_vision", sources, None)
        if _pick_bool("supports_vision", sources, None) is not None
        else (litellm.supports_vision(model=probe_model) if probe_model else False)
    )
    reasoning: Final = bool(
        _pick_bool("supports_reasoning", sources, None)
        if _pick_bool("supports_reasoning", sources, None) is not None
        else (
            litellm.supports_reasoning(model=probe_model, custom_llm_provider=probe_provider) if probe_model else False
        )
    )
    prompt_cache: Final = bool(_pick_bool("supports_prompt_caching", sources, False))

    max_input: Final = (
        _pick_int("max_input_tokens", sources)
        or _pick_int("max_tokens", sources)
        or _pick_int("context_length", sources)
    )
    max_output: Final = _pick_int("max_output_tokens", sources) or _pick_int("max_completion_tokens", sources)
    mode: Final = _pick_str("mode", sources) or "chat"

    explicit_params: Final = _pick_str_tuple("supported_parameters", (model_info, litellm_params, deployment))
    supported_params: Final[tuple[str, ...]] = (
        tuple(sorted({p.lower() for p in explicit_params}))
        if explicit_params
        else _derive_supported_params(
            probe_model=probe_model,
            probe_provider=probe_provider,
            fn_call=fn_call,
            resp_schema=resp_schema,
            reasoning=reasoning,
        )
    )

    caps: Final = CatalogCapabilitiesInfo(
        supports_function_calling=fn_call,
        supports_parallel_function_calling=parallel_fn,
        supports_response_schema=resp_schema,
        supports_vision=vision,
        supports_reasoning=reasoning,
        supports_prompt_caching=prompt_cache,
    )
    return caps, supported_params, max_input, max_output, mode


def _derive_supported_params(
    *,
    probe_model: str,
    probe_provider: str | None,
    fn_call: bool,
    resp_schema: bool,
    reasoning: bool,
) -> tuple[str, ...]:
    litellm_obj: Final[object] = litellm
    raw_params_obj: Final[object] = (
        litellm_obj.get_supported_openai_params(model=probe_model, custom_llm_provider=probe_provider)
        if probe_model and has_attributes(litellm_obj, _HasSupportedOpenAIParams, "get_supported_openai_params")
        else None
    )
    raw_supported: Final[Sequence[object]] = as_object_list(raw_params_obj) or ()
    base_params: Final = frozenset(str(p).strip().lower() for p in raw_supported if str(p).strip())
    extras: Final = (
        (("tools", "tool_choice") if fn_call else ())
        + (("response_format", "structured_outputs") if resp_schema else ())
        + (("reasoning",) if reasoning else ())
    )
    return tuple(sorted(base_params | frozenset(extras)))


def raw_router_deployments(llm_router: object, fallback_model_list: object = None) -> tuple[Mapping[str, object], ...]:
    if llm_router is not None:
        reg_fn: Final[object] = getattr(llm_router, "registry", None)
        if callable(reg_fn):
            reg_obj: Final[object] = reg_fn()
            all_fn: Final[object] = getattr(reg_obj, "all", None)
            if callable(all_fn):
                parsed_reg: Final = tuple(
                    reg_item for dep in object_items(all_fn()) if (reg_item := as_str_mapping(dep)) is not None
                )
                if parsed_reg:
                    return parsed_reg
        get_list_fn: Final = getattr(llm_router, "get_model_list", None)
        raw_list: Final[object] = get_list_fn() if callable(get_list_fn) else getattr(llm_router, "model_list", None)
        parsed: Final = tuple(item for dep in object_items(raw_list) if (item := as_str_mapping(dep)) is not None)
        if parsed:
            return parsed
    if fallback_model_list is not None:
        return tuple(
            item_fb for dep in object_items(fallback_model_list) if (item_fb := as_str_mapping(dep)) is not None
        )
    return ()


def deployment_is_blocked(llm_router: object, dep: Mapping[str, object]) -> bool:
    if llm_router is None or not has_attributes(llm_router, _HasHealthReader, "health"):
        return False
    health_obj: Final = llm_router.health()
    if has_attributes(health_obj, _HasHealthBlockedChecks, "is_blocked"):
        try:
            if health_obj.is_blocked(dep):
                return True
        except Exception as exc:  # noqa: BLE001  # defense-in-depth if health helper rejects dict shape
            verbose_proxy_logger.debug("catalog health is_blocked probe skipped: %s", exc)
    _, model_info, _ = deployment_mapping_sources(dep)
    return _pick_bool("blocked", (model_info, dep), False) is True


def deployment_in_cooldown(llm_router: object, dep: Mapping[str, object]) -> bool:
    if llm_router is None or not has_attributes(llm_router, _HasCooldownChecks, "is_model_in_cooldown"):
        return False
    _, model_info, _ = deployment_mapping_sources(dep)
    dep_id: Final = _pick_str("id", (model_info, dep))
    if not dep_id:
        return False
    try:
        return bool(llm_router.is_model_in_cooldown(dep_id))
    except Exception:  # noqa: BLE001  # keep catalog endpoint resilient
        return False


def _deployment_is_public(dep: Mapping[str, object]) -> bool:
    _, model_info, litellm_params = deployment_mapping_sources(dep)
    sources: Final = (model_info, litellm_params, dep)
    if _pick_bool("public_catalog", sources, True) is False:
        return False
    if _pick_bool("discoverable", sources, True) is False:
        return False
    return not inspect_private_endpoint(dep).is_private


def _deployment_team_allows(dep: Mapping[str, object], effective_team_id: str | None) -> bool:
    ok, _ = can_workspace_access_deployment(dep, caller_workspace_id=effective_team_id, for_catalog_view=True)
    return ok


def _build_endpoint_summary(dep: Mapping[str, object], *, in_cooldown: bool) -> CatalogEndpointSummary:
    _, model_info, litellm_params = deployment_mapping_sources(dep)
    caps, supported_params, ctx_len, max_out, _ = resolve_deployment_capabilities(dep)
    _ = caps
    ret_cat, no_ret_ok, tool_ret_ok, data_coll = inspect_endpoint_retention(dep)
    quant: Final = _pick_str("quantization", (model_info, litellm_params, dep)) or None
    pricing: Final = resolve_deployment_pricing(dep)
    region: Final = resolve_deployment_region(dep)
    priv: Final = inspect_private_endpoint(dep)
    ws_id: Final = sorted(priv.owner_workspaces)[0] if priv.owner_workspaces else None
    return CatalogEndpointSummary(
        provider=resolve_deployment_provider(dep),
        region=region,
        retention_category=ret_cat,
        no_retention_verified=no_ret_ok,
        tool_retention_verified=tool_ret_ok,
        data_collection=data_coll,
        quantization=quant,
        context_length=ctx_len,
        max_completion_tokens=max_out,
        supported_parameters=supported_params,
        pricing=pricing,
        status="cooldown" if in_cooldown else "active",
        jurisdiction=infer_jurisdiction(region),
        private_endpoint=priv.is_private,
        endpoint_kind=priv.endpoint_kind,
        workspace_id=ws_id,
    )


def _merge_architecture(caps_list: Sequence[CatalogCapabilitiesInfo], modes: Sequence[str]) -> CatalogArchitectureInfo:
    has_vision: Final = any(c.supports_vision for c in caps_list)
    mode_val: Final = modes[0] if modes else "chat"
    if mode_val == "image_generation":
        return CatalogArchitectureInfo(
            modality="text->image",
            input_modalities=("text",),
            output_modalities=("image",),
        )
    if has_vision:
        return CatalogArchitectureInfo(
            modality="text+image->text",
            input_modalities=("text", "image"),
            output_modalities=("text",),
        )
    return CatalogArchitectureInfo()


def _aggregate_model_entry(
    model_name: str, deployments: Sequence[Mapping[str, object]], *, llm_router: object
) -> CatalogModelEntry:
    endpoints: Final = tuple(
        _build_endpoint_summary(dep, in_cooldown=deployment_in_cooldown(llm_router, dep)) for dep in deployments
    )
    cap_tuples: Final = tuple(resolve_deployment_capabilities(dep) for dep in deployments)
    caps_only: Final = tuple(item[0] for item in cap_tuples)
    modes: Final = tuple(item[4] for item in cap_tuples)

    merged_caps: Final = CatalogCapabilitiesInfo(
        supports_function_calling=any(c.supports_function_calling for c in caps_only),
        supports_parallel_function_calling=any(c.supports_parallel_function_calling for c in caps_only),
        supports_response_schema=any(c.supports_response_schema for c in caps_only),
        supports_vision=any(c.supports_vision for c in caps_only),
        supports_reasoning=any(c.supports_reasoning for c in caps_only),
        supports_prompt_caching=any(c.supports_prompt_caching for c in caps_only),
    )

    union_params: Final = tuple(sorted(frozenset(chain.from_iterable(item[1] for item in cap_tuples))))
    ctx_lengths: Final = tuple(ep.context_length for ep in endpoints if ep.context_length is not None)
    out_limits: Final = tuple(ep.max_completion_tokens for ep in endpoints if ep.max_completion_tokens is not None)
    prompts: Final = tuple(ep.pricing.prompt for ep in endpoints if ep.pricing.prompt is not None)
    completions: Final = tuple(ep.pricing.completion for ep in endpoints if ep.pricing.completion is not None)
    caches: Final = tuple(ep.pricing.input_cache_read for ep in endpoints if ep.pricing.input_cache_read is not None)
    requests: Final = tuple(ep.pricing.request for ep in endpoints if ep.pricing.request is not None)

    min_prompt: Final = min(prompts) if prompts else None
    min_completion: Final = min(completions) if completions else None
    agg_pricing: Final = CatalogPricingInfo(
        prompt=min_prompt,
        completion=min_completion,
        input_cache_read=min(caches) if caches else None,
        request=min(requests) if requests else None,
        prompt_per_1m=_per_1m(min_prompt),
        completion_per_1m=_per_1m(min_completion),
        currency="USD",
    )

    first_dep_sources: Final = deployment_mapping_sources(deployments[0])[1:] if deployments else (None, None)
    resolves_to: Final = _pick_str("resolves_to", first_dep_sources) or _pick_str("pinned_version", first_dep_sources)
    is_latest: Final = bool(
        model_name.endswith((":latest", "-latest"))
        or _pick_bool("is_latest_alias", first_dep_sources, False) is True
        or bool(resolves_to)
    )
    return CatalogModelEntry(
        id=model_name,
        name=model_name,
        mode=modes[0] if modes else "chat",
        context_length=max(ctx_lengths) if ctx_lengths else None,
        max_completion_tokens=max(out_limits) if out_limits else None,
        pricing=agg_pricing,
        architecture=_merge_architecture(caps_only, modes),
        capabilities=merged_caps,
        supported_parameters=union_params,
        endpoints=endpoints,
        is_latest_alias=is_latest,
        resolves_to=resolves_to or None,
    )


def _group_deployments_by_model(
    deployments: Iterable[Mapping[str, object]],
) -> dict[str, list[Mapping[str, object]]]:  # mutable-ok: groups deployments by model_name
    grouped: Final[dict[str, list[Mapping[str, object]]]] = {}  # mutable-ok: groups deployments by model_name
    for dep in deployments:
        _, _, litellm_params = deployment_mapping_sources(dep)
        name = _pick_str("model_name", (dep,)) or _pick_str("model", (litellm_params, dep))
        if not name:
            continue
        grouped.setdefault(name, []).append(dep)
    return grouped


def compute_catalog_and_pricing_versions(entries: Sequence[CatalogModelEntry]) -> tuple[str, str]:
    ordered: Final = sorted(entries, key=lambda item: item.id)
    pricing_payload: Final = [
        {
            "id": entry.id,
            "pricing": entry.pricing.model_dump(mode="json"),
            "endpoint_pricing": [
                {"provider": ep.provider, "pricing": ep.pricing.model_dump(mode="json")} for ep in entry.endpoints
            ],
        }
        for entry in ordered
    ]
    full_payload: Final = [entry.model_dump(mode="json") for entry in ordered]
    price_digest: Final = hashlib.sha256(json.dumps(pricing_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    cat_digest: Final = hashlib.sha256(json.dumps(full_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"cat-v1-{cat_digest}", f"price-v1-{price_digest}"


def resolve_live_catalog_versions(llm_router: object, fallback_model_list: object = None) -> tuple[str, str]:
    raw: Final = raw_router_deployments(llm_router, fallback_model_list)
    active: Final = tuple(dep for dep in raw if not deployment_is_blocked(llm_router, dep))
    grouped: Final = _group_deployments_by_model(active)
    entries: Final = tuple(
        _aggregate_model_entry(name, deps, llm_router=llm_router) for name, deps in sorted(grouped.items())
    )
    return compute_catalog_and_pricing_versions(entries)


def build_public_catalog_response(
    llm_router: object,
    general_settings: object = None,
    fallback_model_list: object = None,
) -> CatalogModelsResponse:
    _ = general_settings
    raw: Final = raw_router_deployments(llm_router, fallback_model_list)
    public_deps: Final = tuple(
        dep for dep in raw if not deployment_is_blocked(llm_router, dep) and _deployment_is_public(dep)
    )
    grouped: Final = _group_deployments_by_model(public_deps)
    entries: Final = tuple(
        _aggregate_model_entry(name, deps, llm_router=llm_router) for name, deps in sorted(grouped.items())
    )
    cat_ver, price_ver = compute_catalog_and_pricing_versions(entries)
    return CatalogModelsResponse(
        view="public",
        catalog_version=cat_ver,
        pricing_version=price_ver,
        data=entries,
    )


def user_key_models(user_api_key_dict: UserAPIKeyAuth) -> tuple[str, ...]:
    """Return configured allowed model patterns from a UserAPIKeyAuth object safely."""
    raw_models: Final[object] = getattr(user_api_key_dict, "models", None)
    return tuple(str(m) for m in object_items(raw_models) if str(m))


def caller_allows_model(
    model_name: str,
    *,
    user_api_key_dict: UserAPIKeyAuth,
    team_models: Sequence[str],
    is_admin: bool,
) -> bool:
    key_models: Final[tuple[str, ...]] = user_key_models(user_api_key_dict)
    wildcard_markers: Final = {"all-proxy-models", "all-team-models"}

    if not key_models:
        if is_admin:
            return True
        if team_models and not (wildcard_markers & set(team_models)):
            return model_name in team_models
        return True

    if "all-proxy-models" in key_models:
        return True
    if "all-team-models" in key_models:
        if not team_models or "all-proxy-models" in team_models or "all-team-models" in team_models:
            return True
        return model_name in team_models
    return model_name in key_models


def build_callable_catalog_response(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: object,
    general_settings: object = None,
    fallback_model_list: object = None,
    team_id: str | None = None,
    include_dedicated_routers: bool = False,
) -> CatalogModelsResponse:
    gs_map: Final = as_str_mapping(general_settings)
    effective_team_id, is_admin = resolve_authenticated_workspace_id(
        user_api_key_dict,
        fallback_team_id=team_id,
    )
    team_models_list: Final = list(getattr(user_api_key_dict, "team_models", None) or ())

    raw: Final = raw_router_deployments(llm_router, fallback_model_list)
    active_deps: Final = tuple(dep for dep in raw if not deployment_is_blocked(llm_router, dep))
    version_scope_deps: Final = tuple(
        dep
        for dep in active_deps
        if _deployment_is_public(dep)
        or (effective_team_id is not None and _deployment_team_allows(dep, effective_team_id))
    )
    scoped_grouped: Final = _group_deployments_by_model(version_scope_deps)
    version_entries: Final = tuple(
        _aggregate_model_entry(name, deps, llm_router=llm_router) for name, deps in sorted(scoped_grouped.items())
    )
    cat_ver, price_ver = compute_catalog_and_pricing_versions(version_entries)

    callable_deps: Final = tuple(dep for dep in active_deps if _deployment_team_allows(dep, effective_team_id))
    grouped: Final = _group_deployments_by_model(callable_deps)
    visible_entries: Final = list(
        _aggregate_model_entry(name, deps, llm_router=llm_router)
        for name, deps in sorted(grouped.items())
        if caller_allows_model(
            name,
            user_api_key_dict=user_api_key_dict,
            team_models=team_models_list,
            is_admin=is_admin,
        )
    )
    should_include_routers: Final = include_dedicated_routers or bool(
        gs_map is not None
        and (gs_map.get("include_dedicated_routers_in_catalog") is True or gs_map.get("dedicated_routers") is not None)
    )
    if should_include_routers:
        from .dedicated_routers import list_callable_dedicated_router_entries

        router_entries: Final = list_callable_dedicated_router_entries(
            llm_router=llm_router,
            general_settings=gs_map,
            user_api_key_dict=user_api_key_dict,
            caller_workspace_id=effective_team_id,
            is_admin=is_admin,
        )
        seen_ids: Final = {entry.id for entry in visible_entries}
        for r_entry in router_entries:
            if r_entry.id not in seen_ids:
                visible_entries.append(r_entry)

    return CatalogModelsResponse(
        view="callable",
        catalog_version=cat_ver,
        pricing_version=price_ver,
        data=tuple(visible_entries),
    )
