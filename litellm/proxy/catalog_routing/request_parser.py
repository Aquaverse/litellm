from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal
from uuid import uuid4

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth

from .catalog_builder import resolve_live_catalog_versions
from .models import (
    MaxPriceSpec,
    ParsedCatalogRoutingSpec,
    ProviderRoutingPreferences,
    raise_catalog_routing_http_error,
)

_ALLOWED_PROVIDER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "order",
        "only",
        "ignore",
        "exclude",
        "allow",
        "allow_fallbacks",
        "require_parameters",
        "max_price",
        "zdr",
        "no_retention",
        "retention_policy",
        "data_collection",
        "quantizations",
        "sort",
    }
)
_ALLOWED_MAX_PRICE_KEYS: Final[frozenset[str]] = frozenset(
    {"prompt", "completion", "request", "prompt_per_token", "completion_per_token"}
)
_ALLOWED_SORT_VALUES: Final[frozenset[str]] = frozenset({"price", "latency", "throughput"})
_TRUE_STRINGS: Final[frozenset[str]] = frozenset({"true", "1", "yes"})
_FALSE_STRINGS: Final[frozenset[str]] = frozenset({"false", "0", "no"})


def _is_truthy(val: object) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low: Final = val.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return None


def _validate_model_list(raw: object, *, field_name: str, allow_empty: bool) -> tuple[str, ...]:
    items: Final = as_object_list(raw)
    if items is None:
        raise_catalog_routing_http_error(
            code="invalid_model_fallback_list",
            message=f"Parameter '{field_name}' must be a JSON array of model identifiers",
            param=field_name,
        )
    if not items and not allow_empty:
        raise_catalog_routing_http_error(
            code="invalid_model_fallback_list",
            message=f"Parameter '{field_name}' must contain at least one model",
            param=field_name,
        )
    cleaned: Final[list[str]] = []  # mutable-ok: collects validated model strings in order
    for idx, entry in enumerate(items):
        if not isinstance(entry, str) or not entry.strip():
            raise_catalog_routing_http_error(
                code="invalid_model_fallback_list",
                message=f"Parameter '{field_name}[{idx}]' must be a non-empty string",
                param=field_name,
            )
        val = entry.strip()
        if "\n" in val or "\r" in val or val.startswith(("http://", "https://")):
            raise_catalog_routing_http_error(
                code="invalid_model_fallback_list",
                message=f"Parameter '{field_name}[{idx}]' is not a valid model identifier",
                param=field_name,
            )
        cleaned.append(val)
    return tuple(cleaned)


def _merge_field_from_body_and_extra(
    data: Mapping[str, object], extra: Mapping[str, object] | None, field: str
) -> object:
    top_has: Final = field in data and data.get(field) is not None
    extra_has: Final = extra is not None and field in extra and extra.get(field) is not None
    if top_has and extra_has:
        assert extra is not None
        if data.get(field) != extra.get(field):
            err_code: Final = (
                "conflicting_provider_preferences" if field == "provider" else "conflicting_fallback_parameters"
            )
            raise_catalog_routing_http_error(
                code=err_code,
                message=f"Conflicting values supplied for '{field}' at top level and extra_body",
                param=field,
            )
    if top_has:
        return data.get(field)
    if extra_has:
        assert extra is not None
        return extra.get(field)
    return None


def precheck_request_catalog_routing_raw_body(data: object) -> None:
    if not is_str_keyed_dict(data):
        return
    extra: Final = as_str_mapping(data.get("extra_body"))
    models_raw: Final = _merge_field_from_body_and_extra(data, extra, "models")
    fallback_models_raw: Final = _merge_field_from_body_and_extra(data, extra, "fallback_models")
    provider_raw: Final = _merge_field_from_body_and_extra(data, extra, "provider")
    has_explicit_fallbacks: Final = data.get("fallbacks") is not None

    if models_raw is not None and fallback_models_raw is not None:
        raise_catalog_routing_http_error(
            code="conflicting_fallback_parameters",
            message="Conflicting parameters 'models' and 'fallback_models' cannot both be set on one request",
            param="models",
        )
    if has_explicit_fallbacks and (models_raw is not None or fallback_models_raw is not None):
        raise_catalog_routing_http_error(
            code="conflicting_fallback_parameters",
            message="Conflicting parameters 'fallbacks' and 'models'/'fallback_models' cannot both be set",
            param="fallbacks",
        )

    if models_raw is not None:
        parsed_models: Final = _validate_model_list(models_raw, field_name="models", allow_empty=False)
        existing_model: Final = data.get("model")
        if not isinstance(existing_model, str) or not existing_model.strip():
            data["model"] = parsed_models[0]  # rebind-ok: promotes models[0] before auth checks
    elif fallback_models_raw is not None:
        _ = _validate_model_list(fallback_models_raw, field_name="fallback_models", allow_empty=True)
        existing_model_fb: Final = data.get("model")
        if not isinstance(existing_model_fb, str) or not existing_model_fb.strip():
            raise_catalog_routing_http_error(
                code="invalid_model_fallback_list",
                message="Parameter 'fallback_models' requires a primary 'model'",
                param="model",
            )

    data["_raw_catalog_routing_inputs"] = {  # rebind-ok: preserves raw request inputs across hooks
        "models": models_raw,
        "fallback_models": fallback_models_raw,
        "provider": provider_raw,
    }


def _parse_str_tuple_field(raw: object, *, param: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    items: Final = as_object_list(raw)
    if items is None:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message=f"Provider preference '{param}' must be a list of strings",
            param=param,
        )
    out: Final[list[str]] = []  # mutable-ok: builds normalized slug list
    for entry in items:
        if not isinstance(entry, str) or not entry.strip():
            raise_catalog_routing_http_error(
                code="invalid_provider_preferences",
                message=f"Provider preference '{param}' entries must be non-empty strings",
                param=param,
            )
        out.append(entry.strip().lower())
    return tuple(out)


def _parse_max_price(raw: object) -> MaxPriceSpec | None:
    if raw is None:
        return None
    mp_map: Final = as_str_mapping(raw)
    if mp_map is None:
        raise_catalog_routing_http_error(
            code="invalid_provider_max_price",
            message="Parameter 'provider.max_price' must be a JSON object",
            param="provider.max_price",
        )
    unknown: Final = tuple(sorted(k for k in mp_map if k not in _ALLOWED_MAX_PRICE_KEYS))
    if unknown:
        raise_catalog_routing_http_error(
            code="invalid_provider_max_price",
            message=f"Unsupported field '{unknown[0]}' in 'provider.max_price'",
            param=f"provider.max_price.{unknown[0]}",
        )

    def _num(key: str) -> float | None:
        val: Final = mp_map.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise_catalog_routing_http_error(
                code="invalid_provider_max_price",
                message=f"Field 'provider.max_price.{key}' must be a non-negative number",
                param=f"provider.max_price.{key}",
            )
        num_val: Final = float(val)
        if num_val < 0:
            raise_catalog_routing_http_error(
                code="invalid_provider_max_price",
                message=f"Field 'provider.max_price.{key}' cannot be negative",
                param=f"provider.max_price.{key}",
            )
        return num_val

    prompt_1m: Final = _num("prompt")
    prompt_tok: Final = _num("prompt_per_token")
    comp_1m: Final = _num("completion")
    comp_tok: Final = _num("completion_per_token")
    req_cost: Final = _num("request")

    resolved_prompt: Final = (
        prompt_1m if prompt_1m is not None else (round(prompt_tok * 1_000_000.0, 6) if prompt_tok is not None else None)
    )
    resolved_comp: Final = (
        comp_1m if comp_1m is not None else (round(comp_tok * 1_000_000.0, 6) if comp_tok is not None else None)
    )
    return MaxPriceSpec(
        prompt_per_1m=resolved_prompt,
        completion_per_1m=resolved_comp,
        request_cost=req_cost,
    )


def _is_protected_routing_mode(
    data: Mapping[str, object],
    prefs_map: Mapping[str, object] | None,
    general_settings: Mapping[str, object] | None,
) -> bool:
    if general_settings is not None and general_settings.get("protected_routing_mode") is True:
        return True
    meta: Final = as_str_mapping(data.get("metadata"))
    meta_policy: Final = as_str_mapping(meta.get("privacy_policy")) if meta is not None else None
    top_policy: Final = as_str_mapping(data.get("privacy_policy"))
    for src in (prefs_map, meta_policy, top_policy, meta, data):
        if src is None:
            continue
        for flag in ("no_retention", "local_only", "require_privacy_authorization", "pii_replace", "protected_mode"):
            if _is_truthy(src.get(flag)) is True:
                return True
        ret_pol = str(src.get("retention_policy") or "").strip().lower()
        if ret_pol == "no_retention":
            return True
    return meta_policy is not None or top_policy is not None


def _parse_data_collection(dc_raw: object) -> Literal["allow", "deny"] | None:
    if dc_raw is None:
        return None
    dc_str: Final = str(dc_raw).strip().lower()
    if dc_str not in {"allow", "deny"}:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message="Field 'provider.data_collection' must be 'allow' or 'deny'",
            param="provider.data_collection",
        )
    return "deny" if dc_str == "deny" else "allow"


def _parse_sort_value(sort_raw: object) -> Literal["price", "latency", "throughput"] | None:
    if sort_raw is None:
        return None
    sort_str: Final = str(sort_raw).strip().lower()
    if sort_str not in _ALLOWED_SORT_VALUES:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message="Field 'provider.sort' must be 'price', 'latency', or 'throughput'",
            param="provider.sort",
        )
    return "price" if sort_str == "price" else ("latency" if sort_str == "latency" else "throughput")


def _parse_provider_preferences(
    raw: object,
    *,
    data: Mapping[str, object],
    general_settings: Mapping[str, object] | None,
) -> tuple[ProviderRoutingPreferences, tuple[str, ...]]:
    adapted: Final[list[str]] = []  # mutable-ok: tracks explicit legacy field adaptations
    if raw is None:
        return ProviderRoutingPreferences(require_parameters=True), ()
    pmap: Final = as_str_mapping(raw)
    if pmap is None:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message="Parameter 'provider' must be a JSON object",
            param="provider",
        )
    unknown: Final = tuple(sorted(k for k in pmap if k not in _ALLOWED_PROVIDER_KEYS))
    if unknown:
        raise_catalog_routing_http_error(
            code="unsupported_provider_field",
            message=f"Unsupported provider routing field '{unknown[0]}'",
            param=f"provider.{unknown[0]}",
        )

    if "exclude" in pmap and "ignore" in pmap:
        raise_catalog_routing_http_error(
            code="conflicting_provider_preferences",
            message="Conflicting fields 'provider.exclude' and 'provider.ignore' cannot both be set",
            param="provider.ignore",
        )
    if "allow" in pmap and "only" in pmap:
        raise_catalog_routing_http_error(
            code="conflicting_provider_preferences",
            message="Conflicting fields 'provider.allow' and 'provider.only' cannot both be set",
            param="provider.only",
        )

    ignore_raw: Final = pmap.get("ignore") if "ignore" in pmap else pmap.get("exclude")
    if "exclude" in pmap:
        adapted.append("provider.exclude->provider.ignore")
    only_raw: Final = pmap.get("only") if "only" in pmap else pmap.get("allow")
    if "allow" in pmap:
        adapted.append("provider.allow->provider.only")

    order: Final = _parse_str_tuple_field(pmap.get("order"), param="provider.order")
    only: Final = frozenset(_parse_str_tuple_field(only_raw, param="provider.only"))
    ignore: Final = frozenset(_parse_str_tuple_field(ignore_raw, param="provider.ignore"))
    quantizations: Final = frozenset(_parse_str_tuple_field(pmap.get("quantizations"), param="provider.quantizations"))

    allow_fb_parsed: Final = _is_truthy(pmap.get("allow_fallbacks")) if "allow_fallbacks" in pmap else True
    if allow_fb_parsed is None:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message="Field 'provider.allow_fallbacks' must be a boolean",
            param="provider.allow_fallbacks",
        )

    req_params_raw: Final = pmap.get("require_parameters")
    req_params_val: Final = _is_truthy(req_params_raw) if "require_parameters" in pmap else True
    if req_params_val is None:
        raise_catalog_routing_http_error(
            code="invalid_provider_preferences",
            message="Field 'provider.require_parameters' must be a boolean",
            param="provider.require_parameters",
        )
    if req_params_val is False and _is_protected_routing_mode(data, pmap, general_settings):
        raise_catalog_routing_http_error(
            code="protected_mode_requires_parameters",
            message="Disabling 'provider.require_parameters' is prohibited in protected routing mode",
            param="provider.require_parameters",
        )

    zdr_val: Final = (_is_truthy(pmap.get("zdr")) is True) if "zdr" in pmap else False
    no_ret_val: Final = (
        _is_truthy(pmap.get("no_retention")) is True
        or str(pmap.get("retention_policy") or "").strip().lower() == "no_retention"
    )
    if "retention_policy" in pmap:
        adapted.append("provider.retention_policy->provider.no_retention")

    data_collection: Final = _parse_data_collection(pmap.get("data_collection"))
    sort_val: Final = _parse_sort_value(pmap.get("sort"))

    max_price: Final = _parse_max_price(pmap.get("max_price"))
    return (
        ProviderRoutingPreferences(
            order=order,
            only=only,
            ignore=ignore,
            allow_fallbacks=allow_fb_parsed,
            require_parameters=req_params_val,
            max_price=max_price,
            zdr=zdr_val,
            no_retention=no_ret_val,
            data_collection=data_collection,
            quantizations=quantizations,
            sort=sort_val,
        ),
        tuple(adapted),
    )


def _request_has_vision(data: Mapping[str, object]) -> bool:
    for key in ("messages", "input"):
        raw_seq = as_object_list(data.get(key)) or ()
        for item in raw_seq:
            item_map = as_str_mapping(item)
            if item_map is None:
                continue
            for part in as_object_list(item_map.get("content")) or ():
                part_map = as_str_mapping(part)
                if part_map is not None and str(part_map.get("type") or "").lower() in {"image_url", "input_image"}:
                    return True
    return False


def _detect_request_requirements(
    route_type: str, data: Mapping[str, object]
) -> tuple[frozenset[str], bool, bool, bool, bool]:
    req_params: Final[set[str]] = set()  # mutable-ok: collects active parameter names
    if data.get("stream") is True:
        req_params.add("stream")

    tools_raw: Final = as_object_list(data.get("tools"))
    requires_tools: Final = bool(tools_raw) or data.get("tool_choice") is not None
    if requires_tools:
        req_params.add("tools")
    if data.get("tool_choice") is not None:
        req_params.add("tool_choice")

    resp_fmt: Final = as_str_mapping(data.get("response_format"))
    text_cfg: Final = as_str_mapping(data.get("text"))
    text_fmt: Final = as_str_mapping(text_cfg.get("format")) if text_cfg is not None else None
    schema_fmt: Final = resp_fmt if route_type == "acompletion" else (text_fmt or resp_fmt)
    requires_schema: Final = (
        schema_fmt is not None and str(schema_fmt.get("type") or "").strip().lower() == "json_schema"
    )
    if requires_schema:
        req_params.update({"response_format", "structured_outputs"})
    elif resp_fmt is not None:
        req_params.add("response_format")

    requires_reasoning: Final = (
        data.get("reasoning") is not None
        or data.get("reasoning_effort") is not None
        or data.get("thinking") is not None
    )
    if requires_reasoning:
        req_params.add("reasoning")

    return frozenset(req_params), requires_tools, requires_schema, requires_reasoning, _request_has_vision(data)


def _resolve_policy_version(
    data: Mapping[str, object], general_settings: Mapping[str, object] | None, fallback: str
) -> str:
    meta: Final = as_str_mapping(data.get("metadata"))
    for candidate in (
        as_str_mapping(meta.get("tenant_privacy_policy")) if meta is not None else None,
        as_str_mapping(meta.get("privacy_policy")) if meta is not None else None,
        meta,
        as_str_mapping(data.get("privacy_policy")),
        general_settings,
    ):
        if candidate is not None:
            ver = candidate.get("policy_version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
    return fallback


async def _authorize_candidate_models(
    *,
    models_to_check: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth | None,
    llm_router: object,
) -> None:
    if user_api_key_dict is None or not models_to_check:
        return
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    for model_name in dict.fromkeys(models_to_check):
        await can_key_call_resolved_model(
            model=model_name,
            llm_model_list=None,
            valid_token=user_api_key_dict,
            llm_router=llm_router,  # pyright: ignore[reportArgumentType]  # duck-typed router accepted
        )


def _resolve_primary_and_fallbacks(
    *,
    current_model: str,
    models_raw: object,
    fb_models_raw: object,
    exclude_primary_from_all: bool,
) -> tuple[str, tuple[str, ...], bool]:
    if models_raw is not None:
        seq: Final = _validate_model_list(models_raw, field_name="models", allow_empty=False)
        primary: Final = current_model or seq[0]
        source: Final = seq if exclude_primary_from_all else seq[1:]
        return primary, tuple(m for m in source if m != primary), False
    if fb_models_raw is not None:
        fbs: Final = _validate_model_list(fb_models_raw, field_name="fallback_models", allow_empty=True)
        return current_model, tuple(m for m in fbs if m != current_model) if exclude_primary_from_all else fbs, True
    return current_model, (), False


def parse_catalog_routing_spec_from_kwargs(
    kwargs: Mapping[str, object],
    *,
    route_type: str = "acompletion",
    general_settings: object = None,
    llm_router: object = None,
) -> ParsedCatalogRoutingSpec | None:
    meta: Final = as_str_mapping(kwargs.get("metadata"))
    if meta is not None:
        existing: Final = meta.get("_catalog_routing_spec")
        if isinstance(existing, ParsedCatalogRoutingSpec):
            return existing

    extra: Final = as_str_mapping(kwargs.get("extra_body"))
    provider_raw: Final = (
        kwargs.get("provider")
        if kwargs.get("provider") is not None
        else (extra.get("provider") if extra is not None else None)
    )
    models_raw: Final = (
        kwargs.get("models")
        if kwargs.get("models") is not None
        else (extra.get("models") if extra is not None else None)
    )
    fallback_models_raw: Final = (
        kwargs.get("fallback_models")
        if kwargs.get("fallback_models") is not None
        else (extra.get("fallback_models") if extra is not None else None)
    )
    if provider_raw is None and models_raw is None and fallback_models_raw is None:
        return None

    gs_map: Final = as_str_mapping(general_settings)
    prefs, adapted_prefs = _parse_provider_preferences(provider_raw, data=kwargs, general_settings=gs_map)
    primary_model, fb_models, adapted_fb = _resolve_primary_and_fallbacks(
        current_model=str(kwargs.get("model") or "").strip(),
        models_raw=models_raw,
        fb_models_raw=fallback_models_raw,
        exclude_primary_from_all=False,
    )
    adapted: Final = (*adapted_prefs, "fallback_models->models") if adapted_fb else adapted_prefs

    req_params, req_tools, req_schema, req_reasoning, req_vision = _detect_request_requirements(route_type, kwargs)
    cat_ver, price_ver = resolve_live_catalog_versions(llm_router)
    policy_ver: Final = _resolve_policy_version(kwargs, gs_map, cat_ver)
    req_id: Final = str(
        (meta.get("_catalog_routing_request_id") if meta is not None else None)
        or kwargs.get("litellm_call_id")
        or uuid4().hex
    )
    return ParsedCatalogRoutingSpec(
        routing_request_id=req_id,
        primary_model=primary_model,
        fallback_models=fb_models,
        provider_preferences=prefs,
        required_parameters=req_params,
        requires_tools=req_tools,
        requires_response_schema=req_schema,
        requires_reasoning=req_reasoning,
        requires_vision=req_vision,
        adapted_legacy_fields=tuple(adapted),
        catalog_version=cat_ver,
        pricing_version=price_ver,
        policy_version=policy_ver,
        explicit_catalog_routing=True,
    )


async def prepare_catalog_routing_request(
    *,
    route_type: str,
    data: object,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    llm_router: object = None,
    general_settings: object = None,
    headers: object = None,
) -> ParsedCatalogRoutingSpec | None:
    _ = headers
    if not is_str_keyed_dict(data):
        return None
    if "_raw_catalog_routing_inputs" not in data:
        precheck_request_catalog_routing_raw_body(data)

    raw_inputs: Final = as_str_mapping(data.pop("_raw_catalog_routing_inputs", None)) or {}
    extra: Final = as_str_mapping(data.get("extra_body"))
    provider_raw: Final = raw_inputs.get("provider") if raw_inputs.get("provider") is not None else data.get("provider")
    models_raw: Final = raw_inputs.get("models") if raw_inputs.get("models") is not None else data.get("models")
    fb_models_raw: Final = (
        raw_inputs.get("fallback_models")
        if raw_inputs.get("fallback_models") is not None
        else data.get("fallback_models")
    )
    explicit: Final = provider_raw is not None or models_raw is not None or fb_models_raw is not None

    gs_map: Final = as_str_mapping(general_settings)
    prefs, adapted_prefs = _parse_provider_preferences(provider_raw, data=data, general_settings=gs_map)
    primary_model, fallback_models, adapted_fb = _resolve_primary_and_fallbacks(
        current_model=str(data.get("model") or "").strip(),
        models_raw=models_raw,
        fb_models_raw=fb_models_raw,
        exclude_primary_from_all=True,
    )
    adapted: Final = (*adapted_prefs, "fallback_models->models") if adapted_fb else adapted_prefs

    if explicit and fallback_models:
        await _authorize_candidate_models(
            models_to_check=(primary_model, *fallback_models),
            user_api_key_dict=user_api_key_dict,
            llm_router=llm_router,
        )

    if explicit and primary_model and llm_router is not None:
        names_fn: Final = getattr(llm_router, "get_model_names", None)
        known_raw: Final[object] = names_fn() if callable(names_fn) else None
        known_names: Final = frozenset(str(n) for n in object_items(known_raw) if isinstance(n, str))
        if known_names and primary_model not in known_names and not any(m in known_names for m in fallback_models):
            raise_catalog_routing_http_error(
                code="model_not_available_in_catalog",
                message=f"Requested model '{primary_model}' is not available in the active catalog",
                param="model",
                status_code=404,
            )

    req_params, req_tools, req_schema, req_reasoning, req_vision = _detect_request_requirements(route_type, data)
    cat_ver, price_ver = resolve_live_catalog_versions(llm_router)
    policy_ver: Final = _resolve_policy_version(data, gs_map, cat_ver)
    req_id: Final = str(data.get("litellm_call_id") or uuid4().hex)

    spec: Final = ParsedCatalogRoutingSpec(
        routing_request_id=req_id,
        primary_model=primary_model,
        fallback_models=fallback_models,
        provider_preferences=prefs,
        required_parameters=req_params,
        requires_tools=req_tools,
        requires_response_schema=req_schema,
        requires_reasoning=req_reasoning,
        requires_vision=req_vision,
        adapted_legacy_fields=tuple(adapted),
        catalog_version=cat_ver,
        pricing_version=price_ver,
        policy_version=policy_ver,
        explicit_catalog_routing=explicit,
    )

    if primary_model:
        data["model"] = primary_model  # rebind-ok: canonical request model
    if fallback_models and data.get("fallbacks") is None:
        data["fallbacks"] = [{primary_model: list(fallback_models)}]  # rebind-ok: maps OpenRouter models into router

    for transient_key in ("provider", "models", "fallback_models"):
        data.pop(transient_key, None)
    if is_str_keyed_dict(extra):
        for transient_key in ("provider", "models", "fallback_models"):
            extra.pop(transient_key, None)

    existing_meta: Final = data.get("metadata")
    if is_str_keyed_dict(existing_meta):
        existing_meta["_catalog_routing_spec"] = spec
        existing_meta["_catalog_routing_request_id"] = req_id
    else:
        data["metadata"] = {  # rebind-ok: initializes metadata dict for downstream hooks
            "_catalog_routing_spec": spec,
            "_catalog_routing_request_id": req_id,
        }

    if explicit:
        from .deployment_filter import ensure_catalog_routing_filter_registered

        ensure_catalog_routing_filter_registered()
    return spec
