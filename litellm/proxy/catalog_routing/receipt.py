from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Never

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from .catalog_builder import (
    deployment_mapping_sources,
    inspect_endpoint_retention,
    raw_router_deployments,
    resolve_deployment_provider,
    resolve_live_catalog_versions,
)
from .deployment_filter import get_catalog_routing_attempt_store
from .models import (
    NoEligibleDeploymentError,
    ParsedCatalogRoutingSpec,
    RoutingAttemptRecord,
    SanitizedRoutingReceipt,
    raise_catalog_routing_http_error,
)
from .private_endpoints import inspect_private_endpoint

_TRUE_STRINGS: Final[frozenset[str]] = frozenset({"true", "1", "yes"})


def _sanitize_text(val: object) -> str:
    if val is None:
        return ""
    text: Final = str(val).strip()
    if "?" in text and text.startswith(("http://", "https://")):
        return text.split("?", 1)[0]
    return text


def _lookup_router_deployment(
    llm_router: object,
    dep_id: str,
    model_name: str,
) -> Mapping[str, object] | None:
    if llm_router is None:
        return None
    raw_deps: Final = raw_router_deployments(llm_router)
    if dep_id:
        for dep in raw_deps:
            _, model_info, _ = deployment_mapping_sources(dep)
            cand_id = str((model_info.get("id") if model_info is not None else None) or dep.get("id") or "").strip()
            if cand_id == dep_id:
                return dep
    if model_name:
        matches: Final = tuple(dep for dep in raw_deps if str(dep.get("model_name") or "").strip() == model_name)
        if len(matches) == 1:
            return matches[0]
    return None


def _extract_deployment_from_context(
    data_map: Mapping[str, object],
    logging_obj: object,
    llm_router: object,
    hidden_params: Mapping[str, object] | None,
) -> Mapping[str, object]:
    direct: Final = as_str_mapping(data_map.get("deployment"))
    if direct is not None:
        return direct
    call_details: Final = (
        as_str_mapping(getattr(logging_obj, "model_call_details", None)) if logging_obj is not None else None
    )
    dep_id: Final = str(
        (call_details.get("model_id") if call_details is not None else None)
        or (hidden_params.get("model_id") if hidden_params is not None else None)
        or ""
    ).strip()
    target_model: Final = str(
        (call_details.get("model") if call_details is not None else None) or data_map.get("model") or ""
    ).strip()
    matched_dep: Final = _lookup_router_deployment(llm_router, dep_id, target_model)
    if matched_dep is not None:
        return matched_dep
    if dep_id and llm_router is not None:
        reg_fn: Final = getattr(llm_router, "registry", None)
        if callable(reg_fn):
            dep_fn: Final = getattr(reg_fn(), "deployment", None)
            dep_obj: Final = dep_fn(dep_id) if callable(dep_fn) else None
            if dep_obj is not None:
                model_dump_fn: Final = getattr(dep_obj, "model_dump", None)
                dumped: Final = as_str_mapping(model_dump_fn()) if callable(model_dump_fn) else as_str_mapping(dep_obj)
                if dumped is not None:
                    return dumped
    return {
        "model": data_map.get("model"),
        "litellm_params": as_str_mapping(
            getattr(logging_obj, "litellm_params", None) if logging_obj is not None else None
        )
        or {},
        "model_info": as_str_mapping(data_map.get("model_info")) or {},
    }


def _reconcile_attempt_outcomes(
    records: Sequence[RoutingAttemptRecord],
    *,
    served_model: str,
    served_provider: str,
    served_deployment_id: str,
    ret_cat: str,
    no_ret_ok: bool,
) -> tuple[tuple[RoutingAttemptRecord, ...], int]:
    selected_indices: Final = [idx for idx, rec in enumerate(records) if rec.outcome == "selected"]
    dispatched_count: Final = len(selected_indices) if selected_indices else 1
    out: Final[list[RoutingAttemptRecord]] = []  # mutable-ok: normalizes final attempt outcomes
    for idx, rec in enumerate(records):
        if rec.outcome == "filtered_out":
            out.append(rec)
            continue
        is_last_selected = bool(selected_indices) and idx == selected_indices[-1]
        out.append(
            rec.model_copy(
                update={
                    "outcome": "succeeded" if is_last_selected else "upstream_failed_fallback_triggered",
                    "reason": "" if is_last_selected else (rec.reason or "fallback_triggered"),
                }
            )
        )
    if not selected_indices:
        out.append(
            RoutingAttemptRecord(
                attempt=len(out) + 1,
                model=served_model,
                provider=served_provider,
                deployment_id=served_deployment_id,
                outcome="succeeded",
                retention_category=ret_cat,
                no_retention_verified=no_ret_ok,
                v1_policy_rechecked=True,
            )
        )
    return tuple(out), dispatched_count


def _restamp_response_model(response: object, resolved_model: str) -> object:
    if not resolved_model:
        return response
    resp_map: Final = as_str_mapping(response)
    if resp_map is not None:
        copied: Final = dict(resp_map)
        copied["model"] = resolved_model
        return copied
    model_copy_fn: Final = getattr(response, "model_copy", None)
    if callable(model_copy_fn):
        try:
            cloned: Final = model_copy_fn()
            object.__setattr__(cloned, "model", resolved_model)
        except Exception:  # noqa: BLE001  # falls back cleanly if response object rejects mutation
            return response
        else:
            return cloned
    return response


def _should_attach_body_receipt(
    data_map: Mapping[str, object], spec: ParsedCatalogRoutingSpec | None, headers: object
) -> bool:
    meta: Final = as_str_mapping(data_map.get("metadata"))
    if meta is not None and isinstance(meta.get("include_routing_receipt"), bool):
        return bool(meta.get("include_routing_receipt"))
    if data_map.get("include_routing_receipt") is True:
        return True
    hdr_map: Final = as_str_mapping(headers)
    if hdr_map is not None:
        for k, v in hdr_map.items():
            if k.lower() == "x-litellm-include-routing-receipt" and str(v).strip().lower() in _TRUE_STRINGS:
                return True
    return spec is not None and (
        spec.explicit_catalog_routing or bool(spec.router_profile) or spec.latest_readmission_verified
    )


def _attach_receipt_to_response(response: object, receipt_dict: Mapping[str, object]) -> object:
    receipt_copy: Final = dict(receipt_dict)
    resp_map: Final = as_str_mapping(response)
    if resp_map is not None:
        copied: Final = dict(resp_map)
        copied["routing_receipt"] = receipt_copy
        return copied
    model_copy_fn: Final = getattr(response, "model_copy", None)
    if callable(model_copy_fn):
        try:
            cloned: Final = model_copy_fn()
            object.__setattr__(cloned, "routing_receipt", receipt_copy)
            extra: Final = getattr(cloned, "__pydantic_extra__", None)
            if isinstance(extra, dict):
                extra["routing_receipt"] = receipt_copy
        except Exception:  # noqa: BLE001  # falls back cleanly if response object rejects mutation
            return response
        else:
            return cloned
    return response


def finalize_catalog_routing_response(
    *,
    data: object,
    response: object,
    logging_obj: object = None,
    llm_router: object = None,
    general_settings: object = None,
    hidden_params: Mapping[str, object] | None = None,
    headers: object = None,
) -> object:
    _ = general_settings
    data_map: Final = as_str_mapping(data)
    if data_map is None:
        return response
    meta: Final = as_str_mapping(data_map.get("metadata"))
    raw_spec: Final = meta.get("_catalog_routing_spec") if meta is not None else None
    spec: Final = raw_spec if isinstance(raw_spec, ParsedCatalogRoutingSpec) else None
    req_id: Final = (
        spec.routing_request_id
        if spec is not None
        else str((meta.get("_catalog_routing_request_id") if meta is not None else None) or "")
    )
    if spec is None and not req_id:
        return response

    popped_records: Final = get_catalog_routing_attempt_store().pop(req_id) if req_id else ()
    dep_ctx: Final = _extract_deployment_from_context(data_map, logging_obj, llm_router, hidden_params)
    call_details: Final = (
        as_str_mapping(getattr(logging_obj, "model_call_details", None)) if logging_obj is not None else None
    )
    resp_map: Final = as_str_mapping(response)
    resp_model_raw: Final[object] = resp_map.get("model") if resp_map is not None else getattr(response, "model", None)
    served_model: Final = _sanitize_text(
        (call_details.get("model") if call_details is not None else None)
        or (hidden_params.get("model") if hidden_params is not None else None)
        or resp_model_raw
        or data_map.get("model")
        or (spec.primary_model if spec is not None else "")
    )
    served_provider: Final = _sanitize_text(
        resolve_deployment_provider(dep_ctx)
        if dep_ctx
        else (
            getattr(logging_obj, "llm_provider", None) or (hidden_params or {}).get("custom_llm_provider") or "unknown"
        )
    )
    dep_model_info: Final = as_str_mapping(dep_ctx.get("model_info"))
    served_dep_id: Final = _sanitize_text(
        (dep_model_info.get("id") if dep_model_info is not None else None)
        or (hidden_params.get("model_id") if hidden_params is not None else None)
        or (call_details.get("model_id") if call_details is not None else None)
    )
    ret_cat, no_ret_ok, _, _ = inspect_endpoint_retention(dep_ctx)

    live_cat, live_price = resolve_live_catalog_versions(llm_router) if spec is None else ("", "")
    cat_ver: Final = spec.catalog_version if spec is not None else live_cat
    price_ver: Final = spec.pricing_version if spec is not None else live_price
    policy_ver: Final = spec.policy_version if spec is not None else live_cat
    requested_model: Final = (
        (spec.original_requested_model or spec.primary_model or served_model)
        if spec is not None
        else str(data_map.get("model") or served_model)
    )
    resolved_model_val: Final = (spec.resolved_primary_model or served_model) if spec is not None else served_model
    router_profile_val: Final = spec.router_profile if spec is not None else ""
    in_region_val: Final = ",".join(sorted(spec.effective_in_region)) if spec is not None else ""
    priv_used: Final = inspect_private_endpoint(dep_ctx).is_private if dep_ctx else False
    latest_verified: Final = spec.latest_readmission_verified if spec is not None else False
    adapted_fields: Final = spec.adapted_legacy_fields if spec is not None else ()

    attempts, attempt_count = _reconcile_attempt_outcomes(
        popped_records,
        served_model=served_model,
        served_provider=served_provider,
        served_deployment_id=served_dep_id,
        ret_cat=ret_cat,
        no_ret_ok=no_ret_ok,
    )
    receipt: Final = SanitizedRoutingReceipt(
        requested_model=requested_model,
        served_model=served_model,
        served_provider=served_provider,
        served_deployment_id=served_dep_id,
        retention_category=ret_cat,
        no_retention_verified=no_ret_ok,
        attempt_count=attempt_count,
        attempts=attempts,
        adapted_legacy_fields=adapted_fields,
        catalog_version=cat_ver,
        pricing_version=price_ver,
        policy_version=policy_ver,
        resolved_model=resolved_model_val,
        router_profile=router_profile_val,
        in_region=in_region_val,
        private_endpoint_used=priv_used,
        latest_readmission_verified=latest_verified,
    )
    receipt_dict: Final = receipt.model_dump(mode="json")

    if is_str_keyed_dict(meta):
        meta["_catalog_routing_receipt"] = receipt_dict
    raw_details: Final[object] = getattr(logging_obj, "model_call_details", None) if logging_obj is not None else None
    if is_str_keyed_dict(raw_details):
        raw_details["routing_receipt"] = receipt_dict

    out_response: Final[object] = (
        _restamp_response_model(response, served_model)
        if spec is not None and (bool(spec.router_profile) or spec.latest_readmission_verified)
        else response
    )
    if _should_attach_body_receipt(data_map, spec, headers):
        return _attach_receipt_to_response(out_response, receipt_dict)
    return out_response


def catalog_routing_headers_from_request_data(request_data: Mapping[str, object] | None) -> Mapping[str, str]:
    if not request_data:
        return MappingProxyType({})
    meta: Final = as_str_mapping(request_data.get("metadata"))
    if meta is None:
        return MappingProxyType({})
    receipt: Final = as_str_mapping(meta.get("_catalog_routing_receipt"))
    if receipt is not None:
        hdrs: Final[dict[str, str]] = {  # mutable-ok: builds immutable header mapping copy
            "x-litellm-requested-model": _sanitize_text(receipt.get("requested_model")),
            "x-litellm-served-model": _sanitize_text(receipt.get("served_model")),
            "x-litellm-served-provider": _sanitize_text(receipt.get("served_provider")),
            "x-litellm-routing-attempts": str(receipt.get("attempt_count") or 1),
            "x-litellm-catalog-version": _sanitize_text(receipt.get("catalog_version")),
            "x-litellm-pricing-version": _sanitize_text(receipt.get("pricing_version")),
            "x-litellm-policy-version": _sanitize_text(receipt.get("policy_version")),
            "x-litellm-no-retention-verified": "true" if receipt.get("no_retention_verified") is True else "false",
        }
        if receipt.get("in_region"):
            hdrs["x-litellm-in-region"] = _sanitize_text(receipt.get("in_region"))
        if receipt.get("router_profile"):
            hdrs["x-litellm-router-profile"] = _sanitize_text(receipt.get("router_profile"))
        return MappingProxyType(hdrs)
    raw_spec: Final = meta.get("_catalog_routing_spec")
    if isinstance(raw_spec, ParsedCatalogRoutingSpec):
        spec_hdrs: Final[dict[str, str]] = {  # mutable-ok: builds immutable header mapping copy
            "x-litellm-catalog-version": raw_spec.catalog_version,
            "x-litellm-pricing-version": raw_spec.pricing_version,
            "x-litellm-policy-version": raw_spec.policy_version,
        }
        if raw_spec.effective_in_region:
            spec_hdrs["x-litellm-in-region"] = ",".join(sorted(raw_spec.effective_in_region))
        return MappingProxyType(spec_hdrs)
    return MappingProxyType({})


def raise_http_for_no_eligible_deployment(exc: NoEligibleDeploymentError) -> Never:
    reasons: Final = tuple(_sanitize_text(r) for r in object_items(exc.reasons))
    raise_catalog_routing_http_error(
        code=exc.code,
        message=str(exc),
        param="provider",
        status_code=exc.status_code,
        reasons=reasons,
    )
