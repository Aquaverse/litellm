"""Dynamic :latest alias resolution and mandatory second-pass re-admission (M-43)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recipient_policy import RequestPrivacyConstraints
from litellm.proxy.spend_tracking import input_tokens as _input_tokens_mod

from .catalog_builder import (
    deployment_is_blocked,
    deployment_mapping_sources,
    raw_router_deployments,
    resolve_deployment_pricing,
    user_key_models,
)
from .deployment_filter import evaluate_candidate_deployment
from .models import ParsedCatalogRoutingSpec, raise_catalog_routing_http_error


class _HasCountInputTokens(Protocol):
    def count_input_tokens_for_model(
        self,
        request_body: dict[str, object],  # mutable-ok: matches count_input_tokens_for_model signature
        model: str,
    ) -> int | None: ...


def _deployments_for_model(llm_router: object, model_name: str) -> tuple[Mapping[str, object], ...]:
    all_deps: Final = raw_router_deployments(llm_router)
    return tuple(
        dep
        for dep in all_deps
        if str(dep.get("model_name") or "").strip() == model_name and not deployment_is_blocked(llm_router, dep)
    )


def _alias_target_from_sources(
    model_name: str,
    *,
    llm_router: object,
    general_settings: Mapping[str, object] | None,
) -> str | None:
    if general_settings is not None:
        alias_map: Final = as_str_mapping(general_settings.get("latest_model_aliases"))
        if alias_map is not None:
            raw_gs: Final = alias_map.get(model_name)
            if isinstance(raw_gs, str) and raw_gs.strip():
                return raw_gs.strip()

    for dep in _deployments_for_model(llm_router, model_name):
        _, model_info, litellm_params = deployment_mapping_sources(dep)
        for src in (model_info, litellm_params, dep):
            if src is None:
                continue
            for key in ("resolves_to", "pinned_version"):
                candidate = src.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()

    router_aliases: Final = as_str_mapping(getattr(llm_router, "model_group_alias", None))
    if router_aliases is not None:
        raw_alias: Final = router_aliases.get(model_name)
        if isinstance(raw_alias, str) and raw_alias.strip():
            return raw_alias.strip()
        if is_str_keyed_dict(raw_alias):
            nested: Final = raw_alias.get("model")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return None


def is_latest_alias_name(
    model_name: str,
    *,
    llm_router: object = None,
    general_settings: Mapping[str, object] | None = None,
) -> bool:
    """Return True if model_name is a floating :latest alias or explicitly declared alias mapping."""
    clean: Final = model_name.strip()
    if not clean:
        return False
    if clean.endswith((":latest", "-latest")):
        return True
    if general_settings is not None:
        alias_map: Final = as_str_mapping(general_settings.get("latest_model_aliases"))
        if alias_map is not None and clean in alias_map:
            return True
    if llm_router is not None:
        for dep in _deployments_for_model(llm_router, clean):
            _, model_info, litellm_params = deployment_mapping_sources(dep)
            for src in (model_info, litellm_params, dep):
                if src is None:
                    continue
                if src.get("is_latest_alias") is True or bool(src.get("resolves_to") or src.get("pinned_version")):
                    return True
    return False


def resolve_latest_alias_target(
    model_name: str,
    *,
    llm_router: object,
    general_settings: Mapping[str, object] | None = None,
) -> str:
    """Resolve a floating :latest alias to a concrete fixed snapshot model ID present in llm_router."""
    visited: Final = set[str]()
    current = model_name.strip()  # rebind-ok: follows bounded alias chain
    for _ in range(4):
        if current in visited:
            raise_catalog_routing_http_error(
                code="unresolved_latest_alias",
                message=f"Cyclic :latest alias resolution detected for '{model_name}'",
                param="model",
                status_code=422,
            )
        visited.add(current)
        next_target = _alias_target_from_sources(
            current,
            llm_router=llm_router,
            general_settings=general_settings,
        )
        if next_target is None or next_target == current:
            break
        current = next_target

    if current == model_name.strip() and model_name.strip().endswith((":latest", "-latest")):
        raise_catalog_routing_http_error(
            code="unresolved_latest_alias",
            message=f"Unable to resolve floating alias '{model_name}' to a concrete fixed version",
            param="model",
            status_code=422,
        )
    if current.endswith((":latest", "-latest")):
        raise_catalog_routing_http_error(
            code="unresolved_latest_alias",
            message=f"Resolved alias target '{current}' for '{model_name}' is not a fixed version",
            param="model",
            status_code=422,
        )

    if llm_router is not None and not _deployments_for_model(llm_router, current):
        raise_catalog_routing_http_error(
            code="unresolved_latest_alias",
            message=f"Resolved snapshot '{current}' for '{model_name}' has no active deployments",
            param="model",
            status_code=422,
        )
    return current


def _as_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _output_token_ceiling(data: Mapping[str, object]) -> int:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        raw = data.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
            return raw
    return 1024


def _estimate_snapshot_cost(
    data: Mapping[str, object],
    resolved_model: str,
    compliant_deployments: Sequence[Mapping[str, object]],
) -> float:
    body_copy: Final[dict[str, object]] = dict(data)  # mutable-ok: count_input_tokens_for_model signature
    counted_inputs: Final = (
        _input_tokens_mod.count_input_tokens_for_model(body_copy, resolved_model)
        if has_attributes(_input_tokens_mod, _HasCountInputTokens, "count_input_tokens_for_model")
        else None
    )
    raw_payload: Final = data.get("messages") or data.get("input") or data.get("prompt") or ""
    in_tokens: Final = (
        counted_inputs
        if counted_inputs is not None and counted_inputs > 0
        else max(1, len(json.dumps(raw_payload, default=str)) // 4)
    )
    out_tokens: Final = _output_token_ceiling(data)

    worst_case = 0.0  # rebind-ok: tracks highest compliant snapshot cost for pre-call budget safety
    for dep in compliant_deployments:
        pricing = resolve_deployment_pricing(dep)
        in_cost = in_tokens * (pricing.prompt or 0.0)
        out_cost = out_tokens * (pricing.completion or 0.0)
        req_cost = pricing.request or 0.0
        total = in_cost + out_cost + req_cost
        worst_case = max(worst_case, total)
    return worst_case


def _key_allows_resolved_snapshot(
    *,
    alias_name: str,
    resolved_model: str,
    user_api_key_dict: UserAPIKeyAuth | None,
    is_admin: bool,
) -> bool:
    if user_api_key_dict is None or is_admin:
        return True
    key_models: Final = user_key_models(user_api_key_dict)
    if not key_models or "all-proxy-models" in key_models:
        return True
    if resolved_model in key_models:
        return True
    return alias_name in key_models and f"!{resolved_model}" not in key_models


def _budget_violation_for_snapshot(
    user_api_key_dict: UserAPIKeyAuth | None,
    estimated_cost: float,
) -> str | None:
    if user_api_key_dict is None or estimated_cost <= 0.0:
        return None
    key_max: Final = _as_float(user_api_key_dict.max_budget)
    key_spend: Final = _as_float(user_api_key_dict.spend) or 0.0
    if key_max is not None and key_spend + estimated_cost > key_max + 1e-12:
        return (
            f"Resolved :latest snapshot estimated cost ${estimated_cost:.6f} "
            f"exceeds key remaining budget ${max(key_max - key_spend, 0.0):.6f}"
        )

    team_max: Final = _as_float(user_api_key_dict.team_max_budget)
    team_spend: Final = _as_float(user_api_key_dict.team_spend) or 0.0
    if team_max is not None and team_spend + estimated_cost > team_max + 1e-12:
        return (
            f"Resolved :latest snapshot estimated cost ${estimated_cost:.6f} "
            f"exceeds team remaining budget ${max(team_max - team_spend, 0.0):.6f}"
        )

    res: Final = user_api_key_dict.budget_reservation
    if is_str_keyed_dict(res):
        held_est: Final = _as_float(res.get("estimated_cost"))
        if held_est is not None and estimated_cost > held_est + 1e-12:
            delta: Final = estimated_cost - held_est
            if key_max is not None and key_spend + held_est + delta > key_max + 1e-12:
                return "Resolved :latest snapshot exceeds reserved budget delta headroom"
            if team_max is not None and team_spend + held_est + delta > team_max + 1e-12:
                return "Resolved :latest snapshot exceeds team reserved budget delta headroom"
        res["resolved_snapshot_estimated_cost"] = estimated_cost
    return None


def readmit_resolved_snapshot_model(
    *,
    alias_name: str,
    resolved_model: str,
    data: Mapping[str, object],
    llm_router: object,
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
    user_api_key_dict: UserAPIKeyAuth | None,
    general_settings: Mapping[str, object] | None = None,
    allow_filtered_out: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Re-run capability, pricing, privacy, workspace, region, and budget admission against resolved_model."""
    _ = general_settings
    if not _key_allows_resolved_snapshot(
        alias_name=alias_name,
        resolved_model=resolved_model,
        user_api_key_dict=user_api_key_dict,
        is_admin=spec.caller_is_admin,
    ):
        if allow_filtered_out:
            return False, (f"key_denied_resolved_snapshot:{resolved_model}",)
        raise_catalog_routing_http_error(
            code="latest_alias_readmission_failed",
            message=f"Caller key is not authorized for resolved snapshot '{resolved_model}'",
            param="model",
            status_code=403,
            reasons=(f"key_denied_resolved_snapshot:{resolved_model}",),
        )

    deployments: Final = _deployments_for_model(llm_router, resolved_model)
    if not deployments:
        if allow_filtered_out:
            return False, (f"no_active_deployments:{resolved_model}",)
        raise_catalog_routing_http_error(
            code="unresolved_latest_alias",
            message=f"Resolved snapshot '{resolved_model}' for alias '{alias_name}' has no active deployments",
            param="model",
            status_code=422,
        )

    compliant: Final = list[Mapping[str, object]]()
    reasons: Final = list[str]()
    for dep in deployments:
        ok, reason, _, _ = evaluate_candidate_deployment(
            dep,
            spec=spec,
            privacy_constraints=privacy_constraints,
        )
        if ok:
            compliant.append(dep)
        else:
            reasons.append(reason)

    if not compliant:
        if allow_filtered_out:
            return False, tuple(reasons)
        in_region_only: Final = bool(reasons) and all(r.startswith("in_region_violation:") for r in reasons)
        err_code: Final = "in_region_no_eligible_deployment" if in_region_only else "latest_alias_readmission_failed"
        raise_catalog_routing_http_error(
            code=err_code,
            message=(
                f"Resolved snapshot '{resolved_model}' for '{alias_name}' failed second-pass re-admission: "
                f"{'; '.join(reasons[:3])}"
            ),
            param="model",
            status_code=422,
            reasons=tuple(reasons),
        )

    est_cost: Final = _estimate_snapshot_cost(data, resolved_model, compliant)
    budget_err: Final = _budget_violation_for_snapshot(user_api_key_dict, est_cost)
    if budget_err is not None:
        if allow_filtered_out:
            return False, ("latest_alias_budget_exceeded",)
        raise_catalog_routing_http_error(
            code="latest_alias_budget_exceeded",
            message=budget_err,
            param="model",
            status_code=400,
            reasons=("latest_alias_budget_exceeded",),
        )

    return True, ()
