"""Constrained automatic and dedicated router resolution (M-10)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.cost.shared.guardrail_cost import object_items
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recipient_policy import RequestPrivacyConstraints

from .catalog_builder import (
    caller_allows_model,
    deployment_in_cooldown,
    deployment_is_blocked,
    deployment_mapping_sources,
    inspect_endpoint_retention,
    raw_router_deployments,
    resolve_deployment_capabilities,
    resolve_deployment_pricing,
    resolve_deployment_provider,
    user_key_models,
)
from .deployment_filter import evaluate_candidate_deployment, get_catalog_routing_attempt_store
from .latest_resolution import is_latest_alias_name, readmit_resolved_snapshot_model, resolve_latest_alias_target
from .models import (
    CatalogArchitectureInfo,
    CatalogCapabilitiesInfo,
    CatalogModelEntry,
    CatalogPricingInfo,
    NoEligibleDeploymentError,
    ParsedCatalogRoutingSpec,
)
from .private_endpoints import can_workspace_access_deployment

_BUILTIN_PROFILES: Final[Mapping[str, tuple[str | None, bool, str]]] = {
    "router/auto": (None, False, "price"),
    "router/code": ("code", False, "latency"),
    "router/reasoning": (None, True, "price"),
}


@dataclass(frozen=True, slots=True)
class _RouterProfile:
    router_id: str
    required_domain: str | None
    requires_reasoning: bool
    default_sort: str
    candidate_models: tuple[str, ...] = ()


def _custom_router_profiles(general_settings: Mapping[str, object] | None) -> Mapping[str, _RouterProfile]:
    if general_settings is None:
        return {}
    raw_cfg: Final = as_str_mapping(general_settings.get("dedicated_routers"))
    if raw_cfg is None:
        return {}
    profiles: Final[dict[str, _RouterProfile]] = {}  # mutable-ok: builds immutable mapping returned as copy
    for router_id, raw_spec in raw_cfg.items():
        spec_map = as_str_mapping(raw_spec)
        if spec_map is None:
            continue
        req_domain_raw = spec_map.get("required_domain")
        req_domain = str(req_domain_raw).strip().lower() if isinstance(req_domain_raw, str) and req_domain_raw else None
        raw_cands = as_object_list(spec_map.get("candidate_models"))
        cands = tuple(str(c).strip() for c in (raw_cands or ()) if isinstance(c, str) and c.strip())
        profiles[router_id.strip()] = _RouterProfile(
            router_id=router_id.strip(),
            required_domain=req_domain,
            requires_reasoning=bool(spec_map.get("requires_reasoning") is True),
            default_sort=str(spec_map.get("default_sort") or "price").strip().lower(),
            candidate_models=cands,
        )
    return profiles


def _resolve_profile(model_name: str, general_settings: Mapping[str, object] | None) -> _RouterProfile | None:
    clean: Final = model_name.strip()
    custom: Final = _custom_router_profiles(general_settings)
    if clean in custom:
        return custom[clean]
    builtin: Final = _BUILTIN_PROFILES.get(clean)
    if builtin is not None:
        return _RouterProfile(
            router_id=clean,
            required_domain=builtin[0],
            requires_reasoning=builtin[1],
            default_sort=builtin[2],
        )
    return None


def is_dedicated_router_model(model_name: str, general_settings: Mapping[str, object] | None = None) -> bool:
    """Return True if model_name names a built-in or configured dedicated router."""
    return _resolve_profile(model_name, general_settings) is not None


def _dep_domain_tags(dep: Mapping[str, object]) -> frozenset[str]:
    _, model_info, litellm_params = deployment_mapping_sources(dep)
    tags: Final = set[str]()
    for src in (model_info, litellm_params, dep):
        if src is None:
            continue
        for key in ("domains", "router_tags", "capabilities_tags"):
            raw = src.get(key)
            if isinstance(raw, str):
                tags.update(part.strip().lower() for part in raw.split(",") if part.strip())
            else:
                for item in object_items(raw):
                    if isinstance(item, str) and item.strip():
                        tags.add(item.strip().lower())
    return frozenset(tags)


def _deployment_matches_profile(
    concrete_model: str,
    dep: Mapping[str, object],
    profile: _RouterProfile,
) -> tuple[bool, str]:
    caps, _, _, _, mode = resolve_deployment_capabilities(dep)
    if mode not in {"", "chat", "responses", "completion"}:
        return False, f"router_profile_mode_mismatch:{mode}"
    if profile.requires_reasoning and not caps.supports_reasoning:
        return False, "router_profile_requires_reasoning"
    if profile.required_domain:
        tags: Final = _dep_domain_tags(dep)
        if profile.required_domain not in tags:
            low_model: Final = concrete_model.lower()
            is_code_hint: Final = profile.required_domain == "code" and (
                "code" in low_model or "coder" in low_model or caps.supports_function_calling
            )
            if not is_code_hint:
                return False, f"router_profile_domain_mismatch:{profile.required_domain}"
    return True, ""


def _rank_key(
    *,
    concrete_model: str,
    dep: Mapping[str, object],
    profile: _RouterProfile,
    order_list: tuple[str, ...],
    sort_mode: str | None,
) -> tuple[int, int, float, float, str]:
    provider: Final = resolve_deployment_provider(dep)
    order_idx: Final = order_list.index(provider) if provider in order_list else len(order_list)
    tags: Final = _dep_domain_tags(dep)
    domain_bonus: Final = 0 if (profile.required_domain and profile.required_domain in tags) else 1

    pricing: Final = resolve_deployment_pricing(dep)
    total_price: Final = (pricing.prompt_per_1m if pricing.prompt_per_1m is not None else 1e12) + (
        pricing.completion_per_1m if pricing.completion_per_1m is not None else 1e12
    )
    _, model_info, litellm_params = deployment_mapping_sources(dep)
    lat_raw: Final = (
        (model_info.get("avg_latency_ms") if model_info else None)
        or (litellm_params.get("avg_latency_ms") if litellm_params else None)
        or dep.get("avg_latency_ms")
    )
    tp_raw: Final = (
        (model_info.get("throughput_tps") if model_info else None)
        or (litellm_params.get("throughput_tps") if litellm_params else None)
        or dep.get("throughput_tps")
    )
    latency: Final = float(lat_raw) if not isinstance(lat_raw, bool) and isinstance(lat_raw, (int, float)) else 1e9
    throughput: Final = float(tp_raw) if not isinstance(tp_raw, bool) and isinstance(tp_raw, (int, float)) else 0.0

    effective_sort: Final = sort_mode or profile.default_sort
    if effective_sort == "latency":
        return order_idx, domain_bonus, latency, total_price, concrete_model
    if effective_sort == "throughput":
        return order_idx, domain_bonus, -throughput, total_price, concrete_model
    return order_idx, domain_bonus, total_price, latency, concrete_model


def _deployment_id(dep: Mapping[str, object]) -> str:
    _, model_info, _ = deployment_mapping_sources(dep)
    if model_info is not None and isinstance(model_info.get("id"), str):
        return str(model_info["id"]).strip()
    return str(dep.get("id") or "").strip()


def _candidate_model_names(
    *,
    profile: _RouterProfile,
    all_deps: Sequence[Mapping[str, object]],
    llm_router: object,
    general_settings: Mapping[str, object] | None,
) -> tuple[str, ...]:
    if profile.candidate_models:
        resolved: Final = list[str]()
        for cand in profile.candidate_models:
            if is_dedicated_router_model(cand, general_settings):
                continue
            if is_latest_alias_name(cand, llm_router=llm_router, general_settings=general_settings):
                resolved.append(
                    resolve_latest_alias_target(cand, llm_router=llm_router, general_settings=general_settings)
                )
            else:
                resolved.append(cand)
        return tuple(dict.fromkeys(resolved))

    seen: Final = list[str]()
    for dep in all_deps:
        m_name = str(dep.get("model_name") or "").strip()
        if not m_name or m_name == "*" or m_name in seen:
            continue
        if is_dedicated_router_model(m_name, general_settings):
            continue
        if is_latest_alias_name(m_name, llm_router=llm_router, general_settings=general_settings):
            continue
        seen.append(m_name)
    return tuple(seen)


def _router_model_access_ok(
    concrete_model: str,
    *,
    router_model: str,
    user_api_key_dict: UserAPIKeyAuth | None,
    is_admin: bool,
) -> bool:
    if user_api_key_dict is None:
        return True
    team_models: Final = list(getattr(user_api_key_dict, "team_models", None) or ())
    if caller_allows_model(
        concrete_model,
        user_api_key_dict=user_api_key_dict,
        team_models=team_models,
        is_admin=is_admin,
    ):
        return True
    key_models: Final = user_key_models(user_api_key_dict)
    return router_model in key_models and f"!{concrete_model}" not in key_models


def resolve_dedicated_router_candidates(
    *,
    router_model: str,
    data: Mapping[str, object],
    llm_router: object,
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
    user_api_key_dict: UserAPIKeyAuth | None,
    general_settings: Mapping[str, object] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Select an ordered list of compliant concrete fixed models for a dedicated router."""
    profile: Final = _resolve_profile(router_model, general_settings)
    if profile is None:
        return router_model, ()

    all_deps: Final = tuple(
        dep
        for dep in raw_router_deployments(llm_router)
        if not deployment_is_blocked(llm_router, dep) and not deployment_in_cooldown(llm_router, dep)
    )
    candidate_names: Final = _candidate_model_names(
        profile=profile,
        all_deps=all_deps,
        llm_router=llm_router,
        general_settings=general_settings,
    )

    store: Final = get_catalog_routing_attempt_store()
    surviving: Final = list[tuple[tuple[int, int, float, float, str], str, Mapping[str, object]]]()
    reasons: Final = list[str]()

    for concrete_model in candidate_names:
        if not _router_model_access_ok(
            concrete_model,
            router_model=router_model,
            user_api_key_dict=user_api_key_dict,
            is_admin=spec.caller_is_admin,
        ):
            reasons.append(f"model_access_denied:{concrete_model}")
            continue

        model_deps = tuple(dep for dep in all_deps if str(dep.get("model_name") or "").strip() == concrete_model)
        if not model_deps:
            continue

        if is_latest_alias_name(concrete_model, llm_router=llm_router, general_settings=general_settings):
            target = resolve_latest_alias_target(
                concrete_model,
                llm_router=llm_router,
                general_settings=general_settings,
            )
            ok_readmit, r_reasons = readmit_resolved_snapshot_model(
                alias_name=concrete_model,
                resolved_model=target,
                data=data,
                llm_router=llm_router,
                spec=spec,
                privacy_constraints=privacy_constraints,
                user_api_key_dict=user_api_key_dict,
                general_settings=general_settings,
                allow_filtered_out=True,
            )
            if not ok_readmit:
                reasons.extend(r_reasons)
                continue

        compliant_deps_for_model = list[Mapping[str, object]]()
        for dep in model_deps:
            prof_ok, prof_reason = _deployment_matches_profile(concrete_model, dep, profile)
            if not prof_ok:
                reasons.append(prof_reason)
                continue
            eval_ok, eval_reason, ret_cat, no_ret_ok = evaluate_candidate_deployment(
                dep,
                spec=spec,
                privacy_constraints=privacy_constraints,
            )
            if not eval_ok:
                reasons.append(eval_reason)
                store.record(
                    spec.routing_request_id,
                    model=concrete_model,
                    provider=resolve_deployment_provider(dep),
                    deployment_id=_deployment_id(dep),
                    outcome="filtered_out",
                    reason=eval_reason,
                    retention_category=ret_cat,
                    no_retention_verified=no_ret_ok,
                    v1_policy_rechecked=True,
                )
                continue
            compliant_deps_for_model.append(dep)

        if compliant_deps_for_model:
            ranked_deps = sorted(
                compliant_deps_for_model,
                key=lambda d: _rank_key(
                    concrete_model=concrete_model,
                    dep=d,
                    profile=profile,
                    order_list=spec.provider_preferences.order,
                    sort_mode=spec.provider_preferences.sort,
                ),
            )
            best_dep = ranked_deps[0]
            surviving.append(
                (
                    _rank_key(
                        concrete_model=concrete_model,
                        dep=best_dep,
                        profile=profile,
                        order_list=spec.provider_preferences.order,
                        sort_mode=spec.provider_preferences.sort,
                    ),
                    concrete_model,
                    best_dep,
                )
            )

    if not surviving:
        if reasons and all(r.startswith("in_region_violation:") for r in reasons):
            raise NoEligibleDeploymentError(
                model=router_model,
                reasons=reasons,
                code="in_region_no_eligible_deployment",
                status_code=422,
            )
        if reasons and all(r.startswith("private_endpoint_") for r in reasons):
            raise NoEligibleDeploymentError(
                model=router_model,
                reasons=reasons,
                code="private_endpoint_access_denied",
                status_code=403,
            )
        raise NoEligibleDeploymentError(model=router_model, reasons=reasons or ("no_dedicated_router_candidates",))

    surviving.sort(key=lambda item: item[0])
    chosen_primary: Final = surviving[0][1]
    chosen_dep: Final = surviving[0][2]
    ret_cat_c, no_ret_c, _, _ = inspect_endpoint_retention(chosen_dep)
    store.record(
        spec.routing_request_id,
        model=chosen_primary,
        provider=resolve_deployment_provider(chosen_dep),
        deployment_id=_deployment_id(chosen_dep),
        outcome="selected",
        retention_category=ret_cat_c,
        no_retention_verified=no_ret_c,
        v1_policy_rechecked=True,
    )
    if not spec.provider_preferences.allow_fallbacks:
        return chosen_primary, ()
    fallbacks: Final = tuple(item[1] for item in surviving[1:])
    return chosen_primary, fallbacks


def list_callable_dedicated_router_entries(
    *,
    llm_router: object,
    general_settings: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    caller_workspace_id: str | None,
    is_admin: bool,
) -> tuple[CatalogModelEntry, ...]:
    """Build catalog entries for built-in and configured dedicated routers with compliant models."""
    all_deps: Final = tuple(
        dep
        for dep in raw_router_deployments(llm_router)
        if not deployment_is_blocked(llm_router, dep)
        and can_workspace_access_deployment(dep, caller_workspace_id=caller_workspace_id, for_catalog_view=True)[0]
    )
    if not all_deps:
        return ()

    profile_ids: Final = tuple(
        dict.fromkeys((*_BUILTIN_PROFILES.keys(), *_custom_router_profiles(general_settings).keys()))
    )
    entries: Final = list[CatalogModelEntry]()
    for router_id in profile_ids:
        profile = _resolve_profile(router_id, general_settings)
        if profile is None:
            continue
        cands = _candidate_model_names(
            profile=profile,
            all_deps=all_deps,
            llm_router=llm_router,
            general_settings=general_settings,
        )
        matching_models = [
            m
            for m in cands
            if _router_model_access_ok(
                m,
                router_model=router_id,
                user_api_key_dict=user_api_key_dict,
                is_admin=is_admin,
            )
            and any(
                str(dep.get("model_name") or "").strip() == m and _deployment_matches_profile(m, dep, profile)[0]
                for dep in all_deps
            )
        ]
        if matching_models:
            entries.append(
                CatalogModelEntry(
                    id=router_id,
                    name=router_id,
                    mode="chat",
                    pricing=CatalogPricingInfo(currency="USD"),
                    architecture=CatalogArchitectureInfo(),
                    capabilities=CatalogCapabilitiesInfo(
                        supports_function_calling=True,
                        supports_reasoning=profile.requires_reasoning,
                    ),
                    is_dedicated_router=True,
                )
            )
    return tuple(entries)
