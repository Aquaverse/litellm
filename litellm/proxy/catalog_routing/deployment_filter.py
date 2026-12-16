from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Final

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recipient_policy import (
    DeploymentRecipientProfile,
    RequestPrivacyConstraints,
    evaluate_recipient_compliance,
    extract_privacy_constraints,
)
from litellm.types.utils import CallTypes

from .catalog_builder import (
    deployment_mapping_sources,
    inspect_endpoint_retention,
    resolve_deployment_capabilities,
    resolve_deployment_pricing,
    resolve_deployment_provider,
    resolve_deployment_region,
)
from .models import (
    NoEligibleDeploymentError,
    ParsedCatalogRoutingSpec,
    ProviderRoutingPreferences,
    RoutingAttemptRecord,
)
from .private_endpoints import can_workspace_access_deployment, inspect_private_endpoint
from .region_policy import parse_region_tokens, region_satisfies_allowed, region_sets_intersect


class CatalogRoutingAttemptStore:
    def __init__(self, max_entries: int = 2048) -> None:
        self._lock: Final = threading.Lock()
        self._max_entries: Final = max_entries
        self._records: Final[OrderedDict[str, tuple[RoutingAttemptRecord, ...]]] = OrderedDict()  # mutable-ok: LRU
        self._counters: Final[OrderedDict[str, int]] = OrderedDict()  # mutable-ok: per-request attempt counter

    def record(
        self,
        routing_request_id: str,
        *,
        model: str,
        provider: str,
        deployment_id: str,
        outcome: str,
        reason: str = "",
        retention_category: str = "",
        no_retention_verified: bool = False,
        v1_policy_rechecked: bool = False,
    ) -> None:
        if not routing_request_id:
            return
        with self._lock:
            current_num: Final = self._counters.get(routing_request_id, 0) + 1
            self._counters[routing_request_id] = current_num
            self._counters.move_to_end(routing_request_id)
            prev_bucket: Final = self._records.get(routing_request_id, ())
            self._records.move_to_end(routing_request_id) if routing_request_id in self._records else None
            norm_outcome: Final = (
                outcome
                if outcome in {"selected", "succeeded", "filtered_out", "upstream_failed_fallback_triggered"}
                else "selected"
            )
            new_rec: Final = RoutingAttemptRecord(
                attempt=current_num,
                model=model,
                provider=provider,
                deployment_id=deployment_id,
                outcome=norm_outcome,  # pyright: ignore[reportArgumentType]  # validated against literal set above
                reason=reason,
                retention_category=retention_category,
                no_retention_verified=no_ret_flag(no_retention_verified),
                v1_policy_rechecked=v1_policy_rechecked,
            )
            self._records[routing_request_id] = (*prev_bucket, new_rec)
            self._records.move_to_end(routing_request_id)
            while len(self._records) > self._max_entries:
                evicted_key, _ = self._records.popitem(last=False)
                self._counters.pop(evicted_key, None)

    def snapshot(self, routing_request_id: str) -> tuple[RoutingAttemptRecord, ...]:
        if not routing_request_id:
            return ()
        with self._lock:
            return tuple(self._records.get(routing_request_id, ()))

    def pop(self, routing_request_id: str) -> tuple[RoutingAttemptRecord, ...]:
        if not routing_request_id:
            return ()
        with self._lock:
            self._counters.pop(routing_request_id, None)
            return tuple(self._records.pop(routing_request_id, ()))


def no_ret_flag(val: bool) -> bool:
    return bool(val)


_GLOBAL_ATTEMPT_STORE: Final = CatalogRoutingAttemptStore()


def get_catalog_routing_attempt_store() -> CatalogRoutingAttemptStore:
    return _GLOBAL_ATTEMPT_STORE


def _deployment_id_of(dep: Mapping[str, object]) -> str:
    _, model_info, _ = deployment_mapping_sources(dep)
    if model_info is not None and isinstance(model_info.get("id"), str):
        return str(model_info["id"]).strip()
    if isinstance(dep.get("id"), str):
        return str(dep["id"]).strip()
    return ""


def _numeric_metric(dep: Mapping[str, object], key: str) -> float | None:
    _, model_info, litellm_params = deployment_mapping_sources(dep)
    for src in (model_info, litellm_params, dep):
        if src is None:
            continue
        val = src.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)):
            return float(val)
    return None


def _effective_filter_regions(
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
) -> frozenset[str]:
    from_privacy: Final = parse_region_tokens(privacy_constraints.allowed_regions)
    if spec.effective_in_region and from_privacy:
        return region_sets_intersect(spec.effective_in_region, from_privacy)
    return spec.effective_in_region or spec.provider_preferences.in_region or from_privacy


def _check_provider_and_retention(
    dep: Mapping[str, object],
    *,
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
    provider: str,
    ret_cat: str,
    no_ret_ok: bool,
    tool_ret_ok: bool,
    data_coll: str,
) -> str | None:
    ws_ok, ws_reason = can_workspace_access_deployment(dep, caller_workspace_id=spec.caller_workspace_id)
    if not ws_ok:
        return ws_reason
    eff_regions: Final = _effective_filter_regions(spec, privacy_constraints)
    if eff_regions:
        dep_reg: Final = resolve_deployment_region(dep)
        if not region_satisfies_allowed(dep_reg, eff_regions):
            return f"in_region_violation:{dep_reg or 'unverified'}"
    prefs: Final = spec.provider_preferences
    if prefs.ignore and provider in prefs.ignore:
        return f"provider_ignored:{provider}"
    if prefs.only and provider not in prefs.only:
        return f"provider_not_in_only:{provider}"
    if not prefs.allow_fallbacks and prefs.order and provider not in prefs.order:
        return f"provider_not_in_order_fallbacks_disabled:{provider}"
    require_no_ret: Final = prefs.no_retention or privacy_constraints.no_retention
    if require_no_ret:
        if not no_ret_ok:
            return "no_retention_unverified:zdr_only" if ret_cat == "zdr_only" else "no_retention_unverified"
        if spec.requires_tools and not tool_ret_ok:
            return "tool_no_retention_unverified"
    elif prefs.zdr and ret_cat not in {"no_retention", "zdr_only"}:
        return "zdr_unsupported"
    if prefs.data_collection == "deny" and data_coll != "deny":
        return "data_collection_not_denied"
    non_region_privacy: Final = replace(privacy_constraints, allowed_regions=frozenset())
    if non_region_privacy.has_recipient_constraints():
        profile: Final = DeploymentRecipientProfile.from_deployment_or_kwargs(dep)
        reason: Final = evaluate_recipient_compliance(profile, non_region_privacy, frozenset())
        if reason is not None:
            return f"recipient_policy:{reason}"
    return None


def _check_required_params(dep: Mapping[str, object], spec: ParsedCatalogRoutingSpec) -> str | None:
    if not spec.provider_preferences.require_parameters:
        return None
    caps, supported_params, _, _, _ = resolve_deployment_capabilities(dep)
    if spec.requires_response_schema and not caps.supports_response_schema:
        return "missing_required_parameter:response_schema"
    if spec.requires_tools and not caps.supports_function_calling:
        return "missing_required_parameter:tools"
    if spec.requires_reasoning and not caps.supports_reasoning:
        return "missing_required_parameter:reasoning"
    if spec.requires_vision and not caps.supports_vision:
        return "missing_required_parameter:vision"
    if supported_params:
        for req_p in sorted(spec.required_parameters):
            if req_p not in supported_params:
                return f"missing_required_parameter:{req_p}"
    return None


def _check_price_and_quantization(dep: Mapping[str, object], spec: ParsedCatalogRoutingSpec) -> str | None:
    prefs: Final = spec.provider_preferences
    if prefs.max_price is not None:
        pricing: Final = resolve_deployment_pricing(dep)
        if prefs.max_price.prompt_per_1m is not None and (
            pricing.prompt_per_1m is None or pricing.prompt_per_1m > prefs.max_price.prompt_per_1m
        ):
            return "price_exceeds_max:prompt"
        if prefs.max_price.completion_per_1m is not None and (
            pricing.completion_per_1m is None or pricing.completion_per_1m > prefs.max_price.completion_per_1m
        ):
            return "price_exceeds_max:completion"
        if prefs.max_price.request_cost is not None and (pricing.request or 0.0) > prefs.max_price.request_cost:
            return "price_exceeds_max:request"
    if prefs.quantizations:
        _, model_info, litellm_params = deployment_mapping_sources(dep)
        quant: Final = next(
            (
                str(src["quantization"]).strip().lower()
                for src in (model_info, litellm_params, dep)
                if src is not None and isinstance(src.get("quantization"), str)
            ),
            "",
        )
        if quant not in prefs.quantizations:
            return f"quantization_mismatch:{quant or 'unspecified'}"
    return None


def _evaluate_candidate_deployment(
    dep: Mapping[str, object],
    *,
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
) -> tuple[bool, str, str, bool]:
    provider: Final = resolve_deployment_provider(dep)
    ret_cat, no_ret_ok, tool_ret_ok, data_coll = inspect_endpoint_retention(dep)
    failure: Final = (
        _check_provider_and_retention(
            dep,
            spec=spec,
            privacy_constraints=privacy_constraints,
            provider=provider,
            ret_cat=ret_cat,
            no_ret_ok=no_ret_ok,
            tool_ret_ok=tool_ret_ok,
            data_coll=data_coll,
        )
        or _check_required_params(dep, spec)
        or _check_price_and_quantization(dep, spec)
    )
    if failure is not None:
        return False, failure, ret_cat, no_ret_ok
    return True, "", ret_cat, no_ret_ok


def evaluate_candidate_deployment(
    dep: Mapping[str, object],
    *,
    spec: ParsedCatalogRoutingSpec,
    privacy_constraints: RequestPrivacyConstraints,
) -> tuple[bool, str, str, bool]:
    """Evaluate workspace, region, provider, retention, parameter, and price rules for one deployment."""
    return _evaluate_candidate_deployment(dep, spec=spec, privacy_constraints=privacy_constraints)


def _apply_provider_order(
    compliant: Sequence[dict[str, object]],  # mutable-ok: Router deployment filter contract
    order: tuple[str, ...],
) -> tuple[dict[str, object], ...]:  # mutable-ok: Router deployment filter sequence
    for preferred_slug in order:
        matched = tuple(dep for dep in compliant if resolve_deployment_provider(dep) == preferred_slug)
        if matched:
            return matched
    return tuple(compliant)


def _deployment_price_score(dep: Mapping[str, object]) -> float:
    pricing: Final = resolve_deployment_pricing(dep)
    return (pricing.prompt_per_1m if pricing.prompt_per_1m is not None else 1e12) + (
        pricing.completion_per_1m if pricing.completion_per_1m is not None else 1e12
    )


def _apply_sort_metric(
    candidates: Sequence[dict[str, object]],  # mutable-ok: Router deployment filter contract
    sort_mode: str | None,
) -> tuple[dict[str, object], ...]:  # mutable-ok: Router deployment filter sequence
    if sort_mode is None or len(candidates) <= 1:
        return tuple(candidates)
    if sort_mode == "price":
        priced: Final = tuple((_deployment_price_score(dep), dep) for dep in candidates)
        min_price: Final = min(cost for cost, _ in priced)
        return tuple(dep for cost, dep in priced if cost <= min_price + 1e-12)
    if sort_mode == "latency":
        with_lat: Final = tuple(
            (lat, dep) for dep in candidates if (lat := _numeric_metric(dep, "avg_latency_ms")) is not None
        )
        if with_lat:
            min_lat: Final = min(lat for lat, _ in with_lat)
            return tuple(dep for lat, dep in with_lat if lat <= min_lat + 1e-12)
        return tuple(candidates)
    if sort_mode == "throughput":
        with_tp: Final = tuple(
            (tp, dep) for dep in candidates if (tp := _numeric_metric(dep, "throughput_tps")) is not None
        )
        if with_tp:
            max_tp: Final = max(tp for tp, _ in with_tp)
            return tuple(dep for tp, dep in with_tp if tp >= max_tp - 1e-12)
    return tuple(candidates)


def _narrow_compliant_by_order_and_sort(
    compliant: Sequence[dict[str, object]],  # mutable-ok: Router deployment filter contract
    spec: ParsedCatalogRoutingSpec,
) -> list[dict[str, object]]:  # mutable-ok: Router deployment filter return contract
    prefs: Final = spec.provider_preferences
    ordered: Final = _apply_provider_order(compliant, prefs.order) if prefs.order else tuple(compliant)
    sorted_deps: Final = _apply_sort_metric(ordered, prefs.sort)
    return list(sorted_deps)


class CatalogRoutingDeploymentFilter(CustomLogger):
    def __init__(
        self,
        *,
        attempt_store: CatalogRoutingAttemptStore | None = None,
    ) -> None:
        super().__init__()
        self._attempt_store: Final = attempt_store or _GLOBAL_ATTEMPT_STORE
        self._default_privacy_cfg: Final = LocalPresidioConfig.from_env({"audit_fail_closed": "false"})

    def filters_deployments_for(self, request_kwargs: Mapping[str, object]) -> bool:
        meta: Final = as_str_mapping(request_kwargs.get("metadata"))
        if meta is not None and isinstance(meta.get("_catalog_routing_spec"), ParsedCatalogRoutingSpec):
            return True
        if (
            request_kwargs.get("provider") is not None
            or request_kwargs.get("models") is not None
            or request_kwargs.get("fallback_models") is not None
        ):
            return True
        extra: Final = as_str_mapping(request_kwargs.get("extra_body"))
        if extra is not None and (extra.get("provider") is not None or extra.get("models") is not None):
            return True
        if meta is not None and any(
            meta.get(k) is not None for k in ("_effective_in_region_boundary", "in_region", "allowed_regions")
        ):
            return True
        if request_kwargs.get("in_region") is not None or request_kwargs.get("allowed_model_region") is not None:
            return True
        return extract_privacy_constraints(request_kwargs, self._default_privacy_cfg).has_recipient_constraints()

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],  # mutable-ok: Router deployment filter callback contract
        messages: object,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: Router deployment filter callback contract
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:  # mutable-ok: Router deployment filter return contract
        _ = (messages, parent_otel_span)
        req_map: Final[Mapping[str, object]] = request_kwargs or {}
        has_private_dep: Final = any(
            inspect_private_endpoint(as_str_mapping(dep) or {}).is_private for dep in healthy_deployments
        )
        if not has_private_dep and not self.filters_deployments_for(req_map):
            return healthy_deployments

        from .request_parser import parse_catalog_routing_spec_from_kwargs

        meta_map: Final = as_str_mapping(req_map.get("metadata"))
        parsed_spec: Final = parse_catalog_routing_spec_from_kwargs(req_map)
        constraints: Final = extract_privacy_constraints(req_map, self._default_privacy_cfg)
        fallback_ws_raw: Final = (
            (meta_map.get("workspace_id") or meta_map.get("team_id")) if meta_map is not None else None
        )
        fallback_ws: Final = (
            str(fallback_ws_raw).strip() if isinstance(fallback_ws_raw, str) and fallback_ws_raw.strip() else None
        )
        fallback_regs: Final = parse_region_tokens(
            (meta_map.get("_effective_in_region_boundary") if meta_map is not None else None)
            or req_map.get("in_region")
            or req_map.get("allowed_model_region")
        )
        effective_spec: Final = parsed_spec or ParsedCatalogRoutingSpec(
            routing_request_id=str((meta_map or {}).get("_catalog_routing_request_id") or ""),
            primary_model=model,
            fallback_models=(),
            provider_preferences=extract_fallback_provider_prefs(constraints.no_retention),
            required_parameters=frozenset(),
            requires_tools=bool(as_object_list(req_map.get("tools"))),
            requires_response_schema=False,
            requires_reasoning=False,
            requires_vision=False,
            adapted_legacy_fields=(),
            catalog_version="",
            pricing_version="",
            policy_version="",
            explicit_catalog_routing=False,
            effective_in_region=fallback_regs,
            caller_workspace_id=fallback_ws,
        )

        compliant: Final[list[dict[str, object]]] = []  # mutable-ok: Router deployment filter return list
        reasons: Final[list[str]] = []  # mutable-ok: records candidate exclusion reasons
        for dep in healthy_deployments:
            dep_map = as_str_mapping(dep) or {}
            ok, reason, ret_cat, no_ret_ok = _evaluate_candidate_deployment(
                dep_map,
                spec=effective_spec,
                privacy_constraints=constraints,
            )
            if ok:
                compliant.append(dep)
            else:
                reasons.append(reason)
                self._attempt_store.record(
                    effective_spec.routing_request_id,
                    model=model,
                    provider=resolve_deployment_provider(dep_map),
                    deployment_id=_deployment_id_of(dep_map),
                    outcome="filtered_out",
                    reason=reason,
                    retention_category=ret_cat,
                    no_retention_verified=no_ret_ok,
                    v1_policy_rechecked=True,
                )

        if not compliant:
            if reasons and all(r.startswith("in_region_violation:") for r in reasons):
                raise NoEligibleDeploymentError(
                    model=model,
                    reasons=reasons,
                    code="in_region_no_eligible_deployment",
                    status_code=422,
                )
            if reasons and all(r.startswith("private_endpoint_") for r in reasons):
                raise NoEligibleDeploymentError(
                    model=model,
                    reasons=reasons,
                    code="private_endpoint_access_denied",
                    status_code=403,
                )
            raise NoEligibleDeploymentError(model=model, reasons=reasons)

        ordered: Final = _narrow_compliant_by_order_and_sort(compliant, effective_spec)
        if effective_spec.routing_request_id and ordered:
            chosen_map: Final = as_str_mapping(ordered[0]) or {}
            ret_cat_c, no_ret_c, _, _ = inspect_endpoint_retention(chosen_map)
            self._attempt_store.record(
                effective_spec.routing_request_id,
                model=model,
                provider=resolve_deployment_provider(chosen_map),
                deployment_id=_deployment_id_of(chosen_map),
                outcome="selected",
                retention_category=ret_cat_c,
                no_retention_verified=no_ret_c,
                v1_policy_rechecked=True,
            )
        return ordered

    async def async_pre_call_deployment_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger pre-deployment hook mutates outbound kwargs
        call_type: CallTypes | None,
    ) -> dict[str, object] | None:  # mutable-ok: CustomLogger pre-deployment hook return signature
        _ = call_type
        meta: Final = as_str_mapping(kwargs.get("metadata"))
        spec_obj: Final = meta.get("_catalog_routing_spec") if meta is not None else None
        spec: Final = spec_obj if isinstance(spec_obj, ParsedCatalogRoutingSpec) else None

        for transient_key in ("provider", "models", "fallback_models", "_raw_catalog_routing_inputs"):
            kwargs.pop(transient_key, None)
        extra: Final = kwargs.get("extra_body")
        if is_str_keyed_dict(extra):
            for transient_key in ("provider", "models", "fallback_models"):
                extra.pop(transient_key, None)

        constraints: Final = extract_privacy_constraints(kwargs, self._default_privacy_cfg)
        eff_regions: Final = (
            _effective_filter_regions(spec, constraints)
            if spec is not None
            else parse_region_tokens(
                (meta.get("_effective_in_region_boundary") if meta is not None else None) or constraints.allowed_regions
            )
        )
        if spec is None and not constraints.has_recipient_constraints() and not eff_regions:
            return kwargs

        dep_view: Final[Mapping[str, object]] = {
            "model": kwargs.get("model"),
            "litellm_params": kwargs,
            "model_info": as_str_mapping(kwargs.get("model_info"))
            or (as_str_mapping(meta.get("model_info")) if meta is not None else None)
            or {},
        }
        if spec is not None:
            ws_ok, ws_reason = can_workspace_access_deployment(dep_view, caller_workspace_id=spec.caller_workspace_id)
            if not ws_ok:
                raise NoEligibleDeploymentError(
                    model=str(kwargs.get("model") or ""),
                    reasons=(ws_reason,),
                    code="private_endpoint_access_denied",
                    status_code=403,
                )
        if eff_regions:
            dep_reg: Final = resolve_deployment_region(dep_view)
            if not region_satisfies_allowed(dep_reg, eff_regions):
                raise NoEligibleDeploymentError(
                    model=str(kwargs.get("model") or ""),
                    reasons=(f"in_region_violation:{dep_reg or 'unverified'}",),
                    code="in_region_no_eligible_deployment",
                    status_code=422,
                )
        profile: Final = DeploymentRecipientProfile.from_deployment_or_kwargs(dep_view)
        if constraints.has_recipient_constraints():
            reason: Final = evaluate_recipient_compliance(profile, constraints, frozenset())
            if reason is not None:
                raise NoEligibleDeploymentError(
                    model=str(kwargs.get("model") or ""),
                    reasons=(f"recipient_policy:{reason}",),
                )
        if spec is not None and (spec.provider_preferences.no_retention or constraints.no_retention):
            ret_cat, no_ret_ok, tool_ret_ok, _ = inspect_endpoint_retention(dep_view)
            if not no_ret_ok:
                fail_reason: Final = (
                    "no_retention_unverified:zdr_only" if ret_cat == "zdr_only" else "no_retention_unverified"
                )
                raise NoEligibleDeploymentError(
                    model=str(kwargs.get("model") or ""),
                    reasons=(fail_reason,),
                )
            if spec.requires_tools and not tool_ret_ok:
                raise NoEligibleDeploymentError(
                    model=str(kwargs.get("model") or ""),
                    reasons=("tool_no_retention_unverified",),
                )
        return kwargs


def extract_fallback_provider_prefs(no_retention: bool) -> ProviderRoutingPreferences:
    return ProviderRoutingPreferences(require_parameters=True, no_retention=no_retention)


_CATALOG_FILTER_INSTANCE: Final = CatalogRoutingDeploymentFilter()


def ensure_catalog_routing_filter_registered() -> CatalogRoutingDeploymentFilter:
    import litellm

    if not any(isinstance(cb, CatalogRoutingDeploymentFilter) for cb in litellm.callbacks):
        litellm.callbacks = [*litellm.callbacks, _CATALOG_FILTER_INSTANCE]
    return _CATALOG_FILTER_INSTANCE
