"""In-Region hard routing and full data-flow boundary enforcement (M-15, D-11)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final, Protocol

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth

from .models import raise_catalog_routing_http_error

_UNSPECIFIED_REGIONS: Final[frozenset[str]] = frozenset({"", "global", "multi", "any", "unknown", "*"})
_PERSISTENT_ROUTE_TYPES: Final[frozenset[str]] = frozenset(
    {"acreate_batch", "aupload_file", "create_batch", "batches", "files"}
)

_EXACT_JURISDICTION_MAP: Final[Mapping[str, str]] = {
    "eu": "eu",
    "eea": "eu",
    "westeurope": "eu",
    "northeurope": "eu",
    "germanywestcentral": "eu",
    "francecentral": "eu",
    "swedencentral": "eu",
    "italy": "eu",
    "italynorth": "eu",
    "polandcentral": "eu",
    "spaincentral": "eu",
    "uk": "uk",
    "gb": "uk",
    "eu-west-2": "uk",
    "europe-west2": "uk",
    "uksouth": "uk",
    "ukwest": "uk",
    "ch": "ch",
    "eu-central-2": "ch",
    "europe-west6": "ch",
    "switzerlandnorth": "ch",
    "switzerlandwest": "ch",
    "us": "us",
    "eastus": "us",
    "eastus2": "us",
    "westus": "us",
    "westus2": "us",
    "westus3": "us",
    "centralus": "us",
    "northcentralus": "us",
    "southcentralus": "us",
    "ca": "ca",
    "canadacentral": "ca",
    "canadaeast": "ca",
    "cn": "cn",
    "jp": "jp",
    "ap-northeast-1": "jp",
    "ap-northeast-3": "jp",
    "asia-northeast1": "jp",
    "asia-northeast2": "jp",
    "japaneast": "jp",
    "japanwest": "jp",
    "sg": "sg",
    "ap-southeast-1": "sg",
    "asia-southeast1": "sg",
    "southeastasia": "sg",
    "au": "au",
    "ap-southeast-2": "au",
    "ap-southeast-4": "au",
    "australiaeast": "au",
    "australiasoutheast": "au",
    "apac": "apac",
    "local": "local",
    "on_prem": "local",
    "on-prem": "local",
}

_PREFIX_JURISDICTION_RULES: Final[tuple[tuple[str, str], ...]] = (
    ("eu-", "eu"),
    ("europe-", "eu"),
    ("us-", "us"),
    ("ca-", "ca"),
    ("northamerica-northeast", "ca"),
    ("cn-", "cn"),
    ("australia-", "au"),
    ("ap-", "apac"),
    ("asia-", "apac"),
)


class _HasHeaderItems(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


def normalize_region_tag(raw: str) -> str:
    """Normalize a cloud or jurisdiction tag into trimmed lowercase form."""
    return raw.strip().lower()


def infer_jurisdiction(region_tag: str) -> str:
    """Map a cloud sub-region or jurisdiction alias to its canonical sovereign macro-jurisdiction."""
    norm: Final = normalize_region_tag(region_tag)
    if norm in _UNSPECIFIED_REGIONS:
        return ""
    exact: Final = _EXACT_JURISDICTION_MAP.get(norm)
    if exact is not None:
        return exact
    for prefix, macro in _PREFIX_JURISDICTION_RULES:
        if norm.startswith(prefix):
            return macro
    return norm


def parse_region_tokens(raw: object) -> frozenset[str]:
    """Parse string or sequence region specifications into a normalized frozenset."""
    if isinstance(raw, str):
        return frozenset(n1 for part in raw.split(",") if (n1 := normalize_region_tag(part)))
    items: Final = as_object_list(raw)
    if items is not None:
        return frozenset(n2 for item in items if isinstance(item, str) and (n2 := normalize_region_tag(item)))
    obj_items: Final = object_items(raw)
    return frozenset(n3 for item in obj_items if isinstance(item, str) and (n3 := normalize_region_tag(item)))


def region_satisfies_allowed(deployment_region: str, allowed_regions: frozenset[str]) -> bool:
    """Return True iff deployment_region is verified within the allowed In-Region set."""
    if not allowed_regions:
        return True
    norm: Final = normalize_region_tag(deployment_region)
    if norm in _UNSPECIFIED_REGIONS:
        return False
    if norm in allowed_regions:
        return True
    jur: Final = infer_jurisdiction(norm)
    if jur and jur in allowed_regions:
        return True
    return "apac" in allowed_regions and jur in {"jp", "sg", "au", "apac"}


def _most_specific_region(a_tag: str, b_tag: str) -> str | None:
    if a_tag == b_tag:
        return a_tag
    if infer_jurisdiction(a_tag) == b_tag or (b_tag == "apac" and infer_jurisdiction(a_tag) in {"jp", "sg", "au"}):
        return a_tag
    if infer_jurisdiction(b_tag) == a_tag or (a_tag == "apac" and infer_jurisdiction(b_tag) in {"jp", "sg", "au"}):
        return b_tag
    return None


def region_sets_intersect(set_a: frozenset[str], set_b: frozenset[str]) -> frozenset[str]:
    """Compute effective region intersection preserving the tighter sub-region when one refines a macro-region."""
    if not set_a:
        return set_b
    if not set_b:
        return set_a
    matched: Final = set[str]()
    for a_tag in set_a:
        for b_tag in set_b:
            tighter = _most_specific_region(a_tag, b_tag)
            if tighter is not None:
                matched.add(tighter)
    return frozenset(matched)


def _header_lookup(headers: object, target_name: str) -> str:
    if headers is None:
        return ""
    hdr_map: Final = as_str_mapping(headers)
    if hdr_map is not None:
        for k, v in hdr_map.items():
            if k.lower() == target_name:
                return str(v).strip()
        return ""
    if not has_attributes(headers, _HasHeaderItems, "items"):
        return ""
    for k_obj, v_obj in headers.items():
        if str(k_obj).lower() == target_name:
            return str(v_obj).strip()
    return ""


def _workspace_regions(
    user_api_key_dict: UserAPIKeyAuth | None,
    general_settings: Mapping[str, object] | None,
) -> frozenset[str]:
    layers: Final = list[frozenset[str]]()
    if user_api_key_dict is not None:
        key_reg: Final = parse_region_tokens(getattr(user_api_key_dict, "allowed_model_region", None))
        if key_reg:
            layers.append(key_reg)
        key_meta: Final = as_str_mapping(getattr(user_api_key_dict, "metadata", None))
        if key_meta is not None:
            for meta_key in ("in_region", "allowed_regions", "workspace_allowed_regions"):
                parsed = parse_region_tokens(key_meta.get(meta_key))
                if parsed:
                    layers.append(parsed)
    ws_id: Final = (
        str(
            (as_str_mapping(getattr(user_api_key_dict, "metadata", None)) or {}).get("workspace_id")
            or getattr(user_api_key_dict, "team_id", None)
            or ""
        ).strip()
        if user_api_key_dict is not None
        else ""
    )
    if ws_id and general_settings is not None:
        ws_policies: Final = as_str_mapping(general_settings.get("workspace_region_policies"))
        if ws_policies is not None:
            ws_regs: Final = parse_region_tokens(ws_policies.get(ws_id))
            if ws_regs:
                layers.append(ws_regs)

    if not layers:
        return frozenset()
    current = layers[0]  # rebind-ok: narrows workspace region layers by intersection
    for next_layer in layers[1:]:
        current = region_sets_intersect(current, next_layer)
        if not current:
            raise_catalog_routing_http_error(
                code="in_region_policy_conflict",
                message="Workspace and key region policies have an empty intersection",
                param="in_region",
                status_code=422,
            )
    return current


def _request_region_layers(
    *,
    data: Mapping[str, object],
    provider_in_region: frozenset[str],
    headers: object,
) -> tuple[frozenset[str], ...]:
    layers: Final = list[frozenset[str]]()
    if provider_in_region:
        layers.append(provider_in_region)
    meta: Final = as_str_mapping(data.get("metadata"))
    if meta is not None:
        for meta_key in ("in_region", "allowed_regions"):
            parsed = parse_region_tokens(meta.get(meta_key))
            if parsed:
                layers.append(parsed)
    hdr_regions: Final = parse_region_tokens(_header_lookup(headers, "x-litellm-in-region"))
    if hdr_regions:
        layers.append(hdr_regions)
    top_regions: Final = parse_region_tokens(data.get("in_region"))
    if top_regions:
        layers.append(top_regions)
    return tuple(layers)


def resolve_effective_in_region_policy(
    *,
    data: Mapping[str, object],
    provider_in_region: frozenset[str],
    user_api_key_dict: UserAPIKeyAuth | None,
    general_settings: Mapping[str, object] | None,
    headers: object,
) -> frozenset[str]:
    """Compute the strict intersection of Workspace, Key, provider, metadata, and header In-Region policies."""
    all_layers: Final = list[frozenset[str]]()
    ws_regs: Final = _workspace_regions(user_api_key_dict, general_settings)
    if ws_regs:
        all_layers.append(ws_regs)
    all_layers.extend(
        _request_region_layers(
            data=data,
            provider_in_region=provider_in_region,
            headers=headers,
        )
    )
    if not all_layers:
        return frozenset()

    effective = all_layers[0]  # rebind-ok: intersects successive non-empty region policies
    for next_set in all_layers[1:]:
        effective = region_sets_intersect(effective, next_set)
        if not effective:
            raise_catalog_routing_http_error(
                code="in_region_policy_conflict",
                message="Requested In-Region constraints conflict with workspace or policy region boundary",
                param="in_region",
                status_code=422,
            )
    return effective


def _check_ingress_region(
    *,
    effective_regions: frozenset[str],
    general_settings: Mapping[str, object] | None,
) -> None:
    if general_settings is None or general_settings.get("enforce_ingress_region", True) is False:
        return
    ingress_raw: Final = general_settings.get("gateway_ingress_region")
    if (
        isinstance(ingress_raw, str)
        and ingress_raw.strip()
        and not region_satisfies_allowed(ingress_raw, effective_regions)
    ):
        raise_catalog_routing_http_error(
            code="in_region_ingress_boundary_violation",
            message=f"Gateway ingress region '{ingress_raw}' violates In-Region boundary {sorted(effective_regions)}",
            param="in_region",
            status_code=422,
        )


def _check_storage_and_exports(
    *,
    effective_regions: frozenset[str],
    data: dict[str, object],  # mutable-ok: may disable cache when cache_region is out of boundary
    route_type: str,
    general_settings: Mapping[str, object] | None,
) -> None:
    meta: Final = as_str_mapping(data.get("metadata"))
    gs_map: Final = general_settings or {}
    storage_region_raw: Final = (meta.get("storage_region") if meta else None) or gs_map.get("storage_region")
    requires_storage: Final = (
        data.get("store") is True
        or route_type in _PERSISTENT_ROUTE_TYPES
        or bool(meta is not None and meta.get("persist_records") is True)
        or gs_map.get("enforce_storage_region") is True
    )
    storage_region: Final = storage_region_raw.strip() if isinstance(storage_region_raw, str) else ""
    if requires_storage and storage_region and not region_satisfies_allowed(storage_region, effective_regions):
        raise_catalog_routing_http_error(
            code="in_region_derived_storage_violation",
            message=(
                f"Derived record storage region '{storage_region_raw}' violates In-Region boundary "
                f"{sorted(effective_regions)}"
            ),
            param="in_region",
            status_code=422,
        )

    sink_raw: Final = (meta.get("export_sink_regions") if meta else None) or gs_map.get("export_sink_regions")
    for sink_region in parse_region_tokens(sink_raw):
        if not region_satisfies_allowed(sink_region, effective_regions):
            raise_catalog_routing_http_error(
                code="in_region_derived_storage_violation",
                message=f"Operational telemetry sink region '{sink_region}' violates In-Region boundary",
                param="in_region",
                status_code=422,
            )

    cache_region_raw: Final = (meta.get("cache_region") if meta else None) or gs_map.get("cache_region")
    if (
        isinstance(cache_region_raw, str)
        and cache_region_raw.strip()
        and not region_satisfies_allowed(cache_region_raw, effective_regions)
    ):
        if meta is not None and meta.get("require_cache") is True:
            raise_catalog_routing_http_error(
                code="in_region_derived_storage_violation",
                message=f"Response cache region '{cache_region_raw}' violates In-Region boundary",
                param="in_region",
                status_code=422,
            )
        data["caching"] = False  # rebind-ok: disables top-level cache flag for out-of-region cache
        data["cache"] = {"no-cache": True, "no-store": True}  # rebind-ok: suppresses out-of-region cache


def enforce_in_region_data_flow_boundaries(
    *,
    effective_regions: frozenset[str],
    data: object,
    route_type: str = "",
    general_settings: Mapping[str, object] | None = None,
) -> None:
    """Validate ingress, storage, cache, and telemetry export regions and stamp boundary onto metadata."""
    if not effective_regions or not is_str_keyed_dict(data):
        return
    _check_ingress_region(effective_regions=effective_regions, general_settings=general_settings)
    _check_storage_and_exports(
        effective_regions=effective_regions,
        data=data,
        route_type=route_type,
        general_settings=general_settings,
    )

    sorted_regions: Final = sorted(effective_regions)
    existing_meta: Final = data.get("metadata")
    if is_str_keyed_dict(existing_meta):
        existing_meta["_effective_in_region_boundary"] = sorted_regions
    else:
        data["metadata"] = {  # rebind-ok: propagates effective region boundary downstream
            "_effective_in_region_boundary": sorted_regions,
        }
