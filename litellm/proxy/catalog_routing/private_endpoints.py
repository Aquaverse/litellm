"""Enterprise private and local on-prem deployment admission and workspace isolation (M-25)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from litellm.cost.shared.guardrail_cost import object_items
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.common_utils import user_api_key_has_admin_view

from .models import raise_catalog_routing_http_error

_UNHEALTHY_STATUSES: Final[frozenset[str]] = frozenset({"unhealthy", "down", "disabled", "draining", "quarantined"})


@dataclass(frozen=True, slots=True)
class PrivateEndpointDescriptor:
    is_private: bool
    endpoint_kind: Literal["public", "enterprise_private", "local_on_prem"]
    owner_workspaces: frozenset[str]
    health_status: str
    admitted: bool
    rejection_reason: str


def _pick_str_from_sources(key: str, sources: Sequence[Mapping[str, object] | None]) -> str:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _pick_bool_from_sources(key: str, sources: Sequence[Mapping[str, object] | None]) -> bool | None:
    for src in sources:
        if src is None or key not in src:
            continue
        raw = src.get(key)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no"}:
                return False
    return None


def _collect_owner_workspaces(sources: Sequence[Mapping[str, object] | None]) -> frozenset[str]:
    owners: Final = set[str]()
    for src in sources:
        if src is None:
            continue
        for single_key in ("workspace_id", "team_id"):
            raw = src.get(single_key)
            if isinstance(raw, str) and raw.strip():
                owners.add(raw.strip())
        multi_raw = src.get("allowed_workspace_ids")
        if isinstance(multi_raw, str):
            for part in multi_raw.split(","):
                if part.strip():
                    owners.add(part.strip())
        else:
            for item in object_items(multi_raw):
                if isinstance(item, str) and item.strip():
                    owners.add(item.strip())
    return frozenset(owners)


def _resolve_endpoint_kind(
    sources: Sequence[Mapping[str, object] | None],
    *,
    is_private: bool,
) -> Literal["public", "enterprise_private", "local_on_prem"]:
    explicit_kind: Final = _pick_str_from_sources("endpoint_kind", sources).lower()
    if explicit_kind == "local_on_prem":
        return "local_on_prem"
    if explicit_kind == "enterprise_private":
        return "enterprise_private"
    if not is_private:
        return "public"
    if _pick_bool_from_sources("is_local", sources) is True:
        return "local_on_prem"
    return "enterprise_private"


def _mapping_sources(
    dep: Mapping[str, object],
) -> tuple[Mapping[str, object], Mapping[str, object] | None, Mapping[str, object] | None]:
    return dep, as_str_mapping(dep.get("model_info")), as_str_mapping(dep.get("litellm_params"))


def inspect_private_endpoint(dep: Mapping[str, object]) -> PrivateEndpointDescriptor:
    """Inspect deployment ownership, health, and admission metadata for private/local endpoints."""
    _, model_info, litellm_params = _mapping_sources(dep)
    sources: Final = (model_info, litellm_params, dep)
    owners: Final = _collect_owner_workspaces(sources)

    explicit_private: Final = _pick_bool_from_sources("private_endpoint", sources)
    is_priv_alias: Final = _pick_bool_from_sources("is_private", sources)
    visibility: Final = _pick_str_from_sources("visibility", sources).lower()
    team_only: Final = _pick_bool_from_sources("team_only", sources)
    raw_kind: Final = _pick_str_from_sources("endpoint_kind", sources).lower()

    is_private: Final = bool(
        explicit_private is True
        or is_priv_alias is True
        or visibility == "private"
        or team_only is True
        or raw_kind in {"enterprise_private", "local_on_prem"}
        or bool(owners)
    )
    kind: Final = _resolve_endpoint_kind(sources, is_private=is_private)
    health: Final = (_pick_str_from_sources("health_status", sources) or "healthy").lower()

    if not is_private:
        return PrivateEndpointDescriptor(
            is_private=False,
            endpoint_kind="public",
            owner_workspaces=frozenset(),
            health_status=health,
            admitted=True,
            rejection_reason="",
        )

    if not owners:
        return PrivateEndpointDescriptor(
            is_private=True,
            endpoint_kind=kind,
            owner_workspaces=frozenset(),
            health_status=health,
            admitted=False,
            rejection_reason="private_endpoint_missing_workspace_binding",
        )

    api_base: Final = _pick_str_from_sources("api_base", (litellm_params, model_info, dep))
    if api_base and not api_base.startswith(("http://", "https://")):
        return PrivateEndpointDescriptor(
            is_private=True,
            endpoint_kind=kind,
            owner_workspaces=owners,
            health_status=health,
            admitted=False,
            rejection_reason="private_endpoint_invalid_api_base",
        )

    if health in _UNHEALTHY_STATUSES:
        return PrivateEndpointDescriptor(
            is_private=True,
            endpoint_kind=kind,
            owner_workspaces=owners,
            health_status=health,
            admitted=False,
            rejection_reason=f"private_endpoint_unhealthy:{health}",
        )

    return PrivateEndpointDescriptor(
        is_private=True,
        endpoint_kind=kind,
        owner_workspaces=owners,
        health_status=health,
        admitted=True,
        rejection_reason="",
    )


def resolve_authenticated_workspace_id(
    user_api_key_dict: UserAPIKeyAuth | None,
    *,
    fallback_team_id: str | None = None,
    request_metadata: object = None,
) -> tuple[str | None, bool]:
    """Resolve authenticated caller workspace ID and admin bit, rejecting spoofed cross-workspace headers/meta."""
    is_admin: Final = bool(
        user_api_key_dict is not None
        and (
            user_api_key_has_admin_view(user_api_key_dict)
            or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
        )
    )
    key_meta: Final = as_str_mapping(getattr(user_api_key_dict, "metadata", None)) if user_api_key_dict else None
    auth_ws_raw: Final = (key_meta.get("workspace_id") if key_meta else None) or (
        getattr(user_api_key_dict, "team_id", None) if user_api_key_dict else None
    )
    auth_ws: Final = str(auth_ws_raw).strip() if isinstance(auth_ws_raw, str) and auth_ws_raw.strip() else None

    req_meta: Final = as_str_mapping(request_metadata)
    claimed_ws_raw: Final = (req_meta.get("workspace_id") or req_meta.get("team_id")) if req_meta is not None else None
    claimed_ws: Final = (
        str(claimed_ws_raw).strip() if isinstance(claimed_ws_raw, str) and claimed_ws_raw.strip() else None
    )

    mismatch: Final = auth_ws is not None and claimed_ws is not None and claimed_ws != auth_ws
    if mismatch and not is_admin:
        raise_catalog_routing_http_error(
            code="private_endpoint_workspace_mismatch",
            message=f"Caller workspace '{auth_ws}' cannot claim workspace '{claimed_ws}'",
            param="metadata.workspace_id",
            status_code=403,
        )

    if auth_ws is not None:
        return auth_ws, is_admin
    if fallback_team_id and fallback_team_id.strip():
        return fallback_team_id.strip(), is_admin
    if is_admin and claimed_ws is not None:
        return claimed_ws, True
    return None, is_admin


def can_workspace_access_deployment(
    dep: Mapping[str, object],
    *,
    caller_workspace_id: str | None,
    for_catalog_view: bool = False,
) -> tuple[bool, str]:
    """Enforce fail-closed tenant workspace isolation on private/local deployments."""
    desc: Final = inspect_private_endpoint(dep)
    if not desc.is_private:
        return True, ""
    if caller_workspace_id is None or caller_workspace_id not in desc.owner_workspaces:
        return False, "private_endpoint_workspace_isolated"
    if not desc.admitted:
        if for_catalog_view and desc.rejection_reason.startswith("private_endpoint_unhealthy:"):
            return False, desc.rejection_reason
        return False, desc.rejection_reason
    return True, ""


def build_admitted_private_deployment(
    *,
    model_name: str,
    upstream_model: str,
    workspace_id: str,
    api_key: str,
    api_base: str,
    region: str,
    deployment_id: str,
    provider: str = "enterprise_private",
    is_local_on_prem: bool = False,
    no_retention: bool = True,
    supports_response_schema: bool = True,
    supports_function_calling: bool = True,
    input_cost_per_token: float = 0.0,
    output_cost_per_token: float = 0.0,
    health_status: str = "healthy",
) -> dict[str, object]:  # mutable-ok: LiteLLM Router deployment list expects mutable dicts
    """Construct a validated private enterprise or local on-prem deployment dict."""
    if not workspace_id.strip():
        raise_catalog_routing_http_error(
            code="private_endpoint_missing_workspace_binding",
            message="Private deployment admission requires a non-empty workspace_id",
            param="workspace_id",
            status_code=400,
        )
    if not api_base.startswith(("http://", "https://")):
        raise_catalog_routing_http_error(
            code="private_endpoint_invalid_api_base",
            message="Private deployment admission requires an http(s) api_base URL",
            param="api_base",
            status_code=400,
        )

    endpoint_kind: Final = "local_on_prem" if is_local_on_prem else "enterprise_private"
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": upstream_model,
            "api_key": api_key,
            "api_base": api_base,
            "custom_llm_provider": "openai",
        },
        "model_info": {
            "id": deployment_id,
            "provider": provider,
            "recipient_id": provider,
            "private_endpoint": True,
            "endpoint_kind": endpoint_kind,
            "is_local": is_local_on_prem,
            "workspace_id": workspace_id.strip(),
            "team_id": workspace_id.strip(),
            "region": region.strip().lower(),
            "health_status": health_status.strip().lower(),
            "no_retention": no_retention,
            "privacy_authorized": True,
            "supports_response_schema": supports_response_schema,
            "supports_function_calling": supports_function_calling,
            "input_cost_per_token": input_cost_per_token,
            "output_cost_per_token": output_cost_per_token,
        },
    }
