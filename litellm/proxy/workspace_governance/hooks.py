"""Pre-call and route-boundary enforcement hooks for workspace governance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.proxy.workspace_governance.manager import (
    WorkspaceGovernanceManager,
    get_workspace_governance_manager,
    read_auth_metadata_entry,
    resolve_governance_key_for_auth,
)
from litellm.proxy.workspace_governance.models import (
    CredentialKind,
    EffectiveGovernancePolicy,
    GovernanceKeyRecord,
    WorkspaceRecord,
    raise_workspace_governance_http_error,
)
from litellm.proxy.workspace_governance.policy_intersection import check_admission_target
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

if TYPE_CHECKING:
    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth

_INFERENCE_ROUTE_PREFIXES: Final[tuple[str, ...]] = (
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/responses",
    "/responses",
    "/v1/messages",
    "/messages",
    "/v1/embeddings",
    "/embeddings",
    "/v1/completions",
    "/completions",
    "/v1/images/",
    "/images/",
    "/v1/audio/",
    "/audio/",
    "/v1/rerank",
    "/rerank",
)

_HISTORICAL_PAYLOAD_ROUTE_PREFIXES: Final[tuple[str, ...]] = (
    "/logs",
    "/spend/logs",
    "/v1/batches",
    "/batches",
)

_MANAGEMENT_ROUTE_PREFIXES: Final[tuple[str, ...]] = (
    "/management/",
    "/key/",
    "/team/",
    "/organization/",
    "/user/",
    "/config/",
)


def _normalize_route(route: str) -> str:
    stripped: Final[str] = route.split("?", 1)[0].strip()
    if not stripped:
        return "/"
    return stripped if stripped.startswith("/") else f"/{stripped}"


def is_inference_route(route: str) -> bool:
    """Return True if route serves model inference or multimodal generation."""
    normalized: Final[str] = _normalize_route(route)
    return any(normalized.startswith(prefix) for prefix in _INFERENCE_ROUTE_PREFIXES)


def is_historical_payload_route(route: str) -> bool:
    """Return True if route reads historical payloads, file contents, or batch outputs."""
    normalized: Final[str] = _normalize_route(route)
    if any(normalized.startswith(prefix) for prefix in _HISTORICAL_PAYLOAD_ROUTE_PREFIXES):
        return True
    return normalized.endswith("/content") and normalized.startswith(("/files/", "/v1/files/"))


def is_management_route(route: str) -> bool:
    """Return True if route belongs to the proxy management control plane."""
    normalized: Final[str] = _normalize_route(route)
    return any(normalized.startswith(prefix) for prefix in _MANAGEMENT_ROUTE_PREFIXES)


def _read_mapping_entry(mapping: object, key: str) -> object:
    if isinstance(mapping, Mapping):
        return mapping.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # legacy untyped mapping boundary
    return None


def resolve_governance_key_from_auth(
    valid_token: UserAPIKeyAuth,
    manager: WorkspaceGovernanceManager,
) -> GovernanceKeyRecord | None:
    """Resolve a WorkspaceGovernance KeyRecord from UserAPIKeyAuth if one was issued."""
    return resolve_governance_key_for_auth(valid_token, manager)


def _extract_requested_workspace(
    valid_token: UserAPIKeyAuth,
    request: Request | None,
    data: Mapping[str, object] | None = None,
) -> str | None:
    if request is not None:
        header_ws: Final[str | None] = request.headers.get("x-workspace-id")
        if header_ws:
            return header_ws
        path_ws: Final[object] = request.path_params.get("workspace_id") if hasattr(request, "path_params") else None
        if isinstance(path_ws, str) and path_ws:
            return path_ws
    if data is not None:
        top_ws: Final[object] = data.get("workspace_id")
        if isinstance(top_ws, str) and top_ws:
            return top_ws
        meta_ws: Final[object] = _read_mapping_entry(data.get("metadata"), "workspace_id")
        if isinstance(meta_ws, str) and meta_ws:
            return meta_ws
    req_ws: Final[object] = read_auth_metadata_entry(
        valid_token,
        "requested_workspace_id",
    ) or read_auth_metadata_entry(valid_token, "workspace_id")
    if isinstance(req_ws, str) and req_ws:
        return req_ws
    return None


def enforce_workspace_credential_route_boundary(
    *,
    route: str,
    valid_token: UserAPIKeyAuth,
    request: Request | None = None,
    manager: WorkspaceGovernanceManager | None = None,
) -> None:
    """Enforce management vs inference key separation, revocation, and workspace boundary at route entry."""
    gov_manager: Final[WorkspaceGovernanceManager] = manager or get_workspace_governance_manager()
    key_record: Final[GovernanceKeyRecord | None] = resolve_governance_key_from_auth(valid_token, gov_manager)

    is_mgmt_token: Final[bool] = valid_token.key_type == LiteLLMKeyType.MANAGEMENT or (
        key_record is not None and key_record.key_kind == CredentialKind.MANAGEMENT
    )
    if key_record is not None and key_record.revoked:
        raise_workspace_governance_http_error(
            401,
            "credential_revoked",
            "This credential has been revoked.",
        )

    if is_mgmt_token:
        if is_inference_route(route):
            raise_workspace_governance_http_error(
                403,
                "management_key_inference_forbidden",
                "Management credentials cannot invoke inference endpoints.",
            )
        if is_historical_payload_route(route):
            raise_workspace_governance_http_error(
                403,
                "management_key_payload_forbidden",
                "Management credentials cannot read historical business payloads or file contents.",
            )

    if key_record is not None:
        if key_record.key_kind == CredentialKind.INFERENCE and is_management_route(route):
            raise_workspace_governance_http_error(
                403,
                "inference_key_management_forbidden",
                "Inference credentials cannot invoke control-plane management endpoints.",
            )
        requested_ws: Final[str | None] = _extract_requested_workspace(valid_token, request)
        if requested_ws is not None and requested_ws != key_record.workspace_id:
            raise_workspace_governance_http_error(
                403,
                "cross_workspace_access_forbidden",
                f"Credential bound to '{key_record.workspace_id}' cannot access workspace '{requested_ws}'.",
            )
        from litellm.proxy.auth.enterprise_iam.hooks import enforce_enterprise_iam_route_admission

        enforce_enterprise_iam_route_admission(
            route=route,
            valid_token=valid_token,
            key_record=key_record,
            request=request,
        )


def _extract_provider_name(data: Mapping[str, object], model_name: str | None) -> str | None:
    explicit_custom: Final[object] = data.get("custom_llm_provider")
    if isinstance(explicit_custom, str) and explicit_custom.strip():
        return explicit_custom.strip()
    explicit_provider: Final[object] = data.get("provider")
    if isinstance(explicit_provider, str) and explicit_provider.strip():
        return explicit_provider.strip()
    if model_name is not None and "/" in model_name:
        return model_name.split("/", 1)[0].strip()
    return None


def _check_content_protection_constraints(
    *,
    data: Mapping[str, object],
    effective: EffectiveGovernancePolicy,
) -> None:
    meta_raw: Final[object] = data.get("metadata")
    skip_flag: Final[bool] = bool(data.get("skip_guardrails")) or bool(_read_mapping_entry(meta_raw, "skip_guardrails"))

    if effective.content.prohibited_guardrails_bypass and skip_flag:
        raise_workspace_governance_http_error(
            403,
            "guardrail_bypass_forbidden",
            "Workspace content protection prohibits skipping guardrails.",
        )

    needs_guardrails: Final[bool] = effective.content.require_guardrails or bool(effective.content.required_guardrails)
    caller_guardrails_raw: Final[object] = data.get("guardrails")
    if isinstance(caller_guardrails_raw, list):
        caller_names: Final[frozenset[str]] = frozenset(  # pyright: ignore[reportUnknownVariableType]  # untyped JSON guardrails list
            str(item)  # pyright: ignore[reportUnknownArgumentType]  # untyped JSON guardrails item
            for item in caller_guardrails_raw  # pyright: ignore[reportUnknownVariableType]  # untyped JSON guardrails list
        )
        if effective.content.prohibited_guardrails_bypass and not caller_names and needs_guardrails:
            raise_workspace_governance_http_error(
                403,
                "guardrail_bypass_forbidden",
                "Empty guardrails override is prohibited by workspace content policy.",
            )
        missing_required: Final[tuple[str, ...]] = tuple(
            name for name in effective.content.required_guardrails if name not in caller_names
        )
        if missing_required:
            raise_workspace_governance_http_error(
                403,
                "required_guardrail_missing",
                f"Request missing mandatory workspace guardrails: {', '.join(missing_required)}.",
            )


async def enforce_workspace_pre_call_governance(
    *,
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    route: str = "/v1/chat/completions",
    route_type: str = "acompletion",
    manager: WorkspaceGovernanceManager | None = None,
) -> EffectiveGovernancePolicy | None:
    """Enforce workspace isolation, deny-first 3-tier policy intersection, and shared quotas."""
    _ = route_type
    gov_manager: Final[WorkspaceGovernanceManager] = manager or get_workspace_governance_manager()
    key_record: Final[GovernanceKeyRecord | None] = resolve_governance_key_from_auth(
        user_api_key_dict,
        gov_manager,
    )

    if user_api_key_dict.key_type == LiteLLMKeyType.MANAGEMENT:
        raise_workspace_governance_http_error(
            403,
            "management_key_inference_forbidden",
            "Management credentials cannot execute inference calls.",
        )

    if key_record is None:
        return None

    if key_record.revoked:
        raise_workspace_governance_http_error(
            401,
            "credential_revoked",
            "This credential has been revoked.",
        )

    if key_record.key_kind in {CredentialKind.MANAGEMENT, CredentialKind.ADMIN_VIEW_ONLY}:
        raise_workspace_governance_http_error(
            403,
            "management_key_inference_forbidden",
            "Management and admin view-only credentials cannot execute inference calls.",
        )

    requested_ws: Final[str | None] = _extract_requested_workspace(user_api_key_dict, None, data=data)
    if requested_ws is not None and requested_ws != key_record.workspace_id:
        raise_workspace_governance_http_error(
            403,
            "cross_workspace_access_forbidden",
            f"Credential bound to '{key_record.workspace_id}' cannot access workspace '{requested_ws}'.",
        )

    workspace: Final[WorkspaceRecord | None] = gov_manager.resolve_workspace(key_record.workspace_id)
    if workspace is None:
        raise_workspace_governance_http_error(
            404,
            "workspace_not_found",
            f"Workspace '{key_record.workspace_id}' does not exist.",
        )
    if not workspace.active:
        raise_workspace_governance_http_error(
            403,
            "workspace_inactive",
            f"Workspace '{key_record.workspace_id}' is inactive.",
        )

    from litellm.proxy.auth.enterprise_iam.hooks import enforce_enterprise_iam_pre_call

    enforce_enterprise_iam_pre_call(
        route=route,
        data=data,
        valid_token=user_api_key_dict,
        key_record=key_record,
    )

    effective: Final[EffectiveGovernancePolicy] = gov_manager.resolve_effective_policy(
        key_record.workspace_id,
        key=key_record,
    )
    model_raw: Final[object] = data.get("model")
    model_name: Final[str | None] = model_raw if isinstance(model_raw, str) else None
    provider_name: Final[str | None] = _extract_provider_name(data, model_name)
    allowed_admission, admission_reason = check_admission_target(
        effective.admission,
        model=model_name,
        provider=provider_name,
        route=_normalize_route(route),
    )
    if not allowed_admission:
        raise_workspace_governance_http_error(
            403,
            admission_reason or "admission_policy_denied",
            f"Request blocked by effective workspace admission policy ({admission_reason}).",
            details={"workspace_id": key_record.workspace_id, "model": model_name, "provider": provider_name},
        )

    _check_content_protection_constraints(data=data, effective=effective)

    meta_raw: Final[object] = data.get("metadata")
    est_cost_raw: Final[object] = _read_mapping_entry(meta_raw, "estimated_cost_usd")
    est_tokens_raw: Final[object] = _read_mapping_entry(meta_raw, "estimated_tokens")
    est_cost: Final[float] = float(est_cost_raw) if isinstance(est_cost_raw, (int, float)) else 0.0
    est_tokens: Final[int] = int(est_tokens_raw) if isinstance(est_tokens_raw, (int, float)) else 0
    _ = gov_manager.consume_and_verify_quota(
        workspace_id=key_record.workspace_id,
        effective_policy=effective,
        add_spend_usd=est_cost,
        add_requests=1,
        add_tokens=est_tokens,
    )

    return effective
