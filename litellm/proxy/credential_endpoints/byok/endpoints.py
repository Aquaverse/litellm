"""Management HTTP endpoints for workspace BYOK credentials, bindings, ledgers, and audits."""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Depends

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

from .models import (
    ByokAuditListResponse,
    ByokBindingListResponse,
    ByokBindingRecord,
    ByokBindingUpsertRequest,
    ByokCredentialDeleteResponse,
    ByokCredentialListResponse,
    ByokCredentialPublicView,
    ByokCredentialRevokeRequest,
    ByokCredentialRotateRequest,
    ByokCredentialUpsertRequest,
    ByokWorkspaceLedgerSummary,
    raise_byok_http_error,
)
from .state_machine import ByokStateManager, get_byok_state_manager

router: Final[APIRouter] = APIRouter(tags=["BYOK Credentials"])

_WORKSPACE_ADMIN_ROLES: Final[frozenset[str]] = frozenset({"admin", "owner", "workspace_admin", "workspace_owner"})


def _token_workspace_id(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    meta_raw: Final[object] = getattr(user_api_key_dict, "metadata", None)
    meta: Final = as_str_mapping(meta_raw)
    ws_raw: Final = (meta.get("workspace_id") if meta is not None else None) or getattr(
        user_api_key_dict, "team_id", None
    )
    if isinstance(ws_raw, str) and ws_raw.strip():
        return ws_raw.strip()
    return None


def _is_workspace_admin_token(user_api_key_dict: UserAPIKeyAuth) -> bool:
    meta_raw: Final[object] = getattr(user_api_key_dict, "metadata", None)
    meta: Final = as_str_mapping(meta_raw)
    if meta is not None:
        ws_role: Final = str(meta.get("workspace_role") or meta.get("role") or "").strip().lower()
        if ws_role in _WORKSPACE_ADMIN_ROLES:
            return True
    return user_api_key_dict.user_role in {LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.TEAM} and bool(
        _token_workspace_id(user_api_key_dict)
    )


def _authorize_byok_caller(
    user_api_key_dict: UserAPIKeyAuth,
    *,
    target_workspace_id: str | None,
    require_mutation: bool,
) -> tuple[str, str | None, bool]:
    is_global_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    is_view_only: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
    is_mgmt_key: Final = user_api_key_dict.key_type == LiteLLMKeyType.MANAGEMENT
    is_ws_admin: Final = _is_workspace_admin_token(user_api_key_dict)

    if require_mutation and is_view_only:
        raise_byok_http_error(
            code="admin_view_only_mutation_forbidden",
            message="View-only admin credentials cannot mutate BYOK state.",
            status_code=403,
        )
    if not any((is_global_admin, is_view_only, is_mgmt_key, is_ws_admin)):
        raise_byok_http_error(
            code="management_authorization_required",
            message="Management or workspace admin authorization is required for BYOK operations.",
            status_code=403,
        )

    caller_ws: Final = _token_workspace_id(user_api_key_dict)
    is_admin_scope: Final = is_global_admin or (not require_mutation and is_view_only)
    if target_workspace_id is not None:
        ByokStateManager.assert_workspace_access(
            target_workspace_id=target_workspace_id,
            caller_workspace_id=caller_ws,
            caller_is_admin=is_admin_scope,
        )
    actor_id: Final = str(
        getattr(user_api_key_dict, "user_id", None) or getattr(user_api_key_dict, "key_alias", None) or "admin"
    )
    return actor_id, caller_ws, is_admin_scope


def _raw_caller_token(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    raw: Final[object] = getattr(user_api_key_dict, "api_key", None) or getattr(user_api_key_dict, "token", None)
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


@router.post("/management/v1/byok/credentials", response_model=ByokCredentialPublicView)
async def upsert_byok_credential_endpoint(
    request: ByokCredentialUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialPublicView:
    """Create or update an encrypted write-only workspace upstream BYOK credential."""
    actor_id, _, _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    manager: Final = get_byok_state_manager()
    envelope: Final = manager.upsert_credential(
        request,
        actor_id=actor_id,
        caller_gateway_token=_raw_caller_token(user_api_key_dict),
    )
    return envelope.to_public_view()


@router.get("/management/v1/byok/credentials", response_model=ByokCredentialListResponse)
async def list_byok_credentials_endpoint(
    workspace_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialListResponse:
    """List sanitized workspace BYOK credentials with zero plaintext secret fields."""
    _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    views: Final = get_byok_state_manager().list_credential_views(workspace_id=workspace_id)
    return ByokCredentialListResponse(data=views)


@router.get("/management/v1/byok/credentials/{workspace_id}/{credential_name}", response_model=ByokCredentialPublicView)
async def get_byok_credential_endpoint(
    workspace_id: str,
    credential_name: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialPublicView:
    """Fetch a single sanitized workspace BYOK credential view without plaintext secret material."""
    _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    return get_byok_state_manager().get_credential_view(workspace_id=workspace_id, credential_name=credential_name)


@router.delete(
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}",
    response_model=ByokCredentialDeleteResponse,
)
async def delete_byok_credential_endpoint(
    workspace_id: str,
    credential_name: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialDeleteResponse:
    """Delete an encrypted workspace BYOK credential and lock any referencing bindings."""
    actor_id, _, _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=True,
    )
    return get_byok_state_manager().delete_credential(
        workspace_id=workspace_id,
        credential_name=credential_name,
        actor_id=actor_id,
    )


@router.post(
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/rotate",
    response_model=ByokCredentialPublicView,
)
async def rotate_byok_credential_endpoint(
    workspace_id: str,
    credential_name: str,
    request: ByokCredentialRotateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialPublicView:
    """Atomically rotate a workspace BYOK secret to version+1 or lock bound traffic on rotation failure."""
    actor_id, _, _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=True,
    )
    rotated: Final = get_byok_state_manager().rotate_credential(
        workspace_id=workspace_id,
        credential_name=credential_name,
        request=request,
        actor_id=actor_id,
        caller_gateway_token=_raw_caller_token(user_api_key_dict),
    )
    return rotated.to_public_view()


@router.post(
    "/management/v1/byok/credentials/{workspace_id}/{credential_name}/revoke",
    response_model=ByokCredentialPublicView,
)
async def revoke_byok_credential_endpoint(
    workspace_id: str,
    credential_name: str,
    request: ByokCredentialRevokeRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokCredentialPublicView:
    """Actively revoke a workspace BYOK credential and trip the revocation circuit breaker."""
    actor_id, _, _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=True,
    )
    revoked: Final = get_byok_state_manager().revoke_credential(
        workspace_id=workspace_id,
        credential_name=credential_name,
        reason=request.reason,
        actor_id=actor_id,
    )
    return revoked.to_public_view()


@router.post("/management/v1/byok/bindings", response_model=ByokBindingRecord)
async def upsert_byok_binding_endpoint(
    request: ByokBindingUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokBindingRecord:
    """Configure or recover a workspace scope provider BYOK binding and credential mode."""
    actor_id, _, _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return get_byok_state_manager().upsert_binding(request, actor_id=actor_id)


@router.get("/management/v1/byok/bindings/{workspace_id}", response_model=ByokBindingListResponse)
async def list_byok_bindings_endpoint(
    workspace_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokBindingListResponse:
    """List workspace BYOK bindings and current circuit breaker states."""
    _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    return ByokBindingListResponse(data=get_byok_state_manager().list_bindings(workspace_id=workspace_id))


@router.get("/management/v1/byok/ledger/{workspace_id}", response_model=ByokWorkspaceLedgerSummary)
async def get_byok_ledger_endpoint(
    workspace_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ByokWorkspaceLedgerSummary:
    """Inspect workspace dual-ledger totals separating platform receivables from vendor direct estimates."""
    _ = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    return get_byok_state_manager().get_workspace_ledger_summary(workspace_id=workspace_id)


@router.get("/management/v1/byok/audit", response_model=ByokAuditListResponse)
async def list_byok_audit_endpoint(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    workspace_id: str | None = None,
) -> ByokAuditListResponse:
    """List secret-free BYOK lifecycle, fallback switch, and circuit lock audit events."""
    _, caller_ws, is_admin_scope = _authorize_byok_caller(
        user_api_key_dict,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    scoped_ws: Final = workspace_id if is_admin_scope else (workspace_id or caller_ws)
    return ByokAuditListResponse(data=get_byok_state_manager().list_audit_events(workspace_id=scoped_ws))
