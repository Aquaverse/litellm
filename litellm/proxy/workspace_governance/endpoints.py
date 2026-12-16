"""Management HTTP endpoints for workspace governance, credentials, rollback, and health."""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Depends

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.workspace_governance.hooks import resolve_governance_key_from_auth
from litellm.proxy.workspace_governance.manager import (
    WorkspaceGovernanceManager,
    get_workspace_governance_manager,
)
from litellm.proxy.workspace_governance.models import (
    ConfigRollbackRequest,
    CredentialKind,
    EffectivePolicyResponse,
    GovernanceAuditListResponse,
    GovernanceConfigVersionResponse,
    GovernanceHealthResponse,
    GovernanceKeyIssueRequest,
    GovernanceKeyRecord,
    GovernanceKeyResponse,
    GovernanceKeyRevokeRequest,
    GovernanceKeyRotateRequest,
    HistoricalAccessCheckRequest,
    HistoricalAccessCheckResponse,
    HistoricalResourceRecord,
    HistoricalResourceRegisterRequest,
    WorkspacePolicyUpdateRequest,
    WorkspaceRecord,
    WorkspaceResponse,
    WorkspaceUpsertRequest,
    raise_workspace_governance_http_error,
)
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

router: Final[APIRouter] = APIRouter(tags=["Workspace Governance"])


def _authorize_governance_caller(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    manager: WorkspaceGovernanceManager,
    target_workspace_id: str | None = None,
    require_mutation: bool = True,
) -> tuple[str, str]:
    gov_key: Final[GovernanceKeyRecord | None] = resolve_governance_key_from_auth(
        user_api_key_dict,
        manager,
    )
    if gov_key is not None:
        if gov_key.revoked:
            raise_workspace_governance_http_error(
                401,
                "credential_revoked",
                "This credential has been revoked.",
            )
        if gov_key.key_kind == CredentialKind.INFERENCE:
            raise_workspace_governance_http_error(
                403,
                "inference_key_management_forbidden",
                "Inference credentials cannot call management governance endpoints.",
            )
        if require_mutation and (
            gov_key.key_kind == CredentialKind.ADMIN_VIEW_ONLY
            or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
        ):
            raise_workspace_governance_http_error(
                403,
                "admin_view_only_mutation_forbidden",
                "View-only admin credentials cannot mutate governance configuration.",
            )
        if target_workspace_id is not None and gov_key.workspace_id != target_workspace_id:
            raise_workspace_governance_http_error(
                403,
                "cross_workspace_access_forbidden",
                f"Credential bound to '{gov_key.workspace_id}' cannot manage '{target_workspace_id}'.",
            )
        return (str(user_api_key_dict.user_id or gov_key.subject_id), gov_key.key_id)

    is_admin_role: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    is_view_only_role: Final[bool] = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
    is_mgmt_type: Final[bool] = user_api_key_dict.key_type == LiteLLMKeyType.MANAGEMENT
    if require_mutation:
        if is_view_only_role:
            raise_workspace_governance_http_error(
                403,
                "admin_view_only_mutation_forbidden",
                "View-only admin credentials cannot mutate governance configuration.",
            )
        if not (is_admin_role or is_mgmt_type):
            raise_workspace_governance_http_error(
                403,
                "management_authorization_required",
                "Caller lacks management authorization for workspace governance mutation.",
            )
    elif not (is_admin_role or is_view_only_role or is_mgmt_type):
        raise_workspace_governance_http_error(
            403,
            "management_authorization_required",
            "Caller lacks management authorization for workspace governance inspection.",
        )

    actor_subject: Final[str] = str(user_api_key_dict.user_id or "proxy_admin")
    actor_key: Final[str] = str(user_api_key_dict.token or "admin_token")
    return (actor_subject, actor_key)


@router.post("/management/v1/governance/workspaces", response_model=WorkspaceResponse)
async def upsert_governance_workspace(
    request: WorkspaceUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> WorkspaceResponse:
    """Create or update an isolated governance workspace and optional policy layers."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return manager.upsert_workspace(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/governance/workspaces/policies", response_model=EffectivePolicyResponse)
async def update_governance_workspace_policies(
    request: WorkspacePolicyUpdateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> EffectivePolicyResponse:
    """Update decoupled budget, admission, or content rules for a workspace or organization."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    effective: Final = manager.update_workspace_policy(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )
    return EffectivePolicyResponse(effective_policy=effective)


@router.get("/management/v1/governance/workspaces/{workspace_id}", response_model=WorkspaceResponse)
async def get_governance_workspace(
    workspace_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> WorkspaceResponse:
    """Retrieve isolated workspace metadata while enforcing cross-workspace boundaries."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _ = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    workspace: Final[WorkspaceRecord | None] = manager.resolve_workspace(workspace_id)
    if workspace is None:
        raise_workspace_governance_http_error(
            404,
            "workspace_not_found",
            f"Workspace '{workspace_id}' does not exist.",
        )
    return WorkspaceResponse(workspace=workspace, config_version=manager.current_version)


@router.get(
    "/management/v1/governance/workspaces/{workspace_id}/effective-policy",
    response_model=EffectivePolicyResponse,
)
async def get_governance_effective_policy(
    workspace_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    key_id: str | None = None,
) -> EffectivePolicyResponse:
    """Compute deny-first effective policy across organization, workspace, and optional key."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _ = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    target_key: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_id(key_id) if key_id else None
    if target_key is not None and target_key.workspace_id != workspace_id:
        raise_workspace_governance_http_error(
            403,
            "cross_workspace_access_forbidden",
            f"Key '{key_id}' is not bound to workspace '{workspace_id}'.",
        )
    return EffectivePolicyResponse(effective_policy=manager.resolve_effective_policy(workspace_id, key=target_key))


@router.post("/management/v1/governance/keys", response_model=GovernanceKeyResponse)
async def issue_governance_key(
    request: GovernanceKeyIssueRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceKeyResponse:
    """Issue a workspace-scoped management or inference credential."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return manager.issue_key(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/governance/keys/rotate", response_model=GovernanceKeyResponse)
async def rotate_governance_key(
    request: GovernanceKeyRotateRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceKeyResponse:
    """Rotate a credential with explicit same-subject history migration semantics."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    source: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_id(request.source_key_id)
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=source.workspace_id if source else None,
        require_mutation=True,
    )
    return manager.rotate_key(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/governance/keys/revoke", response_model=GovernanceKeyResponse)
async def revoke_governance_key(
    request: GovernanceKeyRevokeRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceKeyResponse:
    """Immediately revoke a credential and evict stale auth cache entries."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    target: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_id(request.key_id)
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=target.workspace_id if target else None,
        require_mutation=True,
    )
    return manager.revoke_key(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/governance/resources", response_model=HistoricalResourceRecord)
async def register_governance_resource(
    request: HistoricalResourceRegisterRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> HistoricalResourceRecord:
    """Register a protected historical payload, file, batch, cache entry, or export."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return manager.register_historical_resource(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/governance/resources/access", response_model=HistoricalAccessCheckResponse)
async def check_governance_resource_access(
    request: HistoricalAccessCheckRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> HistoricalAccessCheckResponse:
    """Evaluate four-dimensional access intersection for a historical resource read."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    target_key: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_id(request.key_id)
    _ = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=target_key.workspace_id if target_key else None,
        require_mutation=False,
    )
    return manager.check_historical_access(request)


@router.post("/management/v1/governance/config/rollback", response_model=GovernanceConfigVersionResponse)
async def rollback_governance_config(
    request: ConfigRollbackRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceConfigVersionResponse:
    """Rollback governance configuration to target_version while preserving shared quotas."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    actor_subject, actor_key = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=None,
        require_mutation=True,
    )
    return manager.rollback_to_version(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.get("/management/v1/governance/audit", response_model=GovernanceAuditListResponse)
async def list_governance_audit(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceAuditListResponse:
    """Retrieve redacted governance control-plane audit history and version lineage."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _ = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=None,
        require_mutation=False,
    )
    return manager.list_audit_entries()


@router.get("/management/v1/governance/health", response_model=GovernanceHealthResponse)
async def get_governance_health(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> GovernanceHealthResponse:
    """Check management control-plane auth and shared governance KV/quota backend health."""
    manager: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _ = _authorize_governance_caller(
        user_api_key_dict=user_api_key_dict,
        manager=manager,
        target_workspace_id=None,
        require_mutation=False,
    )
    return manager.check_health()
