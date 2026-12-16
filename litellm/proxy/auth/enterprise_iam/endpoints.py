"""HTTP management and federated token exchange endpoints for enterprise IAM."""

from __future__ import annotations

from typing import Annotated, Final

from fastapi import APIRouter, Depends, Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.enterprise_iam.hooks import enforce_enterprise_iam_route_admission
from litellm.proxy.auth.enterprise_iam.manager import (
    EnterpriseIamManager,
    get_enterprise_iam_manager,
)
from litellm.proxy.auth.enterprise_iam.models import (
    ENTERPRISE_IAM_TOKEN_EXCHANGE_ROUTE,
    AccountSecuritySettings,
    AccountSecuritySettingsUpsertRequest,
    EnterpriseIamAuditListResponse,
    FederatedCredentialIssueResponse,
    FederatedResourceAccessRequest,
    FederatedResourceAccessResponse,
    FederatedTokenExchangeRequest,
    FederatedTokenExchangeResponse,
    ScimPersonalKeyIssueRequest,
    ScimSyncResponse,
    ScimUserRecord,
    ScimUserSyncRequest,
    ScimUserUpsertRequest,
    SsoSessionCreateRequest,
    WorkloadTrustPolicyUpsertRequest,
    WorkloadTrustPolicyView,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.workspace_governance.hooks import resolve_governance_key_from_auth
from litellm.proxy.workspace_governance.models import (
    CredentialKind,
    GovernanceKeyRecord,
    raise_workspace_governance_http_error,
)
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType

router: Final[APIRouter] = APIRouter(tags=["Enterprise IAM"])
auth_router: Final[APIRouter] = APIRouter(tags=["Enterprise IAM Auth"])


def _authorize_iam_management_caller(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    iam_manager: EnterpriseIamManager,
    route: str,
    method: str,
    http_request: Request | None = None,
    target_workspace_id: str | None = None,
    require_mutation: bool = True,
) -> tuple[str, str]:
    gov_key: Final[GovernanceKeyRecord | None] = resolve_governance_key_from_auth(
        user_api_key_dict,
        iam_manager.governance_manager,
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
                "Inference credentials cannot call IAM management endpoints.",
            )
        if require_mutation and (
            gov_key.key_kind == CredentialKind.ADMIN_VIEW_ONLY
            or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
        ):
            raise_workspace_governance_http_error(
                403,
                "admin_view_only_mutation_forbidden",
                "View-only admin credentials cannot mutate IAM configuration.",
            )
        if target_workspace_id is not None and gov_key.workspace_id != target_workspace_id:
            raise_workspace_governance_http_error(
                403,
                "cross_workspace_access_forbidden",
                f"Credential bound to '{gov_key.workspace_id}' cannot manage '{target_workspace_id}'.",
            )
        enforce_enterprise_iam_route_admission(
            route=route,
            method=method,
            valid_token=user_api_key_dict,
            key_record=gov_key,
            request=http_request,
            manager=iam_manager,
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
                "View-only admin credentials cannot mutate IAM configuration.",
            )
        if not (is_admin_role or is_mgmt_type):
            raise_workspace_governance_http_error(
                403,
                "management_authorization_required",
                "Caller lacks management authorization for IAM mutation.",
            )
    elif not (is_admin_role or is_view_only_role or is_mgmt_type):
        raise_workspace_governance_http_error(
            403,
            "management_authorization_required",
            "Caller lacks management authorization for IAM inspection.",
        )

    return (str(user_api_key_dict.user_id or "proxy_admin"), str(user_api_key_dict.token or "admin_token"))


@auth_router.post(
    ENTERPRISE_IAM_TOKEN_EXCHANGE_ROUTE,
    response_model=FederatedTokenExchangeResponse,
)
async def exchange_federated_workload_token(
    request: Request,
    body: FederatedTokenExchangeRequest,
) -> FederatedTokenExchangeResponse:
    """Exchange a signed workload or OAuth assertion for a short-lived scoped gateway token."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    forwarded_ip: Final[str | None] = request.headers.get("x-forwarded-for")
    client_ip: Final[str | None] = (
        forwarded_ip.split(",", 1)[0].strip()
        if forwarded_ip
        else (request.client.host if request.client is not None else None)
    )
    resolved_body: Final[FederatedTokenExchangeRequest] = body.model_copy(
        update={
            "source_ip": body.source_ip if body.source_ip is not None else client_ip,
            "origin": body.origin if body.origin is not None else request.headers.get("origin"),
        }
    )
    return iam_manager.exchange_workload_token(resolved_body)


@router.post("/management/v1/iam/workload-trust", response_model=WorkloadTrustPolicyView)
async def upsert_iam_workload_trust(
    request: WorkloadTrustPolicyUpsertRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> WorkloadTrustPolicyView:
    """Register or update a trusted workload identity issuer, application binding, and scope ceiling."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, _actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/workload-trust",
        method="POST",
        http_request=http_request,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return iam_manager.upsert_workload_trust_policy(request, actor_subject_id=actor_subject)


@router.get("/management/v1/iam/workload-trust/{trust_id}", response_model=WorkloadTrustPolicyView)
async def get_iam_workload_trust(
    trust_id: str,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> WorkloadTrustPolicyView:
    """Retrieve public projection of a registered workload identity trust policy."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    policy: Final[WorkloadTrustPolicyView | None] = iam_manager.get_workload_trust_policy(trust_id)
    if policy is None:
        raise_workspace_governance_http_error(
            404,
            "workload_trust_not_found",
            f"Workload trust '{trust_id}' does not exist.",
        )
    assert policy is not None
    _ = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route=f"/management/v1/iam/workload-trust/{trust_id}",
        method="GET",
        http_request=http_request,
        target_workspace_id=policy.workspace_id,
        require_mutation=False,
    )
    return policy


@router.post("/management/v1/iam/sso/sessions", response_model=FederatedCredentialIssueResponse)
async def create_iam_sso_session(
    request: SsoSessionCreateRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> FederatedCredentialIssueResponse:
    """Create a workspace-scoped enterprise SSO session token bounded by SCIM role permissions."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/sso/sessions",
        method="POST",
        http_request=http_request,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return iam_manager.create_sso_session(request, actor_subject_id=actor_subject, actor_key_id=actor_key)


@router.post("/management/v1/iam/scim/v2/users", response_model=ScimUserRecord)
async def upsert_iam_scim_user(
    request: ScimUserUpsertRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ScimUserRecord:
    """Provision or replace an enterprise SCIM user and workspace role memberships."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/scim/v2/users",
        method="POST",
        http_request=http_request,
        target_workspace_id=None,
        require_mutation=True,
    )
    return iam_manager.upsert_scim_user(request, actor_subject_id=actor_subject, actor_key_id=actor_key)


@router.get("/management/v1/iam/scim/v2/users/{subject_id}", response_model=ScimUserRecord)
async def get_iam_scim_user(
    subject_id: str,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ScimUserRecord:
    """Inspect current SCIM user status and workspace role memberships."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    _ = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route=f"/management/v1/iam/scim/v2/users/{subject_id}",
        method="GET",
        http_request=http_request,
        target_workspace_id=None,
        require_mutation=False,
    )
    user: Final[ScimUserRecord | None] = iam_manager.get_scim_user(subject_id)
    if user is None:
        raise_workspace_governance_http_error(
            404,
            "scim_user_not_found",
            f"SCIM user '{subject_id}' does not exist.",
        )
    assert user is not None
    return user


@router.post("/management/v1/iam/scim/v2/users/{subject_id}/sync", response_model=ScimSyncResponse)
async def sync_iam_scim_user(
    subject_id: str,
    request: ScimUserSyncRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ScimSyncResponse:
    """Apply SCIM deactivation, workspace removal, or role changes with instant key revocation."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route=f"/management/v1/iam/scim/v2/users/{subject_id}/sync",
        method="POST",
        http_request=http_request,
        target_workspace_id=None,
        require_mutation=True,
    )
    return iam_manager.sync_scim_user(
        subject_id,
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/iam/personal-keys", response_model=FederatedCredentialIssueResponse)
async def issue_iam_scim_personal_key(
    request: ScimPersonalKeyIssueRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> FederatedCredentialIssueResponse:
    """Issue a SCIM-governed personal key bounded by workspace security settings and role."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/personal-keys",
        method="POST",
        http_request=http_request,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return iam_manager.issue_scim_personal_key(
        request,
        actor_subject_id=actor_subject,
        actor_key_id=actor_key,
    )


@router.post("/management/v1/iam/security-settings", response_model=AccountSecuritySettings)
async def upsert_iam_security_settings(
    request: AccountSecuritySettingsUpsertRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AccountSecuritySettings:
    """Configure workspace credential TTL, CIDR allow/deny, and origin security settings."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    actor_subject, _actor_key = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/security-settings",
        method="POST",
        http_request=http_request,
        target_workspace_id=request.workspace_id,
        require_mutation=True,
    )
    return iam_manager.upsert_security_settings(request, actor_subject_id=actor_subject)


@router.get("/management/v1/iam/security-settings/{workspace_id}", response_model=AccountSecuritySettings)
async def get_iam_security_settings(
    workspace_id: str,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AccountSecuritySettings:
    """Retrieve workspace account and credential security settings."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    _ = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route=f"/management/v1/iam/security-settings/{workspace_id}",
        method="GET",
        http_request=http_request,
        target_workspace_id=workspace_id,
        require_mutation=False,
    )
    settings: Final[AccountSecuritySettings | None] = iam_manager.get_security_settings(workspace_id)
    if settings is None:
        raise_workspace_governance_http_error(
            404,
            "security_settings_not_found",
            f"Security settings for workspace '{workspace_id}' do not exist.",
        )
    assert settings is not None
    return settings


@router.post("/management/v1/iam/resources/access", response_model=FederatedResourceAccessResponse)
async def check_iam_federated_resource_access(
    request: FederatedResourceAccessRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> FederatedResourceAccessResponse:
    """Evaluate 4D resource access combining live SCIM state, security settings, and resource grants."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    target_key: Final[GovernanceKeyRecord | None] = iam_manager.governance_manager.resolve_key_by_id(request.key_id)
    _ = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/resources/access",
        method="POST",
        http_request=http_request,
        target_workspace_id=target_key.workspace_id if target_key else None,
        require_mutation=False,
    )
    return iam_manager.evaluate_federated_resource_access(request)


@router.get("/management/v1/iam/audit", response_model=EnterpriseIamAuditListResponse)
async def list_iam_audit_events(
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> EnterpriseIamAuditListResponse:
    """List chronological secret-free enterprise IAM admission and security audit events."""
    iam_manager: Final[EnterpriseIamManager] = get_enterprise_iam_manager()
    _ = _authorize_iam_management_caller(
        user_api_key_dict=user_api_key_dict,
        iam_manager=iam_manager,
        route="/management/v1/iam/audit",
        method="GET",
        http_request=http_request,
        target_workspace_id=None,
        require_mutation=False,
    )
    return iam_manager.list_audit_events()
