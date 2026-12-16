"""Unit and integration tests for enterprise federated IAM, 4D permissions, and security settings."""

from __future__ import annotations

import json
import time
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.enterprise_iam import (
    AccountSecuritySettingsUpsertRequest,
    EnterpriseIamAuditListResponse,
    EnterpriseIamManager,
    EnterpriseIamVerificationError,
    FederatedIdentityKind,
    FederatedResourceAccessRequest,
    FederatedTokenExchangeRequest,
    FederatedTokenExchangeResponse,
    ScimPersonalKeyIssueRequest,
    ScimUserSyncRequest,
    ScimUserUpsertRequest,
    ScimWorkspaceMembership,
    SsoSessionCreateRequest,
    WorkloadTrustPolicyUpsertRequest,
    WorkspaceMemberRole,
    build_hs256_jwt_assertion,
    get_enterprise_iam_manager,
    reset_enterprise_iam_manager,
    verify_hs256_jwt_assertion,
)
from litellm.proxy.auth.enterprise_iam.endpoints import auth_router, router
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.workspace_governance import (
    CredentialKind,
    GovernanceKeyIssueRequest,
    HistoricalAccessCheckRequest,
    HistoricalResourceRegisterRequest,
    HistoricalResourceType,
    WorkspaceGovernanceManager,
    WorkspaceManagedResourceAccessChecker,
    WorkspaceUpsertRequest,
    enforce_workspace_credential_route_boundary,
    enforce_workspace_pre_call_governance,
    get_workspace_governance_manager,
    reset_workspace_governance_manager,
)


@pytest.fixture(autouse=True)
def isolated_enterprise_iam_managers() -> None:
    """Reset workspace governance and enterprise IAM singletons around every test."""
    reset_enterprise_iam_manager()
    reset_workspace_governance_manager()


def _error_code(exc: HTTPException) -> str:
    detail: Final[object] = exc.detail
    if is_str_keyed_dict(detail):
        err_obj: Final[object] = detail.get("error")
        if is_str_keyed_dict(err_obj):
            code: Final[object] = err_obj.get("code")
            return str(code) if code is not None else ""
        top_code: Final[object] = detail.get("error_code")
        return str(top_code) if top_code is not None else ""
    return str(detail)


def _setup_workspaces(gov_mgr: WorkspaceGovernanceManager) -> None:
    _ = gov_mgr.upsert_workspace(
        WorkspaceUpsertRequest(
            workspace_id="ws-alpha",
            organization_id="org-acme",
            name="Workspace Alpha",
            active=True,
        ),
        actor_subject_id="admin:root",
        actor_key_id="key_admin",
    )
    _ = gov_mgr.upsert_workspace(
        WorkspaceUpsertRequest(
            workspace_id="ws-beta",
            organization_id="org-acme",
            name="Workspace Beta",
            active=True,
        ),
        actor_subject_id="admin:root",
        actor_key_id="key_admin",
    )


def _make_iam_test_app(auth_holder: list[UserAPIKeyAuth]) -> TestClient:
    app: Final = FastAPI()
    app.include_router(auth_router)
    app.include_router(router)

    async def override_auth() -> UserAPIKeyAuth:
        return auth_holder[0]

    app.dependency_overrides[user_api_key_auth] = override_auth
    return TestClient(app)


def test_ac1_workload_identity_short_lived_scoped_token_and_strict_boundaries() -> None:
    """AC-1: Workload/OAuth token binds app, workspace, and scopes while denying ungranted ops with 403."""
    gov_mgr: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _setup_workspaces(gov_mgr)
    iam_mgr: Final[EnterpriseIamManager] = get_enterprise_iam_manager()

    hmac_secret: Final[str] = "super-secret-workload-hmac-key-0123456789"
    trust_view: Final = iam_mgr.upsert_workload_trust_policy(
        WorkloadTrustPolicyUpsertRequest(
            trust_id="trust-billing-agent",
            organization_id="org-acme",
            workspace_id="ws-alpha",
            application_id="svc-billing-agent",
            issuer="https://idp.example.internal",
            audience="litellm-gateway",
            shared_hmac_secret=hmac_secret,
            allowed_subjects=("spiffe://prod/ns/billing/sa/worker",),
            max_allowed_scopes=("inference:chat", "inference:responses"),
            max_token_ttl_seconds=600,
            identity_kind=FederatedIdentityKind.WORKLOAD_IDENTITY,
        ),
        actor_subject_id="admin:root",
    )
    assert hmac_secret not in json.dumps(trust_view.model_dump(mode="json"))

    admin_auth: Final[UserAPIKeyAuth] = UserAPIKeyAuth(
        api_key="admin-key",
        user_id="admin:root",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    auth_holder: Final[list[UserAPIKeyAuth]] = [admin_auth]  # mutable-ok: test auth override
    client: Final[TestClient] = _make_iam_test_app(auth_holder)

    now_epoch: Final[float] = 1_700_000_000.0
    valid_jwt: Final[str] = build_hs256_jwt_assertion(
        iss="https://idp.example.internal",
        sub="spiffe://prod/ns/billing/sa/worker",
        aud="litellm-gateway",
        exp=now_epoch + 300.0,
        jti="jti-ac1-001",
        shared_secret=hmac_secret,
        application_id="svc-billing-agent",
        scopes=("inference:chat", "inference:responses"),
    )

    exchange_res: Final = client.post(
        "/v1/iam/oauth/token-exchange",
        json={
            "trust_id": "trust-billing-agent",
            "assertion_jwt": valid_jwt,
            "application_id": "svc-billing-agent",
            "workspace_id": "ws-alpha",
            "requested_scopes": ["inference:chat"],
            "requested_ttl_seconds": 300,
            "now_epoch": now_epoch,
        },
    )
    assert exchange_res.status_code == 200
    payload: Final[FederatedTokenExchangeResponse] = FederatedTokenExchangeResponse.model_validate_json(
        exchange_res.text
    )
    assert payload.application_id == "svc-billing-agent"
    assert payload.workspace_id == "ws-alpha"
    assert payload.subject_id == "app:svc-billing-agent"
    assert payload.granted_scopes == ("inference:chat",)
    access_token: Final[str] = payload.access_token
    key_id: Final[str] = payload.governance_key_id

    workload_auth: Final[UserAPIKeyAuth] = UserAPIKeyAuth(
        api_key=access_token,
        token=key_id,
        user_id="app:svc-billing-agent",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"iam_now_epoch": now_epoch + 10.0, "application_id": "svc-billing-agent"},
    )

    enforce_workspace_credential_route_boundary(
        route="/v1/chat/completions",
        valid_token=workload_auth,
        manager=gov_mgr,
    )

    with pytest.raises(HTTPException) as embed_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/embeddings",
            valid_token=workload_auth,
            manager=gov_mgr,
        )
    assert embed_exc.value.status_code == 403
    assert _error_code(embed_exc.value) == "federated_scope_denied"

    with pytest.raises(HTTPException) as history_route_exc:
        enforce_workspace_credential_route_boundary(
            route="/logs",
            valid_token=workload_auth,
            manager=gov_mgr,
        )
    assert history_route_exc.value.status_code == 403
    assert _error_code(history_route_exc.value) == "federated_scope_denied"

    with pytest.raises(HTTPException) as file_content_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/files/file-123/content",
            valid_token=workload_auth,
            manager=gov_mgr,
        )
    assert file_content_exc.value.status_code == 403
    assert _error_code(file_content_exc.value) == "federated_scope_denied"

    with pytest.raises(HTTPException) as mgmt_route_exc:
        enforce_workspace_credential_route_boundary(
            route="/management/v1/iam/security-settings",
            valid_token=workload_auth,
            manager=gov_mgr,
        )
    assert mgmt_route_exc.value.status_code == 403
    assert _error_code(mgmt_route_exc.value) == "inference_key_management_forbidden"

    auth_holder[0] = workload_auth
    mgmt_endpoint_res: Final = client.post(
        "/management/v1/iam/security-settings",
        json={
            "workspace_id": "ws-alpha",
            "organization_id": "org-acme",
        },
    )
    assert mgmt_endpoint_res.status_code == 403

    spoofed_app_auth: Final[UserAPIKeyAuth] = UserAPIKeyAuth(
        api_key=access_token,
        token=key_id,
        user_id="app:svc-billing-agent",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"iam_now_epoch": now_epoch + 10.0, "application_id": "svc-other-app"},
    )
    with pytest.raises(HTTPException) as spoof_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/chat/completions",
            valid_token=spoofed_app_auth,
            manager=gov_mgr,
        )
    assert spoof_exc.value.status_code == 403
    assert _error_code(spoof_exc.value) == "application_subject_mismatch"

    cross_ws_auth: Final[UserAPIKeyAuth] = UserAPIKeyAuth(
        api_key=access_token,
        token=key_id,
        user_id="app:svc-billing-agent",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"requested_workspace_id": "ws-beta", "iam_now_epoch": now_epoch + 10.0},
    )
    with pytest.raises(HTTPException) as cross_ws_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/chat/completions",
            valid_token=cross_ws_auth,
            manager=gov_mgr,
        )
    assert cross_ws_exc.value.status_code == 403
    assert _error_code(cross_ws_exc.value) == "cross_workspace_access_forbidden"

    _ = gov_mgr.register_historical_resource(
        HistoricalResourceRegisterRequest(
            resource_id="res-app-history-1",
            resource_type=HistoricalResourceType.HISTORY_PAYLOAD,
            organization_id="org-acme",
            workspace_id="ws-alpha",
            owner_subject_id="app:svc-billing-agent",
            grantor_key_id=key_id,
        ),
        actor_subject_id="admin:root",
        actor_key_id="key_admin",
    )
    res_check: Final = iam_mgr.evaluate_federated_resource_access(
        FederatedResourceAccessRequest(
            resource_id="res-app-history-1",
            key_id=key_id,
            actor_subject_id="app:svc-billing-agent",
            application_id="svc-billing-agent",
            now_epoch=now_epoch + 10.0,
        )
    )
    assert res_check.allowed is False
    assert res_check.reason_code == "federated_scope_denied"

    wildcard_jwt: Final[str] = build_hs256_jwt_assertion(
        iss="https://idp.example.internal",
        sub="spiffe://prod/ns/billing/sa/worker",
        aud="litellm-gateway",
        exp=now_epoch + 300.0,
        jti="jti-ac1-002",
        shared_secret=hmac_secret,
        application_id="svc-billing-agent",
    )
    for bad_scopes, expected_code in (
        (("inference:*",), "wildcard_scope_forbidden"),
        ((), "empty_scopes_forbidden"),
        (("inference:embeddings",), "requested_scope_exceeds_trust_policy"),
        (("management:write", "inference:chat"), "mixed_management_inference_scopes_forbidden"),
    ):
        with pytest.raises(HTTPException) as scope_exc:
            _ = iam_mgr.exchange_workload_token(
                FederatedTokenExchangeRequest(
                    trust_id="trust-billing-agent",
                    assertion_jwt=wildcard_jwt,
                    application_id="svc-billing-agent",
                    workspace_id="ws-alpha",
                    requested_scopes=bad_scopes,
                    requested_ttl_seconds=120,
                    now_epoch=now_epoch,
                )
            )
        assert scope_exc.value.status_code == 403
        assert _error_code(scope_exc.value) == expected_code

    tampered_jwt: Final[str] = f"{valid_jwt[:-4]}AAAA"
    with pytest.raises(HTTPException) as bad_sig_exc:
        _ = iam_mgr.exchange_workload_token(
            FederatedTokenExchangeRequest(
                trust_id="trust-billing-agent",
                assertion_jwt=tampered_jwt,
                application_id="svc-billing-agent",
                workspace_id="ws-alpha",
                requested_scopes=("inference:chat",),
                now_epoch=now_epoch,
            )
        )
    assert _error_code(bad_sig_exc.value) == "invalid_jwt_signature"


@pytest.mark.asyncio
async def test_ac2_scim_sync_role_downgrade_deactivation_and_5_resource_4d_matrix() -> None:
    """AC-2: SCIM deactivation, removal, and downgrade deny personal keys and 5 resource classes immediately."""
    gov_mgr: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _setup_workspaces(gov_mgr)
    iam_mgr: Final[EnterpriseIamManager] = get_enterprise_iam_manager()

    _ = iam_mgr.upsert_scim_user(
        ScimUserUpsertRequest(
            subject_id="user:alice",
            organization_id="org-acme",
            email="alice@example.com",
            active=True,
            workspace_memberships=(
                ScimWorkspaceMembership(workspace_id="ws-alpha", role=WorkspaceMemberRole.DEVELOPER),
            ),
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    _ = iam_mgr.upsert_scim_user(
        ScimUserUpsertRequest(
            subject_id="user:bob",
            organization_id="org-acme",
            email="bob@example.com",
            active=True,
            workspace_memberships=(
                ScimWorkspaceMembership(workspace_id="ws-alpha", role=WorkspaceMemberRole.DEVELOPER),
            ),
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    _ = iam_mgr.upsert_scim_user(
        ScimUserUpsertRequest(
            subject_id="user:carol",
            organization_id="org-acme",
            email="carol@example.com",
            active=True,
            workspace_memberships=(
                ScimWorkspaceMembership(workspace_id="ws-beta", role=WorkspaceMemberRole.DEVELOPER),
            ),
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )

    now_epoch: Final[float] = time.time()
    alice_pk = iam_mgr.issue_scim_personal_key(
        ScimPersonalKeyIssueRequest(
            key_id="pk-alice-1",
            subject_id="user:alice",
            workspace_id="ws-alpha",
            requested_scopes=(
                "inference:chat",
                "history:read",
                "resource:history_payload:read",
                "resource:file:read",
                "resource:batch:read",
                "resource:cache:read",
                "resource:export:read",
            ),
            ttl_seconds=3600,
            now_epoch=now_epoch,
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    alice_sso = iam_mgr.create_sso_session(
        SsoSessionCreateRequest(
            subject_id="user:alice",
            workspace_id="ws-alpha",
            idp_issuer="https://sso.acme.internal",
            audience="litellm-gateway",
            requested_scopes=("inference:chat", "history:read"),
            ttl_seconds=1800,
            session_jti="sso-jti-alice-1",
            now_epoch=now_epoch,
        ),
        actor_subject_id="sso-idp",
        actor_key_id="sso-sync-key",
    )
    bob_pk = iam_mgr.issue_scim_personal_key(
        ScimPersonalKeyIssueRequest(
            key_id="pk-bob-1",
            subject_id="user:bob",
            workspace_id="ws-alpha",
            requested_scopes=("inference:chat", "history:read"),
            ttl_seconds=3600,
            now_epoch=now_epoch,
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    carol_pk = iam_mgr.issue_scim_personal_key(
        ScimPersonalKeyIssueRequest(
            key_id="pk-carol-1",
            subject_id="user:carol",
            workspace_id="ws-beta",
            requested_scopes=("inference:chat", "history:read"),
            ttl_seconds=3600,
            now_epoch=now_epoch,
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )

    alice_only_resources: Final[tuple[tuple[str, HistoricalResourceType], ...]] = (
        ("hist-alice-1", HistoricalResourceType.HISTORY_PAYLOAD),
        ("file-alice-1", HistoricalResourceType.FILE),
        ("batch-alice-1", HistoricalResourceType.BATCH),
        ("cache-alice-1", HistoricalResourceType.CACHE),
        ("export-alice-1", HistoricalResourceType.EXPORT),
    )
    shared_with_bob_resources: Final[tuple[tuple[str, HistoricalResourceType], ...]] = (
        ("hist-shared-1", HistoricalResourceType.HISTORY_PAYLOAD),
        ("file-shared-1", HistoricalResourceType.FILE),
        ("batch-shared-1", HistoricalResourceType.BATCH),
        ("cache-shared-1", HistoricalResourceType.CACHE),
        ("export-shared-1", HistoricalResourceType.EXPORT),
    )
    for res_id, res_type in alice_only_resources:
        _ = gov_mgr.register_historical_resource(
            HistoricalResourceRegisterRequest(
                resource_id=res_id,
                resource_type=res_type,
                organization_id="org-acme",
                workspace_id="ws-alpha",
                owner_subject_id="user:alice",
                grantor_key_id="pk-alice-1",
                created_at_epoch=now_epoch + 1.0,
            ),
            actor_subject_id="admin:root",
            actor_key_id="key_admin",
        )
    for res_id, res_type in shared_with_bob_resources:
        _ = gov_mgr.register_historical_resource(
            HistoricalResourceRegisterRequest(
                resource_id=res_id,
                resource_type=res_type,
                organization_id="org-acme",
                workspace_id="ws-alpha",
                owner_subject_id="user:alice",
                grantor_key_id="pk-alice-1",
                authorized_subjects=("user:alice", "user:bob"),
                created_at_epoch=now_epoch + 1.0,
            ),
            actor_subject_id="admin:root",
            actor_key_id="key_admin",
        )

    checker: Final = WorkspaceManagedResourceAccessChecker(gov_mgr)
    alice_auth: Final = UserAPIKeyAuth(
        api_key=alice_pk.access_token,
        token="pk-alice-1",
        user_id="user:alice",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"iam_now_epoch": now_epoch + 5.0},
    )
    assert await checker.can_user_call_unified_file_id("file-alice-1", alice_auth) is True

    for res_id, _res_type in (*alice_only_resources, *shared_with_bob_resources):
        allow_res = iam_mgr.evaluate_federated_resource_access(
            FederatedResourceAccessRequest(
                resource_id=res_id,
                key_id="pk-alice-1",
                actor_subject_id="user:alice",
                now_epoch=now_epoch + 5.0,
            )
        )
        assert allow_res.allowed is True

        carol_cross_ws = iam_mgr.evaluate_federated_resource_access(
            FederatedResourceAccessRequest(
                resource_id=res_id,
                key_id="pk-carol-1",
                actor_subject_id="user:carol",
                now_epoch=now_epoch + 5.0,
            )
        )
        assert carol_cross_ws.allowed is False
        assert carol_cross_ws.reason_code == "cross_workspace_access_forbidden"

    # 1. Downgrade Alice from DEVELOPER -> INFERENCE_CALLER: old over-scoped keys revoked & all 5 history resources denied.
    downgrade_sync: Final = iam_mgr.sync_scim_user(
        "user:alice",
        ScimUserSyncRequest(
            active=True,
            workspace_memberships=(
                ScimWorkspaceMembership(workspace_id="ws-alpha", role=WorkspaceMemberRole.INFERENCE_CALLER),
            ),
            reason="role_downgraded_to_inference_caller",
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    assert "pk-alice-1" in downgrade_sync.revoked_governance_key_ids
    assert alice_sso.governance_key.key_id in downgrade_sync.revoked_governance_key_ids

    with pytest.raises(HTTPException) as revoked_route_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/chat/completions",
            valid_token=alice_auth,
            manager=gov_mgr,
        )
    assert revoked_route_exc.value.status_code == 401
    assert _error_code(revoked_route_exc.value) == "credential_revoked"

    alice_chat_only = iam_mgr.issue_scim_personal_key(
        ScimPersonalKeyIssueRequest(
            key_id="pk-alice-chat-2",
            subject_id="user:alice",
            workspace_id="ws-alpha",
            requested_scopes=("inference:chat",),
            ttl_seconds=1800,
            now_epoch=now_epoch + 10.0,
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    alice_chat_auth: Final = UserAPIKeyAuth(
        api_key=alice_chat_only.access_token,
        token="pk-alice-chat-2",
        user_id="user:alice",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"iam_now_epoch": now_epoch + 15.0},
    )
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "openai/gpt-4o", "metadata": {"iam_now_epoch": now_epoch + 15.0}},
        user_api_key_dict=alice_chat_auth,
        route="/v1/chat/completions",
        manager=gov_mgr,
    )
    for res_id, _res_type in alice_only_resources:
        denied_history = iam_mgr.evaluate_federated_resource_access(
            FederatedResourceAccessRequest(
                resource_id=res_id,
                key_id="pk-alice-chat-2",
                actor_subject_id="user:alice",
                now_epoch=now_epoch + 15.0,
            )
        )
        assert denied_history.allowed is False
        assert denied_history.reason_code == "scim_role_permission_denied"
        gov_direct = gov_mgr.check_historical_access(
            HistoricalAccessCheckRequest(
                resource_id=res_id,
                key_id="pk-alice-chat-2",
                actor_subject_id="user:alice",
            )
        )
        assert gov_direct.allowed is False
        assert gov_direct.reason_code == "scim_role_permission_denied"

    # 2. Deactivate Alice completely via SCIM -> remaining personal key revoked & next call/read fails immediately.
    deactivate_sync: Final = iam_mgr.sync_scim_user(
        "user:alice",
        ScimUserSyncRequest(
            active=False,
            workspace_memberships=(),
            reason="employee_offboarded",
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    assert "pk-alice-chat-2" in deactivate_sync.revoked_governance_key_ids

    with pytest.raises(HTTPException) as offboard_precall_exc:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "openai/gpt-4o", "metadata": {"iam_now_epoch": now_epoch + 20.0}},
            user_api_key_dict=alice_chat_auth,
            route="/v1/chat/completions",
            manager=gov_mgr,
        )
    assert offboard_precall_exc.value.status_code == 401
    assert _error_code(offboard_precall_exc.value) == "credential_revoked"

    assert await checker.can_user_call_unified_object_id("batch-alice-1", alice_chat_auth) is False

    # Bob has explicit independent grant on Set 2 -> retains Set 2 access, still denied on Set 1.
    bob_auth: Final = UserAPIKeyAuth(
        api_key=bob_pk.access_token,
        token="pk-bob-1",
        user_id="user:bob",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"iam_now_epoch": now_epoch + 20.0},
    )
    assert await checker.can_user_call_unified_file_id("file-shared-1", bob_auth) is True
    assert await checker.can_user_call_unified_file_id("file-alice-1", bob_auth) is False

    for res_id, _ in shared_with_bob_resources:
        assert (
            iam_mgr.evaluate_federated_resource_access(
                FederatedResourceAccessRequest(
                    resource_id=res_id,
                    key_id="pk-bob-1",
                    actor_subject_id="user:bob",
                    now_epoch=now_epoch + 20.0,
                )
            ).allowed
            is True
        )
    for res_id, _ in alice_only_resources:
        assert (
            iam_mgr.evaluate_federated_resource_access(
                FederatedResourceAccessRequest(
                    resource_id=res_id,
                    key_id="pk-bob-1",
                    actor_subject_id="user:bob",
                    now_epoch=now_epoch + 20.0,
                )
            ).reason_code
            == "subject_permission_denied"
        )

    # 3. Remove Bob from ws-alpha while keeping active=True -> immediate workspace membership revocation.
    _ = iam_mgr.sync_scim_user(
        "user:bob",
        ScimUserSyncRequest(
            active=True,
            workspace_memberships=(),
            reason="removed_from_ws_alpha",
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    assert (
        iam_mgr.evaluate_federated_resource_access(
            FederatedResourceAccessRequest(
                resource_id="file-shared-1",
                key_id="pk-bob-1",
                actor_subject_id="user:bob",
                now_epoch=now_epoch + 25.0,
            )
        ).reason_code
        == "credential_revoked"
    )
    assert carol_pk.governance_key.revoked is False


@pytest.mark.asyncio
async def test_ac3_security_settings_and_secret_free_audit_events() -> None:
    """AC-3: Security settings block TTL, expiry, static workload keys, CIDR/IP, origin, issuer, JTI replay."""
    gov_mgr: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _setup_workspaces(gov_mgr)
    iam_mgr: Final[EnterpriseIamManager] = get_enterprise_iam_manager()

    _ = iam_mgr.upsert_security_settings(
        AccountSecuritySettingsUpsertRequest(
            workspace_id="ws-alpha",
            organization_id="org-acme",
            require_credential_expiration=True,
            max_credential_ttl_seconds=600,
            allowed_source_cidrs=("10.20.0.0/16", "2001:db8:10::/48"),
            denied_source_cidrs=("10.20.99.0/24",),
            require_source_ip_when_cidr_configured=True,
            allowed_origins=("https://app.acme.internal",),
            allowed_oidc_issuers=("https://trusted-idp.acme.internal",),
            allowed_audiences=("litellm-gateway",),
            enforce_jti_replay_protection=True,
            block_static_long_lived_keys_for_workloads=True,
        ),
        actor_subject_id="sec-admin",
    )

    hmac_secret: Final[str] = "trusted-hmac-secret-ac3-0123456789abcdef"
    _ = iam_mgr.upsert_workload_trust_policy(
        WorkloadTrustPolicyUpsertRequest(
            trust_id="trust-sec-test",
            organization_id="org-acme",
            workspace_id="ws-alpha",
            application_id="svc-rag-worker",
            issuer="https://trusted-idp.acme.internal",
            audience="litellm-gateway",
            shared_hmac_secret=hmac_secret,
            allowed_subjects=("spiffe://prod/rag",),
            max_allowed_scopes=("inference:chat",),
            max_token_ttl_seconds=900,
        ),
        actor_subject_id="sec-admin",
    )
    _ = iam_mgr.upsert_workload_trust_policy(
        WorkloadTrustPolicyUpsertRequest(
            trust_id="trust-untrusted-issuer",
            organization_id="org-acme",
            workspace_id="ws-alpha",
            application_id="svc-rogue",
            issuer="https://rogue-idp.example.com",
            audience="litellm-gateway",
            shared_hmac_secret="rogue-hmac-secret-ac3-0123456789abcdef",
            allowed_subjects=("spiffe://prod/rogue",),
            max_allowed_scopes=("inference:chat",),
            max_token_ttl_seconds=300,
        ),
        actor_subject_id="sec-admin",
    )

    now_epoch: Final[float] = 1_700_000_000.0
    rogue_jwt: Final[str] = build_hs256_jwt_assertion(
        iss="https://rogue-idp.example.com",
        sub="spiffe://prod/rogue",
        aud="litellm-gateway",
        exp=now_epoch + 200.0,
        jti="jti-rogue-1",
        shared_secret="rogue-hmac-secret-ac3-0123456789abcdef",
    )
    with pytest.raises(HTTPException) as issuer_exc:
        _ = iam_mgr.exchange_workload_token(
            FederatedTokenExchangeRequest(
                trust_id="trust-untrusted-issuer",
                assertion_jwt=rogue_jwt,
                application_id="svc-rogue",
                workspace_id="ws-alpha",
                requested_scopes=("inference:chat",),
                source_ip="10.20.1.5",
                origin="https://app.acme.internal",
                now_epoch=now_epoch,
            )
        )
    assert _error_code(issuer_exc.value) == "oidc_issuer_not_allowed"

    valid_jwt: Final[str] = build_hs256_jwt_assertion(
        iss="https://trusted-idp.acme.internal",
        sub="spiffe://prod/rag",
        aud="litellm-gateway",
        exp=now_epoch + 500.0,
        jti="jti-rag-001",
        shared_secret=hmac_secret,
    )
    with pytest.raises(HTTPException) as ttl_exc:
        _ = iam_mgr.exchange_workload_token(
            FederatedTokenExchangeRequest(
                trust_id="trust-sec-test",
                assertion_jwt=valid_jwt,
                application_id="svc-rag-worker",
                workspace_id="ws-alpha",
                requested_scopes=("inference:chat",),
                requested_ttl_seconds=700,
                source_ip="10.20.1.5",
                origin="https://app.acme.internal",
                now_epoch=now_epoch,
            )
        )
    assert _error_code(ttl_exc.value) == "credential_ttl_exceeds_max"

    exchanged: Final = iam_mgr.exchange_workload_token(
        FederatedTokenExchangeRequest(
            trust_id="trust-sec-test",
            assertion_jwt=valid_jwt,
            application_id="svc-rag-worker",
            workspace_id="ws-alpha",
            requested_scopes=("inference:chat",),
            requested_ttl_seconds=120,
            source_ip="10.20.1.5",
            origin="https://app.acme.internal",
            now_epoch=now_epoch,
        )
    )

    with pytest.raises(HTTPException) as replay_exc:
        _ = iam_mgr.exchange_workload_token(
            FederatedTokenExchangeRequest(
                trust_id="trust-sec-test",
                assertion_jwt=valid_jwt,
                application_id="svc-rag-worker",
                workspace_id="ws-alpha",
                requested_scopes=("inference:chat",),
                requested_ttl_seconds=120,
                source_ip="10.20.1.5",
                origin="https://app.acme.internal",
                now_epoch=now_epoch + 5.0,
            )
        )
    assert _error_code(replay_exc.value) == "assertion_jti_replayed"

    allowed_ipv6_auth: Final = UserAPIKeyAuth(
        api_key=exchanged.access_token,
        token=exchanged.governance_key_id,
        user_id="app:svc-rag-worker",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={
            "source_ip": "2001:db8:10::42",
            "origin": "https://app.acme.internal",
            "iam_now_epoch": now_epoch + 30.0,
        },
    )
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "openai/gpt-4o", "metadata": {"iam_now_epoch": now_epoch + 30.0}},
        user_api_key_dict=allowed_ipv6_auth,
        route="/v1/chat/completions",
        manager=gov_mgr,
    )

    for bad_meta, expected_code, expected_status in (
        (
            {"source_ip": "10.20.99.5", "origin": "https://app.acme.internal", "iam_now_epoch": now_epoch + 30.0},
            "source_ip_denied",
            403,
        ),
        (
            {"source_ip": "192.168.1.5", "origin": "https://app.acme.internal", "iam_now_epoch": now_epoch + 30.0},
            "source_ip_not_allowed",
            403,
        ),
        ({"origin": "https://app.acme.internal", "iam_now_epoch": now_epoch + 30.0}, "source_ip_missing", 403),
        (
            {"source_ip": "10.20.1.5", "origin": "https://evil.example.com", "iam_now_epoch": now_epoch + 30.0},
            "origin_not_allowed",
            403,
        ),
        ({"source_ip": "10.20.1.5", "iam_now_epoch": now_epoch + 30.0}, "origin_missing", 403),
        (
            {"source_ip": "10.20.1.5", "origin": "https://app.acme.internal", "iam_now_epoch": now_epoch + 150.0},
            "credential_expired",
            401,
        ),
    ):
        bad_auth = UserAPIKeyAuth(
            api_key=exchanged.access_token,
            token=exchanged.governance_key_id,
            user_id="app:svc-rag-worker",
            user_role=LitellmUserRoles.INTERNAL_USER,
            metadata=bad_meta,
        )
        with pytest.raises(HTTPException) as sec_exc:
            enforce_workspace_credential_route_boundary(
                route="/v1/chat/completions",
                valid_token=bad_auth,
                manager=gov_mgr,
            )
        assert sec_exc.value.status_code == expected_status
        assert _error_code(sec_exc.value) == expected_code

    static_workload_key = gov_mgr.issue_key(
        GovernanceKeyIssueRequest(
            key_id="static-app-key-1",
            raw_token="sk-static-workload-secret-value",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-acme",
            workspace_id="ws-alpha",
            subject_id="app:legacy-daemon",
            allowed_scopes=("inference:chat",),
        ),
        actor_subject_id="admin:root",
        actor_key_id="key_admin",
    )
    static_auth: Final = UserAPIKeyAuth(
        api_key=static_workload_key.issued_token,
        token="static-app-key-1",
        user_id="app:legacy-daemon",
        user_role=LitellmUserRoles.INTERNAL_USER,
        metadata={"source_ip": "10.20.1.5", "origin": "https://app.acme.internal"},
    )
    with pytest.raises(HTTPException) as static_exc:
        enforce_workspace_credential_route_boundary(
            route="/v1/chat/completions",
            valid_token=static_auth,
            manager=gov_mgr,
        )
    assert _error_code(static_exc.value) == "workload_static_key_forbidden"

    _ = iam_mgr.upsert_scim_user(
        ScimUserUpsertRequest(
            subject_id="user:dave",
            organization_id="org-acme",
            active=True,
            workspace_memberships=(
                ScimWorkspaceMembership(workspace_id="ws-alpha", role=WorkspaceMemberRole.DEVELOPER),
            ),
        ),
        actor_subject_id="scim-idp",
        actor_key_id="scim-sync-key",
    )
    with pytest.raises(HTTPException) as non_expiring_exc:
        _ = iam_mgr.issue_scim_personal_key(
            ScimPersonalKeyIssueRequest(
                subject_id="user:dave",
                workspace_id="ws-alpha",
                requested_scopes=("inference:chat",),
                ttl_seconds=None,
                source_ip="10.20.1.5",
                origin="https://app.acme.internal",
            ),
            actor_subject_id="scim-idp",
            actor_key_id="scim-sync-key",
        )
    assert _error_code(non_expiring_exc.value) == "credential_expiration_required"

    admin_auth: Final = UserAPIKeyAuth(
        api_key="admin-key",
        user_id="admin:root",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    client: Final = _make_iam_test_app([admin_auth])
    audit_res: Final = client.get("/management/v1/iam/audit")
    assert audit_res.status_code == 200
    audit_blob: Final[str] = audit_res.text
    assert hmac_secret not in audit_blob
    assert valid_jwt not in audit_blob
    assert exchanged.access_token not in audit_blob
    assert "sk-static-workload-secret-value" not in audit_blob
    audit_payload: Final[EnterpriseIamAuditListResponse] = EnterpriseIamAuditListResponse.model_validate_json(
        audit_blob
    )
    event_reasons: Final = {ev.reason_code for ev in audit_payload.events}
    assert {
        "oidc_issuer_not_allowed",
        "credential_ttl_exceeds_max",
        "assertion_jti_replayed",
        "source_ip_denied",
        "source_ip_not_allowed",
        "source_ip_missing",
        "origin_not_allowed",
        "origin_missing",
        "credential_expired",
        "workload_static_key_forbidden",
        "credential_expiration_required",
    }.issubset(event_reasons)


def test_jwt_verifier_and_view_only_route_guards() -> None:
    """Verify JWT error codes and view-only admin write blocking on IAM routes."""
    now_epoch: Final[float] = 1_700_000_000.0
    expired_token: Final = build_hs256_jwt_assertion(
        iss="https://idp.acme.internal",
        sub="spiffe://prod/job",
        aud="litellm-gateway",
        exp=now_epoch - 1.0,
        jti="jti-exp-1",
        shared_secret="secret-material-at-least-16-chars",
    )
    with pytest.raises(EnterpriseIamVerificationError) as exp_err:
        _ = verify_hs256_jwt_assertion(
            token=expired_token,
            shared_secret="secret-material-at-least-16-chars",
            expected_issuer="https://idp.acme.internal",
            expected_audience="litellm-gateway",
            now_epoch=now_epoch,
        )
    assert exp_err.value.reason_code == "jwt_expired"

    gov_mgr: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    _setup_workspaces(gov_mgr)
    view_only_token: Final = UserAPIKeyAuth(
        user_id="viewer:root",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )
    get_req: Final = Request({"type": "http", "method": "GET", "path": "/management/v1/iam/audit", "headers": []})
    post_req: Final = Request(
        {"type": "http", "method": "POST", "path": "/management/v1/iam/security-settings", "headers": []}
    )
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=None,
        _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        route="/management/v1/iam/audit",
        request=get_req,
        valid_token=view_only_token,
        request_data={},
    )
    with pytest.raises(HTTPException) as blocked_write:
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            route="/management/v1/iam/security-settings",
            request=post_req,
            valid_token=view_only_token,
            request_data={},
        )
    assert blocked_write.value.status_code == 403

    client: Final = _make_iam_test_app([view_only_token])
    assert client.get("/management/v1/iam/audit").status_code == 200
    post_res: Final = client.post(
        "/management/v1/iam/security-settings",
        json={"workspace_id": "ws-alpha", "organization_id": "org-acme"},
    )
    assert post_res.status_code == 403
