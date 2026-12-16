"""Behavioral tests for workspace isolation, credential separation, 4D history auth, and config rollback."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.workspace_governance import (
    WORKSPACE_GOVERNANCE_VIEW_ONLY_BLOCKED_ROUTES,
    AdmissionPolicySpec,
    BudgetQuotaPolicySpec,
    ConfigRollbackRequest,
    ContentProtectionPolicySpec,
    CredentialKind,
    GovernanceDecisionOutcome,
    GovernanceKeyIssueRequest,
    GovernanceKeyRevokeRequest,
    GovernanceKeyRotateRequest,
    GovernanceScopeTier,
    HistoricalAccessCheckRequest,
    HistoricalResourceRegisterRequest,
    HistoricalResourceType,
    InMemorySharedGovernanceBackend,
    PolicyLayerBundle,
    RedisCacheGovernanceBackend,
    WorkspaceGovernanceManager,
    WorkspaceManagedResourceAccessChecker,
    WorkspacePolicyUpdateRequest,
    WorkspaceUpsertRequest,
    enforce_workspace_credential_route_boundary,
    enforce_workspace_pre_call_governance,
    reset_workspace_governance_manager,
    set_workspace_governance_manager,
)
from litellm.proxy.workspace_governance.endpoints import router as workspace_governance_router
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType


class _RecordingAuthCache:
    def __init__(self) -> None:
        self.deleted_keys: list[str] = []

    def delete_cache(self, key: str) -> None:
        self.deleted_keys.append(key)


class _FakeRedisCache:
    def __init__(self) -> None:
        self.store: dict[str, object] = {}
        self.healthy: bool = True

    def get_cache(self, key: str) -> object:
        if not self.healthy:
            raise ConnectionError("redis unreachable")
        return self.store.get(key)

    def set_cache(self, value: object, key: str, ttl: int | None = None) -> None:
        _ = ttl
        if not self.healthy:
            raise ConnectionError("redis unreachable")
        self.store[key] = value

    def delete_cache(self, key: str) -> None:
        if not self.healthy:
            raise ConnectionError("redis unreachable")
        self.store.pop(key, None)

    def ping(self) -> bool:
        if not self.healthy:
            raise ConnectionError("redis unreachable")
        return True


def _make_auth(
    *,
    api_key: str | None = None,
    token: str | None = None,
    user_id: str = "alice",
    role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER,
    key_type: LiteLLMKeyType = LiteLLMKeyType.DEFAULT,
    allowed_routes: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=api_key,
        token=token,
        user_id=user_id,
        user_role=role,
        key_type=key_type,
        allowed_routes=allowed_routes if allowed_routes is not None else [],
        metadata=metadata if metadata is not None else {},
    )


@pytest.fixture(autouse=True)
def _isolated_governance_state() -> Iterator[None]:
    reset_workspace_governance_manager()
    yield
    reset_workspace_governance_manager()


def _create_workspace(
    manager: WorkspaceGovernanceManager,
    *,
    workspace_id: str,
    organization_id: str = "org-1",
    budget: BudgetQuotaPolicySpec | None = None,
    admission: AdmissionPolicySpec | None = None,
    content: ContentProtectionPolicySpec | None = None,
    org_policy: PolicyLayerBundle | None = None,
    config_secrets: dict[str, str] | None = None,
) -> None:
    _ = manager.upsert_workspace(
        WorkspaceUpsertRequest(
            workspace_id=workspace_id,
            organization_id=organization_id,
            name=f"Workspace {workspace_id}",
            budget_policy=budget,
            admission_policy=admission,
            content_policy=content,
            organization_policy=org_policy,
            config_secrets=config_secrets or {},
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )


@pytest.mark.asyncio
async def test_cross_workspace_isolation_and_budget_quarantine() -> None:
    backend: Final[InMemorySharedGovernanceBackend] = InMemorySharedGovernanceBackend()
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=backend)
    set_workspace_governance_manager(manager)

    _create_workspace(
        manager,
        workspace_id="ws-alpha",
        budget=BudgetQuotaPolicySpec(max_requests=2, max_budget_usd=5.0),
    )
    _create_workspace(
        manager,
        workspace_id="ws-beta",
        budget=BudgetQuotaPolicySpec(max_requests=5, max_budget_usd=20.0),
    )

    alpha_inf = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-alpha-inf",
            raw_token="tok-alpha-inf",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-alpha",
            subject_id="alice",
            allowed_scopes=("inference:chat",),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    beta_inf = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-beta-inf",
            raw_token="tok-beta-inf",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-beta",
            subject_id="bob",
            allowed_scopes=("inference:chat",),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    _ = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-alpha-mgmt",
            raw_token="tok-alpha-mgmt",
            key_kind=CredentialKind.MANAGEMENT,
            organization_id="org-1",
            workspace_id="ws-alpha",
            subject_id="alice-ops",
            allowed_scopes=("management:write",),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    alpha_auth: Final[UserAPIKeyAuth] = _make_auth(api_key=alpha_inf.issued_token, user_id="alice")
    beta_auth: Final[UserAPIKeyAuth] = _make_auth(api_key=beta_inf.issued_token, user_id="bob")
    alpha_mgmt_auth: Final[UserAPIKeyAuth] = _make_auth(
        api_key="tok-alpha-mgmt",
        user_id="alice-ops",
        role=LitellmUserRoles.PROXY_ADMIN,
        key_type=LiteLLMKeyType.MANAGEMENT,
    )

    # Inference key bound to ws-alpha cannot target ws-beta.
    with pytest.raises(HTTPException) as exc_cross_inf:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o", "metadata": {"workspace_id": "ws-beta"}},
            user_api_key_dict=alpha_auth,
            route="/v1/chat/completions",
            manager=manager,
        )
    assert exc_cross_inf.value.status_code == 403
    assert "cross_workspace_access_forbidden" in str(exc_cross_inf.value.detail)

    # Management key bound to ws-alpha cannot manage ws-beta.
    with pytest.raises(HTTPException) as exc_cross_mgmt:
        enforce_workspace_credential_route_boundary(
            route="/management/v1/governance/workspaces/ws-beta",
            valid_token=_make_auth(
                api_key=alpha_mgmt_auth.api_key,
                user_id="alice-ops",
                role=LitellmUserRoles.PROXY_ADMIN,
                key_type=LiteLLMKeyType.MANAGEMENT,
                metadata={"requested_workspace_id": "ws-beta"},
            ),
            manager=manager,
        )
    assert exc_cross_mgmt.value.status_code == 403

    # Exhaust ws-alpha request quota while ws-beta remains independent.
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o", "metadata": {"estimated_cost_usd": 1.0}},
        user_api_key_dict=alpha_auth,
        manager=manager,
    )
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o", "metadata": {"estimated_cost_usd": 1.0}},
        user_api_key_dict=alpha_auth,
        manager=manager,
    )
    with pytest.raises(HTTPException) as exc_quota:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o", "metadata": {"estimated_cost_usd": 1.0}},
            user_api_key_dict=alpha_auth,
            manager=manager,
        )
    assert exc_quota.value.status_code == 429

    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o", "metadata": {"estimated_cost_usd": 2.5}},
        user_api_key_dict=beta_auth,
        manager=manager,
    )
    assert manager.get_quota_state("ws-alpha").request_count == 2
    assert manager.get_quota_state("ws-beta").request_count == 1
    assert manager.get_quota_state("ws-beta").spend_usd == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_three_tier_deny_first_policy_intersection_and_guardrail_bypass_block() -> None:
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager()
    org_policy: Final[PolicyLayerBundle] = PolicyLayerBundle(
        tier=GovernanceScopeTier.ORGANIZATION,
        budget=BudgetQuotaPolicySpec(max_budget_usd=50.0, max_requests=100),
        admission=AdmissionPolicySpec(
            allowed_models=("gpt-4o", "claude-3-5-sonnet", "o3-mini"),
            allowed_providers=("openai", "anthropic"),
            denied_routes=("/v1/audio/speech",),
        ),
        content=ContentProtectionPolicySpec(
            require_guardrails=True,
            required_guardrails=("pii_guard",),
            prohibited_guardrails_bypass=True,
            pii_redaction_mode="reversible",
            max_sensitivity_level="confidential",
        ),
    )
    _create_workspace(
        manager,
        workspace_id="ws-strict",
        org_policy=org_policy,
        budget=BudgetQuotaPolicySpec(max_budget_usd=10.0, max_requests=3),
        admission=AdmissionPolicySpec(
            allowed_models=("gpt-4o", "o3-mini"),
            denied_models=("o3-mini",),
            denied_providers=("anthropic",),
        ),
        content=ContentProtectionPolicySpec(
            require_guardrails=True,
            required_guardrails=("dlp_guard",),
            prohibited_guardrails_bypass=True,
            pii_redaction_mode="strict_block",
            max_sensitivity_level="internal",
        ),
    )
    issued = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-strict",
            raw_token="tok-strict",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-strict",
            subject_id="alice",
            budget_policy=BudgetQuotaPolicySpec(max_budget_usd=4.0, max_requests=2),
            admission_policy=AdmissionPolicySpec(allowed_models=("gpt-4o", "o3-mini")),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    effective: Final = manager.resolve_effective_policy("ws-strict", key=issued.key)
    assert effective.admission.allowed_models == ("gpt-4o",)
    assert "o3-mini" in effective.admission.denied_models
    assert effective.admission.allowed_providers == ("openai",)
    assert "anthropic" in effective.admission.denied_providers
    assert effective.budget.max_budget_usd == pytest.approx(4.0)
    assert effective.budget.max_requests == 2
    assert effective.content.required_guardrails == ("dlp_guard", "pii_guard")
    assert effective.content.pii_redaction_mode == "strict_block"
    assert effective.content.max_sensitivity_level == "internal"

    auth: Final[UserAPIKeyAuth] = _make_auth(api_key=issued.issued_token, user_id="alice")

    # Denied model wins over key allowlist.
    with pytest.raises(HTTPException) as exc_model:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "o3-mini", "guardrails": ["pii_guard", "dlp_guard"]},
            user_api_key_dict=auth,
            manager=manager,
        )
    assert exc_model.value.status_code == 403
    assert "admission_model_denied" in str(exc_model.value.detail)

    # Denied provider blocked even if model string is rewritten.
    with pytest.raises(HTTPException) as exc_provider:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o", "custom_llm_provider": "anthropic", "guardrails": ["pii_guard", "dlp_guard"]},
            user_api_key_dict=auth,
            manager=manager,
        )
    assert exc_provider.value.status_code == 403
    assert "admission_provider_denied" in str(exc_provider.value.detail)

    # Denied route blocked.
    with pytest.raises(HTTPException) as exc_route:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o", "custom_llm_provider": "openai", "guardrails": ["pii_guard", "dlp_guard"]},
            user_api_key_dict=auth,
            route="/v1/audio/speech",
            manager=manager,
        )
    assert exc_route.value.status_code == 403
    assert "admission_route_denied" in str(exc_route.value.detail)

    # Guardrail bypass attempts blocked (skip_guardrails, empty list, missing required guardrail).
    for bad_payload in (
        {"model": "gpt-4o", "custom_llm_provider": "openai", "skip_guardrails": True},
        {"model": "gpt-4o", "custom_llm_provider": "openai", "guardrails": []},
        {"model": "gpt-4o", "custom_llm_provider": "openai", "guardrails": ["pii_guard"]},
    ):
        with pytest.raises(HTTPException) as exc_guard:
            _ = await enforce_workspace_pre_call_governance(
                data=bad_payload,
                user_api_key_dict=auth,
                manager=manager,
            )
        assert exc_guard.value.status_code == 403

    # Compliant request succeeds.
    allowed_policy: Final = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o", "custom_llm_provider": "openai", "guardrails": ["pii_guard", "dlp_guard"]},
        user_api_key_dict=auth,
        manager=manager,
    )
    assert allowed_policy is not None
    assert allowed_policy.workspace_id == "ws-strict"


@pytest.mark.asyncio
async def test_disjoint_allowlist_intersection_fails_closed() -> None:
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager()
    _create_workspace(
        manager,
        workspace_id="ws-disjoint",
        admission=AdmissionPolicySpec(allowed_models=("claude-3-5-sonnet",)),
    )
    issued = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-disjoint",
            raw_token="tok-disjoint",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-disjoint",
            subject_id="alice",
            admission_policy=AdmissionPolicySpec(allowed_models=("gpt-4o",)),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    effective: Final = manager.resolve_effective_policy("ws-disjoint", key=issued.key)
    assert effective.admission.models_allowlist_configured is True
    assert effective.admission.allowed_models == ()

    with pytest.raises(HTTPException) as exc:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o"},
            user_api_key_dict=_make_auth(api_key="tok-disjoint"),
            manager=manager,
        )
    assert exc.value.status_code == 403
    assert "admission_model_not_allowed" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_management_and_inference_credential_separation() -> None:
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager()
    set_workspace_governance_manager(manager)
    _create_workspace(manager, workspace_id="ws-sep")

    _ = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-mgmt",
            raw_token="tok-mgmt",
            key_kind=CredentialKind.MANAGEMENT,
            organization_id="org-1",
            workspace_id="ws-sep",
            subject_id="ops-admin",
            allowed_scopes=("management:write",),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    _ = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-inf",
            raw_token="tok-inf",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-sep",
            subject_id="alice",
            allowed_scopes=("inference:chat",),
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    mgmt_auth: Final[UserAPIKeyAuth] = _make_auth(
        api_key="tok-mgmt",
        user_id="ops-admin",
        role=LitellmUserRoles.PROXY_ADMIN,
        key_type=LiteLLMKeyType.MANAGEMENT,
        allowed_routes=["management_routes"],
    )
    inf_auth: Final[UserAPIKeyAuth] = _make_auth(
        api_key="tok-inf",
        user_id="alice",
        allowed_routes=["/v1/chat/completions", "/management/v1/governance/workspaces", "/key/generate"],
    )

    # Management credentials blocked on inference & historical payload routes, allowed on governance control routes.
    for forbidden_mgmt_route in (
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/embeddings",
        "/logs",
        "/spend/logs",
        "/v1/files/file-123/content",
        "/v1/batches",
    ):
        with pytest.raises(HTTPException) as exc:
            RouteChecks.should_call_route(route=forbidden_mgmt_route, valid_token=mgmt_auth)
        assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc_pre:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o"},
            user_api_key_dict=mgmt_auth,
            route="/v1/chat/completions",
            manager=manager,
        )
    assert exc_pre.value.status_code == 403
    assert RouteChecks.should_call_route(route="/management/v1/governance/audit", valid_token=mgmt_auth) is True

    # Inference credentials blocked on management routes, allowed on inference route.
    for forbidden_inf_route in (
        "/management/v1/governance/workspaces",
        "/management/v1/governance/keys",
        "/key/generate",
    ):
        with pytest.raises(HTTPException) as exc_inf:
            RouteChecks.should_call_route(route=forbidden_inf_route, valid_token=inf_auth)
        assert exc_inf.value.status_code == 403

    assert RouteChecks.should_call_route(route="/v1/chat/completions", valid_token=inf_auth) is True


@pytest.mark.asyncio
async def test_four_dimensional_historical_access_rotation_and_revocation_matrix() -> None:
    cache: Final[_RecordingAuthCache] = _RecordingAuthCache()
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(user_api_key_cache=cache)
    set_workspace_governance_manager(manager)

    _create_workspace(
        manager,
        workspace_id="ws-hist",
        content=ContentProtectionPolicySpec(max_sensitivity_level="internal"),
    )

    k1 = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-alice-1",
            raw_token="tok-alice-1",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-hist",
            subject_id="alice",
            allowed_scopes=("history:read", "history:migrate"),
            created_at_epoch=900.0,
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    _ = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-mgmt-hist",
            raw_token="tok-mgmt-hist",
            key_kind=CredentialKind.MANAGEMENT,
            organization_id="org-1",
            workspace_id="ws-hist",
            subject_id="alice",
            allowed_scopes=("history:read", "management:write"),
            created_at_epoch=900.0,
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    # Register all 5 historical resource types at t=1000.0 (inside k1's window, subject-scoped).
    resource_ids_by_type: Final[dict[HistoricalResourceType, str]] = {}
    for idx, res_type in enumerate(HistoricalResourceType):
        res_id: Final[str] = f"res-{res_type.value}-{idx}"
        _ = manager.register_historical_resource(
            HistoricalResourceRegisterRequest(
                resource_id=res_id,
                resource_type=res_type,
                organization_id="org-1",
                workspace_id="ws-hist",
                owner_subject_id="alice",
                grantor_key_id="k-alice-1",
                created_at_epoch=1000.0,
                authorized_subjects=("alice",),
                authorized_key_ids=(),
                sensitivity_level="internal",
            ),
            actor_subject_id="alice",
            actor_key_id="k-alice-1",
        )
        resource_ids_by_type[res_type] = res_id

    # Register key-grant-locked resource verifying 4th dimension (resource key grant).
    _ = manager.register_historical_resource(
        HistoricalResourceRegisterRequest(
            resource_id="res-key-locked",
            resource_type=HistoricalResourceType.FILE,
            organization_id="org-1",
            workspace_id="ws-hist",
            owner_subject_id="alice",
            grantor_key_id="k-alice-1",
            created_at_epoch=1000.0,
            authorized_subjects=("alice",),
            authorized_key_ids=("k-alice-1",),
            sensitivity_level="internal",
        ),
        actor_subject_id="alice",
        actor_key_id="k-alice-1",
    )

    # High sensitivity resource blocked by workspace content policy.
    _ = manager.register_historical_resource(
        HistoricalResourceRegisterRequest(
            resource_id="res-too-sensitive",
            resource_type=HistoricalResourceType.EXPORT,
            organization_id="org-1",
            workspace_id="ws-hist",
            owner_subject_id="alice",
            grantor_key_id="k-alice-1",
            created_at_epoch=1000.0,
            authorized_subjects=("alice",),
            authorized_key_ids=("k-alice-1",),
            sensitivity_level="confidential",
        ),
        actor_subject_id="alice",
        actor_key_id="k-alice-1",
    )

    # Issue a brand-new key at t=1500.0: denied pre-creation history.
    _ = manager.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-alice-new",
            raw_token="tok-alice-new",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-hist",
            subject_id="alice",
            allowed_scopes=("history:read",),
            created_at_epoch=1500.0,
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    # Rotate WITHOUT explicit migration -> revoked k-alice-1 replaced by k-alice-unmigrated.
    _ = manager.rotate_key(
        GovernanceKeyRotateRequest(
            source_key_id=k1.key.key_id,
            new_key_id="k-alice-unmigrated",
            new_raw_token="tok-alice-unmigrated",
            actor_subject_id="alice",
            explicit_history_migration=False,
            revoke_previous=False,
            rotated_at_epoch=1550.0,
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    # Cross-subject migration attempt fails.
    with pytest.raises(HTTPException) as exc_cross_subj:
        _ = manager.rotate_key(
            GovernanceKeyRotateRequest(
                source_key_id="k-alice-1",
                new_key_id="k-bob-hijack",
                actor_subject_id="bob",
                explicit_history_migration=True,
                revoke_previous=False,
                rotated_at_epoch=1560.0,
            ),
            actor_subject_id="admin-root",
            actor_key_id="key-admin-root",
        )
    assert exc_cross_subj.value.status_code == 403
    assert "cross_subject_history_migration_forbidden" in str(exc_cross_subj.value.detail)

    # Rotate WITH explicit migration and same subject -> inherits access to pre-rotation resources.
    _ = manager.rotate_key(
        GovernanceKeyRotateRequest(
            source_key_id="k-alice-1",
            new_key_id="k-alice-migrated",
            new_raw_token="tok-alice-migrated",
            actor_subject_id="alice",
            explicit_history_migration=True,
            revoke_previous=True,
            rotated_at_epoch=1600.0,
        ),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )

    for res_id in resource_ids_by_type.values():
        # Original revoked key -> credential_revoked.
        dec_revoked = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-alice-1", actor_subject_id="alice")
        )
        assert dec_revoked.allowed is False
        assert dec_revoked.reason_code == "credential_revoked"

        # Management key -> management_credential_payload_forbidden.
        dec_mgmt = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-mgmt-hist", actor_subject_id="alice")
        )
        assert dec_mgmt.allowed is False
        assert dec_mgmt.reason_code == "management_credential_payload_forbidden"

        # New non-rotated key -> pre_creation_history_denied.
        dec_new = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-alice-new", actor_subject_id="alice")
        )
        assert dec_new.allowed is False
        assert dec_new.reason_code == "pre_creation_history_denied"

        # Unmigrated rotated key -> unmigrated_rotation_history_denied.
        dec_unmig = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-alice-unmigrated", actor_subject_id="alice")
        )
        assert dec_unmig.allowed is False
        assert dec_unmig.reason_code == "unmigrated_rotation_history_denied"

        # Explicitly migrated same-subject key -> ALLOW.
        dec_mig = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-alice-migrated", actor_subject_id="alice")
        )
        assert dec_mig.outcome == GovernanceDecisionOutcome.ALLOW
        assert dec_mig.allowed is True

        # Different subject presenting key -> subject_permission_denied.
        dec_other_subj = manager.check_historical_access(
            HistoricalAccessCheckRequest(resource_id=res_id, key_id="k-alice-migrated", actor_subject_id="bob")
        )
        assert dec_other_subj.allowed is False
        assert dec_other_subj.reason_code == "subject_permission_denied"

    # Key-grant-locked resource denies new key but allows migrated lineage.
    dec_locked_new = manager.check_historical_access(
        HistoricalAccessCheckRequest(resource_id="res-key-locked", key_id="k-alice-new", actor_subject_id="alice")
    )
    assert dec_locked_new.allowed is False
    assert dec_locked_new.reason_code == "resource_key_grant_denied"
    dec_locked_mig = manager.check_historical_access(
        HistoricalAccessCheckRequest(
            resource_id="res-key-locked",
            key_id="k-alice-migrated",
            actor_subject_id="alice",
        )
    )
    assert dec_locked_mig.allowed is True
    assert dec_locked_mig.reason_code == "allowed_via_explicit_migration"

    # Sensitivity ceiling check.
    dec_sens = manager.check_historical_access(
        HistoricalAccessCheckRequest(
            resource_id="res-too-sensitive",
            key_id="k-alice-migrated",
            actor_subject_id="alice",
        )
    )
    assert dec_sens.allowed is False
    assert dec_sens.reason_code == "workspace_sensitivity_denied"

    # Resource checker matches 4D policy before and after grant revocation + key revocation.
    checker: Final[WorkspaceManagedResourceAccessChecker] = WorkspaceManagedResourceAccessChecker(manager)
    migrated_auth: Final[UserAPIKeyAuth] = _make_auth(api_key="tok-alice-migrated", user_id="alice")
    file_res_id: Final[str] = resource_ids_by_type[HistoricalResourceType.FILE]
    batch_res_id: Final[str] = resource_ids_by_type[HistoricalResourceType.BATCH]

    assert await checker.can_user_call_unified_file_id(file_res_id, migrated_auth) is True
    assert await checker.can_user_call_unified_object_id(batch_res_id, migrated_auth) is True

    _ = manager.revoke_resource_grant(batch_res_id, actor_subject_id="admin-root", actor_key_id="key-admin-root")
    assert await checker.can_user_call_unified_object_id(batch_res_id, migrated_auth) is False

    _ = manager.revoke_key(
        GovernanceKeyRevokeRequest(key_id="k-alice-migrated"),
        actor_subject_id="admin-root",
        actor_key_id="key-admin-root",
    )
    assert "k-alice-migrated" in cache.deleted_keys
    assert "tok-alice-migrated" in cache.deleted_keys
    assert await checker.can_user_call_unified_file_id(file_res_id, migrated_auth) is False
    with pytest.raises(HTTPException) as exc_revoked_hook:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o"},
            user_api_key_dict=migrated_auth,
            manager=manager,
        )
    assert exc_revoked_hook.value.status_code == 401


@pytest.mark.asyncio
async def test_http_endpoints_auth_redacted_audit_and_rollback_preserves_quotas() -> None:
    backend: Final[InMemorySharedGovernanceBackend] = InMemorySharedGovernanceBackend()
    manager: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=backend)
    set_workspace_governance_manager(manager)

    current_auth: dict[str, UserAPIKeyAuth] = {
        "caller": _make_auth(user_id="admin-1", role=LitellmUserRoles.PROXY_ADMIN)
    }

    async def _override_auth() -> UserAPIKeyAuth:
        return current_auth["caller"]

    test_app: Final[FastAPI] = FastAPI()
    test_app.include_router(workspace_governance_router)
    test_app.dependency_overrides[user_api_key_auth] = _override_auth
    client: Final[TestClient] = TestClient(test_app)

    # Unauthorized & view-only admin cannot mutate governance state.
    current_auth["caller"] = _make_auth(user_id="viewer", role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    resp_view_only = client.post(
        "/management/v1/governance/workspaces",
        json={"workspace_id": "ws-prod", "organization_id": "org-1", "name": "Prod"},
    )
    assert resp_view_only.status_code == 403
    for blocked_route in WORKSPACE_GOVERNANCE_VIEW_ONLY_BLOCKED_ROUTES:
        with pytest.raises(HTTPException) as exc_view:
            RouteChecks._check_proxy_admin_viewer_access(  # pyright: ignore[reportPrivateUsage]  # verifying view-only route blocklist helper
                route=blocked_route,
                _user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
                request_data={},
            )
        assert exc_view.value.status_code == 403

    current_auth["caller"] = _make_auth(user_id="plain-user", role=LitellmUserRoles.INTERNAL_USER)
    resp_unauth = client.post(
        "/management/v1/governance/config/rollback",
        json={"target_version": 1, "reason": "unauth"},
    )
    assert resp_unauth.status_code == 403

    # Proxy admin creates workspace (v1), updates policy (v2), issues key (v3), and mutates policy (v4).
    current_auth["caller"] = _make_auth(user_id="admin-1", role=LitellmUserRoles.PROXY_ADMIN)
    resp_ws = client.post(
        "/management/v1/governance/workspaces",
        json={
            "workspace_id": "ws-prod",
            "organization_id": "org-1",
            "name": "Production",
            "budget_policy": {"max_budget_usd": 100.0, "max_requests": 10},
            "admission_policy": {"allowed_models": ["gpt-4o"]},
            "config_secrets": {"webhook_secret": "top-secret-xyz"},
        },
    )
    assert resp_ws.status_code == 200
    assert resp_ws.json()["config_version"] == 1

    resp_pol = client.post(
        "/management/v1/governance/workspaces/policies",
        json={
            "workspace_id": "ws-prod",
            "admission_policy": {"allowed_models": ["gpt-4o", "claude-3-5-sonnet"]},
        },
    )
    assert resp_pol.status_code == 200
    assert set(resp_pol.json()["effective_policy"]["admission"]["allowed_models"]) == {
        "gpt-4o",
        "claude-3-5-sonnet",
    }

    resp_key = client.post(
        "/management/v1/governance/keys",
        json={
            "key_id": "k-prod-inf",
            "raw_token": "sk-live-secret-123",
            "key_kind": "inference",
            "organization_id": "org-1",
            "workspace_id": "ws-prod",
            "subject_id": "svc-prod",
            "allowed_scopes": ["inference:chat"],
        },
    )
    assert resp_key.status_code == 200
    v3_version: Final[int] = resp_key.json()["config_version"]
    assert v3_version == 3

    # Consume shared quota before mutating & rolling back.
    prod_auth: Final[UserAPIKeyAuth] = _make_auth(api_key="sk-live-secret-123", user_id="svc-prod")
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o", "metadata": {"estimated_cost_usd": 1.5}},
        user_api_key_dict=prod_auth,
        manager=manager,
    )

    resp_restrict = client.post(
        "/management/v1/governance/workspaces/policies",
        json={
            "workspace_id": "ws-prod",
            "admission_policy": {"denied_models": ["gpt-4o"]},
        },
    )
    assert resp_restrict.status_code == 200
    assert "gpt-4o" in resp_restrict.json()["effective_policy"]["admission"]["denied_models"]

    # Rollback to v2 -> restores allowlist without gpt-4o denial, preserves v1+ quota counters.
    resp_rb = client.post(
        "/management/v1/governance/config/rollback",
        json={"target_version": 2, "reason": "bad_deny_push"},
    )
    assert resp_rb.status_code == 200
    assert resp_rb.json()["restored_from_version"] == 2
    assert resp_rb.json()["rolled_back_from_version"] == 4
    assert resp_rb.json()["version"] == 5

    eff_after_rb = client.get("/management/v1/governance/workspaces/ws-prod/effective-policy")
    assert eff_after_rb.status_code == 200
    assert "gpt-4o" not in eff_after_rb.json()["effective_policy"]["admission"]["denied_models"]

    # Shared quota counters survive rollback intact.
    assert manager.get_quota_state("ws-prod").request_count == 1
    assert manager.get_quota_state("ws-prod").spend_usd == pytest.approx(1.5)

    # Audit log masks all secrets and records rollback traceability.
    resp_audit = client.get("/management/v1/governance/audit")
    assert resp_audit.status_code == 200
    audit_body: Final[str] = resp_audit.text
    assert "***REDACTED***" in audit_body
    assert "top-secret-xyz" not in audit_body
    assert "sk-live-secret-123" not in audit_body
    actions: Final[list[str]] = [entry["action"] for entry in resp_audit.json()["entries"]]
    assert actions == [
        "workspace_upsert",
        "workspace_policy_update",
        "key_issue",
        "workspace_policy_update",
        "config_rollback",
    ]


@pytest.mark.asyncio
async def test_dual_worker_restart_recovery_and_shared_backend_health_503() -> None:
    shared_backend: Final[InMemorySharedGovernanceBackend] = InMemorySharedGovernanceBackend()
    worker_a: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=shared_backend)
    worker_b: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=shared_backend)

    _create_workspace(
        worker_a,
        workspace_id="ws-ha",
        budget=BudgetQuotaPolicySpec(max_requests=3, max_budget_usd=10.0),
        admission=AdmissionPolicySpec(denied_models=("blocked-model",)),
    )
    _ = worker_a.issue_key(
        GovernanceKeyIssueRequest(
            key_id="k-ha",
            raw_token="tok-ha",
            key_kind=CredentialKind.INFERENCE,
            organization_id="org-1",
            workspace_id="ws-ha",
            subject_id="svc-ha",
        ),
        actor_subject_id="admin-ha",
        actor_key_id="key-admin-ha",
    )

    ha_auth: Final[UserAPIKeyAuth] = _make_auth(api_key="tok-ha", user_id="svc-ha")
    # Alternate calls across Worker A and Worker B share quota & enforcement state.
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o"}, user_api_key_dict=ha_auth, manager=worker_a
    )
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o"}, user_api_key_dict=ha_auth, manager=worker_b
    )

    # Simulate rolling restart of both workers (fresh instances loading from shared backend).
    worker_a_restarted: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=shared_backend)
    worker_b_restarted: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=shared_backend)

    assert worker_a_restarted.current_version == 2
    _ = await enforce_workspace_pre_call_governance(
        data={"model": "gpt-4o"},
        user_api_key_dict=ha_auth,
        manager=worker_a_restarted,
    )
    # 4th request across restarted Worker B hits shared limit (3).
    with pytest.raises(HTTPException) as exc_limit:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "gpt-4o"},
            user_api_key_dict=ha_auth,
            manager=worker_b_restarted,
        )
    assert exc_limit.value.status_code == 429

    # Policy protection survives restart too.
    with pytest.raises(HTTPException) as exc_policy:
        _ = await enforce_workspace_pre_call_governance(
            data={"model": "blocked-model"},
            user_api_key_dict=ha_auth,
            manager=worker_b_restarted,
        )
    assert exc_policy.value.status_code == 403

    # Health check returns 200 when backend is healthy and 503 when shared backend fails.
    set_workspace_governance_manager(worker_a_restarted)

    async def _admin_auth() -> UserAPIKeyAuth:
        return _make_auth(user_id="admin-ha", role=LitellmUserRoles.PROXY_ADMIN)

    app: Final[FastAPI] = FastAPI()
    app.include_router(workspace_governance_router)
    app.dependency_overrides[user_api_key_auth] = _admin_auth
    client: Final[TestClient] = TestClient(app)

    healthy_resp = client.get("/management/v1/governance/health")
    assert healthy_resp.status_code == 200
    assert healthy_resp.json()["backend_healthy"] is True

    shared_backend.set_unhealthy(True)
    unhealthy_resp = client.get("/management/v1/governance/health")
    assert unhealthy_resp.status_code == 503
    shared_backend.set_unhealthy(False)

    # RedisCacheGovernanceBackend adapter roundtrip & ping check.
    fake_redis: Final[_FakeRedisCache] = _FakeRedisCache()
    redis_backend: Final[RedisCacheGovernanceBackend] = RedisCacheGovernanceBackend(fake_redis)
    redis_worker_1: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=redis_backend)
    _create_workspace(
        redis_worker_1,
        workspace_id="ws-redis",
        budget=BudgetQuotaPolicySpec(max_requests=2),
    )
    redis_worker_2: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager(backend=redis_backend)
    assert redis_worker_2.resolve_workspace("ws-redis") is not None
    assert redis_worker_2.check_health().backend_healthy is True

    fake_redis.healthy = False
    with pytest.raises(HTTPException) as exc_redis_down:
        _ = redis_worker_2.check_health()
    assert exc_redis_down.value.status_code == 503
