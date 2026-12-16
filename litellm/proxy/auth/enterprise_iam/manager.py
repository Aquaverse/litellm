"""Enterprise federated IAM manager for workload identity, SSO/SCIM sync, 4D access, and security settings."""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Final

from litellm.proxy.auth.enterprise_iam.jwt_verifier import (
    EnterpriseIamVerificationError,
    VerifiedJwtClaims,
    evaluate_origin_policy,
    evaluate_source_ip_policy,
    validate_cidr_entries,
    verify_hs256_jwt_assertion,
)
from litellm.proxy.auth.enterprise_iam.models import (
    KNOWN_EXPLICIT_SCOPES,
    ROLE_PERMISSIONS,
    AccountSecuritySettings,
    AccountSecuritySettingsUpsertRequest,
    EnterpriseIamAuditEvent,
    EnterpriseIamAuditListResponse,
    FederatedCredentialIssueResponse,
    FederatedCredentialRecord,
    FederatedIdentityKind,
    FederatedResourceAccessRequest,
    FederatedResourceAccessResponse,
    FederatedTokenExchangeRequest,
    FederatedTokenExchangeResponse,
    ScimPersonalKeyIssueRequest,
    ScimSyncResponse,
    ScimUserRecord,
    ScimUserSyncRequest,
    ScimUserUpsertRequest,
    ScimWorkspaceMembership,
    SsoSessionCreateRequest,
    WorkloadTrustPolicyRecord,
    WorkloadTrustPolicyUpsertRequest,
    WorkloadTrustPolicyView,
)
from litellm.proxy.workspace_governance.manager import (
    WorkspaceGovernanceManager,
    get_workspace_governance_manager,
    redact_audit_mapping,
)
from litellm.proxy.workspace_governance.models import (
    CredentialKind,
    GovernanceDecisionOutcome,
    GovernanceKeyIssueRequest,
    GovernanceKeyRecord,
    GovernanceKeyResponse,
    GovernanceKeyRevokeRequest,
    HistoricalAccessCheckRequest,
    HistoricalAccessCheckResponse,
    HistoricalResourceRecord,
    WorkspaceRecord,
    raise_workspace_governance_http_error,
)

_MANAGEMENT_ONLY_SCOPES: Final[frozenset[str]] = frozenset({"management:read", "management:write", "billing:read"})
_SENSITIVE_AUDIT_SUBSTRINGS: Final[tuple[str, ...]] = (
    "secret",
    "token",
    "jwt",
    "assertion",
    "password",
    "api_key",
    "authorization",
    "credential_raw",
)
_REDACTED_VALUE: Final[str] = "***REDACTED***"

_ROUTE_SCOPE_EXACT: Final[Mapping[str, tuple[str, ...]]] = {
    "/v1/chat/completions": ("inference:chat",),
    "/chat/completions": ("inference:chat",),
    "/v1/completions": ("inference:chat",),
    "/completions": ("inference:chat",),
    "/v1/responses": ("inference:responses",),
    "/responses": ("inference:responses",),
    "/v1/messages": ("inference:messages",),
    "/messages": ("inference:messages",),
    "/v1/embeddings": ("inference:embeddings",),
    "/embeddings": ("inference:embeddings",),
    "/v1/rerank": ("inference:rerank",),
    "/rerank": ("inference:rerank",),
}

_MANAGEMENT_PREFIXES: Final[tuple[str, ...]] = (
    "/management/",
    "/key/",
    "/team/",
    "/organization/",
    "/user/",
    "/config/",
)


def _normalize_route_path(route: str) -> str:
    stripped: Final[str] = route.split("?", 1)[0].strip()
    if not stripped:
        return "/"
    return stripped if stripped.startswith("/") else f"/{stripped}"


def required_scopes_for_route(route: str, method: str = "POST") -> tuple[str, ...]:
    """Return non-empty explicit scopes (any-of) required for route and HTTP method."""
    normalized: Final[str] = _normalize_route_path(route)
    exact: Final[tuple[str, ...] | None] = _ROUTE_SCOPE_EXACT.get(normalized)
    if exact is not None:
        return exact
    if normalized.startswith(("/v1/images/", "/images/")):
        return ("inference:images",)
    if normalized.startswith(("/v1/audio/", "/audio/")):
        return ("inference:audio",)
    if normalized.startswith(("/logs", "/spend/logs")):
        return ("resource:history_payload:read", "history:read")
    if normalized.startswith(("/files/", "/v1/files/")) and normalized.endswith("/content"):
        return ("resource:file:read", "history:read")
    if normalized.startswith(("/v1/batches", "/batches")):
        return ("resource:batch:read", "history:read") if method.upper() in {"GET", "HEAD"} else ("inference:batch",)
    if any(normalized.startswith(prefix) for prefix in _MANAGEMENT_PREFIXES):
        return ("management:read", "management:write") if method.upper() in {"GET", "HEAD"} else ("management:write",)
    return ()


def _validate_single_scope(raw_scope: str) -> str:
    scope: Final[str] = raw_scope.strip()
    if not scope:
        raise EnterpriseIamVerificationError("empty_scopes_forbidden", "Blank scope strings are forbidden.")
    if "*" in scope:
        raise EnterpriseIamVerificationError(
            "wildcard_scope_forbidden",
            f"Wildcard scope '{scope}' is forbidden for federated credentials.",
        )
    if scope not in KNOWN_EXPLICIT_SCOPES:
        raise EnterpriseIamVerificationError(
            "unknown_scope_forbidden",
            f"Unknown scope '{scope}' cannot be granted.",
        )
    return scope


def validate_explicit_scopes(scopes: tuple[str, ...]) -> tuple[str, ...]:
    """Validate non-empty explicit least-privilege scopes, rejecting wildcards and mixed scopes."""
    if not scopes:
        raise EnterpriseIamVerificationError("empty_scopes_forbidden", "At least one explicit scope is required.")
    deduped: Final[tuple[str, ...]] = tuple(dict.fromkeys(_validate_single_scope(raw_scope) for raw_scope in scopes))
    has_mgmt: Final[bool] = any(s in {"management:read", "management:write"} for s in deduped)
    has_data_plane: Final[bool] = any(s not in _MANAGEMENT_ONLY_SCOPES for s in deduped)
    if has_mgmt and has_data_plane:
        raise EnterpriseIamVerificationError(
            "mixed_management_inference_scopes_forbidden",
            "Management scopes cannot be combined with inference or payload scopes on one credential.",
        )
    return deduped


def _credential_kind_for_scopes(scopes: tuple[str, ...]) -> CredentialKind:
    if any(s == "management:write" for s in scopes):
        return CredentialKind.MANAGEMENT
    if all(s in _MANAGEMENT_ONLY_SCOPES for s in scopes):
        return CredentialKind.ADMIN_VIEW_ONLY
    return CredentialKind.INFERENCE


def live_permissions_for_member(scim_user: ScimUserRecord, workspace_id: str) -> frozenset[str] | None:
    """Compute effective current permissions for a SCIM user in workspace_id, or None if inactive/removed."""
    if not scim_user.active:
        return None
    for membership in scim_user.workspace_memberships:
        if membership.workspace_id != workspace_id:
            continue
        if membership.role.value == "suspended":
            return None
        base: frozenset[str] = ROLE_PERMISSIONS[membership.role]
        if membership.custom_scopes is not None:
            return base & frozenset(membership.custom_scopes)
        return base
    return None


def _sanitize_audit_details(details: Mapping[str, object]) -> Mapping[str, object]:
    redacted: Final[Mapping[str, object]] = redact_audit_mapping(details)
    return {
        key: (_REDACTED_VALUE if any(marker in key.lower() for marker in _SENSITIVE_AUDIT_SUBSTRINGS) else value)
        for key, value in redacted.items()
    }


def _trust_view(record: WorkloadTrustPolicyRecord) -> WorkloadTrustPolicyView:
    return WorkloadTrustPolicyView(
        trust_id=record.trust_id,
        organization_id=record.organization_id,
        workspace_id=record.workspace_id,
        application_id=record.application_id,
        issuer=record.issuer,
        audience=record.audience,
        allowed_subjects=record.allowed_subjects,
        max_allowed_scopes=record.max_allowed_scopes,
        max_token_ttl_seconds=record.max_token_ttl_seconds,
        identity_kind=record.identity_kind,
        active=record.active,
        updated_at_epoch=record.updated_at_epoch,
    )


class EnterpriseIamManager:
    """Coordinates OAuth/WID federation, SSO/SCIM lifecycle sync, 4D checks, and security settings."""

    def __init__(self, governance_manager: WorkspaceGovernanceManager | None = None) -> None:
        self._gov_manager: Final[WorkspaceGovernanceManager] = (
            governance_manager if governance_manager is not None else get_workspace_governance_manager()
        )
        self._lock: Final[threading.RLock] = threading.RLock()
        self._trust_policies: Final = dict[str, WorkloadTrustPolicyRecord]()
        self._scim_users: Final = dict[str, ScimUserRecord]()
        self._security_settings: Final = dict[str, AccountSecuritySettings]()
        self._credentials_by_key_id: Final = dict[str, FederatedCredentialRecord]()
        self._consumed_jtis: Final = dict[tuple[str, str], float]()
        self._audit_events: Final = list[EnterpriseIamAuditEvent]()
        self._gov_manager.register_historical_access_guard(self._evaluate_historical_guard)

    @property
    def governance_manager(self) -> WorkspaceGovernanceManager:
        """Return the paired WorkspaceGovernanceManager."""
        return self._gov_manager

    def _record_audit(
        self,
        *,
        action: str,
        outcome: GovernanceDecisionOutcome,
        reason_code: str,
        workspace_id: str | None = None,
        subject_id: str | None = None,
        application_id: str | None = None,
        credential_id: str | None = None,
        timestamp_epoch: float | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        event: Final[EnterpriseIamAuditEvent] = EnterpriseIamAuditEvent(
            audit_id=f"iam_{uuid.uuid4().hex[:12]}",
            timestamp_epoch=timestamp_epoch if timestamp_epoch is not None else time.time(),
            action=action,
            outcome=outcome,
            reason_code=reason_code,
            workspace_id=workspace_id,
            subject_id=subject_id,
            application_id=application_id,
            credential_id=credential_id,
            details=_sanitize_audit_details(details or {}),
        )
        with self._lock:
            self._audit_events.append(event)

    def _deny_with_audit(
        self,
        *,
        status_code: int,
        action: str,
        reason_code: str,
        message: str,
        workspace_id: str | None = None,
        subject_id: str | None = None,
        application_id: str | None = None,
        credential_id: str | None = None,
        now_epoch: float | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self._record_audit(
            action=action,
            outcome=GovernanceDecisionOutcome.DENY,
            reason_code=reason_code,
            workspace_id=workspace_id,
            subject_id=subject_id,
            application_id=application_id,
            credential_id=credential_id,
            timestamp_epoch=now_epoch,
            details=details,
        )
        raise_workspace_governance_http_error(
            status_code,
            reason_code,
            message,
            details=_sanitize_audit_details(details or {}),
        )

    def _require_active_workspace(self, workspace_id: str, *, action: str) -> WorkspaceRecord:
        workspace: Final[WorkspaceRecord | None] = self._gov_manager.resolve_workspace(workspace_id)
        if workspace is None:
            self._deny_with_audit(
                status_code=404,
                action=action,
                reason_code="workspace_not_found",
                message=f"Workspace '{workspace_id}' does not exist.",
                workspace_id=workspace_id,
            )
        assert workspace is not None
        if not workspace.active:
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code="workspace_inactive",
                message=f"Workspace '{workspace_id}' is inactive.",
                workspace_id=workspace_id,
            )
        return workspace

    def _check_network_and_issuer_settings(
        self,
        *,
        settings: AccountSecuritySettings | None,
        action: str,
        workspace_id: str,
        subject_id: str | None,
        application_id: str | None,
        credential_id: str | None,
        source_ip: str | None,
        origin: str | None,
        issuer: str | None,
        audience: str | None,
        now_epoch: float | None,
    ) -> str | None:
        if settings is None:
            return None
        ip_ok, ip_reason = evaluate_source_ip_policy(
            source_ip=source_ip,
            allowed_cidrs=settings.allowed_source_cidrs,
            denied_cidrs=settings.denied_source_cidrs,
            require_ip_when_configured=settings.require_source_ip_when_cidr_configured,
        )
        if not ip_ok and ip_reason is not None:
            return ip_reason
        origin_ok, origin_reason = evaluate_origin_policy(
            origin=origin,
            allowed_origins=settings.allowed_origins,
        )
        if not origin_ok and origin_reason is not None:
            return origin_reason
        if issuer is not None and settings.allowed_oidc_issuers and issuer not in settings.allowed_oidc_issuers:
            return "oidc_issuer_not_allowed"
        if audience is not None and settings.allowed_audiences and audience not in settings.allowed_audiences:
            return "oidc_audience_not_allowed"
        _ = (action, workspace_id, subject_id, application_id, credential_id, now_epoch)
        return None

    def _validate_and_track_jti(
        self,
        *,
        settings: AccountSecuritySettings | None,
        issuer: str,
        jti: str | None,
        expires_at_epoch: float,
        action: str,
        workspace_id: str,
        subject_id: str,
        application_id: str | None,
        now_epoch: float,
    ) -> None:
        enforce_replay: Final[bool] = settings.enforce_jti_replay_protection if settings is not None else True
        if not enforce_replay or jti is None:
            return
        cache_key: Final[tuple[str, str]] = (issuer, jti)
        with self._lock:
            existing_exp: Final[float | None] = self._consumed_jtis.get(cache_key)
            if existing_exp is not None and existing_exp > now_epoch:
                self._deny_with_audit(
                    status_code=403,
                    action=action,
                    reason_code="assertion_jti_replayed",
                    message="Assertion JTI has already been consumed.",
                    workspace_id=workspace_id,
                    subject_id=subject_id,
                    application_id=application_id,
                    now_epoch=now_epoch,
                    details={"issuer": issuer, "jti": jti},
                )
            self._consumed_jtis[cache_key] = expires_at_epoch

    def upsert_security_settings(
        self,
        request: AccountSecuritySettingsUpsertRequest,
        *,
        actor_subject_id: str,
    ) -> AccountSecuritySettings:
        """Configure account and credential security guardrails for a workspace."""
        workspace: Final[WorkspaceRecord] = self._require_active_workspace(
            request.workspace_id,
            action="security_settings_upsert",
        )
        if workspace.organization_id != request.organization_id:
            self._deny_with_audit(
                status_code=403,
                action="security_settings_upsert",
                reason_code="cross_workspace_access_forbidden",
                message="Security settings organization does not match workspace organization.",
                workspace_id=request.workspace_id,
                subject_id=actor_subject_id,
            )
        try:
            allowed_cidrs: Final[tuple[str, ...]] = validate_cidr_entries(request.allowed_source_cidrs)
            denied_cidrs: Final[tuple[str, ...]] = validate_cidr_entries(request.denied_source_cidrs)
        except ValueError as exc:
            self._deny_with_audit(
                status_code=400,
                action="security_settings_upsert",
                reason_code="invalid_cidr_format",
                message=f"Invalid CIDR configuration: {exc}",
                workspace_id=request.workspace_id,
                subject_id=actor_subject_id,
            )
            raise RuntimeError("unreachable") from exc

        settings: Final[AccountSecuritySettings] = AccountSecuritySettings(
            workspace_id=request.workspace_id,
            organization_id=request.organization_id,
            require_credential_expiration=request.require_credential_expiration,
            max_credential_ttl_seconds=request.max_credential_ttl_seconds,
            allowed_source_cidrs=allowed_cidrs,
            denied_source_cidrs=denied_cidrs,
            require_source_ip_when_cidr_configured=request.require_source_ip_when_cidr_configured,
            allowed_origins=tuple(item.strip().lower() for item in request.allowed_origins if item.strip()),
            allowed_oidc_issuers=tuple(item.strip() for item in request.allowed_oidc_issuers if item.strip()),
            allowed_audiences=tuple(item.strip() for item in request.allowed_audiences if item.strip()),
            enforce_jti_replay_protection=request.enforce_jti_replay_protection,
            block_static_long_lived_keys_for_workloads=request.block_static_long_lived_keys_for_workloads,
            updated_at_epoch=time.time(),
        )
        with self._lock:
            self._security_settings[request.workspace_id] = settings
        self._record_audit(
            action="security_settings_upsert",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            workspace_id=request.workspace_id,
            subject_id=actor_subject_id,
            details={
                "max_credential_ttl_seconds": settings.max_credential_ttl_seconds,
                "require_credential_expiration": settings.require_credential_expiration,
                "allowed_cidr_count": len(settings.allowed_source_cidrs),
                "denied_cidr_count": len(settings.denied_source_cidrs),
            },
        )
        return settings

    def get_security_settings(self, workspace_id: str) -> AccountSecuritySettings | None:
        """Return configured account security settings for workspace_id if present."""
        with self._lock:
            return self._security_settings.get(workspace_id)

    def upsert_workload_trust_policy(
        self,
        request: WorkloadTrustPolicyUpsertRequest,
        *,
        actor_subject_id: str,
    ) -> WorkloadTrustPolicyView:
        """Register or update a trusted workload identity issuer and scope ceiling."""
        workspace: Final[WorkspaceRecord] = self._require_active_workspace(
            request.workspace_id,
            action="workload_trust_upsert",
        )
        if workspace.organization_id != request.organization_id:
            self._deny_with_audit(
                status_code=403,
                action="workload_trust_upsert",
                reason_code="cross_workspace_access_forbidden",
                message="Workload trust organization does not match workspace organization.",
                workspace_id=request.workspace_id,
                subject_id=actor_subject_id,
                application_id=request.application_id,
            )
        try:
            validated_scopes: Final[tuple[str, ...]] = validate_explicit_scopes(request.max_allowed_scopes)
        except EnterpriseIamVerificationError as exc:
            self._deny_with_audit(
                status_code=403,
                action="workload_trust_upsert",
                reason_code=exc.reason_code,
                message=exc.message,
                workspace_id=request.workspace_id,
                subject_id=actor_subject_id,
                application_id=request.application_id,
            )
            raise RuntimeError("unreachable") from exc

        record: Final[WorkloadTrustPolicyRecord] = WorkloadTrustPolicyRecord(
            trust_id=request.trust_id,
            organization_id=request.organization_id,
            workspace_id=request.workspace_id,
            application_id=request.application_id,
            issuer=request.issuer,
            audience=request.audience,
            shared_hmac_secret=request.shared_hmac_secret,
            allowed_subjects=request.allowed_subjects,
            max_allowed_scopes=validated_scopes,
            max_token_ttl_seconds=request.max_token_ttl_seconds,
            identity_kind=request.identity_kind,
            active=request.active,
            updated_at_epoch=time.time(),
        )
        with self._lock:
            self._trust_policies[record.trust_id] = record
        self._record_audit(
            action="workload_trust_upsert",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            workspace_id=record.workspace_id,
            subject_id=actor_subject_id,
            application_id=record.application_id,
            details={"trust_id": record.trust_id, "issuer": record.issuer, "max_allowed_scopes": validated_scopes},
        )
        return _trust_view(record)

    def get_workload_trust_policy(self, trust_id: str) -> WorkloadTrustPolicyView | None:
        """Return public projection of a registered workload trust policy."""
        with self._lock:
            record: Final[WorkloadTrustPolicyRecord | None] = self._trust_policies.get(trust_id)
            return _trust_view(record) if record is not None else None

    def _verify_trust_and_claims(
        self,
        *,
        request: FederatedTokenExchangeRequest,
        now_epoch: float,
    ) -> tuple[WorkloadTrustPolicyRecord, VerifiedJwtClaims, AccountSecuritySettings | None]:
        with self._lock:
            trust: Final[WorkloadTrustPolicyRecord | None] = self._trust_policies.get(request.trust_id)
            settings: Final[AccountSecuritySettings | None] = self._security_settings.get(request.workspace_id)
        if trust is None or not trust.active:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="workload_trust_not_found_or_inactive",
                message="Workload trust policy does not exist or is inactive.",
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
                details={"trust_id": request.trust_id},
            )
        assert trust is not None
        if trust.workspace_id != request.workspace_id:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="cross_workspace_trust_forbidden",
                message="Workload trust policy belongs to another workspace.",
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
        if trust.application_id != request.application_id:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="application_subject_mismatch",
                message="Requested application_id does not match workload trust binding.",
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
        setting_failure: Final[str | None] = self._check_network_and_issuer_settings(
            settings=settings,
            action="workload_token_exchange",
            workspace_id=request.workspace_id,
            subject_id=f"app:{request.application_id}",
            application_id=request.application_id,
            credential_id=None,
            source_ip=request.source_ip,
            origin=request.origin,
            issuer=trust.issuer,
            audience=trust.audience,
            now_epoch=now_epoch,
        )
        if setting_failure is not None:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code=setting_failure,
                message=f"Security setting blocked token exchange ({setting_failure}).",
                workspace_id=request.workspace_id,
                subject_id=f"app:{request.application_id}",
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
        try:
            claims: Final[VerifiedJwtClaims] = verify_hs256_jwt_assertion(
                token=request.assertion_jwt,
                shared_secret=trust.shared_hmac_secret,
                expected_issuer=trust.issuer,
                expected_audience=trust.audience,
                now_epoch=now_epoch,
            )
        except EnterpriseIamVerificationError as exc:
            self._deny_with_audit(
                status_code=401 if exc.reason_code in {"jwt_expired", "invalid_jwt_signature"} else 403,
                action="workload_token_exchange",
                reason_code=exc.reason_code,
                message=exc.message,
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
            raise RuntimeError("unreachable") from exc
        if claims.sub not in trust.allowed_subjects:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="workload_subject_not_allowed",
                message="Assertion subject is not authorized by workload trust policy.",
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
                details={"sub": claims.sub},
            )
        if claims.application_id is not None and claims.application_id != trust.application_id:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="application_subject_mismatch",
                message="Assertion application_id claim mismatches workload trust policy.",
                workspace_id=request.workspace_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
        return (trust, claims, settings)

    def _resolve_workload_scopes_and_ttl(
        self,
        *,
        request: FederatedTokenExchangeRequest,
        trust: WorkloadTrustPolicyRecord,
        claims: VerifiedJwtClaims,
        settings: AccountSecuritySettings | None,
        now_epoch: float,
    ) -> tuple[tuple[str, ...], float]:
        candidate_scopes: Final[tuple[str, ...]] = (
            request.requested_scopes if request.requested_scopes else claims.scopes
        )
        try:
            validated: Final[tuple[str, ...]] = validate_explicit_scopes(candidate_scopes)
        except EnterpriseIamVerificationError as exc:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code=exc.reason_code,
                message=exc.message,
                workspace_id=trust.workspace_id,
                subject_id=f"app:{trust.application_id}",
                application_id=trust.application_id,
                now_epoch=now_epoch,
            )
            raise RuntimeError("unreachable") from exc

        if not frozenset(validated).issubset(frozenset(trust.max_allowed_scopes)):
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="requested_scope_exceeds_trust_policy",
                message="Requested scopes exceed workload trust policy ceiling.",
                workspace_id=trust.workspace_id,
                subject_id=f"app:{trust.application_id}",
                application_id=trust.application_id,
                now_epoch=now_epoch,
                details={"requested_scopes": validated},
            )
        if claims.scopes and request.requested_scopes and not frozenset(validated).issubset(frozenset(claims.scopes)):
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="requested_scope_exceeds_assertion",
                message="Requested scopes exceed scopes signed inside the assertion.",
                workspace_id=trust.workspace_id,
                subject_id=f"app:{trust.application_id}",
                application_id=trust.application_id,
                now_epoch=now_epoch,
            )

        effective_max_ttl: Final[int] = (
            min(trust.max_token_ttl_seconds, settings.max_credential_ttl_seconds)
            if settings is not None
            else trust.max_token_ttl_seconds
        )
        if request.requested_ttl_seconds > effective_max_ttl:
            self._deny_with_audit(
                status_code=403,
                action="workload_token_exchange",
                reason_code="credential_ttl_exceeds_max",
                message=f"Requested TTL {request.requested_ttl_seconds}s exceeds maximum {effective_max_ttl}s.",
                workspace_id=trust.workspace_id,
                subject_id=f"app:{trust.application_id}",
                application_id=trust.application_id,
                now_epoch=now_epoch,
            )
        return (validated, now_epoch + float(request.requested_ttl_seconds))

    def _issue_governed_federated_credential(
        self,
        *,
        key_id: str,
        credential_id: str,
        identity_kind: FederatedIdentityKind,
        organization_id: str,
        workspace_id: str,
        subject_id: str,
        application_id: str | None,
        granted_scopes: tuple[str, ...],
        issued_at_epoch: float,
        expires_at_epoch: float | None,
        issuer: str | None,
        audience: str | None,
        jti: str | None,
        actor_subject_id: str,
        actor_key_id: str,
        allowed_resource_ids: tuple[str, ...] = (),
    ) -> tuple[FederatedCredentialRecord, str, GovernanceKeyRecord]:
        raw_token: Final[str] = f"sk-fed-{secrets.token_urlsafe(20)}"
        gov_res: Final[GovernanceKeyResponse] = self._gov_manager.issue_key(
            GovernanceKeyIssueRequest(
                key_id=key_id,
                raw_token=raw_token,
                key_kind=_credential_kind_for_scopes(granted_scopes),
                organization_id=organization_id,
                workspace_id=workspace_id,
                subject_id=subject_id,
                allowed_scopes=granted_scopes,
                created_at_epoch=issued_at_epoch,
                allowed_resource_ids=allowed_resource_ids,
            ),
            actor_subject_id=actor_subject_id,
            actor_key_id=actor_key_id,
        )
        fed_record: Final[FederatedCredentialRecord] = FederatedCredentialRecord(
            credential_id=credential_id,
            governance_key_id=gov_res.key.key_id,
            identity_kind=identity_kind,
            organization_id=organization_id,
            workspace_id=workspace_id,
            subject_id=subject_id,
            application_id=application_id,
            granted_scopes=granted_scopes,
            issued_at_epoch=issued_at_epoch,
            expires_at_epoch=expires_at_epoch,
            issuer=issuer,
            audience=audience,
            jti=jti,
        )
        with self._lock:
            self._credentials_by_key_id[fed_record.governance_key_id] = fed_record
        return (fed_record, raw_token, gov_res.key)

    def exchange_workload_token(
        self,
        request: FederatedTokenExchangeRequest,
    ) -> FederatedTokenExchangeResponse:
        """Verify signed workload or OAuth assertion and mint a bound short-lived gateway token."""
        now_epoch: Final[float] = request.now_epoch if request.now_epoch is not None else time.time()
        _ = self._require_active_workspace(request.workspace_id, action="workload_token_exchange")
        trust, claims, settings = self._verify_trust_and_claims(request=request, now_epoch=now_epoch)
        granted_scopes, expires_at = self._resolve_workload_scopes_and_ttl(
            request=request,
            trust=trust,
            claims=claims,
            settings=settings,
            now_epoch=now_epoch,
        )
        subject_id: Final[str] = f"app:{trust.application_id}"
        self._validate_and_track_jti(
            settings=settings,
            issuer=trust.issuer,
            jti=claims.jti,
            expires_at_epoch=claims.exp,
            action="workload_token_exchange",
            workspace_id=trust.workspace_id,
            subject_id=subject_id,
            application_id=trust.application_id,
            now_epoch=now_epoch,
        )
        cred_id: Final[str] = f"fed_{uuid.uuid4().hex[:12]}"
        fed_record, raw_token, _gov_key = self._issue_governed_federated_credential(
            key_id=f"key_{cred_id}",
            credential_id=cred_id,
            identity_kind=trust.identity_kind,
            organization_id=trust.organization_id,
            workspace_id=trust.workspace_id,
            subject_id=subject_id,
            application_id=trust.application_id,
            granted_scopes=granted_scopes,
            issued_at_epoch=now_epoch,
            expires_at_epoch=expires_at,
            issuer=trust.issuer,
            audience=trust.audience,
            jti=claims.jti,
            actor_subject_id=subject_id,
            actor_key_id=trust.trust_id,
        )
        self._record_audit(
            action="workload_token_exchange",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            workspace_id=trust.workspace_id,
            subject_id=subject_id,
            application_id=trust.application_id,
            credential_id=fed_record.credential_id,
            timestamp_epoch=now_epoch,
            details={"trust_id": trust.trust_id, "granted_scopes": granted_scopes, "sub": claims.sub},
        )
        return FederatedTokenExchangeResponse(
            credential_id=fed_record.credential_id,
            governance_key_id=fed_record.governance_key_id,
            access_token=raw_token,
            identity_kind=fed_record.identity_kind,
            organization_id=fed_record.organization_id,
            workspace_id=fed_record.workspace_id,
            application_id=trust.application_id,
            subject_id=subject_id,
            granted_scopes=granted_scopes,
            issued_at_epoch=now_epoch,
            expires_at_epoch=expires_at,
        )

    def _validate_single_scim_membership(
        self,
        *,
        membership: ScimWorkspaceMembership,
        organization_id: str,
        subject_id: str,
        action: str,
    ) -> None:
        workspace: Final[WorkspaceRecord] = self._require_active_workspace(membership.workspace_id, action=action)
        if workspace.organization_id != organization_id:
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code="cross_workspace_access_forbidden",
                message="SCIM membership workspace organization mismatch.",
                workspace_id=membership.workspace_id,
                subject_id=subject_id,
            )
        if membership.custom_scopes is not None:
            try:
                _ = validate_explicit_scopes(membership.custom_scopes)
            except EnterpriseIamVerificationError as exc:
                self._deny_with_audit(
                    status_code=403,
                    action=action,
                    reason_code=exc.reason_code,
                    message=exc.message,
                    workspace_id=membership.workspace_id,
                    subject_id=subject_id,
                )

    def _validate_scim_memberships(
        self,
        *,
        memberships: tuple[ScimWorkspaceMembership, ...],
        organization_id: str,
        subject_id: str,
        action: str,
    ) -> None:
        for membership in memberships:
            self._validate_single_scim_membership(
                membership=membership,
                organization_id=organization_id,
                subject_id=subject_id,
                action=action,
            )

    def upsert_scim_user(
        self,
        request: ScimUserUpsertRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> ScimUserRecord:
        """Provision or replace a SCIM directory user and workspace role bindings."""
        self._validate_scim_memberships(
            memberships=request.workspace_memberships,
            organization_id=request.organization_id,
            subject_id=request.subject_id,
            action="scim_user_upsert",
        )
        record: Final[ScimUserRecord] = ScimUserRecord(
            subject_id=request.subject_id,
            organization_id=request.organization_id,
            external_id=request.external_id,
            email=request.email,
            active=request.active,
            workspace_memberships=request.workspace_memberships,
            updated_at_epoch=time.time(),
        )
        with self._lock:
            self._scim_users[record.subject_id] = record
        if not record.active:
            _ = self._revoke_subject_credentials_on_sync(
                user=record,
                reason="scim_user_deactivated",
                revoke_on_role_change=True,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
            )
        self._record_audit(
            action="scim_user_upsert",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            subject_id=record.subject_id,
            details={"active": record.active, "workspace_count": len(record.workspace_memberships)},
        )
        return record

    def get_scim_user(self, subject_id: str) -> ScimUserRecord | None:
        """Look up a registered SCIM user record by subject_id."""
        with self._lock:
            return self._scim_users.get(subject_id)

    def _revoke_single_key(
        self,
        *,
        key_id: str,
        reason: str,
        now_epoch: float,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> str | None:
        with self._lock:
            fed: Final[FederatedCredentialRecord | None] = self._credentials_by_key_id.get(key_id)
            if fed is not None and not fed.revoked:
                self._credentials_by_key_id[key_id] = fed.model_copy(
                    update={"revoked": True, "revoked_at_epoch": now_epoch, "revoked_reason": reason}
                )
        gov_key: Final[GovernanceKeyRecord | None] = self._gov_manager.resolve_key_by_id(key_id)
        if gov_key is not None and not gov_key.revoked:
            _ = self._gov_manager.revoke_key(
                GovernanceKeyRevokeRequest(key_id=key_id, reason=reason),
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
            )
        return fed.credential_id if fed is not None else None

    def _revoke_subject_credentials_on_sync(
        self,
        *,
        user: ScimUserRecord,
        reason: str,
        revoke_on_role_change: bool,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        snapshot: Final = self._gov_manager.reload_from_backend()
        now_epoch: Final[float] = time.time()
        revoked_pairs: Final[tuple[tuple[str | None, str], ...]] = tuple(
            (
                self._revoke_single_key(
                    key_id=gov_key.key_id,
                    reason=reason,
                    now_epoch=now_epoch,
                    actor_subject_id=actor_subject_id,
                    actor_key_id=actor_key_id,
                ),
                gov_key.key_id,
            )
            for gov_key in snapshot.keys.values()
            if gov_key.subject_id == user.subject_id
            and not gov_key.revoked
            and self._should_revoke_key_for_user(
                user=user,
                gov_key=gov_key,
                revoke_on_role_change=revoke_on_role_change,
            )
        )
        return (
            tuple(cred_id for cred_id, _key_id in revoked_pairs if cred_id is not None),
            tuple(key_id for _cred_id, key_id in revoked_pairs),
        )

    @staticmethod
    def _should_revoke_key_for_user(
        *,
        user: ScimUserRecord,
        gov_key: GovernanceKeyRecord,
        revoke_on_role_change: bool,
    ) -> bool:
        if not user.active:
            return True
        live_perms: Final[frozenset[str] | None] = live_permissions_for_member(user, gov_key.workspace_id)
        if live_perms is None:
            return True
        if not revoke_on_role_change:
            return False
        key_scopes: Final[frozenset[str]] = frozenset(gov_key.allowed_scopes)
        return not key_scopes or not key_scopes.issubset(live_perms)

    def sync_scim_user(
        self,
        subject_id: str,
        request: ScimUserSyncRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> ScimSyncResponse:
        """Apply SCIM deactivation, workspace removal, or role changes with instant key revocation."""
        with self._lock:
            existing: Final[ScimUserRecord | None] = self._scim_users.get(subject_id)
        if existing is None:
            self._deny_with_audit(
                status_code=404,
                action="scim_user_sync",
                reason_code="scim_user_not_found",
                message=f"SCIM user '{subject_id}' does not exist.",
                subject_id=subject_id,
            )
        assert existing is not None
        self._validate_scim_memberships(
            memberships=request.workspace_memberships,
            organization_id=existing.organization_id,
            subject_id=subject_id,
            action="scim_user_sync",
        )
        updated: Final[ScimUserRecord] = ScimUserRecord(
            subject_id=existing.subject_id,
            organization_id=existing.organization_id,
            external_id=existing.external_id,
            email=existing.email,
            active=request.active,
            workspace_memberships=request.workspace_memberships,
            updated_at_epoch=time.time(),
        )
        with self._lock:
            self._scim_users[subject_id] = updated

        revoked_creds, revoked_keys = self._revoke_subject_credentials_on_sync(
            user=updated,
            reason=request.reason,
            revoke_on_role_change=request.revoke_personal_keys_on_role_change,
            actor_subject_id=actor_subject_id,
            actor_key_id=actor_key_id,
        )
        self._record_audit(
            action="scim_user_sync",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="scim_sync_applied",
            subject_id=subject_id,
            details={
                "active": updated.active,
                "revoked_key_count": len(revoked_keys),
                "revoked_credential_count": len(revoked_creds),
                "reason": request.reason,
            },
        )
        return ScimSyncResponse(
            user=updated,
            revoked_credential_ids=revoked_creds,
            revoked_governance_key_ids=revoked_keys,
        )

    def _validate_user_issuance_request(
        self,
        *,
        action: str,
        subject_id: str,
        workspace_id: str,
        requested_scopes: tuple[str, ...],
        ttl_seconds: int | None,
        source_ip: str | None,
        origin: str | None,
        issuer: str | None,
        audience: str | None,
        now_epoch: float,
    ) -> tuple[WorkspaceRecord, AccountSecuritySettings | None, tuple[str, ...]]:
        workspace: Final[WorkspaceRecord] = self._require_active_workspace(workspace_id, action=action)
        with self._lock:
            scim_user: Final[ScimUserRecord | None] = self._scim_users.get(subject_id)
            settings: Final[AccountSecuritySettings | None] = self._security_settings.get(workspace_id)
        if scim_user is None:
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code="scim_user_not_found",
                message=f"Subject '{subject_id}' is not provisioned via SCIM.",
                workspace_id=workspace_id,
                subject_id=subject_id,
                now_epoch=now_epoch,
            )
        assert scim_user is not None
        live_perms: Final[frozenset[str] | None] = live_permissions_for_member(scim_user, workspace_id)
        if live_perms is None:
            reason: Final[str] = (
                "scim_subject_deactivated" if not scim_user.active else "scim_workspace_membership_revoked"
            )
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code=reason,
                message="Subject lacks active SCIM membership in target workspace.",
                workspace_id=workspace_id,
                subject_id=subject_id,
                now_epoch=now_epoch,
            )
        assert live_perms is not None
        setting_failure: Final[str | None] = self._check_network_and_issuer_settings(
            settings=settings,
            action=action,
            workspace_id=workspace_id,
            subject_id=subject_id,
            application_id=None,
            credential_id=None,
            source_ip=source_ip,
            origin=origin,
            issuer=issuer,
            audience=audience,
            now_epoch=now_epoch,
        )
        if setting_failure is not None:
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code=setting_failure,
                message=f"Security setting blocked credential issuance ({setting_failure}).",
                workspace_id=workspace_id,
                subject_id=subject_id,
                now_epoch=now_epoch,
            )
        if settings is not None:
            if settings.require_credential_expiration and ttl_seconds is None:
                self._deny_with_audit(
                    status_code=403,
                    action=action,
                    reason_code="credential_expiration_required",
                    message="Workspace security settings require an explicit credential expiration TTL.",
                    workspace_id=workspace_id,
                    subject_id=subject_id,
                    now_epoch=now_epoch,
                )
            if ttl_seconds is not None and ttl_seconds > settings.max_credential_ttl_seconds:
                self._deny_with_audit(
                    status_code=403,
                    action=action,
                    reason_code="credential_ttl_exceeds_max",
                    message=f"Credential TTL {ttl_seconds}s exceeds max {settings.max_credential_ttl_seconds}s.",
                    workspace_id=workspace_id,
                    subject_id=subject_id,
                    now_epoch=now_epoch,
                )
        try:
            validated_scopes: Final[tuple[str, ...]] = validate_explicit_scopes(requested_scopes)
        except EnterpriseIamVerificationError as exc:
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code=exc.reason_code,
                message=exc.message,
                workspace_id=workspace_id,
                subject_id=subject_id,
                now_epoch=now_epoch,
            )
            raise RuntimeError("unreachable") from exc
        if not frozenset(validated_scopes).issubset(live_perms):
            self._deny_with_audit(
                status_code=403,
                action=action,
                reason_code="scim_role_permission_denied",
                message="Requested scopes exceed subject's current SCIM role permissions.",
                workspace_id=workspace_id,
                subject_id=subject_id,
                now_epoch=now_epoch,
                details={"requested_scopes": validated_scopes},
            )
        return (workspace, settings, validated_scopes)

    def create_sso_session(
        self,
        request: SsoSessionCreateRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> FederatedCredentialIssueResponse:
        """Create a scoped enterprise SSO session bound to active SCIM membership and TTL."""
        now_epoch: Final[float] = request.now_epoch if request.now_epoch is not None else time.time()
        workspace, settings, granted_scopes = self._validate_user_issuance_request(
            action="sso_session_create",
            subject_id=request.subject_id,
            workspace_id=request.workspace_id,
            requested_scopes=request.requested_scopes,
            ttl_seconds=request.ttl_seconds,
            source_ip=request.source_ip,
            origin=request.origin,
            issuer=request.idp_issuer,
            audience=request.audience,
            now_epoch=now_epoch,
        )
        expires_at: Final[float] = now_epoch + float(request.ttl_seconds)
        self._validate_and_track_jti(
            settings=settings,
            issuer=request.idp_issuer,
            jti=request.session_jti,
            expires_at_epoch=expires_at,
            action="sso_session_create",
            workspace_id=workspace.workspace_id,
            subject_id=request.subject_id,
            application_id=None,
            now_epoch=now_epoch,
        )
        cred_id: Final[str] = f"sso_{uuid.uuid4().hex[:12]}"
        fed_record, raw_token, gov_key = self._issue_governed_federated_credential(
            key_id=f"key_{cred_id}",
            credential_id=cred_id,
            identity_kind=FederatedIdentityKind.SSO_SESSION,
            organization_id=workspace.organization_id,
            workspace_id=workspace.workspace_id,
            subject_id=request.subject_id,
            application_id=None,
            granted_scopes=granted_scopes,
            issued_at_epoch=now_epoch,
            expires_at_epoch=expires_at,
            issuer=request.idp_issuer,
            audience=request.audience,
            jti=request.session_jti,
            actor_subject_id=actor_subject_id,
            actor_key_id=actor_key_id,
        )
        self._record_audit(
            action="sso_session_create",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            workspace_id=workspace.workspace_id,
            subject_id=request.subject_id,
            credential_id=fed_record.credential_id,
            timestamp_epoch=now_epoch,
            details={"granted_scopes": granted_scopes, "issuer": request.idp_issuer},
        )
        return FederatedCredentialIssueResponse(credential=fed_record, access_token=raw_token, governance_key=gov_key)

    def issue_scim_personal_key(
        self,
        request: ScimPersonalKeyIssueRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> FederatedCredentialIssueResponse:
        """Issue a SCIM-governed personal key linked directly to live SCIM role permissions."""
        now_epoch: Final[float] = request.now_epoch if request.now_epoch is not None else time.time()
        workspace, _settings, granted_scopes = self._validate_user_issuance_request(
            action="scim_personal_key_issue",
            subject_id=request.subject_id,
            workspace_id=request.workspace_id,
            requested_scopes=request.requested_scopes,
            ttl_seconds=request.ttl_seconds,
            source_ip=request.source_ip,
            origin=request.origin,
            issuer=None,
            audience=None,
            now_epoch=now_epoch,
        )
        cred_id: Final[str] = f"pk_{uuid.uuid4().hex[:12]}"
        target_key_id: Final[str] = request.key_id or f"key_{cred_id}"
        expires_at: Final[float | None] = (
            now_epoch + float(request.ttl_seconds) if request.ttl_seconds is not None else None
        )
        fed_record, raw_token, gov_key = self._issue_governed_federated_credential(
            key_id=target_key_id,
            credential_id=cred_id,
            identity_kind=FederatedIdentityKind.SCIM_PERSONAL_KEY,
            organization_id=workspace.organization_id,
            workspace_id=workspace.workspace_id,
            subject_id=request.subject_id,
            application_id=None,
            granted_scopes=granted_scopes,
            issued_at_epoch=now_epoch,
            expires_at_epoch=expires_at,
            issuer=None,
            audience=None,
            jti=None,
            actor_subject_id=actor_subject_id,
            actor_key_id=actor_key_id,
            allowed_resource_ids=request.allowed_resource_ids,
        )
        self._record_audit(
            action="scim_personal_key_issue",
            outcome=GovernanceDecisionOutcome.ALLOW,
            reason_code="allowed",
            workspace_id=workspace.workspace_id,
            subject_id=request.subject_id,
            credential_id=fed_record.credential_id,
            timestamp_epoch=now_epoch,
            details={"key_id": target_key_id, "granted_scopes": granted_scopes},
        )
        return FederatedCredentialIssueResponse(credential=fed_record, access_token=raw_token, governance_key=gov_key)

    def _check_federated_binding_and_ttl(
        self,
        *,
        fed_cred: FederatedCredentialRecord | None,
        governance_key: GovernanceKeyRecord,
        settings: AccountSecuritySettings | None,
        application_id: str | None,
        now_epoch: float,
    ) -> tuple[int, str] | None:
        if fed_cred is not None:
            if fed_cred.revoked:
                return (401, "credential_revoked")
            if fed_cred.expires_at_epoch is not None and now_epoch >= fed_cred.expires_at_epoch:
                return (401, "credential_expired")
            if (
                fed_cred.application_id is not None
                and application_id is not None
                and application_id != fed_cred.application_id
            ):
                return (403, "application_subject_mismatch")

        if settings is None:
            return None

        is_workload_caller: Final[bool] = governance_key.subject_id.startswith("app:") or application_id is not None
        if settings.block_static_long_lived_keys_for_workloads and fed_cred is None and is_workload_caller:
            return (403, "workload_static_key_forbidden")

        if settings.require_credential_expiration:
            expires_at: Final[float | None] = fed_cred.expires_at_epoch if fed_cred is not None else None
            if expires_at is None:
                return (403, "credential_expiration_required")
            ttl_span: Final[float] = expires_at - fed_cred.issued_at_epoch if fed_cred is not None else 0.0
            if ttl_span > float(settings.max_credential_ttl_seconds):
                return (403, "credential_ttl_exceeds_max")
            if now_epoch >= expires_at:
                return (401, "credential_expired")
        return None

    def _evaluate_runtime_verdict(
        self,
        *,
        governance_key: GovernanceKeyRecord,
        actor_subject_id: str,
        workspace_id: str,
        required_any_scopes: tuple[str, ...],
        application_id: str | None,
        source_ip: str | None,
        origin: str | None,
        now_epoch: float,
        check_network: bool,
    ) -> tuple[int, str | None, str | None]:
        with self._lock:
            fed_cred: Final[FederatedCredentialRecord | None] = self._credentials_by_key_id.get(governance_key.key_id)
            settings: Final[AccountSecuritySettings | None] = self._security_settings.get(workspace_id)
            scim_user: Final[ScimUserRecord | None] = self._scim_users.get(actor_subject_id)

        cred_id: Final[str | None] = fed_cred.credential_id if fed_cred is not None else None
        if governance_key.workspace_id != workspace_id:
            return (403, "cross_workspace_access_forbidden", cred_id)
        binding_failure: Final[tuple[int, str] | None] = self._check_federated_binding_and_ttl(
            fed_cred=fed_cred,
            governance_key=governance_key,
            settings=settings,
            application_id=application_id,
            now_epoch=now_epoch,
        )
        if binding_failure is not None:
            return (binding_failure[0], binding_failure[1], cred_id)

        if check_network:
            net_failure: Final[str | None] = self._check_network_and_issuer_settings(
                settings=settings,
                action="runtime_admission",
                workspace_id=workspace_id,
                subject_id=actor_subject_id,
                application_id=application_id,
                credential_id=cred_id,
                source_ip=source_ip,
                origin=origin,
                issuer=fed_cred.issuer if fed_cred is not None else None,
                audience=fed_cred.audience if fed_cred is not None else None,
                now_epoch=now_epoch,
            )
            if net_failure is not None:
                return (403, net_failure, cred_id)

        if scim_user is not None:
            live_perms: Final[frozenset[str] | None] = live_permissions_for_member(scim_user, workspace_id)
            if live_perms is None:
                reason: Final[str] = (
                    "scim_subject_deactivated" if not scim_user.active else "scim_workspace_membership_revoked"
                )
                return (403, reason, cred_id)
            if required_any_scopes and not any(scope in live_perms for scope in required_any_scopes):
                return (403, "scim_role_permission_denied", cred_id)

        if (
            fed_cred is not None
            and required_any_scopes
            and not any(scope in fed_cred.granted_scopes for scope in required_any_scopes)
        ):
            return (403, "federated_scope_denied", cred_id)

        return (200, None, cred_id)

    def enforce_runtime_admission(
        self,
        *,
        route: str,
        method: str,
        governance_key: GovernanceKeyRecord,
        actor_subject_id: str,
        application_id: str | None = None,
        source_ip: str | None = None,
        origin: str | None = None,
        now_epoch: float | None = None,
    ) -> None:
        """Enforce live SCIM, federated scope, application binding, and security settings for an HTTP call."""
        effective_now: Final[float] = now_epoch if now_epoch is not None else time.time()
        required: Final[tuple[str, ...]] = required_scopes_for_route(route, method=method)
        status_code, failure_reason, cred_id = self._evaluate_runtime_verdict(
            governance_key=governance_key,
            actor_subject_id=actor_subject_id,
            workspace_id=governance_key.workspace_id,
            required_any_scopes=required,
            application_id=application_id,
            source_ip=source_ip,
            origin=origin,
            now_epoch=effective_now,
            check_network=True,
        )
        if failure_reason is not None:
            self._deny_with_audit(
                status_code=status_code,
                action="runtime_admission",
                reason_code=failure_reason,
                message=f"Enterprise IAM admission denied request ({failure_reason}).",
                workspace_id=governance_key.workspace_id,
                subject_id=actor_subject_id,
                application_id=application_id,
                credential_id=cred_id,
                now_epoch=effective_now,
                details={"route": _normalize_route_path(route), "method": method},
            )

    def _evaluate_historical_guard(
        self,
        actor_subject_id: str,
        governance_key: GovernanceKeyRecord,
        resource: HistoricalResourceRecord,
    ) -> str | None:
        required: Final[tuple[str, ...]] = (f"resource:{resource.resource_type.value}:read", "history:read")
        _status_code, failure_reason, cred_id = self._evaluate_runtime_verdict(
            governance_key=governance_key,
            actor_subject_id=actor_subject_id,
            workspace_id=resource.workspace_id,
            required_any_scopes=required,
            application_id=None,
            source_ip=None,
            origin=None,
            now_epoch=time.time(),
            check_network=False,
        )
        if failure_reason is not None:
            self._record_audit(
                action="historical_resource_access",
                outcome=GovernanceDecisionOutcome.DENY,
                reason_code=failure_reason,
                workspace_id=resource.workspace_id,
                subject_id=actor_subject_id,
                credential_id=cred_id,
                details={"resource_id": resource.resource_id, "resource_type": resource.resource_type.value},
            )
            return failure_reason
        return None

    def evaluate_federated_resource_access(
        self,
        request: FederatedResourceAccessRequest,
    ) -> FederatedResourceAccessResponse:
        """Evaluate full 4D resource access combining live SCIM permissions, security settings, and #139 4D check."""
        now_epoch: Final[float] = request.now_epoch if request.now_epoch is not None else time.time()
        snapshot: Final = self._gov_manager.reload_from_backend()
        resource: Final[HistoricalResourceRecord | None] = snapshot.historical_resources.get(request.resource_id)
        if resource is None:
            self._deny_with_audit(
                status_code=404,
                action="federated_resource_access",
                reason_code="resource_not_found",
                message=f"Historical resource '{request.resource_id}' does not exist.",
                subject_id=request.actor_subject_id,
                application_id=request.application_id,
                now_epoch=now_epoch,
            )
        assert resource is not None

        gov_key: Final[GovernanceKeyRecord | None] = snapshot.keys.get(request.key_id)
        if gov_key is None:
            self._record_audit(
                action="federated_resource_access",
                outcome=GovernanceDecisionOutcome.DENY,
                reason_code="credential_not_found",
                workspace_id=resource.workspace_id,
                subject_id=request.actor_subject_id,
                application_id=request.application_id,
                timestamp_epoch=now_epoch,
                details={"resource_id": resource.resource_id, "key_id": request.key_id},
            )
            return FederatedResourceAccessResponse(
                outcome=GovernanceDecisionOutcome.DENY,
                allowed=False,
                reason_code="credential_not_found",
                resource_id=resource.resource_id,
                resource_type=resource.resource_type,
                workspace_id=resource.workspace_id,
                key_id=request.key_id,
                actor_subject_id=request.actor_subject_id,
                effective_scopes=(),
            )

        required: Final[tuple[str, ...]] = (f"resource:{resource.resource_type.value}:read", "history:read")
        _status, failure_reason, cred_id = self._evaluate_runtime_verdict(
            governance_key=gov_key,
            actor_subject_id=request.actor_subject_id,
            workspace_id=resource.workspace_id,
            required_any_scopes=required,
            application_id=request.application_id,
            source_ip=request.source_ip,
            origin=request.origin,
            now_epoch=now_epoch,
            check_network=True,
        )

        with self._lock:
            scim_user: Final[ScimUserRecord | None] = self._scim_users.get(request.actor_subject_id)
            fed_cred: Final[FederatedCredentialRecord | None] = self._credentials_by_key_id.get(gov_key.key_id)

        key_scopes: Final[frozenset[str]] = (
            frozenset(fed_cred.granted_scopes) if fed_cred is not None else frozenset(gov_key.allowed_scopes)
        )
        live_perms: Final[frozenset[str] | None] = (
            live_permissions_for_member(scim_user, resource.workspace_id) if scim_user is not None else None
        )
        effective_scopes: Final[tuple[str, ...]] = tuple(
            sorted(key_scopes & live_perms if live_perms is not None else key_scopes)
        )

        if failure_reason is not None:
            self._record_audit(
                action="federated_resource_access",
                outcome=GovernanceDecisionOutcome.DENY,
                reason_code=failure_reason,
                workspace_id=resource.workspace_id,
                subject_id=request.actor_subject_id,
                application_id=request.application_id,
                credential_id=cred_id,
                timestamp_epoch=now_epoch,
                details={"resource_id": resource.resource_id, "resource_type": resource.resource_type.value},
            )
            return FederatedResourceAccessResponse(
                outcome=GovernanceDecisionOutcome.DENY,
                allowed=False,
                reason_code=failure_reason,
                resource_id=resource.resource_id,
                resource_type=resource.resource_type,
                workspace_id=resource.workspace_id,
                key_id=gov_key.key_id,
                actor_subject_id=request.actor_subject_id,
                effective_scopes=effective_scopes,
            )

        base_verdict: Final[HistoricalAccessCheckResponse] = self._gov_manager.check_historical_access(
            HistoricalAccessCheckRequest(
                resource_id=request.resource_id,
                key_id=request.key_id,
                actor_subject_id=request.actor_subject_id,
            )
        )
        self._record_audit(
            action="federated_resource_access",
            outcome=base_verdict.outcome,
            reason_code=base_verdict.reason_code,
            workspace_id=resource.workspace_id,
            subject_id=request.actor_subject_id,
            application_id=request.application_id,
            credential_id=cred_id,
            timestamp_epoch=now_epoch,
            details={"resource_id": resource.resource_id, "resource_type": resource.resource_type.value},
        )
        return FederatedResourceAccessResponse(
            outcome=base_verdict.outcome,
            allowed=base_verdict.allowed,
            reason_code=base_verdict.reason_code,
            resource_id=base_verdict.resource_id,
            resource_type=resource.resource_type,
            workspace_id=base_verdict.workspace_id,
            key_id=base_verdict.key_id,
            actor_subject_id=request.actor_subject_id,
            effective_scopes=effective_scopes,
        )

    def list_audit_events(self) -> EnterpriseIamAuditListResponse:
        """Return chronological secret-free enterprise IAM audit events."""
        with self._lock:
            return EnterpriseIamAuditListResponse(events=tuple(self._audit_events))


_IAM_MANAGER_LOCK: Final[threading.RLock] = threading.RLock()
_IAM_MANAGER_HOLDER: Final[list[EnterpriseIamManager | None]] = [None]  # mutable-ok: singleton holder


def get_enterprise_iam_manager() -> EnterpriseIamManager:
    """Return process-wide EnterpriseIamManager bound to current WorkspaceGovernanceManager."""
    gov_mgr: Final[WorkspaceGovernanceManager] = get_workspace_governance_manager()
    with _IAM_MANAGER_LOCK:
        existing: Final[EnterpriseIamManager | None] = _IAM_MANAGER_HOLDER[0]
        if existing is not None and existing.governance_manager is gov_mgr:
            return existing
        created: Final[EnterpriseIamManager] = EnterpriseIamManager(governance_manager=gov_mgr)
        _IAM_MANAGER_HOLDER[0] = created
        return created


def set_enterprise_iam_manager(manager: EnterpriseIamManager) -> None:
    """Install a custom EnterpriseIamManager instance for isolated tests or bespoke deployments."""
    with _IAM_MANAGER_LOCK:
        _IAM_MANAGER_HOLDER[0] = manager


def reset_enterprise_iam_manager() -> None:
    """Reset the EnterpriseIamManager singleton for isolated tests."""
    with _IAM_MANAGER_LOCK:
        _IAM_MANAGER_HOLDER[0] = None
