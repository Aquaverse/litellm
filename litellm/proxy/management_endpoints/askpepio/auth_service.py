"""Token exchange, session revocation, bearer verification, master-key auth, and idempotency coordinator."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError, AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.models import (
    CLIENT_ASSERTION_TYPE_JWT_BEARER,
    CONSOLE_ALLOWED_SCOPES,
    FORBIDDEN_SCOPES,
    GATEWAY_SCOPES,
    GRANT_TYPE_CLIENT_CREDENTIALS,
    GRANT_TYPE_TOKEN_EXCHANGE,
    INSTANCE_SCOPED_PROVISION_SCOPES,
    ORG_ADMIN_SCOPES,
    PLATFORM_SCOPES,
    PROVISION_ALLOWED_SCOPES,
    SUBJECT_TOKEN_TYPE_JWT,
    AdminGrantRecord,
    AuthenticatedMgmtCaller,
    MgmtSessionCreate,
    MgmtSessionRecord,
    OperationRecord,
    OperationStatusResponse,
    OrganizationRecord,
    TokenExchangeResponse,
    VerifiedAdminSubjectToken,
)
from litellm.proxy.management_endpoints.askpepio.store import AskPepioStore


class TokenExchangeForm(BaseModel):
    """Parsed ``application/x-www-form-urlencoded`` body for ``POST /management/v1/askpepio/token``."""

    model_config = ConfigDict(frozen=True)

    grant_type: str
    client_id: str
    client_assertion_type: str
    client_assertion: str = Field(repr=False)
    subject_token_type: str | None = None
    subject_token: str | None = Field(default=None, repr=False)
    audience: str | None = None
    scope: str


class SessionRevokeForm(BaseModel):
    """Parsed ``application/x-www-form-urlencoded`` body for ``POST /management/v1/askpepio/sessions/revoke``."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    client_assertion_type: str
    client_assertion: str = Field(repr=False)


@dataclass(frozen=True, slots=True)
class OperationStartResult:
    """Result of registering or looking up an idempotent write operation."""

    record: OperationRecord
    is_replay: bool


def sha256_hex(value: str) -> str:
    """Return the lowercase SHA-256 hex digest of ``value``."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def caller_identity(caller: AuthenticatedMgmtCaller) -> str:
    """Return the canonical caller key used to scope ``AskPepio_Operation`` rows."""
    return f"{caller.client_id}:{caller.litellm_user_id}"


def compute_request_digest(payload: BaseModel | Mapping[str, object] | None) -> str:
    """Compute a deterministic SHA-256 digest over a canonical JSON request payload."""
    normalized: Final[object] = (
        payload.model_dump(mode="json")
        if isinstance(payload, BaseModel)
        else ({str(k): v for k, v in payload.items()} if payload is not None else {})
    )
    canonical: Final = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_hex(canonical)


def parse_bearer_token(authorization_header: str | None) -> str:
    """Extract the Bearer token from an ``Authorization`` header or raise 401."""
    if authorization_header is None or not authorization_header.strip():
        raise AskPepioAuthError(status_code=401, error="invalid_token", description="Missing Authorization header")
    parts: Final = authorization_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AskPepioAuthError(
            status_code=401, error="invalid_token", description="Invalid Bearer Authorization header"
        )
    return parts[1].strip()


def verify_master_key(authorization_header: str | None, *, expected_master_key: str | None) -> None:
    """Verify ``LITELLM_MASTER_KEY`` using constant-time comparison, failing closed when unset."""
    if expected_master_key is None or not expected_master_key.strip():
        raise AskPepioAuthError(
            status_code=401,
            error="invalid_token",
            description="Master key is not configured on proxy",
        )
    presented: Final = parse_bearer_token(authorization_header)
    if not secrets.compare_digest(presented.encode("utf-8"), expected_master_key.encode("utf-8")):
        raise AskPepioAuthError(status_code=401, error="invalid_token", description="Invalid master key")


def is_org_active_for_provision(org: OrganizationRecord) -> bool:
    """Return True when the organization is active and allows AskPepio auto-provisioning."""
    status: Final = org.metadata.get("askpepio_status", "active")
    provision_enabled: Final = org.metadata.get("askpepio_provision_enabled", True)
    return status == "active" and provision_enabled is True


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _parse_requested_scopes(raw_scope: str) -> tuple[str, ...]:
    tokens: Final = tuple(part for part in raw_scope.split() if part)
    if not tokens:
        raise AskPepioAuthError(status_code=400, error="invalid_scope", description="Requested scope must not be empty")
    unique: Final = tuple(dict.fromkeys(tokens))
    if any(scope in FORBIDDEN_SCOPES for scope in unique):
        raise AskPepioAuthError(status_code=400, error="invalid_scope", description="Forbidden scope requested")
    return unique


class AskPepioAuthService:
    """Coordinates AskPepio OAuth token exchange, session revocation, and bearer authentication."""

    def __init__(
        self,
        *,
        config: AskPepioConfig,
        verifier: AskPepioJwtVerifier,
        store: AskPepioStore,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config: Final = config
        self._verifier: Final = verifier
        self._store: Final = store
        self._clock: Final = clock

    def _now_utc(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc)

    async def exchange_token(self, form: TokenExchangeForm) -> TokenExchangeResponse:
        """Execute RFC 8693 token-exchange or RFC 7523 client_credentials token issuance."""
        if not self._config.enabled:
            raise AskPepioAuthError(
                status_code=503,
                error="service_unavailable",
                description="AskPepio token exchange is disabled",
            )
        if form.grant_type == GRANT_TYPE_TOKEN_EXCHANGE:
            return await self._handle_token_exchange(form)
        if form.grant_type == GRANT_TYPE_CLIENT_CREDENTIALS:
            return await self._handle_client_credentials(form)
        raise AskPepioAuthError(
            status_code=400,
            error="unsupported_grant_type",
            description="Unsupported grant_type",
        )

    async def _handle_token_exchange(self, form: TokenExchangeForm) -> TokenExchangeResponse:
        if form.client_id != self._config.console_client_id:
            raise AskPepioAuthError(status_code=401, error="invalid_client", description="Unknown console client_id")
        if form.client_assertion_type != CLIENT_ASSERTION_TYPE_JWT_BEARER:
            raise AskPepioAuthError(
                status_code=400, error="invalid_request", description="Unsupported client_assertion_type"
            )
        if form.subject_token_type != SUBJECT_TOKEN_TYPE_JWT or not form.subject_token:
            raise AskPepioAuthError(
                status_code=400, error="invalid_request", description="subject_token and subject_token_type required"
            )
        if form.audience != self._config.management_audience:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="Invalid target audience")

        client_assertion: Final = await self._verifier.verify_console_client_assertion(form.client_assertion)
        subject_token: Final = await self._verifier.verify_admin_subject_token(form.subject_token)
        if client_assertion.sub != form.client_id or subject_token.client_id != form.client_id:
            raise AskPepioAuthError(status_code=401, error="invalid_client", description="Client identity mismatch")

        requested_scopes: Final = _parse_requested_scopes(form.scope)
        self._validate_console_requested_scopes(requested_scopes=requested_scopes, subject_token=subject_token)

        if await self._store.is_sid_revoked(
            issuer=self._config.trusted_issuer,
            subject=subject_token.sub,
            sid=subject_token.sid,
        ):
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="session_revoked")

        grant: Final = await self._require_active_admin_grant(
            issuer=self._config.trusted_issuer,
            subject=subject_token.sub,
        )
        await self._authorize_console_scopes(
            grant=grant,
            requested_scopes=requested_scopes,
            subject_token=subject_token,
        )

        access_token: Final = secrets.token_urlsafe(48)
        now: Final = self._now_utc()
        expires_at: Final = now + timedelta(seconds=self._config.access_token_ttl_seconds)
        await self._store.create_mgmt_session(
            MgmtSessionCreate(
                token_hash=sha256_hex(access_token),
                jti=subject_token.jti,
                client_id=self._config.console_client_id,
                issuer=self._config.trusted_issuer,
                subject=subject_token.sub,
                litellm_user_id=grant.litellm_user_id,
                sid=subject_token.sid,
                org_id=subject_token.org_id,
                target_type=subject_token.target_type,
                target_org_id=subject_token.target_org_id,
                scopes=requested_scopes,
                expires_at=expires_at,
            )
        )
        if await self._store.is_sid_revoked(
            issuer=self._config.trusted_issuer,
            subject=subject_token.sub,
            sid=subject_token.sid,
        ):
            await self._store.revoke_sid(
                issuer=self._config.trusted_issuer,
                subject=subject_token.sub,
                sid=subject_token.sid,
                litellm_user_id=grant.litellm_user_id,
                client_id=self._config.console_client_id,
                now=self._now_utc(),
                marker_expires_at=expires_at,
            )
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="session_revoked")
        return TokenExchangeResponse(
            access_token=access_token,
            expires_in=self._config.access_token_ttl_seconds,
            scope=" ".join(requested_scopes),
        )

    def _validate_console_requested_scopes(
        self,
        *,
        requested_scopes: tuple[str, ...],
        subject_token: VerifiedAdminSubjectToken,
    ) -> None:
        if any(scope not in CONSOLE_ALLOWED_SCOPES for scope in requested_scopes):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_scope",
                description="Scope is not allowed for console token-exchange",
            )
        token_scopes: Final = frozenset(subject_token.scopes)
        if not frozenset(requested_scopes).issubset(token_scopes):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_scope",
                description="Requested scope exceeds subject_token scope",
            )

    async def _require_active_admin_grant(self, *, issuer: str, subject: str) -> AdminGrantRecord:
        grant: Final = await self._store.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
        if grant is None or grant.status != "active":
            raise AskPepioAuthError(status_code=403, error="forbidden", description="Active admin grant not found")
        if not grant.litellm_user_id.startswith("admin/") or grant.litellm_user_id == "root":
            raise AskPepioAuthError(status_code=403, error="forbidden", description="Invalid admin grant user mapping")
        return grant

    async def _authorize_console_scopes(
        self,
        *,
        grant: AdminGrantRecord,
        requested_scopes: tuple[str, ...],
        subject_token: VerifiedAdminSubjectToken,
    ) -> None:
        platform_requested: Final = tuple(scope for scope in requested_scopes if scope in PLATFORM_SCOPES)
        org_admin_requested: Final = tuple(scope for scope in requested_scopes if scope in ORG_ADMIN_SCOPES)
        if platform_requested:
            await self._authorize_platform_scopes(
                grant=grant,
                platform_requested=platform_requested,
                subject_token=subject_token,
            )
        if org_admin_requested:
            await self._authorize_org_admin_scopes(
                grant=grant,
                org_admin_requested=org_admin_requested,
                org_id=subject_token.org_id,
            )

    async def _authorize_platform_scopes(
        self,
        *,
        grant: AdminGrantRecord,
        platform_requested: tuple[str, ...],
        subject_token: VerifiedAdminSubjectToken,
    ) -> None:
        grant_scopes: Final = frozenset(grant.scopes)
        if not frozenset(platform_requested).issubset(grant_scopes):
            raise AskPepioAuthError(
                status_code=403,
                error="insufficient_scope",
                description="Admin grant lacks required platform scope",
            )
        if "org.create" in platform_requested:
            if subject_token.target_type != "platform" or not subject_token.target_org_id:
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_grant",
                    description="org.create requires target_type='platform' and target_org_id",
                )
            if len(platform_requested) > 1:
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_scope",
                    description="org.create cannot be combined with existing-org scopes in one exchange",
                )
            return
        if not subject_token.org_id:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="org_id is required")
        org: Final = await self._store.get_organization(organization_id=subject_token.org_id, include_budget=False)
        if org is None:
            raise AskPepioAuthError(
                status_code=404, error="organization_not_found", description="Organization not found"
            )

    async def _authorize_org_admin_scopes(
        self,
        *,
        grant: AdminGrantRecord,
        org_admin_requested: tuple[str, ...],
        org_id: str | None,
    ) -> None:
        if not org_id:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Org-admin scopes require org_id",
            )
        org: Final = await self._store.get_organization(organization_id=org_id, include_budget=False)
        if org is None:
            raise AskPepioAuthError(
                status_code=404, error="organization_not_found", description="Organization not found"
            )
        membership: Final = await self._store.get_organization_membership(
            user_id=grant.litellm_user_id,
            organization_id=org_id,
        )
        if membership is None or membership.user_role != "org_admin":
            raise AskPepioAuthError(
                status_code=403,
                error="forbidden",
                description="Caller lacks org_admin membership for organization",
            )
        if GATEWAY_SCOPES.intersection(org_admin_requested) - frozenset(grant.scopes):
            raise AskPepioAuthError(
                status_code=403, error="insufficient_scope", description="Explicit gateway grant required"
            )
        if (
            grant.role == "org_admin"
            and grant.scopes
            and not frozenset(org_admin_requested).issubset(frozenset(grant.scopes))
        ):
            raise AskPepioAuthError(
                status_code=403,
                error="insufficient_scope",
                description="Admin grant scopes disallow requested org-admin scope",
            )

    async def _handle_client_credentials(self, form: TokenExchangeForm) -> TokenExchangeResponse:
        if form.subject_token is not None or form.subject_token_type is not None:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description="client_credentials grant must not include subject_token",
            )
        if form.client_id != self._config.provision_client_id:
            raise AskPepioAuthError(status_code=401, error="invalid_client", description="Unknown provision client_id")
        if form.client_assertion_type != CLIENT_ASSERTION_TYPE_JWT_BEARER:
            raise AskPepioAuthError(
                status_code=400, error="invalid_request", description="Unsupported client_assertion_type"
            )

        assertion: Final = await self._verifier.verify_provision_client_assertion(form.client_assertion)
        requested_scopes: Final = _parse_requested_scopes(form.scope)
        if not frozenset(requested_scopes).issubset(PROVISION_ALLOWED_SCOPES):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_scope",
                description="Requested scope is not allowed for provision client",
            )
        if frozenset(requested_scopes) != frozenset(assertion.scopes):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_scope",
                description="Requested scope must match client_assertion scope",
            )
        if (frozenset(requested_scopes) & INSTANCE_SCOPED_PROVISION_SCOPES) and not assertion.instance_id:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="instance_id is required for instance-scoped provision scopes",
            )

        org: Final = await self._store.get_organization(organization_id=assertion.org_id, include_budget=False)
        if org is None:
            raise AskPepioAuthError(
                status_code=404, error="organization_not_found", description="Organization not found"
            )
        requires_active_org: Final = bool(
            frozenset(requested_scopes) & frozenset({"member.provision", "key.provision"})
        )
        if requires_active_org and not is_org_active_for_provision(org):
            raise AskPepioAuthError(
                status_code=403,
                error="organization_disabled",
                description="Organization is disabled or auto-provisioning is disabled",
            )

        access_token: Final = secrets.token_urlsafe(48)
        now: Final = self._now_utc()
        expires_at: Final = now + timedelta(seconds=self._config.access_token_ttl_seconds)
        await self._store.create_mgmt_session(
            MgmtSessionCreate(
                token_hash=sha256_hex(access_token),
                jti=assertion.jti,
                client_id=self._config.provision_client_id,
                issuer=self._config.provision_client_id,
                subject=assertion.member_id,
                litellm_user_id=assertion.member_id,
                sid=assertion.jti,
                org_id=assertion.org_id,
                member_id=assertion.member_id,
                instance_id=assertion.instance_id,
                scopes=requested_scopes,
                expires_at=expires_at,
            )
        )
        return TokenExchangeResponse(
            access_token=access_token,
            expires_in=self._config.access_token_ttl_seconds,
            scope=" ".join(requested_scopes),
        )

    async def revoke_session(self, form: SessionRevokeForm) -> None:
        """Idempotently revoke all management sessions for ``(issuer, admin_id, sid)``."""
        if not self._config.enabled:
            raise AskPepioAuthError(
                status_code=503,
                error="service_unavailable",
                description="AskPepio token exchange is disabled",
            )
        if form.client_id != self._config.console_client_id:
            raise AskPepioAuthError(status_code=401, error="invalid_client", description="Unknown console client_id")
        if form.client_assertion_type != CLIENT_ASSERTION_TYPE_JWT_BEARER:
            raise AskPepioAuthError(
                status_code=400, error="invalid_request", description="Unsupported client_assertion_type"
            )
        assertion: Final = await self._verifier.verify_revoke_client_assertion(form.client_assertion)
        now: Final = self._now_utc()
        marker_ttl: Final = (
            self._config.assertion_ttl_seconds + self._config.clock_skew_seconds + self._config.access_token_ttl_seconds
        )
        marker_expires_at: Final = now + timedelta(seconds=marker_ttl)
        grant: Final = await self._store.get_admin_grant_by_issuer_subject(
            issuer=self._config.trusted_issuer,
            subject=assertion.admin_id,
        )
        litellm_user_id: Final = grant.litellm_user_id if grant is not None else f"admin/{assertion.admin_id}"
        await self._store.revoke_sid(
            issuer=self._config.trusted_issuer,
            subject=assertion.admin_id,
            sid=assertion.sid,
            litellm_user_id=litellm_user_id,
            client_id=self._config.console_client_id,
            now=now,
            marker_expires_at=marker_expires_at,
        )

    async def authenticate_bearer(
        self,
        authorization_header: str | None,
        *,
        required_scopes: Collection[str],
        org_id: str | None = None,
        member_id: str | None = None,
        instance_id: str | None = None,
        require_active_org_for_provision: bool = False,
    ) -> AuthenticatedMgmtCaller:
        """Validate an opaque AskPepio Bearer token and live DB permissions/bindings."""
        token: Final = parse_bearer_token(authorization_header)
        session: Final = await self._store.get_mgmt_session_by_token_hash(token_hash=sha256_hex(token))
        if session is None or session.is_revocation_marker:
            raise AskPepioAuthError(status_code=401, error="invalid_token", description="Unknown management token")
        if session.revoked_at is not None:
            raise AskPepioAuthError(
                status_code=401, error="token_revoked", description="Management session was revoked"
            )
        if _as_utc(session.expires_at) <= self._now_utc():
            raise AskPepioAuthError(status_code=401, error="token_expired", description="Management token has expired")

        matched_scopes: Final = frozenset(session.scopes) & frozenset(required_scopes)
        if not matched_scopes:
            raise AskPepioAuthError(
                status_code=403,
                error="insufficient_scope",
                description="Token lacks required scope for this operation",
            )

        if session.client_id == self._config.console_client_id:
            await self._authorize_console_bearer(session=session, matched_scopes=matched_scopes, org_id=org_id)
        elif session.client_id == self._config.provision_client_id:
            await self._authorize_provision_bearer(
                session=session,
                org_id=org_id,
                member_id=member_id,
                instance_id=instance_id,
                require_active_org=require_active_org_for_provision,
            )
        else:
            raise AskPepioAuthError(status_code=401, error="invalid_token", description="Unsupported session client")

        return AuthenticatedMgmtCaller(
            token_hash=session.token_hash,
            client_id=session.client_id,
            issuer=session.issuer,
            subject=session.subject,
            litellm_user_id=session.litellm_user_id,
            sid=session.sid,
            org_id=session.org_id,
            target_type=session.target_type,
            target_org_id=session.target_org_id,
            member_id=session.member_id,
            instance_id=session.instance_id,
            scopes=session.scopes,
            expires_at=session.expires_at,
        )

    async def _authorize_console_bearer(
        self,
        *,
        session: MgmtSessionRecord,
        matched_scopes: frozenset[str],
        org_id: str | None,
    ) -> None:
        if await self._store.is_sid_revoked(issuer=session.issuer, subject=session.subject, sid=session.sid):
            raise AskPepioAuthError(
                status_code=401, error="token_revoked", description="Management session was revoked"
            )
        grant: Final = await self._require_active_admin_grant(issuer=session.issuer, subject=session.subject)
        effective_scopes: Final = _resolve_effective_console_scopes(
            session=session,
            matched_scopes=matched_scopes,
            org_id=org_id,
        )
        platform_matched: Final = effective_scopes & PLATFORM_SCOPES
        org_admin_matched: Final = effective_scopes & ORG_ADMIN_SCOPES

        if platform_matched and not platform_matched.issubset(frozenset(grant.scopes)):
            raise AskPepioAuthError(
                status_code=403,
                error="insufficient_scope",
                description="Admin grant no longer permits requested platform scope",
            )
        if org_admin_matched:
            effective_org_id: Final = org_id if org_id is not None else session.org_id
            if effective_org_id is None:
                raise AskPepioAuthError(status_code=403, error="forbidden", description="Missing organization binding")
            membership: Final = await self._store.get_organization_membership(
                user_id=grant.litellm_user_id,
                organization_id=effective_org_id,
            )
            if membership is None or membership.user_role != "org_admin":
                raise AskPepioAuthError(
                    status_code=403,
                    error="forbidden",
                    description="Caller lacks live org_admin membership for organization",
                )
            if (org_admin_matched & GATEWAY_SCOPES) - frozenset(grant.scopes):
                raise AskPepioAuthError(
                    status_code=403, error="insufficient_scope", description="Explicit gateway grant required"
                )
            if grant.role == "org_admin" and grant.scopes and not org_admin_matched.issubset(frozenset(grant.scopes)):
                raise AskPepioAuthError(
                    status_code=403,
                    error="insufficient_scope",
                    description="Admin grant no longer permits requested org-admin scope",
                )

    async def _authorize_provision_bearer(
        self,
        *,
        session: MgmtSessionRecord,
        org_id: str | None,
        member_id: str | None,
        instance_id: str | None,
        require_active_org: bool,
    ) -> None:
        if org_id is not None and session.org_id != org_id:
            raise AskPepioAuthError(status_code=403, error="forbidden", description="Token org_id binding mismatch")
        if member_id is not None and session.member_id != member_id:
            raise AskPepioAuthError(status_code=403, error="forbidden", description="Token member_id binding mismatch")
        if instance_id is not None and session.instance_id != instance_id:
            raise AskPepioAuthError(
                status_code=403, error="forbidden", description="Token instance_id binding mismatch"
            )
        if require_active_org and org_id is not None:
            org: Final = await self._store.get_organization(organization_id=org_id, include_budget=False)
            if org is None:
                raise AskPepioAuthError(
                    status_code=404, error="organization_not_found", description="Organization not found"
                )
            if not is_org_active_for_provision(org):
                raise AskPepioAuthError(
                    status_code=403,
                    error="organization_disabled",
                    description="Organization is disabled or auto-provisioning is disabled",
                )


def _resolve_effective_console_scopes(
    *,
    session: MgmtSessionRecord,
    matched_scopes: frozenset[str],
    org_id: str | None,
) -> frozenset[str]:
    if org_id is None:
        return matched_scopes
    if session.target_type == "platform":
        if "org.create" not in matched_scopes or session.target_org_id != org_id:
            raise AskPepioAuthError(
                status_code=403,
                error="forbidden",
                description="Token platform target_org_id binding mismatch",
            )
        return frozenset({"org.create"})
    if session.org_id != org_id:
        raise AskPepioAuthError(status_code=403, error="forbidden", description="Token org_id binding mismatch")
    non_create: Final = matched_scopes - {"org.create"}
    if not non_create:
        raise AskPepioAuthError(
            status_code=403,
            error="insufficient_scope",
            description="org.create requires a platform target binding",
        )
    return non_create


class OperationCoordinator:
    """Manages ``Idempotency-Key`` deduplication and operation status lookups."""

    def __init__(self, store: AskPepioStore) -> None:
        self._store: Final = store

    async def begin_operation(
        self,
        *,
        caller: AuthenticatedMgmtCaller,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> OperationStartResult:
        """Reserve an idempotent write operation or return a completed replay."""
        if not operation_id.strip():
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description="Idempotency-Key header must not be empty",
            )
        record, created = await self._store.create_pending_operation(
            caller=caller_identity(caller),
            org_id=org_id,
            action=action,
            operation_id=operation_id,
            request_digest=request_digest,
        )
        if created:
            return OperationStartResult(record=record, is_replay=False)
        if record.request_digest != request_digest:
            raise AskPepioAuthError(
                status_code=409,
                error="idempotency_conflict",
                description="Idempotency-Key was reused with a different request payload",
            )
        if record.status == "pending":
            raise AskPepioAuthError(
                status_code=409,
                error="operation_in_progress",
                description="Operation with this Idempotency-Key is still pending",
            )
        return OperationStartResult(record=record, is_replay=True)

    async def complete_success(
        self,
        *,
        operation_pk: str,
        http_status: int,
        response_summary: Mapping[str, object],
    ) -> OperationRecord:
        """Mark an operation succeeded with its replayable response summary."""
        return await self._store.complete_operation(
            operation_pk=operation_pk,
            status="succeeded",
            http_status=http_status,
            response_summary=response_summary,
        )

    async def complete_failure(
        self,
        *,
        operation_pk: str,
        http_status: int,
        error_code: str,
        error_message: str,
        response_summary: Mapping[str, object] | None = None,
    ) -> OperationRecord:
        """Mark an operation failed with its replayable error status and summary."""
        return await self._store.complete_operation(
            operation_pk=operation_pk,
            status="failed",
            http_status=http_status,
            response_summary=response_summary,
            error_code=error_code,
            error_message=error_message,
        )

    async def get_operation_status(
        self,
        *,
        operation_id: str,
        caller: AuthenticatedMgmtCaller,
    ) -> OperationStatusResponse:
        """Fetch an operation status row scoped strictly to the calling identity (and org if org-scoped)."""
        scoped_org_id: Final = caller.org_id if caller.org_id is not None else caller.target_org_id
        record: Final = await self._store.find_operation_by_id_for_caller(
            operation_id=operation_id,
            caller=caller_identity(caller),
            org_id=scoped_org_id,
        )
        if record is None:
            raise AskPepioAuthError(status_code=404, error="operation_not_found", description="Operation not found")
        return OperationStatusResponse(
            operation_id=record.operation_id,
            action=record.action,
            org_id=record.org_id,
            status=record.status,
            http_status=record.http_status,
            result=record.response_summary,
            error_code=record.error_code,
        )
