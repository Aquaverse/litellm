"""AskPepio enterprise control-plane business logic service."""

from __future__ import annotations

import base64
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Final, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    compute_request_digest,
    sha256_hex,
    verify_master_key,
)
from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError
from litellm.proxy.management_endpoints.askpepio.key_projection import (
    ModelCatalogProvider,
    build_model_configurations,
    project_open_sol_key,
)
from litellm.proxy.management_endpoints.askpepio.models import (
    CONSOLE_ALLOWED_SCOPES,
    FORBIDDEN_SCOPES,
    ORG_ADMIN_SCOPES,
    PROVISION_ALLOWED_SCOPES,
    AuthenticatedMgmtCaller,
    InstanceKeyBindingCreateInput,
    InstanceKeyBindingRecord,
    InstanceKeyBindingUpdateInput,
    InstanceKeyInspectResponse,
    InstanceKeyProvisionRequest,
    InstanceKeyResponse,
    InstanceKeyStatusPatchRequest,
    InstanceKeyStatusPatchResponse,
    MemberProvisionRequest,
    MemberProvisionResponse,
    MemberQuotaSyncInput,
    MemberStatusPatchRequest,
    MemberStatusPatchResponse,
    OperationStatusResponse,
    OrgAdminPutRequest,
    OrgAdminPutResponse,
    OrganizationCreateInput,
    OrganizationPutRequest,
    OrganizationPutResponse,
    OrganizationRecord,
    OrganizationStatus,
    OrganizationUpdateInput,
    PlatformAdminPutRequest,
    PlatformAdminPutResponse,
    TeamPutRequest,
    TeamPutResponse,
    TeamRecord,
    TeamUpsertInput,
    UsageAlignment,
    UsageBucketLiteral,
    UsageCoverageLiteral,
    UsageCursorPayload,
    UsageGroupByLiteral,
    UsageResponse,
    UsageRow,
    UsageStoreQuery,
    UsageStoreResult,
    UsageTotals,
    UserRecord,
    UserUpsertInput,
    VerificationTokenCreateInput,
    VerificationTokenRecord,
    VerificationTokenUpdateInput,
)
from litellm.proxy.management_endpoints.askpepio.store import (
    AskPepioConflictError,
    AskPepioStore,
    KeyCacheEvictor,
)

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)

_ORG_STATUS_ADAPTER: Final[TypeAdapter[OrganizationStatus]] = TypeAdapter(OrganizationStatus)
_INT_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(int)

MAX_USAGE_WINDOW_SECONDS: Final = 30 * 86400
DEFAULT_USAGE_LIMIT: Final = 100
MAX_USAGE_LIMIT: Final = 500


def _validate_admin_id(admin_id: str) -> str:
    if not admin_id or not admin_id.strip():
        raise AskPepioAuthError(status_code=400, error="invalid_request", description="admin_id must not be empty")
    if admin_id.startswith("admin/") or "/" in admin_id:
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_request",
            description="admin_id must not contain '/' or start with 'admin/'",
        )
    return admin_id


def _require_idempotency_headers(idempotency_key: str | None, x_request_id: str | None) -> tuple[str, str]:
    if idempotency_key is None or not idempotency_key.strip():
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_request",
            description="Missing required Idempotency-Key header",
        )
    if x_request_id is None or not x_request_id.strip():
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_request",
            description="Missing required X-Request-ID header",
        )
    return idempotency_key.strip(), x_request_id.strip()


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _encode_usage_cursor(result: UsageStoreResult, as_of: datetime, query_digest: str) -> str:
    last: Final = result.rows[-1]
    payload: Final = UsageCursorPayload(
        as_of=as_of,
        query_digest=query_digest,
        bucket_start=last.bucket_start,
        member_id=last.member_id,
        instance_id=last.instance_id,
        report_calls=result.report_calls,
        report_tokens=result.report_tokens,
    )
    return base64.urlsafe_b64encode(payload.model_dump_json().encode()).rstrip(b"=").decode("ascii")


def _decode_usage_cursor(cursor: str, query_digest: str) -> UsageCursorPayload:
    try:
        padded: Final = cursor + ("=" * (-len(cursor) % 4))
        raw: Final = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
        parsed: Final = UsageCursorPayload.model_validate_json(raw)
    except (ValueError, UnicodeError, ValidationError) as exc:
        raise AskPepioAuthError(status_code=400, error="invalid_cursor", description="Malformed usage cursor") from exc
    if parsed.query_digest != query_digest:
        raise AskPepioAuthError(status_code=400, error="invalid_cursor", description="Usage query changed")
    return parsed


def _make_key_alias(org_id: str, member_id: str, instance_id: str, binding_version: int) -> str:
    return f"askpepio/{org_id[:8]}/{member_id[:8]}/{instance_id[:8]}/v{binding_version}"


def _is_same_binding_record(
    binding: InstanceKeyBindingRecord,
    *,
    org_id: str,
    member_id: str,
    instance_id: str,
) -> bool:
    return binding.org_id == org_id and binding.member_id == member_id and binding.instance_id == instance_id


def _master_caller(now: datetime) -> AuthenticatedMgmtCaller:
    return AuthenticatedMgmtCaller(
        token_hash="root-master-key",
        client_id="root",
        issuer="master_key",
        subject="master_key",
        litellm_user_id="root",
        sid="master_key",
        scopes=(),
        expires_at=now,
    )


async def _verify_legacy_member(
    store: AskPepioStore, org_id: str, user: UserRecord | None, body: MemberProvisionRequest, key_id: str
) -> None:
    conflict: Final = AskPepioAuthError(
        status_code=409,
        error="legacy_key_conflict",
        description="Cannot verify a standalone shared key for this member",
    )
    if user is None or user.user_role not in (None, "internal_user"):
        raise conflict
    if body.team_id is not None or body.models is not None:
        raise conflict
    if user.metadata.get("askpepio_member_status") == "disabled" or user.metadata.get("askpepio_risk_blocked") is True:
        raise AskPepioAuthError(status_code=403, error="member_disabled", description="Member disabled")
    membership: Final = await store.get_organization_membership(user_id=user.user_id, organization_id=org_id)
    if membership is not None and membership.user_role not in (None, "internal_user"):
        raise conflict
    legacy: Final = await store.get_verification_token_by_hash(token=key_id)
    if legacy is None or legacy.user_id != user.user_id or legacy.organization_id not in (None, org_id):
        raise conflict
    if legacy.team_id is not None or legacy.metadata.get("askpepio_instance_id") is not None:
        raise conflict
    if await store.get_instance_binding_by_key_id(key_id=key_id) is not None:
        raise conflict


class AskPepioService:
    """Implements all AskPepio control-plane resource, projection, revocation, and usage operations."""

    def __init__(
        self,
        *,
        config: AskPepioConfig,
        store: AskPepioStore,
        auth_service: AskPepioAuthService,
        coordinator: OperationCoordinator,
        catalog: ModelCatalogProvider,
        cache_evictor: KeyCacheEvictor,
        expected_master_key: str | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config: Final = config
        self._store: Final = store
        self._auth_service: Final = auth_service
        self._coordinator: Final = coordinator
        self._catalog: Final = catalog
        self._cache_evictor: Final = cache_evictor
        self._expected_master_key: Final = expected_master_key
        self._clock: Final = clock

    def _now_utc(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc)

    async def _run_idempotent_write(
        self,
        *,
        caller: AuthenticatedMgmtCaller,
        org_id: str,
        action: str,
        idempotency_key: str | None,
        x_request_id: str | None,
        payload: BaseModel | Mapping[str, object],
        response_model: type[ResponseModelT],
        work: Callable[[], Awaitable[ResponseModelT]],
    ) -> ResponseModelT:
        op_id, _req_id = _require_idempotency_headers(idempotency_key, x_request_id)
        digest: Final = compute_request_digest(payload)
        start: Final = await self._coordinator.begin_operation(
            caller=caller,
            org_id=org_id,
            action=action,
            operation_id=op_id,
            request_digest=digest,
        )
        if start.is_replay:
            if start.record.status == "failed":
                raise AskPepioAuthError(
                    status_code=start.record.http_status or 400,
                    error=start.record.error_code or "operation_failed",
                    description=start.record.error_message or "Operation failed",
                )
            return response_model.model_validate(start.record.response_summary or {})
        try:
            result: Final = await work()
        except AskPepioAuthError as exc:
            await self._coordinator.complete_failure(
                operation_pk=start.record.id,
                http_status=exc.status_code,
                error_code=exc.error,
                error_message=exc.description,
                response_summary={"error": exc.error, "message": exc.description},
            )
            raise
        except Exception as exc:  # noqa: BLE001  # ensure pending operation never stays stuck on unexpected failure
            await self._coordinator.complete_failure(
                operation_pk=start.record.id,
                http_status=500,
                error_code="internal_error",
                error_message=str(exc),
                response_summary={"error": "internal_error", "message": "Internal server error"},
            )
            raise
        await self._coordinator.complete_success(
            operation_pk=start.record.id,
            http_status=200,
            response_summary=result.model_dump(mode="json"),
        )
        return result

    async def get_operation_status(
        self,
        *,
        authorization_header: str | None,
        operation_id: str,
    ) -> OperationStatusResponse:
        """Look up an idempotent operation status scoped to the authenticated caller."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=CONSOLE_ALLOWED_SCOPES | PROVISION_ALLOWED_SCOPES,
        )
        return await self._coordinator.get_operation_status(operation_id=operation_id, caller=caller)

    async def put_platform_admin(
        self,
        *,
        authorization_header: str | None,
        admin_id: str,
        body: PlatformAdminPutRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> PlatformAdminPutResponse:
        """Master-Key-only bootstrap/update of a platform admin grant."""
        verify_master_key(authorization_header, expected_master_key=self._expected_master_key)
        safe_admin_id: Final = _validate_admin_id(admin_id)
        now: Final = self._now_utc()

        async def _execute() -> PlatformAdminPutResponse:
            scopes: Final = tuple(dict.fromkeys(body.scopes))
            if any(s in FORBIDDEN_SCOPES or s not in CONSOLE_ALLOWED_SCOPES for s in scopes):
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_scope",
                    description="Platform admin scopes contain disallowed or unknown scope",
                )
            issuer: Final = (
                body.issuer.strip() if body.issuer is not None and body.issuer.strip() else self._config.trusted_issuer
            )
            if not issuer:
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_request",
                    description="issuer is required when ASKPEPIO_TRUSTED_ISSUER is unset",
                )
            litellm_user_id: Final = f"admin/{safe_admin_id}"
            existing_grant: Final = await self._store.get_admin_grant_by_issuer_subject(
                issuer=issuer,
                subject=safe_admin_id,
            )
            await self._store.upsert_user(UserUpsertInput(user_id=litellm_user_id, user_role="internal_user"))
            grant: Final = await self._store.upsert_platform_admin_grant(
                issuer=issuer,
                subject=safe_admin_id,
                litellm_user_id=litellm_user_id,
                scopes=scopes,
                status=body.status,
            )
            narrowed: Final = existing_grant is not None and not frozenset(existing_grant.scopes).issubset(
                frozenset(scopes)
            )
            if body.status == "disabled" or narrowed:
                await self._store.revoke_sessions_for_user(litellm_user_id=litellm_user_id, now=now)
            return PlatformAdminPutResponse(
                admin_id=safe_admin_id,
                litellm_user_id=grant.litellm_user_id,
                scopes=grant.scopes,
                status=grant.status,
            )

        return await self._run_idempotent_write(
            caller=_master_caller(now),
            org_id="",
            action=f"platform_admin.put:{safe_admin_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=PlatformAdminPutResponse,
            work=_execute,
        )

    async def put_organization(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        body: OrganizationPutRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> OrganizationPutResponse:
        """Create (``org.create``) or update (``org.update``) an organization and its budget."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("org.create", "org.update"),
            org_id=org_id,
        )
        is_create: Final = caller.target_type == "platform"

        async def _execute() -> OrganizationPutResponse:
            existing: Final = await self._store.get_organization(organization_id=org_id, include_budget=True)
            if is_create:
                if existing is not None:
                    raise AskPepioAuthError(
                        status_code=409,
                        error="organization_already_exists",
                        description="org.create cannot overwrite an existing organization",
                    )
                status: Final[OrganizationStatus] = body.status or "active"
                provision_enabled: Final = True if body.auto_provision_enabled is None else body.auto_provision_enabled
                try:
                    created: Final = await self._store.create_organization_with_budget(
                        OrganizationCreateInput(
                            organization_id=org_id,
                            organization_alias=body.organization_alias,
                            models=body.models or (),
                            max_budget=body.max_budget,
                            tpm_limit=body.tpm_limit,
                            rpm_limit=body.rpm_limit,
                            metadata={
                                "askpepio_status": status,
                                "askpepio_provision_enabled": provision_enabled,
                                "askpepio_version": 1,
                            },
                            actor=caller.litellm_user_id,
                        )
                    )
                except AskPepioConflictError as exc:
                    raise AskPepioAuthError(
                        status_code=409,
                        error="organization_already_exists",
                        description="org.create cannot overwrite an existing organization",
                    ) from exc
                return _org_response(created, version=1, status=status)

            if existing is None:
                raise AskPepioAuthError(
                    status_code=404,
                    error="organization_not_found",
                    description="Organization not found",
                )
            prev_version: Final = existing.metadata.get("askpepio_version", 0)
            next_version: Final = (
                _INT_ADAPTER.validate_python(prev_version) if isinstance(prev_version, int) else 0
            ) + 1
            prev_status: Final = _ORG_STATUS_ADAPTER.validate_python(existing.metadata.get("askpepio_status", "active"))
            next_status: Final = body.status or prev_status
            prev_provision: Final = existing.metadata.get("askpepio_provision_enabled", True)
            next_provision: Final = (
                bool(prev_provision) if body.auto_provision_enabled is None else body.auto_provision_enabled
            )
            merged_meta: Final = {
                **existing.metadata,
                "askpepio_status": next_status,
                "askpepio_provision_enabled": next_provision,
                "askpepio_version": next_version,
            }
            updated: Final = await self._store.update_organization_with_budget(
                OrganizationUpdateInput(
                    organization_id=org_id,
                    organization_alias=body.organization_alias,
                    budget_id=existing.budget_id,
                    models=body.models,
                    max_budget=body.max_budget,
                    tpm_limit=body.tpm_limit,
                    rpm_limit=body.rpm_limit,
                    metadata=merged_meta,
                    actor=caller.litellm_user_id,
                )
            )
            return _org_response(updated, version=next_version, status=next_status)

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action="organization.put",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=OrganizationPutResponse,
            work=_execute,
        )

    async def put_team(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        team_id: str,
        body: TeamPutRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> TeamPutResponse:
        """Create or update a team scoped to ``org_id``."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("team.manage",),
            org_id=org_id,
        )

        async def _execute() -> TeamPutResponse:
            org: Final = await self._store.get_organization(organization_id=org_id, include_budget=False)
            if org is None:
                raise AskPepioAuthError(
                    status_code=404, error="organization_not_found", description="Organization not found"
                )
            try:
                team: Final = await self._store.upsert_team(
                    TeamUpsertInput(
                        team_id=team_id,
                        team_alias=body.team_alias,
                        organization_id=org_id,
                        models=body.models,
                        max_budget=body.max_budget,
                        tpm_limit=body.tpm_limit,
                        rpm_limit=body.rpm_limit,
                    )
                )
            except AskPepioConflictError as exc:
                raise AskPepioAuthError(status_code=409, error="team_org_mismatch", description=str(exc)) from exc
            return TeamPutResponse(
                organization_id=org_id,
                team_id=team.team_id,
                team_alias=team.team_alias or body.team_alias,
                models=team.models,
            )

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"team.put:{team_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=TeamPutResponse,
            work=_execute,
        )

    async def put_org_admin(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        admin_id: str,
        body: OrgAdminPutRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> OrgAdminPutResponse:
        """Assign or revoke an organization admin membership non-destructively."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("org_admin.assign",),
            org_id=org_id,
        )
        safe_admin_id: Final = _validate_admin_id(admin_id)

        async def _execute() -> OrgAdminPutResponse:
            if body.scopes is not None and any(s not in ORG_ADMIN_SCOPES for s in body.scopes):
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_scope",
                    description="Org admin scopes must be a subset of org-admin scopes",
                )
            org: Final = await self._store.get_organization(organization_id=org_id, include_budget=False)
            if org is None:
                raise AskPepioAuthError(
                    status_code=404, error="organization_not_found", description="Organization not found"
                )
            litellm_user_id: Final = f"admin/{safe_admin_id}"
            await self._store.upsert_user(UserUpsertInput(user_id=litellm_user_id, user_role="internal_user"))
            await self._store.ensure_org_admin_grant(
                issuer=self._config.trusted_issuer,
                subject=safe_admin_id,
                litellm_user_id=litellm_user_id,
                scopes=body.scopes,
            )
            if body.action == "assign":
                await self._store.upsert_organization_membership(
                    user_id=litellm_user_id,
                    organization_id=org_id,
                    user_role="org_admin",
                )
                return OrgAdminPutResponse(
                    organization_id=org_id,
                    admin_id=safe_admin_id,
                    litellm_user_id=litellm_user_id,
                    user_role="org_admin",
                    active=True,
                )
            await self._store.delete_organization_membership(user_id=litellm_user_id, organization_id=org_id)
            await self._store.revoke_sessions_for_user_org(
                litellm_user_id=litellm_user_id,
                org_id=org_id,
                now=self._now_utc(),
            )
            return OrgAdminPutResponse(
                organization_id=org_id,
                admin_id=safe_admin_id,
                litellm_user_id=litellm_user_id,
                user_role="org_admin",
                active=False,
            )

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"org_admin.put:{safe_admin_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=OrgAdminPutResponse,
            work=_execute,
        )

    async def put_member(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        member_id: str,
        body: MemberProvisionRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> MemberProvisionResponse:
        """Provision by member ID, filling an absent email from the verified account."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("member.provision",),
            org_id=org_id,
            member_id=member_id,
            require_active_org_for_provision=True,
        )

        async def _execute() -> MemberProvisionResponse:
            async with self._store.member_key_transaction(member_id) as store:
                return await _provision(store)

        async def _provision(store: AskPepioStore) -> MemberProvisionResponse:
            existing_user: Final = await store.get_user(user_id=member_id)
            if existing_user is not None and existing_user.organization_id not in (org_id, None):
                raise AskPepioAuthError(
                    status_code=409,
                    error="member_org_conflict",
                    description="Member belongs to a different organization",
                )
            if body.email_only:
                if not body.user_email or any(v is not None for v in (body.legacy_key_id, body.team_id, body.models)):
                    raise AskPepioAuthError(status_code=400, error="invalid_request", description="Expected email only")
                if (
                    existing_user is None
                    or existing_user.organization_id != org_id
                    or existing_user.user_role != "internal_user"
                ):
                    raise AskPepioAuthError(
                        status_code=409, error="member_conflict", description="Expected an existing internal member"
                    )
                if not existing_user.user_email:
                    await store.upsert_user(UserUpsertInput(user_id=member_id, user_email=body.user_email))
                return MemberProvisionResponse(
                    organization_id=org_id, user_id=member_id, role="internal_user", team_id=existing_user.team_id
                )
            if body.legacy_key_id is not None:
                await _verify_legacy_member(store, org_id, existing_user, body, body.legacy_key_id)
            if body.team_id is not None:
                team: Final = await store.get_team(team_id=body.team_id)
                if team is None:
                    raise AskPepioAuthError(status_code=404, error="team_not_found", description="Team not found")
                if team.organization_id != org_id:
                    raise AskPepioAuthError(
                        status_code=409,
                        error="team_org_mismatch",
                        description="Team does not belong to target organization",
                    )
            await store.upsert_user(
                UserUpsertInput(
                    user_id=member_id,
                    user_email=None if existing_user and existing_user.user_email else body.user_email,
                    organization_id=org_id,
                    team_id=body.team_id,
                    user_role="internal_user",
                    models=body.models,
                )
            )
            await store.upsert_organization_membership(
                user_id=member_id,
                organization_id=org_id,
                user_role="internal_user",
            )
            if body.team_id is not None:
                await store.upsert_team_membership(user_id=member_id, team_id=body.team_id)
            return MemberProvisionResponse(
                organization_id=org_id,
                user_id=member_id,
                role="internal_user",
                legacy_key_verified=body.legacy_key_id is not None,
                team_id=body.team_id,
            )

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"member.provision:{member_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload={
                "team_id": body.team_id,
                "models": body.models,
                **({"legacy_key_id": body.legacy_key_id} if body.legacy_key_id else {}),
                **({"user_email": body.user_email} if body.user_email else {}),
                **({"email_only": True} if body.email_only else {}),
            },
            response_model=MemberProvisionResponse,
            work=_execute,
        )

    async def put_instance_key(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        member_id: str,
        instance_id: str,
        body: InstanceKeyProvisionRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> InstanceKeyResponse:
        """Provision or rotate a per-instance Virtual Key using safe ``open-sol`` projection."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("key.provision",),
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
            require_active_org_for_provision=True,
        )
        digest_payload: Final[Mapping[str, object]] = {
            "key_id": body.key_id,
            "template_ref": body.template_ref,
            "team_id": body.team_id,
        }

        async def _execute() -> InstanceKeyResponse:
            if not body.key.startswith("sk-") or sha256_hex(body.key) != body.key_id:
                raise AskPepioAuthError(
                    status_code=400,
                    error="invalid_key_digest",
                    description="Key must start with 'sk-' and match sha256(key) == key_id",
                )
            async with self._store.member_key_transaction(member_id) as store:
                result, revoked = await _provision(store)
            if revoked:
                await self._cache_evictor.evict_keys(revoked)
            if revoked is not None:
                await self._cache_evictor.evict_member_quota(user_id=member_id, team_id=body.team_id)
            return result

        async def _provision(store: AskPepioStore) -> tuple[InstanceKeyResponse, tuple[str, ...] | None]:
            org: Final = await store.get_organization(organization_id=org_id, include_budget=True)
            if org is None:
                raise AskPepioAuthError(
                    status_code=404, error="organization_not_found", description="Organization not found"
                )
            member: Final = await store.get_user(user_id=member_id)
            if member is None:
                raise AskPepioAuthError(status_code=404, error="member_not_found", description="Member not found")
            if member.organization_id != org_id:
                raise AskPepioAuthError(
                    status_code=409,
                    error="member_org_conflict",
                    description="Member belongs to a different organization",
                )
            if (
                member.metadata.get("askpepio_member_status") == "disabled"
                or member.metadata.get("askpepio_risk_blocked") is True
            ):
                raise AskPepioAuthError(
                    status_code=403,
                    error="member_disabled",
                    description="Disabled member cannot provision or rotate instance keys",
                )
            team: Final = await self._resolve_optional_team(store=store, org_id=org_id, team_id=body.team_id)

            existing_binding: Final = await store.get_instance_binding_by_key_id(key_id=body.key_id)
            existing_key: Final = await store.get_verification_token_by_hash(token=body.key_id)
            if existing_binding is not None:
                existing_response: Final = _handle_existing_instance_binding(
                    existing_binding=existing_binding,
                    existing_key=existing_key,
                    org_id=org_id,
                    member_id=member_id,
                    instance_id=instance_id,
                    catalog=self._catalog,
                )
                return existing_response, None
            if existing_key is not None:
                raise AskPepioAuthError(
                    status_code=409,
                    error="key_id_conflict",
                    description="Existing or legacy key_id cannot be bound via instance provisioning",
                )

            prior_bindings: Final = await store.list_instance_bindings(
                org_id=org_id,
                member_id=member_id,
                instance_id=instance_id,
            )
            next_version: Final = (prior_bindings[0].binding_version + 1) if prior_bindings else 1

            projected: Final = await project_open_sol_key(
                template_ref=body.template_ref,
                config=self._config,
                store=store,
                catalog=self._catalog,
                org=org,
                user=member,
                team=team,
            )

            await store.sync_member_shared_quota(
                MemberQuotaSyncInput(
                    user_id=member_id,
                    team_id=body.team_id,
                    max_budget=projected.max_budget,
                    budget_duration=projected.budget_duration,
                    tpm_limit=projected.tpm_limit,
                    rpm_limit=projected.rpm_limit,
                    max_parallel_requests=projected.max_parallel_requests,
                    model_max_budget=projected.model_max_budget,
                    budget_limits=projected.budget_limits,
                    allowed_cache_controls=projected.allowed_cache_controls,
                    actor=caller.litellm_user_id,
                )
            )

            prior_ids: Final = await _revoke_rotated_keys(
                store,
                org_id=org_id,
                member_id=member_id,
                instance_id=instance_id,
                prior_bindings=prior_bindings,
                actor=caller.litellm_user_id,
            )

            metadata: Final[dict[str, object]] = {  # mutable-ok: local construction before frozen DTO
                "askpepio_instance_id": instance_id,
                "askpepio_org_id": org_id,
                "askpepio_member_id": member_id,
                "askpepio_template_ref": body.template_ref,
                "askpepio_binding_version": next_version,
                "askpepio_key_status": "active",
            }
            if projected.model_rpm_limit is not None:
                metadata["model_rpm_limit"] = projected.model_rpm_limit
            if projected.model_tpm_limit is not None:
                metadata["model_tpm_limit"] = projected.model_tpm_limit

            try:
                await store.create_verification_token(
                    VerificationTokenCreateInput(
                        token=body.key_id,
                        key_alias=_make_key_alias(org_id, member_id, instance_id, next_version),
                        user_id=member_id,
                        organization_id=org_id,
                        team_id=body.team_id,
                        models=projected.models,
                        max_budget=None,
                        budget_duration=None,
                        tpm_limit=None,
                        rpm_limit=None,
                        tpd_limit=projected.tpd_limit,
                        max_parallel_requests=projected.max_parallel_requests,
                        model_max_budget={},
                        allowed_cache_controls=projected.allowed_cache_controls,
                        budget_limits=None,
                        metadata=metadata,
                        created_by=caller.litellm_user_id,
                    )
                )
                await store.create_instance_binding(
                    InstanceKeyBindingCreateInput(
                        org_id=org_id,
                        member_id=member_id,
                        instance_id=instance_id,
                        key_id=body.key_id,
                        binding_version=next_version,
                        is_current=True,
                        status="active",
                        team_id=body.team_id,
                    )
                )
            except AskPepioConflictError as exc:
                raise AskPepioAuthError(status_code=409, error="key_id_conflict", description=str(exc)) from exc

            response: Final = InstanceKeyResponse(
                organization_id=org_id,
                user_id=member_id,
                instance_id=instance_id,
                team_id=body.team_id,
                key_id=body.key_id,
                binding_version=next_version,
                status="active",
                active=True,
                models=projected.models,
                model_configurations=projected.model_configurations,
            )
            return response, prior_ids

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"key.provision:{member_id}:{instance_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=digest_payload,
            response_model=InstanceKeyResponse,
            work=_execute,
        )

    async def get_instance_key(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        member_id: str,
        instance_id: str,
    ) -> InstanceKeyInspectResponse:
        """Inspect current instance key binding and effective model configuration without returning secrets."""
        _caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("key.inspect", "instance.manage", "member.manage"),
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
        )
        binding: Final = await self._store.get_current_instance_binding(
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
        )
        if binding is None:
            raise AskPepioAuthError(
                status_code=404,
                error="instance_key_not_found",
                description="No key binding found for instance",
            )
        token: Final = await self._store.get_verification_token_by_hash(token=binding.key_id)
        if token is None:
            return InstanceKeyInspectResponse(
                organization_id=org_id,
                user_id=member_id,
                instance_id=instance_id,
                team_id=binding.team_id,
                key_id=binding.key_id,
                binding_version=binding.binding_version,
                status="revoked",
                block_reason=binding.block_reason or "deleted",
                active=False,
                blocked=True,
                models=(),
                model_configurations={},
            )
        is_blocked: Final = (token.blocked is True) or (binding.status != "active")
        member: Final = await self._store.get_user(user_id=member_id)
        return InstanceKeyInspectResponse(
            organization_id=org_id,
            user_id=member_id,
            instance_id=instance_id,
            team_id=token.team_id,
            key_id=binding.key_id,
            binding_version=binding.binding_version,
            status=binding.status,
            block_reason=binding.block_reason,
            active=not is_blocked,
            blocked=is_blocked,
            member_email_missing=(
                member is not None
                and member.organization_id == org_id
                and member.user_role == "internal_user"
                and not member.user_email
            ),
            models=token.models,
            model_configurations=build_model_configurations(
                token.models,
                catalog=self._catalog,
                team_id=token.team_id,
            ),
        )

    async def patch_instance_key_status(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        member_id: str,
        instance_id: str,
        body: InstanceKeyStatusPatchRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> InstanceKeyStatusPatchResponse:
        """Pause (user logout), resume, or permanently revoke an instance Virtual Key with stale-job fencing."""
        if body.operation_id is not None and (idempotency_key is None or body.operation_id != idempotency_key.strip()):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description="operation_id must match Idempotency-Key when both are provided",
            )
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("instance.manage", "member.manage", "key.status"),
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
            require_active_org_for_provision=(body.status == "active"),
        )
        if caller.client_id == self._config.provision_client_id and body.status == "revoked":
            raise AskPepioAuthError(
                status_code=403,
                error="insufficient_scope",
                description="Permanent revocation requires admin instance.manage or member.manage scope",
            )

        async def _execute() -> InstanceKeyStatusPatchResponse:
            binding: Final = await self._store.get_current_instance_binding(
                org_id=org_id,
                member_id=member_id,
                instance_id=instance_id,
            )
            if binding is None:
                raise AskPepioAuthError(
                    status_code=404,
                    error="instance_key_not_found",
                    description="No current key binding found for organization, member, and instance",
                )
            if binding.key_id != body.key_id or binding.binding_version != body.binding_version:
                raise AskPepioAuthError(
                    status_code=409,
                    error="stale_binding_conflict",
                    description="key_id or binding_version does not match the current instance key binding",
                )
            token: Final = await self._store.get_verification_token_by_hash(token=binding.key_id)
            member: Final = await self._store.get_user(user_id=member_id)

            if body.status == "paused":
                return await self._pause_instance_key(
                    binding=binding,
                    token=token,
                    reason=body.reason,
                    actor=caller.litellm_user_id,
                )
            if body.status == "active":
                return await self._resume_instance_key(
                    org_id=org_id,
                    binding=binding,
                    token=token,
                    member=member,
                    actor=caller.litellm_user_id,
                )
            return await self._permanently_revoke_instance_key(
                binding=binding,
                token=token,
                reason=body.reason,
                actor=caller.litellm_user_id,
            )

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"key.status:{member_id}:{instance_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=InstanceKeyStatusPatchResponse,
            work=_execute,
        )

    async def _pause_instance_key(
        self,
        *,
        binding: InstanceKeyBindingRecord,
        token: VerificationTokenRecord | None,
        reason: str,
        actor: str,
    ) -> InstanceKeyStatusPatchResponse:
        if binding.status == "revoked" or (token is not None and "askpepio_revoke_reason" in token.metadata):
            raise AskPepioAuthError(
                status_code=409,
                error="key_permanently_revoked",
                description="Permanently revoked key cannot be paused",
            )
        if token is None:
            raise AskPepioAuthError(
                status_code=409,
                error="key_deleted",
                description="Instance key was deleted and cannot be paused",
            )
        updated_meta: Final = {
            **token.metadata,
            "askpepio_key_status": "paused",
            "askpepio_pause_reason": reason,
        }
        await self._store.soft_block_tokens(
            tokens=(binding.key_id,),
            metadata_updates_by_token={binding.key_id: updated_meta},
            updated_by=actor,
        )
        await self._store.update_instance_binding(
            binding_id=binding.binding_id,
            data=InstanceKeyBindingUpdateInput(status="paused", block_reason=reason),
        )
        await self._cache_evictor.evict_key(binding.key_id)
        return InstanceKeyStatusPatchResponse(
            organization_id=binding.org_id,
            member_id=binding.member_id,
            instance_id=binding.instance_id,
            key_id=binding.key_id,
            binding_version=binding.binding_version,
            status="paused",
            active=False,
            blocked=True,
            reason=reason,
        )

    async def _resume_instance_key(
        self,
        *,
        org_id: str,
        binding: InstanceKeyBindingRecord,
        token: VerificationTokenRecord | None,
        member: UserRecord | None,
        actor: str,
    ) -> InstanceKeyStatusPatchResponse:
        if binding.status == "revoked" or (token is not None and "askpepio_revoke_reason" in token.metadata):
            raise AskPepioAuthError(
                status_code=409,
                error="key_permanently_revoked",
                description="Permanently revoked key cannot be reactivated; provision a rotated key",
            )
        if token is None:
            raise AskPepioAuthError(
                status_code=409,
                error="key_deleted",
                description="Instance key was deleted and cannot be reactivated",
            )
        member_disabled: Final = member is not None and member.metadata.get("askpepio_member_status") == "disabled"
        if (
            member_disabled
            or token.metadata.get("askpepio_member_suspended") is True
            or token.metadata.get("askpepio_risk_blocked") is True
        ):
            raise AskPepioAuthError(
                status_code=409,
                error="key_blocked_by_policy",
                description="Key is suspended by member or risk policy and cannot be resumed",
            )
        org: Final = await self._store.get_organization(organization_id=org_id, include_budget=False)
        if org is None or org.metadata.get("askpepio_status", "active") != "active":
            raise AskPepioAuthError(
                status_code=403,
                error="organization_disabled",
                description="Organization is disabled",
            )
        if binding.status == "active" and token.blocked is not True:
            await self._cache_evictor.evict_key(binding.key_id)
            return InstanceKeyStatusPatchResponse(
                organization_id=binding.org_id,
                member_id=binding.member_id,
                instance_id=binding.instance_id,
                key_id=binding.key_id,
                binding_version=binding.binding_version,
                status="active",
                active=True,
                blocked=False,
                reason=None,
            )
        if binding.status != "paused":
            raise AskPepioAuthError(
                status_code=409,
                error="invalid_key_state_transition",
                description="Only keys paused by normal user logout can be resumed",
            )
        cleaned_meta: Final = {
            **{k: v for k, v in token.metadata.items() if k != "askpepio_pause_reason"},
            "askpepio_key_status": "active",
        }
        await self._store.update_verification_token(
            token=binding.key_id,
            data=VerificationTokenUpdateInput(
                blocked=False,
                metadata=cleaned_meta,
                updated_by=actor,
            ),
        )
        await self._store.update_instance_binding(
            binding_id=binding.binding_id,
            data=InstanceKeyBindingUpdateInput(status="active", clear_block_reason=True),
        )
        await self._cache_evictor.evict_key(binding.key_id)
        return InstanceKeyStatusPatchResponse(
            organization_id=binding.org_id,
            member_id=binding.member_id,
            instance_id=binding.instance_id,
            key_id=binding.key_id,
            binding_version=binding.binding_version,
            status="active",
            active=True,
            blocked=False,
            reason=None,
        )

    async def _permanently_revoke_instance_key(
        self,
        *,
        binding: InstanceKeyBindingRecord,
        token: VerificationTokenRecord | None,
        reason: str,
        actor: str,
    ) -> InstanceKeyStatusPatchResponse:
        if token is not None:
            updated_meta: Final = {
                **{k: v for k, v in token.metadata.items() if k != "askpepio_pause_reason"},
                "askpepio_key_status": "revoked",
                "askpepio_revoke_reason": reason,
            }
            await self._store.soft_block_tokens(
                tokens=(binding.key_id,),
                metadata_updates_by_token={binding.key_id: updated_meta},
                updated_by=actor,
            )
        await self._store.update_instance_binding(
            binding_id=binding.binding_id,
            data=InstanceKeyBindingUpdateInput(status="revoked", block_reason=reason),
        )
        await self._cache_evictor.evict_key(binding.key_id)
        return InstanceKeyStatusPatchResponse(
            organization_id=binding.org_id,
            member_id=binding.member_id,
            instance_id=binding.instance_id,
            key_id=binding.key_id,
            binding_version=binding.binding_version,
            status="revoked",
            active=False,
            blocked=True,
            reason=reason,
        )

    async def patch_member_status(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        member_id: str,
        body: MemberStatusPatchRequest,
        idempotency_key: str | None,
        x_request_id: str | None,
    ) -> MemberStatusPatchResponse:
        """Disable all member keys in ``org_id`` or selectively unblock member-suspended keys."""
        caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("member.manage",),
            org_id=org_id,
        )

        async def _execute() -> MemberStatusPatchResponse:
            member: Final = await self._store.get_user(user_id=member_id)
            if member is None or member.organization_id != org_id:
                raise AskPepioAuthError(
                    status_code=404,
                    error="member_not_found",
                    description="Member not found in organization",
                )
            await self._store.upsert_user(
                UserUpsertInput(
                    user_id=member_id,
                    metadata={**member.metadata, "askpepio_member_status": body.status},
                )
            )
            org_tokens: Final = await self._store.find_user_org_tokens(organization_id=org_id, user_id=member_id)
            if body.status == "disabled":
                to_disable: Final = tuple(
                    tok
                    for tok in org_tokens
                    if "askpepio_revoke_reason" not in tok.metadata
                    and (tok.blocked is not True or tok.metadata.get("askpepio_member_suspended") is not True)
                )
                disable_ids: Final = tuple(tok.token for tok in to_disable)
                if disable_ids:
                    disable_meta: Final = {
                        tok.token: _suspended_metadata(tok.metadata, reason=body.reason) for tok in to_disable
                    }
                    await self._store.soft_block_tokens(
                        tokens=disable_ids,
                        metadata_updates_by_token=disable_meta,
                        updated_by=caller.litellm_user_id,
                    )
                    await self._cache_evictor.evict_keys(disable_ids)
                return MemberStatusPatchResponse(
                    organization_id=org_id,
                    member_id=member_id,
                    status="disabled",
                    affected_key_ids=disable_ids,
                )

            requested_unblock: Final = frozenset(body.unblock_key_ids)
            to_clear_suspension: Final = tuple(
                tok
                for tok in org_tokens
                if tok.token in requested_unblock and tok.metadata.get("askpepio_member_suspended") is True
            )
            unblock_ids_acc: Final[list[str]] = []  # mutable-ok: accumulates unblocked keys across conditional checks
            for tok in to_clear_suspension:
                cleaned_meta = {
                    k: v
                    for k, v in tok.metadata.items()
                    if k not in ("askpepio_member_suspended", "askpepio_suspend_reason")
                }
                should_unblock = _is_eligible_for_unblock(tok, requested_unblock)
                await self._store.update_verification_token(
                    token=tok.token,
                    data=VerificationTokenUpdateInput(
                        blocked=False if should_unblock else None,
                        metadata=cleaned_meta,
                        updated_by=caller.litellm_user_id,
                    ),
                )
                if should_unblock:
                    unblock_ids_acc.append(tok.token)
            unblock_ids: Final = tuple(unblock_ids_acc)
            if unblock_ids:
                await self._cache_evictor.evict_keys(unblock_ids)
            return MemberStatusPatchResponse(
                organization_id=org_id,
                member_id=member_id,
                status="active",
                affected_key_ids=unblock_ids,
            )

        return await self._run_idempotent_write(
            caller=caller,
            org_id=org_id,
            action=f"member.status:{member_id}",
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
            payload=body,
            response_model=MemberStatusPatchResponse,
            work=_execute,
        )

    async def get_usage(
        self,
        *,
        authorization_header: str | None,
        org_id: str,
        start_at: datetime,
        end_at: datetime,
        bucket: UsageBucketLiteral,
        group_by: UsageGroupByLiteral,
        alignment: UsageAlignment = "utc",
        snapshot_at: datetime | None = None,
        member_id: str | None = None,
        instance_id: str | None = None,
        limit: int = DEFAULT_USAGE_LIMIT,
        cursor: str | None = None,
    ) -> UsageResponse:
        """Aggregate deduplicated organization usage from ``LiteLLM_SpendLogs`` with deterministic cursoring."""
        _caller: Final = await self._auth_service.authenticate_bearer(
            authorization_header,
            required_scopes=("usage.read",),
            org_id=org_id,
        )
        start_utc: Final = _as_utc(start_at)
        end_utc: Final = _as_utc(end_at)
        if end_utc <= start_utc:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description="'to' must be strictly greater than 'from'",
            )
        if (end_utc - start_utc).total_seconds() > MAX_USAGE_WINDOW_SECONDS:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description="Usage query window must not exceed 30 days",
            )
        if limit < 1 or limit > MAX_USAGE_LIMIT:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_request",
                description=f"limit must be between 1 and {MAX_USAGE_LIMIT}",
            )

        query_digest: Final = compute_request_digest(
            {
                "org_id": org_id,
                "from": start_utc.isoformat(),
                "to": end_utc.isoformat(),
                "bucket": bucket,
                "group_by": group_by,
                "alignment": alignment,
                "member": member_id,
                "instance": instance_id,
            }
        )
        after: Final = _decode_usage_cursor(cursor, query_digest) if cursor is not None else None
        now: Final = self._now_utc()
        if snapshot_at is not None and snapshot_at.tzinfo is None:
            raise AskPepioAuthError(status_code=400, error="invalid_request", description="as_of requires a timezone")
        cutoff: Final = _as_utc(snapshot_at) if snapshot_at is not None else None
        as_of: Final = after.as_of if after is not None else cutoff or now
        changed_cutoff: Final = cutoff is not None and as_of != cutoff
        if as_of.tzinfo is None or as_of > now or changed_cutoff:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_cursor" if after else "invalid_request",
                description="Usage cutoff must be in the past and match the cursor",
            )
        result: Final = await self._store.query_organization_usage(
            UsageStoreQuery(
                organization_id=org_id,
                start_at=start_utc,
                end_at=end_utc,
                as_of=as_of,
                bucket=bucket,
                group_by=group_by,
                alignment=alignment,
                member_id=member_id,
                instance_id=instance_id,
                limit=limit,
                after=after,
            )
        )
        if after is not None and (
            result.report_calls != after.report_calls or result.report_tokens != after.report_tokens
        ):
            raise AskPepioAuthError(
                status_code=409,
                error="usage_snapshot_changed",
                description="Usage changed during pagination. Restart the query without a cursor.",
            )
        next_cursor: Final = _encode_usage_cursor(result, as_of, query_digest) if result.has_more else None
        coverage: Final[UsageCoverageLiteral] = (
            "partial" if next_cursor is not None or result.has_unattributed_rows else "complete"
        )
        shaped_rows: Final = tuple(_shape_usage_row(row, group_by=group_by, org_id=org_id) for row in result.rows)
        return UsageResponse(
            as_of=as_of,
            coverage=coverage,
            has_unattributed=result.has_unattributed_rows,
            totals=UsageTotals(
                calls=result.report_calls,
                total_tokens=result.report_tokens,
                input_tokens=result.report_input,
                output_tokens=result.report_output,
            ),
            rows=shaped_rows,
            next_cursor=next_cursor,
        )

    @staticmethod
    async def _resolve_optional_team(*, store: AskPepioStore, org_id: str, team_id: str | None) -> TeamRecord | None:
        if team_id is None:
            return None
        team: Final = await store.get_team(team_id=team_id)
        if team is None:
            raise AskPepioAuthError(status_code=404, error="team_not_found", description="Team not found")
        if team.organization_id != org_id:
            raise AskPepioAuthError(
                status_code=409,
                error="team_org_mismatch",
                description="Team does not belong to target organization",
            )
        return team


def _org_response(org: OrganizationRecord, *, version: int, status: OrganizationStatus) -> OrganizationPutResponse:
    return OrganizationPutResponse(
        organization_id=org.organization_id,
        organization_alias=org.organization_alias,
        status=status,
        version=version,
        models=org.models,
    )


async def _revoke_rotated_keys(
    store: AskPepioStore,
    *,
    org_id: str,
    member_id: str,
    instance_id: str,
    prior_bindings: tuple[InstanceKeyBindingRecord, ...],
    actor: str,
) -> tuple[str, ...]:
    for prior_binding in prior_bindings:
        if prior_binding.is_current:
            await store.update_instance_binding(
                binding_id=prior_binding.binding_id,
                data=InstanceKeyBindingUpdateInput(
                    is_current=False,
                    status="revoked",
                    block_reason=prior_binding.block_reason or "rotated",
                ),
            )

    prior_tokens: Final = await store.find_instance_tokens(
        organization_id=org_id,
        user_id=member_id,
        instance_id=instance_id,
    )
    prior_active: Final = tuple(tok for tok in prior_tokens if tok.blocked is not True)
    prior_ids: Final = tuple(tok.token for tok in prior_active)
    if prior_active:
        meta_updates: Final = {
            tok.token: {**tok.metadata, "askpepio_rotated": True, "askpepio_key_status": "revoked"}
            for tok in prior_active
        }
        await store.soft_block_tokens(
            tokens=prior_ids,
            metadata_updates_by_token=meta_updates,
            updated_by=actor,
        )
    return prior_ids


def _handle_existing_instance_binding(
    *,
    existing_binding: InstanceKeyBindingRecord,
    existing_key: VerificationTokenRecord | None,
    org_id: str,
    member_id: str,
    instance_id: str,
    catalog: ModelCatalogProvider,
) -> InstanceKeyResponse:
    if not _is_same_binding_record(existing_binding, org_id=org_id, member_id=member_id, instance_id=instance_id):
        raise AskPepioAuthError(
            status_code=409,
            error="key_id_conflict",
            description="key_id is already bound to a different organization, member, or instance",
        )
    if not existing_binding.is_current or existing_binding.status != "active":
        raise AskPepioAuthError(
            status_code=409,
            error="key_blocked",
            description="key_id is not active and cannot be reactivated via provisioning",
        )
    if existing_key is None or existing_key.blocked is True:
        raise AskPepioAuthError(
            status_code=409,
            error="key_blocked",
            description="key_id is already blocked and cannot be reactivated via provisioning",
        )
    return InstanceKeyResponse(
        organization_id=org_id,
        user_id=member_id,
        instance_id=instance_id,
        team_id=existing_key.team_id,
        key_id=existing_key.token,
        binding_version=existing_binding.binding_version,
        status="active",
        active=True,
        models=existing_key.models,
        model_configurations=build_model_configurations(
            existing_key.models,
            catalog=catalog,
            team_id=existing_key.team_id,
        ),
    )


def _suspended_metadata(existing: Mapping[str, object], *, reason: str | None) -> Mapping[str, object]:
    if reason is None:
        return {**existing, "askpepio_member_suspended": True}
    return {**existing, "askpepio_member_suspended": True, "askpepio_suspend_reason": reason}


def _is_eligible_for_unblock(token: VerificationTokenRecord, requested_unblock: frozenset[str]) -> bool:
    if token.token not in requested_unblock or token.blocked is not True:
        return False
    if token.metadata.get("askpepio_member_suspended") is not True:
        return False
    if token.metadata.get("askpepio_key_status") == "paused":
        return False
    return "askpepio_revoke_reason" not in token.metadata and token.metadata.get("askpepio_risk_blocked") is not True


def _shape_usage_row(row: UsageRow, *, group_by: UsageGroupByLiteral, org_id: str) -> UsageRow:
    return row.model_copy(
        update={
            "organization_id": org_id if group_by == "organization" else None,
            "member_id": None if group_by == "organization" else row.member_id,
            "instance_id": row.instance_id if group_by == "instance" else None,
        }
    )
