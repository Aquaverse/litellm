from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final, Literal

import check_openapi_docs
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from litellm.proxy import proxy_server
from litellm.proxy._types import ModelAccessDeniedProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import _can_object_call_model
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.control_plane.proxy.allowlist import (
    Allowed,
    Denied,
    decide,
    load_route_table,
    mounted_dataplane_routes,
    route_table,
    unmarked_routes,
)
from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    sha256_hex,
)
from litellm.proxy.management_endpoints.askpepio.config import load_askpepio_config
from litellm.proxy.management_endpoints.askpepio.endpoints import (
    _runtime_config,
    get_askpepio_auth_service,
    get_askpepio_service,
)
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.models import (
    ADMIN_SUBJECT_TOKEN_TYP,
    CLIENT_ASSERTION_TYPE_JWT_BEARER,
    CONSOLE_CLIENT_ASSERTION_TYP,
    GRANT_TYPE_CLIENT_CREDENTIALS,
    GRANT_TYPE_TOKEN_EXCHANGE,
    REVOKE_CLIENT_ASSERTION_TYP,
    SUBJECT_TOKEN_TYPE_JWT,
    AdminGrantRecord,
    AdminGrantStatus,
    BudgetRecord,
    InstanceKeyBindingCreateInput,
    InstanceKeyBindingRecord,
    InstanceKeyBindingUpdateInput,
    MemberQuotaSyncInput,
    MgmtSessionCreate,
    MgmtSessionRecord,
    OperationRecord,
    OrganizationCreateInput,
    OrganizationMembershipRecord,
    OrganizationRecord,
    OrganizationUpdateInput,
    TeamMembershipRecord,
    TeamRecord,
    TeamUpsertInput,
    UsageRow,
    UsageStoreQuery,
    UsageStoreResult,
    UserRecord,
    UserUpsertInput,
    VerificationTokenCreateInput,
    VerificationTokenRecord,
    VerificationTokenUpdateInput,
)
from litellm.proxy.management_endpoints.askpepio.service import AskPepioService
from litellm.proxy.management_endpoints.askpepio.store import (
    AskPepioConflictError,
    LiteLLMKeyCacheEvictor,
)
from litellm.redis.stores.auth_cache import AuthObject

TRUSTED_ISSUER: Final = "https://accounts.example.test"
CONSOLE_KID: Final = "console-v1"
PROVISION_KID: Final = "provision-v1"
BASE_NOW: Final = 1_800_000_000.0

ORG_ID: Final = "10101010-1111-1111-1111-111111111111"
TEAM_ID: Final = "20202020-2222-2222-2222-222222222222"
ADMIN_ID: Final = "30303030-3333-3333-3333-333333333333"
MEMBER_ID: Final = "40404040-4444-4444-4444-444444444444"
INST_A: Final = "50505050-5555-5555-5555-555555555555"
INST_B: Final = "60606060-6666-6666-6666-666666666666"
INST_C: Final = "70707070-7777-7777-7777-777777777777"
TEMPLATE_KEY_ID: Final = "tpl-open-sol-int-001"


@dataclass(frozen=True, slots=True)
class SpendLogRow:
    request_id: str
    organization_id: str
    api_key: str
    start_time: datetime
    total_tokens: int
    user: str = ""


class FakeClock:
    def __init__(self, initial: float = BASE_NOW) -> None:
        self.now: float = initial

    def __call__(self) -> float:
        return self.now


@dataclass
class InMemoryReplayStore:
    claimed: set[str] = field(default_factory=set)

    async def claim_jti(self, cache_key: str, ttl_seconds: int) -> bool:
        if cache_key in self.claimed:
            return False
        self.claimed.add(cache_key)
        return True


class FakeModelCatalog:
    def list_router_models(self, *, team_id: str | None = None) -> tuple[str, ...]:
        return ("gpt-4o", "claude-sonnet-4-5")

    def get_max_input_tokens(self, model_name: str, *, team_id: str | None = None) -> int | None:
        return {"gpt-4o": 128000, "claude-sonnet-4-5": 200000}.get(model_name)


class IntegrationStore:
    """In-memory AskPepioStore supporting full multi-step ASGI lifecycle integration tests."""

    def __init__(self, *, clock: FakeClock) -> None:
        self._clock: Final = clock
        self.admin_grants: dict[tuple[str, str], AdminGrantRecord] = {}
        self.sessions: dict[str, MgmtSessionRecord] = {}
        self.revoked_sids: set[tuple[str, str, str]] = set()
        self.operations: dict[tuple[str, str, str, str], OperationRecord] = {}
        self.budgets: dict[str, BudgetRecord] = {}
        self.organizations: dict[str, OrganizationRecord] = {}
        self.teams: dict[str, TeamRecord] = {}
        self.users: dict[str, UserRecord] = {}
        self.org_memberships: dict[tuple[str, str], OrganizationMembershipRecord] = {}
        self.team_memberships: dict[tuple[str, str], TeamMembershipRecord] = {}
        self.tokens: dict[str, VerificationTokenRecord] = {}
        self.instance_bindings: dict[str, InstanceKeyBindingRecord] = {}
        self.spend_logs: list[SpendLogRow] = []
        self._seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc)

    async def get_admin_grant_by_issuer_subject(self, *, issuer: str, subject: str) -> AdminGrantRecord | None:
        return self.admin_grants.get((issuer, subject))

    async def get_admin_grant_by_user_id(self, *, litellm_user_id: str) -> AdminGrantRecord | None:
        return next((g for g in self.admin_grants.values() if g.litellm_user_id == litellm_user_id), None)

    async def upsert_platform_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str],
        status: AdminGrantStatus,
    ) -> AdminGrantRecord:
        now: Final = self._now()
        existing: Final = self.admin_grants.get((issuer, subject))
        record: Final = AdminGrantRecord(
            grant_id=existing.grant_id if existing else self._next_id("grant"),
            issuer=issuer,
            subject=subject,
            litellm_user_id=litellm_user_id,
            role="platform_admin",
            scopes=tuple(scopes),
            status=status,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        self.admin_grants[(issuer, subject)] = record
        return record

    async def ensure_org_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str] | None = None,
    ) -> AdminGrantRecord:
        existing: Final = self.admin_grants.get((issuer, subject))
        if existing is not None:
            return existing
        now: Final = self._now()
        record: Final = AdminGrantRecord(
            grant_id=self._next_id("grant"),
            issuer=issuer,
            subject=subject,
            litellm_user_id=litellm_user_id,
            role="org_admin",
            scopes=tuple(scopes or ()),
            status="active",
            created_at=now,
            updated_at=now,
        )
        self.admin_grants[(issuer, subject)] = record
        return record

    async def create_mgmt_session(self, session: MgmtSessionCreate) -> MgmtSessionRecord:
        record: Final = MgmtSessionRecord(
            token_hash=session.token_hash,
            jti=session.jti,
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
            is_revocation_marker=session.is_revocation_marker,
            expires_at=session.expires_at,
            revoked_at=session.revoked_at,
            created_at=self._now(),
        )
        self.sessions[session.token_hash] = record
        return record

    async def get_mgmt_session_by_token_hash(self, *, token_hash: str) -> MgmtSessionRecord | None:
        return self.sessions.get(token_hash)

    async def is_sid_revoked(self, *, issuer: str, subject: str, sid: str) -> bool:
        return (issuer, subject, sid) in self.revoked_sids

    async def revoke_sid(
        self,
        *,
        issuer: str,
        subject: str,
        sid: str,
        litellm_user_id: str,
        client_id: str,
        now: datetime,
        marker_expires_at: datetime,
    ) -> int:
        self.revoked_sids.add((issuer, subject, sid))
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.issuer == issuer and row.subject == subject and row.sid == sid and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        return updated

    async def revoke_sessions_for_user(self, *, litellm_user_id: str, now: datetime) -> int:
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.litellm_user_id == litellm_user_id and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        return updated

    async def revoke_sessions_for_user_org(self, *, litellm_user_id: str, org_id: str, now: datetime) -> int:
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.litellm_user_id == litellm_user_id and row.org_id == org_id and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        return updated

    async def get_operation(
        self, *, caller: str, org_id: str, action: str, operation_id: str
    ) -> OperationRecord | None:
        return self.operations.get((caller, org_id, action, operation_id))

    async def find_operation_by_id_for_caller(
        self, *, operation_id: str, caller: str, org_id: str | None = None
    ) -> OperationRecord | None:
        for row in self.operations.values():
            if row.operation_id == operation_id and row.caller == caller:
                if org_id is None or row.org_id == org_id:
                    return row
        return None

    async def create_pending_operation(
        self,
        *,
        caller: str,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> tuple[OperationRecord, bool]:
        key: Final = (caller, org_id, action, operation_id)
        existing: Final = self.operations.get(key)
        if existing is not None:
            return existing, False
        now: Final = self._now()
        record: Final = OperationRecord(
            id=self._next_id("op"),
            caller=caller,
            org_id=org_id,
            action=action,
            operation_id=operation_id,
            request_digest=request_digest,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self.operations[key] = record
        return record, True

    async def complete_operation(
        self,
        *,
        operation_pk: str,
        status: Literal["succeeded", "failed"],
        http_status: int,
        response_summary: Mapping[str, object] | None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> OperationRecord:
        for key, row in tuple(self.operations.items()):
            if row.id == operation_pk:
                updated: Final = row.model_copy(
                    update={
                        "status": status,
                        "http_status": http_status,
                        "response_summary": response_summary,
                        "error_code": error_code,
                        "error_message": error_message,
                        "updated_at": self._now(),
                    }
                )
                self.operations[key] = updated
                return updated
        raise AssertionError(f"Unknown operation {operation_pk}")

    async def get_organization(self, *, organization_id: str, include_budget: bool = True) -> OrganizationRecord | None:
        org: Final = self.organizations.get(organization_id)
        if org is None:
            return None
        budget: Final = self.budgets.get(org.budget_id) if include_budget else None
        return org.model_copy(update={"litellm_budget_table": budget})

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None:
        return self.budgets.get(budget_id)

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord:
        if data.organization_id in self.organizations:
            raise AskPepioConflictError("Organization already exists")
        budget: Final = BudgetRecord(
            budget_id=self._next_id("budget"),
            max_budget=data.max_budget,
            tpm_limit=data.tpm_limit,
            rpm_limit=data.rpm_limit,
            created_by=data.actor,
            updated_by=data.actor,
        )
        self.budgets[budget.budget_id] = budget
        org: Final = OrganizationRecord(
            organization_id=data.organization_id,
            organization_alias=data.organization_alias,
            budget_id=budget.budget_id,
            models=data.models,
            metadata=dict(data.metadata),
            created_by=data.actor,
            updated_by=data.actor,
            litellm_budget_table=budget,
        )
        self.organizations[data.organization_id] = org
        return org

    async def update_organization_with_budget(self, data: OrganizationUpdateInput) -> OrganizationRecord:
        existing: Final = self.organizations[data.organization_id]
        updated: Final = existing.model_copy(
            update={
                "organization_alias": data.organization_alias,
                "models": existing.models if data.models is None else data.models,
                "metadata": dict(data.metadata),
                "updated_by": data.actor,
            }
        )
        self.organizations[data.organization_id] = updated
        return updated

    async def get_team(self, *, team_id: str) -> TeamRecord | None:
        return self.teams.get(team_id)

    async def upsert_team(self, data: TeamUpsertInput) -> TeamRecord:
        team: Final = TeamRecord(
            team_id=data.team_id,
            team_alias=data.team_alias,
            organization_id=data.organization_id,
            models=data.models or (),
            max_budget=data.max_budget,
            tpm_limit=data.tpm_limit,
            rpm_limit=data.rpm_limit,
        )
        self.teams[data.team_id] = team
        return team

    async def get_user(self, *, user_id: str) -> UserRecord | None:
        return self.users.get(user_id)

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord:
        existing: Final = self.users.get(data.user_id)
        user: Final = UserRecord(
            user_id=data.user_id,
            organization_id=(
                data.organization_id
                if data.organization_id is not None
                else (existing.organization_id if existing else None)
            ),
            team_id=data.team_id if data.team_id is not None else (existing.team_id if existing else None),
            user_role=data.user_role,
            user_email=None,
            models=data.models if data.models is not None else (existing.models if existing else ()),
        )
        self.users[data.user_id] = user
        return user

    async def get_organization_membership(
        self, *, user_id: str, organization_id: str
    ) -> OrganizationMembershipRecord | None:
        return self.org_memberships.get((user_id, organization_id))

    async def upsert_organization_membership(
        self, *, user_id: str, organization_id: str, user_role: str
    ) -> OrganizationMembershipRecord:
        row: Final = OrganizationMembershipRecord(user_id=user_id, organization_id=organization_id, user_role=user_role)
        self.org_memberships[(user_id, organization_id)] = row
        return row

    async def delete_organization_membership(self, *, user_id: str, organization_id: str) -> bool:
        return self.org_memberships.pop((user_id, organization_id), None) is not None

    async def upsert_team_membership(self, *, user_id: str, team_id: str) -> TeamMembershipRecord:
        row: Final = TeamMembershipRecord(user_id=user_id, team_id=team_id)
        self.team_memberships[(user_id, team_id)] = row
        return row

    async def get_verification_token_by_hash(self, *, token: str) -> VerificationTokenRecord | None:
        return self.tokens.get(token)

    async def get_verification_token_by_key_id_or_hash(self, *, identifier: str) -> VerificationTokenRecord | None:
        return self.tokens.get(identifier) or next(
            (tok for tok in self.tokens.values() if tok.key_id == identifier), None
        )

    async def find_instance_tokens(
        self, *, organization_id: str, user_id: str, instance_id: str
    ) -> tuple[VerificationTokenRecord, ...]:
        return tuple(
            tok
            for tok in self.tokens.values()
            if tok.organization_id == organization_id
            and tok.user_id == user_id
            and tok.metadata.get("askpepio_instance_id") == instance_id
        )

    async def find_user_org_tokens(self, *, organization_id: str, user_id: str) -> tuple[VerificationTokenRecord, ...]:
        return tuple(
            tok
            for tok in self.tokens.values()
            if tok.organization_id in (organization_id, None) and tok.user_id == user_id
        )

    async def get_instance_binding_by_key_id(self, *, key_id: str) -> InstanceKeyBindingRecord | None:
        return next((b for b in self.instance_bindings.values() if b.key_id == key_id), None)

    async def get_current_instance_binding(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> InstanceKeyBindingRecord | None:
        matches: Final = tuple(
            sorted(
                (
                    b
                    for b in self.instance_bindings.values()
                    if b.org_id == org_id and b.member_id == member_id and b.instance_id == instance_id and b.is_current
                ),
                key=lambda b: b.binding_version,
                reverse=True,
            )
        )
        return matches[0] if matches else None

    async def list_instance_bindings(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> tuple[InstanceKeyBindingRecord, ...]:
        return tuple(
            sorted(
                (
                    b
                    for b in self.instance_bindings.values()
                    if b.org_id == org_id and b.member_id == member_id and b.instance_id == instance_id
                ),
                key=lambda b: b.binding_version,
                reverse=True,
            )
        )

    async def create_instance_binding(self, data: InstanceKeyBindingCreateInput) -> InstanceKeyBindingRecord:
        now: Final = self._now()
        record: Final = InstanceKeyBindingRecord(
            binding_id=self._next_id("bind"),
            org_id=data.org_id,
            member_id=data.member_id,
            instance_id=data.instance_id,
            key_id=data.key_id,
            binding_version=data.binding_version,
            is_current=data.is_current,
            status=data.status,
            block_reason=data.block_reason,
            team_id=data.team_id,
            created_at=now,
            updated_at=now,
        )
        self.instance_bindings[record.binding_id] = record
        return record

    async def update_instance_binding(
        self, *, binding_id: str, data: InstanceKeyBindingUpdateInput
    ) -> InstanceKeyBindingRecord:
        existing: Final = self.instance_bindings[binding_id]
        next_reason: Final = (
            None
            if data.clear_block_reason
            else (data.block_reason if data.block_reason is not None else existing.block_reason)
        )
        updated: Final = existing.model_copy(
            update={
                "is_current": existing.is_current if data.is_current is None else data.is_current,
                "status": existing.status if data.status is None else data.status,
                "block_reason": next_reason,
                "updated_at": self._now(),
            }
        )
        self.instance_bindings[binding_id] = updated
        return updated

    def member_key_transaction(self, user_id: str) -> nullcontext[IntegrationStore]:
        return nullcontext(self)

    async def sync_member_shared_quota(self, data: MemberQuotaSyncInput) -> UserRecord:
        existing: Final = self.users[data.user_id]
        updated_user: Final = existing.model_copy(
            update={
                "max_budget": data.max_budget,
                "budget_duration": data.budget_duration,
                "tpm_limit": data.tpm_limit,
                "rpm_limit": data.rpm_limit,
                "max_parallel_requests": data.max_parallel_requests,
                "model_max_budget": dict(data.model_max_budget),
                "budget_limits": data.budget_limits,
                "allowed_cache_controls": data.allowed_cache_controls,
                "metadata": {**existing.metadata, "askpepio_projected_quota": True},
            }
        )
        self.users[data.user_id] = updated_user
        if data.team_id is not None:
            existing_tm: Final = self.team_memberships.get((data.user_id, data.team_id))
            budget_id: Final = (
                existing_tm.budget_id
                if existing_tm is not None and existing_tm.budget_id is not None
                else self._next_id("tm-budget")
            )
            self.budgets[budget_id] = BudgetRecord(
                budget_id=budget_id,
                max_budget=data.max_budget,
                budget_duration=data.budget_duration,
                tpm_limit=data.tpm_limit,
                rpm_limit=data.rpm_limit,
                max_parallel_requests=data.max_parallel_requests,
                model_max_budget=dict(data.model_max_budget),
                budget_limits=data.budget_limits,
                created_by=data.actor,
                updated_by=data.actor,
            )
            self.team_memberships[(data.user_id, data.team_id)] = TeamMembershipRecord(
                user_id=data.user_id,
                team_id=data.team_id,
                spend=existing_tm.spend if existing_tm is not None else 0.0,
                total_spend=existing_tm.total_spend if existing_tm is not None else 0.0,
                budget_id=budget_id,
            )
        return updated_user

    async def create_verification_token(self, data: VerificationTokenCreateInput) -> VerificationTokenRecord:
        now: Final = self._now()
        record: Final = VerificationTokenRecord(
            token=data.token,
            key_id=data.token,
            key_alias=data.key_alias,
            models=data.models,
            user_id=data.user_id,
            team_id=data.team_id,
            organization_id=data.organization_id,
            max_parallel_requests=data.max_parallel_requests,
            metadata=dict(data.metadata),
            blocked=False,
            tpm_limit=data.tpm_limit,
            rpm_limit=data.rpm_limit,
            tpd_limit=data.tpd_limit,
            max_budget=data.max_budget,
            budget_duration=data.budget_duration,
            allowed_cache_controls=data.allowed_cache_controls,
            allowed_routes=data.allowed_routes,
            key_type=data.key_type,
            model_max_budget=dict(data.model_max_budget),
            budget_id=None,
            budget_limits=data.budget_limits,
            created_at=now,
            updated_at=now,
        )
        self.tokens[data.token] = record
        return record

    async def update_verification_token(
        self, *, token: str, data: VerificationTokenUpdateInput
    ) -> VerificationTokenRecord:
        existing: Final = self.tokens[token]
        updated: Final = existing.model_copy(
            update={
                "blocked": existing.blocked if data.blocked is None else data.blocked,
                "organization_id": existing.organization_id if data.organization_id is None else data.organization_id,
                "models": existing.models if data.models is None else data.models,
                "key_type": existing.key_type if data.key_type is None else data.key_type,
                "allowed_routes": existing.allowed_routes if data.allowed_routes is None else data.allowed_routes,
                "metadata": existing.metadata if data.metadata is None else dict(data.metadata),
                "updated_at": self._now(),
            }
        )
        self.tokens[token] = updated
        return updated

    async def soft_block_tokens(
        self,
        *,
        tokens: Sequence[str],
        metadata_updates_by_token: Mapping[str, Mapping[str, object]],
        updated_by: str,
    ) -> int:
        updated = 0
        for tok_hash in tokens:
            existing = self.tokens.get(tok_hash)
            if existing is not None:
                self.tokens[tok_hash] = existing.model_copy(
                    update={
                        "blocked": True,
                        "metadata": dict(metadata_updates_by_token.get(tok_hash, existing.metadata)),
                        "updated_at": self._now(),
                    }
                )
                updated += 1
        return updated

    async def query_organization_usage(self, query: UsageStoreQuery) -> UsageStoreResult:
        seen: dict[str, SpendLogRow] = {}
        for row in self.spend_logs:
            if row.organization_id == query.organization_id and query.start_at <= row.start_time < query.end_at:
                seen.setdefault(row.request_id, row)
        grouped: dict[tuple[str | None, str | None], list[int]] = {}
        has_unattributed = False
        for row in seen.values():
            binding = next(
                (
                    b
                    for b in self.instance_bindings.values()
                    if b.org_id == query.organization_id and b.key_id == row.api_key
                ),
                None,
            )
            mid = binding.member_id if binding is not None else (row.user or None)
            iid = None if binding is None else binding.instance_id
            if mid is None or iid is None:
                has_unattributed = True
            counts = grouped.setdefault((mid, iid), [0, 0])
            counts[0] += row.total_tokens
            counts[1] += 1
        ordered_items: Final = sorted(
            grouped.items(),
            key=lambda item: (
                item[0][0] is None,
                item[0][0] or "",
                item[0][1] is None,
                item[0][1] or "",
            ),
        )
        rows: Final = tuple(
            UsageRow(
                member_id=mid,
                instance_id=iid,
                total_tokens=vals[0],
                calls=vals[1],
            )
            for (mid, iid), vals in ordered_items
        )
        return UsageStoreResult(
            rows=rows,
            has_more=False,
            has_unattributed_rows=has_unattributed,
            report_calls=sum(row.calls for row in rows),
            report_tokens=sum(row.total_tokens for row in rows),
        )


@dataclass
class IntegrationHarness:
    store: IntegrationStore
    cache: UserApiKeyCache
    clock: FakeClock
    master_key: str
    console_priv: rsa.RSAPrivateKey
    provision_priv: rsa.RSAPrivateKey


@pytest.fixture()
def integration_harness(tmp_path: Path) -> Iterator[IntegrationHarness]:
    c_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    p_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    key_dir: Final = tmp_path / "int_keys"
    key_dir.mkdir()
    (key_dir / f"{CONSOLE_KID}.pem").write_bytes(
        c_priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    (key_dir / f"{PROVISION_KID}.pem").write_bytes(
        p_priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )

    config: Final = load_askpepio_config(
        {
            "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
            "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
            "ASKPEPIO_PUBLIC_KEY_DIR": str(key_dir),
            "ASKPEPIO_CONSOLE_KIDS": CONSOLE_KID,
            "ASKPEPIO_PROVISION_KIDS": PROVISION_KID,
            "ASKPEPIO_TEMPLATE_KEY_ID": TEMPLATE_KEY_ID,
        },
        load_keys=True,
    )
    clock: Final = FakeClock(BASE_NOW)
    store: Final = IntegrationStore(clock=clock)
    replay_store: Final = InMemoryReplayStore()
    cache: Final = UserApiKeyCache()
    evictor: Final = LiteLLMKeyCacheEvictor(user_api_key_cache=cache, proxy_logging_obj=None)
    master_key: Final = "mk-" + secrets.token_hex(16)
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=replay_store, clock=clock)
    auth_service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)
    service: Final = AskPepioService(
        config=config,
        store=store,
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),
        catalog=FakeModelCatalog(),
        cache_evictor=evictor,
        expected_master_key=master_key,
        clock=clock,
    )

    proxy_server.app.dependency_overrides[get_askpepio_auth_service] = lambda: auth_service
    proxy_server.app.dependency_overrides[get_askpepio_service] = lambda: service
    try:
        yield IntegrationHarness(
            store=store,
            cache=cache,
            clock=clock,
            master_key=master_key,
            console_priv=c_priv,
            provision_priv=p_priv,
        )
    finally:
        proxy_server.app.dependency_overrides.clear()


def _sign(key: rsa.RSAPrivateKey, *, kid: str, typ: str, claims: Mapping[str, object]) -> str:
    return jwt.encode(dict(claims), key, algorithm="RS256", headers={"typ": typ, "kid": kid})


def _new_sk_key() -> tuple[str, str]:
    raw: Final = "sk-" + secrets.token_hex(24)
    digest: Final = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return raw, digest


class TestAskPepioFullLifecycleIntegration:
    async def test_full_enterprise_lifecycle_cache_eviction_usage_and_session_revoke(
        self, integration_harness: IntegrationHarness
    ) -> None:
        h: Final = integration_harness
        tpl_hash: Final = sha256_hex("sk-" + secrets.token_hex(16))
        h.store.tokens[tpl_hash] = VerificationTokenRecord(
            token=tpl_hash,
            key_id=TEMPLATE_KEY_ID,
            models=("gpt-4o", "claude-sonnet-4-5"),
            max_budget=50.0,
            rpm_limit=100,
            metadata={},
        )
        _raw_legacy, legacy_id = _new_sk_key()
        h.store.tokens[legacy_id] = VerificationTokenRecord(
            token=legacy_id,
            key_id=legacy_id,
            user_id=MEMBER_ID,
            organization_id=None,
            models=(),
            blocked=False,
            metadata={},
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app),
            base_url="http://testserver",
        ) as client:
            # INT-01: Bootstrap platform admin via master key, exchange token, create org + team + org_admin
            boot: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_ID}",
                headers={
                    "Authorization": f"Bearer {h.master_key}",
                    "Idempotency-Key": "int-boot-1",
                    "X-Request-ID": "req-1",
                },
                json={"scopes": ["org.create", "org.update", "team.manage", "org_admin.assign"], "status": "active"},
            )
            assert boot.status_code == 200

            async def _console_exchange(
                *, sid: str, scope: str, org_id: str | None = None, create: bool = False
            ) -> str:
                iat: Final = int(h.clock())
                sub_claims: dict[str, object] = {
                    "iss": TRUSTED_ISSUER,
                    "sub": ADMIN_ID,
                    "aud": "litellm-askpepio-exchange",
                    "client_id": "askpepio-console",
                    "sid": sid,
                    "scope": scope,
                    "iat": iat,
                    "exp": iat + 60,
                    "jti": secrets.token_hex(12),
                }
                if create:
                    sub_claims["target_type"] = "platform"
                    sub_claims["target_org_id"] = ORG_ID
                else:
                    sub_claims["org_id"] = org_id
                resp: Final = await client.post(
                    "/management/v1/askpepio/token",
                    data={
                        "grant_type": GRANT_TYPE_TOKEN_EXCHANGE,
                        "client_id": "askpepio-console",
                        "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
                        "client_assertion": _sign(
                            h.console_priv,
                            kid=CONSOLE_KID,
                            typ=CONSOLE_CLIENT_ASSERTION_TYP,
                            claims={
                                "iss": "askpepio-console",
                                "sub": "askpepio-console",
                                "aud": "litellm-askpepio-token",
                                "iat": iat,
                                "exp": iat + 60,
                                "jti": secrets.token_hex(12),
                            },
                        ),
                        "subject_token_type": SUBJECT_TOKEN_TYPE_JWT,
                        "subject_token": _sign(
                            h.console_priv,
                            kid=CONSOLE_KID,
                            typ=ADMIN_SUBJECT_TOKEN_TYP,
                            claims=sub_claims,
                        ),
                        "audience": "litellm-askpepio-management",
                        "scope": scope,
                    },
                )
                assert resp.status_code == 200, resp.text
                return str(resp.json()["access_token"])

            create_tok: Final = await _console_exchange(sid="sid-create", scope="org.create", create=True)
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_ID}",
                    headers={
                        "Authorization": f"Bearer {create_tok}",
                        "Idempotency-Key": "int-org",
                        "X-Request-ID": "r2",
                    },
                    json={"organization_alias": "Integration Org", "models": ["gpt-4o"]},
                )
            ).status_code == 200

            manage_tok: Final = await _console_exchange(
                sid="sid-manage", scope="team.manage org_admin.assign", org_id=ORG_ID
            )
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_ID}/teams/{TEAM_ID}",
                    headers={
                        "Authorization": f"Bearer {manage_tok}",
                        "Idempotency-Key": "int-tm",
                        "X-Request-ID": "r3",
                    },
                    json={"team_alias": "Platform Team", "models": ["gpt-4o"]},
                )
            ).status_code == 200
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_ID}/admins/{ADMIN_ID}",
                    headers={
                        "Authorization": f"Bearer {manage_tok}",
                        "Idempotency-Key": "int-oa",
                        "X-Request-ID": "r4",
                    },
                    json={"action": "assign"},
                )
            ).status_code == 200

            # INT-02: Provision member + per-instance keys Key_A and Key_B
            async def _provision_token(*, instance_id: str | None, scope: str) -> str:
                iat: Final = int(h.clock())
                claims: dict[str, object] = {
                    "iss": "askpepio-provision",
                    "sub": "askpepio-provision",
                    "aud": "litellm-askpepio-token",
                    "org_id": ORG_ID,
                    "member_id": MEMBER_ID,
                    "scope": scope,
                    "iat": iat,
                    "exp": iat + 60,
                    "jti": secrets.token_hex(12),
                }
                if instance_id is not None:
                    claims["instance_id"] = instance_id
                resp: Final = await client.post(
                    "/management/v1/askpepio/token",
                    data={
                        "grant_type": GRANT_TYPE_CLIENT_CREDENTIALS,
                        "client_id": "askpepio-provision",
                        "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
                        "client_assertion": _sign(
                            h.provision_priv,
                            kid=PROVISION_KID,
                            typ=CONSOLE_CLIENT_ASSERTION_TYP,
                            claims=claims,
                        ),
                        "scope": scope,
                    },
                )
                assert resp.status_code == 200, resp.text
                return str(resp.json()["access_token"])

            m_tok: Final = await _provision_token(instance_id=None, scope="member.provision")
            h.store.users[MEMBER_ID] = UserRecord(user_id=MEMBER_ID, user_role="internal_user")
            member_url: Final = f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}"
            headers: Final = {"Authorization": f"Bearer {m_tok}", "Idempotency-Key": "int-mbr", "X-Request-ID": "r5"}
            rejected: Final = await client.put(
                member_url, headers={**headers, "Idempotency-Key": "foreign-key"}, json={"legacy_key_id": tpl_hash}
            )
            assert rejected.status_code == 409, rejected.text
            assert h.store.users[MEMBER_ID].organization_id is None
            assert (MEMBER_ID, ORG_ID) not in h.store.org_memberships
            old_key: Final = h.store.tokens[legacy_id]
            h.store.org_memberships[(MEMBER_ID, ORG_ID)] = OrganizationMembershipRecord(
                user_id=MEMBER_ID, organization_id=ORG_ID, user_role="org_admin"
            )
            protected: Final = await client.put(
                member_url, headers={**headers, "Idempotency-Key": "admin-role"}, json={"legacy_key_id": legacy_id}
            )
            assert protected.status_code == 409, protected.text
            assert h.store.org_memberships.pop((MEMBER_ID, ORG_ID)).user_role == "org_admin"
            for _ in range(2):
                migrated: Final = await client.put(member_url, headers=headers, json={"legacy_key_id": legacy_id})
                assert migrated.status_code == 200, migrated.text
                assert migrated.json()["legacy_key_verified"] is True
            regular: Final = await client.put(
                member_url, headers={**headers, "Idempotency-Key": "plain-member"}, json={"team_id": None}
            )
            assert regular.status_code == 200, regular.text
            assert regular.json()["legacy_key_verified"] is False
            assert h.store.users[MEMBER_ID].organization_id == ORG_ID
            assert h.store.org_memberships[(MEMBER_ID, ORG_ID)].user_role == "internal_user"
            assert h.store.tokens[legacy_id] == old_key
            assert not h.store.instance_bindings

            raw_a, key_a = _new_sk_key()
            raw_a2, key_a2 = _new_sk_key()
            raw_b, key_b = _new_sk_key()
            tok_a: Final = await _provision_token(instance_id=INST_A, scope="key.provision key.inspect key.status")
            tok_b: Final = await _provision_token(instance_id=INST_B, scope="key.provision")
            tok_c: Final = await _provision_token(instance_id=INST_C, scope="key.provision")

            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key",
                    headers={"Authorization": f"Bearer {tok_a}", "Idempotency-Key": "int-ka", "X-Request-ID": "r6"},
                    json={"key": raw_a, "key_id": key_a, "template_ref": "open-sol"},
                )
            ).status_code == 200
            assert h.store.tokens[legacy_id] == old_key
            assert legacy_id not in h.store.instance_bindings
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_B}/key",
                    headers={"Authorization": f"Bearer {tok_b}", "Idempotency-Key": "int-kb", "X-Request-ID": "r7"},
                    json={"key": raw_b, "key_id": key_b, "template_ref": "open-sol"},
                )
            ).status_code == 200
            assert h.store.users[MEMBER_ID].max_budget == 50.0
            assert h.store.users[MEMBER_ID].rpm_limit == 100
            assert h.store.tokens[key_a].max_budget is None
            assert h.store.tokens[key_b].max_budget is None

            inspect_a: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert inspect_a.status_code == 200
            assert raw_a not in inspect_a.text

            # INT-03: Legacy shared key cannot be bound to upgraded device instance
            legacy_reuse: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_C}/key",
                headers={"Authorization": f"Bearer {tok_c}", "Idempotency-Key": "int-kc", "X-Request-ID": "r8"},
                json={"key": _raw_legacy, "key_id": legacy_id, "template_ref": "open-sol"},
            )
            assert legacy_reuse.status_code == 409

            # INT-04: Normal logout pause -> relogin reuse -> admin force-logout permanent revoke -> v2 rotation
            status_a_url: Final = (
                f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key/status"
            )
            cache_key_a: Final = AuthObject.virtual_key(key_a)
            cache_key_b: Final = AuthObject.virtual_key(key_b)
            h.cache.set_cache(
                cache_key_a, UserAPIKeyAuth(api_key=key_a, user_id=MEMBER_ID, models=["gpt-4o"], blocked=False)
            )
            h.cache.set_cache(
                cache_key_b, UserAPIKeyAuth(api_key=key_b, user_id=MEMBER_ID, models=["gpt-4o"], blocked=False)
            )

            pause_a: Final = await client.patch(
                status_a_url,
                headers={"Authorization": f"Bearer {tok_a}", "Idempotency-Key": "int-pause-a", "X-Request-ID": "r8b"},
                json={"key_id": key_a, "binding_version": 1, "status": "paused", "reason": "user_logout"},
            )
            assert pause_a.status_code == 200
            assert h.cache.get_cache(cache_key_a) is None
            assert h.store.tokens[key_a].blocked is True

            resume_a: Final = await client.patch(
                status_a_url,
                headers={"Authorization": f"Bearer {tok_a}", "Idempotency-Key": "int-res-a", "X-Request-ID": "r8c"},
                json={"key_id": key_a, "binding_version": 1, "status": "active", "reason": "relogin_reuse"},
            )
            assert resume_a.status_code == 200
            assert h.store.tokens[key_a].blocked is False

            h.cache.set_cache(
                cache_key_a, UserAPIKeyAuth(api_key=key_a, user_id=MEMBER_ID, models=["gpt-4o"], blocked=False)
            )
            org_admin_tok: Final = await _console_exchange(
                sid="sid-oa-live",
                scope="instance.manage member.manage usage.read",
                org_id=ORG_ID,
            )
            rev_a: Final = await client.patch(
                status_a_url,
                headers={
                    "Authorization": f"Bearer {org_admin_tok}",
                    "Idempotency-Key": "int-rev-a",
                    "X-Request-ID": "r9",
                },
                json={"key_id": key_a, "binding_version": 1, "status": "revoked", "reason": "force_logout"},
            )
            assert rev_a.status_code == 200
            assert h.cache.get_cache(cache_key_a) is None
            cached_b: Final = h.cache.get_cache(cache_key_b)
            assert cached_b is not None
            assert h.store.tokens[key_a].blocked is True
            assert h.store.tokens[key_b].blocked is False
            assert _can_object_call_model("gpt-4o", llm_router=None, models=list(h.store.tokens[key_b].models)) is True
            with pytest.raises(ModelAccessDeniedProxyException, match="claude-sonnet-4-5"):
                _can_object_call_model("claude-sonnet-4-5", llm_router=None, models=list(h.store.tokens[key_b].models))

            # Rotate INST_A to v2 and delete v1 token row from LiteLLM_VerificationToken
            rot_a: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key",
                headers={"Authorization": f"Bearer {tok_a}", "Idempotency-Key": "int-ka-v2", "X-Request-ID": "r9b"},
                json={"key": raw_a2, "key_id": key_a2, "template_ref": "open-sol"},
            )
            assert rot_a.status_code == 200
            assert rot_a.json()["binding_version"] == 2
            del h.store.tokens[key_a]

            # INT-05: Member suspend blocks Key_B, K_A_v2, and legacy_id; selective reactivate preserves Key_A_v1
            assert (
                await client.patch(
                    f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/status",
                    headers={
                        "Authorization": f"Bearer {org_admin_tok}",
                        "Idempotency-Key": "int-susp",
                        "X-Request-ID": "r10",
                    },
                    json={"status": "disabled", "reason": "leave"},
                )
            ).status_code == 200
            assert h.cache.get_cache(cache_key_b) is None
            assert h.store.tokens[key_b].blocked is True
            assert h.store.tokens[key_a2].blocked is True
            assert h.store.tokens[legacy_id].blocked is True

            react: Final = await client.patch(
                f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/status",
                headers={
                    "Authorization": f"Bearer {org_admin_tok}",
                    "Idempotency-Key": "int-react",
                    "X-Request-ID": "r11",
                },
                json={"status": "active", "unblock_key_ids": [key_a, key_b]},
            )
            assert react.status_code == 200
            assert react.json()["affected_key_ids"] == [key_b]
            assert h.store.tokens[key_b].blocked is False

            # INT-06: Lossless usage attribution across deleted Key_A_v1 (60), Key_A_v2 (40), Key_B (60), legacy (20)
            t0: Final = datetime.fromtimestamp(BASE_NOW - 3600, tz=timezone.utc)
            h.store.spend_logs.extend(
                (
                    SpendLogRow("int-req-1a", ORG_ID, key_a, t0 + timedelta(minutes=5), 60, MEMBER_ID),
                    SpendLogRow("int-req-1b", ORG_ID, key_a2, t0 + timedelta(minutes=8), 40, MEMBER_ID),
                    SpendLogRow("int-req-2", ORG_ID, key_b, t0 + timedelta(minutes=10), 60, MEMBER_ID),
                    SpendLogRow("int-req-3", ORG_ID, legacy_id, t0 + timedelta(minutes=15), 20, MEMBER_ID),
                )
            )
            usage_resp: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_ID}/usage",
                params={"from": t0.isoformat(), "to": (t0 + timedelta(hours=2)).isoformat()},
                headers={"Authorization": f"Bearer {org_admin_tok}"},
            )
            assert usage_resp.status_code == 200
            assert usage_resp.json()["coverage"] == "partial"
            assert {(r["instance_id"], r["total_tokens"]) for r in usage_resp.json()["rows"]} == {
                (INST_A, 100),
                (INST_B, 60),
                (None, 20),
            }
            assert sum(r["total_tokens"] for r in usage_resp.json()["rows"]) == 180

            # INT-07: Session revocation returns 204 and invalidates org_admin_tok immediately
            iat: Final = int(h.clock())
            rev_sess: Final = await client.post(
                "/management/v1/askpepio/sessions/revoke",
                data={
                    "client_id": "askpepio-console",
                    "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    "client_assertion": _sign(
                        h.console_priv,
                        kid=CONSOLE_KID,
                        typ=REVOKE_CLIENT_ASSERTION_TYP,
                        claims={
                            "iss": "askpepio-console",
                            "sub": "askpepio-console",
                            "aud": "litellm-askpepio-revoke",
                            "admin_id": ADMIN_ID,
                            "sid": "sid-oa-live",
                            "action": "session.revoke",
                            "iat": iat,
                            "exp": iat + 60,
                            "jti": secrets.token_hex(12),
                        },
                    ),
                },
            )
            assert rev_sess.status_code == 204

            post_revoke: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_ID}/usage",
                params={"from": t0.isoformat(), "to": (t0 + timedelta(hours=2)).isoformat()},
                headers={"Authorization": f"Bearer {org_admin_tok}"},
            )
            assert post_revoke.status_code == 401
            assert post_revoke.json()["error"] == "token_revoked"

    def test_zero_dataplane_intrusion_openapi_compliance_and_allowlist_parity(self) -> None:
        # 1. Zero /v1/instances/proof route on proxy_server.app
        route_paths: Final = {getattr(r, "path", "") for r in proxy_server.app.routes}
        assert "/v1/instances/proof" not in route_paths
        assert "/management/v1/askpepio/token" in route_paths
        assert "/management/v1/askpepio/sessions/revoke" in route_paths

        # 2. All /management/v1/askpepio/* POST routes satisfy check_openapi_docs (OA001, OA002, OA003)
        askpepio_violations: Final = tuple(
            v
            for v in check_openapi_docs.violations(proxy_server.app.openapi())
            if v.path.startswith("/management/v1/askpepio")
        )
        assert askpepio_violations == (), askpepio_violations

        # 3. Allowlist parity & RouteCategory checks
        mounted: Final = mounted_dataplane_routes()
        assert unmarked_routes(mounted) == ()
        assert load_route_table() == route_table(mounted)
        assert isinstance(decide("POST", "/management/v1/askpepio/token"), Denied)
        assert isinstance(decide("POST", "/management/v1/askpepio/sessions/revoke"), Denied)
        assert decide("PUT", f"/management/v1/askpepio/organizations/{ORG_ID}") == Allowed(
            f"/management/v1/askpepio/organizations/{ORG_ID}"
        )
        assert decide("GET", f"/management/v1/askpepio/organizations/{ORG_ID}/usage") == Allowed(
            f"/management/v1/askpepio/organizations/{ORG_ID}/usage"
        )
        assert decide(
            "PATCH",
            f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key/status",
        ) == Allowed(
            f"/management/v1/askpepio/organizations/{ORG_ID}/members/{MEMBER_ID}/instances/{INST_A}/key/status"
        )

    async def test_production_di_wiring_without_dependency_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        c_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        p_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        key_dir: Final = tmp_path / "prod_di_keys"
        key_dir.mkdir()
        (key_dir / f"{CONSOLE_KID}.pem").write_bytes(
            c_priv.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )
        (key_dir / f"{PROVISION_KID}.pem").write_bytes(
            p_priv.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )

        class FakeTable:
            def __init__(self, pk_field: str) -> None:
                self._pk_field: Final = pk_field
                self.rows: list[dict[str, object]] = []
                self._seq: int = 0

            async def find_unique(
                self, *, where: Mapping[str, object], include: Mapping[str, object] | None = None
            ) -> dict[str, object] | None:
                for row in self.rows:
                    if _matches_where(row, where):
                        return dict(row)
                return None

            async def find_first(self, *, where: Mapping[str, object]) -> dict[str, object] | None:
                for row in self.rows:
                    if _matches_where(row, where):
                        return dict(row)
                return None

            async def create(
                self, *, data: Mapping[str, object], include: Mapping[str, object] | None = None
            ) -> dict[str, object]:
                self._seq += 1
                now_dt: Final = datetime.now(timezone.utc)
                row: Final[dict[str, object]] = {
                    self._pk_field: data.get(self._pk_field, f"{self._pk_field}-{self._seq}"),
                    "created_at": now_dt,
                    "updated_at": now_dt,
                    **dict(data),
                }
                self.rows.append(row)
                return dict(row)

            async def update(
                self,
                *,
                where: Mapping[str, object],
                data: Mapping[str, object],
                include: Mapping[str, object] | None = None,
            ) -> dict[str, object] | None:
                for row in self.rows:
                    if _matches_where(row, where):
                        row.update(dict(data))
                        row["updated_at"] = datetime.now(timezone.utc)
                        return dict(row)
                return None

            async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int:
                count = 0
                for row in self.rows:
                    if _matches_where(row, where):
                        row.update(dict(data))
                        count += 1
                return count

        class FakeDb:
            def __init__(self) -> None:
                self.askpepio_admingrant: Final = FakeTable("grant_id")
                self.askpepio_mgmtsession: Final = FakeTable("token_hash")
                self.askpepio_instancekeybinding: Final = FakeTable("binding_id")
                self.askpepio_operation: Final = FakeTable("id")
                self.litellm_usertable: Final = FakeTable("user_id")

        class FakePrismaClient:
            def __init__(self) -> None:
                self.db: Final = FakeDb()

        class FakeRedisUsageCache:
            def __init__(self) -> None:
                self._keys: set[str] = set()

            async def async_set_cache(
                self,
                key: str | None,
                value: object,
                *,
                nx: bool = False,
                ttl: int | None = None,
            ) -> object:
                if key is None or (nx and key in self._keys):
                    return False
                self._keys.add(key)
                return True

        master_key: Final = "mk-" + secrets.token_hex(16)
        fake_prisma: Final = FakePrismaClient()
        monkeypatch.setenv("ASKPEPIO_TOKEN_EXCHANGE_ENABLED", "true")
        monkeypatch.setenv("ASKPEPIO_TRUSTED_ISSUER", TRUSTED_ISSUER)
        monkeypatch.setenv("ASKPEPIO_PUBLIC_KEY_DIR", str(key_dir))
        monkeypatch.setenv("ASKPEPIO_CONSOLE_KIDS", CONSOLE_KID)
        monkeypatch.setenv("ASKPEPIO_PROVISION_KIDS", PROVISION_KID)
        monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
        monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
        monkeypatch.setattr(proxy_server, "master_key", master_key)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", None)
        monkeypatch.setattr(proxy_server, "llm_router", None)

        proxy_server.app.dependency_overrides.clear()
        _runtime_config.cache_clear()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_server.app),
                base_url="http://testserver",
            ) as client:
                # 1. With redis_usage_cache=None, master-key bootstrap still succeeds
                boot: Final = await client.put(
                    f"/management/v1/askpepio/platform-admins/{ADMIN_ID}",
                    headers={
                        "Authorization": f"Bearer {master_key}",
                        "Idempotency-Key": "prod-di-op-1",
                        "X-Request-ID": "req-di-1",
                    },
                    json={"scopes": ["org.create"], "status": "active"},
                )
                assert boot.status_code == 200
                assert boot.json()["litellm_user_id"] == f"admin/{ADMIN_ID}"

                def _exchange_form() -> dict[str, str]:
                    iat: Final = int(time.time())
                    return {
                        "grant_type": GRANT_TYPE_TOKEN_EXCHANGE,
                        "client_id": "askpepio-console",
                        "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
                        "client_assertion": _sign(
                            c_priv,
                            kid=CONSOLE_KID,
                            typ=CONSOLE_CLIENT_ASSERTION_TYP,
                            claims={
                                "iss": "askpepio-console",
                                "sub": "askpepio-console",
                                "aud": "litellm-askpepio-token",
                                "iat": iat,
                                "exp": iat + 60,
                                "jti": secrets.token_hex(12),
                            },
                        ),
                        "subject_token_type": SUBJECT_TOKEN_TYPE_JWT,
                        "subject_token": _sign(
                            c_priv,
                            kid=CONSOLE_KID,
                            typ=ADMIN_SUBJECT_TOKEN_TYP,
                            claims={
                                "iss": TRUSTED_ISSUER,
                                "sub": ADMIN_ID,
                                "aud": "litellm-askpepio-exchange",
                                "client_id": "askpepio-console",
                                "sid": "sid-prod-di",
                                "scope": "org.create",
                                "target_type": "platform",
                                "target_org_id": ORG_ID,
                                "iat": iat,
                                "exp": iat + 60,
                                "jti": secrets.token_hex(12),
                            },
                        ),
                        "audience": "litellm-askpepio-management",
                        "scope": "org.create",
                    }

                # 2. With redis_usage_cache=None, /token fails closed with 503 service_unavailable
                no_redis_tok: Final = await client.post("/management/v1/askpepio/token", data=_exchange_form())
                assert no_redis_tok.status_code == 503
                assert no_redis_tok.json()["error"] == "service_unavailable"

                # 3. With redis_usage_cache wired, /token succeeds via production DI
                monkeypatch.setattr(proxy_server, "redis_usage_cache", FakeRedisUsageCache())
                ok_tok: Final = await client.post("/management/v1/askpepio/token", data=_exchange_form())
                assert ok_tok.status_code == 200, ok_tok.text
                access_token: Final = str(ok_tok.json()["access_token"])
                assert len(access_token) > 20
        finally:
            _runtime_config.cache_clear()


def _matches_where(row: Mapping[str, object], where: Mapping[str, object]) -> bool:
    for key, expected in where.items():
        if key == "OR" and isinstance(expected, Sequence):
            if not any(_matches_where(row, item) for item in expected if isinstance(item, Mapping)):
                return False
            continue
        if key == "issuer_subject" and isinstance(expected, Mapping):
            if row.get("issuer") != expected.get("issuer") or row.get("subject") != expected.get("subject"):
                return False
            continue
        if key == "caller_org_id_action_operation_id" and isinstance(expected, Mapping):
            fields: Final = ("caller", "org_id", "action", "operation_id")
            if any(row.get(f) != expected.get(f) for f in fields):
                return False
            continue
        if isinstance(expected, Mapping) and "not" in expected:
            if row.get(key) == expected["not"]:
                return False
            continue
        if row.get(key) != expected:
            return False
    return True
