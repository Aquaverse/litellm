from __future__ import annotations

import hashlib
import secrets
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI

from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    sha256_hex,
)
from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig, load_askpepio_config
from litellm.proxy.management_endpoints.askpepio.endpoints import (
    get_askpepio_auth_service,
    get_askpepio_service,
)
from litellm.proxy.management_endpoints.askpepio.endpoints import (
    router as askpepio_router,
)
from litellm.proxy.management_endpoints.askpepio.gateway_api import runtime_store
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError, AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.key_projection import project_open_sol_key
from litellm.proxy.management_endpoints.askpepio.models import (
    ADMIN_SUBJECT_TOKEN_TYP,
    CLIENT_ASSERTION_TYPE_JWT_BEARER,
    CONSOLE_CLIENT_ASSERTION_TYP,
    GRANT_TYPE_CLIENT_CREDENTIALS,
    GRANT_TYPE_TOKEN_EXCHANGE,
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
    ModelMaxBudgetEntry,
    OperationRecord,
    OrganizationCreateInput,
    OrganizationMembershipRecord,
    OrganizationRecord,
    OrganizationUpdateInput,
    PlatformAdminPutRequest,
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
    PrismaAskPepioStore,
    _json_safe,
    _to_budget,
    _to_team,
    _to_user,
    _to_verification_token,
)

TRUSTED_ISSUER: Final = "https://accounts.example.test"
CONSOLE_KID: Final = "console-v1"
PROVISION_KID: Final = "provision-v1"
BASE_NOW: Final = 1_800_000_000.0

ORG_A: Final = "11111111-1111-1111-1111-111111111111"
ORG_B: Final = "22222222-2222-2222-2222-222222222222"
TEAM_A: Final = "aaaaaaaa-1111-1111-1111-111111111111"
TEAM_B: Final = "bbbbbbbb-2222-2222-2222-222222222222"
ADMIN_1: Final = "adm11111-1111-1111-1111-111111111111"
ADMIN_2: Final = "adm22222-2222-2222-2222-222222222222"
MEMBER_A: Final = "mbr11111-1111-1111-1111-111111111111"
MEMBER_B: Final = "mbr22222-2222-2222-2222-222222222222"
INST_A: Final = "ins11111-1111-1111-1111-111111111111"
INST_B: Final = "ins22222-2222-2222-2222-222222222222"
INST_C: Final = "ins33333-3333-3333-3333-333333333333"
TEMPLATE_KEY_ID: Final = "tpl-open-sol-0001"


@dataclass(frozen=True, slots=True)
class SpendLogFixtureRow:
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


@dataclass
class RecordingCacheEvictor:
    evicted_tokens: list[str] = field(default_factory=list)
    evicted_member_quotas: list[tuple[str, str | None]] = field(default_factory=list)

    async def evict_key(self, hashed_token: str) -> None:
        self.evicted_tokens.append(hashed_token)

    async def evict_keys(self, hashed_tokens: Sequence[str]) -> None:
        self.evicted_tokens.extend(hashed_tokens)

    async def evict_member_quota(self, *, user_id: str, team_id: str | None = None) -> None:
        self.evicted_member_quotas.append((user_id, team_id))


class FakeModelCatalog:
    def __init__(
        self,
        *,
        router_models: tuple[str, ...] = ("gpt-4o", "claude-sonnet-4-5", "gemini-2.5-pro"),
        max_input_tokens: Mapping[str, int | None] | None = None,
    ) -> None:
        self.router_models: tuple[str, ...] = router_models
        self.max_input_tokens: Mapping[str, int | None] = (
            max_input_tokens
            if max_input_tokens is not None
            else MappingProxyType({"gpt-4o": 128000, "claude-sonnet-4-5": 200000, "gemini-2.5-pro": 1000000})
        )

    def list_router_models(self, *, team_id: str | None = None) -> tuple[str, ...]:
        return self.router_models

    def get_max_input_tokens(self, model_name: str, *, team_id: str | None = None) -> int | None:
        return self.max_input_tokens.get(model_name)


class FullInMemoryAskPepioStore:
    """Complete in-memory ``AskPepioStore`` backing endpoint and projection unit tests."""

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
        self.spend_logs: list[SpendLogFixtureRow] = []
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
            if row.operation_id != operation_id or row.caller != caller:
                continue
            if org_id is not None and row.org_id != org_id:
                continue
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
        if not include_budget:
            return org.model_copy(update={"litellm_budget_table": None})
        return org.model_copy(update={"litellm_budget_table": self.budgets.get(org.budget_id)})

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None:
        return self.budgets.get(budget_id)

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord:
        if data.organization_id in self.organizations:
            raise AskPepioConflictError(f"Organization {data.organization_id} already exists")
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
        budget: Final = self.budgets[existing.budget_id].model_copy(
            update={
                "max_budget": data.max_budget
                if data.max_budget is not None
                else self.budgets[existing.budget_id].max_budget,
                "tpm_limit": data.tpm_limit
                if data.tpm_limit is not None
                else self.budgets[existing.budget_id].tpm_limit,
                "rpm_limit": data.rpm_limit
                if data.rpm_limit is not None
                else self.budgets[existing.budget_id].rpm_limit,
                "updated_by": data.actor,
            }
        )
        self.budgets[budget.budget_id] = budget
        updated: Final = existing.model_copy(
            update={
                "organization_alias": data.organization_alias,
                "models": existing.models if data.models is None else data.models,
                "metadata": dict(data.metadata),
                "updated_by": data.actor,
                "litellm_budget_table": budget,
            }
        )
        self.organizations[data.organization_id] = updated
        return updated

    async def get_team(self, *, team_id: str) -> TeamRecord | None:
        return self.teams.get(team_id)

    async def upsert_team(self, data: TeamUpsertInput) -> TeamRecord:
        existing: Final = self.teams.get(data.team_id)
        if existing is not None and existing.organization_id != data.organization_id:
            raise AskPepioConflictError("Team belongs to a different organization")
        team: Final = TeamRecord(
            team_id=data.team_id,
            team_alias=data.team_alias,
            organization_id=data.organization_id,
            models=data.models if data.models is not None else (existing.models if existing else ()),
            max_budget=data.max_budget if data.max_budget is not None else (existing.max_budget if existing else None),
            tpm_limit=data.tpm_limit if data.tpm_limit is not None else (existing.tpm_limit if existing else None),
            rpm_limit=data.rpm_limit if data.rpm_limit is not None else (existing.rpm_limit if existing else None),
            tpd_limit=existing.tpd_limit if existing else None,
            max_parallel_requests=existing.max_parallel_requests if existing else None,
            model_max_budget=existing.model_max_budget if existing else {},
            metadata=(
                dict(data.metadata) if data.metadata is not None else (dict(existing.metadata) if existing else {})
            ),
        )
        self.teams[data.team_id] = team
        return team

    async def get_user(self, *, user_id: str) -> UserRecord | None:
        return self.users.get(user_id)

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord:
        existing: Final = self.users.get(data.user_id)
        user: Final = UserRecord(
            user_id=data.user_id,
            organization_id=data.organization_id
            if data.organization_id is not None
            else (existing.organization_id if existing else None),
            team_id=data.team_id if data.team_id is not None else (existing.team_id if existing else None),
            user_role=data.user_role,
            user_email=data.user_email or (existing.user_email if existing else None),
            models=data.models if data.models is not None else (existing.models if existing else ()),
            max_budget=existing.max_budget if existing else None,
            tpm_limit=existing.tpm_limit if existing else None,
            rpm_limit=existing.rpm_limit if existing else None,
            max_parallel_requests=existing.max_parallel_requests if existing else None,
            model_max_budget=existing.model_max_budget if existing else {},
            metadata=(
                dict(data.metadata) if data.metadata is not None else (dict(existing.metadata) if existing else {})
            ),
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
        row: Final = OrganizationMembershipRecord(
            user_id=user_id,
            organization_id=organization_id,
            user_role=user_role,
        )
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
        if identifier in self.tokens:
            return self.tokens[identifier]
        return next((tok for tok in self.tokens.values() if tok.key_id == identifier), None)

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
        if any(b.key_id == data.key_id for b in self.instance_bindings.values()):
            raise AskPepioConflictError("Duplicate binding key_id")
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

    def member_key_transaction(self, user_id: str) -> nullcontext[FullInMemoryAskPepioStore]:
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
        if data.token in self.tokens:
            raise AskPepioConflictError("Duplicate token hash")
        if any(tok.key_alias == data.key_alias for tok in self.tokens.values()):
            raise AskPepioConflictError("Duplicate key_alias")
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
                "organization_id": (existing.organization_id if data.organization_id is None else data.organization_id),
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
            if existing is None:
                continue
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
        seen_requests: dict[str, SpendLogFixtureRow] = {}
        for row in self.spend_logs:
            if row.organization_id != query.organization_id:
                continue
            if not (query.start_at <= row.start_time < query.end_at and row.start_time <= query.as_of):
                continue
            if row.request_id not in seen_requests:
                seen_requests[row.request_id] = row

        grouped: dict[tuple[datetime | None, datetime | None, str | None, str | None], list[int]] = {}
        has_unattributed = False
        for row in seen_requests.values():
            b_start, b_end = _bucket_bounds(row.start_time, query.start_at, query.end_at, query.bucket)
            binding = next(
                (
                    b
                    for b in self.instance_bindings.values()
                    if b.org_id == query.organization_id and b.key_id == row.api_key
                ),
                None,
            )
            member_id = binding.member_id if binding is not None else (row.user or None)
            instance_id = None if binding is None else binding.instance_id
            if member_id is None or instance_id is None:
                has_unattributed = True

            if query.group_by == "organization":
                group_key = (b_start, b_end, None, None)
            elif query.group_by == "member":
                group_key = (b_start, b_end, member_id, None)
            else:
                group_key = (b_start, b_end, member_id, instance_id)

            totals = grouped.setdefault(group_key, [0, 0])
            totals[0] += row.total_tokens
            totals[1] += 1

        def _sort_key(
            item: tuple[tuple[datetime | None, datetime | None, str | None, str | None], list[int]],
        ) -> tuple[int, str, int, str, int, str]:
            (bs, _be, mid, iid), _vals = item
            return (
                0 if bs is None else 1,
                "" if bs is None else bs.isoformat(),
                1 if mid is None else 0,
                "" if mid is None else mid,
                1 if iid is None else 0,
                "" if iid is None else iid,
            )

        sorted_items: Final = sorted(grouped.items(), key=_sort_key)
        after: Final = query.after
        remaining: Final = (
            sorted_items
            if after is None
            else [
                item
                for item in sorted_items
                if _sort_key(item) > _sort_key(((after.bucket_start, None, after.member_id, after.instance_id), []))
            ]
        )
        sliced: Final = remaining[: query.limit]
        has_more: Final = len(remaining) > query.limit
        rows: Final = tuple(
            UsageRow(
                bucket_start=bs,
                bucket_end=be,
                organization_id=query.organization_id if query.group_by == "organization" else None,
                member_id=mid,
                instance_id=iid,
                total_tokens=vals[0],
                calls=vals[1],
            )
            for (bs, be, mid, iid), vals in sliced
        )
        return UsageStoreResult(
            rows=rows,
            has_more=has_more,
            has_unattributed_rows=has_unattributed,
            report_calls=len(seen_requests),
            report_tokens=sum(row.total_tokens for row in seen_requests.values()),
        )


def _bucket_bounds(
    ts: datetime,
    start_at: datetime,
    end_at: datetime,
    bucket: Literal["2h", "24h", "window"],
) -> tuple[datetime | None, datetime | None]:
    if bucket == "window":
        return None, None
    step: Final = timedelta(hours=2) if bucket == "2h" else timedelta(hours=24)
    offset_seconds: Final = int((ts - start_at).total_seconds())
    step_seconds: Final = int(step.total_seconds())
    idx: Final = offset_seconds // step_seconds
    b_start: Final = start_at + timedelta(seconds=idx * step_seconds)
    b_end: Final = min(end_at, b_start + step)
    return b_start, b_end


@dataclass
class EndpointHarness:
    app: FastAPI
    config: AskPepioConfig
    store: FullInMemoryAskPepioStore
    replay_store: InMemoryReplayStore
    evictor: RecordingCacheEvictor
    catalog: FakeModelCatalog
    clock: FakeClock
    auth_service: AskPepioAuthService
    service: AskPepioService
    master_key: str
    console_priv: rsa.RSAPrivateKey
    provision_priv: rsa.RSAPrivateKey


@pytest.fixture(scope="module")
def endpoint_rsa_keys() -> tuple[rsa.RSAPrivateKey, bytes, rsa.RSAPrivateKey, bytes]:
    c_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    c_pem: Final = c_priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    p_priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    p_pem: Final = p_priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return c_priv, c_pem, p_priv, p_pem


@pytest.fixture()
def endpoint_harness(
    tmp_path: Path,
    endpoint_rsa_keys: tuple[rsa.RSAPrivateKey, bytes, rsa.RSAPrivateKey, bytes],
) -> Iterator[EndpointHarness]:
    c_priv, c_pem, p_priv, p_pem = endpoint_rsa_keys
    key_dir: Final = tmp_path / "keys"
    key_dir.mkdir()
    (key_dir / f"{CONSOLE_KID}.pem").write_bytes(c_pem)
    (key_dir / f"{PROVISION_KID}.pem").write_bytes(p_pem)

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
    store: Final = FullInMemoryAskPepioStore(clock=clock)
    replay_store: Final = InMemoryReplayStore()
    evictor: Final = RecordingCacheEvictor()
    catalog: Final = FakeModelCatalog()
    master_key: Final = "mk-" + secrets.token_hex(16)
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=replay_store, clock=clock)
    auth_service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)
    coordinator: Final = OperationCoordinator(store)
    service: Final = AskPepioService(
        config=config,
        store=store,
        auth_service=auth_service,
        coordinator=coordinator,
        catalog=catalog,
        cache_evictor=evictor,
        expected_master_key=master_key,
        clock=clock,
    )

    app: Final = FastAPI()
    app.include_router(askpepio_router)
    app.dependency_overrides[get_askpepio_auth_service] = lambda: auth_service
    app.dependency_overrides[get_askpepio_service] = lambda: service

    yield EndpointHarness(
        app=app,
        config=config,
        store=store,
        replay_store=replay_store,
        evictor=evictor,
        catalog=catalog,
        clock=clock,
        auth_service=auth_service,
        service=service,
        master_key=master_key,
        console_priv=c_priv,
        provision_priv=p_priv,
    )
    app.dependency_overrides.clear()


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def _headers(token: str, *, op_id: str | None = None, req_id: str | None = None) -> dict[str, str]:
    headers: dict[str, str] = {"Authorization": f"Bearer {token}"}
    if op_id is not None:
        headers["Idempotency-Key"] = op_id
    if req_id is not None:
        headers["X-Request-ID"] = req_id
    return headers


def _sign(key: rsa.RSAPrivateKey, *, kid: str, typ: str, claims: Mapping[str, object]) -> str:
    return jwt.encode(dict(claims), key, algorithm="RS256", headers={"typ": typ, "kid": kid})


async def _issue_console_token(
    client: httpx.AsyncClient,
    h: EndpointHarness,
    *,
    admin_id: str = ADMIN_1,
    sid: str = "sid-1",
    scope: str,
    org_id: str | None = None,
    target_type: str | None = None,
    target_org_id: str | None = None,
) -> str:
    iat: Final = int(h.clock())
    client_assertion: Final = _sign(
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
    )
    subject_claims: dict[str, object] = {
        "iss": TRUSTED_ISSUER,
        "sub": admin_id,
        "aud": "litellm-askpepio-exchange",
        "client_id": "askpepio-console",
        "sid": sid,
        "scope": scope,
        "iat": iat,
        "exp": iat + 60,
        "jti": secrets.token_hex(12),
    }
    if org_id is not None:
        subject_claims["org_id"] = org_id
    if target_type is not None:
        subject_claims["target_type"] = target_type
    if target_org_id is not None:
        subject_claims["target_org_id"] = target_org_id
    subject_token: Final = _sign(h.console_priv, kid=CONSOLE_KID, typ=ADMIN_SUBJECT_TOKEN_TYP, claims=subject_claims)
    resp: Final = await client.post(
        "/management/v1/askpepio/token",
        data={
            "grant_type": GRANT_TYPE_TOKEN_EXCHANGE,
            "client_id": "askpepio-console",
            "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
            "client_assertion": client_assertion,
            "subject_token_type": SUBJECT_TOKEN_TYPE_JWT,
            "subject_token": subject_token,
            "audience": "litellm-askpepio-management",
            "scope": scope,
        },
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["access_token"])


async def _issue_provision_token(
    client: httpx.AsyncClient,
    h: EndpointHarness,
    *,
    org_id: str = ORG_A,
    member_id: str = MEMBER_A,
    instance_id: str | None = INST_A,
    scope: str,
) -> str:
    iat: Final = int(h.clock())
    claims: dict[str, object] = {
        "iss": "askpepio-provision",
        "sub": "askpepio-provision",
        "aud": "litellm-askpepio-token",
        "org_id": org_id,
        "member_id": member_id,
        "scope": scope,
        "iat": iat,
        "exp": iat + 60,
        "jti": secrets.token_hex(12),
    }
    if instance_id is not None:
        claims["instance_id"] = instance_id
    assertion: Final = _sign(h.provision_priv, kid=PROVISION_KID, typ=CONSOLE_CLIENT_ASSERTION_TYP, claims=claims)
    resp: Final = await client.post(
        "/management/v1/askpepio/token",
        data={
            "grant_type": GRANT_TYPE_CLIENT_CREDENTIALS,
            "client_id": "askpepio-provision",
            "client_assertion_type": CLIENT_ASSERTION_TYPE_JWT_BEARER,
            "client_assertion": assertion,
            "scope": scope,
        },
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["access_token"])


def _seed_template_key(
    h: EndpointHarness,
    *,
    models: tuple[str, ...] = ("gpt-4o", "claude-sonnet-4-5"),
    team_id: str | None = None,
    max_budget: float | None = 50.0,
    tpm_limit: int | None = 100_000,
    rpm_limit: int | None = 100,
    tpd_limit: int | None = 1_000_000,
    max_parallel_requests: int | None = 20,
    model_max_budget: Mapping[str, float] | None = None,
    model_rpm_limit: Mapping[str, int] | None = None,
    model_tpm_limit: Mapping[str, int] | None = None,
) -> None:
    now: Final = h.store._now()
    tpl_hash: Final = sha256_hex("sk-" + secrets.token_hex(16))
    meta: dict[str, object] = {}
    if model_rpm_limit is not None:
        meta["model_rpm_limit"] = dict(model_rpm_limit)
    if model_tpm_limit is not None:
        meta["model_tpm_limit"] = dict(model_tpm_limit)
    h.store.tokens[tpl_hash] = VerificationTokenRecord(
        token=tpl_hash,
        key_id=TEMPLATE_KEY_ID,
        key_alias="open-sol-template",
        models=models,
        team_id=team_id,
        max_budget=max_budget,
        budget_duration="30d",
        tpm_limit=tpm_limit,
        rpm_limit=rpm_limit,
        tpd_limit=tpd_limit,
        max_parallel_requests=max_parallel_requests,
        model_max_budget=dict(model_max_budget or {"gpt-4o": 25.0, "claude-sonnet-4-5": 30.0}),
        allowed_cache_controls=("no-cache",),
        budget_limits=({"budget_duration": "1d", "max_budget": 10.0},),
        blocked=True,
        budget_id="shared-template-budget-do-not-copy",
        metadata={**meta, "secret_template_note": "must-not-leak"},
        created_at=now,
        updated_at=now,
    )


def _new_sk_key() -> tuple[str, str]:
    raw: Final = "sk-" + secrets.token_hex(24)
    digest: Final = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return raw, digest


class TestPlatformAdminBootstrapEndpoint:
    async def test_platform_admin_requires_master_key_rejects_bad_ids_and_revokes_on_narrow_or_disable(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        async with _client(h.app) as client:
            # 1. Missing / wrong master key -> 401
            bad_resp: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers("wrong-key", op_id="op-pa-0", req_id="req-0"),
                json={"scopes": ["org.create"], "status": "active"},
            )
            assert bad_resp.status_code == 401

            # 2. Rejects admin/-prefixed admin_id (404 at router for %2F, 400 at service guard)
            prefix_resp: Final = await client.put(
                "/management/v1/askpepio/platform-admins/admin%2Ffoo",
                headers=_headers(h.master_key, op_id="op-pa-1", req_id="req-1"),
                json={"scopes": ["org.create"], "status": "active"},
            )
            assert prefix_resp.status_code == 404
            with pytest.raises(AskPepioAuthError) as prefix_exc:
                await h.service.put_platform_admin(
                    authorization_header=f"Bearer {h.master_key}",
                    admin_id="admin/foo",
                    body=PlatformAdminPutRequest(scopes=("org.create",), status="active"),
                    idempotency_key="op-pa-1-svc",
                    x_request_id="req-1-svc",
                )
            assert prefix_exc.value.status_code == 400

            # 3. Rejects root / proxy_admin scopes -> 400 invalid_scope
            bad_scope: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="op-pa-2", req_id="req-2"),
                json={"scopes": ["proxy_admin"], "status": "active"},
            )
            assert bad_scope.status_code == 400
            assert bad_scope.json()["error"] == "invalid_scope"

            # 4. Valid bootstrap creates admin/<id> with user_email=None and active AskPepio_AdminGrant
            ok_resp: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="op-pa-3", req_id="req-3"),
                json={"scopes": ["org.create", "org.update", "team.manage"], "status": "active"},
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json()["litellm_user_id"] == f"admin/{ADMIN_1}"
            created_user: Final = h.store.users[f"admin/{ADMIN_1}"]
            assert created_user.user_email is None

            # 5. AskPepio Bearer token cannot call /platform-admins/{id}
            bearer_tok: Final = await _issue_console_token(
                client,
                h,
                scope="org.create",
                target_type="platform",
                target_org_id=ORG_A,
            )
            reject_bearer: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_2}",
                headers=_headers(bearer_tok, op_id="op-pa-4", req_id="req-4"),
                json={"scopes": ["org.create"], "status": "active"},
            )
            assert reject_bearer.status_code == 401

            # 6. Narrowing scopes revokes existing AskPepio_MgmtSession rows
            narrow_resp: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="op-pa-5", req_id="req-5"),
                json={"scopes": ["org.update"], "status": "active"},
            )
            assert narrow_resp.status_code == 200
            check_revoked: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(bearer_tok, op_id="op-org-after-narrow", req_id="req-6"),
                json={"organization_alias": "Should Fail"},
            )
            assert check_revoked.status_code == 401
            assert check_revoked.json()["error"] == "token_revoked"

            # 7. Disabling grant blocks future token exchanges
            disable_resp: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="op-pa-6", req_id="req-7"),
                json={"scopes": ["org.update"], "status": "disabled"},
            )
            assert disable_resp.status_code == 200
            assert h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_1)].status == "disabled"

    async def test_platform_admin_fails_closed_when_master_key_unset(self, endpoint_harness: EndpointHarness) -> None:
        h: Final = endpoint_harness
        no_master_service: Final = AskPepioService(
            config=h.config,
            store=h.store,
            auth_service=h.auth_service,
            coordinator=OperationCoordinator(h.store),
            catalog=h.catalog,
            cache_evictor=h.evictor,
            expected_master_key=None,
            clock=h.clock,
        )
        h.app.dependency_overrides[get_askpepio_service] = lambda: no_master_service
        async with _client(h.app) as client:
            resp: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers("any-presented-key", op_id="op-pa-fail", req_id="req-1"),
                json={"scopes": ["org.create"], "status": "active"},
            )
        assert resp.status_code == 401


class TestOrgTeamAdminAndOperationsEndpoints:
    async def test_org_create_update_idempotency_team_and_org_admin_assign_revoke(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        async with _client(h.app) as client:
            await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="op-boot", req_id="req-boot"),
                json={
                    "scopes": ["org.create", "org.update", "team.manage", "org_admin.assign"],
                    "status": "active",
                },
            )
            create_tok: Final = await _issue_console_token(
                client,
                h,
                scope="org.create",
                target_type="platform",
                target_org_id=ORG_A,
            )

            # Missing Idempotency-Key -> 400
            missing_hdr: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(create_tok),
                json={"organization_alias": "Alpha Org"},
            )
            assert missing_hdr.status_code == 400

            # org.create creates org + attached budget + metadata defaults
            created: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(create_tok, op_id="op-org-create", req_id="req-1"),
                json={"organization_alias": "Alpha Org", "models": ["gpt-4o"], "max_budget": 100.0},
            )
            assert created.status_code == 200
            assert created.json() == {
                "organization_id": ORG_A,
                "organization_alias": "Alpha Org",
                "status": "active",
                "version": 1,
                "models": ["gpt-4o"],
            }
            assert h.store.organizations[ORG_A].metadata["askpepio_provision_enabled"] is True

            # Idempotent replay with same Idempotency-Key returns cached 200
            replayed: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(create_tok, op_id="op-org-create", req_id="req-2"),
                json={"organization_alias": "Alpha Org", "models": ["gpt-4o"], "max_budget": 100.0},
            )
            assert replayed.status_code == 200
            assert replayed.json() == created.json()

            # Same Idempotency-Key with different payload -> 409
            conflict: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(create_tok, op_id="op-org-create", req_id="req-3"),
                json={"organization_alias": "Different Alias", "models": ["gpt-4o"]},
            )
            assert conflict.status_code == 409

            # New Idempotency-Key with org.create on existing org -> 409 (never overwrites)
            overwrite: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(create_tok, op_id="op-org-overwrite", req_id="req-4"),
                json={"organization_alias": "Overwrite"},
            )
            assert overwrite.status_code == 409

            # org.update increments version and updates team + non-destructive org_admin assign/revoke
            manage_tok: Final = await _issue_console_token(
                client,
                h,
                scope="org.update team.manage org_admin.assign",
                org_id=ORG_A,
            )
            updated: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}",
                headers=_headers(manage_tok, op_id="op-org-update", req_id="req-5"),
                json={"organization_alias": "Alpha Org v2", "models": ["gpt-4o", "claude-sonnet-4-5"]},
            )
            assert updated.status_code == 200
            assert updated.json()["version"] == 2

            team_resp: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/teams/{TEAM_A}",
                headers=_headers(manage_tok, op_id="op-team-1", req_id="req-6"),
                json={"team_alias": "Core Team", "models": ["gpt-4o"]},
            )
            assert team_resp.status_code == 200

            # Bootstrap ADMIN_2 as platform admin, then assign as org_admin on ORG_A (non-destructive)
            await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_2}",
                headers=_headers(h.master_key, op_id="op-boot-2", req_id="req-7a"),
                json={"scopes": ["org.update"], "status": "active"},
            )
            assign_resp: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/admins/{ADMIN_2}",
                headers=_headers(manage_tok, op_id="op-oa-1", req_id="req-7"),
                json={"action": "assign"},
            )
            assert assign_resp.status_code == 200
            assert assign_resp.json()["active"] is True
            assert h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_2)].role == "platform_admin"
            assert "org.update" in h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_2)].scopes

            # Issue an org_admin token for ADMIN_2, then revoke org_admin membership on ORG_A
            org_admin_tok: Final = await _issue_console_token(
                client,
                h,
                admin_id=ADMIN_2,
                sid="sid-oa",
                scope="usage.read",
                org_id=ORG_A,
            )
            revoke_oa: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/admins/{ADMIN_2}",
                headers=_headers(manage_tok, op_id="op-oa-2", req_id="req-8"),
                json={"action": "revoke"},
            )
            assert revoke_oa.status_code == 200
            assert revoke_oa.json()["active"] is False
            assert h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_2)].status == "active"

            # Revoked org_admin session immediately gets 401 token_revoked
            usage_after_revoke: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"},
                headers=_headers(org_admin_tok),
            )
            assert usage_after_revoke.status_code == 401
            assert usage_after_revoke.json()["error"] == "token_revoked"

            # GET /operations/{id} returns status for ADMIN_1 and 404 for ADMIN_2
            op_status: Final = await client.get(
                "/management/v1/askpepio/operations/op-org-update",
                headers=_headers(manage_tok),
            )
            assert op_status.status_code == 200
            assert op_status.json()["status"] == "succeeded"

            other_tok: Final = await _issue_console_token(
                client, h, admin_id=ADMIN_2, sid="sid-other", scope="org.update", org_id=ORG_A
            )
            op_other: Final = await client.get(
                "/management/v1/askpepio/operations/op-org-update",
                headers=_headers(other_tok),
            )
            assert op_other.status_code == 404


class TestMemberAndOpenSolProjectionEndpoints:
    async def _setup_orgs_and_team(self, h: EndpointHarness) -> None:
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_A,
                organization_alias="Org A",
                models=("gpt-4o", "claude-sonnet-4-5"),
                max_budget=40.0,
                tpm_limit=50_000,
                rpm_limit=80,
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_B,
                organization_alias="Org B",
                models=("gpt-4o",),
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.upsert_team(
            TeamUpsertInput(
                team_id=TEAM_A,
                team_alias="Team A",
                organization_id=ORG_A,
                models=("gpt-4o", "claude-sonnet-4-5"),
                max_budget=30.0,
                rpm_limit=60,
            )
        )
        await h.store.upsert_team(
            TeamUpsertInput(
                team_id=TEAM_B,
                team_alias="Team B",
                organization_id=ORG_B,
                models=("gpt-4o",),
            )
        )

    async def test_member_provision_isolates_across_orgs_and_rejects_cross_org_collision(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._setup_orgs_and_team(h)
        async with _client(h.app) as client:
            tok_a: Final = await _issue_provision_token(
                client, h, org_id=ORG_A, member_id=MEMBER_A, instance_id=None, scope="member.provision"
            )
            tok_b: Final = await _issue_provision_token(
                client, h, org_id=ORG_B, member_id=MEMBER_B, instance_id=None, scope="member.provision"
            )
            resp_a: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}",
                headers=_headers(tok_a, op_id="op-m-a", req_id="req-m-a"),
                json={"team_id": TEAM_A, "models": ["gpt-4o"], "user_email": "member@example.org"},
            )
            assert resp_a.status_code == 200
            assert h.store.users[MEMBER_A].user_email == "member@example.org"
            assert h.store.users[MEMBER_A].organization_id == ORG_A

            resp_b: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_B}/members/{MEMBER_B}",
                headers=_headers(tok_b, op_id="op-m-b", req_id="req-m-b"),
                json={"team_id": TEAM_B, "user_email": "member@example.org"},
            )
            assert resp_b.status_code == 200
            assert h.store.users[MEMBER_B].user_email == "member@example.org"
            assert h.store.users[MEMBER_B].organization_id == ORG_B

            # Cross-org member_id collision -> 409
            tok_cross: Final = await _issue_provision_token(
                client, h, org_id=ORG_B, member_id=MEMBER_A, instance_id=None, scope="member.provision"
            )
            resp_cross: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_B}/members/{MEMBER_A}",
                headers=_headers(tok_cross, op_id="op-m-cross", req_id="req-m-cross"),
                json={"team_id": None},
            )
            assert resp_cross.status_code == 409

            # Wrong team org -> 409
            resp_bad_team: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}",
                headers=_headers(tok_a, op_id="op-m-badteam", req_id="req-m-badteam"),
                json={"team_id": TEAM_B},
            )
            assert resp_bad_team.status_code == 409

    async def test_member_email_backfill_preserves_identity_and_checks_replays(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._setup_orgs_and_team(h)
        async with _client(h.app) as client:
            token: Final = await _issue_provision_token(
                client, h, org_id=ORG_A, member_id=MEMBER_A, instance_id=None, scope="member.provision"
            )
            path: Final = f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}"
            email: Final = "member@example.org"
            body: Final = {"user_email": email, "email_only": True}
            missing: Final = await client.put(path, headers=_headers(token, op_id="absent", req_id="r0"), json=body)
            assert missing.status_code == 409
            assert MEMBER_A not in h.store.users
            legacy: Final = await client.put(path, headers=_headers(token, op_id="old", req_id="r1"), json={})
            assert legacy.status_code == 200
            assert h.store.users[MEMBER_A].user_email is None
            invalid: Final = await client.put(
                path, headers=_headers(token, op_id="mixed", req_id="rx"), json={**body, "models": []}
            )
            assert invalid.status_code == 400
            await h.store.upsert_organization_membership(user_id=MEMBER_A, organization_id=ORG_A, user_role="org_admin")
            headers: Final = _headers(token, op_id="sync", req_id="r2")
            synced: Final = await client.put(path, headers=headers, json=body)
            assert synced.status_code == 200
            assert email not in synced.text
            assert h.store.users[MEMBER_A].user_email == email
            assert h.store.org_memberships[(MEMBER_A, ORG_A)].user_role == "org_admin"
            other: Final = {"email_only": True, "user_email": "other@example.org"}
            conflict: Final = await client.put(path, headers=headers, json=other)
            assert conflict.status_code == 409
            again: Final = await client.put(path, headers=_headers(token, op_id="again", req_id="r3"), json=other)
            assert again.status_code == 200
            device: Final = await client.put(
                path, headers=_headers(token, op_id="device", req_id="r4"), json={"user_email": "other@example.org"}
            )
            assert device.status_code == 200
            assert h.store.users[MEMBER_A].user_email == email

    async def test_open_sol_key_projection_strips_sensitive_fields_intersects_limits_and_rotates(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._setup_orgs_and_team(h)
        _seed_template_key(
            h,
            models=("gpt-4o", "claude-sonnet-4-5"),
            max_budget=50.0,
            tpm_limit=100_000,
            rpm_limit=100,
            tpd_limit=1_000_000,
            max_parallel_requests=20,
            model_max_budget={"gpt-4o": 25.0},
            model_rpm_limit={"gpt-4o": 40},
            model_tpm_limit={"gpt-4o": 20_000},
        )
        await h.store.upsert_user(
            UserUpsertInput(
                user_id=MEMBER_A,
                organization_id=ORG_A,
                team_id=TEAM_A,
                models=("gpt-4o",),
            )
        )
        h.store.users[MEMBER_A] = h.store.users[MEMBER_A].model_copy(
            update={"max_budget": 15.0, "rpm_limit": 30, "metadata": {"model_rpm_limit": {"gpt-4o": 15}}}
        )

        raw_1, key_id_1 = _new_sk_key()
        raw_2, key_id_2 = _new_sk_key()
        async with _client(h.app) as client:
            tok: Final = await _issue_provision_token(
                client,
                h,
                org_id=ORG_A,
                member_id=MEMBER_A,
                instance_id=INST_A,
                scope="key.provision key.inspect",
            )
            prov_1: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok, op_id="op-k-1", req_id="req-k-1"),
                json={"key": raw_1, "key_id": key_id_1, "template_ref": "open-sol", "team_id": TEAM_A},
            )
            assert prov_1.status_code == 200
            body_1: Final = prov_1.json()
            assert body_1["active"] is True
            assert body_1["models"] == ["gpt-4o"]
            assert body_1["model_configurations"] == {"gpt-4o": {"max_input_tokens": 128000}}

            stored_1: Final = h.store.tokens[key_id_1]
            assert stored_1.blocked is False
            assert stored_1.budget_id is None
            assert stored_1.key_type == "llm_api"
            assert stored_1.allowed_routes == ("llm_api_routes",)
            assert stored_1.key_alias == f"askpepio/{ORG_A[:8]}/{MEMBER_A[:8]}/{INST_A[:8]}/v1"
            assert stored_1.max_budget is None
            assert stored_1.rpm_limit is None
            assert stored_1.tpm_limit is None
            assert stored_1.model_max_budget == {}
            assert stored_1.tpd_limit == 1_000_000
            assert stored_1.metadata["model_rpm_limit"] == {"gpt-4o": 15}
            assert stored_1.metadata["model_tpm_limit"] == {"gpt-4o": 20_000}
            assert "secret_template_note" not in stored_1.metadata
            assert body_1["binding_version"] == 1
            assert body_1["status"] == "active"

            synced_member: Final = h.store.users[MEMBER_A]
            assert synced_member.max_budget == 15.0
            assert synced_member.rpm_limit == 30
            assert synced_member.tpm_limit == 50_000
            assert synced_member.metadata["askpepio_projected_quota"] is True
            tm_record: Final = h.store.team_memberships[(MEMBER_A, TEAM_A)]
            assert tm_record.budget_id is not None
            tm_budget: Final = h.store.budgets[tm_record.budget_id]
            assert tm_budget.max_budget == 15.0
            assert tm_budget.rpm_limit == 30
            assert tm_budget.tpm_limit == 50_000
            assert (MEMBER_A, TEAM_A) in h.evictor.evicted_member_quotas

            # GET inspect never returns plaintext secret
            inspect_resp: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok),
            )
            assert inspect_resp.status_code == 200
            assert "key" not in inspect_resp.json()
            assert raw_1 not in inspect_resp.text
            assert inspect_resp.json()["key_id"] == key_id_1
            assert inspect_resp.json()["binding_version"] == 1
            assert inspect_resp.json()["status"] == "active"
            assert inspect_resp.json()["member_email_missing"] is True

            # Rotating to key_id_2 increments binding_version to v2, retires v1 binding, and evicts cache
            prov_2: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok, op_id="op-k-2", req_id="req-k-2"),
                json={"key": raw_2, "key_id": key_id_2, "template_ref": "open-sol", "team_id": TEAM_A},
            )
            assert prov_2.status_code == 200
            assert prov_2.json()["binding_version"] == 2
            assert h.store.tokens[key_id_1].blocked is True
            assert key_id_1 in h.evictor.evicted_tokens
            assert h.store.tokens[key_id_2].blocked is False
            assert h.store.tokens[key_id_2].key_alias == f"askpepio/{ORG_A[:8]}/{MEMBER_A[:8]}/{INST_A[:8]}/v2"
            bindings_after_rotate: Final = await h.store.list_instance_bindings(
                org_id=ORG_A, member_id=MEMBER_A, instance_id=INST_A
            )
            assert [(b.binding_version, b.key_id, b.is_current, b.status) for b in bindings_after_rotate] == [
                (2, key_id_2, True, "active"),
                (1, key_id_1, False, "revoked"),
            ]

            # Collision: reusing key_id_2 on INST_B -> 409
            tok_b: Final = await _issue_provision_token(
                client,
                h,
                org_id=ORG_A,
                member_id=MEMBER_A,
                instance_id=INST_B,
                scope="key.provision",
            )
            collision: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_B}/key",
                headers=_headers(tok_b, op_id="op-k-coll", req_id="req-k-coll"),
                json={"key": raw_2, "key_id": key_id_2, "template_ref": "open-sol"},
            )
            assert collision.status_code == 409

    async def test_open_sol_rejects_template_team_id_empty_intersection_and_no_default_models(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._setup_orgs_and_team(h)
        await h.store.upsert_user(UserUpsertInput(user_id=MEMBER_A, organization_id=ORG_A, models=("gemini-2.5-pro",)))
        _seed_template_key(h, models=("gpt-4o",), team_id=TEAM_A)

        raw_1, key_id_1 = _new_sk_key()
        async with _client(h.app) as client:
            tok: Final = await _issue_provision_token(
                client, h, org_id=ORG_A, member_id=MEMBER_A, instance_id=INST_A, scope="key.provision"
            )
            # template.team_id != None -> 400 template_invalid_inheritance
            bad_tpl: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok, op_id="op-bad-tpl", req_id="req-1"),
                json={"key": raw_1, "key_id": key_id_1, "template_ref": "open-sol"},
            )
            assert bad_tpl.status_code == 400
            assert bad_tpl.json()["error"] == "template_invalid_inheritance"

            # Fix template team_id, now disjoint models (gpt-4o vs gemini-2.5-pro) -> 403 empty_model_intersection
            h.store.tokens.clear()
            _seed_template_key(h, models=("gpt-4o",), team_id=None)
            disjoint: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok, op_id="op-empty-int", req_id="req-2"),
                json={"key": raw_1, "key_id": key_id_1, "template_ref": "open-sol"},
            )
            assert disjoint.status_code == 403
            assert disjoint.json()["error"] == "empty_model_intersection"

            # no-default-models sentinel -> 403 empty_model_intersection
            await h.store.upsert_user(
                UserUpsertInput(user_id=MEMBER_A, organization_id=ORG_A, models=("no-default-models",))
            )
            no_def: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok, op_id="op-no-def", req_id="req-3"),
                json={"key": raw_1, "key_id": key_id_1, "template_ref": "open-sol"},
            )
            assert no_def.status_code == 403
            assert no_def.json()["error"] == "empty_model_intersection"


class TestInstanceKeyStatusSuspendAndLosslessUsageEndpoints:
    async def test_ruleset_distributes_only_effective_authorized_blocks_for_bound_member(
        self, endpoint_harness: EndpointHarness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        policy: Final = {
            "rules": {"PHONE": "block", "ID": "block", "TERM": "off"},
            "members": {MEMBER_A: {"rules": {"PHONE": "off", "EMAIL": "block"}}},
            "client_categories": ["EMAIL", "PHONE", "IP"],
            "keywords": [
                {"rule_id": "a", "term": "private", "action": "block"},
                {"rule_id": "b", "term": "masked", "action": "mask", "mandatory": True, "client_enabled": True},
                {"rule_id": "c", "term": "disabled", "action": "block", "enabled": False, "client_enabled": True},
                {"rule_id": "d", "term": "visible", "action": "block", "match": "exact", "client_enabled": True},
            ],
            "identifiers": [
                {"rule_id": "e", "prefix": "STAFF-", "digits": 4, "client_enabled": True},
                {"rule_id": "f", "prefix": "HIDDEN-", "digits": 4},
                {"rule_id": "g", "prefix": "OLD-", "digits": 3, "client_enabled": True, "enabled": False},
            ],
        }

        async def query(sql: str, org: str, resource: str) -> tuple[Mapping[str, object], ...]:
            assert (org, resource) == (ORG_A, "privacy")
            return ({"version": 7, "payload": policy},)

        h.app.dependency_overrides[runtime_store] = lambda: PrismaAskPepioStore(
            SimpleNamespace(db=SimpleNamespace(query_raw=query))
        )
        async with _client(h.app) as client:
            token: Final = await _issue_provision_token(client, h, scope="gateway.preferences")
            path: Final = (
                f"/management/v1/askpepio/organizations/{ORG_A}/gateway/instances/{INST_A}/agents/main/privacy/ruleset"
            )
            monkeypatch.delenv("ASKPEPIO_GATEWAY_V2_ENABLED", raising=False)
            assert (await client.get(path, headers=_headers(token))).status_code == 503
            monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
            assert (await client.get(path.replace(INST_A, INST_B), headers=_headers(token))).status_code == 403
            assert (await client.get(path.replace(ORG_A, ORG_B), headers=_headers(token))).status_code == 403
            response: Final = await client.get(path, headers=_headers(token))
            assert response.status_code == 200, response.text
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == {
                "schema_version": 1,
                "policy_version": 7,
                "categories": ["EMAIL"],
                "keywords": [{"term": "visible", "match": "exact"}],
                "identifiers": [{"prefix": "STAFF-", "digits": 4}],
            }

    async def _seed_org_and_admin(self, h: EndpointHarness) -> None:
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_A,
                organization_alias="Org A",
                models=("gpt-4o", "claude-sonnet-4-5"),
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.upsert_platform_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_1,
            litellm_user_id=f"admin/{ADMIN_1}",
            scopes=(),
            status="active",
        )
        await h.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_1}",
            organization_id=ORG_A,
            user_role="org_admin",
        )
        await h.store.upsert_user(UserUpsertInput(user_id=MEMBER_A, organization_id=ORG_A))

    @pytest.mark.parametrize(
        ("scope", "body", "attachment", "secret", "keyword_action", "mandatory", "blocking"),
        [
            ("user", False, False, "mask", "block", False, True),
            ("attachments", False, True, "mask", "replace", True, False),
            ("all", True, True, "block", "replace", False, True),
        ],
    )
    async def test_personal_policy_exposes_effective_rules_without_words_or_other_members(
        self,
        endpoint_harness: EndpointHarness,
        monkeypatch: pytest.MonkeyPatch,
        scope: str,
        body: bool,
        attachment: bool,
        secret: str,
        keyword_action: str,
        mandatory: bool,
        blocking: bool,
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        monkeypatch.delenv("ASKPEPIO_GATEWAY_V2_ENABLED", raising=False)
        policy: Final = {
            "scope": "all",
            "rules": {
                "EMAIL": "block",
                "SECRET": secret,
                "ACCOUNT": "replace",
                "PUBLIC_KEY": secret,
                "PRIVATE_KEY": secret,
                "IP": "off",
                "TERM": "mask",
            },
            "members": {
                MEMBER_A: {"scope": scope, "rules": {"EMAIL": "mask", "TERM": "off"}},
                MEMBER_B: {"scope": "all", "rules": {"PHONE": "block"}},
            },
            "keywords": [
                {"rule_id": "a", "term": "private", "mandatory": mandatory, "action": keyword_action},
                {"rule_id": "b", "term": "disabled", "mandatory": True, "action": "block", "enabled": False},
            ],
        }

        async def query(sql: str, org: str, resource: str) -> tuple[Mapping[str, object], ...]:
            assert org == ORG_A
            if resource == "privacy":
                return ({"version": 4, "payload": policy},)
            return ({"version": 2, "payload": {"body_opt_in": True, "attachment_opt_in": True}},)

        h.app.dependency_overrides[runtime_store] = lambda: PrismaAskPepioStore(
            SimpleNamespace(db=SimpleNamespace(query_raw=query))
        )
        async with _client(h.app) as client:
            token: Final = await _issue_provision_token(client, h, scope="gateway.preferences")
            path: Final = (
                f"/management/v1/askpepio/organizations/{ORG_A}/gateway/instances/{INST_A}/agents/main/preferences"
            )
            denied: Final = await client.get(path.replace(INST_A, INST_B), headers=_headers(token))
            assert denied.status_code == 403
            saved: Final = await client.get(path, headers=_headers(token))
            assert saved.json()["version"] == 2
            assert saved.json()["effective"] == {"body": True, "attachment": True}
            disabled: Final = await client.get(path, params={"session_only": True}, headers=_headers(token))
            assert disabled.status_code == 503
            monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
            resp: Final = await client.get(path, params={"session_only": True}, headers=_headers(token))
            assert resp.status_code == 200, resp.text
            assert resp.json() == {
                "version": 0,
                "preferences": {"body_opt_in": False, "attachment_opt_in": False},
                "policy_version": 4,
                "scope": scope,
                "effective": {"body": body, "attachment": attachment},
                "has_mandatory_keywords": mandatory,
                "has_block_rules": blocking,
                "rules": {
                    "EMAIL": "mask",
                    "PHONE": "replace",
                    "PERSON": "replace",
                    "ORGANIZATION": "replace",
                    "DATE_OF_BIRTH": "replace",
                    "ID": "replace",
                    "CARD": "replace",
                    "ADDRESS": "replace",
                    "IP": "off",
                    "OTHER_IP": "off",
                    "US_BANK_NUMBER": "replace",
                    "US_DRIVER_LICENSE": "replace",
                    "US_SSN": "replace",
                    "DE_TAX_ID": "replace",
                    "DE_SV_NUMBER": "replace",
                    "IBAN_CODE": "replace",
                    "WECHAT_ID": "replace",
                    "SECRET": secret,
                    "ACCOUNT": "mask",
                    "PUBLIC_KEY": secret,
                    "PRIVATE_KEY": secret,
                    "TERM": "mask",
                },
            }

    async def test_legacy_shared_key_cannot_be_bound_and_obsolete_routes_are_absent(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        _seed_template_key(h, models=("gpt-4o",), max_budget=25.0)
        raw_legacy, legacy_id = _new_sk_key()
        h.store.tokens[legacy_id] = VerificationTokenRecord(
            token=legacy_id,
            key_id=legacy_id,
            user_id=MEMBER_A,
            organization_id=None,
            models=("gpt-4o",),
            blocked=False,
            metadata={"legacy": True},
        )

        async with _client(h.app) as client:
            tok_a: Final = await _issue_provision_token(
                client, h, org_id=ORG_A, member_id=MEMBER_A, instance_id=INST_A, scope="key.provision"
            )
            reuse_legacy: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(tok_a, op_id="op-legacy-reject", req_id="req-1"),
                json={"key": raw_legacy, "key_id": legacy_id, "template_ref": "open-sol"},
            )
            assert reuse_legacy.status_code == 409
            assert reuse_legacy.json()["error"] == "key_id_conflict"

            old_claim: Final = await client.post(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/claim-legacy-key",
                headers=_headers(tok_a, op_id="op-old-claim", req_id="req-2"),
                json={"key_id": legacy_id},
            )
            assert old_claim.status_code == 404

            admin_tok: Final = await _issue_console_token(
                client, h, admin_id=ADMIN_1, scope="instance.manage", org_id=ORG_A
            )
            old_revoke: Final = await client.post(
                f"/management/v1/askpepio/organizations/{ORG_A}/instances/{INST_A}/revoke",
                headers=_headers(admin_tok, op_id="op-old-rev", req_id="req-3"),
                json={"member_id": MEMBER_A, "reason": "obsolete"},
            )
            assert old_revoke.status_code == 404

    async def test_instance_key_status_pause_resume_stale_fencing_and_permanent_revoke(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        _seed_template_key(h, models=("gpt-4o",), max_budget=50.0, tpm_limit=20_000, rpm_limit=40)

        raw_a1, key_a1 = _new_sk_key()
        raw_a2, key_a2 = _new_sk_key()
        raw_b1, key_b1 = _new_sk_key()

        async with _client(h.app) as client:
            prov_a: Final = await _issue_provision_token(
                client,
                h,
                org_id=ORG_A,
                member_id=MEMBER_A,
                instance_id=INST_A,
                scope="key.provision key.inspect key.status",
            )
            prov_b: Final = await _issue_provision_token(
                client,
                h,
                org_id=ORG_A,
                member_id=MEMBER_A,
                instance_id=INST_B,
                scope="key.provision key.inspect",
            )
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                    headers=_headers(prov_a, op_id="op-ks-prov-a1", req_id="req-1"),
                    json={"key": raw_a1, "key_id": key_a1, "template_ref": "open-sol"},
                )
            ).status_code == 200
            assert (
                await client.put(
                    f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_B}/key",
                    headers=_headers(prov_b, op_id="op-ks-prov-b1", req_id="req-2"),
                    json={"key": raw_b1, "key_id": key_b1, "template_ref": "open-sol"},
                )
            ).status_code == 200

            status_url: Final = (
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key/status"
            )

            # Provision token cannot permanently revoke (403 insufficient_scope)
            forbid_rev: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-forbid-rev", req_id="req-3"),
                json={"key_id": key_a1, "binding_version": 1, "status": "revoked", "reason": "force_logout"},
            )
            assert forbid_rev.status_code == 403
            assert forbid_rev.json()["error"] == "insufficient_scope"

            # Stale binding_version or wrong key_id -> 409 stale_binding_conflict
            stale_ver: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-stale-v", req_id="req-4"),
                json={"key_id": key_a1, "binding_version": 99, "status": "paused", "reason": "user_logout"},
            )
            assert stale_ver.status_code == 409
            assert stale_ver.json()["error"] == "stale_binding_conflict"

            wrong_key: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-stale-k", req_id="req-5"),
                json={"key_id": key_b1, "binding_version": 1, "status": "paused", "reason": "user_logout"},
            )
            assert wrong_key.status_code == 409
            assert wrong_key.json()["error"] == "stale_binding_conflict"

            # Normal logout pauses K1 (blocks token & evicts cache) while sibling K2 stays active
            paused: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-pause", req_id="req-6"),
                json={
                    "operation_id": "op-ks-pause",
                    "key_id": key_a1,
                    "binding_version": 1,
                    "status": "paused",
                    "reason": "user_logout",
                },
            )
            assert paused.status_code == 200
            assert paused.json()["status"] == "paused"
            assert paused.json()["blocked"] is True
            assert h.store.tokens[key_a1].blocked is True
            assert key_a1 in h.evictor.evicted_tokens
            assert h.store.tokens[key_b1].blocked is False

            inspect_paused: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(prov_a),
            )
            assert inspect_paused.status_code == 200
            assert inspect_paused.json()["status"] == "paused"
            assert inspect_paused.json()["active"] is False
            assert inspect_paused.json()["blocked"] is True

            # Re-login resumes paused K1 for cache reuse
            resumed: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-resume", req_id="req-7"),
                json={"key_id": key_a1, "binding_version": 1, "status": "active", "reason": "relogin_reuse"},
            )
            assert resumed.status_code == 200
            assert resumed.json()["status"] == "active"
            assert resumed.json()["active"] is True
            assert resumed.json()["blocked"] is False
            assert h.store.tokens[key_a1].blocked is False

            # Admin force-logout permanently revokes K1 (unrecoverable; sibling K2 unaffected)
            admin_tok: Final = await _issue_console_token(
                client, h, admin_id=ADMIN_1, scope="instance.manage", org_id=ORG_A
            )
            revoked: Final = await client.patch(
                status_url,
                headers=_headers(admin_tok, op_id="op-ks-revoke", req_id="req-8"),
                json={"key_id": key_a1, "binding_version": 1, "status": "revoked", "reason": "force_logout"},
            )
            assert revoked.status_code == 200
            assert revoked.json()["status"] == "revoked"
            assert revoked.json()["blocked"] is True
            assert h.store.tokens[key_a1].blocked is True
            assert h.store.tokens[key_a1].metadata["askpepio_revoke_reason"] == "force_logout"
            assert h.store.tokens[key_b1].blocked is False

            # Resuming permanently revoked K1 is rejected
            cannot_resume: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-noresume", req_id="req-9"),
                json={"key_id": key_a1, "binding_version": 1, "status": "active", "reason": "relogin_reuse"},
            )
            assert cannot_resume.status_code == 409
            assert cannot_resume.json()["error"] == "key_permanently_revoked"

            # Next login rotates INST_A to v2 (K1_v2) while keeping v1 in AskPepio_InstanceKeyBinding
            rotated: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_A}/key",
                headers=_headers(prov_a, op_id="op-ks-rot", req_id="req-10"),
                json={"key": raw_a2, "key_id": key_a2, "template_ref": "open-sol"},
            )
            assert rotated.status_code == 200
            assert rotated.json()["binding_version"] == 2
            assert h.store.tokens[key_a2].key_alias == f"askpepio/{ORG_A[:8]}/{MEMBER_A[:8]}/{INST_A[:8]}/v2"

            # Late logout job targeting v1 (key_a1, binding_version=1) is fenced with 409 stale_binding_conflict
            late_logout: Final = await client.patch(
                status_url,
                headers=_headers(prov_a, op_id="op-ks-late", req_id="req-11"),
                json={"key_id": key_a1, "binding_version": 1, "status": "paused", "reason": "late_logout"},
            )
            assert late_logout.status_code == 409
            assert late_logout.json()["error"] == "stale_binding_conflict"

    async def test_member_status_disable_blocks_instance_and_legacy_keys_and_preserves_paused_and_revoked(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        _seed_template_key(h, models=("gpt-4o",))
        now: Final = h.store._now()
        _raw_1, k_active = _new_sk_key()
        _raw_2, k_paused = _new_sk_key()
        _raw_3, k_rev = _new_sk_key()
        _raw_4, k_legacy = _new_sk_key()
        _raw_5, k_other_org = _new_sk_key()
        raw_new, k_new = _new_sk_key()

        h.store.tokens[k_active] = VerificationTokenRecord(
            token=k_active,
            key_id=k_active,
            user_id=MEMBER_A,
            organization_id=ORG_A,
            blocked=False,
            models=("gpt-4o",),
            metadata={"askpepio_instance_id": INST_A, "askpepio_key_status": "active"},
        )
        h.store.tokens[k_paused] = VerificationTokenRecord(
            token=k_paused,
            key_id=k_paused,
            user_id=MEMBER_A,
            organization_id=ORG_A,
            blocked=True,
            models=("gpt-4o",),
            metadata={
                "askpepio_instance_id": INST_B,
                "askpepio_key_status": "paused",
                "askpepio_pause_reason": "user_logout",
            },
        )
        h.store.instance_bindings["b-paused"] = InstanceKeyBindingRecord(
            binding_id="b-paused",
            org_id=ORG_A,
            member_id=MEMBER_A,
            instance_id=INST_B,
            key_id=k_paused,
            binding_version=1,
            is_current=True,
            status="paused",
            block_reason="user_logout",
            created_at=now,
            updated_at=now,
        )
        h.store.tokens[k_rev] = VerificationTokenRecord(
            token=k_rev,
            key_id=k_rev,
            user_id=MEMBER_A,
            organization_id=ORG_A,
            blocked=True,
            models=("gpt-4o",),
            metadata={"askpepio_instance_id": INST_C, "askpepio_revoke_reason": "stolen"},
        )
        h.store.tokens[k_legacy] = VerificationTokenRecord(
            token=k_legacy,
            key_id=k_legacy,
            user_id=MEMBER_A,
            organization_id=None,
            blocked=False,
            models=("gpt-4o",),
            metadata={"legacy": True},
        )
        h.store.tokens[k_other_org] = VerificationTokenRecord(
            token=k_other_org,
            key_id=k_other_org,
            user_id=MEMBER_A,
            organization_id=ORG_B,
            blocked=False,
            models=("gpt-4o",),
            metadata={"askpepio_instance_id": INST_C},
        )

        async with _client(h.app) as client:
            admin_tok: Final = await _issue_console_token(
                client, h, admin_id=ADMIN_1, scope="member.manage", org_id=ORG_A
            )
            dis_resp: Final = await client.patch(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/status",
                headers=_headers(admin_tok, op_id="op-ms-dis", req_id="req-1"),
                json={"status": "disabled", "reason": "offboarded"},
            )
            assert dis_resp.status_code == 200
            assert set(dis_resp.json()["affected_key_ids"]) == {k_active, k_paused, k_legacy}
            assert h.store.tokens[k_active].blocked is True
            assert h.store.tokens[k_legacy].blocked is True
            assert h.store.tokens[k_paused].metadata["askpepio_member_suspended"] is True
            assert h.store.tokens[k_other_org].blocked is False

            # Disabled member cannot provision a new key or resume a paused key
            prov_tok: Final = await _issue_provision_token(
                client,
                h,
                org_id=ORG_A,
                member_id=MEMBER_A,
                instance_id=INST_B,
                scope="key.provision key.status",
            )
            no_prov: Final = await client.put(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_B}/key",
                headers=_headers(prov_tok, op_id="op-ms-noprov", req_id="req-2"),
                json={"key": raw_new, "key_id": k_new, "template_ref": "open-sol"},
            )
            assert no_prov.status_code == 403
            assert no_prov.json()["error"] == "member_disabled"

            no_resume: Final = await client.patch(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/instances/{INST_B}/key/status",
                headers=_headers(prov_tok, op_id="op-ms-nores", req_id="req-3"),
                json={"key_id": k_paused, "binding_version": 1, "status": "active", "reason": "relogin"},
            )
            assert no_resume.status_code == 409
            assert no_resume.json()["error"] == "key_blocked_by_policy"

            # Reactivating clears suspension; only k_active unblocks (k_paused stays paused, k_rev stays revoked)
            act_resp: Final = await client.patch(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/status",
                headers=_headers(admin_tok, op_id="op-ms-act", req_id="req-4"),
                json={"status": "active", "unblock_key_ids": [k_active, k_paused, k_rev]},
            )
            assert act_resp.status_code == 200
            assert act_resp.json()["affected_key_ids"] == [k_active]
            assert h.store.tokens[k_active].blocked is False
            assert h.store.tokens[k_paused].blocked is True
            assert "askpepio_member_suspended" not in h.store.tokens[k_paused].metadata
            assert h.store.tokens[k_rev].blocked is True

    async def test_usage_cursor_rejects_different_report_and_changed_totals(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        end: Final = h.store._now()
        start: Final = end - timedelta(hours=1)
        h.store.spend_logs.extend(
            (
                SpendLogFixtureRow("r1", ORG_A, "legacy-a", start, 80, MEMBER_A),
                SpendLogFixtureRow("r2", ORG_A, "legacy-b", start, 120, MEMBER_B),
            )
        )
        path: Final = f"/management/v1/askpepio/organizations/{ORG_A}/usage"
        params: Final = {"from": start.isoformat(), "to": end.isoformat(), "group_by": "member", "limit": 1}
        async with _client(h.app) as client:
            token: Final = await _issue_console_token(client, h, scope="usage.read", org_id=ORG_A)
            headers: Final = _headers(token)
            first: Final = await client.get(path, params=params, headers=headers)
            assert first.status_code == 200, first.text
            continuation: Final = {**params, "cursor": first.json()["next_cursor"]}
            aligned: Final = await client.get(
                path, params={**params, "as_of": first.json()["as_of"], "group_by": "organization"}, headers=headers
            )
            assert aligned.status_code == 200 and aligned.json()["as_of"] == first.json()["as_of"]
            changed: Final = await client.get(
                path, params={**continuation, "as_of": start.isoformat()}, headers=headers
            )
            assert changed.status_code == 400 and changed.json()["error"] == "invalid_cursor"
            mismatch: Final = await client.get(path, params={**continuation, "group_by": "instance"}, headers=headers)
            assert mismatch.status_code == 400
            assert mismatch.json()["error"] == "invalid_cursor"
            h.store.spend_logs.append(SpendLogFixtureRow("late", ORG_A, "legacy-b", start, 10, MEMBER_B))
            stale: Final = await client.get(path, params=continuation, headers=headers)
            assert stale.status_code == 409
            assert stale.json()["error"] == "usage_snapshot_changed"

    async def test_usage_aggregation_lossless_after_key_delete_and_legacy_attribution(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        await self._seed_org_and_admin(h)
        now: Final = h.store._now()
        _r1, k_inst_deleted = _new_sk_key()
        _r2, k_legacy = _new_sk_key()
        # Historical binding persisted in AskPepio_InstanceKeyBinding even though k_inst_deleted was deleted from tokens
        h.store.instance_bindings["b-del-1"] = InstanceKeyBindingRecord(
            binding_id="b-del-1",
            org_id=ORG_A,
            member_id=MEMBER_A,
            instance_id=INST_A,
            key_id=k_inst_deleted,
            binding_version=1,
            is_current=True,
            status="revoked",
            block_reason="deleted",
            created_at=now,
            updated_at=now,
        )
        t0: Final = datetime.fromtimestamp(BASE_NOW - 7200, tz=timezone.utc)
        h.store.spend_logs.extend(
            (
                SpendLogFixtureRow("req-1", ORG_A, k_inst_deleted, t0 + timedelta(minutes=10), 120, MEMBER_A),
                SpendLogFixtureRow("req-1", ORG_A, k_inst_deleted, t0 + timedelta(minutes=10), 120, MEMBER_A),
                SpendLogFixtureRow("req-2", ORG_A, k_legacy, t0 + timedelta(minutes=20), 80, MEMBER_B),
                SpendLogFixtureRow("req-3", ORG_A, "unlinked-hash", t0 + timedelta(minutes=30), 50, ""),
                SpendLogFixtureRow("req-other", ORG_B, k_inst_deleted, t0 + timedelta(minutes=15), 999, MEMBER_A),
            )
        )

        async with _client(h.app) as client:
            admin_tok: Final = await _issue_console_token(client, h, admin_id=ADMIN_1, scope="usage.read", org_id=ORG_A)
            # > 30 days rejected with 400
            too_wide: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={
                    "from": t0.isoformat(),
                    "to": (t0 + timedelta(days=31)).isoformat(),
                },
                headers=_headers(admin_tok),
            )
            assert too_wide.status_code == 400

            page_1: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={
                    "from": t0.isoformat(),
                    "to": (t0 + timedelta(hours=24)).isoformat(),
                    "bucket": "window",
                    "group_by": "instance",
                    "limit": 2,
                },
                headers=_headers(admin_tok),
            )
            assert page_1.status_code == 200
            p1: Final = page_1.json()
            assert p1["coverage"] == "partial"
            assert len(p1["rows"]) == 2
            assert p1["next_cursor"] is not None

            page_2: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={
                    "from": t0.isoformat(),
                    "to": (t0 + timedelta(hours=24)).isoformat(),
                    "bucket": "window",
                    "group_by": "instance",
                    "limit": 2,
                    "cursor": p1["next_cursor"],
                },
                headers=_headers(admin_tok),
            )
            assert page_2.status_code == 200
            p2: Final = page_2.json()
            assert p2["as_of"] == p1["as_of"]
            assert p2["next_cursor"] is None
            assert p2["coverage"] == "partial"

            all_rows: Final = [*p1["rows"], *p2["rows"]]
            assert {(r["member_id"], r["instance_id"], r["total_tokens"], r["calls"]) for r in all_rows} == {
                (MEMBER_A, INST_A, 120, 1),
                (MEMBER_B, None, 80, 1),
                (None, None, 50, 1),
            }


class TestAdditionalGateCoverage:
    async def test_platform_admin_reuses_same_idempotency_key_across_different_admin_ids(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        async with _client(h.app) as client:
            resp_1: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_1}",
                headers=_headers(h.master_key, op_id="shared-op-id", req_id="req-1"),
                json={"scopes": ["org.create"], "status": "active"},
            )
            resp_2: Final = await client.put(
                f"/management/v1/askpepio/platform-admins/{ADMIN_2}",
                headers=_headers(h.master_key, op_id="shared-op-id", req_id="req-2"),
                json={"scopes": ["org.update"], "status": "active"},
            )
            assert resp_1.status_code == 200
            assert resp_2.status_code == 200
            assert resp_1.json()["admin_id"] == ADMIN_1
            assert resp_2.json()["admin_id"] == ADMIN_2
            assert h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_1)].scopes == ("org.create",)
            assert h.store.admin_grants[(TRUSTED_ISSUER, ADMIN_2)].scopes == ("org.update",)

    async def test_org_admin_polls_operation_status_for_session_org_id(self, endpoint_harness: EndpointHarness) -> None:
        h: Final = endpoint_harness
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_A,
                organization_alias="Org A",
                models=("gpt-4o",),
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_B,
                organization_alias="Org B",
                models=("gpt-4o",),
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.upsert_platform_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_1,
            litellm_user_id=f"admin/{ADMIN_1}",
            scopes=(),
            status="active",
        )
        await h.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_1}",
            organization_id=ORG_A,
            user_role="org_admin",
        )
        await h.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_1}",
            organization_id=ORG_B,
            user_role="org_admin",
        )
        await h.store.upsert_user(UserUpsertInput(user_id=MEMBER_A, organization_id=ORG_A))

        async with _client(h.app) as client:
            tok_org_a: Final = await _issue_console_token(
                client,
                h,
                admin_id=ADMIN_1,
                sid="sid-oa-a",
                scope="member.manage",
                org_id=ORG_A,
            )
            tok_org_b: Final = await _issue_console_token(
                client,
                h,
                admin_id=ADMIN_1,
                sid="sid-oa-b",
                scope="member.manage",
                org_id=ORG_B,
            )
            susp_resp: Final = await client.patch(
                f"/management/v1/askpepio/organizations/{ORG_A}/members/{MEMBER_A}/status",
                headers=_headers(tok_org_a, op_id="op-oa-poll-1", req_id="req-poll-1"),
                json={"status": "disabled", "reason": "audit"},
            )
            assert susp_resp.status_code == 200

            poll_a: Final = await client.get(
                "/management/v1/askpepio/operations/op-oa-poll-1",
                headers=_headers(tok_org_a),
            )
            assert poll_a.status_code == 200
            assert poll_a.json()["org_id"] == ORG_A
            assert poll_a.json()["status"] == "succeeded"

            poll_b: Final = await client.get(
                "/management/v1/askpepio/operations/op-oa-poll-1",
                headers=_headers(tok_org_b),
            )
            assert poll_b.status_code == 404

    async def test_budget_config_model_max_budget_round_trip_and_projection(
        self, endpoint_harness: EndpointHarness
    ) -> None:
        h: Final = endpoint_harness
        budget_row: Final = _to_budget(
            {
                "budget_id": "b-cfg-1",
                "model_max_budget": {
                    "gpt-4o": {"budget_limit": 12.0, "time_period": "7d", "rpm_limit": 70},
                    "claude-sonnet-4-5": 40.0,
                },
            }
        )
        team_row: Final = _to_team(
            {
                "team_id": TEAM_A,
                "organization_id": ORG_A,
                "models": ["gpt-4o", "claude-sonnet-4-5"],
                "model_max_budget": {"gpt-4o": {"max_budget": 8.0, "budget_duration": "1d", "tpm_limit": 5000}},
            }
        )
        user_row: Final = _to_user(
            {
                "user_id": MEMBER_A,
                "organization_id": ORG_A,
                "models": ["gpt-4o", "claude-sonnet-4-5"],
                "model_max_budget": {"gpt-4o": {"max_budget": 15.0, "budget_duration": "30d", "rpm_limit": 50}},
            }
        )
        vt_row: Final = _to_verification_token(
            {
                "token": TEMPLATE_KEY_ID,
                "key_id": TEMPLATE_KEY_ID,
                "models": ["gpt-4o", "claude-sonnet-4-5"],
                "model_max_budget": {"gpt-4o": 20.0, "claude-sonnet-4-5": {"budget_limit": 18.0, "time_period": "14d"}},
            }
        )
        assert isinstance(budget_row.model_max_budget, Mapping)
        assert isinstance(budget_row.model_max_budget["gpt-4o"], ModelMaxBudgetEntry)
        assert budget_row.model_max_budget["gpt-4o"].max_budget == 12.0
        assert budget_row.model_max_budget["gpt-4o"].budget_duration == "7d"

        encoded: Final = _json_safe({"gpt-4o": vt_row.model_max_budget["claude-sonnet-4-5"]})
        assert encoded == {"gpt-4o": {"max_budget": 18.0, "budget_duration": "14d"}}

        h.store.tokens[TEMPLATE_KEY_ID] = vt_row
        org_row: Final = OrganizationRecord(
            organization_id=ORG_A,
            organization_alias="Org A",
            budget_id=budget_row.budget_id,
            models=("gpt-4o", "claude-sonnet-4-5"),
            litellm_budget_table=budget_row,
        )
        projected: Final = await project_open_sol_key(
            template_ref="open-sol",
            config=h.config,
            store=h.store,
            catalog=h.catalog,
            org=org_row,
            user=user_row,
            team=team_row,
        )
        gpt_entry: Final = projected.model_max_budget["gpt-4o"]
        assert isinstance(gpt_entry, ModelMaxBudgetEntry)
        assert gpt_entry.max_budget == 8.0
        assert gpt_entry.budget_duration == "1d"
        assert gpt_entry.tpm_limit == 5000
        assert gpt_entry.rpm_limit == 50
        claude_entry: Final = projected.model_max_budget["claude-sonnet-4-5"]
        assert isinstance(claude_entry, ModelMaxBudgetEntry)
        assert claude_entry.max_budget == 18.0
        assert claude_entry.budget_duration == "14d"

    async def test_usage_2h_24h_buckets_member_org_grouping(self, endpoint_harness: EndpointHarness) -> None:
        h: Final = endpoint_harness
        await h.store.create_organization_with_budget(
            OrganizationCreateInput(
                organization_id=ORG_A,
                organization_alias="Org A",
                models=("gpt-4o",),
                metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
                actor="setup",
            )
        )
        await h.store.upsert_platform_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_1,
            litellm_user_id=f"admin/{ADMIN_1}",
            scopes=(),
            status="active",
        )
        await h.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_1}",
            organization_id=ORG_A,
            user_role="org_admin",
        )
        _r1, k1 = _new_sk_key()
        now: Final = h.store._now()
        h.store.instance_bindings["b-usage-1"] = InstanceKeyBindingRecord(
            binding_id="b-usage-1",
            org_id=ORG_A,
            member_id=MEMBER_A,
            instance_id=INST_A,
            key_id=k1,
            binding_version=1,
            is_current=True,
            status="active",
            created_at=now,
            updated_at=now,
        )
        t0: Final = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        h.store.spend_logs.extend(
            (
                SpendLogFixtureRow("r-1", ORG_A, k1, t0 + timedelta(minutes=15), 40, MEMBER_A),
                SpendLogFixtureRow("r-2", ORG_A, k1, t0 + timedelta(hours=3, minutes=10), 60, MEMBER_A),
            )
        )

        async with _client(h.app) as client:
            admin_tok: Final = await _issue_console_token(client, h, admin_id=ADMIN_1, scope="usage.read", org_id=ORG_A)
            resp_2h_member: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={
                    "from": t0.isoformat(),
                    "to": (t0 + timedelta(hours=6)).isoformat(),
                    "bucket": "2h",
                    "group_by": "member",
                },
                headers=_headers(admin_tok),
            )
            assert resp_2h_member.status_code == 200
            rows_2h: Final = resp_2h_member.json()["rows"]
            assert len(rows_2h) == 2
            assert rows_2h[0]["member_id"] == MEMBER_A
            assert rows_2h[0]["instance_id"] is None
            assert rows_2h[0]["total_tokens"] == 40
            assert rows_2h[1]["total_tokens"] == 60

            resp_24h_org: Final = await client.get(
                f"/management/v1/askpepio/organizations/{ORG_A}/usage",
                params={
                    "from": t0.isoformat(),
                    "to": (t0 + timedelta(hours=24)).isoformat(),
                    "bucket": "24h",
                    "group_by": "organization",
                },
                headers=_headers(admin_tok),
            )
            assert resp_24h_org.status_code == 200
            rows_24h: Final = resp_24h_org.json()["rows"]
            assert len(rows_24h) == 1
            assert rows_24h[0]["organization_id"] == ORG_A
            assert rows_24h[0]["member_id"] is None
            assert rows_24h[0]["instance_id"] is None
            assert rows_24h[0]["total_tokens"] == 100
            assert rows_24h[0]["calls"] == 2

    async def test_prisma_store_admin_grant_unique_violation_handling(self) -> None:
        from prisma.errors import UniqueViolationError

        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        existing_row: Final = {
            "grant_id": "grant-race-1",
            "issuer": TRUSTED_ISSUER,
            "subject": ADMIN_1,
            "litellm_user_id": f"admin/{ADMIN_1}",
            "role": "platform_admin",
            "scopes": ["org.create"],
            "status": "active",
            "created_at": now,
            "updated_at": now,
        }

        class FakeAdminGrantTable:
            def __init__(self, *, return_existing_on_retry: bool) -> None:
                self._find_calls: int = 0
                self._return_existing_on_retry: Final = return_existing_on_retry

            async def find_unique(self, *, where: Mapping[str, object]) -> Mapping[str, object] | None:
                self._find_calls += 1
                if self._find_calls >= 2 and self._return_existing_on_retry:
                    return existing_row
                return None

            async def create(self, *, data: Mapping[str, object]) -> Mapping[str, object]:
                raise UniqueViolationError({"message": "duplicate", "error_code": "P2002"})

            async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> Mapping[str, object]:
                return {**existing_row, **data}

        class FakeDb:
            def __init__(self, *, return_existing_on_retry: bool) -> None:
                self.askpepio_admingrant: Final = FakeAdminGrantTable(return_existing_on_retry=return_existing_on_retry)

        class FakePrismaClient:
            def __init__(self, *, return_existing_on_retry: bool) -> None:
                self.db: Final = FakeDb(return_existing_on_retry=return_existing_on_retry)

        store_retry: Final = PrismaAskPepioStore(
            FakePrismaClient(return_existing_on_retry=True)  # pyright: ignore[reportArgumentType]  # minimal test stub
        )
        updated_grant: Final = await store_retry.upsert_platform_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_1,
            litellm_user_id=f"admin/{ADMIN_1}",
            scopes=("org.update",),
            status="active",
        )
        assert updated_grant.grant_id == "grant-race-1"
        assert updated_grant.scopes == ("org.update",)

        ensured_grant: Final = await store_retry.ensure_org_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_1,
            litellm_user_id=f"admin/{ADMIN_1}",
        )
        assert ensured_grant.grant_id == "grant-race-1"

        store_conflict: Final = PrismaAskPepioStore(
            FakePrismaClient(return_existing_on_retry=False)  # pyright: ignore[reportArgumentType]  # minimal test stub
        )
        with pytest.raises(AskPepioConflictError, match="Admin grant conflict"):
            await store_conflict.upsert_platform_admin_grant(
                issuer=TRUSTED_ISSUER,
                subject=ADMIN_1,
                litellm_user_id=f"admin/{ADMIN_1}",
                scopes=("org.update",),
                status="active",
            )
        with pytest.raises(AskPepioConflictError, match="Admin grant conflict"):
            await store_conflict.ensure_org_admin_grant(
                issuer=TRUSTED_ISSUER,
                subject=ADMIN_1,
                litellm_user_id=f"admin/{ADMIN_1}",
            )
