"""Regression tests for AskPepio Enterprise v1 boundary, persistence, and isolation invariants."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from starlette.requests import Request

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import RateLimitType
from litellm.models.budget import LiteLLM_BudgetTable
from litellm.models.team import LiteLLM_TeamTable
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import AuthObject, cache_key_object, common_checks
from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    sha256_hex,
)
from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig
from litellm.proxy.management_endpoints.askpepio.endpoints import (
    get_askpepio_auth_service,
    get_askpepio_service,
)
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError, AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.key_projection import (
    ModelCatalogProvider,
    gateway_models,
    permitted_models,
    project_open_sol_key,
)
from litellm.proxy.management_endpoints.askpepio.models import (
    ADMIN_SUBJECT_TOKEN_TYP,
    CONSOLE_CLIENT_ASSERTION_TYP,
    AdminGrantRecord,
    AuthenticatedMgmtCaller,
    BudgetRecord,
    InstanceKeyBindingCreateInput,
    InstanceKeyBindingRecord,
    InstanceKeyBindingUpdateInput,
    InstanceKeyProvisionRequest,
    InstanceKeyStatusPatchRequest,
    MemberQuotaSyncInput,
    OrganizationCreateInput,
    OrganizationPutRequest,
    OrganizationRecord,
    TeamMembershipRecord,
    TeamRecord,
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
    PrismaAskPepioStore,
)
from litellm.proxy.utils import InternalUsageCache, ProxyLogging
from litellm.types.utils import ModelResponse, Usage

BASE_NOW: Final = 1_800_000_000.0
TRUSTED_ISSUER: Final = "https://accounts.example.test"
CONSOLE_KID: Final = "console-v1"
PROVISION_KID: Final = "provision-v1"
ORG_A: Final = "11111111-1111-1111-1111-111111111111"
ORG_B: Final = "22222222-2222-2222-2222-222222222222"
ADMIN_ID: Final = "adm11111-1111-1111-1111-111111111111"
MEMBER_ID: Final = "mbr11111-1111-1111-1111-111111111111"
INSTANCE_ID: Final = "ins11111-1111-1111-1111-111111111111"
TEMPLATE_KEY_ID: Final = "tpl-open-sol-reg-001"


class _FakeClock:
    def __init__(self, initial: float = BASE_NOW) -> None:
        self.now: float = initial

    def __call__(self) -> float:
        return self.now


@dataclass
class _InMemoryReplayStore:
    claimed: set[str] = field(default_factory=set)  # mutable-ok: in-memory test double

    async def claim_jti(self, cache_key: str, ttl_seconds: int) -> bool:
        if cache_key in self.claimed:
            return False
        self.claimed.add(cache_key)
        return True


@dataclass
class _RecordingEvictor:
    evicted: list[str] = field(default_factory=list)  # mutable-ok: in-memory test double
    evicted_members: list[tuple[str, str | None]] = field(default_factory=list)  # mutable-ok: in-memory test double

    async def evict_key(self, hashed_token: str) -> None:
        self.evicted.append(hashed_token)

    async def evict_keys(self, hashed_tokens: Sequence[str]) -> None:
        self.evicted.extend(hashed_tokens)

    async def evict_member_quota(self, *, user_id: str, team_id: str | None = None) -> None:
        self.evicted_members.append((user_id, team_id))


class _CatalogStub(ModelCatalogProvider):
    def __init__(self, *, router_models: tuple[str, ...] = ("gpt-4o", "claude-sonnet-4-5")) -> None:
        self._router_models: Final = router_models

    def list_router_models(self, *, team_id: str | None = None) -> tuple[str, ...]:
        return self._router_models

    def get_max_input_tokens(self, model_name: str, *, team_id: str | None = None) -> int | None:
        return {"gpt-4o": 128000, "claude-sonnet-4-5": 200000}.get(model_name)


def test_gateway_expands_only_deployed_provider_chat_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(litellm.models_by_provider, "first", ("nested/chat", "first/direct", "embed", "other", "*"))
    monkeypatch.setitem(litellm.models_by_provider, "second", ("second/chat", "ft:tuned", "regular"))
    monkeypatch.setitem(litellm.models_by_provider, "absent", ("absent/chat",))
    for name in ("first/nested/chat", "first/direct", "second/chat", "ft:tuned", "regular", "absent/chat"):
        monkeypatch.setitem(litellm.model_cost, name, {"mode": "chat"})
    monkeypatch.setitem(litellm.model_cost, "first/embed", {"mode": "embedding"})
    monkeypatch.setitem(litellm.model_cost, "first/other", {"mode": "chat", "supported_endpoints": ["/v1/responses"]})
    catalog: Final = _CatalogStub(
        router_models=("manual", "first/*", "second/*", "first/direct", "unknown/*", "unknown/custom", "*")
    )
    names: Final = gateway_models(catalog)
    assert names == ("manual", "first/direct", "unknown/custom", "first/nested/chat", "second/chat", "second/regular")
    assert permitted_models(names, ("first/*",), ("second/*", "first/direct")) == ("first/direct",)


def _make_config(
    *,
    console_pub: rsa.RSAPublicKey | None = None,
    provision_pub: rsa.RSAPublicKey | None = None,
) -> AskPepioConfig:
    console_keys: Final = (
        MappingProxyType({CONSOLE_KID: console_pub}) if console_pub is not None else MappingProxyType({})
    )
    provision_keys: Final = (
        MappingProxyType({PROVISION_KID: provision_pub}) if provision_pub is not None else MappingProxyType({})
    )
    return AskPepioConfig(
        enabled=True,
        trusted_issuer=TRUSTED_ISSUER,
        token_audience="litellm-askpepio-token",
        exchange_audience="litellm-askpepio-exchange",
        management_audience="litellm-askpepio-management",
        revoke_audience="litellm-askpepio-revoke",
        console_client_id="askpepio-console",
        provision_client_id="askpepio-provision",
        console_kids=frozenset({CONSOLE_KID}),
        provision_kids=frozenset({PROVISION_KID}),
        public_key_dir=Path("/tmp"),
        jwt_algorithm="RS256",
        assertion_ttl_seconds=60,
        access_token_ttl_seconds=300,
        clock_skew_seconds=10,
        template_key_id=TEMPLATE_KEY_ID,
        console_public_keys=console_keys,
        provision_public_keys=provision_keys,
    )


class _PrismaTableStub:
    """In-memory Prisma table stub that validates every query via Prisma's QueryBuilder."""

    def __init__(
        self,
        model: type[object],
        pk_field: str,
        *,
        budget_table: _PrismaTableStub | None = None,
    ) -> None:
        self._model: Final = model
        self._pk_field: Final = pk_field
        self._budget_table: Final = budget_table
        self.rows: dict[str, Mapping[str, object]] = {}  # mutable-ok: in-memory table double
        self._seq: int = 0

    def _validate_builder(self, method: str, arguments: Mapping[str, object]) -> None:
        from prisma.builder import QueryBuilder  # noqa: PLC0415  # avoid module-level prisma import

        _ = QueryBuilder(
            method=method,
            model=self._model,  # pyright: ignore[reportArgumentType]  # test stub validates Prisma query shape
            arguments=dict(arguments),
        ).build()

    def _attach_relations(
        self, row: Mapping[str, object], include: Mapping[str, object] | None
    ) -> Mapping[str, object]:
        if include and include.get("litellm_budget_table") and self._budget_table is not None:
            budget_id: Final = row.get("budget_id")
            if isinstance(budget_id, str) and budget_id in self._budget_table.rows:
                return MappingProxyType({**row, "litellm_budget_table": dict(self._budget_table.rows[budget_id])})
        return row

    async def find_unique(
        self, *, where: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> Mapping[str, object] | None:
        self._validate_builder("find_unique", {"where": dict(where), **({"include": dict(include)} if include else {})})
        for row in self.rows.values():
            if _matches_where(row, where):
                return self._attach_relations(dict(row), include)
        return None

    async def find_first(self, *, where: Mapping[str, object]) -> Mapping[str, object] | None:
        self._validate_builder("find_first", {"where": dict(where)})
        for row in self.rows.values():
            if _matches_where(row, where):
                return dict(row)
        return None

    async def find_many(
        self, *, where: Mapping[str, object], order: Mapping[str, str] | None = None
    ) -> tuple[Mapping[str, object], ...]:
        self._validate_builder("find_many", {"where": dict(where), **({"order": dict(order)} if order else {})})
        matched: Final = [dict(row) for row in self.rows.values() if _matches_where(row, where)]
        if order:
            for field_name, direction in reversed(tuple(order.items())):
                matched.sort(
                    key=lambda row, fname=field_name: (
                        0 if isinstance(row.get(fname), (int, float)) else 1,
                        float(row[fname])
                        if isinstance(row.get(fname), (int, float)) and not isinstance(row.get(fname), bool)
                        else str(row.get(fname) or ""),
                    ),
                    reverse=direction.lower() == "desc",
                )
        return tuple(matched)

    async def create(
        self, *, data: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> Mapping[str, object]:
        self._validate_builder("create", {"data": dict(data), **({"include": dict(include)} if include else {})})
        self._seq += 1
        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        pk: Final = str(data.get(self._pk_field) or f"gen-{self._seq}")
        row: Final[Mapping[str, object]] = MappingProxyType(
            {
                "created_at": now,
                "updated_at": now,
                "models": [],
                "metadata": "{}",
                "model_max_budget": "{}",
                "allowed_cache_controls": [],
                "allowed_routes": [],
                **dict(data),
                self._pk_field: pk,
            }
        )
        storage_key: Final = pk if pk not in self.rows else f"{pk}#{self._seq}"
        self.rows[storage_key] = row
        return row

    async def update(
        self,
        *,
        where: Mapping[str, object],
        data: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> Mapping[str, object] | None:
        self._validate_builder(
            "update",
            {"where": dict(where), "data": dict(data), **({"include": dict(include)} if include else {})},
        )
        for pk, row in self.rows.items():
            if _matches_where(row, where):
                updated: Final[Mapping[str, object]] = MappingProxyType({**row, **dict(data)})
                self.rows[pk] = updated
                return updated
        return None

    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        self._validate_builder("update_many", {"where": dict(where), "data": dict(data)})
        matched: Final = tuple(pk for pk, row in self.rows.items() if _matches_where(row, where))
        for pk in matched:
            self.rows[pk] = MappingProxyType({**self.rows[pk], **dict(data)})
        return len(matched)

    async def delete(self, *, where: Mapping[str, object]) -> Mapping[str, object] | None:
        self._validate_builder("delete", {"where": dict(where)})
        for pk, row in tuple(self.rows.items()):
            if _matches_where(row, where):
                return self.rows.pop(pk)
        return None


def _matches_where(row: Mapping[str, object], where: Mapping[str, object]) -> bool:
    for key, expected in where.items():
        if isinstance(expected, Mapping):
            if not all(row.get(sub_k) == sub_v for sub_k, sub_v in expected.items()):
                return False
        elif row.get(key) != expected:
            return False
    return True


class _PrismaDbStub:
    def __init__(self) -> None:
        from prisma.models import (  # noqa: PLC0415  # avoid module-level prisma import
            AskPepio_AdminGrant,
            AskPepio_InstanceKeyBinding,
            AskPepio_MgmtSession,
            AskPepio_Operation,
            LiteLLM_BudgetTable,
            LiteLLM_OrganizationMembership,
            LiteLLM_OrganizationTable,
            LiteLLM_TeamMembership,
            LiteLLM_TeamTable,
            LiteLLM_UserTable,
            LiteLLM_VerificationToken,
        )

        self.askpepio_admingrant: Final = _PrismaTableStub(AskPepio_AdminGrant, "grant_id")
        self.askpepio_instancekeybinding: Final = _PrismaTableStub(AskPepio_InstanceKeyBinding, "binding_id")
        self.askpepio_mgmtsession: Final = _PrismaTableStub(AskPepio_MgmtSession, "token_hash")
        self.askpepio_operation: Final = _PrismaTableStub(AskPepio_Operation, "id")
        self.litellm_budgettable: Final = _PrismaTableStub(LiteLLM_BudgetTable, "budget_id")
        self.litellm_organizationtable: Final = _PrismaTableStub(
            LiteLLM_OrganizationTable,
            "organization_id",
            budget_table=self.litellm_budgettable,
        )
        self.litellm_teamtable: Final = _PrismaTableStub(LiteLLM_TeamTable, "team_id")
        self.litellm_usertable: Final = _PrismaTableStub(LiteLLM_UserTable, "user_id")
        self.litellm_organizationmembership: Final = _PrismaTableStub(LiteLLM_OrganizationMembership, "user_id")
        self.litellm_teammembership: Final = _PrismaTableStub(
            LiteLLM_TeamMembership,
            "user_id",
            budget_table=self.litellm_budgettable,
        )
        self.litellm_verificationtoken: Final = _PrismaTableStub(LiteLLM_VerificationToken, "token")

    def tx(self) -> nullcontext[_PrismaDbStub]:
        return nullcontext(self)

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        return ()


class _PrismaClientStub:
    def __init__(self) -> None:
        self.db: Final = _PrismaDbStub()


class _MinimalInMemoryStore:
    """In-memory AskPepioStore supporting regression checks on auth, operations, and org races."""

    def __init__(self, *, clock: _FakeClock, fail_org_create_conflict: bool = False) -> None:
        self._clock: Final = clock
        self._fail_org_create_conflict: Final = fail_org_create_conflict
        self.admin_grants: dict[tuple[str, str], AdminGrantRecord] = {}  # mutable-ok: in-memory store double
        self.sessions: dict[str, object] = {}  # mutable-ok: in-memory store double
        self.operations: dict[tuple[str, str, str, str], object] = {}  # mutable-ok: in-memory store double
        self.budgets: dict[str, BudgetRecord] = {}  # mutable-ok: in-memory store double
        self.organizations: dict[str, OrganizationRecord] = {}  # mutable-ok: in-memory store double
        self.users: dict[str, UserRecord] = {}  # mutable-ok: in-memory store double
        self.team_memberships: dict[tuple[str, str], TeamMembershipRecord] = {}  # mutable-ok: in-memory store double
        self.tokens: dict[str, VerificationTokenRecord] = {}  # mutable-ok: in-memory store double
        self.instance_bindings: dict[str, InstanceKeyBindingRecord] = {}  # mutable-ok: in-memory store double
        self._seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc)

    async def get_admin_grant_by_issuer_subject(self, *, issuer: str, subject: str) -> AdminGrantRecord | None:
        return self.admin_grants.get((issuer, subject))

    async def get_admin_grant_by_user_id(self, *, litellm_user_id: str) -> AdminGrantRecord | None:
        return None

    async def upsert_platform_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str],
        status: str,
    ) -> AdminGrantRecord:
        raise NotImplementedError

    async def ensure_org_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str] | None = None,
    ) -> AdminGrantRecord:
        raise NotImplementedError

    async def create_mgmt_session(self, session: object) -> object:
        raise NotImplementedError

    async def get_mgmt_session_by_token_hash(self, *, token_hash: str) -> object | None:
        return self.sessions.get(token_hash)

    async def is_sid_revoked(self, *, issuer: str, subject: str, sid: str) -> bool:
        return False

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
        return 0

    async def revoke_sessions_for_user(self, *, litellm_user_id: str, now: datetime) -> int:
        return 0

    async def revoke_sessions_for_user_org(self, *, litellm_user_id: str, org_id: str, now: datetime) -> int:
        return 0

    async def get_operation(self, *, caller: str, org_id: str, action: str, operation_id: str) -> object | None:
        return self.operations.get((caller, org_id, action, operation_id))

    async def find_operation_by_id_for_caller(
        self, *, operation_id: str, caller: str, org_id: str | None = None
    ) -> object | None:
        for key, rec in self.operations.items():
            rec_caller, rec_org_id, _action, rec_op_id = key
            if rec_op_id != operation_id or rec_caller != caller:
                continue
            if org_id is not None and rec_org_id != org_id:
                continue
            return rec
        return None

    async def create_pending_operation(
        self,
        *,
        caller: str,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> tuple[object, bool]:
        from litellm.proxy.management_endpoints.askpepio.models import OperationRecord

        key: Final = (caller, org_id, action, operation_id)
        existing: Final = self.operations.get(key)
        if existing is not None:
            return existing, False
        now: Final = self._now()
        created: Final = OperationRecord(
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
        self.operations[key] = created
        return created, True

    async def complete_operation(
        self,
        *,
        operation_pk: str,
        status: str,
        http_status: int,
        response_summary: Mapping[str, object] | None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> object:
        from litellm.proxy.management_endpoints.askpepio.models import OperationRecord

        for key, raw_rec in self.operations.items():
            if isinstance(raw_rec, OperationRecord) and raw_rec.id == operation_pk:
                updated: Final = raw_rec.model_copy(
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
        raise KeyError(operation_pk)

    async def get_organization(self, *, organization_id: str, include_budget: bool = True) -> OrganizationRecord | None:
        return self.organizations.get(organization_id)

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None:
        return None

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord:
        if self._fail_org_create_conflict:
            raise AskPepioConflictError(f"Organization {data.organization_id!r} already exists")
        org: Final = OrganizationRecord(
            organization_id=data.organization_id,
            organization_alias=data.organization_alias,
            budget_id="b-1",
            models=data.models,
            metadata=data.metadata,
        )
        self.organizations[data.organization_id] = org
        return org

    async def update_organization_with_budget(self, data: object) -> OrganizationRecord:
        raise NotImplementedError

    async def get_team(self, *, team_id: str) -> TeamRecord | None:
        return None

    async def upsert_team(self, data: object) -> TeamRecord:
        raise NotImplementedError

    async def get_user(self, *, user_id: str) -> UserRecord | None:
        return self.users.get(user_id)

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord:
        existing: Final = self.users.get(data.user_id)
        user: Final = UserRecord(
            user_id=data.user_id,
            organization_id=(
                data.organization_id
                if data.organization_id is not None
                else (existing.organization_id if existing is not None else None)
            ),
            team_id=data.team_id if data.team_id is not None else (existing.team_id if existing is not None else None),
            user_role=data.user_role,
            user_email=None,
            models=data.models if data.models is not None else (existing.models if existing is not None else ()),
            metadata=dict(data.metadata)
            if data.metadata is not None
            else (dict(existing.metadata) if existing is not None else {}),
        )
        self.users[data.user_id] = user
        return user

    async def get_organization_membership(self, *, user_id: str, organization_id: str) -> object | None:
        return None

    async def upsert_organization_membership(self, *, user_id: str, organization_id: str, user_role: str) -> object:
        raise NotImplementedError

    async def delete_organization_membership(self, *, user_id: str, organization_id: str) -> bool:
        return False

    async def upsert_team_membership(self, *, user_id: str, team_id: str) -> TeamMembershipRecord:
        row: Final = TeamMembershipRecord(user_id=user_id, team_id=team_id)
        self.team_memberships[(user_id, team_id)] = row
        return row

    async def get_verification_token_by_hash(self, *, token: str) -> VerificationTokenRecord | None:
        return self.tokens.get(token)

    async def get_verification_token_by_key_id_or_hash(self, *, identifier: str) -> VerificationTokenRecord | None:
        return self.tokens.get(identifier) or next(
            (tok for tok in self.tokens.values() if tok.key_id == identifier),
            None,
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

    def member_key_transaction(self, user_id: str) -> nullcontext[_MinimalInMemoryStore]:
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
            budget_id: Final = self._next_id("tm-budget")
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
        return 0

    async def query_organization_usage(self, query: UsageStoreQuery) -> UsageStoreResult:
        return UsageStoreResult(rows=(), has_more=False, has_unattributed_rows=False, report_calls=0, report_tokens=0)


@pytest.mark.asyncio
async def test_put_instance_key_with_prisma_store_serializes_nested_model_limits() -> None:
    """Regression: PrismaAskPepioStore persists bindings, syncs shared member/team budgets, and transitions status."""
    clock: Final = _FakeClock()
    prisma_client: Final = _PrismaClientStub()
    store: Final = PrismaAskPepioStore(prisma_client)  # pyright: ignore[reportArgumentType]  # test stub
    config: Final = _make_config()

    await prisma_client.db.litellm_budgettable.create(
        data={"budget_id": "b-org", "max_budget": 100.0, "created_by": "root", "updated_by": "root"}
    )
    await prisma_client.db.litellm_organizationtable.create(
        data={
            "organization_id": ORG_A,
            "organization_alias": "Org A",
            "budget_id": "b-org",
            "models": ["gpt-4o", "claude-sonnet-4-5"],
            "metadata": '{"askpepio_status":"active","askpepio_provision_enabled":true}',
            "created_by": "root",
            "updated_by": "root",
        }
    )
    await prisma_client.db.litellm_teamtable.create(
        data={
            "team_id": "team-reg-1",
            "team_alias": "Reg Team",
            "organization_id": ORG_A,
            "models": ["gpt-4o", "claude-sonnet-4-5"],
        }
    )
    await prisma_client.db.litellm_usertable.create(
        data={
            "user_id": MEMBER_ID,
            "organization_id": ORG_A,
            "team_id": "team-reg-1",
            "user_role": "internal_user",
            "models": [],
        }
    )
    await prisma_client.db.litellm_teammembership.create(data={"user_id": MEMBER_ID, "team_id": "team-reg-1"})
    await prisma_client.db.litellm_verificationtoken.create(
        data={
            "token": TEMPLATE_KEY_ID,
            "key_id": TEMPLATE_KEY_ID,
            "models": ["gpt-4o"],
            "max_budget": 40.0,
            "rpm_limit": 50,
            "tpm_limit": 20000,
            "metadata": '{"model_rpm_limit":{"gpt-4o":60},"model_tpm_limit":{"gpt-4o":50000}}',
        }
    )

    session_token: Final = "prov-" + secrets.token_urlsafe(16)
    session_hash: Final = sha256_hex(session_token)
    await prisma_client.db.askpepio_mgmtsession.create(
        data={
            "token_hash": session_hash,
            "jti": "jti-1",
            "client_id": "askpepio-provision",
            "issuer": "askpepio-provision",
            "subject": MEMBER_ID,
            "litellm_user_id": MEMBER_ID,
            "sid": "jti-1",
            "org_id": ORG_A,
            "member_id": MEMBER_ID,
            "instance_id": INSTANCE_ID,
            "scopes": ["key.provision", "key.inspect", "key.status"],
            "is_revocation_marker": False,
            "expires_at": datetime.fromtimestamp(BASE_NOW + 300, tz=timezone.utc),
        }
    )

    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=_InMemoryReplayStore(), clock=clock)
    auth_service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)
    evictor: Final = _RecordingEvictor()
    service: Final = AskPepioService(
        config=config,
        store=store,
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),
        catalog=_CatalogStub(),
        cache_evictor=evictor,
        expected_master_key=None,
        clock=clock,
    )

    plaintext_key: Final = "sk-" + secrets.token_hex(16)
    key_id: Final = hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()
    response: Final = await service.put_instance_key(
        authorization_header=f"Bearer {session_token}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=INSTANCE_ID,
        body=InstanceKeyProvisionRequest(
            key=plaintext_key,
            key_id=key_id,
            template_ref="open-sol",
            team_id="team-reg-1",
        ),
        idempotency_key="op-key-1",
        x_request_id="req-key-1",
    )
    assert response.key_id == key_id
    assert response.binding_version == 1
    assert response.status == "active"
    assert response.active is True
    assert response.models == ("gpt-4o",)
    assert (MEMBER_ID, "team-reg-1") in evictor.evicted_members

    stored_tok: Final = await store.get_verification_token_by_hash(token=key_id)
    assert stored_tok is not None
    assert stored_tok.max_budget is None
    assert stored_tok.rpm_limit is None
    assert stored_tok.tpm_limit is None
    stored_user: Final = await store.get_user(user_id=MEMBER_ID)
    assert stored_user is not None
    assert stored_user.max_budget == 40.0
    assert stored_user.rpm_limit == 50
    assert stored_user.tpm_limit == 20000

    tm_rows: Final = prisma_client.db.litellm_teammembership.rows
    tm_row: Final = next(iter(tm_rows.values()))
    tm_budget_id: Final = tm_row.get("budget_id")
    assert isinstance(tm_budget_id, str)
    tm_budget: Final = await store.get_budget(budget_id=tm_budget_id)
    assert tm_budget is not None
    assert tm_budget.max_budget == 40.0
    assert tm_budget.rpm_limit == 50
    assert tm_budget.tpm_limit == 20000

    binding: Final = await store.get_current_instance_binding(
        org_id=ORG_A, member_id=MEMBER_ID, instance_id=INSTANCE_ID
    )
    assert binding is not None
    assert binding.key_id == key_id
    assert binding.binding_version == 1
    assert binding.status == "active"

    inspected: Final = await service.get_instance_key(
        authorization_header=f"Bearer {session_token}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=INSTANCE_ID,
    )
    assert inspected.key_id == key_id
    assert inspected.binding_version == 1
    assert inspected.status == "active"

    paused: Final = await service.patch_instance_key_status(
        authorization_header=f"Bearer {session_token}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=INSTANCE_ID,
        body=InstanceKeyStatusPatchRequest(key_id=key_id, binding_version=1, status="paused", reason="user_logout"),
        idempotency_key="op-pause-1",
        x_request_id="req-pause-1",
    )
    assert paused.status == "paused"
    assert paused.active is False

    resumed: Final = await service.patch_instance_key_status(
        authorization_header=f"Bearer {session_token}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=INSTANCE_ID,
        body=InstanceKeyStatusPatchRequest(key_id=key_id, binding_version=1, status="active", reason="relogin_reuse"),
        idempotency_key="op-resume-1",
        x_request_id="req-resume-1",
    )
    assert resumed.status == "active"
    assert resumed.active is True


@pytest.mark.asyncio
async def test_get_operation_status_with_platform_target_rejects_cross_org_operation() -> None:
    """Regression: platform token bound to target_org_id=ORG_A must not read operations from ORG_B."""
    from litellm.proxy.management_endpoints.askpepio.models import OperationRecord

    clock: Final = _FakeClock()
    store: Final = _MinimalInMemoryStore(clock=clock)
    now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
    store.operations[("askpepio-console:admin/adm1", ORG_B, "organization.put", "op-cross-org")] = OperationRecord(
        id="op-row-b",
        caller="askpepio-console:admin/adm1",
        org_id=ORG_B,
        action="organization.put",
        operation_id="op-cross-org",
        request_digest="digest-b",
        status="succeeded",
        http_status=200,
        response_summary={"organization_id": ORG_B},
        created_at=now,
        updated_at=now,
    )
    coordinator: Final = OperationCoordinator(store)  # pyright: ignore[reportArgumentType]  # test store
    caller: Final = AuthenticatedMgmtCaller(
        token_hash="th-1",
        client_id="askpepio-console",
        issuer=TRUSTED_ISSUER,
        subject=ADMIN_ID,
        litellm_user_id="admin/adm1",
        sid="sid-1",
        org_id=None,
        target_type="platform",
        target_org_id=ORG_A,
        scopes=("org.create",),
        expires_at=now + timedelta(seconds=300),
    )

    with pytest.raises(AskPepioAuthError) as exc_info:
        await coordinator.get_operation_status(operation_id="op-cross-org", caller=caller)
    assert exc_info.value.status_code == 404
    assert exc_info.value.error == "operation_not_found"


@pytest.mark.asyncio
async def test_put_organization_concurrent_create_conflict_returns_409_and_completes_operation() -> None:
    """Regression: concurrent org.create conflict must map AskPepioConflictError to 409 and finalize operation."""
    from litellm.proxy.management_endpoints.askpepio.models import MgmtSessionRecord

    clock: Final = _FakeClock()
    store: Final = _MinimalInMemoryStore(clock=clock, fail_org_create_conflict=True)
    config: Final = _make_config()
    now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
    store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = AdminGrantRecord(
        grant_id="g-1",
        issuer=TRUSTED_ISSUER,
        subject=ADMIN_ID,
        litellm_user_id=f"admin/{ADMIN_ID}",
        role="platform_admin",
        scopes=("org.create",),
        status="active",
        created_at=now,
        updated_at=now,
    )
    token: Final = "tok-" + secrets.token_urlsafe(16)
    token_hash: Final = sha256_hex(token)
    store.sessions[token_hash] = MgmtSessionRecord(
        token_hash=token_hash,
        jti="jti-1",
        client_id="askpepio-console",
        issuer=TRUSTED_ISSUER,
        subject=ADMIN_ID,
        litellm_user_id=f"admin/{ADMIN_ID}",
        sid="sid-1",
        org_id=None,
        target_type="platform",
        target_org_id=ORG_A,
        scopes=("org.create",),
        is_revocation_marker=False,
        expires_at=now + timedelta(seconds=300),
        created_at=now,
    )

    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=_InMemoryReplayStore(), clock=clock)
    auth_service: Final = AskPepioAuthService(
        config=config,
        verifier=verifier,
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        clock=clock,
    )
    service: Final = AskPepioService(
        config=config,
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),  # pyright: ignore[reportArgumentType]  # test store
        catalog=_CatalogStub(),
        cache_evictor=_RecordingEvictor(),
        expected_master_key=None,
        clock=clock,
    )
    body: Final = OrganizationPutRequest(organization_alias="Org A")

    with pytest.raises(AskPepioAuthError) as exc_info:
        await service.put_organization(
            authorization_header=f"Bearer {token}",
            org_id=ORG_A,
            body=body,
            idempotency_key="op-race-1",
            x_request_id="req-race-1",
        )
    assert exc_info.value.status_code == 409

    with pytest.raises(AskPepioAuthError) as replay_exc:
        await service.put_organization(
            authorization_header=f"Bearer {token}",
            org_id=ORG_A,
            body=body,
            idempotency_key="op-race-1",
            x_request_id="req-race-2",
        )
    assert replay_exc.value.status_code == 409
    assert replay_exc.value.error != "operation_in_progress"


@pytest.mark.asyncio
async def test_key_cache_evictor_evicts_auth_object_virtual_key_from_user_api_key_cache() -> None:
    """Verify LiteLLMKeyCacheEvictor drops virtual_key, user, and team_membership cache keys."""
    cache: Final = UserApiKeyCache()
    hashed_token: Final = hashlib.sha256(("sk-" + secrets.token_hex(12)).encode("utf-8")).hexdigest()
    cached_obj: Final = UserAPIKeyAuth(api_key=hashed_token, token=hashed_token)
    evictor: Final = LiteLLMKeyCacheEvictor(user_api_key_cache=cache, proxy_logging_obj=None)

    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=cached_obj,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    assert await cache.async_get_cache(key=AuthObject.virtual_key(hashed_token), model_type=UserAPIKeyAuth) is not None

    await evictor.evict_key(hashed_token)
    assert await cache.async_get_cache(key=AuthObject.virtual_key(hashed_token), model_type=UserAPIKeyAuth) is None

    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=cached_obj,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    await evictor.evict_keys((hashed_token,))
    assert await cache.async_get_cache(key=AuthObject.virtual_key(hashed_token), model_type=UserAPIKeyAuth) is None

    await cache.async_set_cache(key=AuthObject.user(MEMBER_ID), value={"user_id": MEMBER_ID})
    await cache.async_set_cache(
        key=AuthObject.team_membership(team_id="team-1", user_id=MEMBER_ID),
        value={"user_id": MEMBER_ID, "team_id": "team-1"},
    )
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id=MEMBER_ID, team_id="team-1"),
        value={"user_id": MEMBER_ID, "team_id": "team-1"},
    )
    await evictor.evict_member_quota(user_id=MEMBER_ID, team_id="team-1")
    assert await cache.async_get_cache(key=AuthObject.user(MEMBER_ID)) is None
    assert await cache.async_get_cache(key=AuthObject.team_membership(team_id="team-1", user_id=MEMBER_ID)) is None
    assert (
        await cache.async_get_cache(key=AuthObject.team_membership_reservation(user_id=MEMBER_ID, team_id="team-1"))
        is None
    )


def test_proxy_di_fails_closed_when_prisma_or_redis_uninitialized() -> None:
    """Verify production FastAPI DI dependencies return 503 when proxy_server DB/Redis are unset."""
    from litellm.proxy import proxy_server

    assert proxy_server.prisma_client is None
    with pytest.raises(HTTPException) as auth_exc:
        _ = get_askpepio_auth_service()
    assert auth_exc.value.status_code == 503

    with pytest.raises(HTTPException) as svc_exc:
        _ = get_askpepio_service()
    assert svc_exc.value.status_code == 503


@pytest.mark.asyncio
async def test_jwt_verifier_rejects_crit_header_and_enforces_exact_ttl_boundaries() -> None:
    """Verify critical header extensions are rejected and exp-iat=60 passes while exp-iat=61 fails."""
    priv: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config: Final = _make_config(console_pub=priv.public_key())
    verifier: Final = AskPepioJwtVerifier(
        config=config,
        replay_store=_InMemoryReplayStore(),
        clock=lambda: BASE_NOW,
    )
    now_int: Final = int(BASE_NOW)

    crit_token: Final = jwt.encode(
        {
            "iss": "askpepio-console",
            "sub": "askpepio-console",
            "aud": "litellm-askpepio-token",
            "iat": now_int,
            "exp": now_int + 30,
            "jti": "jti-crit",
        },
        priv,
        algorithm="RS256",
        headers={"typ": CONSOLE_CLIENT_ASSERTION_TYP, "kid": CONSOLE_KID, "crit": ["x-unknown"]},
    )
    with pytest.raises(AskPepioAuthError) as crit_exc:
        await verifier.verify_console_client_assertion(crit_token)
    assert crit_exc.value.status_code == 400
    assert crit_exc.value.error == "invalid_grant"

    exact_60: Final = jwt.encode(
        {
            "iss": "askpepio-console",
            "sub": "askpepio-console",
            "aud": "litellm-askpepio-token",
            "iat": now_int,
            "exp": now_int + 60,
            "jti": "jti-60",
        },
        priv,
        algorithm="RS256",
        headers={"typ": CONSOLE_CLIENT_ASSERTION_TYP, "kid": CONSOLE_KID},
    )
    verified: Final = await verifier.verify_console_client_assertion(exact_60)
    assert verified.jti == "jti-60"

    over_61: Final = jwt.encode(
        {
            "iss": "askpepio-console",
            "sub": "askpepio-console",
            "aud": "litellm-askpepio-token",
            "iat": now_int,
            "exp": now_int + 61,
            "jti": "jti-61",
        },
        priv,
        algorithm="RS256",
        headers={"typ": CONSOLE_CLIENT_ASSERTION_TYP, "kid": CONSOLE_KID},
    )
    with pytest.raises(AskPepioAuthError) as over_exc:
        await verifier.verify_console_client_assertion(over_61)
    assert over_exc.value.status_code == 400
    assert over_exc.value.error == "invalid_grant"

    subject_mismatch: Final = jwt.encode(
        {
            "iss": TRUSTED_ISSUER,
            "sub": ADMIN_ID,
            "aud": "litellm-askpepio-exchange",
            "client_id": "askpepio-console",
            "sid": "sid-1",
            "scope": "org.update",
            "org_id": ORG_A,
            "target_type": "platform",
            "target_org_id": ORG_B,
            "iat": now_int,
            "exp": now_int + 30,
            "jti": "jti-ambiguous",
        },
        priv,
        algorithm="RS256",
        headers={"typ": ADMIN_SUBJECT_TOKEN_TYP, "kid": CONSOLE_KID},
    )
    with pytest.raises(AskPepioAuthError) as amb_exc:
        await verifier.verify_admin_subject_token(subject_mismatch)
    assert amb_exc.value.status_code == 400


@pytest.mark.asyncio
async def test_open_sol_projection_disjoint_model_limits_and_strips_budget_id() -> None:
    """Verify open-sol projection intersects disjoint limit dicts by min-per-key and strips template.budget_id."""
    clock: Final = _FakeClock()
    store: Final = _MinimalInMemoryStore(clock=clock)
    store.tokens[TEMPLATE_KEY_ID] = VerificationTokenRecord(
        token=TEMPLATE_KEY_ID,
        key_id=TEMPLATE_KEY_ID,
        budget_id="tpl-budget-must-strip",
        blocked=True,
        models=("gpt-4o", "claude-sonnet-4-5"),
        model_max_budget={"gpt-4o": 25.0},
        metadata={"model_rpm_limit": {"gpt-4o": 80}, "model_tpm_limit": {"gpt-4o": 40000}},
    )
    org: Final = OrganizationRecord(
        organization_id=ORG_A,
        organization_alias="Org A",
        budget_id="org-budget",
        models=("gpt-4o",),
        litellm_budget_table=BudgetRecord(
            budget_id="org-budget",
            model_max_budget={"gpt-4o": 10.0, "claude-sonnet-4-5": 5.0},
            model_rpm_limit={"claude-sonnet-4-5": 20},
            model_tpm_limit={"gpt-4o": 60000, "claude-sonnet-4-5": 10000},
        ),
    )
    user: Final = UserRecord(user_id=MEMBER_ID, organization_id=ORG_A)
    projected: Final = await project_open_sol_key(
        template_ref="open-sol",
        config=_make_config(),
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        catalog=_CatalogStub(),
        org=org,
        user=user,
    )
    assert projected.models == ("gpt-4o",)
    assert "budget_id" not in type(projected).model_fields
    assert dict(projected.model_max_budget) == {"claude-sonnet-4-5": 5.0, "gpt-4o": 10.0}
    assert projected.model_rpm_limit is not None
    assert dict(projected.model_rpm_limit) == {"claude-sonnet-4-5": 20, "gpt-4o": 80}
    assert projected.model_tpm_limit is not None
    assert dict(projected.model_tpm_limit) == {"claude-sonnet-4-5": 10000, "gpt-4o": 40000}


@pytest.mark.asyncio
async def test_put_instance_key_rejects_no_default_models_empty_router_and_existing_legacy_key_id() -> None:
    """Verify put_instance_key never writes models=[] and rejects binding pre-existing legacy key_ids."""
    from litellm.proxy.management_endpoints.askpepio.models import MgmtSessionRecord

    clock: Final = _FakeClock()
    store: Final = _MinimalInMemoryStore(clock=clock)
    config: Final = _make_config()
    now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
    store.organizations[ORG_A] = OrganizationRecord(
        organization_id=ORG_A,
        organization_alias="Org A",
        budget_id="b-1",
        models=(),
        metadata={"askpepio_status": "active", "askpepio_provision_enabled": True},
    )
    store.users[MEMBER_ID] = UserRecord(user_id=MEMBER_ID, organization_id=ORG_A, user_role="internal_user")
    store.tokens[TEMPLATE_KEY_ID] = VerificationTokenRecord(
        token=TEMPLATE_KEY_ID,
        key_id=TEMPLATE_KEY_ID,
        blocked=True,
        models=("no-default-models",),
    )
    legacy_raw: Final = "sk-" + secrets.token_hex(12)
    legacy_hash: Final = sha256_hex(legacy_raw)
    store.tokens[legacy_hash] = VerificationTokenRecord(
        token=legacy_hash,
        key_id=legacy_hash,
        user_id=MEMBER_ID,
        organization_id=None,
        models=("gpt-4o",),
    )
    prov_tok: Final = "prov-" + secrets.token_urlsafe(16)
    prov_hash: Final = sha256_hex(prov_tok)
    store.sessions[prov_hash] = MgmtSessionRecord(
        token_hash=prov_hash,
        jti="jti-p",
        client_id="askpepio-provision",
        issuer="askpepio-provision",
        subject=MEMBER_ID,
        litellm_user_id=MEMBER_ID,
        sid="jti-p",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=INSTANCE_ID,
        scopes=("key.provision",),
        is_revocation_marker=False,
        expires_at=now + timedelta(seconds=300),
        created_at=now,
    )
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=_InMemoryReplayStore(), clock=clock)
    auth_service: Final = AskPepioAuthService(
        config=config,
        verifier=verifier,
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        clock=clock,
    )
    service: Final = AskPepioService(
        config=config,
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),  # pyright: ignore[reportArgumentType]  # test store
        catalog=_CatalogStub(router_models=()),
        cache_evictor=_RecordingEvictor(),
        expected_master_key=None,
        clock=clock,
    )

    k1_raw: Final = "sk-" + secrets.token_hex(16)
    k1_hash: Final = sha256_hex(k1_raw)
    with pytest.raises(AskPepioAuthError) as exc_info:
        await service.put_instance_key(
            authorization_header=f"Bearer {prov_tok}",
            org_id=ORG_A,
            member_id=MEMBER_ID,
            instance_id=INSTANCE_ID,
            body=InstanceKeyProvisionRequest(key=k1_raw, key_id=k1_hash, template_ref="open-sol"),
            idempotency_key="op-empty-1",
            x_request_id="req-empty-1",
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.error == "empty_model_intersection"

    store.tokens[TEMPLATE_KEY_ID] = VerificationTokenRecord(
        token=TEMPLATE_KEY_ID,
        key_id=TEMPLATE_KEY_ID,
        blocked=True,
        models=(),
    )
    with pytest.raises(AskPepioAuthError) as empty_router_exc:
        await service.put_instance_key(
            authorization_header=f"Bearer {prov_tok}",
            org_id=ORG_A,
            member_id=MEMBER_ID,
            instance_id=INSTANCE_ID,
            body=InstanceKeyProvisionRequest(key=k1_raw, key_id=k1_hash, template_ref="open-sol"),
            idempotency_key="op-empty-2",
            x_request_id="req-empty-2",
        )
    assert empty_router_exc.value.status_code == 403
    assert empty_router_exc.value.error == "empty_model_intersection"

    service_with_catalog: Final = AskPepioService(
        config=config,
        store=store,  # pyright: ignore[reportArgumentType]  # test store
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),  # pyright: ignore[reportArgumentType]  # test store
        catalog=_CatalogStub(),
        cache_evictor=_RecordingEvictor(),
        expected_master_key=None,
        clock=clock,
    )
    with pytest.raises(AskPepioAuthError) as conflict_exc:
        await service_with_catalog.put_instance_key(
            authorization_header=f"Bearer {prov_tok}",
            org_id=ORG_A,
            member_id=MEMBER_ID,
            instance_id=INSTANCE_ID,
            body=InstanceKeyProvisionRequest(key=legacy_raw, key_id=legacy_hash, template_ref="open-sol"),
            idempotency_key="op-legacy-conflict",
            x_request_id="req-legacy-conflict",
        )
    assert conflict_exc.value.status_code == 409
    assert conflict_exc.value.error == "key_id_conflict"


@pytest.mark.asyncio
async def test_multi_device_and_rotated_keys_share_single_member_rpm_tpm_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multiple instance keys and rotated keys enforce 1x member-level RPM, TPM, and budget."""
    clock: Final = _FakeClock()
    prisma_client: Final = _PrismaClientStub()
    store: Final = PrismaAskPepioStore(prisma_client)  # pyright: ignore[reportArgumentType]  # test stub
    config: Final = _make_config()
    now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
    inst_a: Final = INSTANCE_ID
    inst_b: Final = "ins22222-2222-2222-2222-222222222222"

    await prisma_client.db.litellm_budgettable.create(
        data={"budget_id": "b-org-shared", "max_budget": 100.0, "created_by": "root", "updated_by": "root"}
    )
    await prisma_client.db.litellm_organizationtable.create(
        data={
            "organization_id": ORG_A,
            "organization_alias": "Org A",
            "budget_id": "b-org-shared",
            "models": ["gpt-4o"],
            "metadata": '{"askpepio_status":"active","askpepio_provision_enabled":true}',
            "created_by": "root",
            "updated_by": "root",
        }
    )
    await prisma_client.db.litellm_usertable.create(
        data={"user_id": MEMBER_ID, "organization_id": ORG_A, "user_role": "internal_user", "models": []}
    )
    await prisma_client.db.litellm_verificationtoken.create(
        data={
            "token": TEMPLATE_KEY_ID,
            "key_id": TEMPLATE_KEY_ID,
            "models": ["gpt-4o"],
            "max_budget": 10.0,
            "rpm_limit": 2,
            "tpm_limit": 100,
            "metadata": "{}",
        }
    )
    await prisma_client.db.askpepio_admingrant.create(
        data={
            "grant_id": "grant-oa-1",
            "issuer": TRUSTED_ISSUER,
            "subject": ADMIN_ID,
            "litellm_user_id": f"admin/{ADMIN_ID}",
            "role": "org_admin",
            "scopes": ["instance.manage"],
            "status": "active",
        }
    )
    await prisma_client.db.litellm_organizationmembership.create(
        data={
            "user_id": f"admin/{ADMIN_ID}",
            "organization_id": ORG_A,
            "user_role": "org_admin",
        }
    )

    tok_a: Final = "prov-a-" + secrets.token_urlsafe(12)
    tok_b: Final = "prov-b-" + secrets.token_urlsafe(12)
    tok_adm: Final = "adm-" + secrets.token_urlsafe(12)
    for tok_raw, client_id, issuer, subject, l_user, inst, scopes in (
        (tok_a, "askpepio-provision", "askpepio-provision", MEMBER_ID, MEMBER_ID, inst_a, ["key.provision"]),
        (tok_b, "askpepio-provision", "askpepio-provision", MEMBER_ID, MEMBER_ID, inst_b, ["key.provision"]),
        (tok_adm, "askpepio-console", TRUSTED_ISSUER, ADMIN_ID, f"admin/{ADMIN_ID}", None, ["instance.manage"]),
    ):
        await prisma_client.db.askpepio_mgmtsession.create(
            data={
                "token_hash": sha256_hex(tok_raw),
                "jti": secrets.token_hex(8),
                "client_id": client_id,
                "issuer": issuer,
                "subject": subject,
                "litellm_user_id": l_user,
                "sid": "sid-shared",
                "org_id": ORG_A,
                "target_type": "organization" if inst is None else None,
                "member_id": MEMBER_ID if inst is not None else None,
                "instance_id": inst,
                "scopes": scopes,
                "is_revocation_marker": False,
                "expires_at": now + timedelta(seconds=300),
            }
        )

    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=_InMemoryReplayStore(), clock=clock)
    auth_service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)
    service: Final = AskPepioService(
        config=config,
        store=store,
        auth_service=auth_service,
        coordinator=OperationCoordinator(store),
        catalog=_CatalogStub(),
        cache_evictor=_RecordingEvictor(),
        expected_master_key=None,
        clock=clock,
    )

    raw_k1: Final = "sk-" + secrets.token_hex(16)
    id_k1: Final = sha256_hex(raw_k1)
    raw_k2: Final = "sk-" + secrets.token_hex(16)
    id_k2: Final = sha256_hex(raw_k2)
    raw_k1_v2: Final = "sk-" + secrets.token_hex(16)
    id_k1_v2: Final = sha256_hex(raw_k1_v2)

    await service.put_instance_key(
        authorization_header=f"Bearer {tok_a}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=inst_a,
        body=InstanceKeyProvisionRequest(key=raw_k1, key_id=id_k1, template_ref="open-sol"),
        idempotency_key="op-k1",
        x_request_id="req-k1",
    )
    await service.put_instance_key(
        authorization_header=f"Bearer {tok_b}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=inst_b,
        body=InstanceKeyProvisionRequest(key=raw_k2, key_id=id_k2, template_ref="open-sol"),
        idempotency_key="op-k2",
        x_request_id="req-k2",
    )
    await service.patch_instance_key_status(
        authorization_header=f"Bearer {tok_adm}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=inst_a,
        body=InstanceKeyStatusPatchRequest(key_id=id_k1, binding_version=1, status="revoked", reason="force_logout"),
        idempotency_key="op-rev-k1",
        x_request_id="req-rev-k1",
    )
    await service.put_instance_key(
        authorization_header=f"Bearer {tok_a}",
        org_id=ORG_A,
        member_id=MEMBER_ID,
        instance_id=inst_a,
        body=InstanceKeyProvisionRequest(key=raw_k1_v2, key_id=id_k1_v2, template_ref="open-sol"),
        idempotency_key="op-k1-v2",
        x_request_id="req-k1-v2",
    )

    user_rec: Final = await store.get_user(user_id=MEMBER_ID)
    assert user_rec is not None
    user_obj: Final = LiteLLM_UserTable(
        user_id=user_rec.user_id,
        organization_id=user_rec.organization_id,
        max_budget=user_rec.max_budget,
        rpm_limit=user_rec.rpm_limit,
        tpm_limit=user_rec.tpm_limit,
        spend=10.0,
    )

    async def _to_auth(key_hash: str) -> UserAPIKeyAuth:
        tok_rec: Final = await store.get_verification_token_by_hash(token=key_hash)
        assert tok_rec is not None
        assert tok_rec.max_budget is None
        assert tok_rec.rpm_limit is None
        assert tok_rec.tpm_limit is None
        return await return_user_api_key_auth_obj(
            user_obj=user_obj,
            api_key=key_hash,
            parent_otel_span=None,
            valid_token_dict={
                "token": tok_rec.token,
                "key_alias": tok_rec.key_alias,
                "models": list(tok_rec.models),
                "user_id": tok_rec.user_id,
                "org_id": tok_rec.organization_id,
                "max_budget": tok_rec.max_budget,
                "rpm_limit": tok_rec.rpm_limit,
                "tpm_limit": tok_rec.tpm_limit,
            },
            route="/v1/chat/completions",
            start_time=now,
        )

    auth_k1: Final = await _to_auth(id_k1)
    auth_k2: Final = await _to_auth(id_k2)
    auth_k1_v2: Final = await _to_auth(id_k1_v2)
    await asyncio.sleep(0)
    for auth_obj in (auth_k1, auth_k2, auth_k1_v2):
        assert auth_obj.max_budget is None
        assert auth_obj.rpm_limit is None
        assert auth_obj.tpm_limit is None
        assert auth_obj.user_max_budget == 10.0
        assert auth_obj.user_rpm_limit == 2
        assert auth_obj.user_tpm_limit == 100

    # RPM enforcement: 1 call on K1 + 1 call on K2 fills member rpm_limit=2; 3rd on K1, K2, or K1_v2 returns 429.
    rpm_cache: Final = InternalUsageCache(DualCache())
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=rpm_cache,
        clock=lambda: datetime(2026, 1, 31, 12, 0, 0),
    )
    await limiter.async_pre_call_hook(
        user_api_key_dict=auth_k1,
        cache=DualCache(),
        data={"model": "gpt-4o"},
        call_type="acompletion",
    )
    await asyncio.sleep(0)
    await limiter.async_pre_call_hook(
        user_api_key_dict=auth_k2,
        cache=DualCache(),
        data={"model": "gpt-4o"},
        call_type="acompletion",
    )
    await asyncio.sleep(0)
    for over_rpm_auth in (auth_k1, auth_k2, auth_k1_v2):
        with pytest.raises(ProxyRateLimitError) as rpm_exc:
            await limiter.async_pre_call_hook(
                user_api_key_dict=over_rpm_auth,
                cache=DualCache(),
                data={"model": "gpt-4o"},
                call_type="acompletion",
            )
        assert rpm_exc.value.status_code == 429
        assert rpm_exc.value.rate_limit_type == RateLimitType.REQUESTS
        assert rpm_exc.value.descriptor_key == "user"

    # TPM enforcement: 100 tokens logged on K1 fills member tpm_limit=100; next call on K2 or K1_v2 returns 429.
    tpm_limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()),
        clock=lambda: datetime(2026, 1, 31, 12, 5, 0),
    )
    await tpm_limiter.async_log_success_event(
        kwargs={"litellm_params": {"metadata": {"user_api_key": id_k1, "user_api_key_user_id": MEMBER_ID}}},
        response_obj=ModelResponse(usage=Usage(prompt_tokens=60, completion_tokens=40, total_tokens=100)),
        start_time=datetime(2026, 1, 31, 12, 5, 0),
        end_time=datetime(2026, 1, 31, 12, 5, 1),
    )
    for over_tpm_auth in (auth_k2, auth_k1_v2):
        with pytest.raises(ProxyRateLimitError) as tpm_exc:
            await tpm_limiter.async_pre_call_hook(
                user_api_key_dict=over_tpm_auth,
                cache=DualCache(),
                data={"model": "gpt-4o"},
                call_type="acompletion",
            )
        assert tpm_exc.value.status_code == 429
        assert tpm_exc.value.rate_limit_type == RateLimitType.TOKENS
        assert tpm_exc.value.descriptor_key == "user"

    # Budget enforcement (teamless and optional-team) across both device K2 and rotated K1_v2.
    req: Final = Request(scope={"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []})
    user_cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_cache)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=user_cache)

    for auth_obj in (auth_k2, auth_k1_v2):
        with pytest.raises(litellm.BudgetExceededError):
            await common_checks(
                request_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                team_object=None,
                user_object=user_obj,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=None,
                proxy_logging_obj=proxy_logging,
                valid_token=auth_obj,
                request=req,
            )
        await asyncio.sleep(0)

    team_id: Final = "team-reg-shared"
    team_obj: Final = LiteLLM_TeamTable(team_id=team_id, organization_id=ORG_A, models=["gpt-4o"])
    membership: Final = LiteLLM_TeamMembership(
        user_id=MEMBER_ID,
        team_id=team_id,
        budget_id="tm-budget-shared",
        spend=10.0,
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="tm-budget-shared", max_budget=10.0),
    )
    await user_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id=MEMBER_ID, team_id=team_id),
        value=membership.model_dump(),
        local_only=True,
    )
    for auth_obj in (auth_k2, auth_k1_v2):
        team_auth = auth_obj.model_copy(update={"team_id": team_id})
        with pytest.raises(litellm.BudgetExceededError):
            await common_checks(
                request_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                team_object=team_obj,
                user_object=user_obj,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=None,
                proxy_logging_obj=proxy_logging,
                valid_token=team_auth,
                request=req,
            )
        await asyncio.sleep(0)


def test_dockerfile_and_compose_auth_artifacts_meet_handoff_contract() -> None:
    """Verify Dockerfile bundles presidio config/entrypoint and compose overlay injects non-secret env vars."""
    repo_root: Final = Path(__file__).resolve().parents[4]
    dockerfile_text: Final = (repo_root / "litellm/deploy/docker/Dockerfile").read_text(encoding="utf-8")
    compose_raw: Final = (repo_root / "litellm/deploy/compose/compose.auth.yaml").read_text(encoding="utf-8")
    env_example_text: Final = (repo_root / "litellm/deploy/compose/askpepio-auth.env.example").read_text(
        encoding="utf-8"
    )

    assert "ARG LITELLM_GIT_SHA" in dockerfile_text
    assert "ENV LITELLM_GIT_SHA=" in dockerfile_text
    assert "/app/custom_presidio.py" in dockerfile_text
    assert "local_presidio_config.yam[l]" in dockerfile_text
    assert "custom_presidio" in dockerfile_text
    assert "parse_local_presidio_config" in dockerfile_text

    parsed_compose: Final = yaml.safe_load(compose_raw)
    assert isinstance(parsed_compose, Mapping)
    litellm_service: Final = parsed_compose["services"]["litellm"]
    assert "./askpepio-auth.env" in litellm_service["env_file"]
    assert "/etc/askpepio/public:/run/askpepio/public:ro" in litellm_service["volumes"]
    assert "LITELLM_GIT_SHA" in litellm_service["build"]["args"]

    expected_env_keys: Final = {
        "ASKPEPIO_TOKEN_EXCHANGE_ENABLED",
        "ASKPEPIO_TRUSTED_ISSUER",
        "ASKPEPIO_TOKEN_AUDIENCE",
        "ASKPEPIO_REVOKE_AUDIENCE",
        "ASKPEPIO_CONSOLE_CLIENT_ID",
        "ASKPEPIO_PROVISION_CLIENT_ID",
        "ASKPEPIO_CONSOLE_KIDS",
        "ASKPEPIO_PROVISION_KIDS",
        "ASKPEPIO_PUBLIC_KEY_DIR",
        "ASKPEPIO_JWT_ALGORITHM",
        "ASKPEPIO_ASSERTION_TTL_SECONDS",
        "ASKPEPIO_ACCESS_TOKEN_TTL_SECONDS",
        "ASKPEPIO_CLOCK_SKEW_SECONDS",
        "ASKPEPIO_TEMPLATE_KEY_ID",
    }
    parsed_keys: Final = {
        line.split("=", 1)[0].strip()
        for line in env_example_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert parsed_keys == expected_env_keys
    assert "BEGIN PRIVATE KEY" not in env_example_text
    assert "BEGIN PUBLIC KEY" not in env_example_text


def test_usage_query_30_day_exact_boundary() -> None:
    """Verify UsageStoreQuery accepts an exact 30-day window and rejects 30 days + 1 second."""
    start: Final = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    exact_30d: Final = UsageStoreQuery(
        organization_id=ORG_A,
        start_at=start,
        end_at=start + timedelta(days=30),
        as_of=start + timedelta(days=30),
        bucket="24h",
        group_by="instance",
    )
    assert (exact_30d.end_at - exact_30d.start_at) == timedelta(days=30)

    with pytest.raises(ValueError, match="30 days"):
        _ = UsageStoreQuery(
            organization_id=ORG_A,
            start_at=start,
            end_at=start + timedelta(days=30, seconds=1),
            as_of=start + timedelta(days=31),
            bucket="24h",
            group_by="instance",
        )
