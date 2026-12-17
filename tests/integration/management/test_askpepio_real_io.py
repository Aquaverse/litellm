"""AskPepio key lifecycle and paged reports against PostgreSQL."""

from __future__ import annotations

import asyncio
import os
import secrets
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import pytest
import pytest_asyncio

from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    sha256_hex,
)
from litellm.proxy.management_endpoints.askpepio.config import load_askpepio_config
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.key_projection import RouterModelCatalogProvider
from litellm.proxy.management_endpoints.askpepio.models import (
    InstanceKeyProvisionRequest,
    InstanceKeyResponse,
    MgmtSessionCreate,
    OrganizationCreateInput,
    UsageBucketLiteral,
    UsageCursorPayload,
    UsageGroupByLiteral,
    UsageStoreQuery,
    UserUpsertInput,
)
from litellm.proxy.management_endpoints.askpepio.service import AskPepioService
from litellm.proxy.management_endpoints.askpepio.store import (
    LiteLLMKeyCacheEvictor,
    PrismaAskPepioStore,
    RedisReplayStore,
)
from tests.integration._support.prisma_clients import connected_prisma

if TYPE_CHECKING:
    from prisma import Prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

_TABLES: Final = (
    "LiteLLM_BudgetTable",
    "LiteLLM_OrganizationTable",
    "LiteLLM_UserTable",
    "LiteLLM_TeamTable",
    "LiteLLM_TeamMembership",
    "LiteLLM_VerificationToken",
    "LiteLLM_SpendLogs",
    "AskPepio_InstanceKeyBinding",
    "AskPepio_Operation",
    "AskPepio_MgmtSession",
)
_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
_CUTOFF: Final = _START + timedelta(days=3)


@pytest_asyncio.fixture(loop_scope="session")
async def db() -> AsyncGenerator[Prisma, None]:
    schema: Final = f"askpepio_{uuid4().hex}"
    parts: Final = urlsplit(os.environ["DATABASE_URL"])
    params: Final = tuple((k, v) for k, v in parse_qsl(parts.query) if k != "schema")
    url: Final = urlunsplit(parts._replace(query=urlencode((*params, ("schema", schema)))))
    async with connected_prisma() as admin:
        await admin.execute_raw(f'CREATE SCHEMA "{schema}"')
        try:
            for table in _TABLES:
                await admin.execute_raw(f'CREATE TABLE "{schema}"."{table}" (LIKE "{table}" INCLUDING ALL)')
            async with connected_prisma(url) as client:
                yield client
        finally:
            await admin.execute_raw(f'DROP SCHEMA "{schema}" CASCADE')


async def test_concurrent_rotations_without_budget_windows_and_binding_failure(db: Prisma) -> None:
    from prisma.errors import PrismaError

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    config: Final = load_askpepio_config({"ASKPEPIO_TEMPLATE_KEY_ID": "test-template"})
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup", models=("model",))
    )
    await store.upsert_user(UserUpsertInput(user_id="member", organization_id="org"))
    await db.litellm_teamtable.create(data={"team_id": "team", "organization_id": "org", "models": ["model"]})
    await db.litellm_verificationtoken.create(
        data={"key_id": "test-template", "token": secrets.token_hex(32), "models": ["model"], "blocked": True}
    )
    bearer: Final = secrets.token_urlsafe(32)
    await store.create_mgmt_session(
        MgmtSessionCreate(
            token_hash=sha256_hex(bearer),
            jti="jti",
            client_id=config.provision_client_id,
            issuer="issuer",
            subject="member",
            litellm_user_id="member",
            sid="session",
            org_id="org",
            member_id="member",
            instance_id="device",
            scopes=("key.provision",),
            expires_at=_CUTOFF,
        )
    )
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=RedisReplayStore(None))
    auth: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=_START.timestamp)
    service: Final = AskPepioService(
        config=config,
        store=store,
        auth_service=auth,
        coordinator=OperationCoordinator(store),
        catalog=RouterModelCatalogProvider(None),
        cache_evictor=LiteLLMKeyCacheEvictor(user_api_key_cache=UserApiKeyCache(), proxy_logging_obj=None),
        expected_master_key=None,
    )

    async def rotate() -> InstanceKeyResponse:
        key: Final = "sk-" + secrets.token_urlsafe(32)
        return await service.put_instance_key(
            authorization_header=f"Bearer {bearer}",
            org_id="org",
            member_id="member",
            instance_id="device",
            body=InstanceKeyProvisionRequest(key=key, key_id=sha256_hex(key), team_id="team"),
            idempotency_key=uuid4().hex,
            x_request_id=uuid4().hex,
        )

    issued: Final = await asyncio.gather(rotate(), rotate(), rotate())
    assert sorted(item.binding_version for item in issued) == [1, 2, 3]
    await db.execute_raw('ALTER TABLE "AskPepio_InstanceKeyBinding" ADD CHECK (binding_version < 4)')
    with pytest.raises(PrismaError):
        await rotate()
    tokens: Final = await store.find_instance_tokens(organization_id="org", user_id="member", instance_id="device")
    bindings: Final = await store.list_instance_bindings(org_id="org", member_id="member", instance_id="device")
    assert {t.token for t in tokens} == {b.key_id for b in bindings} == {r.key_id for r in issued}
    assert (
        [t.token for t in tokens if not t.blocked]
        == [b.key_id for b in bindings if b.is_current]
        == [max(issued, key=lambda item: item.binding_version).key_id]
    )


@pytest.mark.parametrize(("bucket", "group_by"), (("window", "instance"), ("2h", "member"), ("24h", "organization")))
async def test_late_spend_does_not_change_a_page_or_its_totals(
    db: Prisma, bucket: UsageBucketLiteral, group_by: UsageGroupByLiteral
) -> None:
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "A",
            "instance_id": "device",
            "key_id": "bound",
            "binding_version": 1,
            "created_at": _START,
        }
    )

    async def spend(user: str, key: str, tokens: int, day: int, created: datetime) -> None:
        at: Final = _START + timedelta(days=day)
        await db.litellm_spendlogs.create(
            data={
                "request_id": uuid4().hex,
                "organization_id": "org",
                "api_key": key,
                "user": user,
                "total_tokens": tokens,
                "call_type": "completion",
                "startTime": at,
                "endTime": at,
                "created_at": created,
            }
        )

    await spend("A", "bound", 30, 0, _START)
    await spend("A", "legacy", 50, 1, _START + timedelta(days=1))
    await spend("", "unknown", 120, 2, _START + timedelta(days=2))
    query: Final = UsageStoreQuery(
        organization_id="org",
        start_at=_START,
        end_at=_CUTOFF,
        as_of=_CUTOFF,
        bucket=bucket,
        group_by=group_by,
        limit=1,
    )
    org_window: Final = await store.query_organization_usage(
        query.model_copy(update={"bucket": "window", "group_by": "organization"})
    )
    assert [(r.organization_id, r.total_tokens, r.calls) for r in org_window.rows] == [("org", 200, 3)]
    first: Final = await store.query_organization_usage(query)
    assert first.has_more and first.has_unattributed_rows
    row: Final = first.rows[0]
    assert row.total_tokens == 30
    cursor: Final = UsageCursorPayload(
        as_of=_CUTOFF,
        query_digest="test",
        bucket_start=row.bucket_start,
        member_id=row.member_id,
        instance_id=row.instance_id,
        report_calls=first.report_calls,
        report_tokens=first.report_tokens,
    )
    late: Final = _CUTOFF + timedelta(hours=1)
    await spend("0", "before", 40, 0, late)
    await spend("A", "legacy", 10, 1, late)
    await spend("Z", "after", 20, 2, late)
    last: Final = await store.query_organization_usage(query.model_copy(update={"after": cursor, "limit": 5}))
    assert [r.total_tokens for r in last.rows] == [50, 120]
    assert (last.report_calls, last.report_tokens, last.has_more) == (3, 200, False)
    fresh: Final = await store.query_organization_usage(query.model_copy(update={"as_of": late + timedelta(seconds=1)}))
    assert (fresh.report_calls, fresh.report_tokens) == (6, 270)
