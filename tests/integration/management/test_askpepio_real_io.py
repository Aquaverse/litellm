"""AskPepio key lifecycle and paged reports against PostgreSQL."""

from __future__ import annotations

import asyncio
import os
import secrets
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
from litellm.proxy.management_endpoints.askpepio.gateway_policy import Privacy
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
    from httpx import AsyncClient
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
    "AskPepio_AdminGrant",
    "AskPepio_GatewayRevision",
    "AskPepio_GatewayContext",
    "AskPepio_GatewayCall",
    "LiteLLM_OrganizationMembership",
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


async def test_member_email_persists_on_creation_and_backfill_across_organizations(db: Prisma) -> None:
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    email: Final = "member@example.org"
    first: Final = UserUpsertInput(user_id="first", organization_id="a", user_email=email)
    second: Final = UserUpsertInput(user_id="second", organization_id="b")
    assert (await store.upsert_user(first)).user_email == email
    assert (await store.upsert_user(second)).user_email is None
    await store.upsert_user(second.model_copy(update={"user_email": email}))
    assert (await store.upsert_user(second)).user_email == email


async def test_concurrent_rotations_without_budget_windows_and_binding_failure(db: Prisma) -> None:
    from prisma.errors import PrismaError

    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.proxy_server import budget_windows_absent_cache, budget_windows_absent_cache_key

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

    marker: Final = budget_windows_absent_cache_key(Litellm_EntityType.USER.value, "member")
    budget_windows_absent_cache.set_cache(key=marker, value=True)
    try:
        assert budget_windows_absent_cache.get_cache(key=marker) is True
        issued: Final = await asyncio.gather(rotate(), rotate(), rotate())
        assert budget_windows_absent_cache.get_cache(key=marker) is None
    finally:
        budget_windows_absent_cache.delete_cache(key=marker)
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


async def test_rolling_report_with_boundaries_filters_and_unknown_split(db: Prisma) -> None:
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    start: Final = _START + timedelta(minutes=27)
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "pc",
            "key_id": "old",
            "binding_version": 1,
            "is_current": False,
            "created_at": _START,
        }
    )
    for minute, key in ((0, "old"), (120, "old"), (121, "old"), (240, "old"), (240, "other")):
        at = start + timedelta(minutes=minute)
        await db.litellm_spendlogs.create(
            data={
                "request_id": uuid4().hex,
                "organization_id": "org",
                "api_key": key,
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "call_type": "completion",
                "startTime": at,
                "endTime": at,
                "created_at": at,
            }
        )
    query: Final = UsageStoreQuery(
        organization_id="org",
        start_at=start,
        end_at=start + timedelta(hours=4),
        as_of=_CUTOFF,
        bucket="2h",
        alignment="rolling",
        member_id="alice",
        instance_id="pc",
        group_by="organization",
    )
    page: Final = await store.query_organization_usage(query)
    assert (page.report_input, page.report_output, page.report_tokens, page.report_calls) == (6, 9, 15, 3)
    assert [(r.bucket_start, r.bucket_end, r.calls) for r in page.rows] == [
        (start, start + timedelta(hours=2), 1),
        (start + timedelta(hours=2), start + timedelta(hours=4), 2),
    ]
    empty: Final = await store.query_organization_usage(query.model_copy(update={"member_id": "bob"}))
    assert [r.calls for r in empty.rows] == [0, 0]
    assert empty.report_calls == empty.report_tokens == 0


async def test_gateway_reserves_once_and_bills_only_delivered_tokens(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import (
        Context,
        Manifest,
        balances,
        close_run,
        entries,
        manifests,
        publish,
        register,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import (
        Budget,
        Budgets,
        Catalog,
        ModelRule,
        Privacy,
        Revision,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_reports import export, task
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, Managed, Message, admit

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "5")
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/managed-" + name, "api_key": "local"},
                "model_info": {
                    "input_cost_per_token": p / 1_000_000,
                    "output_cost_per_token": c / 1_000_000,
                    "max_input_tokens": i,
                    "max_output_tokens": o,
                },
            }
            for name, p, c, i, o in (("demo", 8, 12, 100, 100),)
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    await db.litellm_verificationtoken.create(
        data={"token": "bound", "user_id": "alice", "organization_id": "org", "models": ["demo"]}
    )
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "pc",
            "key_id": "bound",
            "binding_version": 1,
            "created_at": _START,
        }
    )
    conn: Final = store.gateway_reader()
    for resource, body in (
        ("privacy", Privacy(scope="all")),
        ("models", Catalog(default="demo", models=(ModelRule(model="demo", name="test"),))),
        (
            "budgets",
            Budgets(rules=(Budget(scope="organization", period="monthly", amount_micros=10000, mode="block"),)),
        ),
    ):
        rev = Revision(operation_id=resource, expected_version=0)
        saved = await publish(conn, "org", resource, "operator", rev, body)
        assert await publish(conn, "org", resource, "operator", rev, body) == saved
        with pytest.raises(HTTPException, match="revision_conflict"):
            await publish(
                conn, "org", resource, "operator", Revision(operation_id=uuid4().hex, expected_version=0), body
            )
    long_chat: Final = Chat(model="demo", messages=(Message(role="user", content="context " * 30000),))
    with pytest.raises(HTTPException, match="input_limit"):
        await admit(store, "org", "bound", long_chat, None)
    context: Final = Context(member_id="alice", instance_id="pc", agent_id="writer", request_id="one", run_id="job")
    one: Final = await register(conn, "org", context)
    two: Final = await register(conn, "org", context.model_copy(update={"request_id": "two"}))
    with pytest.raises(HTTPException, match="context_conflict"):
        await register(conn, "org", context.model_copy(update={"run_id": "other"}))
    chat: Final = Chat(model="demo", messages=(Message(role="user", content="mail@example.org"),))
    results: Final = await asyncio.gather(
        *(admit(store, "org", "bound", chat, c) for c in (one, two)), return_exceptions=True
    )
    assert len([r for r in results if isinstance(r, HTTPException) and r.detail == "budget_exceeded"]) == 1, results
    success: Final = next(r for r in results if isinstance(r, Managed))
    assert "mail@example.org" not in success.messages[0].content
    assert await success.display(success.messages[0].content) == "mail@example.org"
    assert "mail@example.org" not in repr(success)
    await db.litellm_verificationtoken.update(where={"token": "bound"}, data={"blocked": True})
    assert await success.display(success.messages[0].content) == success.messages[0].content
    held: Final = (await balances(conn, "org"))[0].reserved
    assert 6000 < held < 10000
    for state, prompt, completion in (("failure", 10, 0), ("success", 20, 30)):
        await db.litellm_spendlogs.create(
            data={
                "request_id": uuid4().hex,
                "litellm_call_id": success.call_id,
                "spend": 0.00042 if state == "success" else 0,
                "organization_id": "org",
                "api_key": "bound",
                "total_tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "status": state,
                "model": "demo",
                "call_type": "completion",
                "startTime": _START,
                "endTime": _START,
            }
        )
    rows: Final = await entries(conn, "org", runs=("job",))
    assert rows == await entries(conn, "org", runs=("job",))
    assert not await entries(conn, "elsewhere", runs=("job",))
    assert "mail@example.org" not in str(rows)
    assert "cost" not in task("job", rows, False)
    assert task("job", rows, True)["usage_status"] == "partial"
    manifest: Final = Manifest(member_id="alice", instance_id="pc", agent_id="writer", request_ids=("one", "two"))
    await close_run(conn, "org", "job", manifest, Revision(expected_version=0, operation_id="close"))
    closed: Final = await manifests(conn, "org", ("job",))
    assert closed == {"job": manifest}
    assert task("empty", (), True, manifest=manifest.model_copy(update={"request_ids": ()}))["total_tokens"] == 0
    assert task("unknown", (), True)["total_tokens"] is None
    summary: Final = task("job", rows, True, manifest=closed["job"])
    assert summary["usage_status"] == "complete"
    assert summary["total_tokens"] == 60 and summary["attempt_count"] == 2 and summary["denied_count"] == 1
    assert summary["cost"] == {
        "currency": "CNY",
        "settled_micros": 2100,
        "pending_estimate_micros": 0,
        "pending_count": 0,
        "charged_request_count": 1,
        "billable_tokens": 50,
        "status": "settled",
    }
    assert "0.002100" in export(rows)
    balance: Final = (await balances(conn, "org"))[0]
    assert (balance.spent, balance.reserved, balance.available) == (2100, 0, 7900)


@pytest.mark.parametrize(
    "model,spend,cache_hit",
    [
        ("gpt-6-luna", 0.0, False),
        ("gpt-6.3-astra", 0.0, False),
        ("gpt-6.3-astra", 0.0, True),
        ("gpt-6.3-astra", 0.00042, False),
    ],
)
async def test_subscription_reserves_and_settles_once_with_the_admission_price(
    db: Prisma, monkeypatch: pytest.MonkeyPatch, model: str, spend: float, cache_hit: bool
) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import balances, entries, publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Budget, Budgets, Revision
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, Message, admit

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "5")
    router: Final = Router(model_list=[{"model_name": "demo", "litellm_params": {"model": f"chatgpt/{model}"}}])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    store: Final = await _managed_chat_store(db, Privacy(scope="user"))
    conn: Final = store.gateway_reader()
    budget: Final = Budget(scope="organization", period="monthly", amount_micros=1_000_000, mode="block")
    revision: Final = Revision(operation_id="budget", expected_version=0)
    await publish(conn, "org", "budgets", "operator", revision, Budgets(rules=(budget,)))
    chat: Final = Chat(model="demo", messages=(Message(role="user", content="Hello"),), max_tokens=64)
    call: Final = await admit(store, "org", "bound", chat, None)
    pending: Final = (await entries(conn, "org"))[0]
    rate: Final = pending.snapshot.rate
    assert rate is not None and pending.reserved > 0
    assert (await balances(conn, "org"))[0].reserved == pending.reserved
    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "9")
    for status in ("failure", "success"):
        await db.litellm_spendlogs.create(
            data={
                "request_id": uuid4().hex,
                "litellm_call_id": call.call_id,
                "organization_id": "org",
                "api_key": "bound",
                "spend": spend,
                "cache_hit": str(cache_hit),
                "prompt_tokens": 20,
                "completion_tokens": 30,
                "total_tokens": 50,
                "status": status,
                "model": model,
                "call_type": "completion",
                "startTime": _START,
                "endTime": _START,
            }
        )
    expected: Final = 2100 if spend else 0 if cache_hit else rate.price(20, 30)
    settled: Final = await entries(conn, "org")
    assert settled == await entries(conn, "org")
    assert [(row.status, row.amount, row.reserved) for row in settled] == [("settled", expected, 0)]
    balance: Final = (await balances(conn, "org"))[0]
    assert (balance.spent, balance.reserved, balance.available) == (expected, 0, budget.amount_micros - expected)


async def _console_client(db: Prisma, scopes: tuple[str, ...]) -> AsyncClient:
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from litellm.proxy.management_endpoints.askpepio import get_askpepio_auth_service, router
    from litellm.proxy.management_endpoints.askpepio.gateway_api import runtime_store

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    config: Final = load_askpepio_config({})
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    await store.ensure_org_admin_grant(
        issuer="issuer", subject="admin", litellm_user_id="admin/operator", scopes=scopes
    )
    await store.upsert_organization_membership(user_id="admin/operator", organization_id="org", user_role="org_admin")
    bearer: Final = secrets.token_urlsafe(32)
    await store.create_mgmt_session(
        MgmtSessionCreate(
            token_hash=sha256_hex(bearer),
            jti="jti",
            client_id=config.console_client_id,
            issuer="issuer",
            subject="admin",
            litellm_user_id="admin/operator",
            sid="session",
            org_id="org",
            scopes=scopes,
            expires_at=_CUTOFF,
        )
    )
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=RedisReplayStore(None))
    auth: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=_START.timestamp)
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[runtime_store] = lambda: store
    app.dependency_overrides[get_askpepio_auth_service] = lambda: auth
    return AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers={"Authorization": f"Bearer {bearer}"}
    )


async def test_gateway_console_isolates_tenants_and_does_not_bill_previews(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    scopes: Final = ("usage.read", "gateway.privacy.write", "gateway.privacy.test")
    base: Final = "/management/v1/askpepio/organizations/org"
    url: Final = base + "/gateway/privacy"
    payload: Final = {
        "operation_id": "edit",
        "expected_version": 0,
        "privacy": {
            "scope": "attachments",
            "rules": {"SECRET": "mask"},
            "keywords": [{"rule_id": "k", "term": "星辰计划", "mandatory": True}],
        },
    }
    async with await _console_client(db, scopes) as http:
        monkeypatch.delenv("ASKPEPIO_GATEWAY_V2_ENABLED", raising=False)
        assert (await http.put(url, json=payload)).status_code == 503
        monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
        assert (await http.put(url.replace("/org/", "/other/"), json=payload)).status_code == 403
        saved = await http.put(url, json=payload)
        assert saved.status_code == 200, saved.text
        assert (await http.put(url, json=payload)).json() == saved.json()
        assert (await http.put(url, json={**payload, "operation_id": "late"})).status_code == 409
        sample = await http.post(
            url + "/test", json={"body": "星 辰　计划 public@test.org", "attachment": "file@test.org"}
        )
        assert sample.status_code == 200
        assert "public@test.org" in sample.text and "file@test.org" not in sample.text and "星" not in sample.text
        masked = await http.post(url + "/test", json={"attachment": "API_KEY=" + "synthetic"})
        assert not masked.json()["blocked"] and masked.json()["texts"] == ["", "[REDACTED]"]
        assert "synthetic" not in masked.text
        report = await http.get(base + "/task-runs/missing/usage")
        assert report.status_code == 200 and "cost" not in report.json() and report.json()["total_tokens"] is None
        assert (await http.get(base + "/budgets")).status_code == 403
        assert (await http.get(url)).status_code == 403
        assert await db.query_raw('SELECT count(*) AS n FROM "AskPepio_GatewayCall"') == [{"n": 0}]


async def test_multimodel_run_reconciles_receipts_with_original_prices(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The design's three-call run pays once per request, even after a price change."""
    from fastapi import HTTPException

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import (
        Context,
        Manifest,
        close_run,
        entries,
        publish,
        register,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import (
        Catalog,
        ModelRule,
        Privacy,
        Revision,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import Provider, Providers
    from litellm.proxy.management_endpoints.askpepio.gateway_reports import task
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, Message, admit

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "5")
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/managed-" + name,
                    "api_key": "local",
                    "api_base": "https://example.org/v1",
                },
                "model_info": {
                    "input_cost_per_token": p / 1_000_000,
                    "output_cost_per_token": c / 1_000_000,
                    "max_input_tokens": i,
                    "max_output_tokens": o,
                },
            }
            for name, p, c, i, o in (("full", 4, 16, 4096, 1024), ("mini", 0.8, 3.2, 4096, 1024))
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    conn: Final = store.gateway_reader()
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    await store.upsert_organization_membership(user_id="alice", organization_id="org", user_role="internal_user")
    await store.upsert_organization_membership(user_id="bob", organization_id="org", user_role="internal_user")
    await db.litellm_verificationtoken.create(
        data={"token": "bound", "user_id": "alice", "organization_id": "org", "models": ["full", "mini", "private"]}
    )
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "pc",
            "key_id": "bound",
            "binding_version": 1,
            "created_at": _START,
        }
    )
    catalog: Final = Catalog(
        default="mini",
        models=(
            ModelRule(model="full", name="Full", members=("alice",)),
            ModelRule(model="mini", name="Mini"),
            ModelRule(model="private", name="Private", members=("bob",)),
        ),
    )
    await publish(conn, "org", "models", "admin", Revision(expected_version=0, operation_id="models"), catalog)
    await publish(
        conn, "org", "privacy", "admin", Revision(expected_version=0, operation_id="privacy"), Privacy(scope="all")
    )
    # Existing enterprises may have a provider binding predating the read-only directory.
    provider: Final = Provider(
        provider_id="p", name="Legacy", endpoint="https://example.org/v1", protocol="openai", credential="OLD_REF"
    )
    await publish(
        conn,
        "org",
        "providers",
        "admin",
        Revision(expected_version=0, operation_id="old"),
        Providers(items=(provider,)),
    )
    await db.execute_raw(
        """UPDATE "AskPepio_GatewayRevision" SET payload=jsonb_set(payload, '{models,1}',
        (payload #> '{models,1}') || '{"provider_id":"p","code":"managed-mini"}'::jsonb)
        WHERE org_id='org' AND resource='models'"""
    )
    messages: Final = (Message(role="user", content="synthetic"),)
    with pytest.raises(HTTPException, match="outside_model_scope"):
        await admit(store, "org", "bound", Chat(model="private", messages=messages), None)
    for name, model, prompt, completion in (
        ("a", "full", 3248, 612),
        ("b", "mini", 2000, 500),
        ("c", "mini", 1000, 200),
    ):
        ctx = Context(member_id="alice", instance_id="pc", agent_id="writer", request_id=name, run_id="example")
        cid = await register(conn, "org", ctx)
        chat = Chat(model=model, messages=messages)
        accepted = await admit(store, "org", "bound", chat, cid)
        if model == "mini":
            assert accepted.sanitized()["caching"] is False
            assert "user_config" not in accepted.sanitized()
        with pytest.raises(HTTPException, match="request_already_admitted"):
            await admit(store, "org", "bound", chat, cid)
        # Simulate an in-flight request admitted before FX snapshots existed.
        if name == "b":
            await db.execute_raw(
                """UPDATE "AskPepio_GatewayCall" SET snapshot=snapshot-'usd_cny_rate' WHERE request_id='b'"""
            )
        await db.litellm_spendlogs.create(
            data={
                "request_id": uuid4().hex,
                "litellm_call_id": accepted.call_id,
                "spend": {"a": 0.022784, "b": 0.0001, "c": 0.00144}[name],
                "organization_id": "org",
                "api_key": "bound",
                "total_tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "status": "success",
                "model": model,
                "call_type": "completion",
                "startTime": _START,
                "endTime": _START,
            }
        )
    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "8")
    monkeypatch.setattr(proxy_server, "llm_router", None)
    manifest: Final = Manifest(member_id="alice", instance_id="pc", agent_id="writer", request_ids=("a", "b", "c"))
    await close_run(conn, "org", "example", manifest, Revision(expected_version=0, operation_id="close"))
    rows: Final = await entries(conn, "org", runs=("example",))
    report: Final = task("example", rows, True, limit=1, manifest=manifest)
    assert report["usage_status"] == "complete" and report["total_tokens"] == 7560
    assert {row.request_id: row.amount for row in rows} == {"a": 113920, "b": 16000, "c": 7200}
    assert report["cost"] == {
        "currency": "CNY",
        "settled_micros": 137120,
        "pending_estimate_micros": 0,
        "pending_count": 0,
        "charged_request_count": 3,
        "billable_tokens": 7560,
        "status": "settled",
    }
    assert "snapshot" not in str(task("example", rows, False, manifest=manifest))


async def test_repairs_lock_price_history_release_only_stale_reservations_and_survive_replay(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.askpepio.gateway_corrections import (
        Correction,
        exceptions,
        history,
        repair,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import (
        Entry,
        Snapshot,
        Usage,
        entries,
        reconcile,
        record,
    )

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    conn: Final = store.gateway_reader()
    pending: Final = Entry(
        call_id="call",
        org_id="org",
        member_id="alice",
        instance_id="pc",
        agent_id="agent",
        run_id="task",
        request_id="held",
        model="demo",
        created_at=datetime.now(timezone.utc),
        status="pending",
        reserved=3000,
        amount=None,
        usage=None,
        audit={},
        snapshot=Snapshot(rate=None, model_name="Demo", catalog_version=1),
    )
    await record(conn, pending)
    usage: Final = Usage(
        input_tokens=20,
        output_tokens=30,
        total_tokens=50,
        attempts=1,
        billable_tokens=50,
        billable_input=20,
        billable_output=30,
        provider="test",
        actual_model="demo",
        duration_ms=10,
    )
    await record(conn, pending.model_copy(update={"call_id": "second", "request_id": "unpriced", "status": "unpriced"}))
    await db.query_raw(
        'UPDATE "AskPepio_GatewayCall" SET usage=$1::jsonb WHERE call_id=$2 RETURNING call_id',
        usage.model_dump_json(),
        "second",
    )

    async def apply(request_id: str, op: Correction) -> int:
        async with store.gateway_transaction("org") as tx:
            return (await repair(tx, "org", request_id, "admin/operator", op)).version

    release: Final = Correction(
        operation_id="release", expected_version=0, action="release", evidence_id="case1", expected_status="pending"
    )
    with pytest.raises(HTTPException, match="reservation_in_flight"):
        await apply("held", release)
    await db.query_raw(
        "UPDATE \"AskPepio_GatewayCall\" SET created_at=$1::timestamptz AT TIME ZONE 'UTC' RETURNING call_id", _START
    )
    assert {r.request_id for r in await exceptions(conn, "org", 10, 0)} == {"held", "unpriced"}
    assert await asyncio.gather(apply("held", release), apply("held", release)) == [1, 1]
    price: Final = Correction(
        operation_id="price",
        expected_version=0,
        action="price",
        evidence_id="case2",
        expected_status="unpriced",
        rate_version="v1",
    )
    monkeypatch.delenv("ASKPEPIO_CNY_RATE_HISTORY", raising=False)
    with pytest.raises(HTTPException, match="historical_rate_required"):
        await apply("unpriced", price)
    monkeypatch.setenv(
        "ASKPEPIO_CNY_RATE_HISTORY",
        json.dumps(
            [
                {
                    "org_id": "org",
                    "model": "demo",
                    "starts_at": _START.isoformat(),
                    "ends_at": _CUTOFF.isoformat(),
                    "rate": {
                        "version": "v1",
                        "provider": "demo",
                        "input_price": 40,
                        "output_price": 60,
                        "input_limit": 100,
                        "output_limit": 100,
                    },
                }
            ]
        ),
    )
    assert await apply("unpriced", price) == 1
    assert not await exceptions(conn, "org", 10, 0)
    rows: Final = await entries(conn, "org", runs=("task",))
    assert {(r.request_id, r.status, r.amount, r.reserved) for r in rows} == {
        ("held", "failed", None, 0),
        ("unpriced", "settled", 2600, 0),
    }
    adjust: Final = Correction(
        operation_id="adjust",
        expected_version=1,
        action="adjust",
        evidence_id="case3",
        expected_status="settled",
        expected_amount_micros=2600,
        amount_micros=1000,
    )
    assert await apply("unpriced", adjust) == 2
    assert await apply("unpriced", price) == 1
    with pytest.raises(HTTPException, match="operation_conflict"):
        await apply("unpriced", adjust.model_copy(update={"amount_micros": 0}))
    assert len(await history(conn, "org", "unpriced")) == 2
    assert not await history(conn, "other", "unpriced")
    assert (await entries(conn, "org", request_id="unpriced"))[0].amount == 1000

    # A successful receipt arrives after the hold was released and the normal 24h scan has closed.
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "pc",
            "key_id": "bound",
            "binding_version": 1,
            "created_at": _START,
        }
    )
    await db.litellm_spendlogs.create(
        data={
            "request_id": uuid4().hex,
            "litellm_call_id": "call",
            "organization_id": "org",
            "api_key": "bound",
            "total_tokens": 50,
            "prompt_tokens": 20,
            "completion_tokens": 30,
            "status": "success",
            "model": "demo",
            "call_type": "completion",
            "startTime": _START,
            "endTime": _START,
        }
    )
    assert await reconcile(conn, "other", request_id="held") == 0
    assert await reconcile(conn, "org", request_id="held") == 1
    assert await reconcile(conn, "org", request_id="held") == 0
    late: Final = price.model_copy(update={"operation_id": "late", "expected_version": 1, "evidence_id": "case4"})
    assert await asyncio.gather(apply("held", late), apply("held", late)) == [2, 2]
    repaired: Final = await entries(conn, "org", runs=("task",))
    assert {r.request_id: r.amount for r in repaired} == {"held": 2600, "unpriced": 1000}


async def _enable_daily_reports(db: Prisma) -> None:
    from litellm_proxy_extras.destructive_migrations import split_statements

    migrations: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
    sql: Final = (migrations / "20261218030000_enterprise_daily_summary/migration.sql").read_text()
    async with db.tx() as tx:
        for statement in split_statements(sql):
            await tx.execute_raw(statement)


async def test_cached_ledger_windows_isolate_both_sides_of_midnight(db: Prisma) -> None:
    await db.execute_raw(
        """INSERT INTO "AskPepio_GatewayCall"
        (org_id,call_id,member_id,instance_id,request_id,model,status,created_at,reserved,amount,snapshot,audit)
        SELECT 'org',id,'alice','pc',id,'demo','settled',at_utc,0,40,
               '{"rate":null,"model_name":"Demo","catalog_version":1}'::jsonb,'{"outcome":"replaced"}'::jsonb
        FROM (VALUES ('before',timestamp '2024-02-28 15:59:59.999'),('after',timestamp '2024-02-28 16:00:00'))
             AS calls(id,at_utc)"""
    )
    base: Final = "/management/v1/askpepio/organizations/org"
    midnight: Final = "2024-02-29T00:00:00+08:00"
    async with await _console_client(db, ("gateway.audit.read", "cost.read")) as http:
        detail: Final = await http.get(base + "/gateway/requests/before")
        assert detail.status_code == 200, detail.text
        for path in ("/gateway/requests", "/gateway/privacy/events", "/costs/transactions"):
            for start, end, expected in (
                ("2024-02-28T15:59:59.999Z", midnight, "before"),
                (midnight, "2024-02-28T16:00:00.001Z", "after"),
            ):
                response = await http.get(base + path, params={"from": start, "to": end})
                assert response.status_code == 200, response.text
                assert [row["request_id"] for row in response.json()["rows"]] == [expected]
        assert (await http.get(base + "/gateway/requests/after")).json()["request_id"] == "after"


async def test_calendar_switches_from_all_history_to_an_explicit_day(db: Prisma) -> None:
    await _enable_daily_reports(db)
    base: Final = "/management/v1/askpepio/organizations/org"
    async with await _console_client(db, ("usage.read", "cost.read")) as http:
        history: Final = await http.get(base + "/usage/summary?range=all")
        assert history.status_code == 200, history.text
        daily: Final = await http.get(base + "/costs/daily?from=2024-02-29&to=2024-02-29")
        assert daily.status_code == 200, daily.text
        assert [day["date"] for day in daily.json()["days"]] == ["2024-02-29"]
        assert daily.json()["totals"]["cost"]["settled_micros"] == 0


async def test_ledger_admission_time_drives_beijing_charge_day(db: Prisma) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Entry, Snapshot, record

    await _enable_daily_reports(db)
    base: Final = "/management/v1/askpepio/organizations/org"
    day: Final = "?from=2024-02-28&to=2024-02-29"
    midnight: Final = datetime(2024, 2, 29, tzinfo=timezone(timedelta(hours=8)))
    async with await _console_client(db, ("cost.read", "gateway.audit.read")) as http:
        async with db.tx() as tx:
            await tx.execute_raw("SET LOCAL TIME ZONE 'Asia/Shanghai'")
            for name, ts in (("before", midnight - timedelta(microseconds=1)), ("after", midnight)):
                await record(
                    tx,
                    Entry(
                        call_id=name,
                        org_id="org",
                        member_id="alice",
                        instance_id="pc",
                        agent_id=None,
                        run_id=None,
                        request_id=name,
                        model="demo",
                        created_at=ts,
                        status="pending",
                        reserved=100,
                        amount=None,
                        snapshot=Snapshot(rate=None, model_name="Demo", catalog_version=1),
                        audit={},
                        usage=None,
                    ),
                )
        await db.execute_raw(
            """UPDATE "AskPepio_GatewayCall" SET status='settled', reserved=0,
               amount=CASE request_id WHEN 'before' THEN 40 ELSE 70 END WHERE org_id='org'"""
        )
        before: Final = await http.get(base + "/gateway/requests/before")
        assert datetime.fromisoformat(before.json()["created_at"].replace("Z", "+00:00")) == midnight - timedelta(
            milliseconds=1
        )
        report: Final = await http.get(base + "/costs/daily" + day)
        assert report.status_code == 200, report.text
        assert [(d["date"], d["cost"]["settled_micros"]) for d in report.json()["days"]] == [
            ("2024-02-28", 40),
            ("2024-02-29", 70),
        ]
        assert report.json()["totals"]["cost"]["settled_micros"] == 110


async def test_calendar_summary_keeps_old_totals_and_applies_late_corrections_to_original_day(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _enable_daily_reports(db)
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    base: Final = "/management/v1/askpepio/organizations/org"
    usage: Final = base + "/usage/summary"
    settings: Final = base + "/usage/settings"
    scopes: Final = ("usage.read", "cost.read", "usage.settings.write")
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "pc",
            "key_id": "retired",
            "binding_version": 1,
            "is_current": False,
        }
    )
    await db.execute_raw(
        """INSERT INTO "LiteLLM_SpendLogs"
        (organization_id, request_id, api_key, "user", model,call_type,total_tokens,prompt_tokens,"startTime","endTime")
        VALUES ('org','old','retired','wrong','demo','chat',10,10,'2024-02-28 15:59:59',now()),
               ('org','first','retired','wrong','demo','chat',20,20,'2024-02-28 16:00:00',now()),
               ('other','foreign','retired','alice','demo','chat',99,99,'2024-02-28 16:00:00',now())"""
    )
    await db.execute_raw(
        """INSERT INTO "AskPepio_GatewayCall"
        (org_id,call_id,member_id,instance_id,request_id,model,status,created_at,reserved,amount,snapshot,audit)
        VALUES ('org','aa','alice','pc','r1','demo','settled','2024-02-28 15:59:59',0,40,'{}','{}'),
               ('org','bb','alice','pc','r2','demo','pending','2024-02-28 16:00:00',120,NULL,'{}','{}')"""
    )
    day: Final = "?from=2024-02-29&to=2024-02-29&member_id=alice&instance_id=pc&model=demo"
    async with await _console_client(db, scopes) as http:
        assert (await http.get(usage.replace("/org/", "/other/"))).status_code == 403
        first, second = await asyncio.gather(http.get(usage + day), http.get(usage + day))
        assert first.status_code == second.status_code == 200, first.text
        assert first.json() == second.json()
        assert first.json()["days"] == [
            {
                "date": "2024-02-29",
                "calls": 1,
                "input_tokens": 20,
                "output_tokens": 0,
                "total_tokens": 20,
                "cost": {
                    "currency": "CNY",
                    "settled_micros": 0,
                    "pending_estimate_micros": 120,
                    "pending_count": 1,
                    "charged_request_count": 0,
                    "status": "pending",
                },
            }
        ]
        edit: Final = {"expected_version": 0, "operation_id": "start", "default_start_date": "2024-02-29"}
        saved: Final = await http.put(settings, json=edit)
        assert saved.status_code == 200, saved.text
        assert saved.json() == (await http.get(settings)).json() == (await http.put(settings, json=edit)).json()
        assert (await http.put(settings, json={**edit, "operation_id": "stale"})).status_code == 409
        assert (await http.get(usage)).json()["totals"]["total_tokens"] == 20
        assert (await http.get(usage + "?range=all")).json()["totals"]["total_tokens"] == 30
        await db.execute_raw("""DELETE FROM "LiteLLM_SpendLogs" WHERE request_id='old'""")
        await db.execute_raw(
            """INSERT INTO "LiteLLM_SpendLogs"
            (organization_id,request_id,api_key,model,call_type,total_tokens,"startTime","endTime")
            VALUES ('org','retry','retired','demo','chat',5,'2024-02-29 15:59:59',now())"""
        )
        await db.execute_raw("""UPDATE "LiteLLM_SpendLogs" SET total_tokens=7 WHERE request_id='retry'""")
        await db.execute_raw(
            """UPDATE "AskPepio_GatewayCall" SET status='settled',reserved=0,amount=80 WHERE call_id='bb'"""
        )
        await db.execute_raw("""UPDATE "AskPepio_GatewayCall" SET amount=70 WHERE call_id='bb'""")
        result: Final = (await http.get(usage + day)).json()["totals"]
        assert result == {
            "calls": 2,
            "total_tokens": 27,
            "input_tokens": None,
            "output_tokens": None,
            "cost": {
                "currency": "CNY",
                "settled_micros": 70,
                "pending_estimate_micros": 0,
                "pending_count": 0,
                "charged_request_count": 1,
                "status": "settled",
            },
        }
        assert (await http.get(base + "/costs/daily" + day)).json()["totals"] == {"cost": result["cost"]}
        full: Final = (await http.get(usage + "?range=all")).json()
        assert full["from"] == full["earliest_available_date"] == "2024-02-28"
        assert full["totals"]["total_tokens"] == 37
        assert full["totals"]["cost"]["settled_micros"] == 110
        assert (await http.get(usage + day.replace("pc", "absent"))).json()["totals"]["calls"] == 0
        assert (await http.get(usage + "?from=2024-03-01&to=2024-02-29")).status_code == 422
        assert (await http.get(usage + "?from=2024-01-01T00:00:00Z")).status_code == 422
        reset: Final = await http.put(
            settings, json={"expected_version": 1, "operation_id": "reset", "default_start_date": None}
        )
        assert reset.json() == {"version": 2, "payload": {"default_start_date": None}}
        assert len((await http.get(usage)).json()["days"]) == 30


async def test_read_only_calendar_hides_charges_and_cannot_reset_defaults(db: Prisma) -> None:
    await _enable_daily_reports(db)
    base: Final = "/management/v1/askpepio/organizations/org"
    async with await _console_client(db, ("usage.read",)) as http:
        report: Final = await http.get(base + "/usage/summary?range=90d")
        assert report.status_code == 200, report.text
        assert len(report.json()["days"]) == 90
        assert "cost" not in report.text
        assert (await http.get(base + "/costs/daily?range=all")).status_code == 403
        assert (
            await http.put(
                base + "/usage/settings",
                json={"expected_version": 0, "operation_id": "reset", "default_start_date": None},
            )
        ).status_code == 403
        empty: Final = (await http.get(base + "/usage/summary?range=all")).json()
        assert empty["from"] is None and empty["days"] == [] and empty["totals"]["total_tokens"] == 0


async def test_long_report_exceeds_detail_limit_and_separates_cost_only_history(db: Prisma) -> None:
    await _enable_daily_reports(db)
    await db.execute_raw(
        """INSERT INTO "LiteLLM_SpendLogs"
        (organization_id,request_id,model,call_type,total_tokens,"startTime","endTime")
        SELECT 'org','call-'||i,'demo','chat',3,'2024-01-01'::timestamp + i%400 * interval '1 day',now()
        FROM generate_series(1,50001) i"""
    )
    await db.execute_raw(
        """INSERT INTO "AskPepio_GatewayCall"
        (org_id,member_id,instance_id,request_id,model,status,created_at,reserved,amount,snapshot,audit,call_id)
        SELECT 'org','alice','pc',request_id,'demo','settled',"startTime",0,25,'{}','{}',request_id
        FROM "LiteLLM_SpendLogs" WHERE organization_id='org'"""
    )
    base: Final = "/management/v1/askpepio/organizations/org"
    async with await _console_client(db, ("usage.read", "cost.read")) as http:
        response: Final = await http.get(base + "/usage/summary?from=2024-01-01&to=2025-02-03")
        assert response.status_code == 200, response.text[:200]
        data: Final = response.json()
        assert len(data["days"]) == 400 and data["coverage"] == "available_history"
        assert data["has_unattributed"] is True and data["totals"]["calls"] == 50001
        assert sum(d["total_tokens"] for d in data["days"]) == data["totals"]["total_tokens"] == 150003
        assert (
            sum(d["cost"]["settled_micros"] for d in data["days"])
            == data["totals"]["cost"]["settled_micros"]
            == 1250025
        )
        costs: Final = await http.get(base + "/costs/daily?range=all")
        assert costs.json()["totals"] == {"cost": data["totals"]["cost"]}
        assert "total_tokens" not in costs.text and "has_unattributed" not in costs.text


async def _managed_chat_store(db: Prisma, privacy: Privacy) -> PrismaAskPepioStore:
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Catalog, ModelRule, Revision

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    await store.upsert_organization_membership(user_id="bob", organization_id="org", user_role="internal_user")
    await db.litellm_verificationtoken.create(
        data={"token": "bound", "user_id": "alice", "organization_id": "org", "models": ["demo", "private"]}
    )
    await db.askpepio_instancekeybinding.create(
        data={
            "org_id": "org",
            "member_id": "alice",
            "instance_id": "device",
            "key_id": "bound",
            "binding_version": 1,
        }
    )
    catalog: Final = Catalog(
        default="demo",
        models=(
            ModelRule(model="demo", name="Demo"),
            ModelRule(model="private", name="Private", members=("bob",)),
        ),
    )
    for resource, policy in (("privacy", privacy), ("models", catalog)):
        await publish(
            store.gateway_reader(),
            "org",
            resource,
            "operator",
            Revision(expected_version=0, operation_id=resource),
            policy,
        )

    return store


async def _set_device_lifetime(db: Prisma, state: str) -> None:
    now: Final = datetime.now(timezone.utc)
    expiry: Final = {"expired": now - timedelta(hours=1), "future": now + timedelta(hours=1)}.get(state)
    await db.litellm_verificationtoken.update(
        where={"token": "bound"}, data={"blocked": state == "blocked", "expires": expiry}
    )


@pytest.mark.parametrize("include_metadata", (False, True))
@pytest.mark.parametrize(
    "state",
    [
        # Keep the original metadata-only case IDs for revocation without changing the key's expiry.
        pytest.param("revoked_before_expiry", id=pytest.HIDDEN_PARAM),
        "blocked",
        "expired",
        "future",
        "unbounded",
    ],
)
async def test_device_catalog_filters_key_aliases_and_rechecks_a_cached_identity_after_revocation(
    db: Prisma, monkeypatch: pytest.MonkeyPatch, include_metadata: bool, state: str
) -> None:
    from fastapi import HTTPException

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import admission_snapshot

    store: Final = await _managed_chat_store(db, Privacy())
    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "6.95")
    names: Final = ("demo", "private")
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/demo", "api_key": "local"}} for name in names
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db))
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    key: Final = UserAPIKeyAuth(token="ordinary", org_id="org", models=list(names), aliases={"shortcut": "demo"})
    device: Final = key.model_copy(update={"token": "bound", "metadata": {"askpepio_instance_id": "device"}})
    ordinary: Final = await proxy_server.model_list(user_api_key_dict=key, include_metadata=include_metadata)
    assert {row["id"] for row in ordinary["data"]} == {"demo", "private", "shortcut"}
    if state == "revoked_before_expiry":
        await _set_device_lifetime(db, "future")
    managed: Final = await proxy_server.model_list(user_api_key_dict=device, include_metadata=include_metadata)
    assert [row["id"] for row in managed["data"]] == ["demo"]

    if state == "revoked_before_expiry":
        await db.litellm_verificationtoken.update(where={"token": "bound"}, data={"blocked": True})
    else:
        await _set_device_lifetime(db, state)
    if state in ("unbounded", "future"):
        again: Final = await proxy_server.model_list(user_api_key_dict=device, include_metadata=include_metadata)
        assert [row["id"] for row in again["data"]] == ["demo"]
        await admission_snapshot(store.gateway_reader(), "org", "bound", None, "demo")
        return
    with pytest.raises(HTTPException, match="invalid_instance_or_context") as denied:
        await proxy_server.model_list(user_api_key_dict=device, include_metadata=include_metadata)
    assert denied.value.status_code == 403
    with pytest.raises(HTTPException, match="invalid_instance_or_context") as rejected:
        await admission_snapshot(store.gateway_reader(), "org", "bound", None, "demo")
    assert rejected.value.status_code == 403


@pytest.mark.parametrize("state", ["blocked", "expired", "future", "unbounded"])
@pytest.mark.parametrize("retry", [False, True])
async def test_managed_dispatch_rechecks_device_lifetime_before_reserving(db: Prisma, state: str, retry: bool) -> None:
    from fastapi import HTTPException

    from litellm.llms.openai.chat_attempts import ChatAttempt
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import entries
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit

    store: Final = await _managed_chat_store(db, Privacy(scope="all"))
    reader: Final = store.gateway_reader()
    text: Final = "contact@example.org"
    chat: Final = Chat.model_validate({"model": "demo", "messages": [{"role": "user", "content": text}]})
    managed: Final = await admit(store, "org", "bound", chat, None)
    alias: Final = managed.messages[0].content
    assert isinstance(alias, str) and alias != text and await managed.display(alias) == text
    persist: Final = managed.observe("org").persist
    assert persist is not None
    sent: Final = ChatAttempt("first", _START.isoformat(), state="reserved", kind="primary", model_group="demo")
    if retry:
        await persist((sent,))
    await _set_device_lifetime(db, state)
    if retry:
        # A completed response still needs its audit entry after revocation.
        headers = ChatAttempt(
            "first", _START.isoformat(), state="headers", http_status=504, kind="primary", model_group="demo"
        )
        await persist((headers,))
        (logged,) = await entries(reader, "org")
        attempts = logged.audit["outbound_attempts"]
        assert isinstance(attempts, list) and len(attempts) == 1 and attempts[0]["state"] == "headers"
        pending = (
            headers,
            ChatAttempt("second", _START.isoformat(), state="reserved", kind="retry", model_group="demo"),
        )
    else:
        pending = (sent,)
    if state in ("unbounded", "future"):
        assert await managed.display(alias) == text
        await persist(pending)
        (accepted,) = await entries(reader, "org")
        events = accepted.audit["outbound_attempts"]
        assert isinstance(events, list) and len(events) == len(pending) and events[-1]["state"] == "reserved"
        return
    assert await managed.display(alias) == alias
    before: Final = await entries(reader, "org")
    with pytest.raises(HTTPException, match="managed_policy_changed") as denied:
        await persist(pending)
    assert denied.value.status_code == 403 and denied.value.headers == {"X-Request-ID": managed.call_id}
    assert await entries(reader, "org") == before


@pytest.mark.parametrize("resource", ("privacy", "models"))
async def test_tightening_policy_withholds_inflight_personal_data_and_denies_the_next_call(
    db: Prisma, resource: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Catalog, ModelRule, Revision
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit

    store: Final = await _managed_chat_store(db, Privacy(scope="all"))
    email: Final = "contact@example.org"
    chat: Final = Chat.model_validate({"model": "demo", "messages": [{"role": "user", "content": email}]})
    pending: Final = await admit(store, "org", "bound", chat, None)
    alias: Final = pending.messages[0].content
    assert email not in alias
    assert await pending.display(alias) == email

    policy, reason = (
        (Privacy(scope="all", rules={"EMAIL": "block"}), "privacy_blocked")
        if resource == "privacy"
        else (
            Catalog(default="demo", models=(ModelRule(model="demo", name="Demo", members=("bob",)),)),
            "outside_model_scope",
        )
    )
    await publish(
        store.gateway_reader(),
        "org",
        resource,
        "operator",
        Revision(expected_version=1, operation_id="tighten"),
        policy,
    )
    assert await pending.display(alias) == alias
    with pytest.raises(HTTPException, match=reason) as denied:
        await admit(store, "org", "bound", chat, None)
    assert denied.value.status_code == 403


async def test_managed_image_passthrough_preserves_vision_input_and_audits_without_payload(db: Prisma) -> None:
    import base64
    import io
    import json

    from PIL import Image

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit

    store: Final = await _managed_chat_store(db, Privacy())
    buffer: Final = io.BytesIO()
    Image.new("RGB", (32, 32), "green").save(buffer, format="PNG")
    image: Final = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    content: Final = [
        {"type": "text", "text": "What color is this?"},
        {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
    ]
    messages: Final = [{"role": "user", "content": content}]
    body: Final = {"model": "demo", "metadata": {"pii_replace": False}, "messages": messages}
    fields, layout = expand(json.dumps(body).encode())
    managed: Final = await admit(store, "org", "bound", Chat.model_validate(fields), None, layout=layout)
    assert managed.sanitized()["messages"] == messages
    audit: Final = await db.query_raw('SELECT audit FROM "AskPepio_GatewayCall" WHERE call_id=$1', managed.call_id)
    assert audit[0]["audit"]["inline_attachments"] == 1
    assert audit[0]["audit"]["outcome"] == "disabled" and image not in json.dumps(audit)


async def test_managed_tool_replay_respects_member_access_and_privacy(db: Prisma) -> None:
    import json

    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit
    from litellm.types.utils import ModelResponse

    store: Final = await _managed_chat_store(db, Privacy(scope="all"))
    text: Final = "contact@example.org"
    call: Final = {
        "type": "function",
        "id": "call_1",
        "function": {"name": "lookup", "arguments": json.dumps({"q": text})},
    }
    body: Final = {
        "model": "demo",
        "store": False,
        "stream": True,
        "metadata": {
            "session_id": "private-session",
            "pii_replace": False,
            "user_api_key_user_id": "bob",
            "turn_off_message_logging": False,
            "context": {"contact": text},
        },
        "tool_choice": "auto",
        "tools": [
            {"type": "function", "function": {"name": "lookup", "description": text, "parameters": {"type": "object"}}}
        ],
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": text},
        ],
    }
    fields, layout = expand(json.dumps(body).encode())
    chat: Final = Chat.model_validate(fields)
    with pytest.raises(HTTPException, match="outside_model_scope"):
        await admit(store, "org", "bound", chat.model_copy(update={"model": "private"}), None, layout=layout)
    with pytest.raises(HTTPException, match="invalid_instance_or_context"):
        await admit(store, "org", "wrong", chat, None, layout=layout)
    managed: Final = await admit(store, "org", "bound", chat, None, layout=layout)
    outbound: Final = {**body, **managed.sanitized()}
    assert outbound["metadata"] == {"turn_off_message_logging": True}
    assert text not in json.dumps(outbound)
    assert outbound["tool_choice"] == "auto"
    assert managed.messages[-1].tool_call_id == "call_1"
    alias: Final = managed.messages[-1].content
    assert await managed.display(alias) == text

    async def split_alias() -> AsyncGenerator[str | bytes, None]:
        for char in alias:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": char}}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    async def visible_text() -> str:
        events: Final = [chunk async for chunk in managed.stream(split_alias())]
        assert events[-1] == "data: [DONE]\n\n"
        return "".join(json.loads(chunk[5:])["choices"][0]["delta"]["content"] for chunk in events[:-1])

    reply: Final = ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{**call, "function": {"name": "lookup", "arguments": json.dumps({"q": alias})}}],
                },
            }
        ]
    )

    async def tool_argument() -> str:
        result: Final = await managed.restored(reply)
        return json.loads(result.choices[0].message.tool_calls[0].function.arguments)["q"]

    assert await visible_text() == text
    assert await tool_argument() == text
    await db.litellm_verificationtoken.update(where={"token": "bound"}, data={"blocked": True})
    assert await visible_text() == alias
    assert await tool_argument() == alias
    assert managed.tools and managed.tools[0].function.description == alias
    assert managed.messages[1].tool_calls
    assert json.loads(managed.messages[1].tool_calls[0].function.arguments) == {"q": alias}
    audit: Final = await db.query_raw('SELECT audit FROM "AskPepio_GatewayCall" WHERE call_id=$1', managed.call_id)
    assert audit[0]["audit"]["count"] == 4
    assert "private-session" not in json.dumps(audit)
    assert text not in json.dumps(audit)


async def test_setup_permissions_are_per_membership_and_apply_to_live_sessions(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.management_endpoints.askpepio.models import SETUP_SCOPES

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    root: Final = "/management/v1/askpepio/organizations/org/gateway"
    url: Final = root + "/admins/admin"
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    async with await _console_client(db, ("usage.read", "gateway.privacy.read", "budget.read")) as http:
        await store.create_organization_with_budget(
            OrganizationCreateInput(organization_id="other", organization_alias="other", actor="setup")
        )
        await store.upsert_organization_membership(
            user_id="admin/operator", organization_id="other", user_role="org_admin"
        )
        assert (await http.get(url)).status_code == 403
        assert (await http.get(root + "/setup")).json()["scopes"] == ["budget.read", "gateway.privacy.read"]
        await store.upsert_platform_admin_grant(
            issuer="issuer",
            subject="operator",
            litellm_user_id="admin/platform",
            scopes=("org_admin.assign",),
            status="active",
        )
        platform: Final = secrets.token_urlsafe(32)
        await store.create_mgmt_session(
            MgmtSessionCreate(
                token_hash=sha256_hex(platform),
                jti="operator",
                client_id=load_askpepio_config({}).console_client_id,
                issuer="issuer",
                subject="operator",
                litellm_user_id="admin/platform",
                sid="platform",
                org_id="org",
                scopes=("org_admin.assign",),
                expires_at=_CUTOFF,
            )
        )
        headers: Final = {"Authorization": f"Bearer {platform}"}
        assert (await http.get(root + "/readiness", headers=headers)).json()["configured"] is False
        assert (await http.get(root + "/privacy", headers=headers)).status_code == 403
        assignment: Final = (await http.get(url, headers=headers)).json()["assignment"]
        edit: Final = {
            "assignment": assignment,
            "operation_id": "setup",
            "expected_version": 0,
            "permissions": {"scopes": sorted(SETUP_SCOPES)},
        }
        assert (await http.put(url.replace("/org/", "/other/"), headers=headers, json=edit)).status_code == 403
        assert (
            await http.put(url, headers=headers, json={**edit, "permissions": {"scopes": ["org.create"]}})
        ).status_code == 422
        result: Final = await http.put(url, headers=headers, json=edit)
        assert result.status_code == 200, result.text
        assert (await http.put(url, headers=headers, json=edit)).json() == result.json()
        assert (await http.get(url, headers=headers)).json()["version"] == 1
        assert (await http.get(root + "/setup")).json()["scopes"] == sorted(SETUP_SCOPES)
        other: Final = await store.get_organization_membership(user_id="admin/operator", organization_id="other")
        assert other and other.setup_scopes is None
        assert (await http.get(root + "/privacy")).status_code == 200
        revoke: Final = {
            **edit,
            "extended": True,
            "operation_id": "remove",
            "expected_version": 1,
            "permissions": {"scopes": []},
        }
        assert (await http.put(url, headers=headers, json=revoke)).status_code == 200
        assert (await http.get(root + "/privacy")).status_code == 403
        assert (await http.get(root + "/setup")).json()["scopes"] == []
        await store.delete_organization_membership(user_id="admin/operator", organization_id="org")
        assert (await http.get(url, headers=headers)).status_code == 404
        await store.upsert_organization_membership(
            user_id="admin/operator", organization_id="org", user_role="org_admin"
        )
        fresh: Final = (await http.get(url, headers=headers)).json()
        assert fresh["assignment"] != assignment and fresh["version"] == 0
        assert fresh["scopes"] == ["budget.read", "gateway.privacy.read"]
        assert (await http.put(url, headers=headers, json=edit)).status_code == 409
        legacy: Final = {
            **edit,
            "assignment": fresh["assignment"],
            "operation_id": "legacy",
            "permissions": {"scopes": []},
        }
        assert (await http.put(url, headers=headers, json=legacy)).status_code == 200
        assert (await http.get(root + "/setup")).json()["scopes"] == ["budget.read"]
        assert (await http.get(root + "/changes")).status_code == 403


async def test_setup_readiness_checks_organization_router_catalog_and_privacy(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.models import SETUP_SCOPES

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    monkeypatch.setenv("ASKPEPIO_TEMPLATE_KEY_ID", "test-template")
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/demo", "api_key": "local"}}
            for name in ("demo", "other")
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    root: Final = "/management/v1/askpepio/organizations/org/gateway"
    async with await _console_client(db, ("usage.read", *SETUP_SCOPES)) as http:
        await db.litellm_verificationtoken.create(
            data={"key_id": "test-template", "token": "template", "models": ["demo", "absent"], "blocked": True}
        )
        unfiltered: Final = await http.get(root + "/models")
        assert {row["model"] for row in unfiltered.json()["candidates"]} == {"demo", "other"}
        await db.litellm_organizationtable.update(where={"organization_id": "org"}, data={"models": ["demo"]})
        available: Final = await http.get(root + "/models")
        assert available.status_code == 200, available.text
        assert [row["model"] for row in available.json()["candidates"]] == ["demo"]
        assert available.json()["restricted"] == ["other"]
        for name, expected in (("other", 422), ("demo", 200)):
            body = {
                "operation_id": name,
                "expected_version": 0,
                "catalog": {"default": name, "models": [{"model": name, "name": name}]},
            }
            assert (await http.put(root + "/models", json=body)).status_code == expected
        partial: Final = (await http.get(root + "/setup")).json()
        assert not partial["configured"] and partial["models_version"] == 1 and partial["privacy_version"] == 0
        policy: Final = {"operation_id": "privacy", "expected_version": 0, "privacy": {"scope": "all"}}
        assert (await http.put(root + "/privacy", json=policy)).status_code == 200
        assert (await http.get(root + "/setup")).json()["configured"] is True
        monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "0")
        assert (await http.get(root + "/setup")).json() == {"enabled": False}


async def test_device_catalog_prioritizes_visible_default(db: Prisma, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Catalog, ModelRule, Revision

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    names: Final = ("alpha", "hidden", "zulu")
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/demo", "api_key": "local"}} for name in names
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db))
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    await store.upsert_organization_membership(user_id="bob", organization_id="org", user_role="internal_user")
    await db.litellm_verificationtoken.create(
        data={"token": "bound", "user_id": "alice", "organization_id": "org", "models": list(names)}
    )
    await db.askpepio_instancekeybinding.create(
        data={"org_id": "org", "member_id": "alice", "instance_id": "device", "key_id": "bound", "binding_version": 1}
    )
    catalog: Final = Catalog(
        default="zulu",
        models=tuple(ModelRule(model=n, name=n, members=("bob",) if n == "hidden" else None) for n in names),
    )
    await publish(
        store.gateway_reader(),
        "org",
        "models",
        "operator",
        Revision(expected_version=0, operation_id="models"),
        catalog,
    )
    auth: Final = UserAPIKeyAuth(
        token="bound", org_id="org", models=list(names), metadata={"askpepio_instance_id": "device"}
    )
    result: Final = await proxy_server._key_model_listing(auth, proxy_server.GLOBAL_ALIASES_ONLY, frozenset())
    assert [row["id"] for row in result.rows] == ["zulu", "alpha"]
    await store.upsert_organization_membership(user_id="alice", organization_id="org", user_role="internal_user")
    await publish(
        store.gateway_reader(),
        "org",
        "models",
        "operator",
        Revision(expected_version=1, operation_id="restrict-providers"),
        Catalog(default="zulu", models=catalog.models, member_providers={"alice": ("other",)}),
    )
    restricted: Final = await proxy_server._key_model_listing(auth, proxy_server.GLOBAL_ALIASES_ONLY, frozenset())
    assert not restricted.rows


async def test_provider_mappings_and_revision_diagnostics_are_scoped(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.models import SETUP_SCOPES

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    monkeypatch.setenv("ASKPEPIO_TEMPLATE_KEY_ID", "template")
    secret: Final = secrets.token_urlsafe(32)
    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "7.25")
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": "openai/" + name,
                        "api_key": secret,
                        "api_base": "https://example.org/v1",
                    },
                    "model_info": {"input_cost_per_token": 0.000002, "output_cost_per_token": 0.00001},
                }
                for name in ("demo", "outside")
            ]
        ),
    )
    base: Final = "/management/v1/askpepio/organizations/org/gateway"
    async with await _console_client(db, ("usage.read", *SETUP_SCOPES)) as http:
        await db.litellm_verificationtoken.create(data={"key_id": "template", "token": "template", "models": ["demo"]})
        await db.litellm_organizationtable.update(where={"organization_id": "org"}, data={"models": ["demo"]})
        assert (await http.put(base + "/providers", json={})).status_code == 405
        listed: Final = await http.get(base + "/providers")
        assert listed.status_code == 200, listed.text
        assert all(value not in listed.text for value in (secret, "example.org", "outside", "api_key"))
        groups: Final = listed.json()["models"]
        assert len(groups) == 1 and groups[0]["model"] == "demo" and groups[0]["providers"] == ["openai"]
        assert float(groups[0]["rate"]["input_price"]) == 14.5
        assert float(groups[0]["rate"]["output_price"]) == 72.5
        assert (await http.get(base + "/models")).json()["candidates"] == groups
        rule: Final = {"model": "demo", "name": "Demo", "provider_id": "p", "code": "upstream"}
        mapping: Final = {
            "expected_version": 0,
            "operation_id": "map",
            "catalog": {"default": "demo", "models": [rule]},
        }
        assert (await http.put(base + "/models", json=mapping)).status_code == 409
        changed: Final = {"default": "demo", "models": [{"model": "demo", "name": "Demo"}]}
        assert (await http.put(base + "/models", json={**mapping, "catalog": changed})).status_code == 200
        await db.execute_raw(
            """INSERT INTO "AskPepio_GatewayCall"
            (org_id,member_id,instance_id,call_id,request_id,model,status,reserved,snapshot,audit)
            VALUES ('org','a','d','c','r','demo','failed',0,$1::jsonb,$2::jsonb)""",
            json.dumps({"provider_id": "p", "provider_version": 1, "approval_version": "approved"}),
            json.dumps({"reason": secret, "messages": secret}),
        )
        connections: Final = (await http.get(base + "/providers")).json()["connections"]
        assert connections[0]["model"] == "demo" and connections[0]["status"] == "failed"
        result: Final = await http.get(base + "/changes")
        assert result.status_code == 200, result.text
        assert secret not in result.text and "TEST_ROUTE_REFERENCE" not in result.text
        assert {r["resource"] for r in result.json()["changes"]} == {"models"}
        assert result.json()["failures"][0]["reason"] == "failed"
        assert (await http.get(base.replace("/org/", "/other/") + "/changes")).status_code == 403


async def test_budget_readback_separates_config_from_live_balances(db: Prisma, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Catalog, ModelRule, Revision

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", None)
    url: Final = "/management/v1/askpepio/organizations/org/budgets"
    async with await _console_client(db, ("budget.read", "budget.write")) as http:
        store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
        await store.upsert_organization_membership(user_id="alice", organization_id="org", user_role="internal_user")
        await publish(
            store.gateway_reader(),
            "org",
            "models",
            "operator",
            Revision(expected_version=0, operation_id="catalog"),
            Catalog(default="demo", models=(ModelRule(model="demo", name="Demo"),)),
        )
        draft: Final = {
            "rules": [
                {"scope": scope, "target": target, "period": period, "mode": "block", "amount_micros": 10000}
                for scope, target, period in (
                    ("organization", None, "monthly"),
                    ("member", "alice", "daily"),
                    ("model", "demo", "daily"),
                )
            ]
        }
        edit: Final = {"operation_id": "budget", "expected_version": 0, "budgets": draft}
        result: Final = await http.put(url, json=edit)
        assert result.status_code == 200, result.text
        read: Final = (await http.get(url)).json()
        assert read["payload"] == result.json()["payload"]
        assert read["currency"] == "CNY" and read["targets"] == [
            {"model": "demo", "enabled": True, "priced": False, "max_output_tokens": None}
        ]
        assert len(read["rules"]) == 3 and all(r["available"] == 10000 for r in read["rules"])
        assert (await http.put(url, json=edit)).json() == result.json()
        assert (await http.put(url, json={**edit, "operation_id": "conflict"})).status_code == 409
        assert (await http.get(url.replace("/budgets", "/gateway/changes"))).status_code == 403


async def test_setup_failures_are_traceable_without_storing_request_content(
    db: Prisma, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from fastapi import HTTPException, Request

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import prepare

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db))
    auth: Final = UserAPIKeyAuth(token="bound", org_id="org", metadata={"askpepio_instance_id": "pc"})
    private: Final = secrets.token_urlsafe(24)
    async with await _console_client(db, ("gateway.audit.read",)) as http:
        await db.litellm_verificationtoken.create(
            data={"token": "bound", "user_id": "alice", "organization_id": "org", "models": ["demo"]}
        )
        await db.askpepio_instancekeybinding.create(
            data={"org_id": "org", "instance_id": "pc", "member_id": "alice", "key_id": "bound", "binding_version": 1}
        )
        for store, code, reason in ((True, 422, "managed_text_chat_required"), (False, 403, "gateway_not_configured")):
            body = {"model": "demo", "store": store, "messages": [{"role": "user", "content": private}]}

            async def receive(payload: bytes = json.dumps(body).encode()) -> dict[str, object]:
                return {"type": "http.request", "body": payload}

            request = Request(
                {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}, receive
            )
            with pytest.raises(HTTPException) as error:
                await prepare(request, auth)
            assert error.value.status_code == code
            assert error.value.headers
            trace = error.value.headers["X-Request-ID"]
            response = await http.get("/management/v1/askpepio/organizations/org/gateway/changes")
            assert any(row["request_id"] == trace and row["reason"] == reason for row in response.json()["failures"])
        rows: Final = await db.query_raw('SELECT * FROM "AskPepio_GatewayCall"')
        assert len(rows) == 2 and private not in str(rows)
        assert all(r["reserved"] == 0 and r["status"] == "denied" for r in rows)


async def test_member_privacy_and_provider_limits_follow_bound_identity(db: Prisma) -> None:
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import (
        Catalog,
        ModelRule,
        Privacy,
        PrivacyRules,
        Revision,
    )
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    await store.create_organization_with_budget(
        OrganizationCreateInput(organization_id="org", organization_alias="org", actor="setup")
    )
    for member in ("alice", "bob"):
        await store.upsert_organization_membership(user_id=member, organization_id="org", user_role="internal_user")
        await db.litellm_verificationtoken.create(
            data={"token": member, "user_id": member, "organization_id": "org", "models": ["demo"]}
        )
        await db.askpepio_instancekeybinding.create(
            data={"org_id": "org", "member_id": member, "instance_id": member, "key_id": member, "binding_version": 1}
        )
    default: Final = Catalog(default="demo", models=(ModelRule(model="demo", name="Demo"),))
    policy: Final = Privacy(members={"alice": PrivacyRules(scope="all", rules={"EMAIL": "block"})})
    for resource, config in (("privacy", policy), ("models", default)):
        await publish(
            store.gateway_reader(),
            "org",
            resource,
            "operator",
            Revision(expected_version=0, operation_id=resource),
            config,
        )
    chat: Final = Chat.model_validate({"model": "demo", "messages": [{"role": "user", "content": "a@example.org"}]})
    with pytest.raises(HTTPException, match="privacy_blocked"):
        await admit(store, "org", "alice", chat, None)
    assert (await admit(store, "org", "bob", chat, None)).messages[0].content == "a@example.org"
    for key, invalid in (
        ("privacy", Privacy(members={"foreign": PrivacyRules()})),
        ("models", Catalog(default="demo", models=default.models, member_providers={"foreign": ()})),
    ):
        with pytest.raises(HTTPException, match="invalid_member"):
            await publish(
                store.gateway_reader(),
                "org",
                key,
                "operator",
                Revision(expected_version=1, operation_id="foreign-" + key),
                invalid,
            )
    await publish(
        store.gateway_reader(),
        "org",
        "models",
        "operator",
        Revision(expected_version=1, operation_id="restrict"),
        Catalog(default="demo", models=default.models, member_providers={"bob": ()}),
    )
    with pytest.raises(HTTPException, match="outside_provider_scope"):
        await admit(store, "org", "bob", chat, None)
    for resource, legacy, version in (("privacy", Privacy(), 1), ("models", default, 2)):
        with pytest.raises(HTTPException, match="missing_member_settings"):
            await publish(
                store.gateway_reader(),
                "org",
                resource,
                "operator",
                Revision(expected_version=version, operation_id="old-" + resource),
                legacy,
            )


@pytest.mark.parametrize("provider", ["openai", "vertex_ai", "gemini", "replicate"])
async def test_gateway_wildcard_catalog_refreshes_device_models_without_replacing_quotas(
    db: Prisma, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints.askpepio.key_projection import project_open_sol_key
    from litellm.proxy.management_endpoints.askpepio.models import SETUP_SCOPES

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": upstream, "api_key": "local"}}
            for name, upstream in ((f"{provider}/*", f"{provider}/*"), ("demo", "openai/demo"))
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=db))
    store: Final = PrismaAskPepioStore(SimpleNamespace(db=db))
    path: Final = "/management/v1/askpepio/organizations/org/gateway/models"
    async with await _console_client(db, ("usage.read", *SETUP_SCOPES)) as http:
        await db.litellm_verificationtoken.create(
            data={"key_id": "template", "token": "template", "models": ["demo"], "rpm_limit": 17, "blocked": True}
        )
        response: Final = await http.get(path)
        assert response.status_code == 200, response.text
        options: Final = response.json()["candidates"]
        model: Final = next(
            item
            for item in options
            if item["model"].startswith(f"{provider}/") and item["rate"] and item["max_input_tokens"]
        )
        assert model["providers"] == [provider]
        assert all("*" not in item["model"] for item in options)
        for invalid in (f"{provider}/*", f"{provider}/nonexistent-chat-model-for-test"):
            rejected = await http.put(
                path,
                json={
                    "expected_version": 0,
                    "operation_id": "invalid",
                    "catalog": {"default": invalid, "models": [{"model": invalid, "name": "Invalid"}]},
                },
            )
            assert rejected.status_code == 422
        await db.litellm_teamtable.create(data={"team_id": "team", "organization_id": "org", "models": ["demo"]})
        for member, team, limits in (("alice", None, []), ("bob", "team", []), ("carol", None, ["demo"])):
            await store.upsert_user(UserUpsertInput(user_id=member, organization_id="org", models=tuple(limits)))
            await store.upsert_organization_membership(user_id=member, organization_id="org", user_role="internal_user")
            await db.litellm_verificationtoken.create(
                data={"token": member, "user_id": member, "organization_id": "org", "team_id": team, "models": ["demo"]}
            )
            await db.askpepio_instancekeybinding.create(
                data={
                    "org_id": "org",
                    "member_id": member,
                    "team_id": team,
                    "instance_id": member,
                    "key_id": member,
                    "binding_version": 1,
                }
            )
        name: Final = model["model"]
        body: Final = {
            "expected_version": 0,
            "operation_id": "publish",
            "catalog": {
                "default": name,
                "models": [{"model": name, "name": "Chat"}, {"model": "demo", "name": "Demo"}],
            },
        }
        result: Final = await http.put(path, json=body)
        assert result.status_code == 200, result.text
        for member in ("alice", "bob", "carol"):
            key: Final = await store.get_verification_token_by_hash(token=member)
            assert key and key.models == ((name, "demo") if member == "alice" else ("demo",))
            auth: Final = UserAPIKeyAuth(
                token=member, org_id="org", models=list(key.models), metadata={"askpepio_instance_id": member}
            )
            listing: Final = await proxy_server._key_model_listing(auth, proxy_server.GLOBAL_ALIASES_ONLY, frozenset())
            assert tuple(r["id"] for r in listing.rows) == key.models
        org: Final = await store.get_organization(organization_id="org")
        user: Final = await store.get_user(user_id="alice")
        assert org and user
        projection: Final = await project_open_sol_key(
            template_ref="open-sol",
            config=load_askpepio_config({"ASKPEPIO_TEMPLATE_KEY_ID": "template"}),
            store=store,
            catalog=RouterModelCatalogProvider(router),
            org=org,
            user=user,
        )
        assert projection.models == (name, "demo") and projection.rpm_limit == 17
        deny: Final = {"default": "demo", "models": [{"model": "demo", "name": "Demo", "members": ["bob"]}]}
        assert (
            await http.put(path, json={"catalog": deny, "operation_id": "deny", "expected_version": 1})
        ).status_code == 200
        assert (await http.put(path, json=body)).status_code == 200
        revoked: Final = await store.get_verification_token_by_hash(token="alice")
        assert revoked and revoked.models == ("no-default-models",)
        monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "0")
        legacy: Final = await project_open_sol_key(
            template_ref="open-sol",
            config=load_askpepio_config({"ASKPEPIO_TEMPLATE_KEY_ID": "template"}),
            store=store,
            catalog=RouterModelCatalogProvider(router),
            org=org,
            user=user,
        )
        assert legacy.models == ("demo",) and legacy.rpm_limit == 17


@pytest.mark.parametrize("case", ("allowed", "budget", "revoked", "privacy", "audit_unavailable", "shared_budget"))
async def test_managed_switch_transfers_one_hold_only_after_live_reauthorization(
    db: Prisma, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from fastapi import HTTPException

    from litellm import Router
    from litellm.llms.openai.chat_attempts import ChatAttempt
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_failover import authorize
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import entries, publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Budget, Budgets, Catalog, ModelRule, Revision
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, admit

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "6.95")
    store: Final = await _managed_chat_store(db, Privacy(scope="all"))
    await store.upsert_user(UserUpsertInput(user_id="alice", organization_id="org", models=("demo", "private")))
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/" + name, "api_key": "local"},
                "model_info": {"id": name, "input_cost_per_token": 0.000001, "output_cost_per_token": price},
            }
            for name, price in (("demo", 0.000002), ("private", 0.0001))
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    catalog: Final = Catalog(
        default="demo",
        models=(
            ModelRule(model="demo", name="Primary", fallback_model="private"),
            ModelRule(model="private", name="Secondary"),
        ),
    )
    reader: Final = store.gateway_reader()
    await publish(reader, "org", "models", "admin", Revision(expected_version=1, operation_id="opt-in"), catalog)
    chat: Final = Chat.model_validate(
        {"model": "demo", "messages": [{"role": "user", "content": "Count units"}], "max_tokens": 100}
    )
    managed: Final = await admit(store, "org", "bound", chat, None)
    assert managed.fallback_model == "private"
    primary: Final = ChatAttempt(
        "one", _START.isoformat(), http_status=504, state="headers", kind="primary", model_group="demo"
    )
    await managed.record_attempts("org", (primary,), required=True)
    (original,) = await entries(reader, "org")
    assert original.reserved > 0
    if case == "revoked":
        await db.litellm_verificationtoken.update(where={"token": "bound"}, data={"models": ["demo"]})
    elif case == "privacy":
        await publish(
            reader,
            "org",
            "privacy",
            "admin",
            Revision(expected_version=1, operation_id="tighten"),
            Privacy(scope="all", rules={"EMAIL": "block"}),
        )
    elif case in ("budget", "shared_budget"):
        rule: Final = (
            Budget(scope="model", target="private", period="daily", amount_micros=10000, mode="block")
            if case == "budget"
            else Budget(scope="organization", period="daily", amount_micros=70000, mode="block")
        )
        await publish(
            reader, "org", "budgets", "admin", Revision(expected_version=0, operation_id="cap"), Budgets(rules=(rule,))
        )

    if case in ("revoked", "privacy", "budget"):
        with pytest.raises(HTTPException) as denied:
            await authorize(managed, "org", "private")
        assert denied.value.status_code == (429 if case == "budget" else 403)
        assert await entries(reader, "org") == (original,)
        return

    await authorize(managed, "org", "private")
    assert await entries(reader, "org") == (original,)
    backup: Final = ChatAttempt(
        "two", _START.isoformat(), state="reserved", kind="fallback", reason="http_504", model_group="private"
    )
    if case == "audit_unavailable":
        # Only the second dispatch write fails. The reservation update alone would succeed.
        await db.execute_raw(
            """ALTER TABLE "AskPepio_GatewayCall" ADD CONSTRAINT unavailable
            CHECK (jsonb_array_length(audit->'outbound_attempts') <= 1)"""
        )
        with pytest.raises(HTTPException, match="managed_audit_unavailable") as unavailable:
            await managed.record_attempts("org", (primary, backup), required=True)
        assert unavailable.value.status_code == 503
        assert await entries(reader, "org") == (original,)
        return

    await managed.record_attempts("org", (primary, backup), required=True)
    (moved,) = await entries(reader, "org")
    assert moved.call_id == original.call_id and moved.status == "pending"
    assert moved.model == "private" and moved.snapshot.model_name == "Secondary"
    assert moved.reserved > original.reserved and moved.audit["requested_model"] == "demo"
    if case == "shared_budget":
        assert moved.reserved <= 70000 < moved.reserved + original.reserved
    attempts: Final = moved.audit["outbound_attempts"]
    assert isinstance(attempts, list)
    assert [(event["kind"], event["state"]) for event in attempts] == [("primary", "headers"), ("fallback", "reserved")]
