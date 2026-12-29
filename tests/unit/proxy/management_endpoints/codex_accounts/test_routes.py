import json
import ssl
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from litellm import Router
from litellm.models.model import LiteLLM_ProxyModelTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.database import reference
from litellm.proxy.management_endpoints.codex_accounts.device import Account, CodexGroup
from litellm.proxy.management_endpoints.codex_accounts.management import stored_param
from litellm.proxy.management_endpoints.codex_accounts.routes import deployment_for, router
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore
from tests.unit.router_utils.pre_call_checks.test_chatgpt_quota import MemoryStore


def test_group_bindings_use_one_credential_and_distinct_stable_ids() -> None:
    ref: Final = "db://codex/selected"
    first: Final = CodexGroup(model_name="primary", model="chatgpt/first")
    second: Final = CodexGroup(model_name="secondary", model="chatgpt/second")
    original: Final = deployment_for(first, ref)
    added: Final = deployment_for(second, ref)
    assert original.model_info.id == deployment_for(first, ref).model_info.id
    assert original.model_info.id != added.model_info.id
    assert added.model_info.id != deployment_for(second, "db://codex/other").model_info.id
    assert original.litellm_params.chatgpt_auth_file == added.litellm_params.chatgpt_auth_file == ref
    assert added.litellm_params.model == second.model
    assert added.model_info.mode == "responses"
    assert added.litellm_params.api_key is None


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
async def test_non_admins_cannot_read_or_manage_codex_accounts(role: LitellmUserRoles) -> None:
    from litellm.proxy import proxy_server

    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proxy_server, "master_key", "<ADMIN>")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            listing: Final = await client.get("/codex/accounts/groups")
            start: Final = await client.post(
                "/codex/accounts/start", json={"model_name": "pool", "model": "chatgpt/model"}
            )
            poll: Final = await client.post("/codex/accounts/poll", json={"session": "0" * 48})
            rows: Final = await client.get("/codex/accounts")
            stats: Final = await client.get("/codex/accounts/test/concurrency")
            pause: Final = await client.patch("/codex/accounts/test", json={"paused": True})
            login: Final = await client.post("/codex/accounts/test/reauthorize")
            bind: Final = await client.post(
                "/codex/accounts/test/groups", json={"model_name": "second", "model": "chatgpt/second"}
            )
            limit: Final = await client.put("/codex/accounts/test/concurrency", json={"max_concurrency": 1})
            delete: Final = await client.delete("/codex/accounts/test")
    for response in (listing, start, poll, rows, stats, pause, login, bind, limit, delete):
        assert response.status_code == 403


@pytest.fixture
def subscription(monkeypatch: pytest.MonkeyPatch) -> Account:
    monkeypatch.setenv("LITELLM_SALT_KEY", ssl.RAND_bytes(32).hex())
    return Account(
        account_id="workspace",
        access_token="access",
        id_token="identity",
        refresh_token="private",
        expires_at=1234,
        paused=True,
    )


def _group_client(
    monkeypatch: pytest.MonkeyPatch, account: Account, models: tuple[LiteLLM_ProxyModelTable, ...], create: AsyncMock
) -> httpx.AsyncClient:
    from litellm.proxy import proxy_server

    ref: Final = reference(account)
    row: Final = SimpleNamespace(
        id="row", credential_name=ref, credential_b64=encrypt_value_helper(account.model_dump_json())
    )

    def read_models(**_: object) -> list[LiteLLM_ProxyModelTable]:
        written: Final = tuple(LiteLLM_ProxyModelTable(**call.kwargs["data"]) for call in create.await_args_list)
        return [*models, *written]

    async def change(*, where: Mapping[str, str], data: Mapping[str, str]) -> int:
        if where["id"] != row.id or where["credential_b64"] != row.credential_b64:
            return 0
        row.credential_b64 = data["credential_b64"]
        return 1

    writer: Final = SimpleNamespace(
        litellm_proxymodeltable=SimpleNamespace(find_many=AsyncMock(side_effect=read_models), create=create),
        litellm_credentialstable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_userprovidercredentials=SimpleNamespace(
            find_first=AsyncMock(side_effect=lambda *, where: row if where["id"] == row.id else None),
            find_many=AsyncMock(return_value=[row]),
            update_many=change,
        ),
    )
    db: Final = SimpleNamespace(writer_db=writer, db=writer, get_generic_data=AsyncMock(return_value=None))
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "master_key", "<ADMIN>")
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setitem(proxy_server.general_settings, "supported_db_objects", ["models"])
    monkeypatch.setitem(proxy_server.proxy_config.router_settings, "optional_pre_call_checks", ["chatgpt_quota"])
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_add_model_checks_the_writer_before_router_sync_and_never_resumes_a_paused_account(
    monkeypatch: pytest.MonkeyPatch,
    subscription: Account,
) -> None:
    ref: Final = reference(subscription)
    group: Final = CodexGroup(model_name="second", model="chatgpt/second")
    deployment: Final = deployment_for(group, ref)
    stored: Final = LiteLLM_ProxyModelTable(
        model_name=group.model_name,
        model_id=deployment.model_info.id,
        litellm_params={"model": encrypt_value_helper(group.model), "chatgpt_auth_file": encrypt_value_helper(ref)},
    )
    create: Final = AsyncMock()
    async with _group_client(monkeypatch, subscription, (stored,), create) as client:
        duplicate: Final = await client.post("/codex/accounts/row/groups", json=group.model_dump())
        assert duplicate.status_code == 204 and not duplicate.content
        conflict: Final = await client.post(
            "/codex/accounts/row/groups", json={"model_name": group.model_name, "model": "chatgpt/other"}
        )
        assert conflict.status_code == 409 and ref not in conflict.text
        missing: Final = await client.post("/codex/accounts/missing/groups", json=group.model_dump())
        assert missing.status_code == 404
    create.assert_not_awaited()


def _member(name: str, info: Mapping[str, object] | None = None, **settings: object) -> LiteLLM_ProxyModelTable:
    return LiteLLM_ProxyModelTable(
        model_id=name,
        model_name="shared",
        litellm_params={
            "model": encrypt_value_helper("chatgpt/upstream"),
            "chatgpt_auth_file": encrypt_value_helper("db://codex/" + name),
            **settings,
        },
        model_info={"base_model": "upstream", "access_groups": ["private"]} if info is None else dict(info),
        blocked=True,
    )


@pytest.mark.asyncio
async def test_new_subscription_inherits_only_group_pricing_from_the_writer(
    monkeypatch: pytest.MonkeyPatch,
    subscription: Account,
) -> None:
    prices: Final = {"input_cost_per_token": 0, "output_cost_per_token": 4e-6, "cache_read_input_token_cost": 1e-7}
    one: Final = _member("one", **prices, rpm=5)
    other: Final = _member("other", info={"mode": "responses", **prices})
    create: Final = AsyncMock(side_effect=lambda *, data: LiteLLM_ProxyModelTable(**data))
    group: Final = CodexGroup(model_name="shared", model="chatgpt/upstream")
    async with _group_client(monkeypatch, subscription, (other, one), create) as client:
        response: Final = await client.post("/codex/accounts/row/groups", json=group.model_dump())
    assert response.status_code == 204, response.text
    saved: Final = create.await_args.kwargs["data"]
    params: Final = json.loads(saved["litellm_params"])
    info: Final = json.loads(saved["model_info"])
    assert info["base_model"] == "upstream"
    assert {key: params[key] for key in prices} == prices
    assert stored_param(params, "chatgpt_auth_file") == reference(subscription)
    assert saved["model_id"] == deployment_for(group, reference(subscription)).model_info.id
    assert "blocked" not in saved and "access_groups" not in info and "rpm" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base", "input_rate", "output_rate"),
    [("different", 0, 2e-6), ("upstream", 3e-6, 2e-6), ("upstream", 0, 3e-6), ("upstream", None, 2e-6)],
)
async def test_inconsistent_group_rejects_a_new_binding_without_writing(
    monkeypatch: pytest.MonkeyPatch,
    subscription: Account,
    base: str,
    input_rate: float | None,
    output_rate: float,
) -> None:
    first: Final = _member("first", input_cost_per_token=0, output_cost_per_token=2e-6)
    other: Final = _member(
        "other", info={"base_model": base}, input_cost_per_token=input_rate, output_cost_per_token=output_rate
    )
    create: Final = AsyncMock()
    async with _group_client(monkeypatch, subscription, (first, other), create) as client:
        response: Final = await client.post(
            "/codex/accounts/row/groups", json={"model_name": "shared", "model": "chatgpt/upstream"}
        )
    assert response.status_code == 409 and "pricing" in response.text.lower()
    assert reference(subscription) not in response.text
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True])
async def test_new_or_automatic_group_does_not_persist_catalog_prices(
    monkeypatch: pytest.MonkeyPatch, subscription: Account, existing: bool
) -> None:
    snapshot: Final = {"key": "upstream", "input_cost_per_token": 5e-6, "output_cost_per_token": 2e-5}
    models: Final = (_member("first", info=snapshot),) if existing else ()
    create: Final = AsyncMock(side_effect=lambda *, data: LiteLLM_ProxyModelTable(**data))
    async with _group_client(monkeypatch, subscription, models, create) as client:
        response: Final = await client.post(
            "/codex/accounts/row/groups", json={"model_name": "shared", "model": "chatgpt/upstream"}
        )
    assert response.status_code == 204, response.text
    saved: Final = create.await_args.kwargs["data"]
    fields: Final = {"base_model", "key", "input_cost_per_token", "output_cost_per_token"}
    assert fields.isdisjoint(json.loads(saved["model_info"]))
    assert fields.isdisjoint(json.loads(saved["litellm_params"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("from_database", [True, False])
async def test_binding_uses_fresh_database_prices_and_keeps_config_only_groups(
    monkeypatch: pytest.MonkeyPatch, subscription: Account, from_database: bool
) -> None:
    from litellm.proxy import proxy_server

    group: Final = CodexGroup(model_name="shared", model="chatgpt/upstream")
    live: Final = {
        "model_name": group.model_name,
        "litellm_params": {"model": group.model, "chatgpt_auth_file": "db://codex/seat", "input_cost_per_token": 1e-6},
        "model_info": {"id": "seat", "base_model": "custom-base", "db_model": from_database},
    }
    stored: Final = _member("seat", input_cost_per_token=2e-6).model_copy(update={"blocked": False})
    create: Final = AsyncMock(side_effect=lambda *, data: LiteLLM_ProxyModelTable(**data))
    async with _group_client(monkeypatch, subscription, (stored,) if from_database else (), create) as client:
        monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[live]))
        response: Final = await client.post("/codex/accounts/row/groups", json=group.model_dump())
    assert response.status_code == 204, response.text
    saved: Final = create.await_args.kwargs["data"]
    assert json.loads(saved["model_info"])["base_model"] == ("upstream" if from_database else "custom-base")
    assert json.loads(saved["litellm_params"])["input_cost_per_token"] == (2e-6 if from_database else 1e-6)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", True])
async def test_limit_rejects_invalid_or_coerced_numbers(
    monkeypatch: pytest.MonkeyPatch, subscription: Account, bad: object
) -> None:
    async with _group_client(monkeypatch, subscription, (), AsyncMock()) as client:
        response: Final = await client.put("/codex/accounts/row/concurrency", json={"max_concurrency": bad})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_admin_reads_updated_limits_after_each_change_and_keeps_pause_setting(
    monkeypatch: pytest.MonkeyPatch, subscription: Account
) -> None:
    monkeypatch.setattr(SharedQuotaStore, "postgres", MemoryStore())
    async with _group_client(monkeypatch, subscription, (), AsyncMock()) as client:
        for maximum in (2, 3, None):
            result = await client.put("/codex/accounts/row/concurrency", json={"max_concurrency": maximum})
            assert result.status_code == 204
            invalid = await client.put("/codex/accounts/row/concurrency", json={"max_concurrency": -1})
            assert invalid.status_code == 422
            listing = await client.get("/codex/accounts")
            assert listing.status_code == 200
            account = listing.json()[0]
            assert account["status"] == "paused"
            assert account["max_concurrency"] == maximum and account["active_requests"] == 0
            assert [w["minutes"] for w in account["prompt_cache"]] == [5, 60, 1440]
            assert subscription.refresh_token not in listing.text
