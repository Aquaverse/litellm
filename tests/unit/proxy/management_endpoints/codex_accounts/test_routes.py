import ssl
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from litellm import Router
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.database import reference
from litellm.proxy.management_endpoints.codex_accounts.device import Account, CodexGroup
from litellm.proxy.management_endpoints.codex_accounts.routes import deployment_for, router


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
            delete: Final = await client.delete("/codex/accounts/test")
    for response in (listing, start, poll, rows, stats, pause, login, bind, delete):
        assert response.status_code == 403


@pytest.mark.asyncio
async def test_add_model_checks_the_writer_before_router_sync_and_never_resumes_a_paused_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", ssl.RAND_bytes(32).hex())
    account: Final = Account(
        account_id="workspace",
        access_token="access",
        id_token="identity",
        refresh_token="private",
        expires_at=1234,
        paused=True,
    )
    ref: Final = reference(account)
    group: Final = CodexGroup(model_name="second", model="chatgpt/second")
    deployment: Final = deployment_for(group, ref)
    row: Final = SimpleNamespace(
        id="row", credential_name=ref, credential_b64=encrypt_value_helper(account.model_dump_json())
    )
    stored: Final = SimpleNamespace(
        model_name=group.model_name,
        model_id=deployment.model_info.id,
        litellm_params={"model": encrypt_value_helper(group.model), "chatgpt_auth_file": encrypt_value_helper(ref)},
    )
    writer: Final = SimpleNamespace(
        litellm_proxymodeltable=SimpleNamespace(find_many=AsyncMock(return_value=[stored])),
        litellm_userprovidercredentials=SimpleNamespace(
            find_first=AsyncMock(side_effect=lambda *, where: row if where["id"] == row.id else None)
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=writer))
    monkeypatch.setattr(proxy_server, "master_key", "<ADMIN>")
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setitem(proxy_server.proxy_config.router_settings, "optional_pre_call_checks", ["chatgpt_quota"])
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        duplicate: Final = await client.post("/codex/accounts/row/groups", json=group.model_dump())
        assert duplicate.status_code == 204 and not duplicate.content
        conflict: Final = await client.post(
            "/codex/accounts/row/groups", json={"model_name": group.model_name, "model": "chatgpt/other"}
        )
        assert conflict.status_code == 409 and ref not in conflict.text
        missing: Final = await client.post("/codex/accounts/missing/groups", json=group.model_dump())
        assert missing.status_code == 404
