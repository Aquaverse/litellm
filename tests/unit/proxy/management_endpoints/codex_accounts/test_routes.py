from typing import Final

import httpx
import pytest
from fastapi import FastAPI

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.codex_accounts.routes import router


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
            pause: Final = await client.patch("/codex/accounts/test", json={"paused": True})
            login: Final = await client.post("/codex/accounts/test/reauthorize")
            delete: Final = await client.delete("/codex/accounts/test")
    for response in (listing, start, poll, rows, pause, login, delete):
        assert response.status_code == 403
