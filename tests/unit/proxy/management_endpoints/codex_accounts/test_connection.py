import base64
import json
import ssl
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi import HTTPException, Request

from litellm import Router
from litellm.llms.chatgpt.common_utils import CHATGPT_API_BASE
from litellm.llms.chatgpt.quota import Limits, Window
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.health_endpoints._health_endpoints import test_model_connection as probe
from litellm.proxy.management_endpoints.codex_accounts.connection import codex_connection
from litellm.proxy.management_endpoints.codex_accounts.database import reference
from litellm.proxy.management_endpoints.codex_accounts.device import Account, CodexGroup
from litellm.proxy.management_endpoints.codex_accounts.routes import deployment_for
from litellm.router_utils.pre_call_checks.chatgpt_quota import Snapshot
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore

_GROUP: Final = CodexGroup(model_name="shared", model="chatgpt/gpt-6.3-astra")
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
_LATER: Final = 4102444800


def _account(paused: bool) -> Account:
    claims: Final = {"exp": _LATER, "https://api.openai.com/auth": {"chatgpt_account_id": "selected"}}
    access: Final = ".".join(("header", base64.urlsafe_b64encode(json.dumps(claims).encode()).decode(), "signature"))
    return Account(
        account_id="selected",
        access_token=access,
        id_token="identity",
        refresh_token="private",
        expires_at=_LATER,
        paused=paused,
    )


def _install(monkeypatch: pytest.MonkeyPatch, *, paused: bool = False, used: int = 10) -> str:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", ssl.RAND_bytes(32).hex())
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    account: Final = _account(paused)
    ref: Final = reference(account)
    selected: Final = deployment_for(_GROUP, ref)
    other: Final = deployment_for(_GROUP, "db://codex/other")
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[other.model_dump(), selected.model_dump()]))
    model: Final = SimpleNamespace(
        model_name=_GROUP.model_name,
        model_id=selected.model_info.id,
        litellm_params={"model": encrypt_value_helper(_GROUP.model), "chatgpt_auth_file": encrypt_value_helper(ref)},
    )
    row: Final = SimpleNamespace(credential_name=ref, credential_b64=encrypt_value_helper(account.model_dump_json()))
    writer: Final = SimpleNamespace(
        litellm_proxymodeltable=SimpleNamespace(
            find_unique=AsyncMock(side_effect=lambda *, where: model if where["model_id"] == model.model_id else None),
        ),
        litellm_userprovidercredentials=SimpleNamespace(
            find_first=AsyncMock(side_effect=lambda *, where: row if where["credential_name"] == ref else None),
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=writer))
    limits: Final = Limits(primary_window=Window(used_percent=used, limit_window_seconds=18000))
    snapshot: Final = Snapshot(limits=None if paused else limits, check_at=_LATER)
    monkeypatch.setattr(
        SharedQuotaStore, "postgres", SimpleNamespace(read=AsyncMock(return_value=snapshot.model_dump_json()))
    )
    return model.model_id


@pytest.mark.asyncio
async def test_dashboard_probe_uses_selected_credential_without_a_device_login(monkeypatch: pytest.MonkeyPatch) -> None:
    model_id: Final = _install(monkeypatch)
    response: Final = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": _GROUP.model.removeprefix("chatgpt/"),
        "output": [],
    }
    event: Final = json.dumps({"type": "response.completed", "response": response})
    with respx.mock as upstream:
        target: Final = upstream.post(f"{CHATGPT_API_BASE}/responses").respond(
            200, text=f"data: {event}\n\n", headers={"content-type": "text/event-stream"}
        )
        result: Final = await probe(
            request=Request({"type": "http", "headers": []}),
            mode=None,
            litellm_params={"model": _GROUP.model},
            model_info={"id": model_id},
            user_api_key_dict=_ADMIN,
        )
        assert result == {"status": "success", "result": {"model": _GROUP.model}}
        request: Final = target.calls.last.request
        assert request.headers["chatgpt-account-id"] == "selected"
        assert request.headers["authorization"].split()[-1] == _account(False).access_token
        assert b"db://codex/" not in request.content
        assert json.loads(request.content)["model"] == response["model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("paused", "used", "message"), [(True, 5, "paused"), (False, 100, "exhausted")])
async def test_ineligible_deployment_does_not_probe_another_subscription(
    monkeypatch: pytest.MonkeyPatch, paused: bool, used: int, message: str
) -> None:
    model_id: Final = _install(monkeypatch, paused=paused, used=used)
    with respx.mock as upstream:
        result: Final = await codex_connection(_ADMIN, model_id, {}, {})
        assert result and result["status"] == "error"
        assert message in str(result["result"])
        assert not upstream.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"api_base": "https://example.invalid"},
        {"chatgpt_auth_file": "db://codex/other"},
        {"model": "chatgpt/different"},
        {"custom_llm_provider": "openai"},
        {"extra_headers": {"chatgpt-account-id": "other"}},
    ],
)
async def test_cannot_redirect_a_codex_probe(monkeypatch: pytest.MonkeyPatch, override: Mapping[str, object]) -> None:
    model_id: Final = _install(monkeypatch)
    with pytest.raises(HTTPException) as rejected:
        await codex_connection(_ADMIN, model_id, {}, override)
    assert rejected.value.status_code == 400


@pytest.mark.asyncio
async def test_managed_probes_require_admin_and_an_exact_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    model_id: Final = _install(monkeypatch)
    with pytest.raises(HTTPException) as denied:
        await codex_connection(UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER), model_id, {}, {})
    assert denied.value.status_code == 403
    with pytest.raises(HTTPException) as missing:
        await codex_connection(_ADMIN, None, {"chatgpt_auth_file": "db://codex/account"}, {})
    assert missing.value.status_code == 400
    with pytest.raises(HTTPException) as deleted:
        await codex_connection(_ADMIN, "codex-" + "0" * 64, {}, {})
    assert deleted.value.status_code == 404
    assert await codex_connection(_ADMIN, "ordinary", {"model": "chatgpt/file"}, {}) is None


@pytest.mark.asyncio
async def test_codex_probe_does_not_return_upstream_errors_or_request_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    model_id: Final = _install(monkeypatch)
    with respx.mock as upstream:
        upstream.post(f"{CHATGPT_API_BASE}/responses").respond(400, json={"error": {"message": "sensitive details"}})
        result: Final = await codex_connection(_ADMIN, model_id, {}, {})
        assert result and result["status"] == "error"
        assert "sensitive details" not in str(result)
        assert _account(False).access_token not in str(result)
        assert "db://codex/" not in str(result)
