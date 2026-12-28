import asyncio
import base64
import json
import ssl
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from litellm.llms.chatgpt.common_utils import CHATGPT_OAUTH_TOKEN_URL
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.database import Accounts, reference
from litellm.proxy.management_endpoints.codex_accounts.device import Account


@pytest.fixture
def original(monkeypatch: pytest.MonkeyPatch) -> Account:
    monkeypatch.setenv("LITELLM_SALT_KEY", ssl.RAND_bytes(32).hex())
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    return Account(
        account_id="workspace", access_token="expired", refresh_token="old-refresh", id_token="identity", expires_at=1
    )


def _access() -> str:
    claims: Final = {"exp": 4102444800, "https://api.openai.com/auth": {"chatgpt_account_id": "workspace"}}
    return ".".join(("header", base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("="), "signature"))


@pytest.mark.asyncio
async def test_two_workers_read_the_same_encrypted_account_and_reject_a_substituted_record(original: Account) -> None:
    table: Final = AsyncMock()
    first: Final = Accounts(table, AsyncMock())
    second: Final = Accounts(table, AsyncMock())
    account: Final = original.model_copy(update={"expires_at": 4102444800})
    await first.save(account)
    data: Final = table.upsert.await_args.kwargs["data"]
    assert "old-refresh" not in json.dumps(data)
    table.find_first.return_value = SimpleNamespace(**data["create"])
    assert await second.get(reference(account)) == account
    with pytest.raises(ValueError, match="Mismatched"):
        await second.get(reference(account.model_copy(update={"account_id": "other"})))


@pytest.mark.asyncio
async def test_refresh_cannot_replace_a_new_device_login(original: Account) -> None:
    table: Final = AsyncMock()
    lock: Final = AsyncMock()
    lock.replace.return_value = True
    account: Final = original.model_copy(update={"access_token": "new-device", "expires_at": 4102444800})
    old: Final = SimpleNamespace(credential_b64=encrypt_value_helper(original.model_dump_json()))
    new: Final = SimpleNamespace(credential_b64=encrypt_value_helper(account.model_dump_json()))
    table.find_first.side_effect = (old, old, new)
    table.update_many.return_value = 0
    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(json={"access_token": _access(), "id_token": "identity"})
        result: Final = await Accounts(table, lock).get(reference(original))
    assert result == account
    assert table.update_many.await_args.kwargs["where"]["credential_b64"] == old.credential_b64


@pytest.mark.asyncio
async def test_concurrent_workers_exchange_an_expired_token_only_once(original: Account) -> None:
    table: Final = AsyncMock()
    lock: Final = AsyncMock()
    lock.replace.side_effect = (True, False, True)
    published: Final = asyncio.Event()
    stale: Final = SimpleNamespace(credential_b64=encrypt_value_helper(original.model_dump_json()))
    renewed: Final = original.model_copy(update={"access_token": _access(), "expires_at": 4102444800})
    active: Final = SimpleNamespace(credential_b64=encrypt_value_helper(renewed.model_dump_json()))
    table.find_first.side_effect = (stale, stale, stale, active)
    table.update_many.return_value = 1

    async def released(key: str) -> str:
        published.set()
        return "done"

    async def exchange(request: httpx.Request) -> httpx.Response:
        await asyncio.wait_for(published.wait(), timeout=1)
        return httpx.Response(200, json={"access_token": _access(), "id_token": "identity"})

    lock.read.side_effect = released
    with respx.mock as upstream:
        token: Final = upstream.post(CHATGPT_OAUTH_TOKEN_URL).mock(side_effect=exchange)
        results: Final = await asyncio.gather(*(Accounts(table, lock).get(reference(original)) for _ in range(2)))
        assert results == [renewed, renewed]
        assert token.call_count == 1


def test_different_seats_in_a_workspace_have_distinct_references(original: Account) -> None:
    def seat(subject: str) -> Account:
        claims: Final = base64.urlsafe_b64encode(json.dumps({"sub": subject}).encode()).decode()
        return original.model_copy(update={"access_token": ".".join(("header", claims, "signature"))})

    assert reference(seat("alice")) != reference(seat("bob"))
