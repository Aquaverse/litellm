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
from fastapi import HTTPException

from litellm.llms.chatgpt.common_utils import CHATGPT_OAUTH_TOKEN_URL
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.database import Accounts, decode_account, reference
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
    table.upsert.side_effect = lambda *, where, data: SimpleNamespace(**data["create"])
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


@pytest.mark.asyncio
async def test_reauthorization_rejects_other_subscription_and_preserves_manual_pause(original: Account) -> None:
    table: Final = AsyncMock()
    db: Final = Accounts(table, AsyncMock())
    ref: Final = reference(original)
    paused: Final = original.model_copy(update={"paused": True, "max_concurrency": 3})
    table.find_first.return_value = SimpleNamespace(
        credential_name=ref, credential_b64=encrypt_value_helper(paused.model_dump_json())
    )
    with pytest.raises(HTTPException) as error:
        await db.change("id", login=original.model_copy(update={"account_id": "other"}))
    assert error.value.status_code == 409
    table.update_many.assert_not_awaited()
    login: Final = original.model_copy(update={"refresh_token": "renewed"})
    assert await db.change("id", login=login)
    updated: Final = table.update_many.await_args.kwargs["data"]["credential_b64"]
    assert decode_account(ref, updated) == login.model_copy(update={"paused": True, "max_concurrency": 3})
    table.find_first.return_value = SimpleNamespace(credential_name=ref, credential_b64=updated)
    with pytest.raises(ValueError, match="Paused"):
        await db.get(ref)
    table.update_many.return_value = 0
    with pytest.raises(HTTPException) as conflict:
        await db.change("id", paused=False)
    assert conflict.value.status_code == 409


@pytest.mark.asyncio
async def test_manual_pause_during_refresh_keeps_rotated_token_but_blocks_use(original: Account) -> None:
    table: Final = AsyncMock()
    lock: Final = AsyncMock()
    lock.replace.return_value = True
    ref: Final = reference(original)
    paused: Final = original.model_copy(update={"paused": True})
    old: Final = SimpleNamespace(credential_b64=encrypt_value_helper(original.model_dump_json()))
    new: Final = SimpleNamespace(credential_b64=encrypt_value_helper(paused.model_dump_json()))
    table.find_first.side_effect = (old, old, new, new)
    table.update_many.side_effect = (0, 1)
    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(
            json={"access_token": _access(), "id_token": "identity", "refresh_token": "rotated"}
        )
        with pytest.raises(ValueError, match="Paused"):
            await Accounts(table, lock).get(ref)
    latest: Final = decode_account(ref, table.update_many.await_args.kwargs["data"]["credential_b64"])
    assert latest.paused and latest.refresh_token == "rotated"
    assert table.update_many.await_args.kwargs["where"]["credential_b64"] == new.credential_b64


@pytest.mark.asyncio
async def test_limit_survives_reopening_an_account_and_can_be_cleared(original: Account) -> None:
    ref: Final = reference(original)
    row: Final = SimpleNamespace(credential_name=ref, credential_b64=encrypt_value_helper(original.model_dump_json()))
    table: Final = AsyncMock()
    table.find_first.return_value = row
    table.update_many.return_value = 1
    shared: Final = AsyncMock()
    shared.read.return_value = ""
    shared.replace.return_value = True
    for maximum in (2, 4, None):
        await Accounts(table, shared).set_limit("row", maximum)
        update = table.update_many.await_args.kwargs
        assert update["where"]["credential_b64"] == row.credential_b64
        row.credential_b64 = update["data"]["credential_b64"]
        account = await Accounts(table, shared).lookup("row")
        assert decode_account(ref, account.credential_b64) == original.model_copy(update={"max_concurrency": maximum})
    assert shared.replace.await_count == 3
