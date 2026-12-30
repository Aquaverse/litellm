import base64
import json
import ssl
from dataclasses import replace
from typing import Final
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.llms.chatgpt.common_utils import CHATGPT_DEVICE_CODE_URL, CHATGPT_DEVICE_TOKEN_URL, CHATGPT_OAUTH_TOKEN_URL
from litellm.proxy.management_endpoints.codex_accounts.device import CodexGroup, DeviceFlow

_GROUP: Final = CodexGroup(model_name="pool", model="chatgpt/model")


class Sessions:
    def __init__(self) -> None:
        self.data: Final[dict[str, str]] = {}  # mutable-ok: in-memory Redis compare and swap

    async def read(self, key: str) -> str:
        return self.data.get(key, "")

    async def replace(self, key: str, previous: str, value: str, ttl: int) -> bool:
        if self.data.get(key, "") != previous:
            return False
        self.data[key] = value
        return True


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> Sessions:
    monkeypatch.setenv("LITELLM_SALT_KEY", ssl.RAND_bytes(32).hex())
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    return Sessions()


@pytest.mark.asyncio
async def test_another_worker_completes_only_the_initiating_admins_login_once(sessions: Sessions) -> None:
    first: Final = DeviceFlow(sessions, "alice", clock=lambda: 100)
    claims: Final = {"exp": 4102444800, "https://api.openai.com/auth": {"chatgpt_account_id": "workspace"}}
    payload: Final = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    access: Final = ".".join(("header", payload, "signature"))
    with respx.mock as upstream:
        upstream.post(CHATGPT_DEVICE_CODE_URL).respond(
            json={"user_code": "device", "device_auth_id": "private", "interval": "7"}
        )
        polls: Final = upstream.post(CHATGPT_DEVICE_TOKEN_URL).mock(
            side_effect=[
                httpx.Response(403),
                httpx.Response(200, json={"authorization_code": "one+time", "code_verifier": "a=b"}),
            ]
        )
        token: Final = upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(
            json={"access_token": access, "refresh_token": "refresh", "id_token": "identity"}
        )
        challenge: Final = await first.begin(_GROUP)
        assert set(challenge.model_dump()) == {"session", "user_code", "interval", "expires_in"}
        assert all("private" not in value and "device" not in value for value in sessions.data.values())
        with pytest.raises(HTTPException) as denied:
            await replace(first, owner="bob", clock=lambda: 109).poll(challenge.session)
        assert denied.value.status_code == 410
        assert await first.poll(challenge.session) is None
        assert not polls.called
        assert await replace(first, clock=lambda: 107).poll(challenge.session) is None
        result: Final = await replace(first, clock=lambda: 114).poll(challenge.session)
        assert result is not None and result[0] == _GROUP
        assert (result[1].access_token, result[1].account_id) == (access, "workspace")
        assert parse_qs(token.calls.last.request.content.decode())["code"] == ["one+time"]
        with pytest.raises(HTTPException) as replay:
            await first.poll(challenge.session)
        assert replay.value.status_code == 410
        assert token.call_count == 1


@pytest.mark.asyncio
async def test_expired_login_and_duplicate_start_are_denied(sessions: Sessions) -> None:
    flow: Final = DeviceFlow(sessions, "alice", clock=lambda: 100)
    with respx.mock as upstream:
        codes: Final = upstream.post(CHATGPT_DEVICE_CODE_URL).respond(
            json={"usercode": "device", "device_auth_id": "private"}
        )
        challenge: Final = await flow.begin(_GROUP)
        with pytest.raises(HTTPException) as busy:
            await flow.begin(_GROUP)
        assert busy.value.status_code == 429
        with pytest.raises(HTTPException) as expired:
            await replace(flow, clock=lambda: 100 + challenge.expires_in).poll(challenge.session)
        assert expired.value.status_code == 410
        assert codes.call_count == 1


@pytest.mark.parametrize("model", ["other/vendor", "chatgpt/../example", "chatgpt/https://example.com", "chatgpt/*"])
def test_device_login_only_accepts_an_explicit_chatgpt_model(model: str) -> None:
    with pytest.raises(ValidationError):
        CodexGroup(model_name="pool", model=model)
