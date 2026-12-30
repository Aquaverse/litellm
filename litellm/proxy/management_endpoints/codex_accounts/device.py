"""One device authorization step per dashboard request. Only the gateway talks to the identity provider."""

import hashlib
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from litellm.llms.chatgpt.authenticator import DEVICE_CODE_POLL_SLEEP_SECONDS, DEVICE_CODE_TIMEOUT_SECONDS
from litellm.llms.chatgpt.common_utils import (
    CHATGPT_AUTH_BASE,
    CHATGPT_CLIENT_ID,
    CHATGPT_DEVICE_CODE_URL,
    CHATGPT_DEVICE_TOKEN_URL,
    CHATGPT_OAUTH_TOKEN_URL,
    decode_jwt_claims,
    extract_chatgpt_account_id,
)
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.router_utils.pre_call_checks.chatgpt_store import Store


class CodexGroup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    model_name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}$")
    model: str = Field(pattern=r"^chatgpt/[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


class CodexLogin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    session: str = Field(pattern="^[a-f0-9]{48}$")


class CodexChallenge(CodexLogin):
    user_code: str
    interval: int
    expires_in: int


class _DeviceCode(BaseModel):
    model_config = ConfigDict(frozen=True)
    device_auth_id: str = Field(min_length=1, repr=False)
    user_code: str = Field(min_length=1, repr=False, validation_alias=AliasChoices("user_code", "usercode"))
    interval: int = DEVICE_CODE_POLL_SLEEP_SECONDS


class Reauthorization(BaseModel):
    model_config = ConfigDict(frozen=True)
    row_id: str
    ref: str


class _Pending(BaseModel):
    model_config = ConfigDict(frozen=True)
    group: CodexGroup | Reauthorization
    code: _DeviceCode
    expires: int
    check_at: int


class _Authorization(BaseModel):
    model_config = ConfigDict(frozen=True)
    authorization_code: str = Field(min_length=1)
    code_verifier: str = Field(min_length=1)


class _Tokens(BaseModel):
    model_config = ConfigDict(frozen=True)
    access_token: str = Field(min_length=1, repr=False)
    refresh_token: str | None = Field(default=None, min_length=1, repr=False)
    id_token: str = Field(min_length=1, repr=False)


class Account(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    access_token: str = Field(min_length=1, repr=False)
    id_token: str = Field(min_length=1, repr=False)
    refresh_token: str = Field(min_length=1, repr=False)
    account_id: str
    expires_at: int
    paused: bool = False
    max_concurrency: int | None = Field(default=None, gt=0, strict=True)


async def _exchange(code: _DeviceCode) -> Account | None:
    client: Final = get_async_httpx_client("chatgpt")
    try:
        grant: Final = await client.post(
            CHATGPT_DEVICE_TOKEN_URL, json=code.model_dump(exclude={"interval"}), timeout=10, follow_redirects=False
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (403, 404):
            return None
        raise
    authorization: Final = _Authorization.model_validate_json(grant.content)
    response: Final = await client.post(
        CHATGPT_OAUTH_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        content=urlencode(
            {
                "grant_type": "authorization_code",
                "client_id": CHATGPT_CLIENT_ID,
                "code": authorization.authorization_code,
                "code_verifier": authorization.code_verifier,
                "redirect_uri": f"{CHATGPT_AUTH_BASE}/deviceauth/callback",
            }
        ),
        timeout=10,
        follow_redirects=False,
    )
    return _account(response.content)


def _account(body: bytes, previous: Account | None = None) -> Account:
    tokens: Final = _Tokens.model_validate_json(body)
    refresh: Final = tokens.refresh_token or (previous.refresh_token if previous else None)
    account_id: Final = extract_chatgpt_account_id(tokens.access_token)
    expires: Final = decode_jwt_claims(tokens.access_token).get("exp")
    if not account_id or not refresh:
        raise ValueError("Invalid device grant")
    if not isinstance(expires, int) or expires <= time.time():
        raise ValueError("Invalid device grant")
    if previous and previous.account_id != account_id:
        raise ValueError("Subscription changed during refresh")
    return Account(
        access_token=tokens.access_token,
        refresh_token=refresh,
        id_token=tokens.id_token,
        account_id=account_id,
        expires_at=expires,
        max_concurrency=previous.max_concurrency if previous else None,
    )


async def renew(previous: Account) -> Account:
    response: Final = await get_async_httpx_client("chatgpt").post(
        CHATGPT_OAUTH_TOKEN_URL,
        json={
            "grant_type": "refresh_token",
            "client_id": CHATGPT_CLIENT_ID,
            "refresh_token": previous.refresh_token,
            "scope": "openid profile email",
        },
        timeout=10,
        follow_redirects=False,
    )
    return _account(response.content, previous)


@dataclass(frozen=True, slots=True)
class DeviceFlow:
    store: Store
    owner: str
    clock: Callable[[], float] = time.time

    def _key(self, session: str) -> str:
        return "codex-login:v1:" + hashlib.sha256(f"{self.owner}:{session}".encode()).hexdigest()

    async def begin(self, group: CodexGroup | Reauthorization) -> CodexChallenge:
        if not await self.store.replace(self._key("start"), "", "busy", DEVICE_CODE_POLL_SLEEP_SECONDS):
            raise HTTPException(429, "Please wait before requesting another device code.")
        response: Final = await get_async_httpx_client("chatgpt").post(
            CHATGPT_DEVICE_CODE_URL, json={"client_id": CHATGPT_CLIENT_ID}, timeout=10, follow_redirects=False
        )
        code: Final = _DeviceCode.model_validate_json(response.content)
        now: Final = int(self.clock())
        interval: Final = max(DEVICE_CODE_POLL_SLEEP_SECONDS, code.interval)
        pending: Final = _Pending(
            group=group, code=code, expires=now + DEVICE_CODE_TIMEOUT_SECONDS, check_at=now + interval
        )
        session: Final = ssl.RAND_bytes(24).hex()
        if not await self.store.replace(
            self._key(session), "", encrypt_value_helper(pending.model_dump_json()), DEVICE_CODE_TIMEOUT_SECONDS
        ):
            raise HTTPException(503, "Cannot save login session.")
        return CodexChallenge(
            session=session, user_code=code.user_code, interval=interval, expires_in=DEVICE_CODE_TIMEOUT_SECONDS
        )

    async def poll(self, session: str) -> tuple[CodexGroup | Reauthorization, Account] | None:
        key: Final = self._key(session)
        raw: Final = await self.store.read(key)
        if not raw or raw == "used":
            raise HTTPException(410, "Device login expired. Please start again.")
        pending: Final = _Pending.model_validate_json(decrypt_value_helper(raw, "codex-login") or "")
        now: Final = int(self.clock())
        if pending.expires <= now:
            raise HTTPException(410, "Device login expired. Please start again.")
        if pending.check_at > now:
            return None
        # Only the worker that claimed this session can exchange the one-time grant.
        if not await self.store.replace(key, raw, "used", pending.expires - now):
            return None
        account: Final = await _exchange(pending.code)
        if account is not None:
            return pending.group, account
        next_poll: Final = now + max(DEVICE_CODE_POLL_SLEEP_SECONDS, pending.code.interval)
        updated: Final = pending.model_copy(update={"check_at": next_poll})
        if not await self.store.replace(
            key, "used", encrypt_value_helper(updated.model_dump_json()), pending.expires - now
        ):
            raise HTTPException(410, "Device login expired. Please start again.")
        return None
