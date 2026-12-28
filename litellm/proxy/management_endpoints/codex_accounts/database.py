"""Encrypted, gateway-owned Codex subscriptions. The router never receives a refresh token."""

import asyncio
import hashlib
import json
import ssl
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm.llms.chatgpt.authenticator import TOKEN_EXPIRY_SKEW_SECONDS
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential, decode_jwt_claims
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.device import Account, renew
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.router_utils.pre_call_checks.chatgpt_quota import RedisQuotaStore, Store

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserProviderCredentials as Row

_OWNER: Final = "gateway:codex"


class _Repository(PrismaTableRepository["Row"]):
    table_name = "litellm_userprovidercredentials"


def reference(account: Account) -> str:
    # Multiple seats may share the workspace identifier. Keep their grants and quota windows separate.
    subject: Final = decode_jwt_claims(account.access_token).get("sub")
    identity: Final = json.dumps((account.account_id, subject)) if isinstance(subject, str) else account.account_id
    return "db://codex/" + hashlib.sha256(identity.encode()).hexdigest()


def _key(ref: str) -> Mapping[str, str]:
    return {"user_id": _OWNER, "credential_name": ref, "provider": "chatgpt"}


@dataclass(frozen=True, slots=True)
class Accounts:
    table: TableActions["Row"]
    store: Store

    async def save(self, account: Account) -> None:
        ref: Final = reference(account)
        encrypted: Final = encrypt_value_helper(account.model_dump_json())
        await self.table.upsert(
            where={"user_id_credential_name": {"user_id": _OWNER, "credential_name": ref}},
            data={"create": {**_key(ref), "credential_b64": encrypted}, "update": {"credential_b64": encrypted}},
        )

    async def read(self, ref: str) -> tuple[Account, str]:
        row: Final = await self.table.find_first(where=_key(ref))
        if row is None:
            raise ValueError("Unknown Codex subscription")
        clear: Final = decrypt_value_helper(row.credential_b64, "codex", exception_type="debug")
        account: Final = Account.model_validate_json(clear or "")
        if reference(account) != ref:
            raise ValueError("Mismatched Codex subscription")
        return account, row.credential_b64

    async def _refresh(self, ref: str) -> Account:
        current, stored = await self.read(ref)
        if current.expires_at > time.time() + TOKEN_EXPIRY_SKEW_SECONDS:
            return current
        renewed: Final = await asyncio.wait_for(renew(current), timeout=15)
        if reference(renewed) != ref:
            raise ValueError("Subscription changed during refresh")
        # A concurrent device login may have rotated the grant while the refresh was in flight.
        updated: Final = await self.table.update_many(
            where={**_key(ref), "credential_b64": stored},
            data={"credential_b64": encrypt_value_helper(renewed.model_dump_json())},
        )
        return renewed if updated else (await self.read(ref))[0]

    async def get(self, ref: str) -> Account:
        account, _ = await self.read(ref)
        if account.expires_at > time.time() + TOKEN_EXPIRY_SKEW_SECONDS:
            return account
        key: Final = "codex-refresh:v1:" + ref
        claim: Final = ssl.RAND_bytes(16).hex()
        for delay in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 2, 2, 2, 2, 2, 2):
            if delay:
                await asyncio.sleep(delay)
            if await self.store.replace(key, "", claim, 25):
                try:
                    refreshed = await self._refresh(ref)
                except Exception:
                    await self.store.replace(key, claim, "failed", 1)
                    raise
                await self.store.replace(key, claim, "done", 1)
                return refreshed
            if await self.store.read(key) == "done":
                return (await self.read(ref))[0]
        raise TimeoutError("Codex refresh is busy")


def accounts() -> Accounts:
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None or llm_router is None:
        raise RuntimeError("Codex storage unavailable")
    return Accounts(_Repository(prisma_client, use_writer=True).table, RedisQuotaStore(llm_router.health().store))


async def resolve(ref: str) -> ChatGPTClientCredential:
    account: Final = await accounts().get(ref)
    return ChatGPTClientCredential(access_token=account.access_token, account_id=account.account_id)
