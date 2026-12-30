"""Encrypted, gateway-owned Codex subscriptions. The router never receives a refresh token."""

import asyncio
import hashlib
import json
import ssl
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.llms.chatgpt.authenticator import TOKEN_EXPIRY_SKEW_SECONDS
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential, decode_jwt_claims
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.device import Account, renew
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.router_utils.pre_call_checks.chatgpt_capacity import Capacity
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore, Store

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


def decode_account(ref: str, ciphertext: str) -> Account:
    clear: Final = decrypt_value_helper(ciphertext, "codex", exception_type="debug")
    account: Final = Account.model_validate_json(clear or "")
    if reference(account) != ref:
        raise ValueError("Mismatched Codex subscription")
    return account


@dataclass(frozen=True, slots=True)
class Accounts:
    table: TableActions["Row"]
    store: Store

    async def rows(self) -> Sequence["Row"]:
        return await self.table.find_many(
            where={"user_id": _OWNER, "provider": "chatgpt", "credential_name": {"startsWith": "db://codex/"}},
            order={"created_at": "asc"},
        )

    async def lookup(self, row_id: str) -> "Row":
        row: Final = await self.table.find_first(where={"user_id": _OWNER, "provider": "chatgpt", "id": row_id})
        if row is None or not row.credential_name.startswith("db://codex/"):
            raise HTTPException(404, "Codex account not found.")
        return row

    async def change(self, row_id: str, *, login: Account | None = None, paused: bool | None = None) -> bool:
        row: Final = await self.lookup(row_id)
        ref: Final = row.credential_name
        if login is not None and reference(login) != ref:
            raise HTTPException(409, "Sign in with the original Codex account.")
        try:
            current: Final = decode_account(ref, row.credential_b64)
        except ValueError:
            raise HTTPException(409, "Stored credentials are unreadable. Check the gateway encryption key.") from None
        disabled: Final = current.paused if paused is None else paused
        updated: Final = (login or current).model_copy(
            update={"paused": disabled, "max_concurrency": current.max_concurrency}
        )
        changed: Final = await self.table.update_many(
            where={**_key(ref), "id": row_id, "credential_b64": row.credential_b64},
            data={"credential_b64": encrypt_value_helper(updated.model_dump_json())},
        )
        if not changed:
            raise HTTPException(409, "This account changed. Refresh and try again.")
        return disabled

    async def set_limit(self, row_id: str, maximum: int | None) -> None:
        row: Final = await self.lookup(row_id)
        ref: Final = row.credential_name
        try:
            current: Final = decode_account(ref, row.credential_b64)
        except ValueError:
            raise HTTPException(409, "Stored credentials are unreadable.") from None
        updated: Final = current.model_copy(update={"max_concurrency": maximum})
        changed: Final = await self.table.update_many(
            where={**_key(ref), "id": row_id, "credential_b64": row.credential_b64},
            data={"credential_b64": encrypt_value_helper(updated.model_dump_json())},
        )
        if not changed:
            raise HTTPException(409, "This account changed. Refresh and try again.")
        try:
            await Capacity(self.store).invalidate(ref)
        except Exception:  # noqa: BLE001  # hide store and credential errors at the proxy boundary
            raise HTTPException(503, "Limit saved. Shared capacity unavailable. Refresh to verify.") from None

    async def remove(self, row_id: str, ref: str) -> None:
        row: Final = await self.lookup(row_id)
        if not decode_account(ref, row.credential_b64).paused:
            raise HTTPException(409, "Account was enabled during deletion.")
        removed: Final = await self.table.delete_many(
            where={**_key(ref), "id": row_id, "credential_b64": row.credential_b64}
        )
        if not removed:
            raise HTTPException(409, "This account changed. Refresh and try again.")

    async def save(self, account: Account) -> bool:
        ref: Final = reference(account)
        encrypted: Final = encrypt_value_helper(account.model_dump_json())
        row: Final = await self.table.upsert(
            where={"user_id_credential_name": {"user_id": _OWNER, "credential_name": ref}},
            data={"create": {**_key(ref), "credential_b64": encrypted}, "update": {}},
        )
        if row.credential_b64 == encrypted:
            return account.paused
        return await self.change(row.id, login=account)

    async def _stored(self, ref: str) -> tuple[Account, str]:
        row: Final = await self.table.find_first(where=_key(ref))
        if row is None:
            raise ValueError("Unknown Codex subscription")
        return decode_account(ref, row.credential_b64), row.credential_b64

    async def is_paused(self, ref: str) -> bool:
        account, _ = await self._stored(ref)
        return account.paused

    async def read(self, ref: str) -> tuple[Account, str]:
        account, stored = await self._stored(ref)
        if account.paused:
            raise ValueError("Paused Codex subscription")
        return account, stored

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
        if updated:
            return renewed
        # Keep rotated tokens when only the pause setting or concurrency limit changed during refresh.
        latest, ciphertext = await self._stored(ref)
        if latest.model_copy(update={"paused": False, "max_concurrency": current.max_concurrency}) != current:
            if latest.paused:
                raise ValueError("Paused Codex subscription")
            return latest
        merged: Final = renewed.model_copy(update={"paused": latest.paused, "max_concurrency": latest.max_concurrency})
        await self.table.update_many(
            where={**_key(ref), "credential_b64": ciphertext},
            data={"credential_b64": encrypt_value_helper(merged.model_dump_json())},
        )
        return (await self.read(ref))[0]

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
    return Accounts(_Repository(prisma_client, use_writer=True).table, SharedQuotaStore(llm_router.health().store))


async def resolve(ref: str) -> ChatGPTClientCredential:
    account: Final = await accounts().get(ref)
    return ChatGPTClientCredential(
        access_token=account.access_token, account_id=account.account_id, max_concurrency=account.max_concurrency
    )
