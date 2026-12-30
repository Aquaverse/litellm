"""Admin-facing views of gateway credentials and their model deployments."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.chatgpt.common_utils import decode_jwt_claims
from litellm.llms.chatgpt.quota import Limits
from litellm.proxy._types import ModelInfoDelete, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.management_endpoints.codex_accounts.database import Accounts, decode_account
from litellm.proxy.management_endpoints.codex_accounts.device import Account
from litellm.proxy.management_endpoints.model_management_endpoints import delete_model
from litellm.repositories.model_repository import ModelRepository
from litellm.router_utils.pre_call_checks.chatgpt_cache import CacheMeter, CacheWindow
from litellm.router_utils.pre_call_checks.chatgpt_capacity import Capacity
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota, Snapshot

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserProviderCredentials as Row


class CodexAllowance(BaseModel):
    model_config = ConfigDict(frozen=True)
    remaining_percent: float
    resets_at: int | None


Status: TypeAlias = Literal["active", "paused", "exhausted", "reauthorize", "unavailable", "unassigned"]


class CodexAccountView(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    email: str | None
    groups: tuple[str, ...]
    deployment_ids: tuple[str, ...] = ()
    five_hour: CodexAllowance | None
    weekly: CodexAllowance | None
    status: Status
    active_requests: int | None = None
    max_concurrency: int | None = None
    prompt_cache: tuple[CacheWindow, ...] = ()


@dataclass(frozen=True, slots=True)
class Binding:
    model_id: str
    group: str
    ref: str


def stored_param(params: object, key: Literal["model", "chatgpt_auth_file", "base_model"]) -> str | None:
    value: Final = (as_str_mapping(params) or {}).get(key)
    if not isinstance(value, str):
        return None
    return decrypt_value_helper(value, key, exception_type="debug", return_original_value=True)


async def bindings() -> tuple[Binding, ...]:
    from litellm.proxy.proxy_server import prisma_client

    rows: Final = await ModelRepository(prisma_client).writer_table.find_many(
        where={"model_id": {"startsWith": "codex-"}}
    )
    return tuple(
        Binding(row.model_id, row.model_name, ref)
        for row in rows
        if (ref := stored_param(row.litellm_params, "chatgpt_auth_file")) and ref.startswith("db://codex/")
    )


def _email(account: Account) -> str | None:
    identity: Final = decode_jwt_claims(account.id_token)
    access: Final = decode_jwt_claims(account.access_token)
    profile: Final[Mapping[str, object]] = as_str_mapping(access.get("https://api.openai.com/profile")) or {}
    return next(
        (
            v
            for v in (identity.get("email"), profile.get("email"), access.get("email"))
            if isinstance(v, str) and "@" in v
        ),
        None,
    )


def _window(limits: Limits | None, seconds: int) -> CodexAllowance | None:
    if limits is None:
        return None
    window: Final = next((w for w in limits.windows if w.limit_window_seconds == seconds), None)
    if window is None:
        return None
    return CodexAllowance(remaining_percent=max(0, 100 - window.used_percent), resets_at=window.reset_at)


def _status(paused: bool, assigned: bool, snapshot: Snapshot | None) -> Status:
    if paused:
        return "paused"
    if not assigned:
        return "unassigned"
    if snapshot and snapshot.needs_auth:
        return "reauthorize"
    if not snapshot or not snapshot.limits or snapshot.refreshing:
        return "unavailable"
    return "active" if snapshot.limits.remaining else "exhausted"


def view(
    row_id: str, account: Account | None, links: tuple[Binding, ...], snapshot: Snapshot | None
) -> CodexAccountView:
    limits: Final = snapshot.limits if snapshot else None
    return CodexAccountView(
        id=row_id,
        email=_email(account) if account else None,
        groups=tuple(sorted({link.group for link in links})),
        deployment_ids=tuple(sorted(link.model_id for link in links)),
        status=_status(account.paused, bool(links), snapshot) if account else "unavailable",
        five_hour=_window(limits, 18000),
        weekly=_window(limits, 604800),
    )


async def list_accounts(db: Accounts) -> tuple[CodexAccountView, ...]:
    rows, links = await asyncio.gather(db.rows(), bindings())
    quota: Final = ChatGPTQuota(db.store)
    slots: Final = asyncio.Semaphore(8)

    async def describe(row: "Row") -> CodexAccountView:
        ref: Final = row.credential_name
        assigned: Final = tuple(link for link in links if link.ref == ref)
        try:
            account: Final = decode_account(ref, row.credential_b64)
        except ValueError:
            return view(row.id, None, assigned, None)
        async with slots:
            snapshot: Final = await quota.status(ref, cached_only=account.paused or not assigned)
            active, cache = await asyncio.gather(
                Capacity(db.store).active(ref), CacheMeter(db.store).report(ref), return_exceptions=True
            )
        return view(row.id, account, assigned, snapshot).model_copy(
            update={
                "active_requests": active if isinstance(active, int) else None,
                "max_concurrency": account.max_concurrency,
                "prompt_cache": cache if isinstance(cache, tuple) else (),
            }
        )

    return tuple(await asyncio.gather(*(describe(row) for row in rows)))


async def set_paused(db: Accounts, row_id: str, paused: bool) -> None:
    row: Final = await db.lookup(row_id)
    await db.change(row_id, paused=paused)
    await ChatGPTQuota(db.store).reset(row.credential_name, paused=paused)


async def delete_account(db: Accounts, row_id: str, admin: UserAPIKeyAuth) -> None:
    ref: Final = (await db.lookup(row_id)).credential_name
    await set_paused(db, row_id, True)
    # If model removal fails partway through, leave the credential paused so deletion can be retried.
    for link in await bindings():
        if link.ref == ref:
            await delete_model(model_info=ModelInfoDelete(id=link.model_id), user_api_key_dict=admin)
    if any(link.ref == ref for link in await bindings()):
        raise HTTPException(409, "New deployment detected. Refresh the list and retry deletion.")
    await db.remove(row_id, ref)
    await ChatGPTQuota(db.store).reset(ref)
