"""Connection checks for a single dashboard-managed Codex deployment."""

import asyncio
import re
from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException

import litellm
from litellm.constants import HEALTH_CHECK_TIMEOUT_SECONDS
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.codex_accounts.database import accounts
from litellm.proxy.management_endpoints.codex_accounts.device import CodexGroup
from litellm.proxy.management_endpoints.codex_accounts.management import stored_param
from litellm.repositories.model_repository import ModelRepository
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota


def _failure(message: str) -> Mapping[str, object]:
    return {"status": "error", "result": {"error": message}}


async def _probe(model: str, ref: str) -> Mapping[str, object]:
    db: Final = accounts()
    quota: Final = ChatGPTQuota(db.store)
    state: Final = await quota.status(ref)
    paused: Final = state.manual_pause if state and state.limits else await db.is_paused(ref)
    if paused:
        return _failure("This Codex account is paused. Enable it in Codex accounts to test it.")
    if state and state.needs_auth:
        return _failure("Reauthorize this subscription in Codex accounts.")
    if not state or not state.limits or state.refreshing:
        return _failure("Codex usage unavailable. Check the account status and shared storage.")
    if not state.limits.remaining:
        return _failure("Codex quota exhausted. Check reset times in Codex accounts.")
    deployment: Final = {"litellm_params": {"model": model, "chatgpt_auth_file": ref}}
    params: Final = await quota.prepare(deployment, {"model": model})
    result: Final = as_str_mapping(
        await litellm.ahealth_check(  # pyright: ignore[reportUnknownMemberType]  # SDK accepts untyped model_params
            model_params=dict(params), mode="responses", prompt="Reply with OK."
        )
    )
    if result is None or "error" in result:
        error: Final = result.get("exception") if result else None
        if isinstance(error, litellm.AuthenticationError):
            return _failure("Reauthorize this subscription in Codex accounts.")
        if isinstance(error, litellm.RateLimitError):
            return _failure("Codex rate limit reached. Try again later.")
        return _failure("Codex connection failed. Check model access and gateway connectivity.")
    return {"status": "success", "result": {"model": model}}


async def codex_connection(
    user: UserAPIKeyAuth,
    model_id: object,
    stored: Mapping[str, object],
    requested: Mapping[str, object],
) -> Mapping[str, object] | None:
    if str(requested.get("chatgpt_auth_file")).startswith("db://codex/"):
        raise HTTPException(400, "Select a Codex deployment by ID instead of supplying a credential reference.")
    if not isinstance(model_id, str) or not re.fullmatch("codex-[a-f0-9]{64}", model_id):
        if str(stored.get("chatgpt_auth_file")).startswith("db://codex/"):
            raise HTTPException(400, "Select a specific Codex deployment to test.")
        return None
    if user.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Proxy administrator required.")
    from litellm.proxy.proxy_server import prisma_client

    try:
        row: Final = await ModelRepository(prisma_client).writer_table.find_unique(where={"model_id": model_id})
        if row is None:
            raise HTTPException(404, "Codex deployment not found.")
        ref: Final = stored_param(row.litellm_params, "chatgpt_auth_file")
        if not ref or not ref.startswith("db://codex/"):
            raise HTTPException(409, "This deployment has no Codex account.")
        group: Final = CodexGroup.model_validate(
            {"model_name": row.model_name, "model": stored_param(row.litellm_params, "model")}
        )
        if (
            requested.get("model") not in (None, group.model, group.model_name)
            or requested.get("custom_llm_provider") not in (None, "chatgpt")
            or any(v is not None for k, v in requested.items() if k not in ("model", "custom_llm_provider"))
        ):
            raise HTTPException(400, "Test the stored Codex deployment without connection overrides.")
        return await asyncio.wait_for(_probe(group.model, ref), timeout=HEALTH_CHECK_TIMEOUT_SECONDS)
    except HTTPException:
        raise
    except TimeoutError:
        return _failure("Codex connection test timed out.")
    except Exception:  # noqa: BLE001  # upstream and database errors may include credentials
        return _failure("Cannot test this Codex deployment. Check its account status and configuration.")
