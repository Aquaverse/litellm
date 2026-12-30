"""Admin-only enrollment for the existing ChatGPT quota router and the database model registry."""

import asyncio
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.chatgpt.authenticator import get_cached_authenticator, get_chatgpt_auth_file
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.codex_accounts.database import accounts, decode_account, reference, resolve
from litellm.proxy.management_endpoints.codex_accounts.device import (
    Account,
    CodexChallenge,
    CodexGroup,
    CodexLogin,
    DeviceFlow,
    Reauthorization,
)
from litellm.proxy.management_endpoints.codex_accounts.management import (
    CodexAccountView,
    delete_account,
    list_accounts,
    set_paused,
    stored_param,
)
from litellm.proxy.management_endpoints.codex_accounts.postgres import postgres_store
from litellm.proxy.management_endpoints.model_management_endpoints import add_new_model
from litellm.repositories.model_repository import ModelRepository
from litellm.router import Router
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import CodexConcurrency, ConcurrencyMeter
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo
from litellm.types.utils import echoed_cost_map_pricing_fields, pricing_override_fields

ChatGPTQuota.load_account = staticmethod(resolve)
SharedQuotaStore.postgres = postgres_store

router: Final = APIRouter(prefix="/codex/accounts", tags=["model management"])


class CodexLoginStatus(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: Literal["pending", "connected"]


@dataclass(frozen=True, slots=True)
class _Context:
    admin: UserAPIKeyAuth
    flow: DeviceFlow
    models: Router


async def _context(response: Response, admin: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> _Context:
    from litellm.proxy.proxy_server import llm_router, master_key, prisma_client, proxy_config, store_model_in_db

    if not master_key or admin.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Proxy administrator required.")
    if prisma_client is None or not store_model_in_db:
        raise HTTPException(503, "Set DATABASE_URL and STORE_MODEL_IN_DB=True.")
    checks: Final = proxy_config.router_settings.resolved().get("optional_pre_call_checks")
    if llm_router is None or not isinstance(checks, list) or "chatgpt_quota" not in checks:
        raise HTTPException(503, "Enable chatgpt_quota in router_settings.optional_pre_call_checks.")
    cache: Final = llm_router.health().store
    response.headers["Cache-Control"] = "no-store"  # rebind-ok: FastAPI uses the injected response for the cache policy
    return _Context(admin, DeviceFlow(SharedQuotaStore(cache), admin.user_id or "master"), llm_router)


def _groups(models: Router) -> tuple[CodexGroup, ...]:
    def group(d: Mapping[str, object]) -> CodexGroup | None:
        try:
            params: Final = as_str_mapping(d.get("litellm_params")) or {}
            return CodexGroup.model_validate({"model_name": d.get("model_name"), "model": params.get("model")})
        except ValidationError:
            return None

    return tuple(dict.fromkeys(g for d in models.registry().deployments() or () if (g := group(d)) is not None))


def _member(d: Mapping[str, object], group: CodexGroup) -> str:
    params: Final = as_str_mapping(d.get("litellm_params")) or {}
    info: Final = as_str_mapping(d.get("model_info")) or {}
    path: Final = get_chatgpt_auth_file(params)
    ordered: Final = params.get("order") is not None or info.get("team_id")
    if params.get("model") != group.model or not path or ordered:
        raise HTTPException(409, "Choose a dedicated Codex group without deployment ordering.")
    return path


def _validate(models: Router, group: CodexGroup, account_id: str | None = None) -> None:
    for d in models.registry().deployments(group.model_name) or ():
        path = _member(d, group)
        if (
            account_id
            and not path.startswith("db://codex/")
            and get_cached_authenticator(path).read_account_id() == account_id
        ):
            raise HTTPException(409, "This subscription already belongs to the group as a file deployment.")


@dataclass(frozen=True, slots=True)
class _Pricing:
    base_model: str | None
    provider: str | None
    overrides: Mapping[str, object]


def _pricing(litellm_params: object, model_info: object) -> _Pricing:
    params: Final = as_str_mapping(litellm_params) or {}
    info: Final = as_str_mapping(model_info) or {}
    if info.get("team_id") or params.get("order") is not None:
        raise HTTPException(409, "Choose a dedicated Codex group without deployment ordering.")
    base: Final = info.get("base_model") or stored_param(params, "base_model")
    provider: Final = info.get("pricing_provider")
    echoed: Final = echoed_cost_map_pricing_fields(info)
    overrides: Final = MappingProxyType(
        {
            **{k: info[k] for k in pricing_override_fields(info) if k not in echoed},
            **{k: params[k] for k in pricing_override_fields(params)},
        }
    )
    return _Pricing(
        base_model=base if isinstance(base, str) else None,
        provider=provider if isinstance(provider, str) else None,
        overrides=overrides,
    )


def _config_pricing(deployment: Mapping[str, object]) -> _Pricing | None:
    info: Final = as_str_mapping(deployment.get("model_info")) or {}
    if info.get("db_model"):
        return None
    return _pricing(deployment.get("litellm_params"), info)


def _group_pricing(group: CodexGroup, members: tuple[_Pricing, ...]) -> _Pricing:
    if not members:
        return _Pricing(None, None, MappingProxyType({}))
    template: Final = next((member for member in members if member.base_model), members[0])
    automatic: Final = group.model.removeprefix("chatgpt/")

    def matches(member: _Pricing) -> bool:
        return (
            (member.base_model or automatic) == (template.base_model or automatic)
            and member.provider == template.provider
            and member.overrides == template.overrides
        )

    if not all(map(matches, members)):
        raise HTTPException(
            409, "Group pricing differs. Align base models and custom prices before adding a subscription."
        )
    return template


def _deployment_id(group: CodexGroup, ref: str) -> str:
    digest: Final = hashlib.sha256(f"{group.model_name}:{ref}".encode()).hexdigest()
    return f"codex-{digest}"


def deployment_for(group: CodexGroup, ref: str, members: tuple[_Pricing, ...] = ()) -> Deployment:
    pricing: Final = _group_pricing(group, members)
    return Deployment(
        model_name=group.model_name,
        litellm_params=LiteLLM_Params(model=group.model, chatgpt_auth_file=ref, **pricing.overrides),
        model_info=ModelInfo(
            id=_deployment_id(group, ref),
            mode="responses",
            base_model=pricing.base_model,
            pricing_provider=pricing.provider,
        ),
    )


async def _bind(ctx: _Context, group: CodexGroup, account: Account) -> None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Model database unavailable.")
    await asyncio.to_thread(_validate, ctx.models, group, account.account_id)
    ref: Final = reference(account)
    model_id: Final = _deployment_id(group, ref)
    rows: Final = await ModelRepository(prisma_client).writer_table.find_many(
        where={"OR": [{"model_name": group.model_name}, {"model_id": model_id}]}
    )
    for row in rows:
        if row.model_name != group.model_name or stored_param(row.litellm_params, "model") != group.model:
            raise HTTPException(409, "Choose a separate group for each upstream model.")
        if row.model_id == model_id and stored_param(row.litellm_params, "chatgpt_auth_file") != ref:
            raise HTTPException(409, "The deployment no longer belongs to this account.")
    if any(row.model_id == model_id for row in rows):
        return
    stored: Final = tuple(_pricing(row.litellm_params, row.model_info) for row in rows)
    configured: Final = tuple(
        pricing
        for d in ctx.models.registry().deployments(group.model_name, source="named") or ()
        if (pricing := _config_pricing(d)) is not None
    )
    deployment: Final = deployment_for(group, ref, stored + configured)
    await add_new_model(model_params=deployment, user_api_key_dict=ctx.admin)


async def _publish(ctx: _Context, group: CodexGroup, account: Account) -> None:
    await _bind(ctx, group, account)
    ref: Final = reference(account)
    paused: Final = await accounts().save(account)
    await ChatGPTQuota(ctx.flow.store).reset(ref, paused=paused)


@router.get("/groups")
async def codex_groups(ctx: Annotated[_Context, Depends(_context)]) -> tuple[CodexGroup, ...]:
    return _groups(ctx.models)


@router.post("/start")
async def start_codex_login(group: CodexGroup, ctx: Annotated[_Context, Depends(_context)]) -> CodexChallenge:
    _validate(ctx.models, group)
    try:
        return await ctx.flow.begin(group)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  # upstream error bodies may contain device credentials
        raise HTTPException(
            502, "Cannot start device login. Check shared storage and authentication service connectivity."
        ) from None


@router.post("/poll")
async def poll_codex_login(login: CodexLogin, ctx: Annotated[_Context, Depends(_context)]) -> CodexLoginStatus:
    try:
        result: Final = await ctx.flow.poll(login.session)
        if result is None:
            return CodexLoginStatus(status="pending")
        target, account = result
        if isinstance(target, Reauthorization):
            if target.ref != reference(account):
                raise HTTPException(409, "Sign in with the original Codex account.")
            paused: Final = await accounts().change(target.row_id, login=account)
            await ChatGPTQuota(ctx.flow.store).reset(target.ref, paused=paused)
        else:
            await _publish(ctx, target, account)
        return CodexLoginStatus(status="connected")
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  # never include tokens, validation input or filesystem paths in errors
        raise HTTPException(502, "Cannot complete login. Check the login service and database.") from None


class CodexLimit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    max_concurrency: PositiveInt | None


@router.put("/{account_id}/concurrency", status_code=204)
async def set_codex_limit(account_id: str, state: CodexLimit, ctx: Annotated[_Context, Depends(_context)]) -> None:
    await accounts().set_limit(account_id, state.max_concurrency)


class CodexPause(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    paused: bool


@router.get("")
async def codex_accounts(ctx: Annotated[_Context, Depends(_context)]) -> tuple[CodexAccountView, ...]:
    return await list_accounts(accounts())


@router.get("/{account_id}/concurrency")
async def codex_concurrency(
    account_id: str, ctx: Annotated[_Context, Depends(_context)], model: str | None = None
) -> CodexConcurrency:
    row: Final = await accounts().lookup(account_id)
    try:
        return await ConcurrencyMeter(ctx.flow.store).report(row.credential_name, model)
    except Exception:  # noqa: BLE001  # keep shared storage details private
        raise HTTPException(503, "Codex concurrency statistics unavailable.") from None


@router.post("/{account_id}/groups", status_code=204)
async def add_codex_model(account_id: str, group: CodexGroup, ctx: Annotated[_Context, Depends(_context)]) -> None:
    row: Final = await accounts().lookup(account_id)
    try:
        account: Final = decode_account(row.credential_name, row.credential_b64)
    except ValueError:
        raise HTTPException(409, "Reauthorize this Codex account before adding a model.") from None
    try:
        await _bind(ctx, group, account)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  # database exceptions can contain credential parameters
        raise HTTPException(502, "Cannot add this Codex model. Check the model registry.") from None


@router.post("/{account_id}/reauthorize")
async def reauthorize_codex(account_id: str, ctx: Annotated[_Context, Depends(_context)]) -> CodexChallenge:
    row: Final = await accounts().lookup(account_id)
    try:
        return await ctx.flow.begin(Reauthorization(row_id=row.id, ref=row.credential_name))
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  # upstream errors can contain device codes
        raise HTTPException(502, "Cannot start device login.") from None


@router.patch("/{account_id}", status_code=204)
async def pause_codex(account_id: str, state: CodexPause, ctx: Annotated[_Context, Depends(_context)]) -> None:
    await set_paused(accounts(), account_id, state.paused)


@router.delete("/{account_id}", status_code=204)
async def delete_codex(account_id: str, ctx: Annotated[_Context, Depends(_context)]) -> None:
    await delete_account(accounts(), account_id, ctx.admin)
