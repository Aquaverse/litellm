"""Scoped enterprise console routes."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Final, Literal, TypeAlias, get_args

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field

from litellm.proxy.route_metadata import RouteCategory, route_category

from . import gateway_calendar as calendar
from . import gateway_reports as reports
from .auth_service import AskPepioAuthService
from .endpoints import get_askpepio_auth_service
from .gateway_corrections import Correction, exceptions, history, repair
from .gateway_diagnostics import diagnostics, provider_details
from .gateway_files import Extracted, File, extract_file
from .gateway_ledger import (
    Context,
    Entry,
    Manifest,
    Settings,
    balances,
    close_run,
    entries,
    manifests,
    model_counts,
    publish,
    reconcile,
    register,
    revision,
)
from .gateway_policy import Budgets, Catalog, Category, Contract, Identifier, Preferences, Privacy, Revision
from .gateway_providers import ProviderProfiles, router_model, router_models, usd_cny_rate
from .gateway_setup import (
    ExtendedPermissions,
    SetupEdit,
    candidates,
    membership_for,
    readiness,
    refresh_device_models,
    router_catalog,
)
from .gateway_tools import Message, protect_chat
from .jwt_verifier import AskPepioAuthError
from .key_projection import gateway_models
from .models import CORE_SETUP_SCOPES, SETUP_SCOPES, AuthenticatedMgmtCaller
from .store import LiteLLMKeyCacheEvictor, PrismaAskPepioStore

router: Final = APIRouter(prefix="/organizations/{org_id}")
_META: Final = route_category(RouteCategory.MANAGEMENT)
_Limit: TypeAlias = Annotated[int, Query(ge=1, le=500)]
_Offset: TypeAlias = Annotated[int, Query(ge=0)]
_Result: TypeAlias = Mapping[str, object]


def runtime_store() -> PrismaAskPepioStore:
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        raise HTTPException(503, "database_required")
    return PrismaAskPepioStore(proxy_server.prisma_client)


@dataclass(frozen=True, slots=True)
class Access:
    org: str
    token: str | None
    auth: AskPepioAuthService
    store: PrismaAskPepioStore

    async def require(
        self, scope: str, instance: str | None = None, member: str | None = None
    ) -> AuthenticatedMgmtCaller:
        try:
            return await self.auth.authenticate_bearer(
                self.token,
                required_scopes=(scope,),
                org_id=self.org,
                instance_id=instance,
                member_id=member,
                require_active_org_for_provision=True,
            )
        except AskPepioAuthError as exc:
            raise HTTPException(exc.status_code, exc.error) from exc

    async def write(self, scope: str, key: str, op: Revision, data: Contract) -> Settings:
        caller: Final = await self.require(scope)
        if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
            raise HTTPException(503, "gateway_v2_disabled")
        if isinstance(data, Catalog):
            allowed: Final = await candidates(self.store, self.org, router_catalog())
            if any(model.model not in allowed or "*" in model.model for model in data.models):
                raise HTTPException(422, "unknown_model")
        async with self.store.gateway_transaction(self.org) as db:
            result: Final = await publish(db, self.org, key, caller.litellm_user_id, op, data)
            if not isinstance(data, Catalog):
                return result
            current: Final = await revision(db, self.org, key)
            changed: Final = await refresh_device_models(db, self.org, Catalog.model_validate(current.payload))
        if changed:
            from litellm.proxy import proxy_server

            await LiteLLMKeyCacheEvictor(
                user_api_key_cache=proxy_server.user_api_key_cache,
                proxy_logging_obj=proxy_server.proxy_logging_obj,
            ).evict_keys(changed)
        return result

    async def task_rows(self, ids: tuple[str, ...]) -> tuple[tuple[Entry, ...], bool]:
        caller: Final = await self.require("usage.read")
        money: Final = "cost.read" in caller.scopes
        if money:
            await self.require("cost.read")
        return await entries(self.store.gateway_reader(), self.org, runs=ids), money


def access(
    org_id: str,
    request: Request,
    auth: Annotated[AskPepioAuthService, Depends(get_askpepio_auth_service)],
    store: Annotated[PrismaAskPepioStore, Depends(runtime_store)],
) -> Access:
    return Access(org_id, request.headers.get("authorization"), auth, store)


_Admin: TypeAlias = Annotated[Access, Depends(access)]


class PrivacyEdit(Revision):
    privacy: Privacy


class CatalogEdit(Revision):
    catalog: Catalog


@router.get("/gateway/readiness", openapi_extra=_META)
async def platform_readiness(admin: _Admin) -> _Result:
    await admin.require("org_admin.assign")
    if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        return {"enabled": False}
    return await readiness(admin.store, admin.org)


@router.get("/gateway/setup", openapi_extra=_META)
async def workspace_setup(admin: _Admin) -> _Result:
    caller: Final = await admin.require("usage.read")
    if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        return {"enabled": False}
    grant, member = await membership_for(admin.store, admin.org, caller.issuer, caller.subject)
    scopes: Final = member.allowed_scopes(grant) & SETUP_SCOPES
    return {
        **await readiness(admin.store, admin.org, scopes),
        "scopes": sorted(scopes),
    }


@router.get("/gateway/admins/{subject}", openapi_extra=_META)
async def read_setup_access(admin: _Admin, subject: str) -> _Result:
    caller: Final = await admin.require("org_admin.assign")
    if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        return {"enabled": False}
    grant, member = await membership_for(admin.store, admin.org, caller.issuer, subject)
    return {
        "enabled": True,
        "assignment": member.assignment_id(),
        "version": member.setup_version,
        "scopes": sorted(member.allowed_scopes(grant) & SETUP_SCOPES),
    }


@router.put("/gateway/admins/{subject}", openapi_extra=_META)
async def change_setup_access(admin: _Admin, subject: str, body: SetupEdit) -> Settings:
    caller: Final = await admin.require("org_admin.assign")
    grant, member = await membership_for(admin.store, admin.org, caller.issuer, subject)
    if grant.role != "org_admin" or caller.subject == subject:
        raise HTTPException(403, "org_admin_required")
    if body.assignment != member.assignment_id():
        raise HTTPException(409, "assignment_changed")
    extended: Final = body.extended or not CORE_SETUP_SCOPES.issuperset(body.permissions.scopes)
    if member.setup_extended and not extended:
        raise HTTPException(409, "extended_permissions_required")
    permissions: Final = ExtendedPermissions(scopes=body.permissions.scopes) if extended else body.permissions
    return await admin.write("org_admin.assign", member.access_resource(), body, permissions)


@router.get("/gateway/changes", openapi_extra=_META)
async def get_changes(admin: _Admin) -> _Result:
    """List recent setup revisions and failed requests without including message text or credentials."""
    await admin.require("gateway.audit.read")
    async with admin.store.gateway_transaction(admin.org) as db:
        await reconcile(db, admin.org)
    return await diagnostics(admin.store.gateway_reader(), admin.org)


@router.get("/gateway/providers", openapi_extra=_META)
async def get_providers(admin: _Admin) -> _Result:
    """Read the eligible LiteLLM model groups, providers, and prices without deployment credentials."""
    await admin.require("gateway.providers.read")
    eligible: Final = await candidates(admin.store, admin.org, router_catalog())
    async with admin.store.gateway_transaction(admin.org) as tx:
        await reconcile(tx, admin.org)
    return await provider_details(admin.store.gateway_reader(), admin.org, eligible)


class ProviderProfileEdit(Revision):
    profiles: ProviderProfiles


@router.get("/gateway/provider-profiles", openapi_extra=_META)
async def get_provider_profiles(admin: _Admin) -> Settings:
    await admin.require("gateway.providers.read")
    return await revision(admin.store.gateway_reader(), admin.org, "provider-profiles")


@router.put("/gateway/provider-profiles", openapi_extra=_META)
async def set_provider_profiles(admin: _Admin, body: ProviderProfileEdit) -> Settings:
    return await admin.write("gateway.providers.write", "provider-profiles", body, body.profiles)


class BudgetEdit(Revision):
    budgets: Budgets


class PreferenceEdit(Revision):
    preferences: Preferences


class Example(Contract):
    member_id: Identifier | None = None
    body: str = Field(default="", max_length=50000)
    file: File | None = None
    attachment: str = Field(default="", max_length=102400)
    preferences: Preferences = Preferences()


class TaskQuery(Contract):
    run_ids: tuple[Identifier, ...] = Field(min_length=1, max_length=100)


@router.get("/gateway/privacy", openapi_extra=_META)
async def get_privacy(admin: _Admin) -> Settings:
    await admin.require("gateway.privacy.read")
    return await revision(admin.store.gateway_reader(), admin.org, "privacy")


@router.put("/gateway/privacy", openapi_extra=_META)
async def set_privacy(admin: _Admin, body: PrivacyEdit) -> Settings:
    return await admin.write("gateway.privacy.write", "privacy", body, body.privacy)


@router.post("/gateway/privacy/test", openapi_extra=_META)
async def preview(admin: _Admin, body: Example) -> _Result:
    """Inspect a synthetic text sample without persistence, routing or billing."""
    await admin.require("gateway.privacy.test")
    if body.file and body.attachment:
        raise HTTPException(422, "ambiguous_attachment")
    attachment: Final = await asyncio.to_thread(extract_file, body.file) if body.file else Extracted(body.attachment)
    if len(body.attachment.encode()) > 102400 or not (body.body or attachment.text):
        raise HTTPException(422, "invalid_sample")
    setting: Final = await revision(admin.store.gateway_reader(), admin.org, "privacy")
    result, _, _ = await asyncio.to_thread(
        protect_chat,
        messages=(Message(role="user", content=body.body), Message(role="user", content=attachment.text)),
        tools=None,
        sources=("body", "attachment"),
        privacy=Privacy.model_validate(setting.payload).for_member(body.member_id),
        prefs=body.preferences,
        message_indexes=(0, 0),
        word_breaks={1: attachment.word_breaks} if attachment.word_breaks else {},
        ocr_ranges={1: attachment.ocr_ranges} if attachment.ocr_ranges else {},
    )
    return {"version": setting.version, "blocked": result.blocked, "texts": result.texts, "hits": result.hits[:200]}


@router.get("/gateway/models", openapi_extra=_META)
async def get_catalog(admin: _Admin) -> _Result:
    await admin.require("gateway.models.read")
    db: Final = admin.store.gateway_reader()
    settings: Final = await revision(db, admin.org, "models")
    fx: Final = usd_cny_rate()
    router_source: Final = router_catalog()
    available: Final = await candidates(admin.store, admin.org, router_source)
    details: Final = await router_models(available, fx)
    return {
        "candidates": details,
        "restricted": tuple(name for name in gateway_models(router_source) if name not in available),
        "usd_cny_rate": fx,
        "version": settings.version,
        "payload": settings.payload,
        "providers": {m.model: ", ".join(m.providers) for m in details},
        "today": await model_counts(db, admin.org),
    }


@router.put("/gateway/models", openapi_extra=_META)
async def set_catalog(admin: _Admin, body: CatalogEdit) -> Settings:
    return await admin.write("gateway.models.write", "models", body, body.catalog)


@router.get("/budgets", openapi_extra=_META)
@router.get("/budgets/alerts", openapi_extra=_META)
async def get_budgets(admin: _Admin, request: Request) -> _Result:
    await admin.require("budget.read")
    async with admin.store.gateway_transaction(admin.org) as db:
        await reconcile(db, admin.org)
        saved: Final = await revision(db, admin.org, "budgets")
        amounts: Final = await balances(db, admin.org)
        if request.url.path.endswith("/alerts"):
            return {"version": saved.version, "rules": tuple(r for r in amounts if r.alert)}
        models: Final = await revision(db, admin.org, "models")
        catalog: Final = Catalog.model_validate(models.payload).models if models.version else ()
        fx: Final = usd_cny_rate()
        prices: Final = {m.model: router_model(m.model, fx) for m in catalog}
        return {
            "version": saved.version,
            "payload": saved.payload,
            "currency": "CNY",
            "usd_cny_rate": fx,
            "targets": tuple(
                {
                    "model": m.model,
                    "enabled": m.enabled,
                    "priced": prices[m.model].rate is not None,
                    "max_output_tokens": prices[m.model].max_output_tokens,
                }
                for m in catalog
            ),
            "rules": amounts,
        }


@router.put("/budgets", openapi_extra=_META)
async def set_budgets(admin: _Admin, body: BudgetEdit) -> Settings:
    return await admin.write("budget.write", "budgets", body, body.budgets)


@router.post("/gateway/contexts", openapi_extra=_META)
async def create_context(admin: _Admin, body: Context) -> Mapping[str, str]:
    """Bind a logical request to a verified instance, agent and optional task run."""
    await admin.require("gateway.context", body.instance_id, body.member_id)
    async with admin.store.gateway_transaction(admin.org) as db:
        return {"audit_context_id": await register(db, admin.org, body)}


async def _personal(admin: Access, instance_id: str, agent_id: str) -> Context:
    caller: Final = await admin.require("gateway.preferences", instance_id)
    if not caller.member_id:
        raise HTTPException(403, "missing_member")
    return Context(member_id=caller.member_id, instance_id=instance_id, agent_id=agent_id, request_id="preferences")


_PREF: Final = "/gateway/instances/{instance_id}/agents/{agent_id}/preferences"


@router.get("/gateway/instances/{instance_id}/agents/{agent_id}/privacy/ruleset", openapi_extra=_META)
async def get_client_ruleset(admin: _Admin, instance_id: str, agent_id: Identifier) -> JSONResponse:
    """Return only explicitly shared blocking rules for the authenticated instance and member."""
    identity: Final = await _personal(admin, instance_id, agent_id)
    if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        raise HTTPException(503, "gateway_v2_disabled")
    policy: Final = await revision(admin.store.gateway_reader(), admin.org, "privacy")
    if not policy.version:
        raise HTTPException(404, "privacy_not_published")
    privacy: Final = Privacy.model_validate(policy.payload).for_member(identity.member_id)
    payload: Final = {
        "schema_version": 1,
        "policy_version": policy.version,
        "categories": tuple(c for c in privacy.client_categories if privacy.mode(c) == "block"),
        "keywords": tuple(
            {"term": k.term, "match": k.match}
            for k in privacy.keywords
            if k.client_enabled and privacy.keyword_action(k, False) == "block"
        ),
        "identifiers": tuple(
            {"prefix": r.prefix, "digits": r.digits} for r in privacy.identifiers if r.enabled and r.client_enabled
        ),
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@router.get(_PREF, openapi_extra=_META)
async def get_preferences(admin: _Admin, instance_id: str, agent_id: Identifier, session_only: bool = False) -> _Result:
    """Use session_only for chats without a registered request context, which ignore saved agent preferences."""
    identity: Final = await _personal(admin, instance_id, agent_id)
    if session_only and os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        raise HTTPException(503, "gateway_v2_disabled")
    db: Final = admin.store.gateway_reader()
    saved: Final = Settings() if session_only else await revision(db, admin.org, identity.preference_key())
    policy: Final = await revision(db, admin.org, "privacy")
    privacy: Final = Privacy.model_validate(policy.payload).for_member(identity.member_id)
    prefs: Final = Preferences.model_validate(saved.payload)
    categories: Final[tuple[Category, ...]] = get_args(Category)
    rules: Final = {category: privacy.mode(category) for category in categories}
    return {
        "version": saved.version,
        "preferences": prefs,
        "policy_version": policy.version,
        "scope": privacy.scope,
        "effective": {"body": privacy.enabled("body", prefs), "attachment": privacy.enabled("attachment", prefs)},
        "rules": rules,
        "has_mandatory_keywords": any(
            keyword.mandatory and privacy.keyword_action(keyword, False) != "off" for keyword in privacy.keywords
        ),
        "has_block_rules": "block" in rules.values()
        or any(r.enabled for r in privacy.identifiers)
        or any(privacy.keyword_action(keyword, False) == "block" for keyword in privacy.keywords),
    }


@router.put(_PREF, openapi_extra=_META)
async def set_preferences(admin: _Admin, instance_id: str, agent_id: Identifier, body: PreferenceEdit) -> Settings:
    identity: Final = await _personal(admin, instance_id, agent_id)
    async with admin.store.gateway_transaction(admin.org) as db:
        return await publish(db, admin.org, identity.preference_key(), identity.member_id, body, body.preferences)


class CloseRun(Revision):
    manifest: Manifest


@router.post("/gateway/task-runs/{run_id}/close", openapi_extra=_META)
async def finish(admin: _Admin, run_id: Identifier, body: CloseRun) -> Settings:
    """Declare the verified request list without charging the task again."""
    await admin.require("gateway.context", body.manifest.instance_id, body.manifest.member_id)
    async with admin.store.gateway_transaction(admin.org) as db:
        return await close_run(db, admin.org, run_id, body.manifest, body)


@router.get("/task-runs/{run_id}/usage", openapi_extra=_META)
async def task_usage(admin: _Admin, run_id: Identifier, offset: _Offset = 0, limit: _Limit = 100) -> _Result:
    rows, money = await admin.task_rows((run_id,))
    closed: Final = await manifests(admin.store.gateway_reader(), admin.org, (run_id,))
    return reports.task(run_id, rows, money, offset, limit, manifest=closed.get(run_id))


@router.post("/task-runs/usage/query", openapi_extra=_META)
async def task_batch(admin: _Admin, body: TaskQuery) -> _Result:
    """Return execution totals without exposing charges to usage-only callers."""
    rows, money = await admin.task_rows(body.run_ids)
    closed: Final = await manifests(admin.store.gateway_reader(), admin.org, body.run_ids)
    return {
        "runs": tuple(
            reports.task(key, rows, money, limit=0, manifest=closed.get(key)) for key in dict.fromkeys(body.run_ids)
        )
    }


@dataclass(frozen=True, slots=True)
class Filters:
    start: datetime
    end: datetime
    member_id: str | None
    instance_id: str | None
    model: str | None
    run_id: str | None
    q: str
    status: str | None
    matching_members: frozenset[str] = frozenset()
    matching_instances: frozenset[str] = frozenset()

    def matches(self, r: Entry, *, audit: bool = False) -> bool:
        return (
            self.member_id in (None, r.member_id)
            and self.instance_id in (None, r.instance_id)
            and self.model in (None, r.model)
            and self.run_id in (None, r.run_id)
            and (
                self.status in (None, r.status, r.audit.get("outcome"), r.audit.get("scope"))
                or self.status == reports.redaction(r)
            )
            and (
                not self.q
                or r.member_id in self.matching_members
                or r.instance_id in self.matching_instances
                or any(
                    self.q in v.casefold()
                    for v in (
                        r.request_id,
                        r.model,
                        r.snapshot.model_name,
                        r.member_id,
                        r.instance_id,
                        *(("gateway", reports.group_key(r, "provider")) if not audit else ()),
                    )
                )
            )
        )

    async def rows(self, admin: Access, *, audit: bool = False) -> tuple[Entry, ...]:
        await admin.require("gateway.audit.read" if audit else "cost.read")
        rows: Final = await entries(admin.store.gateway_reader(), admin.org, start=self.start, end=self.end)
        return tuple(
            r
            for r in rows
            if (audit or r.status in ("settled", "unpriced", "pending")) and self.matches(r, audit=audit)
        )


def filters(
    start: Annotated[datetime, Query(alias="from")],
    end: Annotated[datetime, Query(alias="to")],
    member_id: str | None = None,
    instance_id: str | None = None,
    model: str | None = None,
    run_id: str | None = None,
    q: str = "",
    status: str | None = None,
    matching_members: Annotated[tuple[str, ...], Query(max_length=100)] = (),
    matching_instances: Annotated[tuple[str, ...], Query(max_length=100)] = (),
) -> Filters:
    if not start.tzinfo or not end.tzinfo or not timedelta(0) < end - start <= timedelta(days=31):
        raise HTTPException(422, "invalid_window")
    return Filters(
        start,
        end,
        member_id,
        instance_id,
        model,
        run_id,
        q.strip().casefold(),
        status,
        frozenset(matching_members),
        frozenset(matching_instances),
    )


_Filter: TypeAlias = Annotated[Filters, Depends(filters)]


_Calendar: TypeAlias = Annotated[calendar.Selection, Depends(calendar.selection)]


@router.get("/usage/settings", openapi_extra=_META)
async def reporting_settings(admin: _Admin) -> Settings:
    """Read the organization's default reporting date and revision."""
    await admin.require("usage.read")
    return await revision(admin.store.gateway_reader(), admin.org, "reporting")


@router.put("/usage/settings", openapi_extra=_META)
async def set_reporting_settings(admin: _Admin, body: calendar.Edit) -> Settings:
    """Set the default reporting date or clear it with null."""
    if body.default_start_date and body.default_start_date > datetime.now(reports.BJ).date():
        raise HTTPException(422, "future_start_date")
    return await admin.write(
        "usage.settings.write", "reporting", body, calendar.Preferences(default_start_date=body.default_start_date)
    )


@router.get("/usage/summary", openapi_extra=_META)
async def usage_summary(admin: _Admin, query: _Calendar) -> _Result:
    """Return Beijing calendar usage and, with a cost grant, settled enterprise charges."""
    caller: Final = await admin.require("usage.read")
    money: Final = "cost.read" in caller.scopes
    if money:
        await admin.require("cost.read")
    return await calendar.report(
        admin.store.gateway_reader(), admin.org, query, usage=True, money=money, now=datetime.now(reports.BJ)
    )


@router.get("/costs/daily", openapi_extra=_META)
async def daily_costs(admin: _Admin, query: _Calendar) -> _Result:
    """Return daily charges and a period total with the same dates as the usage report."""
    await admin.require("cost.read")
    return await calendar.report(
        admin.store.gateway_reader(), admin.org, query, usage=False, money=True, now=datetime.now(reports.BJ)
    )


@router.get("/costs/summary", openapi_extra=_META)
@router.get("/costs/analysis", openapi_extra=_META)
async def costs(admin: _Admin, query: _Filter, group_by: reports.Group = "member") -> _Result:
    rows: Final = await query.rows(admin)
    return {"totals": reports.totals(rows, True), "groups": reports.analysis(rows, group_by, True)}


@router.get("/costs/transactions", openapi_extra=_META)
async def charges(admin: _Admin, query: _Filter, limit: _Limit = 100, offset: _Offset = 0) -> _Result:
    rows: Final = await query.rows(admin)
    return {
        "totals": reports.totals(rows, True),
        "rows": tuple(reports.charge(r) for r in rows[offset : offset + limit]),
    }


@router.get("/costs/export", openapi_extra=_META)
async def cost_csv(admin: _Admin, query: _Filter) -> Response:
    await admin.require("cost.export")
    return Response(
        reports.export(await query.rows(admin)),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="charges.csv"', "Cache-Control": "no-store"},
    )


@router.get("/gateway/requests", openapi_extra=_META)
@router.get("/gateway/privacy/events", openapi_extra=_META)
async def requests_page(
    admin: _Admin,
    query: _Filter,
    limit: _Limit = 100,
    offset: _Offset = 0,
    order: Literal["time", "duration_ms", "input_tokens", "output_tokens"] = "time",
    ascending: bool = False,
) -> _Result:
    rows: Final = await query.rows(admin, audit=True)
    ordered: Final = sorted(
        rows,
        key=lambda r: r.created_at.timestamp() if order == "time" else (getattr(r.usage, order, None) or 0),
        reverse=not ascending,
    )
    return {"total": len(rows), "rows": tuple(reports.audit(r) for r in ordered[offset : offset + limit])}


@router.get("/gateway/requests/{request_id}", openapi_extra=_META)
async def request_detail(admin: _Admin, request_id: str) -> _Result:
    await admin.require("gateway.audit.read")
    rows: Final = await entries(admin.store.gateway_reader(), admin.org, request_id=request_id)
    if not rows:
        raise HTTPException(404, "unknown_request")
    return reports.audit(rows[0])


@router.get("/costs/transactions/{request_id}", openapi_extra=_META)
async def charge_detail(admin: _Admin, request_id: str) -> _Result:
    await admin.require("cost.read")
    rows: Final = await entries(admin.store.gateway_reader(), admin.org, request_id=request_id)
    if not rows or rows[0].status not in ("settled", "unpriced", "pending"):
        raise HTTPException(404, "unknown_transaction")
    return reports.charge(rows[0])


@router.get("/costs/exceptions", openapi_extra=_META)
async def outstanding(admin: _Admin, limit: _Limit = 100, offset: _Offset = 0) -> _Result:
    """List missing prices and unresolved reservations older than fifteen minutes."""
    await admin.require("cost.read")
    rows: Final = await exceptions(admin.store.gateway_reader(), admin.org, limit, offset)
    return {"rows": tuple(reports.charge(row) for row in rows)}


@router.get("/costs/transactions/{request_id}/corrections", openapi_extra=_META)
async def correction_log(admin: _Admin, request_id: Identifier) -> _Result:
    """Read the immutable before and after values of prior corrections."""
    await admin.require("cost.read")
    return {"rows": await history(admin.store.gateway_reader(), admin.org, request_id)}


@router.post("/costs/transactions/{request_id}/corrections", openapi_extra=_META)
async def correct(admin: _Admin, request_id: Identifier, body: Correction) -> Settings:
    """Record evidence and atomically update a stale, unpriced, or disputed transaction."""
    await admin.require("cost.read")
    caller: Final = await admin.require("cost.reconcile")
    async with admin.store.gateway_transaction(admin.org) as db:
        return await repair(db, admin.org, request_id, caller.litellm_user_id, body)


class Rescan(Contract):
    request_id: Identifier


@router.post("/costs/reconcile", openapi_extra=_META)
async def rescan(admin: _Admin, body: Rescan) -> _Result:
    """Recheck spend receipts by organization and logical request, including old receipts."""
    await admin.require("cost.read")
    await admin.require("cost.reconcile")
    async with admin.store.gateway_transaction(admin.org) as db:
        changed: Final = await reconcile(db, admin.org, request_id=body.request_id)
        current: Final = await entries(db, admin.org, request_id=body.request_id)
        if not current:
            raise HTTPException(404, "unknown_request")
        return {"changed": changed, "row": reports.charge(current[0])}
