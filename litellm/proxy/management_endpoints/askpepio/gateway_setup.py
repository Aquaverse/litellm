"""Organization-specific setup permissions and model readiness."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import Field, field_validator

from .gateway_ledger import revision
from .gateway_policy import Catalog, Contract, Privacy, Revision
from .gateway_providers import Providers, live_router
from .key_projection import RouterModelCatalogProvider, device_models, gateway_models, permitted_models
from .models import SETUP_SCOPES, AdminGrantRecord, OrganizationMembershipRecord
from .store import GatewayDB, PrismaAskPepioStore


class SetupPermissions(Contract):
    scopes: tuple[str, ...] = Field(max_length=len(SETUP_SCOPES))

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, scopes: tuple[str, ...]) -> tuple[str, ...]:
        if not SETUP_SCOPES.issuperset(scopes) or len(set(scopes)) != len(scopes):
            raise ValueError("Invalid setup permissions")
        return tuple(sorted(scopes))


class ExtendedPermissions(SetupPermissions):
    extended: Literal[True] = True


class SetupEdit(Revision):
    extended: bool = False
    assignment: str = Field(pattern=r"^[0-9a-f]{64}$")
    permissions: SetupPermissions


async def membership_for(
    store: PrismaAskPepioStore, org: str, issuer: str, subject: str
) -> tuple[AdminGrantRecord, OrganizationMembershipRecord]:
    grant: Final = await store.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
    if not grant or grant.status != "active":
        raise HTTPException(404, "admin_unavailable")
    member: Final = await store.get_organization_membership(user_id=grant.litellm_user_id, organization_id=org)
    if not member or member.user_role != "org_admin":
        raise HTTPException(404, "membership_required")
    return grant, member


def router_catalog() -> RouterModelCatalogProvider:
    return RouterModelCatalogProvider(live_router())


async def candidates(store: PrismaAskPepioStore, org: str, router: RouterModelCatalogProvider) -> tuple[str, ...]:
    organization: Final = await store.get_organization(organization_id=org, include_budget=False)
    return permitted_models(gateway_models(router), organization.models) if organization else ()


class DeviceAccess(Contract):
    token: str
    member_id: str
    organization_models: tuple[str, ...]
    team_models: tuple[str, ...]
    member_models: tuple[str, ...]


async def refresh_device_models(db: GatewayDB, org: str, catalog: Catalog) -> tuple[str, ...]:
    rows: Final = await db.query_raw(
        """SELECT k.token, b.member_id, COALESCE(o.models, '{}') AS organization_models,
                  COALESCE(t.models, '{}') AS team_models, COALESCE(u.models, '{}') AS member_models
           FROM "AskPepio_InstanceKeyBinding" b
           JOIN "LiteLLM_VerificationToken" k ON k.token=b.key_id AND k.organization_id=b.org_id
               AND k.user_id=b.member_id AND k.team_id IS NOT DISTINCT FROM b.team_id
           JOIN "LiteLLM_OrganizationTable" o ON o.organization_id=b.org_id
           JOIN "LiteLLM_UserTable" u ON u.user_id=b.member_id AND u.organization_id=b.org_id
           LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id=b.team_id AND t.organization_id=b.org_id
           WHERE b.org_id=$1 AND b.is_current AND b.status IN ('active', 'paused')
               AND (b.team_id IS NULL OR t.team_id IS NOT NULL)
           FOR UPDATE OF k""",
        org,
    )
    if not rows:
        return ()
    updates: Final = tuple(
        {
            "token": row.token,
            "models": device_models(
                catalog, row.member_id, row.organization_models, row.team_models, row.member_models
            ),
        }
        for row in map(DeviceAccess.model_validate, rows)
    )
    changed: Final = await db.query_raw(
        """UPDATE "LiteLLM_VerificationToken" k SET models=v.models
           FROM jsonb_to_recordset($2::jsonb) AS v(token text, models text[])
           WHERE k.organization_id=$1 AND k.token=v.token AND k.models IS DISTINCT FROM v.models
           RETURNING k.token""",
        org,
        json.dumps(updates),
    )
    return tuple(str(row["token"]) for row in changed)


async def readiness(store: PrismaAskPepioStore, org: str, scopes: frozenset[str] = frozenset()) -> Mapping[str, object]:
    db: Final = store.gateway_reader()
    models: Final = await revision(db, org, "models")
    privacy: Final = await revision(db, org, "privacy")
    providers: Final = await revision(db, org, "providers")
    budgets: Final = await revision(db, org, "budgets") if "budget.read" in scopes else None
    catalog: Final = Catalog.model_validate(models.payload) if models.version else None
    policy: Final = Privacy.model_validate(privacy.payload) if privacy.version else None
    directory: Final = Providers.model_validate(providers.payload)
    eligible: Final = await candidates(store, org, router_catalog()) if catalog else ()
    unavailable: Final = tuple(
        m.model
        for m in (catalog.models if catalog else ())
        if m.enabled and (m.model not in eligible or not directory.available(m))
    )
    return {
        "enabled": True,
        "models_version": models.version,
        "privacy_version": privacy.version,
        "providers_version": providers.version,
        "budgets_version": budgets.version if budgets else None,
        "default": catalog.default if catalog and "gateway.models.read" in scopes else None,
        "scope": policy.scope if policy and "gateway.privacy.read" in scopes else None,
        "unavailable": unavailable if "gateway.models.read" in scopes else (),
        "unavailable_count": len(unavailable),
        "configured": bool(catalog and policy and not unavailable),
    }
