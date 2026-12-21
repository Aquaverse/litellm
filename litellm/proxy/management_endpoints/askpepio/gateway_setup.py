"""Organization-specific setup permissions and model readiness."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import Field, field_validator

from .config import load_askpepio_config
from .gateway_ledger import revision
from .gateway_policy import Catalog, Contract, Privacy, Revision
from .gateway_providers import Providers
from .jwt_verifier import AskPepioAuthError
from .key_projection import RouterModelCatalogProvider, intersect_models
from .models import SETUP_SCOPES, AdminGrantRecord, OrganizationMembershipRecord
from .store import PrismaAskPepioStore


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
    from litellm.proxy import proxy_server

    return RouterModelCatalogProvider(proxy_server.llm_router)


async def candidates(store: PrismaAskPepioStore, org: str, router: RouterModelCatalogProvider) -> tuple[str, ...]:
    template_id: Final = load_askpepio_config(load_keys=False).template_key_id
    if not template_id:
        return ()
    template: Final = await store.get_verification_token_by_key_id_or_hash(identifier=template_id)
    organization: Final = await store.get_organization(organization_id=org, include_budget=False)
    if not template or template.team_id is not None or not organization:
        return ()
    deployed: Final = tuple(name for name in router.list_router_models() if "*" not in name)
    if not deployed:
        return ()
    try:
        permitted: Final = intersect_models(template.models, organization.models, catalog=router)
    except AskPepioAuthError as exc:
        if exc.error != "empty_model_intersection":
            raise
        return ()
    return tuple(name for name in permitted if name in deployed)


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
        if m.enabled and (m.model not in eligible or not directory.available(org, m))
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
