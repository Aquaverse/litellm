"""FastAPI routes for AskPepio OAuth token exchange, session revocation, and enterprise control plane."""

from __future__ import annotations

import functools
from datetime import datetime
from typing import Annotated, Final

from fastapi import APIRouter, Depends, Form, Header, HTTPException, Query, Response
from fastapi.responses import JSONResponse

from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    SessionRevokeForm,
    TokenExchangeForm,
)
from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig, load_askpepio_config
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError, AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.key_projection import RouterModelCatalogProvider
from litellm.proxy.management_endpoints.askpepio.models import (
    InstanceKeyInspectResponse,
    InstanceKeyProvisionRequest,
    InstanceKeyResponse,
    InstanceKeyStatusPatchRequest,
    InstanceKeyStatusPatchResponse,
    MemberProvisionRequest,
    MemberProvisionResponse,
    MemberStatusPatchRequest,
    MemberStatusPatchResponse,
    OperationStatusResponse,
    OrgAdminPutRequest,
    OrgAdminPutResponse,
    OrganizationPutRequest,
    OrganizationPutResponse,
    PlatformAdminPutRequest,
    PlatformAdminPutResponse,
    TeamPutRequest,
    TeamPutResponse,
    TokenExchangeResponse,
    UsageAlignment,
    UsageBucketLiteral,
    UsageGroupByLiteral,
    UsageResponse,
)
from litellm.proxy.management_endpoints.askpepio.service import AskPepioService
from litellm.proxy.management_endpoints.askpepio.store import (
    LiteLLMKeyCacheEvictor,
    PrismaAskPepioStore,
    RedisReplayStore,
)
from litellm.proxy.route_metadata import RouteCategory, route_category

router: Final = APIRouter(prefix="/management/v1/askpepio", tags=["askpepio-management"])


def _error_response(exc: AskPepioAuthError, *, oauth: bool = False) -> JSONResponse:
    if oauth:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error, "error_description": exc.description},
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error, "message": exc.description},
    )


@functools.lru_cache(maxsize=1)
def _runtime_config() -> AskPepioConfig:
    return load_askpepio_config()


def get_askpepio_auth_service() -> AskPepioAuthService:
    """Resolve the production ``AskPepioAuthService`` from proxy runtime state."""
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "service_unavailable", "message": "Database is required for AskPepio"},
        )
    config: Final = _runtime_config()
    store: Final = PrismaAskPepioStore(proxy_server.prisma_client)
    replay_store: Final = RedisReplayStore(proxy_server.redis_usage_cache)
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=replay_store)
    return AskPepioAuthService(config=config, verifier=verifier, store=store)


def get_askpepio_service() -> AskPepioService:
    """Resolve the production ``AskPepioService`` from proxy runtime state."""
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "service_unavailable", "message": "Database is required for AskPepio"},
        )
    config: Final = _runtime_config()
    store: Final = PrismaAskPepioStore(proxy_server.prisma_client)
    auth_service: Final = get_askpepio_auth_service()
    coordinator: Final = OperationCoordinator(store)
    catalog: Final = RouterModelCatalogProvider(proxy_server.llm_router)
    cache_evictor: Final = LiteLLMKeyCacheEvictor(
        user_api_key_cache=proxy_server.user_api_key_cache,
        proxy_logging_obj=proxy_server.proxy_logging_obj,
    )
    return AskPepioService(
        config=config,
        store=store,
        auth_service=auth_service,
        coordinator=coordinator,
        catalog=catalog,
        cache_evictor=cache_evictor,
        expected_master_key=proxy_server.master_key,
    )


@router.post(
    "/token",
    response_model=TokenExchangeResponse,
    openapi_extra=route_category(RouteCategory.AUTH),
)
async def exchange_token(
    grant_type: Annotated[str, Form()],
    client_id: Annotated[str, Form()],
    client_assertion_type: Annotated[str, Form()],
    client_assertion: Annotated[str, Form()],
    scope: Annotated[str, Form()],
    auth_service: Annotated[AskPepioAuthService, Depends(get_askpepio_auth_service)],
    subject_token_type: Annotated[str | None, Form()] = None,
    subject_token: Annotated[str | None, Form()] = None,
    audience: Annotated[str | None, Form()] = None,
) -> TokenExchangeResponse | JSONResponse:
    """Exchange RS256 client/subject assertions for a short-lived opaque AskPepio management token."""
    try:
        form: Final = TokenExchangeForm(
            grant_type=grant_type,
            client_id=client_id,
            client_assertion_type=client_assertion_type,
            client_assertion=client_assertion,
            subject_token_type=subject_token_type,
            subject_token=subject_token,
            audience=audience,
            scope=scope,
        )
        return await auth_service.exchange_token(form)
    except AskPepioAuthError as exc:
        return _error_response(exc, oauth=True)


@router.post(
    "/sessions/revoke",
    status_code=204,
    response_class=Response,
    responses={204: {"description": "Management session revoked"}},
    openapi_extra=route_category(RouteCategory.AUTH),
)
async def revoke_session(
    client_id: Annotated[str, Form()],
    client_assertion_type: Annotated[str, Form()],
    client_assertion: Annotated[str, Form()],
    auth_service: Annotated[AskPepioAuthService, Depends(get_askpepio_auth_service)],
) -> Response:
    """Idempotently revoke all AskPepio management sessions matching an ``ap-revoke+jwt`` assertion."""
    try:
        form: Final = SessionRevokeForm(
            client_id=client_id,
            client_assertion_type=client_assertion_type,
            client_assertion=client_assertion,
        )
        await auth_service.revoke_session(form)
        return Response(status_code=204)
    except AskPepioAuthError as exc:
        return _error_response(exc, oauth=True)


@router.get(
    "/operations/{operation_id}",
    response_model=OperationStatusResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def get_operation_status(
    operation_id: str,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
) -> OperationStatusResponse | JSONResponse:
    """Retrieve the idempotent operation status scoped to the authenticated caller."""
    try:
        return await service.get_operation_status(
            authorization_header=authorization,
            operation_id=operation_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/platform-admins/{admin_id}",
    response_model=PlatformAdminPutResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_platform_admin(
    admin_id: str,
    body: PlatformAdminPutRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> PlatformAdminPutResponse | JSONResponse:
    """Create or update an AskPepio platform admin grant using ``LITELLM_MASTER_KEY``."""
    try:
        return await service.put_platform_admin(
            authorization_header=authorization,
            admin_id=admin_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/organizations/{org_id}",
    response_model=OrganizationPutResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_organization(
    org_id: str,
    body: OrganizationPutRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> OrganizationPutResponse | JSONResponse:
    """Create or update an AskPepio organization and its attached budget."""
    try:
        return await service.put_organization(
            authorization_header=authorization,
            org_id=org_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/organizations/{org_id}/teams/{team_id}",
    response_model=TeamPutResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_team(
    org_id: str,
    team_id: str,
    body: TeamPutRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> TeamPutResponse | JSONResponse:
    """Create or update a team scoped to ``org_id``."""
    try:
        return await service.put_team(
            authorization_header=authorization,
            org_id=org_id,
            team_id=team_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/organizations/{org_id}/admins/{admin_id}",
    response_model=OrgAdminPutResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_org_admin(
    org_id: str,
    admin_id: str,
    body: OrgAdminPutRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> OrgAdminPutResponse | JSONResponse:
    """Assign or revoke an organization administrator non-destructively."""
    try:
        return await service.put_org_admin(
            authorization_header=authorization,
            org_id=org_id,
            admin_id=admin_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/organizations/{org_id}/members/{member_id}",
    response_model=MemberProvisionResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_member(
    org_id: str,
    member_id: str,
    body: MemberProvisionRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> MemberProvisionResponse | JSONResponse:
    """Idempotently provision an isolated organization member."""
    try:
        return await service.put_member(
            authorization_header=authorization,
            org_id=org_id,
            member_id=member_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.put(
    "/organizations/{org_id}/members/{member_id}/instances/{instance_id}/key",
    response_model=InstanceKeyResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def put_instance_key(
    org_id: str,
    member_id: str,
    instance_id: str,
    body: InstanceKeyProvisionRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> InstanceKeyResponse | JSONResponse:
    """Provision or rotate a per-instance Virtual Key using safe ``open-sol`` template projection."""
    try:
        return await service.put_instance_key(
            authorization_header=authorization,
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.get(
    "/organizations/{org_id}/members/{member_id}/instances/{instance_id}/key",
    response_model=InstanceKeyInspectResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def get_instance_key(
    org_id: str,
    member_id: str,
    instance_id: str,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
) -> InstanceKeyInspectResponse | JSONResponse:
    """Inspect current instance key binding and effective model configuration without returning secrets."""
    try:
        return await service.get_instance_key(
            authorization_header=authorization,
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.patch(
    "/organizations/{org_id}/members/{member_id}/instances/{instance_id}/key/status",
    response_model=InstanceKeyStatusPatchResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def patch_instance_key_status(
    org_id: str,
    member_id: str,
    instance_id: str,
    body: InstanceKeyStatusPatchRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> InstanceKeyStatusPatchResponse | JSONResponse:
    """Pause (user logout), resume, or permanently revoke an instance Virtual Key."""
    try:
        return await service.patch_instance_key_status(
            authorization_header=authorization,
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.patch(
    "/organizations/{org_id}/members/{member_id}/status",
    response_model=MemberStatusPatchResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def patch_member_status(
    org_id: str,
    member_id: str,
    body: MemberStatusPatchRequest,
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    authorization: Annotated[str | None, Header()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
) -> MemberStatusPatchResponse | JSONResponse:
    """Suspend all member keys in ``org_id`` or selectively unblock member-suspended keys."""
    try:
        return await service.patch_member_status(
            authorization_header=authorization,
            org_id=org_id,
            member_id=member_id,
            body=body,
            idempotency_key=idempotency_key,
            x_request_id=x_request_id,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)


@router.get(
    "/organizations/{org_id}/usage",
    response_model=UsageResponse,
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
)
async def get_usage(
    org_id: str,
    from_at: Annotated[datetime, Query(alias="from")],
    to_at: Annotated[datetime, Query(alias="to")],
    service: Annotated[AskPepioService, Depends(get_askpepio_service)],
    alignment: Annotated[UsageAlignment, Query()] = "utc",
    as_of: Annotated[datetime | None, Query()] = None,
    member_id: Annotated[str | None, Query(min_length=1, max_length=255)] = None,
    instance_id: Annotated[str | None, Query(min_length=1, max_length=255)] = None,
    bucket: Annotated[UsageBucketLiteral, Query()] = "24h",
    group_by: Annotated[UsageGroupByLiteral, Query()] = "instance",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    cursor: Annotated[str | None, Query()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> UsageResponse | JSONResponse:
    """Aggregate deduplicated organization usage attributed to members and device instances.

    Pass the returned as_of timestamp to related queries to exclude later arrivals.
    Reuse next_cursor with the same organization, time range, bucket and grouping.
    If the report totals change during pagination, discard earlier pages and restart
    without a cursor after a 409 usage_snapshot_changed response.
    """
    try:
        return await service.get_usage(
            authorization_header=authorization,
            org_id=org_id,
            start_at=from_at,
            end_at=to_at,
            alignment=alignment,
            snapshot_at=as_of,
            member_id=member_id,
            instance_id=instance_id,
            bucket=bucket,
            group_by=group_by,
            limit=limit,
            cursor=cursor,
        )
    except AskPepioAuthError as exc:
        return _error_response(exc)
