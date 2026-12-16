"""Runtime admission and pre-call hooks bridging workspace governance with enterprise IAM."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.proxy.auth.enterprise_iam.manager import (
    EnterpriseIamManager,
    get_enterprise_iam_manager,
)
from litellm.proxy.workspace_governance.manager import read_auth_metadata_entry
from litellm.proxy.workspace_governance.models import GovernanceKeyRecord

if TYPE_CHECKING:
    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth


def _read_mapping_str(mapping: object, key: str) -> str | None:
    if isinstance(mapping, Mapping):
        val: Final[object] = mapping.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # untyped metadata boundary
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _read_mapping_float(mapping: object, key: str) -> float | None:
    if isinstance(mapping, Mapping):
        val: Final[object] = mapping.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # untyped metadata boundary
        if not isinstance(val, bool) and isinstance(val, (int, float)):
            return float(val)
    return None


def _extract_source_ip(
    *,
    request: Request | None,
    valid_token: UserAPIKeyAuth,
    data: Mapping[str, object] | None = None,
) -> str | None:
    if request is not None:
        forwarded: Final[str | None] = request.headers.get("x-forwarded-for")
        if forwarded:
            first_hop: Final[str] = forwarded.split(",", 1)[0].strip()
            if first_hop:
                return first_hop
        if request.client is not None and request.client.host:
            return request.client.host
    if data is not None:
        meta_ip: Final[str | None] = _read_mapping_str(data.get("metadata"), "source_ip")
        if meta_ip:
            return meta_ip
    token_ip: Final[object] = read_auth_metadata_entry(valid_token, "source_ip")
    if isinstance(token_ip, str) and token_ip.strip():
        return token_ip.strip()
    return None


def _extract_origin(
    *,
    request: Request | None,
    valid_token: UserAPIKeyAuth,
    data: Mapping[str, object] | None = None,
) -> str | None:
    if request is not None:
        origin_header: Final[str | None] = request.headers.get("origin")
        if origin_header and origin_header.strip():
            return origin_header.strip()
    if data is not None:
        meta_origin: Final[str | None] = _read_mapping_str(data.get("metadata"), "origin")
        if meta_origin:
            return meta_origin
    token_origin: Final[object] = read_auth_metadata_entry(valid_token, "origin")
    if isinstance(token_origin, str) and token_origin.strip():
        return token_origin.strip()
    return None


def _extract_application_id(
    *,
    request: Request | None,
    valid_token: UserAPIKeyAuth,
    data: Mapping[str, object] | None = None,
) -> str | None:
    if request is not None:
        app_header: Final[str | None] = request.headers.get("x-application-id")
        if app_header and app_header.strip():
            return app_header.strip()
    if data is not None:
        meta_app: Final[str | None] = _read_mapping_str(data.get("metadata"), "application_id")
        if meta_app:
            return meta_app
    token_app: Final[object] = read_auth_metadata_entry(valid_token, "application_id")
    if isinstance(token_app, str) and token_app.strip():
        return token_app.strip()
    return None


def _extract_now_epoch(
    *,
    valid_token: UserAPIKeyAuth,
    data: Mapping[str, object] | None = None,
) -> float | None:
    if data is not None:
        meta_now: Final[float | None] = _read_mapping_float(data.get("metadata"), "iam_now_epoch")
        if meta_now is not None:
            return meta_now
    token_now: Final[object] = read_auth_metadata_entry(valid_token, "iam_now_epoch")
    if not isinstance(token_now, bool) and isinstance(token_now, (int, float)):
        return float(token_now)
    return None


def enforce_enterprise_iam_route_admission(
    *,
    route: str,
    valid_token: UserAPIKeyAuth,
    key_record: GovernanceKeyRecord | None,
    request: Request | None = None,
    method: str | None = None,
    manager: EnterpriseIamManager | None = None,
) -> None:
    """Enforce federated scopes, SCIM live status, and security settings at route entry."""
    if key_record is None:
        return
    iam_manager: Final[EnterpriseIamManager] = manager or get_enterprise_iam_manager()
    effective_method: Final[str] = method if method is not None else (request.method if request is not None else "POST")
    actor_subject: Final[str] = str(valid_token.user_id or key_record.subject_id)
    iam_manager.enforce_runtime_admission(
        route=route,
        method=effective_method,
        governance_key=key_record,
        actor_subject_id=actor_subject,
        application_id=_extract_application_id(request=request, valid_token=valid_token),
        source_ip=_extract_source_ip(request=request, valid_token=valid_token),
        origin=_extract_origin(request=request, valid_token=valid_token),
        now_epoch=_extract_now_epoch(valid_token=valid_token),
    )


def enforce_enterprise_iam_pre_call(
    *,
    route: str,
    data: Mapping[str, object],
    valid_token: UserAPIKeyAuth,
    key_record: GovernanceKeyRecord | None,
    manager: EnterpriseIamManager | None = None,
) -> None:
    """Enforce federated scopes, SCIM live status, and security settings before model invocation."""
    if key_record is None:
        return
    iam_manager: Final[EnterpriseIamManager] = manager or get_enterprise_iam_manager()
    actor_subject: Final[str] = str(valid_token.user_id or key_record.subject_id)
    iam_manager.enforce_runtime_admission(
        route=route,
        method="POST",
        governance_key=key_record,
        actor_subject_id=actor_subject,
        application_id=_extract_application_id(request=None, valid_token=valid_token, data=data),
        source_ip=_extract_source_ip(request=None, valid_token=valid_token, data=data),
        origin=_extract_origin(request=None, valid_token=valid_token, data=data),
        now_epoch=_extract_now_epoch(valid_token=valid_token, data=data),
    )
