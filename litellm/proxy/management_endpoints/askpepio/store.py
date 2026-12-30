"""Storage protocols, Prisma-backed repository store, Redis replay guard, and cache eviction helpers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from pydantic import BaseModel, TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import (
    _swallowed_redis_failures,  # pyright: ignore[reportPrivateUsage]  # detect swallowed Redis errors to fail closed
)
from litellm.proxy.auth.auth_checks import (
    delete_cache_key_object,
    delete_cache_key_objects,
    evict_budget_windows_absent_marker,
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.proxy.db.rollup_lock_timeout import lock_timeout_sql
from litellm.proxy.management_endpoints.askpepio.models import (
    AdminGrantRecord,
    AdminGrantStatus,
    BudgetRecord,
    InstanceKeyBindingCreateInput,
    InstanceKeyBindingRecord,
    InstanceKeyBindingUpdateInput,
    MemberQuotaSyncInput,
    MgmtSessionCreate,
    MgmtSessionRecord,
    ModelMaxBudgetValue,
    OperationRecord,
    OrganizationCreateInput,
    OrganizationMembershipRecord,
    OrganizationRecord,
    OrganizationUpdateInput,
    TeamMembershipRecord,
    TeamRecord,
    TeamUpsertInput,
    UsageRow,
    UsageStoreQuery,
    UsageStoreResult,
    UserRecord,
    UserUpsertInput,
    VerificationTokenCreateInput,
    VerificationTokenRecord,
    VerificationTokenUpdateInput,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.base_repository import (
    DbRecord,
    SupportsDict,
    SupportsModelDump,
    is_unique_violation,
    record_to_dict,
)
from litellm.repositories.prisma_protocols import TableActions
from litellm.types.integrations.slack_alerting import Litellm_EntityType

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging


_OBJECT_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_OBJECT_SEQUENCE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_MODEL_MAX_BUDGET_ADAPTER: Final[TypeAdapter[Mapping[str, ModelMaxBudgetValue]]] = TypeAdapter(
    Mapping[str, ModelMaxBudgetValue]
)
_STR_INT_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, int]]] = TypeAdapter(Mapping[str, int])
_BUDGET_LIMITS_ADAPTER: Final[TypeAdapter[tuple[Mapping[str, object], ...] | None]] = TypeAdapter(
    tuple[Mapping[str, object], ...] | None
)
_INT_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(int)
_OPT_STR_ADAPTER: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_OPT_DATETIME_ADAPTER: Final[TypeAdapter[datetime | None]] = TypeAdapter(datetime | None)
_BOOL_ADAPTER: Final[TypeAdapter[bool]] = TypeAdapter(bool)


class AskPepioStoreError(RuntimeError):
    """Base error raised by AskPepio persistence and replay-guard operations."""


class AskPepioConflictError(AskPepioStoreError):
    """Raised when a persistence operation violates a uniqueness or ownership constraint."""


class AskPepioNotFoundError(AskPepioStoreError):
    """Raised when a required AskPepio entity does not exist."""


class ReplayStoreUnavailableError(AskPepioStoreError):
    """Raised when the atomic ``jti`` replay store is unavailable (fail closed)."""


class _SupportsAsyncSetCache(Protocol):
    async def async_set_cache(
        self,
        key: str | None,
        value: object,
        *,
        nx: bool = False,
        ttl: int | None = None,
    ) -> object: ...


class ReplayStore(Protocol):
    """Atomic one-time ``jti`` claim guard for RS256 assertions."""

    async def claim_jti(self, cache_key: str, ttl_seconds: int) -> bool:
        """Atomically claim ``cache_key`` for ``ttl_seconds``; return ``False`` on replay."""
        ...


def build_jti_cache_key(*, client_id: str, typ: str, jti: str) -> str:
    """Build the deterministic Redis key for one-time ``jti`` replay protection."""
    digest: Final = hashlib.sha256(jti.encode("utf-8")).hexdigest()
    return f"askpepio:jti:{client_id}:{typ}:{digest}"


class RedisReplayStore:
    """Production ``ReplayStore`` backed by LiteLLM's ``RedisCache.async_set_cache(..., nx=True, ttl=...)``."""

    def __init__(self, redis_cache: _SupportsAsyncSetCache | None) -> None:
        self._redis_cache: Final = redis_cache

    async def claim_jti(self, cache_key: str, ttl_seconds: int) -> bool:
        """Claim a ``jti`` in Redis with ``SET ... NX EX``; fail closed on Redis errors or missing client."""
        if self._redis_cache is None:
            raise ReplayStoreUnavailableError("Redis replay store is not configured")
        before_failures: Final = _swallowed_redis_failures.get()
        try:
            result: Final = await self._redis_cache.async_set_cache(
                cache_key,
                "1",
                nx=True,
                ttl=ttl_seconds,
            )
        except Exception as exc:
            raise ReplayStoreUnavailableError(f"Redis replay guard failed: {exc}") from exc
        if _swallowed_redis_failures.get() != before_failures:
            raise ReplayStoreUnavailableError("Redis replay guard failed during async_set_cache")
        return bool(result)


class KeyCacheEvictor(Protocol):
    """Cache invalidation hook invoked after virtual key block, unblock, or member quota updates."""

    async def evict_key(self, hashed_token: str) -> None: ...

    async def evict_keys(self, hashed_tokens: Sequence[str]) -> None: ...

    async def evict_member_quota(self, *, user_id: str, team_id: str | None = None) -> None: ...


class LiteLLMKeyCacheEvictor:
    """Production cache evictor delegating to ``delete_cache_key_object`` / ``delete_cache_key_objects``."""

    def __init__(
        self,
        *,
        user_api_key_cache: UserApiKeyCache,
        proxy_logging_obj: ProxyLogging | None,
    ) -> None:
        self._user_api_key_cache: Final = user_api_key_cache
        self._proxy_logging_obj: Final = proxy_logging_obj

    async def evict_key(self, hashed_token: str) -> None:
        """Evict a single hashed virtual key from local cache, Redis, and peer workers."""
        await delete_cache_key_object(
            hashed_token=hashed_token,
            user_api_key_cache=self._user_api_key_cache,
            proxy_logging_obj=self._proxy_logging_obj,
        )

    async def evict_keys(self, hashed_tokens: Sequence[str]) -> None:
        """Evict a batch of hashed virtual keys from local cache, Redis, and peer workers."""
        if not hashed_tokens:
            return
        await delete_cache_key_objects(
            hashed_tokens=tuple(hashed_tokens),
            user_api_key_cache=self._user_api_key_cache,
            proxy_logging_obj=self._proxy_logging_obj,
        )

    async def evict_member_quota(self, *, user_id: str, team_id: str | None = None) -> None:
        """Evict cached user and optional team-membership quota entries across workers."""
        keys: Final[tuple[str, ...]] = (
            AuthObject.user(user_id).key,
            *(
                (
                    AuthObject.team_membership(team_id=team_id, user_id=user_id).key,
                    AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key,
                )
                if team_id is not None
                else ()
            ),
        )
        if self._proxy_logging_obj is not None:
            for cache_key in keys:
                try:
                    await self._proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache(key=cache_key)
                except Exception as exc:  # noqa: BLE001  # best-effort invalidation: DB write already committed
                    verbose_proxy_logger.warning("Failed to evict member quota cache key %s: %s", cache_key, exc)
        await evict_and_broadcast(cache_keys=keys, user_api_key_cache=self._user_api_key_cache)
        await evict_budget_windows_absent_marker(entity_type=Litellm_EntityType.USER, entity_id=user_id)


class AskPepioStore(Protocol):
    """Persistence contract consumed by AskPepio auth and control-plane services."""

    async def get_admin_grant_by_issuer_subject(self, *, issuer: str, subject: str) -> AdminGrantRecord | None: ...

    async def get_admin_grant_by_user_id(self, *, litellm_user_id: str) -> AdminGrantRecord | None: ...

    async def upsert_platform_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str],
        status: AdminGrantStatus,
    ) -> AdminGrantRecord: ...

    async def ensure_org_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str] | None = None,
    ) -> AdminGrantRecord: ...

    async def create_mgmt_session(self, session: MgmtSessionCreate) -> MgmtSessionRecord: ...

    async def get_mgmt_session_by_token_hash(self, *, token_hash: str) -> MgmtSessionRecord | None: ...

    async def is_sid_revoked(self, *, issuer: str, subject: str, sid: str) -> bool: ...

    async def revoke_sid(
        self,
        *,
        issuer: str,
        subject: str,
        sid: str,
        litellm_user_id: str,
        client_id: str,
        now: datetime,
        marker_expires_at: datetime,
    ) -> int: ...

    async def revoke_sessions_for_user(self, *, litellm_user_id: str, now: datetime) -> int: ...

    async def revoke_sessions_for_user_org(self, *, litellm_user_id: str, org_id: str, now: datetime) -> int: ...

    async def get_operation(
        self, *, caller: str, org_id: str, action: str, operation_id: str
    ) -> OperationRecord | None: ...

    async def find_operation_by_id_for_caller(
        self, *, operation_id: str, caller: str, org_id: str | None = None
    ) -> OperationRecord | None: ...

    async def create_pending_operation(
        self,
        *,
        caller: str,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> tuple[OperationRecord, bool]: ...

    async def complete_operation(
        self,
        *,
        operation_pk: str,
        status: Literal["succeeded", "failed"],
        http_status: int,
        response_summary: Mapping[str, object] | None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> OperationRecord: ...

    async def get_organization(
        self, *, organization_id: str, include_budget: bool = True
    ) -> OrganizationRecord | None: ...

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None: ...

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord: ...

    async def update_organization_with_budget(self, data: OrganizationUpdateInput) -> OrganizationRecord: ...

    async def get_team(self, *, team_id: str) -> TeamRecord | None: ...

    async def upsert_team(self, data: TeamUpsertInput) -> TeamRecord: ...

    async def get_user(self, *, user_id: str) -> UserRecord | None: ...

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord: ...

    async def get_organization_membership(
        self, *, user_id: str, organization_id: str
    ) -> OrganizationMembershipRecord | None: ...

    async def upsert_organization_membership(
        self, *, user_id: str, organization_id: str, user_role: str
    ) -> OrganizationMembershipRecord: ...

    async def delete_organization_membership(self, *, user_id: str, organization_id: str) -> bool: ...

    async def upsert_team_membership(self, *, user_id: str, team_id: str) -> TeamMembershipRecord: ...

    async def get_verification_token_by_hash(self, *, token: str) -> VerificationTokenRecord | None: ...

    async def get_verification_token_by_key_id_or_hash(self, *, identifier: str) -> VerificationTokenRecord | None: ...

    async def find_instance_tokens(
        self, *, organization_id: str, user_id: str, instance_id: str
    ) -> tuple[VerificationTokenRecord, ...]: ...

    async def find_user_org_tokens(
        self, *, organization_id: str, user_id: str
    ) -> tuple[VerificationTokenRecord, ...]: ...

    async def create_verification_token(self, data: VerificationTokenCreateInput) -> VerificationTokenRecord: ...

    async def update_verification_token(
        self, *, token: str, data: VerificationTokenUpdateInput
    ) -> VerificationTokenRecord: ...

    async def soft_block_tokens(
        self,
        *,
        tokens: Sequence[str],
        metadata_updates_by_token: Mapping[str, Mapping[str, object]],
        updated_by: str,
    ) -> int: ...

    async def get_instance_binding_by_key_id(self, *, key_id: str) -> InstanceKeyBindingRecord | None: ...

    async def get_current_instance_binding(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> InstanceKeyBindingRecord | None: ...

    async def list_instance_bindings(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> tuple[InstanceKeyBindingRecord, ...]: ...

    async def create_instance_binding(self, data: InstanceKeyBindingCreateInput) -> InstanceKeyBindingRecord: ...

    async def update_instance_binding(
        self, *, binding_id: str, data: InstanceKeyBindingUpdateInput
    ) -> InstanceKeyBindingRecord: ...

    def gateway_reader(self) -> GatewayDB: ...

    def member_key_transaction(self, user_id: str) -> AbstractAsyncContextManager[AskPepioStore]: ...

    async def sync_member_shared_quota(self, data: MemberQuotaSyncInput) -> UserRecord: ...

    async def query_organization_usage(self, query: UsageStoreQuery) -> UsageStoreResult: ...


class GatewayDB(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class _AskPepioDb(Protocol):
    def tx(self) -> AbstractAsyncContextManager[_AskPepioDb]: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...

    @property
    def askpepio_admingrant(self) -> TableActions[prisma_models.AskPepio_AdminGrant]: ...

    @property
    def askpepio_mgmtsession(self) -> TableActions[prisma_models.AskPepio_MgmtSession]: ...

    @property
    def askpepio_instancekeybinding(self) -> TableActions[prisma_models.AskPepio_InstanceKeyBinding]: ...

    @property
    def askpepio_operation(self) -> TableActions[prisma_models.AskPepio_Operation]: ...

    @property
    def litellm_organizationtable(self) -> TableActions[prisma_models.LiteLLM_OrganizationTable]: ...

    @property
    def litellm_budgettable(self) -> TableActions[prisma_models.LiteLLM_BudgetTable]: ...

    @property
    def litellm_teamtable(self) -> TableActions[prisma_models.LiteLLM_TeamTable]: ...

    @property
    def litellm_usertable(self) -> TableActions[prisma_models.LiteLLM_UserTable]: ...

    @property
    def litellm_organizationmembership(self) -> TableActions[prisma_models.LiteLLM_OrganizationMembership]: ...

    @property
    def litellm_teammembership(self) -> TableActions[prisma_models.LiteLLM_TeamMembership]: ...

    @property
    def litellm_verificationtoken(self) -> TableActions[prisma_models.LiteLLM_VerificationToken]: ...

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class _PrismaClientLike(Protocol):
    @property
    def db(self) -> _AskPepioDb: ...


@dataclass(frozen=True, slots=True)
class _TransactionClient:
    db: _AskPepioDb


def _decode_mapping(value: object) -> Mapping[str, object]:
    if value is None:
        return MappingProxyType({})
    if isinstance(value, str):
        return MappingProxyType(dict(_OBJECT_MAPPING_ADAPTER.validate_json(value)))
    return MappingProxyType(dict(_OBJECT_MAPPING_ADAPTER.validate_python(value)))


def _decode_optional_mapping(value: object) -> Mapping[str, object] | None:
    if value is None:
        return None
    return _decode_mapping(value)


def _decode_model_max_budget(value: object) -> Mapping[str, ModelMaxBudgetValue]:
    if value is None:
        return MappingProxyType({})
    if isinstance(value, str):
        return MappingProxyType(dict(_MODEL_MAX_BUDGET_ADAPTER.validate_json(value)))
    return MappingProxyType(dict(_MODEL_MAX_BUDGET_ADAPTER.validate_python(value)))


def _decode_optional_int_mapping(value: object) -> Mapping[str, int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return MappingProxyType(dict(_STR_INT_MAPPING_ADAPTER.validate_json(value)))
    return MappingProxyType(dict(_STR_INT_MAPPING_ADAPTER.validate_python(value)))


def _decode_budget_limits(value: object) -> tuple[Mapping[str, object], ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return _BUDGET_LIMITS_ADAPTER.validate_json(value)
    return _BUDGET_LIMITS_ADAPTER.validate_python(value)


def _json_safe(value: object) -> object:
    if isinstance(value, BaseModel):
        return _json_safe(value.model_dump(mode="json", exclude_none=True))
    if isinstance(value, Mapping):
        mapped: Final = _OBJECT_MAPPING_ADAPTER.validate_python(value)
        return {k: _json_safe(v) for k, v in mapped.items()}
    if isinstance(value, (tuple, list)):
        items: Final = _OBJECT_SEQUENCE_ADAPTER.validate_python(value)
        return [_json_safe(item) for item in items]
    return value


def _encode_json(value: Mapping[str, object] | Sequence[object] | None) -> str:
    return json.dumps(_json_safe(value))


def _revocation_marker_hash(*, issuer: str, subject: str, sid: str) -> str:
    payload: Final = f"askpepio-revoked:{issuer}:{subject}:{sid}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _to_admin_grant(record: DbRecord) -> AdminGrantRecord:
    raw: Final = record_to_dict(record)
    return AdminGrantRecord.model_validate(raw)


def _to_mgmt_session(record: DbRecord) -> MgmtSessionRecord:
    raw: Final = record_to_dict(record)
    return MgmtSessionRecord.model_validate(raw)


def _to_instance_key_binding(record: DbRecord) -> InstanceKeyBindingRecord:
    raw: Final = record_to_dict(record)
    return InstanceKeyBindingRecord.model_validate(raw)


def _to_operation(record: DbRecord) -> OperationRecord:
    raw: Final = record_to_dict(record)
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "response_summary": _decode_optional_mapping(raw.get("response_summary")),
    }
    return OperationRecord.model_validate(normalized)


def _to_budget(record: DbRecord) -> BudgetRecord:
    raw: Final = record_to_dict(record)
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "model_max_budget": (
            _decode_model_max_budget(raw.get("model_max_budget")) if raw.get("model_max_budget") is not None else None
        ),
        "model_tpm_limit": _decode_optional_int_mapping(raw.get("model_tpm_limit")),
        "model_rpm_limit": _decode_optional_int_mapping(raw.get("model_rpm_limit")),
        "budget_limits": _decode_budget_limits(raw.get("budget_limits")),
    }
    return BudgetRecord.model_validate(normalized)


def _as_db_record(value: object) -> DbRecord | None:
    if isinstance(value, (Mapping, SupportsModelDump, SupportsDict)):
        return value
    return None


def _to_organization(record: DbRecord) -> OrganizationRecord:
    raw: Final = record_to_dict(record)
    budget_raw: Final = _as_db_record(raw.get("litellm_budget_table"))
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "metadata": _decode_mapping(raw.get("metadata")),
        "litellm_budget_table": None if budget_raw is None else _to_budget(budget_raw),
    }
    return OrganizationRecord.model_validate(normalized)


def _to_team(record: DbRecord) -> TeamRecord:
    raw: Final = record_to_dict(record)
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "metadata": _decode_mapping(raw.get("metadata")),
        "model_max_budget": _decode_model_max_budget(raw.get("model_max_budget")),
        "budget_limits": _decode_budget_limits(raw.get("budget_limits")),
    }
    return TeamRecord.model_validate(normalized)


def _to_user(record: DbRecord) -> UserRecord:
    raw: Final = record_to_dict(record)
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "metadata": _decode_mapping(raw.get("metadata")),
        "model_max_budget": _decode_model_max_budget(raw.get("model_max_budget")),
        "budget_limits": _decode_budget_limits(raw.get("budget_limits")),
    }
    return UserRecord.model_validate(normalized)


def _to_verification_token(record: DbRecord) -> VerificationTokenRecord:
    raw: Final = record_to_dict(record)
    normalized: Final[Mapping[str, object]] = {
        **raw,
        "metadata": _decode_mapping(raw.get("metadata")),
        "model_max_budget": _decode_model_max_budget(raw.get("model_max_budget")),
        "budget_limits": _decode_budget_limits(raw.get("budget_limits")),
    }
    return VerificationTokenRecord.model_validate(normalized)


class PrismaAskPepioStore:
    """Prisma-backed ``AskPepioStore`` implementation."""

    def __init__(self, prisma_client: _PrismaClientLike) -> None:
        self._prisma_client: Final = prisma_client

    @property
    def _reader_db(self) -> _AskPepioDb:
        return self._prisma_client.db

    @property
    def _writer_db(self) -> _AskPepioDb:
        writer: Final = getattr(self._prisma_client, "writer_db", None)
        return self._prisma_client.db if writer is None else writer

    @asynccontextmanager
    async def gateway_transaction(
        self, org_id: str, *, lock_timeout_ms: int | None = None
    ) -> AsyncGenerator[GatewayDB]:
        async with self._writer_db.tx() as tx:
            if lock_timeout_ms is not None:
                await tx.execute_raw(lock_timeout_sql(lock_timeout_ms))
            await tx.query_raw(
                'SELECT organization_id FROM "LiteLLM_OrganizationTable" WHERE organization_id=$1 FOR UPDATE', org_id
            )
            yield tx

    def gateway_reader(self) -> GatewayDB:
        return self._writer_db

    @asynccontextmanager
    async def member_key_transaction(self, user_id: str) -> AsyncGenerator[AskPepioStore]:
        async with self._writer_db.tx() as tx:
            await tx.query_raw('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR UPDATE', user_id)
            yield PrismaAskPepioStore(_TransactionClient(db=tx))

    async def get_admin_grant_by_issuer_subject(self, *, issuer: str, subject: str) -> AdminGrantRecord | None:
        row: Final = await self._writer_db.askpepio_admingrant.find_unique(
            where={"issuer_subject": {"issuer": issuer, "subject": subject}}
        )
        return None if row is None else _to_admin_grant(row)

    async def get_admin_grant_by_user_id(self, *, litellm_user_id: str) -> AdminGrantRecord | None:
        row: Final = await self._writer_db.askpepio_admingrant.find_unique(where={"litellm_user_id": litellm_user_id})
        return None if row is None else _to_admin_grant(row)

    async def upsert_platform_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str],
        status: AdminGrantStatus,
    ) -> AdminGrantRecord:
        existing: Final = await self.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
        scope_list: Final = list(scopes)
        if existing is not None:
            updated: Final = await self._writer_db.askpepio_admingrant.update(
                where={"grant_id": existing.grant_id},
                data={
                    "role": "platform_admin",
                    "scopes": scope_list,
                    "status": status,
                },
            )
            assert updated is not None
            return _to_admin_grant(updated)
        try:
            created: Final = await self._writer_db.askpepio_admingrant.create(
                data={
                    "issuer": issuer,
                    "subject": subject,
                    "litellm_user_id": litellm_user_id,
                    "role": "platform_admin",
                    "scopes": scope_list,
                    "status": status,
                }
            )
            return _to_admin_grant(created)
        except Exception as exc:
            if not is_unique_violation(exc):
                raise
            existing_retry: Final = await self.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
            if existing_retry is None:
                raise AskPepioConflictError(f"Admin grant conflict for user {litellm_user_id!r}") from exc
            updated_retry: Final = await self._writer_db.askpepio_admingrant.update(
                where={"grant_id": existing_retry.grant_id},
                data={
                    "role": "platform_admin",
                    "scopes": scope_list,
                    "status": status,
                },
            )
            assert updated_retry is not None
            return _to_admin_grant(updated_retry)

    async def ensure_org_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str] | None = None,
    ) -> AdminGrantRecord:
        existing: Final = await self.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
        if existing is not None:
            return existing
        try:
            created: Final = await self._writer_db.askpepio_admingrant.create(
                data={
                    "issuer": issuer,
                    "subject": subject,
                    "litellm_user_id": litellm_user_id,
                    "role": "org_admin",
                    "scopes": list(scopes or ()),
                    "status": "active",
                }
            )
            return _to_admin_grant(created)
        except Exception as exc:
            if not is_unique_violation(exc):
                raise
            existing_retry: Final = await self.get_admin_grant_by_issuer_subject(issuer=issuer, subject=subject)
            if existing_retry is None:
                raise AskPepioConflictError(f"Admin grant conflict for user {litellm_user_id!r}") from exc
            return existing_retry

    async def create_mgmt_session(self, session: MgmtSessionCreate) -> MgmtSessionRecord:
        created: Final = await self._writer_db.askpepio_mgmtsession.create(
            data={
                "token_hash": session.token_hash,
                "jti": session.jti,
                "client_id": session.client_id,
                "issuer": session.issuer,
                "subject": session.subject,
                "litellm_user_id": session.litellm_user_id,
                "sid": session.sid,
                "org_id": session.org_id,
                "target_type": session.target_type,
                "target_org_id": session.target_org_id,
                "member_id": session.member_id,
                "instance_id": session.instance_id,
                "scopes": list(session.scopes),
                "is_revocation_marker": session.is_revocation_marker,
                "expires_at": session.expires_at,
                "revoked_at": session.revoked_at,
            }
        )
        return _to_mgmt_session(created)

    async def get_mgmt_session_by_token_hash(self, *, token_hash: str) -> MgmtSessionRecord | None:
        row: Final = await self._writer_db.askpepio_mgmtsession.find_unique(where={"token_hash": token_hash})
        return None if row is None else _to_mgmt_session(row)

    async def is_sid_revoked(self, *, issuer: str, subject: str, sid: str) -> bool:
        marker: Final = await self._writer_db.askpepio_mgmtsession.find_first(
            where={
                "issuer": issuer,
                "subject": subject,
                "sid": sid,
                "OR": [
                    {"is_revocation_marker": True},
                    {"revoked_at": {"not": None}},
                ],
            }
        )
        return marker is not None

    async def revoke_sid(
        self,
        *,
        issuer: str,
        subject: str,
        sid: str,
        litellm_user_id: str,
        client_id: str,
        now: datetime,
        marker_expires_at: datetime,
    ) -> int:
        updated_count: Final = await self._writer_db.askpepio_mgmtsession.update_many(
            where={
                "issuer": issuer,
                "subject": subject,
                "sid": sid,
                "revoked_at": None,
            },
            data={"revoked_at": now},
        )
        marker_hash: Final = _revocation_marker_hash(issuer=issuer, subject=subject, sid=sid)
        existing_marker: Final = await self._writer_db.askpepio_mgmtsession.find_unique(
            where={"token_hash": marker_hash}
        )
        if existing_marker is None:
            try:
                await self._writer_db.askpepio_mgmtsession.create(
                    data={
                        "token_hash": marker_hash,
                        "jti": marker_hash,
                        "client_id": client_id,
                        "issuer": issuer,
                        "subject": subject,
                        "litellm_user_id": litellm_user_id,
                        "sid": sid,
                        "scopes": [],
                        "is_revocation_marker": True,
                        "expires_at": marker_expires_at,
                        "revoked_at": now,
                    }
                )
            except Exception as exc:
                if not is_unique_violation(exc):
                    raise
        return updated_count

    async def revoke_sessions_for_user(self, *, litellm_user_id: str, now: datetime) -> int:
        return await self._writer_db.askpepio_mgmtsession.update_many(
            where={"litellm_user_id": litellm_user_id, "revoked_at": None},
            data={"revoked_at": now},
        )

    async def revoke_sessions_for_user_org(self, *, litellm_user_id: str, org_id: str, now: datetime) -> int:
        return await self._writer_db.askpepio_mgmtsession.update_many(
            where={"litellm_user_id": litellm_user_id, "org_id": org_id, "revoked_at": None},
            data={"revoked_at": now},
        )

    async def get_operation(
        self, *, caller: str, org_id: str, action: str, operation_id: str
    ) -> OperationRecord | None:
        row: Final = await self._writer_db.askpepio_operation.find_unique(
            where={
                "caller_org_id_action_operation_id": {
                    "caller": caller,
                    "org_id": org_id,
                    "action": action,
                    "operation_id": operation_id,
                }
            }
        )
        return None if row is None else _to_operation(row)

    async def find_operation_by_id_for_caller(
        self, *, operation_id: str, caller: str, org_id: str | None = None
    ) -> OperationRecord | None:
        where: Final[Mapping[str, object]] = (
            {"operation_id": operation_id, "caller": caller}
            if org_id is None
            else {"operation_id": operation_id, "caller": caller, "org_id": org_id}
        )
        row: Final = await self._writer_db.askpepio_operation.find_first(where=where)
        return None if row is None else _to_operation(row)

    async def create_pending_operation(
        self,
        *,
        caller: str,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> tuple[OperationRecord, bool]:
        try:
            created: Final = await self._writer_db.askpepio_operation.create(
                data={
                    "caller": caller,
                    "org_id": org_id,
                    "action": action,
                    "operation_id": operation_id,
                    "request_digest": request_digest,
                    "status": "pending",
                }
            )
            return _to_operation(created), True
        except Exception as exc:
            if not is_unique_violation(exc):
                raise
            existing: Final = await self.get_operation(
                caller=caller, org_id=org_id, action=action, operation_id=operation_id
            )
            if existing is None:
                raise
            return existing, False

    async def complete_operation(
        self,
        *,
        operation_pk: str,
        status: Literal["succeeded", "failed"],
        http_status: int,
        response_summary: Mapping[str, object] | None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> OperationRecord:
        summary_json: Final = None if response_summary is None else _encode_json(response_summary)
        updated: Final = await self._writer_db.askpepio_operation.update(
            where={"id": operation_pk},
            data={
                "status": status,
                "http_status": http_status,
                "response_summary": summary_json,
                "error_code": error_code,
                "error_message": error_message,
            },
        )
        if updated is None:
            raise AskPepioNotFoundError(f"AskPepio_Operation row {operation_pk!r} not found")
        return _to_operation(updated)

    async def get_organization(self, *, organization_id: str, include_budget: bool = True) -> OrganizationRecord | None:
        row: Final = await self._writer_db.litellm_organizationtable.find_unique(
            where={"organization_id": organization_id},
            include={"litellm_budget_table": True} if include_budget else None,
        )
        return None if row is None else _to_organization(row)

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None:
        row: Final = await self._writer_db.litellm_budgettable.find_unique(where={"budget_id": budget_id})
        return None if row is None else _to_budget(row)

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord:
        budget_payload: Final = _build_budget_data(
            max_budget=data.max_budget,
            tpm_limit=data.tpm_limit,
            rpm_limit=data.rpm_limit,
            actor=data.actor,
            include_created_by=True,
        )
        budget_row: Final = await self._writer_db.litellm_budgettable.create(data=budget_payload)
        budget: Final = _to_budget(budget_row)
        try:
            org_row: Final = await self._writer_db.litellm_organizationtable.create(
                data={
                    "organization_id": data.organization_id,
                    "organization_alias": data.organization_alias,
                    "budget_id": budget.budget_id,
                    "models": list(data.models),
                    "metadata": _encode_json(data.metadata),
                    "created_by": data.actor,
                    "updated_by": data.actor,
                },
                include={"litellm_budget_table": True},
            )
        except Exception as exc:
            if is_unique_violation(exc):
                raise AskPepioConflictError(f"Organization {data.organization_id!r} already exists") from exc
            raise
        return _to_organization(org_row)

    async def update_organization_with_budget(self, data: OrganizationUpdateInput) -> OrganizationRecord:
        budget_id: Final = await self._ensure_or_update_org_budget(data)
        update_payload: Final = _build_org_update_payload(data, budget_id)
        updated: Final = await self._writer_db.litellm_organizationtable.update(
            where={"organization_id": data.organization_id},
            data=update_payload,
            include={"litellm_budget_table": True},
        )
        if updated is None:
            raise AskPepioNotFoundError(f"Organization {data.organization_id!r} not found")
        return _to_organization(updated)

    async def _ensure_or_update_org_budget(self, data: OrganizationUpdateInput) -> str:
        if data.budget_id is None:
            created: Final = await self._writer_db.litellm_budgettable.create(
                data=_build_budget_data(
                    max_budget=data.max_budget,
                    tpm_limit=data.tpm_limit,
                    rpm_limit=data.rpm_limit,
                    actor=data.actor,
                    include_created_by=True,
                )
            )
            return _to_budget(created).budget_id
        has_budget_updates: Final = (
            data.max_budget is not None or data.tpm_limit is not None or data.rpm_limit is not None
        )
        if has_budget_updates:
            await self._writer_db.litellm_budgettable.update(
                where={"budget_id": data.budget_id},
                data=_build_budget_data(
                    max_budget=data.max_budget,
                    tpm_limit=data.tpm_limit,
                    rpm_limit=data.rpm_limit,
                    actor=data.actor,
                    include_created_by=False,
                ),
            )
        return data.budget_id

    async def get_team(self, *, team_id: str) -> TeamRecord | None:
        row: Final = await self._writer_db.litellm_teamtable.find_unique(where={"team_id": team_id})
        return None if row is None else _to_team(row)

    async def upsert_team(self, data: TeamUpsertInput) -> TeamRecord:
        existing: Final = await self.get_team(team_id=data.team_id)
        if existing is not None:
            if existing.organization_id != data.organization_id:
                raise AskPepioConflictError(
                    f"Team {data.team_id!r} belongs to organization {existing.organization_id!r}"
                )
            updated: Final = await self._writer_db.litellm_teamtable.update(
                where={"team_id": data.team_id},
                data=_build_team_update_payload(data),
            )
            assert updated is not None
            return _to_team(updated)
        created: Final = await self._writer_db.litellm_teamtable.create(
            data=_build_team_create_payload(data),
        )
        return _to_team(created)

    async def get_user(self, *, user_id: str) -> UserRecord | None:
        row: Final = await self._writer_db.litellm_usertable.find_unique(where={"user_id": user_id})
        return None if row is None else _to_user(row)

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord:
        existing: Final = await self.get_user(user_id=data.user_id)
        if existing is not None:
            update_payload: Final = _build_user_update_payload(data)
            if not update_payload:
                return existing
            updated: Final = await self._writer_db.litellm_usertable.update(
                where={"user_id": data.user_id},
                data=update_payload,
            )
            assert updated is not None
            return _to_user(updated)
        created: Final = await self._writer_db.litellm_usertable.create(
            data=_build_user_create_payload(data),
        )
        return _to_user(created)

    async def get_organization_membership(
        self, *, user_id: str, organization_id: str
    ) -> OrganizationMembershipRecord | None:
        row: Final = await self._writer_db.litellm_organizationmembership.find_unique(
            where={"user_id_organization_id": {"user_id": user_id, "organization_id": organization_id}}
        )
        if row is None:
            return None
        member: Final = OrganizationMembershipRecord.model_validate(record_to_dict(row))
        if member.user_role != "org_admin" or os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
            return member
        from .gateway_ledger import revision

        permissions: Final = await revision(self.gateway_reader(), organization_id, member.access_resource())
        if not permissions.version:
            return member
        scopes: Final = TypeAdapter(tuple[str, ...]).validate_python(permissions.payload["scopes"])
        return member.model_copy(
            update={
                "setup_scopes": scopes,
                "setup_version": permissions.version,
                "setup_extended": permissions.payload.get("extended") is True,
            }
        )

    async def upsert_organization_membership(
        self, *, user_id: str, organization_id: str, user_role: str
    ) -> OrganizationMembershipRecord:
        existing: Final = await self.get_organization_membership(user_id=user_id, organization_id=organization_id)
        if existing is not None:
            if existing.user_role == user_role:
                return existing
            updated: Final = await self._writer_db.litellm_organizationmembership.update(
                where={"user_id_organization_id": {"user_id": user_id, "organization_id": organization_id}},
                data={"user_role": user_role},
            )
            assert updated is not None
            return OrganizationMembershipRecord.model_validate(record_to_dict(updated))
        created: Final = await self._writer_db.litellm_organizationmembership.create(
            data={
                "user_id": user_id,
                "organization_id": organization_id,
                "user_role": user_role,
            }
        )
        return OrganizationMembershipRecord.model_validate(record_to_dict(created))

    async def delete_organization_membership(self, *, user_id: str, organization_id: str) -> bool:
        existing: Final = await self.get_organization_membership(user_id=user_id, organization_id=organization_id)
        if existing is None:
            return False
        await self._writer_db.litellm_organizationmembership.delete(
            where={"user_id_organization_id": {"user_id": user_id, "organization_id": organization_id}}
        )
        return True

    async def upsert_team_membership(self, *, user_id: str, team_id: str) -> TeamMembershipRecord:
        existing: Final = await self._writer_db.litellm_teammembership.find_unique(
            where={"user_id_team_id": {"user_id": user_id, "team_id": team_id}}
        )
        if existing is not None:
            return TeamMembershipRecord.model_validate(record_to_dict(existing))
        created: Final = await self._writer_db.litellm_teammembership.create(
            data={"user_id": user_id, "team_id": team_id}
        )
        return TeamMembershipRecord.model_validate(record_to_dict(created))

    async def get_verification_token_by_hash(self, *, token: str) -> VerificationTokenRecord | None:
        row: Final = await self._writer_db.litellm_verificationtoken.find_unique(where={"token": token})
        return None if row is None else _to_verification_token(row)

    async def get_verification_token_by_key_id_or_hash(self, *, identifier: str) -> VerificationTokenRecord | None:
        by_token: Final = await self.get_verification_token_by_hash(token=identifier)
        if by_token is not None:
            return by_token
        by_key_id: Final = await self._writer_db.litellm_verificationtoken.find_unique(where={"key_id": identifier})
        return None if by_key_id is None else _to_verification_token(by_key_id)

    async def find_instance_tokens(
        self, *, organization_id: str, user_id: str, instance_id: str
    ) -> tuple[VerificationTokenRecord, ...]:
        rows: Final = await self._writer_db.litellm_verificationtoken.find_many(
            where={"user_id": user_id, "organization_id": organization_id},
            order={"created_at": "desc"},
        )
        tokens: Final = tuple(_to_verification_token(row) for row in rows)
        return tuple(tok for tok in tokens if tok.metadata.get("askpepio_instance_id") == instance_id)

    async def find_user_org_tokens(self, *, organization_id: str, user_id: str) -> tuple[VerificationTokenRecord, ...]:
        rows: Final = await self._writer_db.litellm_verificationtoken.find_many(
            where={"user_id": user_id},
            order={"created_at": "desc"},
        )
        tokens: Final = tuple(_to_verification_token(row) for row in rows)
        return tuple(tok for tok in tokens if tok.organization_id in (organization_id, None))

    async def get_instance_binding_by_key_id(self, *, key_id: str) -> InstanceKeyBindingRecord | None:
        row: Final = await self._writer_db.askpepio_instancekeybinding.find_unique(where={"key_id": key_id})
        return None if row is None else _to_instance_key_binding(row)

    async def get_current_instance_binding(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> InstanceKeyBindingRecord | None:
        rows: Final = await self._writer_db.askpepio_instancekeybinding.find_many(
            where={
                "org_id": org_id,
                "member_id": member_id,
                "instance_id": instance_id,
                "is_current": True,
            },
            order={"binding_version": "desc"},
        )
        return None if not rows else _to_instance_key_binding(rows[0])

    async def list_instance_bindings(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> tuple[InstanceKeyBindingRecord, ...]:
        rows: Final = await self._writer_db.askpepio_instancekeybinding.find_many(
            where={
                "org_id": org_id,
                "member_id": member_id,
                "instance_id": instance_id,
            },
            order={"binding_version": "desc"},
        )
        return tuple(_to_instance_key_binding(row) for row in rows)

    async def create_instance_binding(self, data: InstanceKeyBindingCreateInput) -> InstanceKeyBindingRecord:
        payload: Final = _build_instance_binding_create_payload(data)
        try:
            created: Final = await self._writer_db.askpepio_instancekeybinding.create(data=payload)
        except Exception as exc:
            if is_unique_violation(exc):
                raise AskPepioConflictError("Instance key binding already exists") from exc
            raise
        return _to_instance_key_binding(created)

    async def update_instance_binding(
        self, *, binding_id: str, data: InstanceKeyBindingUpdateInput
    ) -> InstanceKeyBindingRecord:
        updated: Final = await self._writer_db.askpepio_instancekeybinding.update(
            where={"binding_id": binding_id},
            data=_build_instance_binding_update_payload(data),
        )
        if updated is None:
            raise AskPepioNotFoundError(f"AskPepio_InstanceKeyBinding {binding_id!r} not found")
        return _to_instance_key_binding(updated)

    async def sync_member_shared_quota(self, data: MemberQuotaSyncInput) -> UserRecord:
        existing_row: Final = await self._writer_db.litellm_usertable.find_unique(where={"user_id": data.user_id})
        if existing_row is None:
            raise AskPepioNotFoundError(f"User {data.user_id!r} not found")
        existing_raw: Final = record_to_dict(existing_row)
        existing_user: Final = _to_user(existing_row)
        existing_reset_at: Final = existing_raw.get("budget_reset_at")
        merged_meta: Final = {**existing_user.metadata, "askpepio_projected_quota": True}
        user_payload: Final = _build_user_quota_update_payload(
            data=data,
            merged_meta=merged_meta,
            include_reset_at=data.budget_duration is not None and existing_reset_at is None,
        )
        updated_user: Final = await self._writer_db.litellm_usertable.update(
            where={"user_id": data.user_id},
            data=user_payload,
        )
        if updated_user is None:
            raise AskPepioNotFoundError(f"User {data.user_id!r} not found")
        if data.team_id is not None:
            await self._sync_team_membership_shared_budget(data=data)
        return _to_user(updated_user)

    async def _sync_team_membership_shared_budget(self, *, data: MemberQuotaSyncInput) -> None:
        if data.team_id is None:
            return
        membership_row: Final = await self._writer_db.litellm_teammembership.find_unique(
            where={"user_id_team_id": {"user_id": data.user_id, "team_id": data.team_id}}
        )
        membership: Final = (
            None if membership_row is None else TeamMembershipRecord.model_validate(record_to_dict(membership_row))
        )
        if membership is not None and membership.budget_id is not None:
            existing_budget: Final = await self._writer_db.litellm_budgettable.find_unique(
                where={"budget_id": membership.budget_id}
            )
            existing_reset_at: Final = (
                None if existing_budget is None else record_to_dict(existing_budget).get("budget_reset_at")
            )
            await self._writer_db.litellm_budgettable.update(
                where={"budget_id": membership.budget_id},
                data=_build_member_team_budget_payload(
                    data=data,
                    include_created_by=False,
                    include_reset_at=data.budget_duration is not None and existing_reset_at is None,
                ),
            )
            return
        created_budget: Final = await self._writer_db.litellm_budgettable.create(
            data=_build_member_team_budget_payload(
                data=data,
                include_created_by=True,
                include_reset_at=data.budget_duration is not None,
            )
        )
        budget_id: Final = _to_budget(created_budget).budget_id
        if membership is not None:
            await self._writer_db.litellm_teammembership.update(
                where={"user_id_team_id": {"user_id": data.user_id, "team_id": data.team_id}},
                data={"budget_id": budget_id},
            )
        else:
            await self._writer_db.litellm_teammembership.create(
                data={"user_id": data.user_id, "team_id": data.team_id, "budget_id": budget_id}
            )

    async def create_verification_token(self, data: VerificationTokenCreateInput) -> VerificationTokenRecord:
        payload: Final = _build_token_create_payload(data)
        try:
            created: Final = await self._writer_db.litellm_verificationtoken.create(data=payload)
        except Exception as exc:
            if is_unique_violation(exc):
                raise AskPepioConflictError("Verification token already exists") from exc
            raise
        return _to_verification_token(created)

    async def update_verification_token(
        self, *, token: str, data: VerificationTokenUpdateInput
    ) -> VerificationTokenRecord:
        updated: Final = await self._writer_db.litellm_verificationtoken.update(
            where={"token": token},
            data=_build_token_update_payload(data),
        )
        if updated is None:
            raise AskPepioNotFoundError("Verification token not found")
        return _to_verification_token(updated)

    async def soft_block_tokens(
        self,
        *,
        tokens: Sequence[str],
        metadata_updates_by_token: Mapping[str, Mapping[str, object]],
        updated_by: str,
    ) -> int:
        count: Final = len(tokens)
        for token_hash in tokens:
            meta = metadata_updates_by_token.get(token_hash)
            update_data: Mapping[str, object] = (
                {"blocked": True, "updated_by": updated_by}
                if meta is None
                else {"blocked": True, "metadata": _encode_json(meta), "updated_by": updated_by}
            )
            await self._writer_db.litellm_verificationtoken.update(
                where={"token": token_hash},
                data=update_data,
            )
        return count

    async def query_organization_usage(self, query: UsageStoreQuery) -> UsageStoreResult:
        sql, params = _build_usage_sql(query)
        raw_rows: Final = await self._reader_db.query_raw(sql, *params)
        has_more: Final = len(raw_rows) > query.limit
        page_raw: Final = raw_rows[: query.limit]
        return UsageStoreResult(
            rows=tuple(_parse_usage_row(row, query) for row in page_raw),
            has_more=has_more,
            has_unattributed_rows=_BOOL_ADAPTER.validate_python(page_raw[0]["has_unattributed"]) if page_raw else False,
            report_calls=_INT_ADAPTER.validate_python(page_raw[0]["report_calls"]) if page_raw else 0,
            report_input=_optional_count(page_raw[0].get("report_input")) if page_raw else 0,
            report_output=_optional_count(page_raw[0].get("report_output")) if page_raw else 0,
            report_tokens=_INT_ADAPTER.validate_python(page_raw[0]["report_tokens"]) if page_raw else 0,
        )


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _build_budget_data(
    *,
    max_budget: float | None,
    tpm_limit: int | None,
    rpm_limit: int | None,
    actor: str,
    include_created_by: bool,
) -> Mapping[str, object]:
    pairs: Final = tuple(
        (k, v)
        for k, v in (
            ("max_budget", max_budget),
            ("tpm_limit", tpm_limit),
            ("rpm_limit", rpm_limit),
            ("created_by", actor if include_created_by else None),
            ("updated_by", actor),
        )
        if v is not None
    )
    return dict(pairs)


def _build_org_update_payload(data: OrganizationUpdateInput, budget_id: str) -> Mapping[str, object]:
    base: Final[tuple[tuple[str, object], ...]] = (
        ("organization_alias", data.organization_alias),
        ("budget_id", budget_id),
        ("metadata", _encode_json(data.metadata)),
        ("updated_by", data.actor),
    )
    models_pair: Final[tuple[tuple[str, object], ...]] = (
        (("models", list(data.models)),) if data.models is not None else ()
    )
    return dict(base + models_pair)


def _build_team_create_payload(data: TeamUpsertInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("max_budget", data.max_budget),
            ("tpm_limit", data.tpm_limit),
            ("rpm_limit", data.rpm_limit),
            ("metadata", None if data.metadata is None else _encode_json(data.metadata)),
        )
        if v is not None
    )
    return {
        "team_id": data.team_id,
        "team_alias": data.team_alias,
        "organization_id": data.organization_id,
        "admins": [],
        "members": [],
        "models": list(data.models or ()),
        **dict(optional),
    }


def _build_team_update_payload(data: TeamUpsertInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("team_alias", data.team_alias),
            ("models", None if data.models is None else list(data.models)),
            ("max_budget", data.max_budget),
            ("tpm_limit", data.tpm_limit),
            ("rpm_limit", data.rpm_limit),
            ("metadata", None if data.metadata is None else _encode_json(data.metadata)),
        )
        if v is not None
    )
    return dict(optional)


def _build_user_create_payload(data: UserUpsertInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("organization_id", data.organization_id),
            ("team_id", data.team_id),
            ("metadata", None if data.metadata is None else _encode_json(data.metadata)),
        )
        if v is not None
    )
    return {
        "user_id": data.user_id,
        "user_role": data.user_role,
        "user_email": data.user_email,
        "models": list(data.models or ()),
        **dict(optional),
    }


def _build_user_update_payload(data: UserUpsertInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("organization_id", data.organization_id),
            ("team_id", data.team_id),
            ("user_role", data.user_role),
            ("user_email", data.user_email),
            ("models", None if data.models is None else list(data.models)),
            ("metadata", None if data.metadata is None else _encode_json(data.metadata)),
        )
        if v is not None
    )
    return dict(optional)


def _build_token_create_payload(data: VerificationTokenCreateInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("team_id", data.team_id),
            ("max_budget", data.max_budget),
            ("budget_duration", data.budget_duration),
            ("tpm_limit", data.tpm_limit),
            ("rpm_limit", data.rpm_limit),
            ("tpd_limit", data.tpd_limit),
            ("max_parallel_requests", data.max_parallel_requests),
            ("budget_limits", None if data.budget_limits is None else _encode_json(data.budget_limits)),
        )
        if v is not None
    )
    return {
        "token": data.token,
        "key_alias": data.key_alias,
        "user_id": data.user_id,
        "organization_id": data.organization_id,
        "models": list(data.models),
        "model_max_budget": _encode_json(data.model_max_budget),
        "allowed_cache_controls": list(data.allowed_cache_controls),
        "allowed_routes": list(data.allowed_routes),
        "key_type": data.key_type,
        "metadata": _encode_json(data.metadata),
        "created_by": data.created_by,
        "updated_by": data.created_by,
        **dict(optional),
    }


def _build_token_update_payload(data: VerificationTokenUpdateInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("blocked", data.blocked),
            ("organization_id", data.organization_id),
            ("models", None if data.models is None else list(data.models)),
            ("key_type", data.key_type),
            ("allowed_routes", None if data.allowed_routes is None else list(data.allowed_routes)),
            ("metadata", None if data.metadata is None else _encode_json(data.metadata)),
            ("updated_by", data.updated_by),
        )
        if v is not None
    )
    return dict(optional)


def _build_instance_binding_create_payload(data: InstanceKeyBindingCreateInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("block_reason", data.block_reason),
            ("team_id", data.team_id),
        )
        if v is not None
    )
    return {
        "org_id": data.org_id,
        "member_id": data.member_id,
        "instance_id": data.instance_id,
        "key_id": data.key_id,
        "binding_version": data.binding_version,
        "is_current": data.is_current,
        "status": data.status,
        **dict(optional),
    }


def _build_instance_binding_update_payload(data: InstanceKeyBindingUpdateInput) -> Mapping[str, object]:
    optional: Final = tuple(
        (k, v)
        for k, v in (
            ("is_current", data.is_current),
            ("status", data.status),
        )
        if v is not None
    )
    reason_pair: Final[tuple[tuple[str, object], ...]] = (
        (("block_reason", None),)
        if data.clear_block_reason
        else ((("block_reason", data.block_reason),) if data.block_reason is not None else ())
    )
    return dict(optional + reason_pair)


def _build_user_quota_update_payload(
    *,
    data: MemberQuotaSyncInput,
    merged_meta: Mapping[str, object],
    include_reset_at: bool,
) -> Mapping[str, object]:
    reset_pair: Final[tuple[tuple[str, object], ...]] = (
        (("budget_reset_at", get_budget_reset_time(budget_duration=data.budget_duration)),)
        if include_reset_at and data.budget_duration is not None
        else ()
    )
    base: Final[tuple[tuple[str, object], ...]] = (
        ("max_budget", data.max_budget),
        ("budget_duration", data.budget_duration),
        ("tpm_limit", data.tpm_limit),
        ("rpm_limit", data.rpm_limit),
        ("max_parallel_requests", data.max_parallel_requests),
        ("model_max_budget", _encode_json(data.model_max_budget)),
        ("budget_limits", _encode_json(data.budget_limits)),
        ("allowed_cache_controls", list(data.allowed_cache_controls)),
        ("metadata", _encode_json(merged_meta)),
    )
    return dict(base + reset_pair)


def _build_member_team_budget_payload(
    *,
    data: MemberQuotaSyncInput,
    include_created_by: bool,
    include_reset_at: bool,
) -> Mapping[str, object]:
    reset_pair: Final[tuple[tuple[str, object], ...]] = (
        (("budget_reset_at", get_budget_reset_time(budget_duration=data.budget_duration)),)
        if include_reset_at and data.budget_duration is not None
        else ()
    )
    created_pair: Final[tuple[tuple[str, object], ...]] = (("created_by", data.actor),) if include_created_by else ()
    base: Final[tuple[tuple[str, object], ...]] = (
        ("max_budget", data.max_budget),
        ("budget_duration", data.budget_duration),
        ("tpm_limit", data.tpm_limit),
        ("rpm_limit", data.rpm_limit),
        ("max_parallel_requests", data.max_parallel_requests),
        ("model_max_budget", _encode_json(data.model_max_budget)),
        ("budget_limits", _encode_json(data.budget_limits)),
        ("updated_by", data.actor),
    )
    return dict(base + created_pair + reset_pair)


def _optional_count(value: object) -> int | None:
    return None if value is None else _INT_ADAPTER.validate_python(value)


def _bucket_expressions(bucket: str, rolling: bool) -> tuple[str, str]:
    if rolling and bucket != "window":
        seconds: Final = 7200 if bucket == "2h" else 86400
        start: Final = f"""($2::timestamptz + (ceil(extract(epoch FROM
        ((a."startTime" AT TIME ZONE 'UTC') - $2::timestamptz)) / {seconds}) - 1) * interval '{seconds} seconds')"""
        return start, f"LEAST($3::timestamptz, {start} + interval '{seconds} seconds')"
    if bucket == "2h":
        start_expr: Final = (
            "(to_timestamp(floor(extract(epoch from (a.\"startTime\" AT TIME ZONE 'UTC')) / 7200) * 7200))"
        )
        end_expr: Final = f"({start_expr} + interval '2 hours')"
        return start_expr, end_expr
    if bucket == "24h":
        day_start: Final = "(date_trunc('day', a.\"startTime\") AT TIME ZONE 'UTC')"
        day_end: Final = f"({day_start} + interval '1 day')"
        return day_start, day_end
    return "NULL::timestamptz", "NULL::timestamptz"


def _build_usage_sql(query: UsageStoreQuery) -> tuple[str, tuple[object, ...]]:
    rolling: Final = query.alignment == "rolling"
    lower, upper = (">", "<=") if rolling else (">=", "<")
    bucket_start_expr, bucket_end_expr = _bucket_expressions(query.bucket, rolling)
    member_expr: Final = "NULL::text" if query.group_by == "organization" else "a.member_id"
    instance_expr: Final = "a.instance_id" if query.group_by == "instance" else "NULL::text"
    after: Final = query.after
    seek: Final = (
        ""
        if after is None
        else """
        WHERE (COALESCE(bucket_start, '-infinity'::timestamptz),
               member_id IS NULL, COALESCE(member_id, ''),
               instance_id IS NULL, COALESCE(instance_id, ''))
            > (COALESCE($8::timestamptz, '-infinity'::timestamptz),
               $9::text IS NULL, COALESCE($9::text, ''),
               $10::text IS NULL, COALESCE($10::text, ''))
    """
    )
    step: Final = "2 hours" if query.bucket == "2h" else "24 hours"
    padding: Final = (
        f"""
        UNION ALL
        SELECT tick, LEAST(tick + interval '{step}', $3::timestamptz), NULL::text,NULL::text,
            0::bigint,0::bigint,0::bigint,0::bigint,false
        FROM generate_series($2::timestamptz, $3::timestamptz, interval '{step}') tick
        WHERE tick<$3::timestamptz AND NOT EXISTS(SELECT 1 FROM measured WHERE bucket_start=tick)
        """
        if rolling and query.bucket != "window" and query.group_by == "organization"
        else ""
    )
    sql: Final = f"""
        WITH deduped AS (
            SELECT DISTINCT ON (sl.request_id)
                sl."startTime", sl.total_tokens, sl.prompt_tokens, sl.completion_tokens, sl.api_key, NULLIF(sl."user", '') AS spend_user_id
            FROM "LiteLLM_SpendLogs" sl
            WHERE sl.organization_id = $1
              AND sl."startTime" {lower} ($2::timestamptz AT TIME ZONE 'UTC')
              AND sl."startTime" {upper} ($3::timestamptz AT TIME ZONE 'UTC')
              AND sl."startTime" <= ($4::timestamptz AT TIME ZONE 'UTC')
              AND sl.created_at <= ($4::timestamptz AT TIME ZONE 'UTC')
            ORDER BY sl.request_id, sl."startTime" ASC
        ), attributed AS (
            SELECT d."startTime", d.total_tokens, d.prompt_tokens, d.completion_tokens,
                   d.total_tokens > 0 AND d.prompt_tokens = 0 AND d.completion_tokens = 0 AS unknown_split,
                   COALESCE(ikb.member_id, d.spend_user_id) AS member_id, ikb.instance_id
            FROM deduped d
            LEFT JOIN "AskPepio_InstanceKeyBinding" ikb
              ON ikb.key_id = d.api_key AND ikb.org_id = $1
             AND ikb.created_at <= ($4::timestamptz AT TIME ZONE 'UTC')
        ), measured AS (
            SELECT {bucket_start_expr} AS bucket_start, {bucket_end_expr} AS bucket_end,
                   {member_expr} AS member_id, {instance_expr} AS instance_id,
                   COALESCE(SUM(a.total_tokens), 0)::bigint AS total_tokens, COUNT(*) AS calls,
                   CASE WHEN NOT bool_or(unknown_split) THEN sum(prompt_tokens) END AS input_tokens,
                   CASE WHEN NOT bool_or(unknown_split) THEN sum(completion_tokens) END AS output_tokens,
                   BOOL_OR(a.member_id IS NULL OR a.instance_id IS NULL) AS missing_identity
            FROM attributed a
            WHERE ($6::text IS NULL OR a.member_id=$6) AND ($7::text IS NULL OR a.instance_id=$7)
            GROUP BY 1, 2, 3, 4
        ), grouped AS (
            SELECT * FROM measured {padding}
        ), report AS (
            SELECT grouped.*, BOOL_OR(missing_identity) OVER () AS has_unattributed,
                   CASE WHEN NOT bool_or(input_tokens IS NULL) OVER () THEN (sum(input_tokens) OVER ())::bigint END AS report_input,
                   CASE WHEN NOT bool_or(output_tokens IS NULL) OVER () THEN (sum(output_tokens) OVER ())::bigint END AS report_output,
                   (SUM(calls) OVER ())::bigint AS report_calls,
                   (SUM(total_tokens) OVER ())::bigint AS report_tokens
            FROM grouped
        )
        SELECT * FROM report
        {seek}
        ORDER BY bucket_start ASC NULLS FIRST, member_id ASC NULLS LAST, instance_id ASC NULLS LAST
        LIMIT $5
    """
    params: Final[tuple[object, ...]] = (
        query.organization_id,
        _as_utc(query.start_at),
        _as_utc(query.end_at),
        _as_utc(query.as_of),
        query.limit + 1,
        query.member_id,
        query.instance_id,
    )
    return sql, params if after is None else (*params, after.bucket_start, after.member_id, after.instance_id)


def _parse_usage_row(row: Mapping[str, object], query: UsageStoreQuery) -> UsageRow:
    return UsageRow(
        bucket_start=_OPT_DATETIME_ADAPTER.validate_python(row.get("bucket_start")),
        bucket_end=_OPT_DATETIME_ADAPTER.validate_python(row.get("bucket_end")),
        organization_id=query.organization_id if query.group_by == "organization" else None,
        member_id=_OPT_STR_ADAPTER.validate_python(row.get("member_id")),
        instance_id=_OPT_STR_ADAPTER.validate_python(row.get("instance_id")),
        input_tokens=_optional_count(row.get("input_tokens")),
        output_tokens=_optional_count(row.get("output_tokens")),
        total_tokens=_INT_ADAPTER.validate_python(row.get("total_tokens", 0)),
        calls=_INT_ADAPTER.validate_python(row.get("calls", 0)),
    )
