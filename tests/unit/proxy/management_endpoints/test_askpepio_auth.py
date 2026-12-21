from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from litellm.caching.redis_cache import _swallowed_redis_failures
from litellm.proxy.management_endpoints.askpepio.auth_service import (
    AskPepioAuthService,
    OperationCoordinator,
    SessionRevokeForm,
    TokenExchangeForm,
    compute_request_digest,
    sha256_hex,
    verify_master_key,
)
from litellm.proxy.management_endpoints.askpepio.config import (
    AskPepioConfig,
    AskPepioConfigError,
    load_askpepio_config,
)
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError, AskPepioJwtVerifier
from litellm.proxy.management_endpoints.askpepio.models import (
    ADMIN_SUBJECT_TOKEN_TYP,
    CLIENT_ASSERTION_TYPE_JWT_BEARER,
    CONSOLE_CLIENT_ASSERTION_TYP,
    GRANT_TYPE_CLIENT_CREDENTIALS,
    GRANT_TYPE_TOKEN_EXCHANGE,
    ISSUED_TOKEN_TYPE_ACCESS_TOKEN,
    REVOKE_CLIENT_ASSERTION_TYP,
    SUBJECT_TOKEN_TYPE_JWT,
    AdminGrantRecord,
    AdminGrantStatus,
    BudgetRecord,
    InstanceKeyBindingCreateInput,
    InstanceKeyBindingRecord,
    InstanceKeyBindingUpdateInput,
    MemberQuotaSyncInput,
    MgmtSessionCreate,
    MgmtSessionRecord,
    OperationRecord,
    OrganizationCreateInput,
    OrganizationMembershipRecord,
    OrganizationRecord,
    OrganizationUpdateInput,
    TeamMembershipRecord,
    TeamRecord,
    TeamUpsertInput,
    UsageStoreQuery,
    UsageStoreResult,
    UserRecord,
    UserUpsertInput,
    VerificationTokenCreateInput,
    VerificationTokenRecord,
    VerificationTokenUpdateInput,
)
from litellm.proxy.management_endpoints.askpepio.store import (
    RedisReplayStore,
    ReplayStoreUnavailableError,
    build_jti_cache_key,
)

TRUSTED_ISSUER: Final = "https://accounts.example.test"
CONSOLE_KID: Final = "console-v1"
PROVISION_KID: Final = "provision-v1"
ORG_ID: Final = "org-11111111-1111-1111-1111-111111111111"
OTHER_ORG_ID: Final = "org-22222222-2222-2222-2222-222222222222"
ADMIN_ID: Final = "adm-11111111-1111-1111-1111-111111111111"
MEMBER_ID: Final = "mbr-11111111-1111-1111-1111-111111111111"
INSTANCE_ID: Final = "inst-11111111-1111-1111-1111-111111111111"
BASE_NOW: Final = 1_800_000_000.0


@dataclass(frozen=True, slots=True)
class KeyMaterial:
    private_key: rsa.RSAPrivateKey
    public_key: rsa.RSAPublicKey
    public_pem: bytes


@dataclass(frozen=True, slots=True)
class KeyBundle:
    console: KeyMaterial
    provision: KeyMaterial
    rogue: KeyMaterial
    key_dir: Path


class FakeClock:
    def __init__(self, initial: float = BASE_NOW) -> None:
        self.now: float = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class InMemoryReplayStore:
    claimed: set[str] = field(default_factory=set)
    ttls: dict[str, int] = field(default_factory=dict)
    unavailable: bool = False

    async def claim_jti(self, cache_key: str, ttl_seconds: int) -> bool:
        if self.unavailable:
            raise ReplayStoreUnavailableError("Simulated Redis outage")
        if cache_key in self.claimed:
            return False
        self.claimed.add(cache_key)
        self.ttls[cache_key] = ttl_seconds
        return True


class InMemoryAskPepioStore:
    """In-memory AskPepioStore implementation for deterministic auth and RBAC unit tests."""

    def __init__(self) -> None:
        self.admin_grants: dict[tuple[str, str], AdminGrantRecord] = {}
        self.sessions: dict[str, MgmtSessionRecord] = {}
        self.revoked_sids: set[tuple[str, str, str]] = set()
        self.operations: dict[tuple[str, str, str, str], OperationRecord] = {}
        self.organizations: dict[str, OrganizationRecord] = {}
        self.org_memberships: dict[tuple[str, str], OrganizationMembershipRecord] = {}
        self._seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    async def get_admin_grant_by_issuer_subject(self, *, issuer: str, subject: str) -> AdminGrantRecord | None:
        return self.admin_grants.get((issuer, subject))

    async def get_admin_grant_by_user_id(self, *, litellm_user_id: str) -> AdminGrantRecord | None:
        for grant in self.admin_grants.values():
            if grant.litellm_user_id == litellm_user_id:
                return grant
        return None

    async def upsert_platform_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str],
        status: AdminGrantStatus,
    ) -> AdminGrantRecord:
        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        existing: Final = self.admin_grants.get((issuer, subject))
        record: Final = AdminGrantRecord(
            grant_id=existing.grant_id if existing else self._next_id("grant"),
            issuer=issuer,
            subject=subject,
            litellm_user_id=litellm_user_id,
            role="platform_admin",
            scopes=tuple(scopes),
            status=status,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        self.admin_grants[(issuer, subject)] = record
        return record

    async def ensure_org_admin_grant(
        self,
        *,
        issuer: str,
        subject: str,
        litellm_user_id: str,
        scopes: Sequence[str] | None = None,
    ) -> AdminGrantRecord:
        existing: Final = self.admin_grants.get((issuer, subject))
        if existing is not None:
            return existing
        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        record: Final = AdminGrantRecord(
            grant_id=self._next_id("grant"),
            issuer=issuer,
            subject=subject,
            litellm_user_id=litellm_user_id,
            role="org_admin",
            scopes=tuple(scopes or ()),
            status="active",
            created_at=now,
            updated_at=now,
        )
        self.admin_grants[(issuer, subject)] = record
        return record

    async def create_mgmt_session(self, session: MgmtSessionCreate) -> MgmtSessionRecord:
        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        record: Final = MgmtSessionRecord(
            token_hash=session.token_hash,
            jti=session.jti,
            client_id=session.client_id,
            issuer=session.issuer,
            subject=session.subject,
            litellm_user_id=session.litellm_user_id,
            sid=session.sid,
            org_id=session.org_id,
            target_type=session.target_type,
            target_org_id=session.target_org_id,
            member_id=session.member_id,
            instance_id=session.instance_id,
            scopes=session.scopes,
            is_revocation_marker=session.is_revocation_marker,
            expires_at=session.expires_at,
            revoked_at=session.revoked_at,
            created_at=now,
        )
        self.sessions[session.token_hash] = record
        return record

    async def get_mgmt_session_by_token_hash(self, *, token_hash: str) -> MgmtSessionRecord | None:
        return self.sessions.get(token_hash)

    async def is_sid_revoked(self, *, issuer: str, subject: str, sid: str) -> bool:
        if (issuer, subject, sid) in self.revoked_sids:
            return True
        return any(
            row.issuer == issuer
            and row.subject == subject
            and row.sid == sid
            and (row.is_revocation_marker or row.revoked_at is not None)
            for row in self.sessions.values()
        )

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
        self.revoked_sids.add((issuer, subject, sid))
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.issuer == issuer and row.subject == subject and row.sid == sid and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        marker_hash: Final = sha256_hex(f"askpepio-revoked:{issuer}:{subject}:{sid}")
        if marker_hash not in self.sessions:
            self.sessions[marker_hash] = MgmtSessionRecord(
                token_hash=marker_hash,
                jti=marker_hash,
                client_id=client_id,
                issuer=issuer,
                subject=subject,
                litellm_user_id=litellm_user_id,
                sid=sid,
                scopes=(),
                is_revocation_marker=True,
                expires_at=marker_expires_at,
                revoked_at=now,
                created_at=now,
            )
        return updated

    async def revoke_sessions_for_user(self, *, litellm_user_id: str, now: datetime) -> int:
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.litellm_user_id == litellm_user_id and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        return updated

    async def revoke_sessions_for_user_org(self, *, litellm_user_id: str, org_id: str, now: datetime) -> int:
        updated = 0
        for key, row in tuple(self.sessions.items()):
            if row.litellm_user_id == litellm_user_id and row.org_id == org_id and row.revoked_at is None:
                self.sessions[key] = row.model_copy(update={"revoked_at": now})
                updated += 1
        return updated

    async def get_operation(
        self, *, caller: str, org_id: str, action: str, operation_id: str
    ) -> OperationRecord | None:
        return self.operations.get((caller, org_id, action, operation_id))

    async def find_operation_by_id_for_caller(
        self, *, operation_id: str, caller: str, org_id: str | None = None
    ) -> OperationRecord | None:
        for row in self.operations.values():
            if row.operation_id != operation_id or row.caller != caller:
                continue
            if org_id is not None and row.org_id != org_id:
                continue
            return row
        return None

    async def create_pending_operation(
        self,
        *,
        caller: str,
        org_id: str,
        action: str,
        operation_id: str,
        request_digest: str,
    ) -> tuple[OperationRecord, bool]:
        key: Final = (caller, org_id, action, operation_id)
        existing: Final = self.operations.get(key)
        if existing is not None:
            return existing, False
        now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
        record: Final = OperationRecord(
            id=self._next_id("op"),
            caller=caller,
            org_id=org_id,
            action=action,
            operation_id=operation_id,
            request_digest=request_digest,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self.operations[key] = record
        return record, True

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
        for key, row in tuple(self.operations.items()):
            if row.id == operation_pk:
                updated: Final = row.model_copy(
                    update={
                        "status": status,
                        "http_status": http_status,
                        "response_summary": response_summary,
                        "error_code": error_code,
                        "error_message": error_message,
                    }
                )
                self.operations[key] = updated
                return updated
        raise AssertionError(f"Unknown operation_pk {operation_pk}")

    async def get_organization(self, *, organization_id: str, include_budget: bool = True) -> OrganizationRecord | None:
        return self.organizations.get(organization_id)

    async def get_budget(self, *, budget_id: str) -> BudgetRecord | None:
        return None

    async def create_organization_with_budget(self, data: OrganizationCreateInput) -> OrganizationRecord:
        raise NotImplementedError

    async def update_organization_with_budget(self, data: OrganizationUpdateInput) -> OrganizationRecord:
        raise NotImplementedError

    async def get_team(self, *, team_id: str) -> TeamRecord | None:
        return None

    async def upsert_team(self, data: TeamUpsertInput) -> TeamRecord:
        raise NotImplementedError

    async def get_user(self, *, user_id: str) -> UserRecord | None:
        return None

    async def upsert_user(self, data: UserUpsertInput) -> UserRecord:
        raise NotImplementedError

    async def get_organization_membership(
        self, *, user_id: str, organization_id: str
    ) -> OrganizationMembershipRecord | None:
        return self.org_memberships.get((user_id, organization_id))

    async def upsert_organization_membership(
        self, *, user_id: str, organization_id: str, user_role: str
    ) -> OrganizationMembershipRecord:
        record: Final = OrganizationMembershipRecord(
            user_id=user_id,
            organization_id=organization_id,
            user_role=user_role,
        )
        self.org_memberships[(user_id, organization_id)] = record
        return record

    async def delete_organization_membership(self, *, user_id: str, organization_id: str) -> bool:
        return self.org_memberships.pop((user_id, organization_id), None) is not None

    async def upsert_team_membership(self, *, user_id: str, team_id: str) -> TeamMembershipRecord:
        raise NotImplementedError

    async def get_verification_token_by_hash(self, *, token: str) -> VerificationTokenRecord | None:
        return None

    async def get_verification_token_by_key_id_or_hash(self, *, identifier: str) -> VerificationTokenRecord | None:
        return None

    async def find_instance_tokens(
        self, *, organization_id: str, user_id: str, instance_id: str
    ) -> tuple[VerificationTokenRecord, ...]:
        return ()

    async def find_user_org_tokens(self, *, organization_id: str, user_id: str) -> tuple[VerificationTokenRecord, ...]:
        return ()

    async def create_verification_token(self, data: VerificationTokenCreateInput) -> VerificationTokenRecord:
        raise NotImplementedError

    async def update_verification_token(
        self, *, token: str, data: VerificationTokenUpdateInput
    ) -> VerificationTokenRecord:
        raise NotImplementedError

    async def soft_block_tokens(
        self,
        *,
        tokens: Sequence[str],
        metadata_updates_by_token: Mapping[str, Mapping[str, object]],
        updated_by: str,
    ) -> int:
        return 0

    async def get_instance_binding_by_key_id(self, *, key_id: str) -> InstanceKeyBindingRecord | None:
        return None

    async def get_current_instance_binding(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> InstanceKeyBindingRecord | None:
        return None

    async def list_instance_bindings(
        self, *, org_id: str, member_id: str, instance_id: str
    ) -> tuple[InstanceKeyBindingRecord, ...]:
        return ()

    async def create_instance_binding(self, data: InstanceKeyBindingCreateInput) -> InstanceKeyBindingRecord:
        raise NotImplementedError

    async def update_instance_binding(
        self, *, binding_id: str, data: InstanceKeyBindingUpdateInput
    ) -> InstanceKeyBindingRecord:
        raise NotImplementedError

    def member_key_transaction(self, user_id: str) -> nullcontext[InMemoryAskPepioStore]:
        return nullcontext(self)

    async def sync_member_shared_quota(self, data: MemberQuotaSyncInput) -> UserRecord:
        raise NotImplementedError

    async def query_organization_usage(self, query: UsageStoreQuery) -> UsageStoreResult:
        return UsageStoreResult(rows=(), has_more=False, has_unattributed_rows=False, report_calls=0, report_tokens=0)


def _generate_rsa_material(key_size: int = 3072) -> KeyMaterial:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    public_key: Final = private_key.public_key()
    public_pem: Final = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return KeyMaterial(private_key=private_key, public_key=public_key, public_pem=public_pem)


@pytest.fixture(scope="module")
def rsa_materials() -> tuple[KeyMaterial, KeyMaterial, KeyMaterial]:
    return (
        _generate_rsa_material(3072),
        _generate_rsa_material(3072),
        _generate_rsa_material(3072),
    )


@pytest.fixture()
def key_bundle(tmp_path: Path, rsa_materials: tuple[KeyMaterial, KeyMaterial, KeyMaterial]) -> KeyBundle:
    console_mat, provision_mat, rogue_mat = rsa_materials
    key_dir: Final = tmp_path / "askpepio_keys"
    key_dir.mkdir()
    (key_dir / f"{CONSOLE_KID}.pem").write_bytes(console_mat.public_pem)
    (key_dir / f"{PROVISION_KID}.pem").write_bytes(provision_mat.public_pem)
    return KeyBundle(console=console_mat, provision=provision_mat, rogue=rogue_mat, key_dir=key_dir)


def _make_config(key_bundle: KeyBundle, *, enabled: bool = True) -> AskPepioConfig:
    return load_askpepio_config(
        {
            "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true" if enabled else "false",
            "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
            "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
            "ASKPEPIO_CONSOLE_KIDS": CONSOLE_KID,
            "ASKPEPIO_PROVISION_KIDS": PROVISION_KID,
        },
        load_keys=True,
    )


def _sign_rs256(
    *,
    key: rsa.RSAPrivateKey,
    kid: str,
    typ: str,
    claims: Mapping[str, object],
    extra_headers: Mapping[str, object] | None = None,
) -> str:
    headers: dict[str, object] = {"typ": typ, "kid": kid}
    if extra_headers:
        headers.update(extra_headers)
    return jwt.encode(dict(claims), key, algorithm="RS256", headers=headers)


def _console_client_claims(now: float = BASE_NOW, *, jti: str | None = None) -> dict[str, object]:
    iat: Final = int(now)
    return {
        "iss": "askpepio-console",
        "sub": "askpepio-console",
        "aud": "litellm-askpepio-token",
        "iat": iat,
        "exp": iat + 60,
        "jti": jti or secrets.token_hex(12),
    }


def _admin_subject_claims(
    now: float = BASE_NOW,
    *,
    sub: str = ADMIN_ID,
    sid: str = "sid-001",
    scope: str = "org.update",
    org_id: str | None = ORG_ID,
    target_type: str | None = None,
    target_org_id: str | None = None,
    jti: str | None = None,
) -> dict[str, object]:
    iat: Final = int(now)
    claims: dict[str, object] = {
        "iss": TRUSTED_ISSUER,
        "sub": sub,
        "aud": "litellm-askpepio-exchange",
        "client_id": "askpepio-console",
        "sid": sid,
        "scope": scope,
        "iat": iat,
        "exp": iat + 60,
        "jti": jti or secrets.token_hex(12),
    }
    if org_id is not None:
        claims["org_id"] = org_id
    if target_type is not None:
        claims["target_type"] = target_type
    if target_org_id is not None:
        claims["target_org_id"] = target_org_id
    return claims


def _provision_client_claims(
    now: float = BASE_NOW,
    *,
    org_id: str = ORG_ID,
    member_id: str = MEMBER_ID,
    instance_id: str | None = INSTANCE_ID,
    scope: str = "member.provision key.provision key.inspect",
    jti: str | None = None,
) -> dict[str, object]:
    iat: Final = int(now)
    claims: dict[str, object] = {
        "iss": "askpepio-provision",
        "sub": "askpepio-provision",
        "aud": "litellm-askpepio-token",
        "org_id": org_id,
        "member_id": member_id,
        "scope": scope,
        "iat": iat,
        "exp": iat + 60,
        "jti": jti or secrets.token_hex(12),
    }
    if instance_id is not None:
        claims["instance_id"] = instance_id
    return claims


def _revoke_client_claims(
    now: float = BASE_NOW,
    *,
    admin_id: str = ADMIN_ID,
    sid: str = "sid-001",
    action: str = "session.revoke",
    jti: str | None = None,
) -> dict[str, object]:
    iat: Final = int(now)
    return {
        "iss": "askpepio-console",
        "sub": "askpepio-console",
        "aud": "litellm-askpepio-revoke",
        "admin_id": admin_id,
        "sid": sid,
        "action": action,
        "iat": iat,
        "exp": iat + 60,
        "jti": jti or secrets.token_hex(12),
    }


def _make_org(
    org_id: str = ORG_ID,
    *,
    status: str = "active",
    provision_enabled: bool = True,
) -> OrganizationRecord:
    return OrganizationRecord(
        organization_id=org_id,
        organization_alias="Test Org",
        budget_id="budget-1",
        metadata={"askpepio_status": status, "askpepio_provision_enabled": provision_enabled},
    )


def _make_grant(
    *,
    subject: str = ADMIN_ID,
    role: Literal["platform_admin", "org_admin"] = "platform_admin",
    scopes: tuple[str, ...] = ("org.create", "org.update", "team.manage", "org_admin.assign"),
    status: AdminGrantStatus = "active",
    litellm_user_id: str | None = None,
) -> AdminGrantRecord:
    now: Final = datetime.fromtimestamp(BASE_NOW, tz=timezone.utc)
    return AdminGrantRecord(
        grant_id="grant-1",
        issuer=TRUSTED_ISSUER,
        subject=subject,
        litellm_user_id=litellm_user_id or f"admin/{subject}",
        role=role,
        scopes=scopes,
        status=status,
        created_at=now,
        updated_at=now,
    )


@dataclass
class AuthHarness:
    config: AskPepioConfig
    keys: KeyBundle
    clock: FakeClock
    replay_store: InMemoryReplayStore
    store: InMemoryAskPepioStore
    verifier: AskPepioJwtVerifier
    service: AskPepioAuthService


@pytest.fixture()
def auth_harness(key_bundle: KeyBundle) -> AuthHarness:
    config: Final = _make_config(key_bundle, enabled=True)
    clock: Final = FakeClock(BASE_NOW)
    replay_store: Final = InMemoryReplayStore()
    store: Final = InMemoryAskPepioStore()
    verifier: Final = AskPepioJwtVerifier(config=config, replay_store=replay_store, clock=clock)
    service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)
    return AuthHarness(
        config=config,
        keys=key_bundle,
        clock=clock,
        replay_store=replay_store,
        store=store,
        verifier=verifier,
        service=service,
    )


class TestAskPepioConfigLoader:
    def test_loads_valid_rsa_3072_pems_and_defaults(self, key_bundle: KeyBundle) -> None:
        template_id: Final = "tpl-" + secrets.token_hex(8)
        config: Final = load_askpepio_config(
            {
                "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER + "/",
                "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                "ASKPEPIO_TEMPLATE_KEY_ID": template_id,
            }
        )
        assert config.enabled is True
        assert config.trusted_issuer == TRUSTED_ISSUER + "/"
        assert config.jwt_algorithm == "RS256"
        assert config.assertion_ttl_seconds == 60
        assert config.access_token_ttl_seconds == 600
        assert config.clock_skew_seconds == 10
        assert CONSOLE_KID in config.console_public_keys
        assert PROVISION_KID in config.provision_public_keys
        assert config.console_public_keys[CONSOLE_KID].key_size == 3072
        assert config.require_template_key_id() == template_id

    def test_rejects_missing_directory_and_missing_kid_pem(self, key_bundle: KeyBundle, tmp_path: Path) -> None:
        with pytest.raises(AskPepioConfigError, match="does not exist"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(tmp_path / "missing_dir"),
                }
            )
        with pytest.raises(AskPepioConfigError, match="Missing public key file"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": "missing-kid",
                }
            )

    def test_rejects_non_rsa_and_small_rsa_keys_and_malformed_pem(self, key_bundle: KeyBundle) -> None:
        ec_pem: Final = (
            ec.generate_private_key(ec.SECP256R1())
            .public_key()
            .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        )
        (key_bundle.key_dir / "ec-kid.pem").write_bytes(ec_pem)
        with pytest.raises(AskPepioConfigError, match="must be RSA"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": "ec-kid",
                }
            )

        small_rsa: Final = _generate_rsa_material(1024)
        (key_bundle.key_dir / "small-kid.pem").write_bytes(small_rsa.public_pem)
        with pytest.raises(AskPepioConfigError, match="minimum required is 2048"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": "small-kid",
                }
            )

        (key_bundle.key_dir / "corrupt-kid.pem").write_bytes(b"not-a-valid-pem")
        with pytest.raises(AskPepioConfigError, match="Failed to parse PEM"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": "corrupt-kid",
                }
            )

    @pytest.mark.parametrize("bad_kid", ("../escape", "sub/kid", ".", "..", "kid with space", "bad$kid"))
    def test_rejects_path_traversal_and_disallowed_kid_characters(self, key_bundle: KeyBundle, bad_kid: str) -> None:
        with pytest.raises(AskPepioConfigError, match="Invalid AskPepio kid"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": bad_kid,
                }
            )

    def test_rejects_symlink_escaping_public_key_dir(self, key_bundle: KeyBundle, tmp_path: Path) -> None:
        outside_pem: Final = tmp_path / "outside.pem"
        outside_pem.write_bytes(key_bundle.console.public_pem)
        symlink_path: Final = key_bundle.key_dir / "linked-kid.pem"
        symlink_path.symlink_to(outside_pem)
        with pytest.raises(AskPepioConfigError, match="escapes ASKPEPIO_PUBLIC_KEY_DIR"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": "linked-kid",
                }
            )

    def test_rejects_overlapping_kids_invalid_algorithm_missing_issuer_and_plaintext_template(
        self, key_bundle: KeyBundle
    ) -> None:
        with pytest.raises(AskPepioConfigError, match="must be disjoint"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_TRUSTED_ISSUER": TRUSTED_ISSUER,
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                    "ASKPEPIO_CONSOLE_KIDS": CONSOLE_KID,
                    "ASKPEPIO_PROVISION_KIDS": CONSOLE_KID,
                }
            )

        with pytest.raises(AskPepioConfigError, match="ASKPEPIO_JWT_ALGORITHM must be 'RS256'"):
            load_askpepio_config({"ASKPEPIO_JWT_ALGORITHM": "HS256"})

        with pytest.raises(AskPepioConfigError, match="ASKPEPIO_TRUSTED_ISSUER is required"):
            load_askpepio_config(
                {
                    "ASKPEPIO_TOKEN_EXCHANGE_ENABLED": "true",
                    "ASKPEPIO_PUBLIC_KEY_DIR": str(key_bundle.key_dir),
                }
            )

        plaintext_secret: Final = "sk-" + secrets.token_hex(12)
        with pytest.raises(AskPepioConfigError, match="must not start with 'sk-'"):
            load_askpepio_config({"ASKPEPIO_TEMPLATE_KEY_ID": plaintext_secret})


class TestAskPepioJwtVerifier:
    async def test_rejects_non_rs256_algorithms_and_forbidden_headers(self, auth_harness: AuthHarness) -> None:
        claims: Final = _console_client_claims()
        hmac_secret: Final = secrets.token_hex(32)
        hs256_token: Final = jwt.encode(
            claims,
            hmac_secret,
            algorithm="HS256",
            headers={"typ": CONSOLE_CLIENT_ASSERTION_TYP, "kid": CONSOLE_KID},
        )
        none_token: Final = jwt.encode(
            claims,
            key=None,
            algorithm="none",
            headers={"typ": CONSOLE_CLIENT_ASSERTION_TYP, "kid": CONSOLE_KID},
        )
        for bad_token in (hs256_token, none_token):
            with pytest.raises(AskPepioAuthError) as exc_info:
                await auth_harness.verifier.verify_console_client_assertion(bad_token)
            assert exc_info.value.status_code == 400
            assert exc_info.value.error == "invalid_grant"

        for forbidden_key in ("jku", "x5u", "jwk", "x5c"):
            header_val: object = "https://attacker.invalid/jwks.json" if forbidden_key in ("jku", "x5u") else {}
            poisoned: Final = _sign_rs256(
                key=auth_harness.keys.console.private_key,
                kid=CONSOLE_KID,
                typ=CONSOLE_CLIENT_ASSERTION_TYP,
                claims=claims,
                extra_headers={forbidden_key: header_val},
            )
            with pytest.raises(AskPepioAuthError) as exc_info:
                await auth_harness.verifier.verify_console_client_assertion(poisoned)
            assert exc_info.value.status_code == 400
            assert exc_info.value.error == "invalid_grant"

    async def test_rejects_cross_client_kid_rogue_signature_and_header_typ(self, auth_harness: AuthHarness) -> None:
        cross_console: Final = _sign_rs256(
            key=auth_harness.keys.provision.private_key,
            kid=PROVISION_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_console_client_claims(),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_console_client_assertion(cross_console)
        assert exc_info.value.status_code == 400

        cross_provision: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_provision_client_claims(),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_provision_client_assertion(cross_provision)
        assert exc_info.value.status_code == 400

        rogue_signed: Final = _sign_rs256(
            key=auth_harness.keys.rogue.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_console_client_claims(),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_console_client_assertion(rogue_signed)
        assert exc_info.value.status_code == 400

        wrong_typ: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=ADMIN_SUBJECT_TOKEN_TYP,
            claims=_console_client_claims(),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_console_client_assertion(wrong_typ)
        assert exc_info.value.status_code == 400

    async def test_rejects_wrong_iss_aud_missing_jti_and_target_claims(self, auth_harness: AuthHarness) -> None:
        bad_iss: Final = _admin_subject_claims()
        bad_iss["iss"] = "https://untrusted.example.invalid"
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_admin_subject_token(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=ADMIN_SUBJECT_TOKEN_TYP,
                    claims=bad_iss,
                )
            )

        bad_aud: Final = _console_client_claims()
        bad_aud["aud"] = "wrong-audience"
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_console_client_assertion(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=bad_aud,
                )
            )

        no_jti: Final = _console_client_claims()
        del no_jti["jti"]
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_console_client_assertion(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=no_jti,
                )
            )

        no_target: Final = _admin_subject_claims(org_id=None)
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_admin_subject_token(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=ADMIN_SUBJECT_TOKEN_TYP,
                    claims=no_target,
                )
            )

        missing_instance: Final = _provision_client_claims(instance_id=None, scope="key.provision")
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_provision_client_assertion(
                _sign_rs256(
                    key=auth_harness.keys.provision.private_key,
                    kid=PROVISION_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=missing_instance,
                )
            )

        bad_revoke_action: Final = _revoke_client_claims(action="session.other")
        with pytest.raises(AskPepioAuthError):
            await auth_harness.verifier.verify_revoke_client_assertion(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=REVOKE_CLIENT_ASSERTION_TYP,
                    claims=bad_revoke_action,
                )
            )

    async def test_time_skew_ttl_and_jti_replay_enforcement(self, auth_harness: AuthHarness) -> None:
        # 1. Lifetime > 60s must be rejected even if exp falls inside clock skew.
        long_ttl_claims: Final = _console_client_claims()
        long_ttl_claims["exp"] = int(BASE_NOW) + 61
        long_ttl_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=long_ttl_claims,
        )
        with pytest.raises(AskPepioAuthError, match="lifetime exceeds"):
            await auth_harness.verifier.verify_console_client_assertion(long_ttl_token)

        # 2. Future iat beyond clock skew (10s) must be rejected; within skew accepted.
        future_claims: Final = _console_client_claims(now=BASE_NOW + 11)
        future_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=future_claims,
        )
        with pytest.raises(AskPepioAuthError, match="future"):
            await auth_harness.verifier.verify_console_client_assertion(future_token)

        within_skew_future: Final = _console_client_claims(now=BASE_NOW + 10)
        verified_skew: Final = await auth_harness.verifier.verify_console_client_assertion(
            _sign_rs256(
                key=auth_harness.keys.console.private_key,
                kid=CONSOLE_KID,
                typ=CONSOLE_CLIENT_ASSERTION_TYP,
                claims=within_skew_future,
            )
        )
        assert verified_skew.jti == within_skew_future["jti"]
        skew_cache_key: Final = build_jti_cache_key(
            client_id="askpepio-console",
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            jti=str(within_skew_future["jti"]),
        )
        assert auth_harness.replay_store.ttls[skew_cache_key] == 80

        # 3. Expired beyond skew (exp <= now - 10) rejected; within skew accepted.
        expired_claims: Final = _console_client_claims(now=BASE_NOW - 70)
        with pytest.raises(AskPepioAuthError, match="expired"):
            await auth_harness.verifier.verify_console_client_assertion(
                _sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=expired_claims,
                )
            )

        # 4. Replay of same jti fails with 400 invalid_grant; store records ttl = 60 + 10 = 70s.
        replay_claims: Final = _console_client_claims(jti="replay-jti-001")
        replay_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=replay_claims,
        )
        await auth_harness.verifier.verify_console_client_assertion(replay_token)
        replay_cache_key: Final = build_jti_cache_key(
            client_id="askpepio-console",
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            jti="replay-jti-001",
        )
        assert auth_harness.replay_store.ttls[replay_cache_key] == 70

        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_console_client_assertion(replay_token)
        assert exc_info.value.status_code == 400
        assert exc_info.value.error == "invalid_grant"

    async def test_replay_store_unavailable_fails_closed_with_503(self, auth_harness: AuthHarness) -> None:
        auth_harness.replay_store.unavailable = True
        token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_console_client_claims(),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.verifier.verify_console_client_assertion(token)
        assert exc_info.value.status_code == 503
        assert exc_info.value.error == "service_unavailable"

    async def test_redis_replay_store_wraps_exceptions_and_returns_nx_result(self) -> None:
        class FakeRedisCache:
            def __init__(self, *, should_raise: bool = False) -> None:
                self._keys: set[str] = set()
                self._should_raise: Final = should_raise

            async def async_set_cache(
                self,
                key: str | None,
                value: object,
                *,
                nx: bool = False,
                ttl: int | None = None,
            ) -> object:
                if self._should_raise:
                    raise ConnectionError("redis down")
                assert key is not None and nx is True and ttl == 70
                if key in self._keys:
                    return False
                self._keys.add(key)
                return True

        healthy: Final = RedisReplayStore(FakeRedisCache())
        assert await healthy.claim_jti("k1", 70) is True
        assert await healthy.claim_jti("k1", 70) is False

        broken: Final = RedisReplayStore(FakeRedisCache(should_raise=True))
        with pytest.raises(ReplayStoreUnavailableError, match="Redis replay guard failed"):
            await broken.claim_jti("k2", 70)

        unconfigured: Final = RedisReplayStore(None)
        with pytest.raises(ReplayStoreUnavailableError, match="not configured"):
            await unconfigured.claim_jti("k3", 70)

        class SwallowingRedisCache:
            async def async_set_cache(
                self,
                key: str | None,
                value: object,
                *,
                nx: bool = False,
                ttl: int | None = None,
            ) -> object:
                _swallowed_redis_failures.set(_swallowed_redis_failures.get() + 1)
                return None

        swallowing: Final = RedisReplayStore(SwallowingRedisCache())
        with pytest.raises(ReplayStoreUnavailableError, match="during async_set_cache"):
            await swallowing.claim_jti("k4", 70)


class TestAskPepioTokenExchangeAndRevocation:
    async def test_token_exchange_platform_scope_stores_sha256_and_authenticates_bearer(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(
            scopes=("org.create", "org.update"),
        )
        client_assertion: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_console_client_claims(),
        )
        subject_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=ADMIN_SUBJECT_TOKEN_TYP,
            claims=_admin_subject_claims(
                scope="org.create",
                org_id=None,
                target_type="platform",
                target_org_id=ORG_ID,
            ),
        )
        response: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                client_id="askpepio-console",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=client_assertion,
                subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                subject_token=subject_token,
                audience="litellm-askpepio-management",
                scope="org.create",
            )
        )
        assert response.token_type == "Bearer"
        assert response.issued_token_type == ISSUED_TOKEN_TYPE_ACCESS_TOKEN
        assert response.expires_in == 600
        assert response.scope == "org.create"

        token_digest: Final = sha256_hex(response.access_token)
        assert response.access_token not in auth_harness.store.sessions
        stored: Final = auth_harness.store.sessions[token_digest]
        assert stored.expires_at.timestamp() == BASE_NOW + response.expires_in
        assert stored.litellm_user_id == f"admin/{ADMIN_ID}"
        assert stored.target_type == "platform"
        assert stored.target_org_id == ORG_ID

        caller: Final = await auth_harness.service.authenticate_bearer(
            f"Bearer {response.access_token}",
            required_scopes=("org.create",),
            org_id=ORG_ID,
        )
        assert caller.litellm_user_id == f"admin/{ADMIN_ID}"
        assert caller.target_org_id == ORG_ID

        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {response.access_token}",
                required_scopes=("org.create",),
                org_id=OTHER_ORG_ID,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.error == "forbidden"

    async def test_client_credentials_succeeds_without_admin_grant_and_enforces_bindings(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID, status="active", provision_enabled=True)
        assertion: Final = _sign_rs256(
            key=auth_harness.keys.provision.private_key,
            kid=PROVISION_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_provision_client_claims(scope="member.provision key.provision"),
        )
        response: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_CLIENT_CREDENTIALS,
                client_id="askpepio-provision",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=assertion,
                scope="member.provision key.provision",
            )
        )
        assert response.expires_in == 600
        caller: Final = await auth_harness.service.authenticate_bearer(
            f"Bearer {response.access_token}",
            required_scopes=("key.provision",),
            org_id=ORG_ID,
            member_id=MEMBER_ID,
            instance_id=INSTANCE_ID,
            require_active_org_for_provision=True,
        )
        assert caller.client_id == "askpepio-provision"
        assert caller.org_id == ORG_ID
        assert caller.member_id == MEMBER_ID
        assert caller.instance_id == INSTANCE_ID

        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {response.access_token}",
                required_scopes=("key.provision",),
                org_id=ORG_ID,
                member_id="other-member",
                instance_id=INSTANCE_ID,
            )
        assert exc_info.value.status_code == 403

    async def test_rejects_client_grant_crossovers_and_subject_token_on_client_credentials(
        self, auth_harness: AuthHarness
    ) -> None:
        provision_assertion: Final = _sign_rs256(
            key=auth_harness.keys.provision.private_key,
            kid=PROVISION_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_provision_client_claims(),
        )
        subject_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=ADMIN_SUBJECT_TOKEN_TYP,
            claims=_admin_subject_claims(scope="member.provision"),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-provision",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=provision_assertion,
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=subject_token,
                    audience="litellm-askpepio-management",
                    scope="member.provision",
                )
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.error == "invalid_client"

        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_CLIENT_CREDENTIALS,
                    client_id="askpepio-provision",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=provision_assertion,
                    subject_token=subject_token,
                    scope="member.provision",
                )
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error == "invalid_request"

    @pytest.mark.parametrize(
        "forbidden_scope",
        ("platform_admin.manage", "proxy_admin", "master", "root", "member.provision"),
    )
    async def test_token_exchange_rejects_forbidden_or_provision_scopes(
        self, auth_harness: AuthHarness, forbidden_scope: str
    ) -> None:
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant()
        client_assertion: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_console_client_claims(),
        )
        subject_token: Final = _sign_rs256(
            key=auth_harness.keys.console.private_key,
            kid=CONSOLE_KID,
            typ=ADMIN_SUBJECT_TOKEN_TYP,
            claims=_admin_subject_claims(scope=forbidden_scope),
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=client_assertion,
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=subject_token,
                    audience="litellm-askpepio-management",
                    scope=forbidden_scope,
                )
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error == "invalid_scope"

    async def test_token_exchange_enforces_admin_grant_org_membership_and_org_status(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID)

        async def _exchange_for(scope: str) -> str:
            res: Final = await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=CONSOLE_CLIENT_ASSERTION_TYP,
                        claims=_console_client_claims(),
                    ),
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=ADMIN_SUBJECT_TOKEN_TYP,
                        claims=_admin_subject_claims(scope=scope),
                    ),
                    audience="litellm-askpepio-management",
                    scope=scope,
                )
            )
            return res.access_token

        # 1. Missing AdminGrant -> 403 forbidden
        with pytest.raises(AskPepioAuthError) as exc_info:
            await _exchange_for("usage.read")
        assert exc_info.value.status_code == 403

        # 2. Disabled AdminGrant -> 403 forbidden
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(status="disabled")
        with pytest.raises(AskPepioAuthError) as exc_info:
            await _exchange_for("usage.read")
        assert exc_info.value.status_code == 403

        # 3. Non-admin prefix mapping ("root") -> 403 forbidden
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(
            status="active", litellm_user_id="root"
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await _exchange_for("org.update")
        assert exc_info.value.status_code == 403

        # 4. Active org_admin grant without OrganizationMembership -> 403 forbidden
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(
            role="org_admin", scopes=(), status="active"
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await _exchange_for("usage.read")
        assert exc_info.value.status_code == 403

        # 5. Active org_admin grant + org_admin membership authorizes usage.read, member.manage, instance.manage
        await auth_harness.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_ID}",
            organization_id=ORG_ID,
            user_role="org_admin",
        )
        token: Final = await _exchange_for("usage.read member.manage")
        caller: Final = await auth_harness.service.authenticate_bearer(
            f"Bearer {token}",
            required_scopes=("usage.read",),
            org_id=ORG_ID,
        )
        assert caller.org_id == ORG_ID
        with pytest.raises(AskPepioAuthError) as denied:
            await _exchange_for("cost.read")
        assert denied.value.status_code == 403
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(
            role="org_admin", scopes=("cost.read",), status="active"
        )
        billing: Final = await _exchange_for("cost.read")
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(
            role="org_admin", scopes=(), status="active"
        )
        with pytest.raises(AskPepioAuthError) as revoked:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {billing}", required_scopes=("cost.read",), org_id=ORG_ID
            )
        assert revoked.value.status_code == 403

    @pytest.mark.parametrize(
        ("status", "provision_enabled"),
        (("disabled", True), ("active", False)),
    )
    async def test_client_credentials_rejects_disabled_org_or_provision_disabled(
        self, auth_harness: AuthHarness, status: str, provision_enabled: bool
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID, status=status, provision_enabled=provision_enabled)
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_CLIENT_CREDENTIALS,
                    client_id="askpepio-provision",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=auth_harness.keys.provision.private_key,
                        kid=PROVISION_KID,
                        typ=CONSOLE_CLIENT_ASSERTION_TYP,
                        claims=_provision_client_claims(instance_id=None, scope="member.provision"),
                    ),
                    scope="member.provision",
                )
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.error == "organization_disabled"

    async def test_session_revocation_invalidates_active_tokens_and_blocks_unused_assertions(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID)
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(scopes=("org.update",))

        first_exchange: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                client_id="askpepio-console",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=_console_client_claims(),
                ),
                subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                subject_token=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=ADMIN_SUBJECT_TOKEN_TYP,
                    claims=_admin_subject_claims(sid="sid-revoke-me", scope="org.update"),
                ),
                audience="litellm-askpepio-management",
                scope="org.update",
            )
        )

        # Revoke twice (idempotent)
        for _ in range(2):
            await auth_harness.service.revoke_session(
                SessionRevokeForm(
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=REVOKE_CLIENT_ASSERTION_TYP,
                        claims=_revoke_client_claims(sid="sid-revoke-me"),
                    ),
                )
            )

        # Active bearer token now returns 401 token_revoked (distinct from token_expired)
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {first_exchange.access_token}",
                required_scopes=("org.update",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.error == "token_revoked"

        # Unused assertion carrying the revoked sid is blocked at /token
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=CONSOLE_CLIENT_ASSERTION_TYP,
                        claims=_console_client_claims(),
                    ),
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=ADMIN_SUBJECT_TOKEN_TYP,
                        claims=_admin_subject_claims(sid="sid-revoke-me", scope="org.update"),
                    ),
                    audience="litellm-askpepio-management",
                    scope="org.update",
                )
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error == "invalid_grant"
        assert exc_info.value.description == "session_revoked"


class TestBearerLiveDbAndMasterKeyChecks:
    async def test_bearer_distinguishes_invalid_revoked_expired_and_live_db_changes(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID)
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(scopes=("org.update",))
        await auth_harness.store.upsert_organization_membership(
            user_id=f"admin/{ADMIN_ID}",
            organization_id=ORG_ID,
            user_role="org_admin",
        )

        # Unknown / missing bearer -> 401 invalid_token
        for header in (None, "Basic abc", "Bearer unknown-token-value"):
            with pytest.raises(AskPepioAuthError) as exc_info:
                await auth_harness.service.authenticate_bearer(header, required_scopes=("org.update",))
            assert exc_info.value.status_code == 401
            assert exc_info.value.error == "invalid_token"

        res: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                client_id="askpepio-console",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=_console_client_claims(),
                ),
                subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                subject_token=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=ADMIN_SUBJECT_TOKEN_TYP,
                    claims=_admin_subject_claims(scope="org.update usage.read"),
                ),
                audience="litellm-askpepio-management",
                scope="org.update usage.read",
            )
        )

        # Insufficient scope -> 403 insufficient_scope
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {res.access_token}",
                required_scopes=("team.manage",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.error == "insufficient_scope"

        # Live DB revocation of org_admin membership immediately blocks usage.read
        await auth_harness.store.delete_organization_membership(user_id=f"admin/{ADMIN_ID}", organization_id=ORG_ID)
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {res.access_token}",
                required_scopes=("usage.read",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 403

        # Live DB narrowing of AdminGrant scopes immediately blocks org.update
        await auth_harness.store.upsert_platform_admin_grant(
            issuer=TRUSTED_ISSUER,
            subject=ADMIN_ID,
            litellm_user_id=f"admin/{ADMIN_ID}",
            scopes=(),
            status="active",
        )
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {res.access_token}",
                required_scopes=("org.update",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.error == "insufficient_scope"

        auth_harness.clock.advance(res.expires_in)
        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {res.access_token}",
                required_scopes=("org.update",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.error == "token_expired"

    def test_verify_master_key_fails_closed_when_unset_and_validates_exact_secret(self) -> None:
        master: Final = "mk-" + secrets.token_hex(16)
        verify_master_key(f"Bearer {master}", expected_master_key=master)

        for unset in (None, "", "   "):
            with pytest.raises(AskPepioAuthError) as exc_info:
                verify_master_key(f"Bearer {master}", expected_master_key=unset)
            assert exc_info.value.status_code == 401

        with pytest.raises(AskPepioAuthError) as exc_info:
            verify_master_key("Bearer wrong-" + secrets.token_hex(8), expected_master_key=master)
        assert exc_info.value.status_code == 401


class TestOperationCoordinator:
    async def test_idempotency_replay_conflict_and_caller_scoping(self, auth_harness: AuthHarness) -> None:
        coordinator: Final = OperationCoordinator(auth_harness.store)
        caller_a: Final = auth_harness.service.authenticate_bearer
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID)
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(scopes=("org.update",))
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, "other-admin")] = _make_grant(
            subject="other-admin", scopes=("org.update",)
        )

        async def _issue_for(subject: str) -> str:
            res: Final = await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=CONSOLE_CLIENT_ASSERTION_TYP,
                        claims=_console_client_claims(),
                    ),
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=_sign_rs256(
                        key=auth_harness.keys.console.private_key,
                        kid=CONSOLE_KID,
                        typ=ADMIN_SUBJECT_TOKEN_TYP,
                        claims=_admin_subject_claims(sub=subject, scope="org.update"),
                    ),
                    audience="litellm-askpepio-management",
                    scope="org.update",
                )
            )
            return res.access_token

        tok_a: Final = await _issue_for(ADMIN_ID)
        tok_b: Final = await _issue_for("other-admin")
        ident_a: Final = await caller_a(f"Bearer {tok_a}", required_scopes=("org.update",), org_id=ORG_ID)
        ident_b: Final = await caller_a(f"Bearer {tok_b}", required_scopes=("org.update",), org_id=ORG_ID)

        digest_1: Final = compute_request_digest(MappingProxyType({"organization_alias": "Org One"}))
        digest_2: Final = compute_request_digest(MappingProxyType({"organization_alias": "Org Two"}))

        start: Final = await coordinator.begin_operation(
            caller=ident_a,
            org_id=ORG_ID,
            action="org.update",
            operation_id="op-123",
            request_digest=digest_1,
        )
        assert start.is_replay is False

        # Pending operation rejects duplicate in-flight key with 409 operation_in_progress
        with pytest.raises(AskPepioAuthError) as exc_info:
            await coordinator.begin_operation(
                caller=ident_a,
                org_id=ORG_ID,
                action="org.update",
                operation_id="op-123",
                request_digest=digest_1,
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.error == "operation_in_progress"

        await coordinator.complete_success(
            operation_pk=start.record.id,
            http_status=200,
            response_summary={"organization_id": ORG_ID, "version": 1},
        )

        replay: Final = await coordinator.begin_operation(
            caller=ident_a,
            org_id=ORG_ID,
            action="org.update",
            operation_id="op-123",
            request_digest=digest_1,
        )
        assert replay.is_replay is True
        assert replay.record.http_status == 200

        with pytest.raises(AskPepioAuthError) as exc_info:
            await coordinator.begin_operation(
                caller=ident_a,
                org_id=ORG_ID,
                action="org.update",
                operation_id="op-123",
                request_digest=digest_2,
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.error == "idempotency_conflict"

        status_a: Final = await coordinator.get_operation_status(operation_id="op-123", caller=ident_a)
        assert status_a.status == "succeeded"

        with pytest.raises(AskPepioAuthError) as exc_info:
            await coordinator.get_operation_status(operation_id="op-123", caller=ident_b)
        assert exc_info.value.status_code == 404


class TestSidRevocationToctouAndLiveBearerChecks:
    async def test_token_exchange_toctou_sid_revocation_revokes_new_session_and_rejects(
        self, key_bundle: KeyBundle
    ) -> None:
        class RacingSidStore(InMemoryAskPepioStore):
            async def create_mgmt_session(self, session: MgmtSessionCreate) -> MgmtSessionRecord:
                created: Final = await super().create_mgmt_session(session)
                self.revoked_sids.add((session.issuer, session.subject, session.sid))
                return created

        config: Final = _make_config(key_bundle, enabled=True)
        clock: Final = FakeClock(BASE_NOW)
        replay_store: Final = InMemoryReplayStore()
        store: Final = RacingSidStore()
        verifier: Final = AskPepioJwtVerifier(config=config, replay_store=replay_store, clock=clock)
        service: Final = AskPepioAuthService(config=config, verifier=verifier, store=store, clock=clock)

        store.organizations[ORG_ID] = _make_org(ORG_ID)
        store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(scopes=("org.update",))

        with pytest.raises(AskPepioAuthError) as exc_info:
            await service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                    client_id="askpepio-console",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=_sign_rs256(
                        key=key_bundle.console.private_key,
                        kid=CONSOLE_KID,
                        typ=CONSOLE_CLIENT_ASSERTION_TYP,
                        claims=_console_client_claims(),
                    ),
                    subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                    subject_token=_sign_rs256(
                        key=key_bundle.console.private_key,
                        kid=CONSOLE_KID,
                        typ=ADMIN_SUBJECT_TOKEN_TYP,
                        claims=_admin_subject_claims(sid="sid-race", scope="org.update"),
                    ),
                    audience="litellm-askpepio-management",
                    scope="org.update",
                )
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error == "invalid_grant"
        assert exc_info.value.description == "session_revoked"
        issued_rows: Final = [row for row in store.sessions.values() if not row.is_revocation_marker]
        assert len(issued_rows) == 1
        assert issued_rows[0].revoked_at is not None

    async def test_authenticate_bearer_checks_live_is_sid_revoked_even_if_row_unmarked(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID)
        auth_harness.store.admin_grants[(TRUSTED_ISSUER, ADMIN_ID)] = _make_grant(scopes=("org.update",))

        res: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_TOKEN_EXCHANGE,
                client_id="askpepio-console",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=CONSOLE_CLIENT_ASSERTION_TYP,
                    claims=_console_client_claims(),
                ),
                subject_token_type=SUBJECT_TOKEN_TYPE_JWT,
                subject_token=_sign_rs256(
                    key=auth_harness.keys.console.private_key,
                    kid=CONSOLE_KID,
                    typ=ADMIN_SUBJECT_TOKEN_TYP,
                    claims=_admin_subject_claims(sid="sid-live-check", scope="org.update"),
                ),
                audience="litellm-askpepio-management",
                scope="org.update",
            )
        )
        auth_harness.store.revoked_sids.add((TRUSTED_ISSUER, ADMIN_ID, "sid-live-check"))

        with pytest.raises(AskPepioAuthError) as exc_info:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {res.access_token}",
                required_scopes=("org.update",),
                org_id=ORG_ID,
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.error == "token_revoked"


class TestProvisionKeyStatusScope:
    async def test_provision_key_status_requires_instance_id_and_enforces_instance_isolation(
        self, auth_harness: AuthHarness
    ) -> None:
        auth_harness.store.organizations[ORG_ID] = _make_org(ORG_ID, status="disabled", provision_enabled=False)

        missing_instance_jwt: Final = _sign_rs256(
            key=auth_harness.keys.provision.private_key,
            kid=PROVISION_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_provision_client_claims(instance_id=None, scope="key.status"),
        )
        with pytest.raises(AskPepioAuthError) as missing_exc:
            await auth_harness.service.exchange_token(
                TokenExchangeForm(
                    grant_type=GRANT_TYPE_CLIENT_CREDENTIALS,
                    client_id="askpepio-provision",
                    client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                    client_assertion=missing_instance_jwt,
                    scope="key.status",
                )
            )
        assert missing_exc.value.status_code == 400
        assert missing_exc.value.error == "invalid_grant"

        valid_jwt: Final = _sign_rs256(
            key=auth_harness.keys.provision.private_key,
            kid=PROVISION_KID,
            typ=CONSOLE_CLIENT_ASSERTION_TYP,
            claims=_provision_client_claims(instance_id=INSTANCE_ID, scope="key.status"),
        )
        issued: Final = await auth_harness.service.exchange_token(
            TokenExchangeForm(
                grant_type=GRANT_TYPE_CLIENT_CREDENTIALS,
                client_id="askpepio-provision",
                client_assertion_type=CLIENT_ASSERTION_TYPE_JWT_BEARER,
                client_assertion=valid_jwt,
                scope="key.status",
            )
        )
        assert issued.scope == "key.status"

        caller: Final = await auth_harness.service.authenticate_bearer(
            f"Bearer {issued.access_token}",
            required_scopes=("instance.manage", "member.manage", "key.status"),
            org_id=ORG_ID,
            member_id=MEMBER_ID,
            instance_id=INSTANCE_ID,
            require_active_org_for_provision=False,
        )
        assert caller.instance_id == INSTANCE_ID

        for bad_kwargs in (
            {"org_id": OTHER_ORG_ID, "member_id": MEMBER_ID, "instance_id": INSTANCE_ID},
            {"org_id": ORG_ID, "member_id": "other-member", "instance_id": INSTANCE_ID},
            {"org_id": ORG_ID, "member_id": MEMBER_ID, "instance_id": "other-instance"},
        ):
            with pytest.raises(AskPepioAuthError) as mismatch_exc:
                await auth_harness.service.authenticate_bearer(
                    f"Bearer {issued.access_token}",
                    required_scopes=("key.status",),
                    **bad_kwargs,
                )
            assert mismatch_exc.value.status_code == 403

        with pytest.raises(AskPepioAuthError) as console_exc:
            await auth_harness.service.authenticate_bearer(
                f"Bearer {issued.access_token}",
                required_scopes=("usage.read",),
                org_id=ORG_ID,
            )
        assert console_exc.value.status_code == 403
        assert console_exc.value.error == "insufficient_scope"
