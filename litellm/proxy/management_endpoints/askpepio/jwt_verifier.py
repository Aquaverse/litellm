"""Strict RS256 JWT assertion verifier and atomic jti replay guard for AskPepio."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Final

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from pydantic import TypeAdapter

from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig
from litellm.proxy.management_endpoints.askpepio.models import (
    ADMIN_SUBJECT_TOKEN_TYP,
    CONSOLE_CLIENT_ASSERTION_TYP,
    INSTANCE_SCOPED_PROVISION_SCOPES,
    REVOKE_CLIENT_ASSERTION_TYP,
    VerifiedAdminSubjectToken,
    VerifiedConsoleAssertion,
    VerifiedProvisionAssertion,
    VerifiedRevokeAssertion,
)
from litellm.proxy.management_endpoints.askpepio.store import (
    ReplayStore,
    ReplayStoreUnavailableError,
    build_jti_cache_key,
)

_FORBIDDEN_HEADER_FIELDS: Final = frozenset({"jku", "x5u", "jwk", "x5c"})
_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class AskPepioAuthError(Exception):
    """Structured HTTP auth/authorization failure for AskPepio control-plane endpoints."""

    def __init__(self, *, status_code: int, error: str, description: str) -> None:
        super().__init__(description)
        self.status_code: Final = status_code
        self.error: Final = error
        self.description: Final = description


def _require_non_empty_str(claims: Mapping[str, object], name: str) -> str:
    value: Final = claims.get(name)
    if not isinstance(value, str) or not value.strip():
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_grant",
            description=f"Assertion claim '{name}' must be a non-empty string",
        )
    return value


def _require_optional_non_empty_str(claims: Mapping[str, object], name: str) -> str | None:
    value: Final = claims.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_grant",
            description=f"Assertion claim '{name}' must be a non-empty string when provided",
        )
    return value


def _require_int_claim(claims: Mapping[str, object], name: str) -> int:
    value: Final = claims.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_grant",
            description=f"Assertion claim '{name}' must be an integer timestamp",
        )
    return value


def _parse_scope_claim(raw_scope: str) -> tuple[str, ...]:
    tokens: Final = tuple(part for part in raw_scope.split() if part)
    if not tokens:
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_grant",
            description="Assertion claim 'scope' must not be empty",
        )
    return tuple(dict.fromkeys(tokens))


class AskPepioJwtVerifier:
    """Verifies AskPepio RS256 assertions against static per-client public keys and ReplayStore."""

    def __init__(
        self,
        *,
        config: AskPepioConfig,
        replay_store: ReplayStore,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config: Final = config
        self._replay_store: Final = replay_store
        self._clock: Final = clock

    async def verify_console_client_assertion(self, token: str) -> VerifiedConsoleAssertion:
        """Verify an ``ap-client+jwt`` assertion signed by ``askpepio-console``."""
        kid, claims = self._decode_signed_jwt(
            token=token,
            expected_typ=CONSOLE_CLIENT_ASSERTION_TYP,
            allowed_kids=self._config.console_kids,
            public_keys=self._config.console_public_keys,
        )
        iss: Final = _require_non_empty_str(claims, "iss")
        sub: Final = _require_non_empty_str(claims, "sub")
        aud: Final = _require_non_empty_str(claims, "aud")
        if iss != self._config.console_client_id or sub != self._config.console_client_id:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Console client assertion iss/sub mismatch",
            )
        if aud != self._config.token_audience:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Console client assertion audience mismatch",
            )
        iat, exp, jti = self._validate_time_and_jti(claims)
        await self._claim_jti(
            client_id=self._config.console_client_id, typ=CONSOLE_CLIENT_ASSERTION_TYP, jti=jti, exp=exp
        )
        return VerifiedConsoleAssertion(kid=kid, jti=jti, iss=iss, sub=sub, aud=aud, iat=iat, exp=exp)

    async def verify_admin_subject_token(self, token: str) -> VerifiedAdminSubjectToken:
        """Verify an ``ap-admin+jwt`` subject token issued by ``ASKPEPIO_TRUSTED_ISSUER``."""
        kid, claims = self._decode_signed_jwt(
            token=token,
            expected_typ=ADMIN_SUBJECT_TOKEN_TYP,
            allowed_kids=self._config.console_kids,
            public_keys=self._config.console_public_keys,
        )
        iss: Final = _require_non_empty_str(claims, "iss")
        sub: Final = _require_non_empty_str(claims, "sub")
        aud: Final = _require_non_empty_str(claims, "aud")
        client_id: Final = _require_non_empty_str(claims, "client_id")
        sid: Final = _require_non_empty_str(claims, "sid")
        raw_scope: Final = _require_non_empty_str(claims, "scope")
        scopes: Final = _parse_scope_claim(raw_scope)

        if iss != self._config.trusted_issuer:
            raise AskPepioAuthError(
                status_code=400, error="invalid_grant", description="Untrusted subject token issuer"
            )
        if aud != self._config.exchange_audience:
            raise AskPepioAuthError(
                status_code=400, error="invalid_grant", description="Subject token audience mismatch"
            )
        if client_id != self._config.console_client_id:
            raise AskPepioAuthError(
                status_code=400, error="invalid_grant", description="Subject token client_id mismatch"
            )

        org_id, target_type, target_org_id = _validate_admin_target_claims(claims)
        iat, exp, jti = self._validate_time_and_jti(claims)
        await self._claim_jti(client_id=self._config.console_client_id, typ=ADMIN_SUBJECT_TOKEN_TYP, jti=jti, exp=exp)
        return VerifiedAdminSubjectToken(
            kid=kid,
            jti=jti,
            iss=iss,
            sub=sub,
            aud=aud,
            client_id=client_id,
            sid=sid,
            scope=raw_scope,
            scopes=scopes,
            org_id=org_id,
            target_type=target_type,
            target_org_id=target_org_id,
            iat=iat,
            exp=exp,
        )

    async def verify_provision_client_assertion(self, token: str) -> VerifiedProvisionAssertion:
        """Verify an ``ap-client+jwt`` assertion signed by ``askpepio-provision``."""
        kid, claims = self._decode_signed_jwt(
            token=token,
            expected_typ=CONSOLE_CLIENT_ASSERTION_TYP,
            allowed_kids=self._config.provision_kids,
            public_keys=self._config.provision_public_keys,
        )
        iss: Final = _require_non_empty_str(claims, "iss")
        sub: Final = _require_non_empty_str(claims, "sub")
        aud: Final = _require_non_empty_str(claims, "aud")
        if iss != self._config.provision_client_id or sub != self._config.provision_client_id:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Provision client assertion iss/sub mismatch",
            )
        if aud != self._config.token_audience:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Provision client assertion audience mismatch",
            )

        org_id: Final = _require_non_empty_str(claims, "org_id")
        member_id: Final = _require_non_empty_str(claims, "member_id")
        instance_id: Final = _require_optional_non_empty_str(claims, "instance_id")
        raw_scope: Final = _require_non_empty_str(claims, "scope")
        scopes: Final = _parse_scope_claim(raw_scope)
        if (frozenset(scopes) & INSTANCE_SCOPED_PROVISION_SCOPES) and instance_id is None:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Provision assertion requires instance_id for instance-scoped scopes",
            )

        iat, exp, jti = self._validate_time_and_jti(claims)
        await self._claim_jti(
            client_id=self._config.provision_client_id, typ=CONSOLE_CLIENT_ASSERTION_TYP, jti=jti, exp=exp
        )
        return VerifiedProvisionAssertion(
            kid=kid,
            jti=jti,
            iss=iss,
            sub=sub,
            aud=aud,
            org_id=org_id,
            member_id=member_id,
            instance_id=instance_id,
            scope=raw_scope,
            scopes=scopes,
            iat=iat,
            exp=exp,
        )

    async def verify_revoke_client_assertion(self, token: str) -> VerifiedRevokeAssertion:
        """Verify an ``ap-revoke+jwt`` assertion signed by ``askpepio-console``."""
        kid, claims = self._decode_signed_jwt(
            token=token,
            expected_typ=REVOKE_CLIENT_ASSERTION_TYP,
            allowed_kids=self._config.console_kids,
            public_keys=self._config.console_public_keys,
        )
        iss: Final = _require_non_empty_str(claims, "iss")
        sub: Final = _require_non_empty_str(claims, "sub")
        aud: Final = _require_non_empty_str(claims, "aud")
        if iss != self._config.console_client_id or sub != self._config.console_client_id:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Revoke assertion iss/sub mismatch",
            )
        if aud != self._config.revoke_audience:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Revoke assertion audience mismatch",
            )

        admin_id: Final = _require_non_empty_str(claims, "admin_id")
        sid: Final = _require_non_empty_str(claims, "sid")
        action: Final = _require_non_empty_str(claims, "action")
        if action != "session.revoke":
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Revoke assertion action must equal 'session.revoke'",
            )

        iat, exp, jti = self._validate_time_and_jti(claims)
        await self._claim_jti(
            client_id=self._config.console_client_id, typ=REVOKE_CLIENT_ASSERTION_TYP, jti=jti, exp=exp
        )
        return VerifiedRevokeAssertion(
            kid=kid,
            jti=jti,
            iss=iss,
            sub=sub,
            aud=aud,
            admin_id=admin_id,
            sid=sid,
            action="session.revoke",
            iat=iat,
            exp=exp,
        )

    def _decode_signed_jwt(
        self,
        *,
        token: str,
        expected_typ: str,
        allowed_kids: frozenset[str],
        public_keys: Mapping[str, rsa.RSAPublicKey],
    ) -> tuple[str, Mapping[str, object]]:
        if not token or not token.strip():
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="Missing JWT assertion")
        header: Final = self._read_and_validate_header(token=token, expected_typ=expected_typ)
        kid_obj: Final = header.get("kid")
        if not isinstance(kid_obj, str) or kid_obj not in allowed_kids:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="Disallowed JWT kid")
        public_key: Final = public_keys.get(kid_obj)
        if public_key is None:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="Public key not loaded for kid")

        try:
            decoded: Final = jwt.decode(
                token,
                public_key,
                algorithms=(self._config.jwt_algorithm,),
                options={
                    "verify_signature": True,
                    "verify_exp": False,
                    "verify_iat": False,
                    "verify_nbf": False,
                    "verify_aud": False,
                    "verify_iss": False,
                    "require": ["iss", "sub", "aud", "iat", "exp", "jti"],
                },
            )
            claims: Final = _MAPPING_ADAPTER.validate_python(decoded)
        except jwt.PyJWTError as exc:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description=f"Invalid JWT signature or structure: {type(exc).__name__}",
            ) from exc
        return kid_obj, claims

    def _read_and_validate_header(self, *, token: str, expected_typ: str) -> Mapping[str, object]:
        try:
            raw_header: Final = jwt.get_unverified_header(token)
            header: Final = _MAPPING_ADAPTER.validate_python(raw_header)
        except (jwt.PyJWTError, ValueError) as exc:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Malformed JWT protected header",
            ) from exc
        if any(field in header for field in _FORBIDDEN_HEADER_FIELDS):
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Forbidden JWT header parameter",
            )
        if header.get("alg") != self._config.jwt_algorithm:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="JWT algorithm must be RS256",
            )
        if header.get("typ") != expected_typ:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="JWT typ header mismatch",
            )
        return header

    def _validate_time_and_jti(self, claims: Mapping[str, object]) -> tuple[int, int, str]:
        now: Final = self._clock()
        skew: Final = self._config.clock_skew_seconds
        iat: Final = _require_int_claim(claims, "iat")
        exp: Final = _require_int_claim(claims, "exp")
        jti: Final = _require_non_empty_str(claims, "jti")

        if iat > now + skew:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="JWT iat is in the future")
        if exp <= now - skew:
            raise AskPepioAuthError(status_code=400, error="invalid_grant", description="JWT has expired")
        if exp <= iat or (exp - iat) > self._config.assertion_ttl_seconds:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="JWT lifetime exceeds maximum assertion TTL",
            )
        if "nbf" in claims and claims["nbf"] is not None:
            nbf: Final = _require_int_claim(claims, "nbf")
            if nbf > now + skew:
                raise AskPepioAuthError(status_code=400, error="invalid_grant", description="JWT not yet valid")
        return iat, exp, jti

    async def _claim_jti(self, *, client_id: str, typ: str, jti: str, exp: int) -> None:
        cache_key: Final = build_jti_cache_key(client_id=client_id, typ=typ, jti=jti)
        now: Final = self._clock()
        skew: Final = self._config.clock_skew_seconds
        ttl_seconds: Final = max(
            self._config.assertion_ttl_seconds + skew,
            math.ceil(exp + skew - now),
        )
        try:
            claimed: Final = await self._replay_store.claim_jti(cache_key, ttl_seconds)
        except ReplayStoreUnavailableError as exc:
            raise AskPepioAuthError(
                status_code=503,
                error="service_unavailable",
                description="Replay protection store is unavailable",
            ) from exc
        if not claimed:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Assertion jti has already been used",
            )


def _validate_admin_target_claims(claims: Mapping[str, object]) -> tuple[str | None, str | None, str | None]:
    org_id: Final = _require_optional_non_empty_str(claims, "org_id")
    target_type: Final = _require_optional_non_empty_str(claims, "target_type")
    target_org_id: Final = _require_optional_non_empty_str(claims, "target_org_id")

    if org_id is not None:
        if target_type is not None or target_org_id is not None:
            raise AskPepioAuthError(
                status_code=400,
                error="invalid_grant",
                description="Ambiguous target claims: combine either org_id or target_type+target_org_id",
            )
        return org_id, None, None

    if target_type == "platform" and target_org_id is not None:
        return None, target_type, target_org_id

    raise AskPepioAuthError(
        status_code=400,
        error="invalid_grant",
        description="Admin subject token must carry org_id or target_type='platform' with target_org_id",
    )
