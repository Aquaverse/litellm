"""Cryptographic HS256 JWT assertion verification and IP/origin policy evaluators."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import time
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter


class EnterpriseIamVerificationError(Exception):
    """Fail-closed verification failure with deterministic machine reason code."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code: Final[str] = reason_code
        self.message: Final[str] = message


class VerifiedJwtClaims(BaseModel):
    """Validated assertion claims extracted from a signed workload or OAuth JWT."""

    model_config = ConfigDict(frozen=True)

    iss: str
    sub: str
    aud: str
    exp: float
    iat: float | None = None
    nbf: float | None = None
    jti: str
    application_id: str | None = None
    scopes: tuple[str, ...] = ()


_JSON_OBJECT_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_OBJECT_TUPLE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise EnterpriseIamVerificationError("invalid_jwt_format", "Empty JWT segment.")
    padding: Final[str] = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(f"{segment}{padding}".encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise EnterpriseIamVerificationError("invalid_jwt_format", "Malformed base64url JWT segment.") from exc


def _decode_json_object(segment: str, *, part_name: str) -> Mapping[str, object]:
    raw_bytes: Final[bytes] = _b64url_decode(segment)
    try:
        return _JSON_OBJECT_ADAPTER.validate_json(raw_bytes)
    except Exception as exc:
        raise EnterpriseIamVerificationError(
            "invalid_jwt_format",
            f"Malformed JWT {part_name} JSON payload.",
        ) from exc


def _normalize_scope_entry(item: object) -> str:
    if not isinstance(item, str):
        raise EnterpriseIamVerificationError("invalid_jwt_format", "JWT scopes entries must be strings.")
    return item.strip()


def _extract_claim_scopes(payload: Mapping[str, object]) -> tuple[str, ...]:
    scopes_raw: Final[object] = payload.get("scopes")
    if isinstance(scopes_raw, list):
        entries: Final[tuple[object, ...]] = _OBJECT_TUPLE_ADAPTER.validate_python(scopes_raw)
        return tuple(trimmed for trimmed in (_normalize_scope_entry(item) for item in entries) if trimmed)
    scope_str: Final[object] = payload.get("scope")
    if isinstance(scope_str, str):
        return tuple(part for part in scope_str.split() if part)
    return ()


def _audience_matches(raw_aud: object, expected_audience: str) -> bool:
    if isinstance(raw_aud, str):
        return raw_aud == expected_audience
    if isinstance(raw_aud, list):
        entries: Final[tuple[object, ...]] = _OBJECT_TUPLE_ADAPTER.validate_python(raw_aud)
        return any(isinstance(entry, str) and entry == expected_audience for entry in entries)
    return False


def _read_optional_numeric_claim(payload: Mapping[str, object], name: str) -> float | None:
    raw: Final[object] = payload.get(name)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise EnterpriseIamVerificationError("invalid_jwt_format", f"JWT claim '{name}' must be numeric.")
    return float(raw)


def build_hs256_jwt_assertion(
    *,
    iss: str,
    sub: str,
    aud: str,
    exp: float,
    jti: str,
    shared_secret: str,
    iat: float | None = None,
    nbf: float | None = None,
    application_id: str | None = None,
    scopes: tuple[str, ...] = (),
) -> str:
    """Build a compact HS256 JWT assertion for workload identity or test verification."""
    header: Final[Mapping[str, str]] = {"alg": "HS256", "typ": "JWT"}
    payload: Final[Mapping[str, object]] = {
        "iss": iss,
        "sub": sub,
        "aud": aud,
        "exp": exp,
        "jti": jti,
        **({"iat": iat} if iat is not None else {}),
        **({"nbf": nbf} if nbf is not None else {}),
        **({"application_id": application_id} if application_id is not None else {}),
        **({"scopes": list(scopes)} if scopes else {}),
    }

    encoded_header: Final[str] = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"),
    )
    encoded_payload: Final[str] = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"),
    )
    signing_input: Final[bytes] = f"{encoded_header}.{encoded_payload}".encode("ascii")
    signature: Final[bytes] = hmac.new(
        shared_secret.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    encoded_sig: Final[str] = _b64url_encode(signature)
    return f"{encoded_header}.{encoded_payload}.{encoded_sig}"


def verify_hs256_jwt_assertion(
    *,
    token: str,
    shared_secret: str,
    expected_issuer: str,
    expected_audience: str,
    now_epoch: float | None = None,
) -> VerifiedJwtClaims:
    """Verify an HS256 JWT assertion signature, header, issuer, audience, and timestamps."""
    parts: Final[Sequence[str]] = token.strip().split(".")
    if len(parts) != 3:
        raise EnterpriseIamVerificationError("invalid_jwt_format", "JWT must contain exactly 3 dot-separated segments.")
    header_seg, payload_seg, sig_seg = parts
    header: Final[Mapping[str, object]] = _decode_json_object(header_seg, part_name="header")
    if header.get("alg") != "HS256":
        raise EnterpriseIamVerificationError("unsupported_jwt_alg", "Only HS256 JWT assertions are accepted.")

    expected_sig: Final[bytes] = hmac.new(
        shared_secret.encode("utf-8"),
        f"{header_seg}.{payload_seg}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    provided_sig: Final[bytes] = _b64url_decode(sig_seg)
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise EnterpriseIamVerificationError("invalid_jwt_signature", "JWT signature verification failed.")

    payload: Final[Mapping[str, object]] = _decode_json_object(payload_seg, part_name="payload")
    iss: Final[object] = payload.get("iss")
    sub: Final[object] = payload.get("sub")
    jti: Final[object] = payload.get("jti")
    if not isinstance(iss, str) or not iss:
        raise EnterpriseIamVerificationError("jwt_missing_required_claim", "JWT missing 'iss' claim.")
    if not isinstance(sub, str) or not sub:
        raise EnterpriseIamVerificationError("jwt_missing_required_claim", "JWT missing 'sub' claim.")
    if not isinstance(jti, str) or not jti:
        raise EnterpriseIamVerificationError("jwt_missing_required_claim", "JWT missing 'jti' claim.")
    if "aud" not in payload:
        raise EnterpriseIamVerificationError("jwt_missing_required_claim", "JWT missing 'aud' claim.")

    exp_val: Final[float | None] = _read_optional_numeric_claim(payload, "exp")
    if exp_val is None:
        raise EnterpriseIamVerificationError("jwt_missing_required_claim", "JWT missing 'exp' claim.")
    iat_val: Final[float | None] = _read_optional_numeric_claim(payload, "iat")
    nbf_val: Final[float | None] = _read_optional_numeric_claim(payload, "nbf")

    if iss != expected_issuer:
        raise EnterpriseIamVerificationError("jwt_issuer_mismatch", "JWT issuer does not match trust policy.")
    if not _audience_matches(payload.get("aud"), expected_audience):
        raise EnterpriseIamVerificationError("jwt_audience_mismatch", "JWT audience does not match trust policy.")

    current_time: Final[float] = now_epoch if now_epoch is not None else time.time()
    if current_time >= exp_val:
        raise EnterpriseIamVerificationError("jwt_expired", "JWT assertion has expired.")
    if nbf_val is not None and current_time < nbf_val:
        raise EnterpriseIamVerificationError("jwt_not_yet_valid", "JWT assertion is not yet valid.")

    app_id_raw: Final[object] = payload.get("application_id")
    if app_id_raw is not None and not isinstance(app_id_raw, str):
        raise EnterpriseIamVerificationError("invalid_jwt_format", "JWT claim 'application_id' must be a string.")

    return VerifiedJwtClaims(
        iss=iss,
        sub=sub,
        aud=expected_audience,
        exp=exp_val,
        iat=iat_val,
        nbf=nbf_val,
        jti=jti,
        application_id=app_id_raw,
        scopes=_extract_claim_scopes(payload),
    )


def validate_cidr_entries(cidrs: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and normalize IPv4 or IPv6 CIDR strings."""
    return tuple(str(ipaddress.ip_network(entry.strip(), strict=False)) for entry in cidrs)


def _ip_matches_cidr(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    entry: str,
) -> bool:
    network: Final = ipaddress.ip_network(entry, strict=False)
    return ip_obj.version == network.version and ip_obj in network


def _ip_in_any_cidr(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    cidrs: tuple[str, ...],
) -> bool:
    return any(_ip_matches_cidr(ip_obj, entry) for entry in cidrs)


def evaluate_source_ip_policy(
    *,
    source_ip: str | None,
    allowed_cidrs: tuple[str, ...],
    denied_cidrs: tuple[str, ...],
    require_ip_when_configured: bool,
) -> tuple[bool, str | None]:
    """Evaluate deny-first source IPv4/IPv6 CIDR restrictions for admission control."""
    if not allowed_cidrs and not denied_cidrs:
        return (True, None)

    trimmed_ip: Final[str | None] = source_ip.strip() if isinstance(source_ip, str) and source_ip.strip() else None
    if trimmed_ip is None:
        if require_ip_when_configured or bool(allowed_cidrs):
            return (False, "source_ip_missing")
        return (True, None)

    try:
        ip_obj: Final = ipaddress.ip_address(trimmed_ip)
    except ValueError:
        return (False, "invalid_source_ip")

    if denied_cidrs and _ip_in_any_cidr(ip_obj, denied_cidrs):
        return (False, "source_ip_denied")

    if allowed_cidrs and not _ip_in_any_cidr(ip_obj, allowed_cidrs):
        return (False, "source_ip_not_allowed")

    return (True, None)


def evaluate_origin_policy(
    *,
    origin: str | None,
    allowed_origins: tuple[str, ...],
) -> tuple[bool, str | None]:
    """Evaluate case-insensitive request Origin allowlist restrictions."""
    if not allowed_origins:
        return (True, None)

    trimmed_origin: Final[str | None] = origin.strip().lower() if isinstance(origin, str) and origin.strip() else None
    if trimmed_origin is None:
        return (False, "origin_missing")

    normalized_allowed: Final[frozenset[str]] = frozenset(
        item.strip().lower() for item in allowed_origins if item.strip()
    )
    if trimmed_origin not in normalized_allowed:
        return (False, "origin_not_allowed")

    return (True, None)
