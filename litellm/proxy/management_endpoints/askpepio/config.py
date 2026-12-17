"""Environment configuration and static RS256 public key loader for AskPepio control plane."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

DEFAULT_TOKEN_AUDIENCE: Final = "litellm-askpepio-token"
DEFAULT_EXCHANGE_AUDIENCE: Final = "litellm-askpepio-exchange"
DEFAULT_MANAGEMENT_AUDIENCE: Final = "litellm-askpepio-management"
DEFAULT_REVOKE_AUDIENCE: Final = "litellm-askpepio-revoke"
DEFAULT_CONSOLE_CLIENT_ID: Final = "askpepio-console"
DEFAULT_PROVISION_CLIENT_ID: Final = "askpepio-provision"
DEFAULT_CONSOLE_KIDS: Final = "console-v1"
DEFAULT_PROVISION_KIDS: Final = "provision-v1"
DEFAULT_PUBLIC_KEY_DIR: Final = "/run/askpepio/public"
DEFAULT_JWT_ALGORITHM: Final = "RS256"
DEFAULT_ASSERTION_TTL_SECONDS: Final = 60
DEFAULT_ACCESS_TOKEN_TTL_SECONDS: Final = 300
DEFAULT_CLOCK_SKEW_SECONDS: Final = 10
MIN_RSA_KEY_BITS: Final = 2048

_KID_PATTERN: Final = re.compile(r"^[A-Za-z0-9._-]+$")
_TRUE_VALUES: Final = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: Final = frozenset({"0", "false", "no", "off"})


class AskPepioConfigError(ValueError):
    """Raised when AskPepio configuration or RS256 public key material is invalid."""


@dataclass(frozen=True, slots=True)
class AskPepioConfig:
    """Validated AskPepio control-plane configuration and loaded RS256 public keys."""

    enabled: bool
    trusted_issuer: str
    token_audience: str
    exchange_audience: str
    management_audience: str
    revoke_audience: str
    console_client_id: str
    provision_client_id: str
    console_kids: frozenset[str]
    provision_kids: frozenset[str]
    public_key_dir: Path
    jwt_algorithm: Literal["RS256"]
    assertion_ttl_seconds: int
    access_token_ttl_seconds: int
    clock_skew_seconds: int
    template_key_id: str | None
    console_public_keys: Mapping[str, rsa.RSAPublicKey]
    provision_public_keys: Mapping[str, rsa.RSAPublicKey]

    def require_template_key_id(self) -> str:
        """Return the configured template key identifier or raise if unset."""
        if self.template_key_id is None or not self.template_key_id:
            raise AskPepioConfigError("ASKPEPIO_TEMPLATE_KEY_ID is required for key.provision")
        if self.template_key_id.startswith("sk-"):
            raise AskPepioConfigError("ASKPEPIO_TEMPLATE_KEY_ID must not start with 'sk-'")
        return self.template_key_id


def _parse_bool(raw: str | None, *, default: bool, env_name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    normalized: Final = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise AskPepioConfigError(f"Invalid boolean for {env_name}: {raw!r}")


def _parse_int(raw: str | None, *, default: int, env_name: str, minimum: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        parsed: Final = int(raw.strip())
    except ValueError as exc:
        raise AskPepioConfigError(f"Invalid integer for {env_name}: {raw!r}") from exc
    if parsed < minimum:
        raise AskPepioConfigError(f"{env_name} must be >= {minimum}, got {parsed}")
    return parsed


def _require_non_empty(raw: str | None, *, default: str, env_name: str) -> str:
    value: Final = default if raw is None else raw
    if not value.strip():
        raise AskPepioConfigError(f"{env_name} must not be empty")
    return value


def validate_kid(kid: str) -> str:
    """Validate a key identifier against path traversal and character allowlist rules."""
    if not kid or kid in (".", "..") or ".." in kid:
        raise AskPepioConfigError(f"Invalid AskPepio kid: {kid!r}")
    if _KID_PATTERN.fullmatch(kid) is None:
        raise AskPepioConfigError(f"Invalid AskPepio kid {kid!r}: must match ^[A-Za-z0-9._-]+$")
    return kid


def parse_kids(raw: str, *, env_name: str) -> frozenset[str]:
    """Parse and validate a comma-separated list of key identifiers."""
    parts: Final = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not parts:
        raise AskPepioConfigError(f"{env_name} must contain at least one kid")
    return frozenset(validate_kid(item) for item in parts)


def load_rsa_public_key_from_pem(pem_bytes: bytes, *, source: str) -> rsa.RSAPublicKey:
    """Parse PEM bytes and ensure they encode an RSA public key of at least 2048 bits."""
    try:
        loaded: Final = serialization.load_pem_public_key(pem_bytes)
    except Exception as exc:
        raise AskPepioConfigError(f"Failed to parse PEM public key from {source}: {exc}") from exc
    if not isinstance(loaded, rsa.RSAPublicKey):
        raise AskPepioConfigError(f"Public key at {source} must be RSA, got {type(loaded).__name__}")
    if loaded.key_size < MIN_RSA_KEY_BITS:
        raise AskPepioConfigError(
            f"RSA public key at {source} has {loaded.key_size} bits; minimum required is {MIN_RSA_KEY_BITS}"
        )
    return loaded


def load_public_keys_for_kids(public_key_dir: Path, kids: frozenset[str]) -> Mapping[str, rsa.RSAPublicKey]:
    """Load static ``<kid>.pem`` RSA public keys from ``public_key_dir`` with traversal guards."""
    if not public_key_dir.exists() or not public_key_dir.is_dir():
        raise AskPepioConfigError(f"ASKPEPIO_PUBLIC_KEY_DIR does not exist or is not a directory: {public_key_dir}")
    resolved_base: Final = public_key_dir.resolve()
    pairs: Final[tuple[tuple[str, rsa.RSAPublicKey], ...]] = tuple(
        (kid, _load_single_kid_key(resolved_base, kid)) for kid in sorted(kids)
    )
    return MappingProxyType(dict(pairs))


def _load_single_kid_key(resolved_base: Path, kid: str) -> rsa.RSAPublicKey:
    safe_kid: Final = validate_kid(kid)
    candidate: Final = resolved_base / f"{safe_kid}.pem"
    resolved_candidate: Final = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_base) or resolved_candidate.parent != resolved_base:
        raise AskPepioConfigError(f"Public key path for kid {safe_kid!r} escapes ASKPEPIO_PUBLIC_KEY_DIR")
    if not resolved_candidate.is_file():
        raise AskPepioConfigError(f"Missing public key file for kid {safe_kid!r}: {resolved_candidate}")
    return load_rsa_public_key_from_pem(resolved_candidate.read_bytes(), source=str(resolved_candidate))


def _validate_template_key_id(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    stripped: Final = raw.strip()
    if stripped.startswith("sk-"):
        raise AskPepioConfigError("ASKPEPIO_TEMPLATE_KEY_ID must not start with 'sk-'")
    return stripped


def load_askpepio_config(
    environ: Mapping[str, str] | None = None,
    *,
    load_keys: bool | None = None,
) -> AskPepioConfig:
    """Load and validate AskPepio control-plane configuration from environment variables."""
    env: Final[Mapping[str, str]] = os.environ if environ is None else environ
    enabled: Final = _parse_bool(
        env.get("ASKPEPIO_TOKEN_EXCHANGE_ENABLED"),
        default=False,
        env_name="ASKPEPIO_TOKEN_EXCHANGE_ENABLED",
    )

    algorithm_raw: Final = env.get("ASKPEPIO_JWT_ALGORITHM", DEFAULT_JWT_ALGORITHM).strip()
    if algorithm_raw != DEFAULT_JWT_ALGORITHM:
        raise AskPepioConfigError(f"ASKPEPIO_JWT_ALGORITHM must be 'RS256', got {algorithm_raw!r}")

    console_client_id: Final = _require_non_empty(
        env.get("ASKPEPIO_CONSOLE_CLIENT_ID"),
        default=DEFAULT_CONSOLE_CLIENT_ID,
        env_name="ASKPEPIO_CONSOLE_CLIENT_ID",
    )
    provision_client_id: Final = _require_non_empty(
        env.get("ASKPEPIO_PROVISION_CLIENT_ID"),
        default=DEFAULT_PROVISION_CLIENT_ID,
        env_name="ASKPEPIO_PROVISION_CLIENT_ID",
    )
    if console_client_id == provision_client_id:
        raise AskPepioConfigError("ASKPEPIO_CONSOLE_CLIENT_ID and ASKPEPIO_PROVISION_CLIENT_ID must be distinct")

    console_kids: Final = parse_kids(
        env.get("ASKPEPIO_CONSOLE_KIDS", DEFAULT_CONSOLE_KIDS),
        env_name="ASKPEPIO_CONSOLE_KIDS",
    )
    provision_kids: Final = parse_kids(
        env.get("ASKPEPIO_PROVISION_KIDS", DEFAULT_PROVISION_KIDS),
        env_name="ASKPEPIO_PROVISION_KIDS",
    )
    overlap: Final = console_kids & provision_kids
    if overlap:
        raise AskPepioConfigError(
            f"ASKPEPIO_CONSOLE_KIDS and ASKPEPIO_PROVISION_KIDS must be disjoint; overlap={sorted(overlap)}"
        )

    trusted_issuer: Final = env.get("ASKPEPIO_TRUSTED_ISSUER", "")
    if enabled and not trusted_issuer.strip():
        raise AskPepioConfigError("ASKPEPIO_TRUSTED_ISSUER is required when ASKPEPIO_TOKEN_EXCHANGE_ENABLED=true")

    public_key_dir: Final = Path(
        _require_non_empty(
            env.get("ASKPEPIO_PUBLIC_KEY_DIR"),
            default=DEFAULT_PUBLIC_KEY_DIR,
            env_name="ASKPEPIO_PUBLIC_KEY_DIR",
        )
    )
    should_load_keys: Final = enabled if load_keys is None else load_keys
    console_public_keys: Final[Mapping[str, rsa.RSAPublicKey]] = (
        load_public_keys_for_kids(public_key_dir, console_kids) if should_load_keys else MappingProxyType({})
    )
    provision_public_keys: Final[Mapping[str, rsa.RSAPublicKey]] = (
        load_public_keys_for_kids(public_key_dir, provision_kids) if should_load_keys else MappingProxyType({})
    )

    return AskPepioConfig(
        enabled=enabled,
        trusted_issuer=trusted_issuer,
        token_audience=_require_non_empty(
            env.get("ASKPEPIO_TOKEN_AUDIENCE"),
            default=DEFAULT_TOKEN_AUDIENCE,
            env_name="ASKPEPIO_TOKEN_AUDIENCE",
        ),
        exchange_audience=_require_non_empty(
            env.get("ASKPEPIO_EXCHANGE_AUDIENCE"),
            default=DEFAULT_EXCHANGE_AUDIENCE,
            env_name="ASKPEPIO_EXCHANGE_AUDIENCE",
        ),
        management_audience=_require_non_empty(
            env.get("ASKPEPIO_MANAGEMENT_AUDIENCE"),
            default=DEFAULT_MANAGEMENT_AUDIENCE,
            env_name="ASKPEPIO_MANAGEMENT_AUDIENCE",
        ),
        revoke_audience=_require_non_empty(
            env.get("ASKPEPIO_REVOKE_AUDIENCE"),
            default=DEFAULT_REVOKE_AUDIENCE,
            env_name="ASKPEPIO_REVOKE_AUDIENCE",
        ),
        console_client_id=console_client_id,
        provision_client_id=provision_client_id,
        console_kids=console_kids,
        provision_kids=provision_kids,
        public_key_dir=public_key_dir,
        jwt_algorithm=DEFAULT_JWT_ALGORITHM,
        assertion_ttl_seconds=_parse_int(
            env.get("ASKPEPIO_ASSERTION_TTL_SECONDS"),
            default=DEFAULT_ASSERTION_TTL_SECONDS,
            env_name="ASKPEPIO_ASSERTION_TTL_SECONDS",
            minimum=1,
        ),
        access_token_ttl_seconds=_parse_int(
            env.get("ASKPEPIO_ACCESS_TOKEN_TTL_SECONDS"),
            default=DEFAULT_ACCESS_TOKEN_TTL_SECONDS,
            env_name="ASKPEPIO_ACCESS_TOKEN_TTL_SECONDS",
            minimum=1,
        ),
        clock_skew_seconds=_parse_int(
            env.get("ASKPEPIO_CLOCK_SKEW_SECONDS"),
            default=DEFAULT_CLOCK_SKEW_SECONDS,
            env_name="ASKPEPIO_CLOCK_SKEW_SECONDS",
            minimum=0,
        ),
        template_key_id=_validate_template_key_id(env.get("ASKPEPIO_TEMPLATE_KEY_ID")),
        console_public_keys=console_public_keys,
        provision_public_keys=provision_public_keys,
    )
