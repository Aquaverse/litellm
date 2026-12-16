"""Encrypted envelope helpers for workspace BYOK secrets without plaintext retention."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_if_encrypted_with,
    encrypt_value_helper,
    get_salt_key,
)

from .models import (
    ByokCredentialPublicView,
    ByokCredentialStatus,
    ByokUnavailableReason,
    raise_byok_http_error,
)


class WorkspaceByokSecretPayload(BaseModel):
    """Secret payload encrypted at rest and never exposed in views, logs, or DB envelopes."""

    model_config = ConfigDict(frozen=True)

    api_key: str = Field(min_length=1, repr=False)
    extra_headers: Mapping[str, str] = Field(default_factory=dict, repr=False)


class WorkspaceByokStoredEnvelope(BaseModel):
    """Versioned envelope stored in memory or DB containing ciphertext and non-secret metadata."""

    model_config = ConfigDict(frozen=True)

    credential_id: str
    workspace_id: str
    credential_name: str
    provider: str
    version: int
    secret_fingerprint: str
    ciphertext: str = Field(repr=False)
    api_base: str | None = None
    organization: str | None = None
    status: ByokCredentialStatus = ByokCredentialStatus.ACTIVE
    unavailable_reason: ByokUnavailableReason | None = None
    created_at_epoch: float
    updated_at_epoch: float
    updated_by: str

    def to_public_view(self) -> ByokCredentialPublicView:
        """Convert to a sanitized public view carrying zero plaintext secret material."""
        return ByokCredentialPublicView(
            credential_id=self.credential_id,
            workspace_id=self.workspace_id,
            credential_name=self.credential_name,
            provider=self.provider,
            version=self.version,
            masked_secret="********",
            secret_fingerprint=self.secret_fingerprint,
            api_base=self.api_base,
            organization=self.organization,
            status=self.status,
            unavailable_reason=self.unavailable_reason,
            created_at_epoch=self.created_at_epoch,
            updated_at_epoch=self.updated_at_epoch,
            updated_by=self.updated_by,
        )


def resolve_byok_signing_key(explicit_key: str | None = None) -> str:
    """Resolve the active encryption signing key, failing closed when no key is configured."""
    candidate: Final = explicit_key if explicit_key is not None else get_salt_key()
    clean: Final = str(candidate or "").strip()
    if not clean:
        raise_byok_http_error(
            code="byok_encryption_key_missing",
            message="BYOK secret encryption requires a configured signing or master key.",
            status_code=503,
        )
    return clean


def compute_secret_fingerprint(api_key: str) -> str:
    """Return a non-reversible SHA-256 fingerprint prefix without leaking characters of the key."""
    digest: Final = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


def encrypt_byok_secret(payload: WorkspaceByokSecretPayload, *, signing_key: str) -> str:
    """Encrypt a BYOK secret payload and verify ciphertext round-trip integrity."""
    key: Final = resolve_byok_signing_key(signing_key)
    ciphertext: Final = encrypt_value_helper(payload.model_dump_json(), new_encryption_key=key)
    if not ciphertext or payload.api_key in ciphertext:
        raise_byok_http_error(
            code="byok_encryption_failed",
            message="Failed to produce valid encrypted BYOK secret ciphertext.",
            status_code=500,
        )
    return ciphertext


def decrypt_byok_secret(ciphertext: str, *, signing_key: str) -> WorkspaceByokSecretPayload | None:
    """Decrypt a BYOK secret payload at attempt execution time, returning None on corruption."""
    if not ciphertext:
        return None
    key: Final = resolve_byok_signing_key(signing_key)
    decrypted: Final = decrypt_if_encrypted_with(ciphertext, signing_key=key)
    if decrypted is None:
        return None
    try:
        return WorkspaceByokSecretPayload.model_validate_json(decrypted)
    except ValidationError:
        return None


def encode_workspace_byok_envelope(envelope: WorkspaceByokStoredEnvelope) -> str:
    """Serialize an encrypted BYOK envelope for storage in LiteLLM_UserProviderCredentials."""
    return envelope.model_dump_json()


def decode_workspace_byok_envelope(stored_b64: str) -> WorkspaceByokStoredEnvelope | None:
    """Parse a stored DB payload into WorkspaceByokStoredEnvelope, ignoring legacy formats."""
    if not stored_b64:
        return None
    try:
        return WorkspaceByokStoredEnvelope.model_validate_json(stored_b64)
    except ValidationError:
        return None
