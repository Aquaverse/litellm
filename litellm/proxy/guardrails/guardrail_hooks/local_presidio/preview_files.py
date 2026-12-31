from __future__ import annotations

import os
import ssl
import stat
from pathlib import Path
from typing import Final, Literal, TypeAlias
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm.proxy.common_utils.encrypt_decrypt_utils import fips_open_with_derived_key, fips_seal_with_derived_key
from litellm.proxy.common_utils.fips import fips_mode_active

_DIR: Final = "LITELLM_PII_ORIGINALS_DIR"
_KEY: Final = "LITELLM_PII_ORIGINALS_KEY"
REJECTED_DIR: Final = "LITELLM_PII_REJECTED_IMAGE_DIR"
_LABEL: Final = b"litellm:pii:rejected-image:v1"
_Kind: TypeAlias = Literal["text", "images", "blocked"]


def configured() -> bool:
    return os.name == "posix" and bool(os.getenv(_DIR) and os.getenv(_KEY))


def private_directory(variable: str) -> Path:
    root: Final = Path(os.environ[variable])
    if not root.is_absolute():
        raise ValueError("Use an absolute directory for PII previews")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info: Final = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise PermissionError("PII previews require a private directory owned by the proxy")
    return root


def _seal(context: bytes, key: bytes, data: bytes) -> bytes:
    if fips_mode_active():
        sealed: Final = fips_seal_with_derived_key(os.environ["LITELLM_SALT_KEY"], _LABEL, context + key, data)
        if sealed is None:
            raise ValueError("PII encryption unavailable")
        return sealed
    nonce: Final = ssl.RAND_bytes(12)
    return nonce + AESGCM(key).encrypt(nonce, data, context)


def write_file(path: Path, context: bytes, key: bytes, data: bytes) -> None:
    sealed: Final = _seal(context, key, data)
    descriptor: Final = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(sealed)
            target.flush()
            os.fsync(target.fileno())
    except OSError:
        path.unlink(missing_ok=True)
        raise


def read_file(path: Path, context: bytes, key: bytes, limit: int) -> bytes:
    try:
        descriptor: Final = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as source:
            info: Final = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
                return b""
            if not 28 < info.st_size <= limit + 28:
                return b""
            sealed: Final = source.read(limit + 28)
        if fips_mode_active():
            return fips_open_with_derived_key(os.environ["LITELLM_SALT_KEY"], _LABEL, context + key, sealed)
        return AESGCM(key).decrypt(sealed[:12], sealed[12:], context)
    except (FileNotFoundError, InvalidTag):
        return b""


def _archive_key() -> bytes:
    key: Final = bytes.fromhex(os.environ[_KEY])
    if len(key) != 32:
        raise ValueError("A 32-byte archive key is required")
    return key


def _path(kind: _Kind, identifier: UUID) -> Path:
    root: Final = private_directory(REJECTED_DIR if kind == "blocked" else _DIR)
    return root / f"pii-{kind}-{identifier.hex}.enc"


def store(kind: _Kind, identifier: UUID, data: bytes) -> None:
    path: Final = _path(kind, identifier)
    write_file(path, path.name.encode(), _archive_key(), data)


def load(kind: _Kind, identifier: UUID) -> bytes:
    if not configured() or os.getenv("LITELLM_PII_RETAIN_ORIGINALS") not in ("1", "request"):
        return b""
    path: Final = _path(kind, identifier)
    return read_file(path, path.name.encode(), _archive_key(), 12 * 1024 * 1024)


def delete(kind: _Kind, identifier: UUID) -> bool:
    if os.name != "posix" or not os.getenv(REJECTED_DIR if kind == "blocked" else _DIR):
        return False
    try:
        _path(kind, identifier).unlink()
    except FileNotFoundError:
        return False
    return True
