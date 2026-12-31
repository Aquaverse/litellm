from __future__ import annotations

import asyncio
import base64
import ssl
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final
from uuid import UUID, uuid4

from cryptography.exceptions import InternalError, UnsupportedAlgorithm
from pydantic import BaseModel, Field, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from . import preview_files, rejected_images
from .config import LocalPresidioConfig
from .private_preview import (
    PERMANENT,
    delete_temporary,
    originals_ttl,
    permits_preview,
    read_encrypted,
    write_encrypted,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth


class ImagePair(BaseModel, frozen=True):
    original: str = Field(repr=False)
    processed: str = Field(repr=False)


_PAGES: Final = TypeAdapter(tuple[ImagePair, ...])


class _Envelope(BaseModel, frozen=True):
    identifier: UUID
    expires: float
    pages: tuple[ImagePair, ...]
    rejected_key: str | None = Field(default=None, repr=False)


def _key(identifier: UUID) -> str:
    return f"local_presidio:comparison:{identifier}"


def _write(payload: _Envelope, ttl: int, png: bytes | None, loop: asyncio.AbstractEventLoop) -> None:
    if not png or not payload.rejected_key:
        write_encrypted(_key(payload.identifier), payload, ttl)
        return
    path: Final = rejected_images.write(payload.identifier, payload.expires, bytes.fromhex(payload.rejected_key), png)
    try:
        loop.call_soon_threadsafe(rejected_images.schedule_removal, path, payload.expires)
        write_encrypted(_key(payload.identifier), payload, ttl)
    except Exception:
        rejected_images.remove(path)
        raise


def _temporary(identifier: UUID) -> _Envelope | None:
    raw: Final = read_encrypted(_key(identifier), "pii_image_comparison")
    if not raw:
        return None
    payload: Final = _Envelope.model_validate_json(raw)
    return payload if payload.identifier == identifier else None


def read_comparison(identifier: UUID) -> tuple[ImagePair, ...] | bytes:
    if archived := preview_files.load("images", identifier):
        return _PAGES.validate_json(archived)
    if rejected_images.enabled() and (png := preview_files.load("blocked", identifier)):
        return png
    payload: Final = _temporary(identifier)
    if not payload or payload.expires <= time.time():
        return ()
    if payload.rejected_key:
        return rejected_images.read(identifier, payload.expires, bytes.fromhex(payload.rejected_key))
    return payload.pages


def delete_comparison(identifier: UUID) -> bool:
    if preview_files.delete("images", identifier) or preview_files.delete("blocked", identifier):
        return True
    payload: Final = _temporary(identifier)
    if payload and payload.rejected_key:
        rejected_images.delete(identifier, payload.expires)
    return delete_temporary(_key(identifier))


def _archive(identifier: UUID, pages: tuple[ImagePair, ...], png: bytes | None) -> None:
    if png:
        preview_files.store("blocked", identifier, png)
    else:
        preview_files.store("images", identifier, _PAGES.dump_json(pages))


class ImageComparison:
    def __init__(self, ttl: int, *, redacted_only: bool) -> None:
        self._ttl: Final = ttl
        self._redacted_only: Final = redacted_only
        self._size = 0
        self._pages: tuple[ImagePair, ...] = ()
        self._rejected: bytes | None = None

    def reject(self, png: bytes) -> None:
        if rejected_images.enabled() and len(png) <= rejected_images.MAX_BYTES:
            self._rejected = png

    def add(self, original: bytes, processed: bytes, *, redacted: bool) -> None:
        if self._redacted_only and not redacted:
            return
        self._size += len(original) + len(processed)
        if self._size > 8 * 1024 * 1024:
            self._pages = ()
            return
        pair: Final = ImagePair(
            original=base64.b64encode(original).decode("ascii"),
            processed=base64.b64encode(processed).decode("ascii"),
        )
        self._pages = (*self._pages, pair)

    async def save(self, *, rejected: bool = False) -> str | None:
        png: Final = self._rejected if rejected else None
        pages: Final = () if rejected else self._pages
        self._pages = ()
        self._rejected = None
        if not pages and not png:
            return None
        from redis.exceptions import RedisError

        identifier: Final = uuid4()
        try:
            if self._ttl == PERMANENT:
                await asyncio.to_thread(_archive, identifier, pages, png)
                return str(identifier)
            payload: Final = _Envelope(
                identifier=identifier,
                expires=time.time() + self._ttl,
                pages=pages,
                rejected_key=ssl.RAND_bytes(32).hex() if png else None,
            )
            await asyncio.to_thread(_write, payload, self._ttl, png, asyncio.get_running_loop())
        except (RedisError, KeyError, ValueError, OSError, RuntimeError, InternalError, UnsupportedAlgorithm) as exc:
            verbose_proxy_logger.warning("PII image comparison unavailable (%s)", type(exc).__name__)
            return None
        return str(payload.identifier)


def comparison_for(
    config: LocalPresidioConfig,
    data: Mapping[str, object],
    auth: UserAPIKeyAuth | None,
    headers: Mapping[str, object] | None = None,
) -> ImageComparison | None:
    vision: Final = config.attachment_vision
    metadata: Final = as_str_mapping(data.get("metadata")) or {}
    ttl: Final = originals_ttl(data)
    if not vision or not vision.comparison_ttl_seconds or metadata.get("pii_compare_images", bool(ttl)) is not True:
        return None
    if metadata.get("pii_retain_originals") is False or not permits_preview(config, data, auth, headers, ttl=ttl):
        return None
    duration: Final = vision.comparison_ttl_seconds
    return ImageComparison(
        min(ttl, duration) if ttl > 0 else ttl or duration,
        redacted_only=metadata.get("pii_compare_images") is not True,
    )
