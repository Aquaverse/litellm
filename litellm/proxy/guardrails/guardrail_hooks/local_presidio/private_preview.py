from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final
from uuid import UUID, uuid4

from cryptography.exceptions import InternalError, UnsupportedAlgorithm
from pydantic import BaseModel, Field

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper, get_salt_key
from litellm.proxy.openai_files_endpoints.upload_archive import permits_upload_retention

from . import preview_files
from .config import LocalPresidioConfig

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth


_MODE: Final = "LITELLM_PII_RETAIN_ORIGINALS"
_MAX_BYTES: Final = 64 * 1024
PERMANENT: Final = -1


def originals_ttl(data: Mapping[str, object]) -> int:
    mode: Final = os.getenv(_MODE)
    if mode not in ("1", "request"):
        return 0
    metadata: Final = as_str_mapping(data.get("metadata")) or {}
    if metadata.get("pii_retain_originals", mode == "1") is not True:
        return 0
    try:
        ttl: Final = int(os.getenv("LITELLM_PII_ORIGINALS_TTL_SECONDS", "3600"))
    except ValueError:
        return 0
    return ttl if ttl == PERMANENT or 0 < ttl <= 86400 else 0


def permits_preview(
    config: LocalPresidioConfig,
    data: Mapping[str, object],
    auth: UserAPIKeyAuth | None,
    headers: Mapping[str, object] | None = None,
    *,
    ttl: int,
) -> bool:
    from litellm.proxy.proxy_server import master_key

    from .recipient_policy import extract_privacy_constraints
    from .tiered_policy import evaluate_policy_intersection

    request: Final = as_str_mapping(data.get("proxy_server_request")) or {}
    actual_headers: Final = headers if headers is not None else as_str_mapping(request.get("headers")) or {}
    if not master_key or not auth or not permits_upload_retention(data, auth, actual_headers):
        return False
    limits: Final = extract_privacy_constraints(data, config)
    if limits.local_only or limits.no_retention or limits.allowed_raw_entities:
        return False
    policies: Final = (evaluate_policy_intersection(None, config), evaluate_policy_intersection(data, config))
    if any(tier.local_only or tier.no_retention or not tier.allow_ui_restore for tier in policies):
        return False
    if ttl == PERMANENT:
        return preview_files.configured()
    return bool(os.getenv("REDIS_URL") and get_salt_key())


def write_encrypted(key: str, payload: BaseModel, ttl: int) -> None:
    from redis import Redis

    encrypted: Final = encrypt_value_helper(payload.model_dump_json())
    with Redis.from_url(os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2) as client:
        if not client.set(key, encrypted, ex=ttl):
            raise RuntimeError("PII preview was not saved")


def read_encrypted(key: str, label: str) -> str | None:
    from redis import Redis

    if not os.getenv("REDIS_URL"):
        return None
    with Redis.from_url(os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2) as client:
        value: Final = client.get(key)
    return decrypt_value_helper(value.decode(), label) if isinstance(value, bytes) else None


def delete_temporary(key: str) -> bool:
    from redis import Redis

    if not os.getenv("REDIS_URL"):
        return False
    with Redis.from_url(os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2) as client:
        return bool(client.delete(key))


def _text_parts(content: object) -> tuple[str, ...]:
    if isinstance(content, str):
        return (content,) if content else ()
    return tuple(
        text
        for item in as_object_list(content) or ()
        if (part := as_str_mapping(item))
        and part.get("type") in ("text", "input_text")
        and isinstance(text := part.get("text"), str)
        and text
    )


def _user_text(data: Mapping[str, object]) -> tuple[str, ...]:
    payload: Final = data.get("messages", data.get("input", data.get("prompt")))
    items: Final = as_object_list(payload) or ()
    if items and (last := as_str_mapping(items[-1])) and last.get("role") == "user":
        return _text_parts(last.get("content"))
    if "messages" in data or any("role" in (as_str_mapping(item) or {}) for item in items):
        return ()
    return _text_parts(payload)


def _text_key(identifier: UUID) -> str:
    return f"local_presidio:original-text:{identifier}"


class OriginalText(BaseModel, frozen=True):
    identifier: UUID = Field(default_factory=uuid4)
    expires: float | None
    parts: tuple[str, ...] = Field(repr=False)

    @classmethod
    def capture(
        cls, data: Mapping[str, object], config: LocalPresidioConfig, auth: UserAPIKeyAuth | None
    ) -> OriginalText | None:
        ttl: Final = originals_ttl(data)
        if not ttl or not permits_preview(config, data, auth, ttl=ttl):
            return None
        parts: Final = _user_text(data)
        if not parts or sum(map(len, parts)) > _MAX_BYTES or any(";base64," in part.lower() for part in parts):
            return None
        if sum(len(part.encode("utf-8", "surrogatepass")) for part in parts) > _MAX_BYTES:
            return None
        return cls(expires=None if ttl == PERMANENT else time.time() + ttl, parts=parts)

    async def save(self, data: Mapping[str, object], *, blocked: bool) -> str | None:
        if not blocked and self.parts == _user_text(data):
            return None
        from redis.exceptions import RedisError

        try:
            if self.expires is None:
                await asyncio.to_thread(preview_files.store, "text", self.identifier, self.model_dump_json().encode())
            else:
                ttl: Final = math.ceil(self.expires - time.time())
                if ttl <= 0:
                    return None
                await asyncio.to_thread(write_encrypted, _text_key(self.identifier), self, ttl)
        except (RedisError, KeyError, ValueError, OSError, RuntimeError, InternalError, UnsupportedAlgorithm) as exc:
            verbose_proxy_logger.warning("PII original text unavailable (%s)", type(exc).__name__)
            return None
        return str(self.identifier)


def read_original_text(identifier: UUID) -> tuple[str, ...]:
    if os.getenv(_MODE) not in ("1", "request"):
        return ()
    if archived := preview_files.load("text", identifier):
        original: Final = OriginalText.model_validate_json(archived)
        return original.parts if original.identifier == identifier and original.expires is None else ()
    raw: Final = read_encrypted(_text_key(identifier), "pii_original_text")
    if not raw:
        return ()
    payload: Final = OriginalText.model_validate_json(raw)
    if payload.identifier != identifier or payload.expires is None or payload.expires <= time.time():
        return ()
    return payload.parts


def delete_original_text(identifier: UUID) -> bool:
    return preview_files.delete("text", identifier) or delete_temporary(_text_key(identifier))
