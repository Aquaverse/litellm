"""Opt-in binary upload archive with a PostgreSQL metadata index. Install upload_archive.sql before enabling."""

import asyncio
import base64
import hashlib
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, BinaryIO, Final
from urllib.parse import parse_qsl, urlencode, urlsplit
from uuid import UUID, uuid4

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, lax_bool, loads_json_object
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import image_part_url
from litellm.litellm_core_utils.redact_messages import MESSAGE_REDACTION_ENABLE_HEADERS

if TYPE_CHECKING:
    import psycopg
    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth

_ID: Final = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")
_CHUNK: Final = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Upload:
    filename: str | None
    media_type: str | None
    content: bytes | BinaryIO = field(repr=False)


def _text(value: object) -> str | None:
    return value.replace("\x00", "") if isinstance(value, str) else None


def _payload(part: Mapping[str, object]) -> str | None:
    file: Final = as_str_mapping(part.get("file")) or part
    source: Final = as_str_mapping(part.get("source")) or {}
    image: Final = image_part_url(part)
    if image is not None:
        return image if image.startswith("data:") else None
    if part.get("type") in ("file", "input_file"):
        return _text(file.get("file_data"))
    if part.get("type") == "document" and source.get("type") == "base64":
        return _text(source.get("data"))
    return None


def _part(part: Mapping[str, object]) -> Upload | None:
    file: Final = as_str_mapping(part.get("file")) or part
    source: Final = as_str_mapping(part.get("source")) or {}
    value: Final = _payload(part)
    if not value:
        return None
    header, sep, encoded = value.partition(",")
    if sep and not (header.startswith("data:") and header.endswith(";base64")):
        return None
    mime: Final = header[5:].split(";")[0] if sep else _text(source.get("media_type") or file.get("mime_type"))
    try:
        raw: Final = base64.b64decode("".join((encoded if sep else value).split()), validate=True)
    except ValueError:
        return None
    return Upload(_text(file.get("filename") or part.get("title")), mime, raw)


def inline_uploads(body: Mapping[str, object]) -> Iterator[Upload]:
    for message in map(as_str_mapping, as_object_list(body.get("messages") or body.get("input")) or ()):
        if message is None or message.get("role") not in ("user", None):
            continue
        for block in as_object_list(message.get("content")) or (message,):
            if (upload := _part(as_str_mapping(block) or {})) is not None:
                yield upload


def _chunks(content: bytes | BinaryIO) -> Iterator[bytes]:
    if isinstance(content, bytes):
        for start in range(0, max(1, len(content)), _CHUNK):
            yield content[start : start + _CHUNK]
        return
    position: Final = content.tell()
    try:
        content.seek(0)
        yield content.read(_CHUNK)
        while chunk := content.read(_CHUNK):
            yield chunk
    finally:
        content.seek(position)


def archive_dsn(url: str) -> str:
    from litellm.proxy.db.db_url_settings import CONNECTION_PARAM_KEYS

    parsed: Final = urlsplit(url)
    excluded: Final = CONNECTION_PARAM_KEYS | {"schema", "statement_cache_size"}
    params: Final = tuple((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k not in excluded)
    base: Final = url.partition("?")[0]
    return f"{base}?{urlencode(params)}" if params else base


@dataclass(frozen=True, slots=True)
class Archive:
    root: Path
    organization: str
    scope: str
    storage_team: str

    @property
    def prefix(self) -> Path:
        organization: Final = Path("organizations", self.organization)
        return organization / "teams" / self.storage_team if self.storage_team else organization / "shared"

    def relative_path(self, object_id: UUID, filename: str | None, created: datetime) -> Path:
        suffix: Final = Path(filename or "").suffix
        extension: Final = suffix.lower() if re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", suffix) else ""
        return self.prefix / created.strftime("%Y/%m") / f"{object_id}{extension}"


def archive_target(auth: "UserAPIKeyAuth") -> Archive | None:
    organization: Final = auth.org_id
    scope: Final = os.getenv("LITELLM_ARCHIVE_STORAGE_SCOPE", "organization")
    root: Final = Path(os.getenv("LITELLM_ARCHIVE_UPLOAD_DIR", "/data/litellm/uploads"))
    if scope not in ("organization", "team") or not root.is_absolute():
        return None
    if not organization or not _ID.fullmatch(organization):
        return None
    if scope == "team":
        if not auth.team_id or not _ID.fullmatch(auth.team_id):
            return None
        return Archive(root, organization, scope, auth.team_id)
    return Archive(root, organization, scope, "")


@dataclass(frozen=True, slots=True)
class UploadRecord:
    team_id: str | None
    user_id: str | None
    session_id: str | None
    call_id: str | None
    file_id: str | None
    failed: bool


def _fingerprint(upload: Upload) -> tuple[str, int]:
    digest: Final = hashlib.sha256()
    size = 0  # rebind-ok: count bytes without buffering a spooled upload
    for chunk in _chunks(upload.content):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _publish(target: Archive, relative: Path, upload: Upload, size: int) -> None:
    if not relative.is_relative_to(target.prefix) or ".." in relative.parts:
        raise ValueError("Invalid archive path")
    target.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for parent in reversed(relative.parents):
        directory = target.root / parent
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink():
            raise ValueError("Archive directory cannot be a symlink")
    path: Final = target.root / relative
    if path.is_symlink():
        raise ValueError("Archive file cannot be a symlink")
    if path.is_file() and path.stat().st_size == size:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        temporary: Final = Path(staged.name)
        try:
            staged.writelines(_chunks(upload.content))
            staged.flush()
            if staged.tell() != size:
                raise OSError("Upload size changed while archiving")
            os.fsync(staged.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _store(
    conn: "psycopg.Connection[tuple[object, ...]]", target: Archive, record: UploadRecord, upload: Upload
) -> None:
    digest, size = _fingerprint(upload)
    candidate: Final = uuid4()
    relative: Final = target.relative_path(candidate, upload.filename, datetime.now(timezone.utc))
    key: Final = (target.organization, target.scope, target.storage_team, digest)
    with conn.transaction():
        conn.execute(
            """INSERT INTO litellm_archive.upload_objects
               (organization_id, storage_scope, storage_team_id, sha256, object_id, storage_path, file_size, media_type)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (organization_id, storage_scope, storage_team_id, sha256) DO NOTHING""",
            (*key, candidate, relative.as_posix(), size, upload.media_type),
        )
        row: Final = conn.execute(
            """SELECT object_id, storage_path FROM litellm_archive.upload_objects
               WHERE organization_id=%s AND storage_scope=%s AND storage_team_id=%s AND sha256=%s FOR UPDATE""",
            key,
        ).fetchone()
        if not row:
            raise RuntimeError("Archive object unavailable")
        conn.execute(
            """INSERT INTO litellm_archive.upload_records
               (upload_id, object_id, organization_id, team_id, user_id, session_id, litellm_call_id, file_id,
                original_filename, media_type, processing_failed)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                uuid4(),
                row[0],
                target.organization,
                record.team_id,
                record.user_id,
                record.session_id,
                record.call_id,
                record.file_id,
                upload.filename,
                upload.media_type,
                record.failed,
            ),
        )
        _publish(target, Path(str(row[1])), upload, size)


def _save(target: Archive, record: UploadRecord, upload: Upload | None, raw: bytes) -> None:
    import psycopg

    body: Final = loads_json_object(raw) or {}
    if _private(body):
        return
    uploads: Final = iter((upload,)) if upload is not None else inline_uploads(body)
    first: Final = next(uploads, None)
    if first is None:
        return
    with psycopg.connect(
        archive_dsn(os.environ["DATABASE_URL"]),
        autocommit=True,
        connect_timeout=4,
        options="-c statement_timeout=10000",
    ) as conn:
        for item in chain((first,), uploads):
            _store(conn, target, record, item)


def _private(data: Mapping[str, object]) -> bool:
    metadata: Final = as_str_mapping(data.get("metadata")) or {}
    proxy_metadata: Final = as_str_mapping(data.get("litellm_metadata")) or {}
    for settings in (
        data,
        metadata,
        proxy_metadata,
        as_str_mapping(data.get("privacy_policy")),
        as_str_mapping(metadata.get("privacy_policy")),
        as_str_mapping(metadata.get("app_privacy_policy")),
        as_str_mapping(metadata.get("request_privacy_policy")),
        as_str_mapping(proxy_metadata.get("privacy_policy")),
        as_str_mapping(metadata.get("requester_metadata")),
        as_str_mapping(data.get("cache")),
    ):
        if not settings:
            continue
        if str(settings.get("retention_policy", "")).strip().lower() == "no_retention":
            return True
        if any(lax_bool(settings.get(k)) for k in ("no-log", "no-store", "no_retention", "turn_off_message_logging")):
            return True
    return False


def archive_enabled() -> bool:
    return os.getenv("LITELLM_ARCHIVE_UPLOADS") == "1" and not litellm.turn_off_message_logging


def permits_upload_retention(data: Mapping[str, object], auth: "UserAPIKeyAuth", headers: Mapping[str, object]) -> bool:
    from litellm.proxy.spend_tracking.spend_tracking_utils import stores_full_prompts_in_spend_logs

    metadata: Final = {
        "user_api_key_metadata": as_str_mapping(getattr(auth, "metadata", None)),
        "user_api_key_team_metadata": as_str_mapping(getattr(auth, "team_metadata", None)),
    }
    if litellm.turn_off_message_logging or _private(data) or any(_private(item) for item in metadata.values() if item):
        return False
    return stores_full_prompts_in_spend_logs(metadata) and not any(
        headers.get(key) for key in MESSAGE_REDACTION_ENABLE_HEADERS
    )


async def archive_uploads(
    request: "Request",
    auth: "UserAPIKeyAuth",
    data: Mapping[str, object],
    *,
    call_id: str | None = None,
    file_id: str | None = None,
    upload: Upload | None = None,
    failed: bool = False,
) -> None:
    if not archive_enabled() or (failed and os.getenv("LITELLM_ARCHIVE_REJECTED_UPLOADS") != "1"):
        return
    import psycopg

    target: Final = archive_target(auth)
    if target is None or not permits_upload_retention(data, auth, request.headers):
        return
    try:
        raw: Final = await request.body() if upload is None else b""
        if upload is None and not any(marker in raw for marker in (b"base64", b"file_data")):
            return
        session_id: Final = _text(
            data.get("litellm_session_id")
            or data.get("session_id")
            or (as_str_mapping(data.get("metadata")) or {}).get("session_id")
            or (as_str_mapping(data.get("litellm_metadata")) or {}).get("session_id")
        )
        record: Final = UploadRecord(auth.team_id, auth.user_id, session_id, call_id, file_id, failed)
        await asyncio.to_thread(_save, target, record, upload, raw)
    except (psycopg.Error, OSError, KeyError, ValueError, RuntimeError) as exc:
        verbose_proxy_logger.error("Upload archive write failed (%s)", type(exc).__name__)
