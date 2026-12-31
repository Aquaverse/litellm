from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Final
from uuid import UUID

from litellm._logging import verbose_proxy_logger

from .preview_files import REJECTED_DIR, private_directory, read_file, write_file

_NAME: Final = re.compile(r"pii-[a-f0-9]{32}-(\d{10})\.enc")
MAX_BYTES: Final = 8 * 1024 * 1024


def enabled() -> bool:
    return os.name == "posix" and os.getenv("LITELLM_ARCHIVE_REJECTED_UPLOADS") == "1" and bool(os.getenv(REJECTED_DIR))


def remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        verbose_proxy_logger.warning("Could not remove expired PII image (%s)", type(exc).__name__)


def schedule_removal(path: Path, expires: float) -> None:
    delay: Final = expires - time.time()
    if delay <= 0:
        remove(path)
        return
    try:
        loop: Final = asyncio.get_running_loop()
    except RuntimeError:
        return
    loop.call_later(delay, loop.run_in_executor, None, remove, path)


def recover_expirations() -> None:
    if not enabled():
        return
    try:
        for path in private_directory(REJECTED_DIR).glob("pii-*.enc"):
            if match := _NAME.fullmatch(path.name):
                schedule_removal(path, int(match[1]))
    except (ValueError, OSError) as exc:
        verbose_proxy_logger.warning("Rejected image directory unavailable (%s)", type(exc).__name__)


def _path(identifier: UUID, expires: float) -> Path:
    return private_directory(REJECTED_DIR) / f"pii-{identifier.hex}-{int(expires)}.enc"


def delete(identifier: UUID, expires: float) -> None:
    if os.getenv(REJECTED_DIR):
        _path(identifier, expires).unlink(missing_ok=True)


def write(identifier: UUID, expires: float, key: bytes, png: bytes) -> Path:
    path: Final = _path(identifier, expires)
    write_file(path, identifier.bytes, key, png)
    return path


def read(identifier: UUID, expires: float, key: bytes) -> bytes:
    if not enabled() or expires <= time.time():
        return b""
    return read_file(_path(identifier, expires), identifier.bytes, key, MAX_BYTES)
