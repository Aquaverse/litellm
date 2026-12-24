import base64
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Final
from uuid import UUID

import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.openai_files_endpoints.upload_archive import (
    Upload,
    _chunks,
    _private,
    _publish,
    archive_dsn,
    archive_target,
    inline_uploads,
)


def test_chat_preserves_original_bytes_and_excludes_links_and_assistant_history() -> None:
    data: Final = b"\x00\xff" * 6000
    encoded: Final = base64.b64encode(data).decode()
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}
    document: Final = {"type": "file", "file": {"filename": "example.pdf", "file_data": encoded}}
    remote: Final = {"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}
    invalid: Final = {"type": "file", "file": {"file_data": "invalid!"}}
    messages: Final = [
        {"role": "assistant", "content": [image]},
        {"role": "user", "content": [image, remote, invalid, document]},
    ]
    assert tuple(inline_uploads({"messages": messages})) == (
        Upload(None, "image/png", data),
        Upload("example.pdf", None, data),
    )


def test_responses_and_messages_attachments() -> None:
    blocks: Final = [
        {"type": "input_image", "image_url": "data:image/jpeg;base64,YQ=="},
        {"type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,Yg=="},
        {"type": "input_file", "file_id": "file-123"},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "Yw=="}},
    ]
    assert tuple(inline_uploads({"input": [{"role": "user", "content": blocks}]})) == (
        Upload(None, "image/jpeg", b"a"),
        Upload("a.pdf", "application/pdf", b"b"),
        Upload(None, "application/pdf", b"c"),
    )


def test_spooled_upload_is_read_from_start_and_position_is_restored() -> None:
    data: Final = b"x" * (5 * 1024 * 1024) + b"\x00y"
    stream: Final = io.BytesIO(data)
    stream.seek(20)
    assert b"".join(_chunks(stream)) == data
    assert stream.tell() == 20


@pytest.mark.parametrize(
    "data",
    [
        {"no-log": True},
        {"metadata": {"no_retention": True}},
        {"metadata": {"privacy_policy": {"no_retention": True}}},
        {"litellm_metadata": {"privacy_policy": {"no_retention": True}}},
        {"privacy_policy": {"no_retention": True}},
        {"cache": {"no-store": True}},
        {"metadata": {"turn_off_message_logging": "true"}},
    ],
)
def test_retention_opt_out(data: dict[str, object]) -> None:
    assert _private(data)
    assert not _private({"metadata": {"turn_off_message_logging": False}})


def test_postgres_connection_omits_proxy_pool_arguments_but_keeps_tls() -> None:
    url: Final = "postgresql://localhost/db?connection_limit=8&pool_timeout=15&sslmode=verify-full&schema=public"
    assert archive_dsn(url) == "postgresql://localhost/db?sslmode=verify-full"


def test_archive_dsn_preserves_local_socket_url() -> None:
    assert archive_dsn("postgresql:///test?schema=public&host=%2Ftmp") == "postgresql:///test?host=%2Ftmp"


@pytest.mark.parametrize(("scope", "folder"), (("organization", "shared"), ("team", "teams/sales")))
def test_original_bytes_are_private_and_partitioned_by_authenticated_owner_and_month(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scope: str, folder: str
) -> None:
    monkeypatch.setenv("LITELLM_ARCHIVE_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("LITELLM_ARCHIVE_STORAGE_SCOPE", scope)
    target: Final = archive_target(UserAPIKeyAuth(org_id="org", team_id="sales"))
    assert target is not None
    uid: Final = UUID(int=42)
    upload: Final = Upload("../../untrusted.PDF", "application/pdf", b"\x00\xffdoc")
    relative: Final = target.relative_path(uid, upload.filename, datetime(2025, 3, 1, tzinfo=timezone.utc))
    assert relative == Path("organizations", "org", folder, "2025", "03", f"{uid}.pdf")
    _publish(target, relative, upload, 5)
    path: Final = tmp_path / relative
    assert path.read_bytes() == b"\x00\xffdoc"
    assert path.stat().st_mode & 0o077 == 0
    assert tuple(path.parent.iterdir()) == (path,)


@pytest.mark.parametrize(
    ("org", "team", "scope"),
    (
        (None, "sales", "organization"),
        ("../org", None, "organization"),
        ("org", None, "team"),
        ("org", "../sales", "team"),
        ("org", "sales", "typo"),
    ),
)
def test_invalid_owner_never_falls_back_to_shared_storage(
    monkeypatch: pytest.MonkeyPatch, org: str | None, team: str | None, scope: str
) -> None:
    monkeypatch.setenv("LITELLM_ARCHIVE_STORAGE_SCOPE", scope)
    assert archive_target(UserAPIKeyAuth(org_id=org, team_id=team)) is None


def test_archive_refuses_symlinked_organization_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LITELLM_ARCHIVE_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("LITELLM_ARCHIVE_STORAGE_SCOPE", "organization")
    target: Final = archive_target(UserAPIKeyAuth(org_id="org"))
    assert target is not None
    (tmp_path / "organizations").mkdir()
    (tmp_path / "organizations" / "org").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        _publish(target, target.prefix / "file", Upload(None, None, b"data"), 4)
    assert not (tmp_path / "shared").exists()
