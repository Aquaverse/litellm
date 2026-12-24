import os
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.openai_files_endpoints import upload_archive
from litellm.proxy.openai_files_endpoints.upload_archive import Archive, Upload, UploadRecord, _store


def test_binary_object_is_shared_only_within_its_scope_and_preserves_each_upload(tmp_path: Path) -> None:
    org: Final = uuid4().hex
    other: Final = uuid4().hex
    shared: Final = Archive(tmp_path, org, "organization", "")
    content: Final = b"\x00file\xff"
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.transaction(force_rollback=True):
        conn.execute(Path(upload_archive.__file__).with_suffix(".sql").read_text())
        for team, target in (
            ("one", shared),
            ("two", shared),
            ("one", Archive(tmp_path, other, "organization", "")),
            ("one", Archive(tmp_path, org, "team", "one")),
            ("two", Archive(tmp_path, org, "team", "two")),
        ):
            record = UploadRecord(team, "owner", "session", uuid4().hex, None, False)
            _store(conn, target, record, Upload(f"{team}.pdf", "application/pdf", content))
        objects: Final = conn.execute(
            """SELECT storage_path, file_size FROM litellm_archive.upload_objects
               WHERE organization_id IN (%s,%s)""",
            (org, other),
        ).fetchall()
        assert len(objects) == 4
        assert all(size == len(content) and (tmp_path / path).read_bytes() == content for path, size in objects)
        assert len(tuple(tmp_path.rglob("*.pdf"))) == 4
        records: Final = conn.execute(
            """SELECT team_id, original_filename, object_id FROM litellm_archive.upload_records
               JOIN litellm_archive.upload_objects USING (organization_id, object_id)
               WHERE organization_id=%s AND storage_scope='organization' ORDER BY team_id""",
            (org,),
        ).fetchall()
        assert [(team, name) for team, name, _ in records] == [("one", "one.pdf"), ("two", "two.pdf")]
        assert records[0][2] == records[1][2]

        (tmp_path / "blocked").touch()
        with pytest.raises(FileExistsError):
            _store(
                conn,
                Archive(tmp_path / "blocked", org, "organization", ""),
                UploadRecord(None, None, None, "failed", None, False),
                Upload(None, None, b"other"),
            )
        assert conn.execute(
            "SELECT count(*) FROM litellm_archive.upload_records WHERE organization_id IN (%s,%s)", (org, other)
        ).fetchone() == (5,)
