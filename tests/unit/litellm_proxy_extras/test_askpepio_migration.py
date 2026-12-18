import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from litellm_proxy_extras.destructive_migrations import split_statements
from litellm_proxy_extras.migration_recovery import is_inert_migration
from litellm_proxy_extras.request_log_indexes import (
    REQUEST_LOG_INDEXES,
    RequestLogIndex,
    filter_request_log_index_diff,
)

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
PRIMARY_SCHEMA: Final = REPO_ROOT / "litellm" / "schema.prisma"
SCHEMA_PATHS: Final[tuple[Path, ...]] = (
    PRIMARY_SCHEMA,
    REPO_ROOT / "litellm" / "proxy" / "schema.prisma",
    REPO_ROOT / "litellm" / "proxy-extras" / "litellm_proxy_extras" / "schema.prisma",
)
MIGRATIONS_DIR: Final = REPO_ROOT / "litellm" / "proxy-extras" / "litellm_proxy_extras" / "migrations"
ASKPEPIO_MIGRATION_GLOB: Final = "*_add_askpepio_control_plane"
SPEND_LOGS_ORG_INDEX_NAME: Final = "LiteLLM_SpendLogs_organization_id_startTime_idx"
DML_KEYWORDS: Final = frozenset({"UPDATE", "DELETE", "INSERT", "MERGE", "TRUNCATE", "DROP"})
FORBIDDEN_REQUEST_LOG_TABLES: Final = frozenset({"LiteLLM_SpendLogs", "LiteLLM_ErrorLogs", "LiteLLM_SpendLogToolIndex"})


def _model_body(schema: str, model: str) -> str:
    match: Final = re.search(rf"model {re.escape(model)} \{{(.*?)\n\}}", schema, re.DOTALL)
    assert match is not None, f"Missing model {model} in schema.prisma"
    return match.group(1)


def _model_fields(body: str) -> Mapping[str, str]:
    fields: dict[str, str] = {}
    for raw_line in body.splitlines():
        line: Final = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("@@"):
            continue
        parts: Final = line.split(maxsplit=1)
        if len(parts) == 2:
            fields[parts[0]] = parts[1]
    return MappingProxyType(fields)


def _model_directives(body: str) -> tuple[str, ...]:
    return tuple(
        re.sub(r"\s+", "", raw_line.strip()) for raw_line in body.splitlines() if raw_line.strip().startswith("@@")
    )


def _askpepio_migration_file() -> Path:
    matches: Final = tuple(sorted(MIGRATIONS_DIR.glob(ASKPEPIO_MIGRATION_GLOB)))
    assert len(matches) == 1, f"Expected exactly 1 AskPepio migration directory, found {matches}"
    migration_sql: Final = matches[0] / "migration.sql"
    assert migration_sql.is_file(), f"Missing migration.sql in {matches[0]}"
    return migration_sql


class TestSchemaSyncAndSpendLogIndex:
    @pytest.mark.parametrize("schema_path", SCHEMA_PATHS, ids=("root", "proxy", "proxy-extras"))
    def test_all_three_prisma_schema_copies_are_byte_identical(self, schema_path: Path) -> None:
        assert schema_path.is_file(), schema_path
        assert schema_path.read_bytes() == PRIMARY_SCHEMA.read_bytes(), (
            f"{schema_path} has drifted from {PRIMARY_SCHEMA}"
        )

    def test_spend_logs_declares_organization_starttime_index_and_registers_it(self) -> None:
        schema: Final = PRIMARY_SCHEMA.read_text(encoding="utf-8")
        directives: Final = _model_directives(_model_body(schema, "LiteLLM_SpendLogs"))
        assert "@@index([organization_id,startTime])" in directives

        matches: Final = tuple(index for index in REQUEST_LOG_INDEXES if index.name == SPEND_LOGS_ORG_INDEX_NAME)
        assert matches == (
            RequestLogIndex(
                "LiteLLM_SpendLogs",
                SPEND_LOGS_ORG_INDEX_NAME,
                '("organization_id", "startTime")',
            ),
        )
        assert matches[0].columns == ("organization_id", "startTime")
        assert matches[0].predicate is None

    def test_no_instance_revocation_table_exists_in_schema(self) -> None:
        schema: Final = PRIMARY_SCHEMA.read_text(encoding="utf-8")
        assert re.search(r"\bmodel\s+InstanceRevocation\b", schema) is None


class TestAskPepioSidecarModels:
    @pytest.mark.parametrize(
        ("model", "required_fields", "required_directives"),
        (
            (
                "AskPepio_AdminGrant",
                (
                    ("grant_id", ("String", "@id", "@default(uuid())")),
                    ("issuer", ("String",)),
                    ("subject", ("String",)),
                    ("litellm_user_id", ("String", "@unique")),
                    ("role", ("String",)),
                    ("scopes", ("String[]", "@default([])")),
                    ("status", ("String", '@default("active")')),
                    ("created_at", ("DateTime", "@default(now())")),
                    ("updated_at", ("DateTime", "@updatedAt")),
                ),
                ("@@unique([issuer,subject])",),
            ),
            (
                "AskPepio_MgmtSession",
                (
                    ("token_hash", ("String", "@id")),
                    ("jti", ("String",)),
                    ("client_id", ("String",)),
                    ("issuer", ("String",)),
                    ("subject", ("String",)),
                    ("litellm_user_id", ("String",)),
                    ("sid", ("String",)),
                    ("org_id", ("String?",)),
                    ("target_type", ("String?",)),
                    ("target_org_id", ("String?",)),
                    ("member_id", ("String?",)),
                    ("instance_id", ("String?",)),
                    ("scopes", ("String[]", "@default([])")),
                    ("is_revocation_marker", ("Boolean", "@default(false)")),
                    ("expires_at", ("DateTime",)),
                    ("revoked_at", ("DateTime?",)),
                    ("created_at", ("DateTime", "@default(now())")),
                ),
                ("@@index([issuer,subject,sid])", "@@index([expires_at])"),
            ),
            (
                "AskPepio_InstanceKeyBinding",
                (
                    ("binding_id", ("String", "@id", "@default(uuid())")),
                    ("org_id", ("String",)),
                    ("member_id", ("String",)),
                    ("instance_id", ("String",)),
                    ("key_id", ("String", "@unique")),
                    ("binding_version", ("Int",)),
                    ("is_current", ("Boolean", "@default(true)")),
                    ("status", ("String", '@default("active")')),
                    ("block_reason", ("String?",)),
                    ("team_id", ("String?",)),
                    ("created_at", ("DateTime", "@default(now())")),
                    ("updated_at", ("DateTime", "@updatedAt")),
                ),
                (
                    "@@unique([org_id,member_id,instance_id,binding_version])",
                    "@@index([org_id,member_id,instance_id,is_current])",
                    "@@index([org_id,key_id])",
                ),
            ),
            (
                "AskPepio_Operation",
                (
                    ("id", ("String", "@id", "@default(uuid())")),
                    ("caller", ("String",)),
                    ("org_id", ("String", '@default("")')),
                    ("action", ("String",)),
                    ("operation_id", ("String",)),
                    ("request_digest", ("String",)),
                    ("status", ("String",)),
                    ("http_status", ("Int?",)),
                    ("response_summary", ("Json?",)),
                    ("error_code", ("String?",)),
                    ("error_message", ("String?",)),
                    ("created_at", ("DateTime", "@default(now())")),
                    ("updated_at", ("DateTime", "@updatedAt")),
                ),
                ("@@unique([caller,org_id,action,operation_id])", "@@index([operation_id])"),
            ),
        ),
        ids=("AskPepio_AdminGrant", "AskPepio_MgmtSession", "AskPepio_InstanceKeyBinding", "AskPepio_Operation"),
    )
    def test_sidecar_model_declares_required_fields_and_indexes(
        self,
        model: str,
        required_fields: tuple[tuple[str, tuple[str, ...]], ...],
        required_directives: tuple[str, ...],
    ) -> None:
        schema: Final = PRIMARY_SCHEMA.read_text(encoding="utf-8")
        body: Final = _model_body(schema, model)
        fields: Final = _model_fields(body)
        directives: Final = _model_directives(body)

        for field_name, tokens in required_fields:
            assert field_name in fields, f"Missing field {model}.{field_name}"
            field_spec: Final = fields[field_name]
            for token in tokens:
                assert token in field_spec, f"Expected {token!r} on {model}.{field_name}, got {field_spec!r}"

        for directive in required_directives:
            assert directive in directives, f"Missing directive {directive} on {model}: {directives}"


class TestAskPepioMigrationSql:
    def test_migration_starts_with_lock_timeout_and_is_not_inert(self) -> None:
        sql: Final = _askpepio_migration_file().read_text(encoding="utf-8")
        assert is_inert_migration(sql) is False
        statements: Final = split_statements(sql)
        assert len(statements) == 15
        assert statements[0] == "SET LOCAL lock_timeout = '10s';"

    @pytest.mark.parametrize(
        ("table_name", "primary_key"),
        (
            ("AskPepio_AdminGrant", "grant_id"),
            ("AskPepio_MgmtSession", "token_hash"),
            ("AskPepio_InstanceKeyBinding", "binding_id"),
            ("AskPepio_Operation", "id"),
        ),
    )
    def test_migration_creates_each_sidecar_table_idempotently(self, table_name: str, primary_key: str) -> None:
        statements: Final = split_statements(_askpepio_migration_file().read_text(encoding="utf-8"))
        table_statements: Final = tuple(
            stmt for stmt in statements if re.match(rf'^CREATE TABLE IF NOT EXISTS "{table_name}"\s*\(', stmt)
        )
        assert len(table_statements) == 1, f"Expected idempotent CREATE TABLE IF NOT EXISTS for {table_name}"
        assert f'PRIMARY KEY ("{primary_key}")' in table_statements[0]

    @pytest.mark.parametrize(
        ("unique", "index_name", "table_name", "columns"),
        (
            (True, "AskPepio_AdminGrant_litellm_user_id_key", "AskPepio_AdminGrant", '("litellm_user_id")'),
            (True, "AskPepio_AdminGrant_issuer_subject_key", "AskPepio_AdminGrant", '("issuer", "subject")'),
            (
                False,
                "AskPepio_MgmtSession_issuer_subject_sid_idx",
                "AskPepio_MgmtSession",
                '("issuer", "subject", "sid")',
            ),
            (False, "AskPepio_MgmtSession_expires_at_idx", "AskPepio_MgmtSession", '("expires_at")'),
            (
                True,
                "AskPepio_InstanceKeyBinding_key_id_key",
                "AskPepio_InstanceKeyBinding",
                '("key_id")',
            ),
            (
                True,
                "AskPepio_InstanceKeyBinding_org_id_member_id_instance_id_bi_key",
                "AskPepio_InstanceKeyBinding",
                '("org_id", "member_id", "instance_id", "binding_version")',
            ),
            (
                False,
                "AskPepio_InstanceKeyBinding_org_id_member_id_instance_id_is_idx",
                "AskPepio_InstanceKeyBinding",
                '("org_id", "member_id", "instance_id", "is_current")',
            ),
            (
                False,
                "AskPepio_InstanceKeyBinding_org_id_key_id_idx",
                "AskPepio_InstanceKeyBinding",
                '("org_id", "key_id")',
            ),
            (
                True,
                "AskPepio_Operation_caller_org_id_action_operation_id_key",
                "AskPepio_Operation",
                '("caller", "org_id", "action", "operation_id")',
            ),
            (False, "AskPepio_Operation_operation_id_idx", "AskPepio_Operation", '("operation_id")'),
        ),
    )
    def test_migration_creates_each_sidecar_index_idempotently(
        self, unique: bool, index_name: str, table_name: str, columns: str
    ) -> None:
        statements: Final = split_statements(_askpepio_migration_file().read_text(encoding="utf-8"))
        keyword: Final = "CREATE UNIQUE INDEX IF NOT EXISTS" if unique else "CREATE INDEX IF NOT EXISTS"
        expected: Final = f'{keyword} "{index_name}" ON "{table_name}" {columns};'
        assert expected in statements

    def test_migration_contains_no_dml_and_no_spend_log_indexes(self) -> None:
        sql: Final = _askpepio_migration_file().read_text(encoding="utf-8")
        assert filter_request_log_index_diff(sql) == sql
        for table in FORBIDDEN_REQUEST_LOG_TABLES:
            assert table not in sql, f"Request-log table {table} must not appear in AskPepio migration"

        statements: Final = split_statements(sql)
        for stmt in statements[1:]:
            leading: Final = stmt.split(maxsplit=1)[0].upper()
            assert leading == "CREATE", f"Unexpected non-CREATE DDL statement: {stmt}"
            assert "IF NOT EXISTS" in stmt, f"Non-idempotent DDL statement: {stmt}"
            words: Final = frozenset(re.findall(r"\b[A-Z]+\b", stmt.upper()))
            assert not (words & DML_KEYWORDS), f"Disallowed DML keyword in migration statement: {stmt}"
