import base64
import json
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.llms.chatgpt.quota import Limits, Window
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.codex_accounts import management
from litellm.proxy.management_endpoints.codex_accounts.database import Accounts
from litellm.proxy.management_endpoints.codex_accounts.device import Account
from litellm.proxy.management_endpoints.codex_accounts.management import Binding, CodexAllowance, view
from litellm.router_utils.pre_call_checks.chatgpt_quota import Snapshot


def _claims(payload: object) -> str:
    encoded: Final = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return ".".join(("header", encoded, "signature"))


def _account() -> Account:
    return Account(
        account_id="workspace",
        access_token=_claims({"https://api.openai.com/profile": {"email": "fallback@example.com"}}),
        id_token=_claims({"email": "user@example.com"}),
        refresh_token="private",
        expires_at=1000,
    )


def test_dashboard_shows_only_public_fields_and_identifies_windows_by_duration() -> None:
    limits: Final = Limits(
        primary_window=Window(used_percent=12.5, limit_window_seconds=604800, reset_at=2000),
        secondary_window=Window(used_percent=101, limit_window_seconds=18000, reset_at=1100),
    )
    snapshot: Final = Snapshot(check_at=1100, limits=limits)
    links: Final = (Binding("b", "pool", "private-ref"), Binding("a", "other", "private-ref"))
    row: Final = view("id", _account(), links, snapshot)
    assert row.model_dump() == {
        "id": "id",
        "email": "user@example.com",
        "groups": ("other", "pool"),
        "deployment_ids": ("a", "b"),
        "five_hour": {"remaining_percent": 0, "resets_at": 1100},
        "weekly": {"remaining_percent": 87.5, "resets_at": 2000},
        "status": "exhausted",
        "active_requests": None,
        "max_concurrency": None,
        "prompt_cache": (),
    }
    paused: Final = _account().model_copy(update={"paused": True})
    assert view("id", paused, links, snapshot).status == "paused"


def test_weekly_only_account_keeps_unknown_reset_and_absent_short_window() -> None:
    account: Final = _account().model_copy(update={"id_token": "no-email"})
    limits: Final = Limits(primary_window=Window(used_percent=25, limit_window_seconds=604800))
    links: Final = (Binding("a", "group", "mine"),)
    row: Final = view("id", account, links, Snapshot(check_at=2000, limits=limits))
    assert row.email == "fallback@example.com"
    assert row.five_hour is None
    assert row.weekly == CodexAllowance(remaining_percent=75, resets_at=None)
    assert row.status == "active"
    assert view("id", account, (), None).status == "unassigned"
    assert view("id", account, links, None).status == "unavailable"
    assert view("id", account, links, Snapshot(check_at=2000, needs_auth=True)).status == "reauthorize"


@pytest.mark.asyncio
async def test_accounts_in_one_group_only_list_their_own_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    db: Final = AsyncMock(spec=Accounts)
    db.rows.return_value = [
        SimpleNamespace(id=name, credential_name=name, credential_b64="unreadable") for name in ("one", "two")
    ]
    links: Final = (Binding("a", "pool", "two"), Binding("b", "pool", "one"), Binding("c", "other", "one"))
    monkeypatch.setattr(management, "bindings", AsyncMock(return_value=links))
    rows: Final = await management.list_accounts(db)
    assert [(r.id, r.deployment_ids, r.status) for r in rows] == [
        ("one", ("b", "c"), "unavailable"),
        ("two", ("a",), "unavailable"),
    ]


@pytest.mark.asyncio
async def test_partial_model_deletion_keeps_paused_credentials_for_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    db: Final = AsyncMock(spec=Accounts)
    db.lookup.return_value = SimpleNamespace(credential_name="mine")
    db.store = AsyncMock()
    db.store.read.return_value = ""
    db.store.replace.return_value = True
    links: Final = (Binding("a", "first", "mine"), Binding("b", "first", "other"), Binding("c", "second", "mine"))
    monkeypatch.setattr(management, "bindings", AsyncMock(return_value=links))
    deleted: Final[list[str]] = []

    async def remove(*, model_info: management.ModelInfoDelete, user_api_key_dict: UserAPIKeyAuth) -> None:
        deleted.append(model_info.id)
        if model_info.id == "c":
            raise RuntimeError("model service offline")

    monkeypatch.setattr(management, "delete_model", remove)
    with pytest.raises(RuntimeError, match="offline"):
        await management.delete_account(db, "account", UserAPIKeyAuth())
    assert deleted == ["a", "c"]
    db.change.assert_awaited_once_with("account", paused=True)
    db.remove.assert_not_awaited()
