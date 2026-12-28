import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

from litellm.llms.chatgpt.quota import Limits, Window, fetch_limits

_WEEK: Final = Window(used_percent=40, limit_window_seconds=604800, reset_at=900000)
_SHORT: Final = Window(used_percent=70, limit_window_seconds=18000, reset_at=301000)


@pytest.mark.parametrize(
    ("limits", "weight"),
    [
        (Limits(primary_window=_SHORT, secondary_window=_WEEK), 30),
        (Limits(primary_window=_WEEK, secondary_window=_SHORT), 30),
        (Limits(primary_window=_WEEK), 60),
        (Limits(primary_window=_WEEK, allowed=False), 0),
        (Limits(primary_window=_WEEK, limit_reached=True), 0),
        (Limits(), 0),
    ],
)
def test_tightest_reported_window_controls_remaining_share(limits: Limits, weight: float) -> None:
    assert limits.remaining == weight


@pytest.mark.parametrize("used", ["nan", "-3", "101", "20", "bad"])
def test_invalid_or_late_headers_cannot_clear_exhaustion(used: str) -> None:
    paused: Final = Limits(primary_window=Window(used_percent=100, limit_window_seconds=18000, reset_at=301000))
    headers: Final = {
        "x-codex-primary-used-percent": used,
        "x-codex-primary-window-minutes": "300",
        "x-codex-primary-reset-at": "301000",
    }
    assert paused.with_headers(headers, 300000) == paused


def test_partial_headers_match_duration_and_preserve_the_other_window() -> None:
    before: Final = Limits(primary_window=_SHORT, secondary_window=_WEEK)
    updated: Final = before.with_headers(
        {
            "x-codex-primary-used-percent": "100",
            "x-codex-primary-window-minutes": "10080",
            "x-codex-primary-reset-at": "900000",
        },
        300000,
    )
    assert updated.primary_window == _SHORT
    assert updated.remaining == 0
    assert updated.next_check(899992) == 900000


@pytest.mark.asyncio
async def test_usage_request_uses_configured_workspace_and_only_retains_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    auth: Final = tmp_path / "subscription.json"
    auth.write_text(json.dumps({"account_id": "workspace", "access_token": "<TOKEN>", "expires_at": 4102444800}))
    with respx.mock as transport:
        route: Final = transport.get("https://chatgpt.com/backend-api/wham/usage").respond(
            json={"rate_limit": {"primary_window": _WEEK.model_dump()}, "email": "user@example.com"}
        )
        result: Final = await fetch_limits(str(auth))
        request: Final = route.calls.last.request
    assert request.headers["chatgpt-account-id"] == "workspace"
    assert request.headers["authorization"] == "Bearer " + "<TOKEN>"
    assert result == Limits(primary_window=_WEEK)


@pytest.mark.asyncio
async def test_usage_request_never_follows_redirects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    auth: Final = tmp_path / "subscription.json"
    auth.write_text(json.dumps({"access_token": "<TOKEN>", "expires_at": 4102444800}))
    with respx.mock as transport:
        transport.get("https://chatgpt.com/backend-api/wham/usage").mock(
            return_value=httpx.Response(307, headers={"location": "https://example.com/"})
        )
        assert await fetch_limits(str(auth)) is None


def test_exhaustion_with_an_incomplete_reset_header_pauses_until_rechecked() -> None:
    before: Final = Limits(primary_window=_SHORT)
    after: Final = before.with_headers(
        {"x-codex-primary-used-percent": "101", "x-codex-primary-window-minutes": "300"}, 300000
    )
    assert (after.remaining, after.next_check(300000)) == (0, 300030)
