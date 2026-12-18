from datetime import date
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.proxy.management_endpoints.askpepio.gateway_calendar import Edit, Period, Selection, selection


@pytest.mark.parametrize(
    ("period", "start"),
    [
        ("today", "2026-12-18"),
        ("7d", "2026-12-12"),
        ("30d", "2026-11-19"),
        ("90d", "2026-09-20"),
        ("month", "2026-12-01"),
        ("1y", "2025-12-19"),
        ("all", None),
    ],
)
def test_explicit_period_overrides_company_start(period: Period, start: str | None) -> None:
    today: Final = date(2026, 12, 18)
    assert selection(period).bounds(today, date(2026, 12, 1)) == (
        period,
        date.fromisoformat(start) if start else None,
        today,
    )


def test_calendar_year_includes_leap_day_and_clamps_missing_anniversary() -> None:
    assert selection("1y").bounds(date(2024, 2, 29), None) == ("1y", date(2023, 3, 1), date(2024, 2, 29))
    assert selection("1y").bounds(date(2024, 3, 1), None) == ("1y", date(2023, 3, 2), date(2024, 3, 1))


def test_custom_start_includes_today_and_beats_the_default() -> None:
    today: Final = date(2026, 12, 18)
    default: Final = date(2026, 12, 1)
    earlier: Final = date(2026, 7, 1)
    assert selection().bounds(today, default) == ("default", default, today)
    assert selection().bounds(today, None) == ("30d", date(2026, 11, 19), today)
    assert selection(start=earlier).bounds(today, default) == ("custom", earlier, today)
    assert selection("custom", earlier, earlier).bounds(today, default) == ("custom", earlier, earlier)


@pytest.mark.parametrize(
    "query",
    [
        selection("all", date(2026, 1, 1)),
        selection("custom"),
        selection(end=date(2026, 1, 1)),
        selection(start=date(2026, 1, 5), end=date(2026, 1, 4)),
        selection(start=date(2026, 1, 5), end=date(2026, 1, 7)),
    ],
)
def test_ambiguous_or_future_ranges_fail(query: Selection) -> None:
    with pytest.raises(HTTPException) as error:
        query.bounds(date(2026, 1, 6), None)
    assert error.value.status_code == 422


@pytest.mark.parametrize("value", [0, "2026-02-29", "2026-01-01T00:00:00Z", "20260101"])
def test_settings_accept_calendar_dates_only(value: object) -> None:
    with pytest.raises(ValidationError):
        Edit.model_validate({"operation_id": "set", "expected_version": 0, "default_start_date": value})
