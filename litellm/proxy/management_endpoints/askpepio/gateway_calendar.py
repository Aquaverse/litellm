"""Beijing calendar reports for enterprise usage and settled CNY charges."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException, Query
from pydantic import BeforeValidator, TypeAdapter

from .gateway_ledger import reconcile, revision
from .gateway_policy import Contract, Revision
from .gateway_reports import BJ
from .store import GatewayDB

Period: TypeAlias = Literal["today", "7d", "30d", "90d", "month", "1y", "all", "custom"]
_DAY: Final = timedelta(days=1)
_MAX_DENSE_DAYS: Final = 3660
_TIMESTAMP: Final = TypeAdapter(datetime)


def _strict_date(value: object) -> object:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return value
    raise ValueError("Expected YYYY-MM-DD")


CalendarDate: TypeAlias = Annotated[date, BeforeValidator(_strict_date)]


class Preferences(Contract):
    default_start_date: CalendarDate | None


class Edit(Revision):
    default_start_date: CalendarDate | None


class Selection(Contract):
    period: Period | None
    start: date | None
    end: date | None
    member_id: str | None
    instance_id: str | None
    model: str | None

    def bounds(self, today: date, default: date | None) -> tuple[str, date | None, date]:
        if self.start is not None or self.end is not None or self.period == "custom":
            if (
                self.period not in (None, "custom")
                or self.start is None
                or not self.start <= (self.end or today) <= today
            ):
                raise HTTPException(422, "invalid_date_range")
            return "custom", self.start, self.end or today
        if self.period is None and default is not None:
            return "default", default, today
        period: Final = self.period or "30d"
        if period == "all":
            return period, None, today
        if period == "month":
            return period, today.replace(day=1), today
        if period == "1y":
            day: Final = 28 if (today.month, today.day) == (2, 29) else today.day
            return period, today.replace(year=today.year - 1, day=day) + _DAY, today
        days: Final = {"today": 1, "7d": 7, "30d": 30, "90d": 90}[period]
        return period, today - _DAY * (days - 1), today


def selection(
    period: Annotated[Period | None, Query(alias="range")] = None,
    start: Annotated[CalendarDate | None, Query(alias="from")] = None,
    end: Annotated[CalendarDate | None, Query(alias="to")] = None,
    member_id: str | None = None,
    instance_id: str | None = None,
    model: str | None = None,
) -> Selection:
    return Selection(period=period, start=start, end=end, member_id=member_id, instance_id=instance_id, model=model)


class Day(Contract):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    unknown_split: int = 0
    charged: int = 0
    pending: int = 0
    settled_micros: int = 0
    reserved_micros: int = 0

    def summary(self, usage: bool, money: bool) -> Mapping[str, object]:
        tokens: Final = {
            "calls": self.calls,
            "input_tokens": None if self.unknown_split else self.input_tokens,
            "output_tokens": None if self.unknown_split else self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        cost: Final = {
            "currency": "CNY",
            "settled_micros": self.settled_micros,
            "pending_estimate_micros": self.reserved_micros,
            "pending_count": self.pending,
            "charged_request_count": self.charged,
            "status": "pending" if self.pending else "settled" if self.charged else "no_ledger",
        }
        return {**(tokens if usage else {}), **({"cost": cost} if money else {})}


class Result(Contract):
    earliest: date | None
    day: date | None
    metrics: Day | None
    has_unattributed: bool


_SCOPE: Final = """
    org_id=$1 AND ($2::text IS NULL OR member_id=$2) AND ($3::text IS NULL OR instance_id=$3)
    AND ($4::text IS NULL OR model=$4)
    AND (($7::boolean AND calls>0) OR ($8::boolean AND (charged>0 OR pending>0)))
"""
_REPORT: Final = f"""
WITH grouped AS (
    SELECT day, sum(calls) AS calls, sum(input_tokens) AS input_tokens, sum(output_tokens) AS output_tokens,
        sum(total_tokens) AS total_tokens, sum(unknown_split) AS unknown_split, sum(charged) AS charged,
        sum(pending) AS pending, sum(settled_micros) AS settled_micros, sum(reserved_micros) AS reserved_micros,
        coalesce(bool_or(calls>0 AND (member_id='' OR instance_id='')),false) AS has_unattributed
    FROM "AskPepio_DailySummary" WHERE {_SCOPE}
        AND day BETWEEN coalesce($5::text::date,'-infinity'::date) AND $6::text::date
    GROUP BY GROUPING SETS ((day),())
)
SELECT (SELECT min(day)::text FROM "AskPepio_DailySummary" WHERE {_SCOPE}) AS earliest, day::text, has_unattributed,
    CASE WHEN calls IS NOT NULL THEN to_jsonb(g) - 'day' - 'has_unattributed' END AS metrics
FROM grouped g ORDER BY g.day NULLS FIRST
"""


async def report(
    db: GatewayDB, org: str, query: Selection, *, usage: bool, money: bool, now: datetime
) -> Mapping[str, object]:
    settings: Final = await revision(db, org, "reporting")
    default: Final = Preferences.model_validate(settings.payload).default_start_date if settings.version else None
    period, start, end = query.bounds(now.astimezone(BJ).date(), default)
    if money:
        await reconcile(db, org)
    coverage: Final = await db.query_raw("SELECT askpepio_start_reporting($1) AS started", org)
    rows: Final = await db.query_raw(
        _REPORT,
        org,
        query.member_id,
        query.instance_id,
        query.model,
        start.isoformat() if start else None,
        end.isoformat(),
        usage,
        money,
    )
    since: Final = _TIMESTAMP.validate_python(coverage[0]["started"]).astimezone(BJ)
    total: Final = Result.model_validate(rows[0])
    first: Final = start or total.earliest
    measured: Final = {r.day: r.metrics for r in (Result.model_validate(row) for row in rows[1:]) if r.metrics}
    size: Final = (end - first).days + 1 if first else 0
    dates: Final = (
        tuple(first + _DAY * i for i in range(size))
        if first is not None and size <= _MAX_DENSE_DAYS
        else tuple(day for day in measured if day is not None)
    )
    zero: Final = Day()
    return {
        "range": period,
        "from": first,
        "to": end,
        "timezone": "Asia/Shanghai",
        "default_start_date": default,
        "settings_version": settings.version,
        "earliest_available_date": total.earliest,
        "tracking_since": since,
        "coverage": "available_history" if first is None or first <= since.date() else "tracked",
        **({"has_unattributed": total.has_unattributed} if usage else {}),
        "sparse": size > _MAX_DENSE_DAYS,
        "totals": (total.metrics or zero).summary(usage, money),
        "days": tuple({"date": day, **measured.get(day, zero).summary(usage, money)} for day in dates),
    }
