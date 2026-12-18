"""Repair organization billing from receipts without duplicating task charges."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final, Literal, Self

from fastapi import HTTPException
from pydantic import Field, TypeAdapter, ValidationError, model_validator

from .gateway_ledger import Entry, Settings, publish, reconcile
from .gateway_policy import Contract, Identifier, Rate, Revision
from .store import GatewayDB

_STALE_MINUTES: Final = 15


class Correction(Revision):
    action: Literal["release", "price", "adjust"]
    evidence_id: Identifier
    expected_status: Literal["pending", "unpriced", "settled"]
    expected_amount_micros: int | None = Field(default=None, ge=0)
    rate_version: Identifier | None = None
    amount_micros: int | None = Field(default=None, ge=0, le=100_000_000_000_000)

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        state: Final = {"release": "pending", "price": "unpriced", "adjust": "settled"}
        if self.expected_status != state[self.action] or (self.action == "price") != (self.rate_version is not None):
            raise ValueError("Expected action, status, and price version to agree")
        if self.action == "adjust":
            if self.amount_micros is None or self.expected_amount_micros is None:
                raise ValueError("Provide both the old and new net amounts")
        elif self.amount_micros is not None or self.expected_amount_micros is not None:
            raise ValueError("Unexpected amount")
        return self


class Receipt(Contract):
    request_id: str
    operation: Correction
    previous_status: str
    previous_amount_micros: int | None
    previous_reservation_micros: int
    previous_rate: Rate | None
    status: str
    amount_micros: int | None
    rate: Rate | None


class HistoricRate(Contract):
    org_id: str
    model: str
    starts_at: datetime
    ends_at: datetime
    rate: Rate


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _verified_price(entry: Entry, version: str | None) -> Rate:
    if entry.snapshot.rate:
        if entry.snapshot.rate.version != version:
            raise HTTPException(409, "price_version_conflict")
        return entry.snapshot.rate
    try:
        history: Final = TypeAdapter(tuple[HistoricRate, ...]).validate_json(
            os.getenv("ASKPEPIO_CNY_RATE_HISTORY", "[]")
        )
    except ValidationError:
        raise HTTPException(503, "invalid_rate_history") from None
    matches: Final = tuple(
        r.rate
        for r in history
        if (r.org_id, r.model) == (entry.org_id, entry.model)
        and _utc(r.starts_at) <= _utc(entry.created_at) < _utc(r.ends_at)
    )
    if len(matches) != 1 or matches[0].version != version:
        raise HTTPException(409, "historical_rate_required")
    return matches[0]


def _replacement(entry: Entry, op: Correction) -> Entry:
    if entry.status != op.expected_status or entry.amount != op.expected_amount_micros:
        raise HTTPException(409, "charge_changed")
    if entry.snapshot.correction_version != op.expected_version:
        raise HTTPException(409, "revision_conflict")
    snapshot: Final = entry.snapshot.model_copy(update={"correction_version": op.expected_version + 1})
    if op.action == "release":
        if _utc(entry.created_at) > datetime.now(timezone.utc) - timedelta(minutes=_STALE_MINUTES):
            raise HTTPException(409, "reservation_in_flight")
        return entry.model_copy(update={"reserved": 0, "status": "failed", "snapshot": snapshot})
    if op.action == "adjust":
        return entry.model_copy(
            update={"amount": op.amount_micros, "snapshot": snapshot.model_copy(update={"manual_amount": True})}
        )
    usage: Final = entry.usage
    if not usage or (usage.billable_tokens and not (usage.billable_input or usage.billable_output)):
        raise HTTPException(409, "receipt_breakdown_required")
    rate: Final = _verified_price(entry, op.rate_version)
    return entry.model_copy(
        update={
            "status": "settled",
            "reserved": 0,
            "amount": rate.price(usage.billable_input, usage.billable_output),
            "snapshot": snapshot.model_copy(update={"rate": rate}),
        }
    )


async def repair(db: GatewayDB, org: str, request_id: str, actor: str, op: Correction) -> Settings:
    """Called within the same organization lock as admission and budget publication."""
    previous: Final = await db.query_raw(
        """SELECT version,payload,actor,resource FROM "AskPepio_GatewayRevision" WHERE org_id=$1 AND operation_id=$2""",
        org,
        op.operation_id,
    )
    if previous:
        row: Final = previous[0]
        if row["actor"] != actor or not str(row["resource"]).startswith("correction/"):
            raise HTTPException(409, "operation_conflict")
        receipt: Final = Receipt.model_validate(row["payload"])
        if receipt.operation != op or receipt.request_id != request_id:
            raise HTTPException(409, "operation_conflict")
        return Settings(version=op.expected_version + 1, payload=receipt.model_dump(mode="json"))
    await reconcile(db, org, request_id=request_id)
    rows: Final = await db.query_raw(
        """SELECT * FROM "AskPepio_GatewayCall" WHERE org_id=$1 AND request_id=$2 FOR UPDATE""", org, request_id
    )
    if not rows:
        raise HTTPException(404, "unknown_request")
    old: Final = Entry.model_validate(rows[0])
    new: Final = _replacement(old, op)
    evt: Final = Receipt(
        request_id=request_id,
        operation=op,
        previous_status=old.status,
        previous_rate=old.snapshot.rate,
        previous_amount_micros=old.amount,
        previous_reservation_micros=old.reserved,
        amount_micros=new.amount,
        status=new.status,
        rate=new.snapshot.rate,
    )
    saved: Final = await publish(db, org, "correction/" + old.call_id, actor, op, evt)
    await db.query_raw(
        """UPDATE "AskPepio_GatewayCall" SET status=$3,reserved=$4,amount=$5,snapshot=$6::jsonb
        WHERE org_id=$1 AND call_id=$2 RETURNING call_id""",
        org,
        old.call_id,
        new.status,
        new.reserved,
        new.amount,
        new.snapshot.model_dump_json(),
    )
    return saved


async def exceptions(db: GatewayDB, org: str, limit: int, offset: int) -> tuple[Entry, ...]:
    await reconcile(db, org)
    rows: Final = await db.query_raw(
        """SELECT * FROM "AskPepio_GatewayCall" WHERE org_id=$1 AND
           (status='unpriced' OR (status='pending' AND created_at<=
            (now() AT TIME ZONE 'UTC')-($2::int * interval '1 minute')))
        ORDER BY created_at,call_id LIMIT $3 OFFSET $4""",
        org,
        _STALE_MINUTES,
        limit,
        offset,
    )
    return tuple(Entry.model_validate(row) for row in rows)


async def history(db: GatewayDB, org: str, request_id: str) -> tuple[Mapping[str, object], ...]:
    rows: Final = await db.query_raw(
        """SELECT r.version,r.created_at,r.actor,r.payload FROM "AskPepio_GatewayRevision" r
        JOIN "AskPepio_GatewayCall" c ON c.org_id=r.org_id AND r.resource='correction/'||c.call_id
        WHERE c.org_id=$1 AND c.request_id=$2 ORDER BY r.version""",
        org,
        request_id,
    )
    return tuple(rows)
