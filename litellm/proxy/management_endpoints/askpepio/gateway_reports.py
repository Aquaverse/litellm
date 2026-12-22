"""Separate audit, usage and billing projections over the same logical requests."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from datetime import timedelta, timezone
from decimal import Decimal
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter

from .gateway_ledger import Entry, Manifest
from .gateway_policy import Hit

_SOURCES: Final = TypeAdapter(tuple[str, ...])
_HITS: Final = TypeAdapter(tuple[Hit, ...])

Group: TypeAlias = Literal["member", "instance", "model", "date", "provider", "source"]
BJ: Final = timezone(timedelta(hours=8))


def tokens(row: Entry) -> Mapping[str, object]:
    return {
        "request_id": row.request_id,
        "model": row.model,
        "status": row.status,
        "usage": row.usage.model_dump() if row.usage else None,
    }


def charge(row: Entry) -> Mapping[str, object]:
    return {
        **tokens(row),
        "created_at": row.created_at,
        "member_id": row.member_id,
        "instance_id": row.instance_id,
        "agent_id": row.agent_id,
        "run_id": row.run_id,
        "source": "gateway",
        "snapshot": row.snapshot.model_dump(mode="json"),
        "amount_micros": row.amount,
        "reserved_micros": row.reserved,
        "currency": "CNY",
    }


def redaction(row: Entry) -> str:
    if row.audit.get("outcome") != "replaced":
        return "unmasked"
    sources: Final = _SOURCES.validate_python(row.audit.get("sources", ())) or frozenset(
        hit.source for hit in _HITS.validate_python(row.audit.get("hits", ()))
    )
    if len(sources) > 1:
        return "body_and_attachments"
    return "attachments_only" if "attachment" in sources else "body_only"


def audit(row: Entry) -> Mapping[str, object]:
    return {
        **tokens(row),
        "created_at": row.created_at,
        "member_id": row.member_id,
        "instance_id": row.instance_id,
        "agent_id": row.agent_id,
        "run_id": row.run_id,
        "redaction": redaction(row),
        "audit": row.audit,
    }


def totals(
    rows: tuple[Entry, ...], show_cost: bool, *, confirmed_empty: bool = False, incomplete: bool = False
) -> Mapping[str, object]:
    used: Final = tuple(r.usage for r in rows if r.usage)
    pending: Final = sum(1 for r in rows if r.status in ("pending", "unpriced"))
    known: Final = bool(rows) or confirmed_empty
    partial: Final = incomplete or any(r.status == "pending" for r in rows)
    status: Final = "partial" if partial else "complete" if known else "unknown"
    summary: Final = {
        "usage_status": status,
        "request_count": len(rows),
        "attempt_count": sum(u.attempts for u in used),
        "denied_count": sum(1 for r in rows if r.status in ("denied", "blocked")),
        "input_tokens": sum(u.input_tokens for u in used) if known else None,
        "output_tokens": sum(u.output_tokens for u in used) if known else None,
        "total_tokens": sum(u.total_tokens for u in used) if known else None,
    }
    if not show_cost:
        return summary
    return {
        **summary,
        "cost": {
            "currency": "CNY",
            "settled_micros": sum(r.amount or 0 for r in rows) if known else None,
            "pending_estimate_micros": sum(r.reserved for r in rows),
            "pending_count": pending,
            "charged_request_count": sum(r.amount is not None for r in rows),
            "billable_tokens": sum(u.billable_tokens for u in used),
            "status": "pending" if incomplete or pending else "settled" if known else "unknown",
        },
    }


def group_key(row: Entry, by: Group) -> str:
    if by == "provider":
        return (
            row.snapshot.provider_name
            or (row.usage.provider if row.usage else None)
            or (row.snapshot.rate.provider if row.snapshot.rate else "unknown")
        )
    if by == "date":
        return row.created_at.astimezone(BJ).date().isoformat()
    if by == "source":
        return "gateway"
    return row.model if by == "model" else row.member_id if by == "member" else row.instance_id


def analysis(rows: tuple[Entry, ...], by: Group, show_cost: bool) -> tuple[Mapping[str, object], ...]:
    groups: Final[dict[str, list[Entry]]] = {}  # mutable-ok: group ledger entries in a single pass
    for row in rows:
        groups.setdefault(group_key(row, by), []).append(row)
    amount: Final = sum(r.amount or 0 for r in rows) if show_cost else 0
    return tuple(
        {
            "key": k,
            **totals(tuple(group), show_cost),
            **({"share": sum(r.amount or 0 for r in group) / amount if amount else None} if show_cost else {}),
        }
        for k, group in sorted(groups.items())
    )


def task(
    run_id: str,
    rows: tuple[Entry, ...],
    show_cost: bool,
    offset: int = 0,
    limit: int = 100,
    *,
    manifest: Manifest | None = None,
) -> Mapping[str, object]:
    scoped: Final = tuple(r for r in rows if r.run_id == run_id)
    return {
        "run_id": run_id,
        **totals(
            scoped,
            show_cost,
            confirmed_empty=manifest is not None and not manifest.request_ids,
            incomplete=(
                bool(scoped)
                if manifest is None
                else frozenset(manifest.request_ids) != frozenset(r.request_id for r in scoped)
            ),
        ),
        "models": analysis(scoped, "model", show_cost),
        "requests": tuple(charge(r) if show_cost else tokens(r) for r in scoped[offset : offset + limit]),
    }


def export(rows: tuple[Entry, ...]) -> str:
    output: Final = io.StringIO()
    writer: Final = csv.writer(output, quoting=csv.QUOTE_ALL)
    writer.writerow(
        (
            "time_bj",
            "member",
            "instance",
            "model",
            "provider",
            "run_id",
            "request_id",
            "input",
            "output",
            "input_per_million",
            "output_per_million",
            "status",
            "CNY",
        )
    )
    for r in rows:
        rate = r.snapshot.rate
        cells = (
            r.created_at.astimezone(BJ).isoformat(),
            r.member_id,
            r.instance_id,
            r.model,
            group_key(r, "provider"),
            r.run_id or "",
            r.request_id,
            r.usage.billable_input if r.usage else "",
            r.usage.billable_output if r.usage else "",
            rate.input_price if rate else "",
            rate.output_price if rate else "",
            r.status,
            f"{Decimal(r.amount) / 1000000:.6f}" if r.amount is not None else "",
        )
        writer.writerow("'" + str(v) if str(v).lstrip().startswith(("=", "+", "-", "@")) else str(v) for v in cells)
    return "\ufeff" + output.getvalue()
