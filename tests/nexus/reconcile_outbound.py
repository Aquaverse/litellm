"""Compare synthetic client cases, restricted managed audits, and independent receiver exports offline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Name = Annotated[str, Field(min_length=1, max_length=256)]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    request_id: Name


class Case(_Record):
    primary: Name
    backup: Name | None = None
    policy_version: int
    origin_sha256: Digest
    blocked: bool


class Attempt(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    attempt_id: Name
    state: str | None = None
    model_group: str | None = None
    kind: str | None = None
    reason: str | None = None
    http_status: int | None = None
    origin_sha256: Digest | None = None
    policy_version: int | None = None
    provider_request_id_sha256: Digest | None = None
    provider_response_id_sha256: Digest | None = None
    upstream_gateway_call_id_sha256: Digest | None = None
    stream: bool | None = None
    stream_completed: bool | None = None


class Audit(_Record):
    status: Name
    outbound_attempts: tuple[Attempt, ...] | None = None


class Receipt(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    source: Literal["provider", "provider_response", "gateway"]
    receipt_sha256: Digest
    model_group: Name
    http_status: int
    origin_sha256: Digest
    restricted_marker_seen: bool
    stream_completed: bool | None = None


class Receiver(_Record):
    complete: bool
    receipts: tuple[Receipt, ...]


def _receipt_ids(attempt: Attempt) -> Mapping[str, str | None]:
    return {
        "provider": attempt.provider_request_id_sha256,
        "provider_response": attempt.provider_response_id_sha256,
        "gateway": attempt.upstream_gateway_call_id_sha256,
    }


def _audit_claims(audits: tuple[Audit, ...]) -> Iterator[tuple[str, str, str]]:
    for audit in audits:
        for attempt in audit.outbound_attempts or ():
            if attempt.origin_sha256 is None:
                continue
            for source, digest in _receipt_ids(attempt).items():
                if digest is not None:
                    yield source, attempt.origin_sha256, digest


def _matches(case: Case, attempt: Attempt, receipt: Receipt) -> bool:
    digest: Final = _receipt_ids(attempt)[receipt.source]
    expected: Final = case.backup if attempt.kind == "fallback" else case.primary
    return (
        digest == receipt.receipt_sha256
        and attempt.state == "headers"
        and attempt.model_group == receipt.model_group == expected
        and attempt.policy_version == case.policy_version
        and attempt.origin_sha256 == receipt.origin_sha256 == case.origin_sha256
        and attempt.http_status == receipt.http_status
        and 200 <= receipt.http_status <= 599
        and attempt.stream is not None
        and attempt.stream_completed == receipt.stream_completed
        and (receipt.stream_completed is not None) == (attempt.stream and receipt.http_status == 200)
    )


@dataclass(frozen=True, slots=True)
class Result:
    case_index: int
    result: str
    attempt_index: int | None = None


def _valid_route(case: Case, attempts: tuple[Attempt, ...]) -> bool:
    kinds: Final = tuple(event.kind for event in attempts)
    if kinds not in (
        ("primary",),
        ("primary", "retry"),
        ("primary", "fallback"),
        ("primary", "retry", "fallback"),
    ):
        return False
    if attempts[0].reason is not None or ("fallback" in kinds and case.backup in (None, case.primary)):
        return False
    # A transport failure without headers cannot be confirmed by an HTTP receipt.
    return all(
        previous.http_status in (429, 502, 503, 504)
        and current.reason in (None, f"http_{previous.http_status}")
        and current.stream == previous.stream
        for previous, current in pairwise(attempts)
    )


def _evidence_gap(index: int, attempts: tuple[Attempt, ...], receipts: tuple[Receipt, ...]) -> Result | None:
    for number, receipt in enumerate(receipts, start=1):
        if receipt.restricted_marker_seen:
            return Result(index, "restricted_marker", number)
    for number, attempt in enumerate(attempts, start=1):
        if attempt.state == "reserved":
            return Result(index, "dispatch_unconfirmed", number)
        if attempt.state == "dispatched":
            return Result(index, "missing_headers", number)
        if attempt.state != "headers":
            return Result(index, "unknown_attempt_state", number)
        if attempt.http_status is None:
            return Result(index, "missing_http_status", number)
        if not any(_receipt_ids(attempt).values()):
            return Result(index, "missing_receipt_id", number)
        if attempt.stream is None:
            return Result(index, "unknown_stream_mode", number)
        if attempt.stream and attempt.http_status == 200 and attempt.stream_completed is None:
            return Result(index, "unknown_stream_completion", number)
    return None


def _result(
    index: int,
    case: Case,
    audit: Audit | None,
    receiver: Receiver | None,
    require_provider: bool,
    ambiguous: frozenset[tuple[str, str, str]],
) -> Result:
    if audit is None or audit.outbound_attempts is None:
        return Result(index, "missing_audit" if audit is None else "unknown_attempts")
    if receiver is None or not receiver.complete:
        return Result(index, "missing_receiver" if receiver is None else "incomplete_receiver")
    attempts: Final = audit.outbound_attempts
    if not case.blocked and (gap := _evidence_gap(index, attempts, receiver.receipts)):
        return gap
    if len(attempts) != len(receiver.receipts):
        return Result(index, "attempt_count_mismatch")
    if case.blocked:
        blocked: Final = not attempts and audit.status in ("blocked", "denied")
        return Result(index, "verified" if blocked else "block_mismatch")
    if audit.status not in ("pending", "settled", "unpriced", "failed") or not _valid_route(case, attempts):
        return Result(index, "invalid_route_or_outcome")
    for number, (attempt, receipt) in enumerate(zip(attempts, receiver.receipts, strict=True), start=1):
        if not _matches(case, attempt, receipt):
            return Result(index, "receipt_mismatch", number)
        if require_provider and receipt.source == "gateway":
            return Result(index, "provider_receipt_required", number)
        if (receipt.source, receipt.origin_sha256, receipt.receipt_sha256) in ambiguous:
            return Result(index, "ambiguous_receipt", number)
    return Result(index, "verified")


def reconcile(
    cases: tuple[Case, ...],
    audits: tuple[Audit, ...],
    received: tuple[Receiver, ...],
    *,
    require_provider: bool = False,
) -> tuple[Result, ...]:
    client_ids: Final = {c.request_id for c in cases}
    if not cases or len(cases) != len(client_ids):
        raise ValueError("Expected unique client cases")
    by_id: Final = {a.request_id: a for a in audits}
    returns: Final = {r.request_id: r for r in received}
    if len(by_id) != len(audits) or len(returns) != len(received) or (by_id.keys() | returns.keys()) - client_ids:
        raise ValueError("Unexpected or duplicate request")
    attempts: Final = Counter(a.attempt_id for row in audits for a in row.outbound_attempts or ())
    receipts: Final = Counter(r.receipt_sha256 for row in received for r in row.receipts)
    if any(n > 1 for n in attempts.values()) or any(n > 1 for n in receipts.values()):
        raise ValueError("Reused attempt or receipt")
    claims: Final = Counter(_audit_claims(audits))
    ambiguous: Final = frozenset(key for key, count in claims.items() if count > 1)
    return tuple(
        _result(index, case, by_id.get(case.request_id), returns.get(case.request_id), require_provider, ambiguous)
        for index, case in enumerate(cases, start=1)
    )


def compare(cases: tuple[Case, ...], audits: tuple[Audit, ...], received: tuple[Receiver, ...]) -> tuple[int, int]:
    results: Final = reconcile(cases, audits, received)
    return sum(r.result == "verified" for r in results), len(results)


def main() -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "audits", "receivers"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--details", action="store_true", help="Report the first gap by one-based row and attempt")
    parser.add_argument("--require-provider", action="store_true", help="Reject next-hop gateway receipts")
    files: Final = parser.parse_args()
    try:
        results: Final = reconcile(
            TypeAdapter(tuple[Case, ...]).validate_json(files.cases.read_bytes()),
            TypeAdapter(tuple[Audit, ...]).validate_json(files.audits.read_bytes()),
            TypeAdapter(tuple[Receiver, ...]).validate_json(files.receivers.read_bytes()),
            require_provider=files.require_provider,
        )
    except (OSError, ValidationError, ValueError):
        sys.stderr.write("Invalid, duplicate, or inconsistent batch input\n")
        return 2
    matched: Final = sum(r.result == "verified" for r in results)
    details: Final = {"results": tuple(asdict(r) for r in results)} if files.details else {}
    sys.stdout.write(json.dumps({"verified": matched, "client_requests": len(results), **details}) + "\n")
    return int(matched != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
