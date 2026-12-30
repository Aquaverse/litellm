"""Compare synthetic client cases, restricted managed audits, and independent receiver exports offline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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
    http_status: int | None = None
    origin_sha256: Digest | None = None
    policy_version: int | None = None
    provider_request_id_sha256: Digest | None = None
    upstream_gateway_call_id_sha256: Digest | None = None
    stream: bool | None = None
    stream_completed: bool | None = None


class Audit(_Record):
    status: Name
    outbound_attempts: tuple[Attempt, ...] | None = None


class Receipt(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    source: Literal["provider", "gateway"]
    receipt_sha256: Digest
    model_group: Name
    http_status: int
    origin_sha256: Digest
    restricted_marker_seen: bool
    stream_completed: bool | None = None


class Receiver(_Record):
    complete: bool
    receipts: tuple[Receipt, ...]


def _matches(case: Case, attempt: Attempt, receipt: Receipt) -> bool:
    digest: Final = (
        attempt.provider_request_id_sha256 if receipt.source == "provider" else attempt.upstream_gateway_call_id_sha256
    )
    expected: Final = case.backup if attempt.kind == "fallback" else case.primary
    return (
        digest == receipt.receipt_sha256
        and not receipt.restricted_marker_seen
        and attempt.state == "headers"
        and attempt.model_group == receipt.model_group == expected
        and attempt.policy_version == case.policy_version
        and attempt.origin_sha256 == receipt.origin_sha256 == case.origin_sha256
        and attempt.http_status == receipt.http_status
        and attempt.stream is not None
        and attempt.stream_completed == receipt.stream_completed
        and (not attempt.stream or receipt.http_status != 200 or receipt.stream_completed is not None)
    )


def _verified(case: Case, audit: Audit, receiver: Receiver) -> bool:
    attempts: Final = audit.outbound_attempts
    if attempts is None or not receiver.complete or len(attempts) != len(receiver.receipts):
        return False
    if case.blocked:
        return not attempts and audit.status in ("blocked", "denied")
    kinds: Final = tuple(event.kind for event in attempts)
    if audit.status in ("blocked", "denied") or kinds not in (
        ("primary",),
        ("primary", "retry"),
        ("primary", "fallback"),
        ("primary", "retry", "fallback"),
    ):
        return False
    return all(_matches(case, a, r) for a, r in zip(attempts, receiver.receipts, strict=True))


def compare(cases: tuple[Case, ...], audits: tuple[Audit, ...], received: tuple[Receiver, ...]) -> tuple[int, int]:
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
    return sum(
        _verified(case, by_id[case.request_id], returns[case.request_id])
        for case in cases
        if case.request_id in by_id and case.request_id in returns
    ), len(cases)


def main() -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "audits", "receivers"):
        parser.add_argument(name, type=Path)
    files: Final = parser.parse_args()
    try:
        matched, total = compare(
            TypeAdapter(tuple[Case, ...]).validate_json(files.cases.read_bytes()),
            TypeAdapter(tuple[Audit, ...]).validate_json(files.audits.read_bytes()),
            TypeAdapter(tuple[Receiver, ...]).validate_json(files.receivers.read_bytes()),
        )
    except (OSError, ValidationError, ValueError):
        sys.stderr.write("Invalid, duplicate, or inconsistent batch input\n")
        return 2
    sys.stdout.write(json.dumps({"verified": matched, "client_requests": total}) + "\n")
    return int(matched != total)


if __name__ == "__main__":
    raise SystemExit(main())
