import json
import sys
from pathlib import Path
from typing import Final
from xml.etree import ElementTree

import pytest

from tests.nexus import run


def _report(directory: Path, *names: str, status: str = "passed") -> Path:
    directory.mkdir(exist_ok=True)
    path: Final = directory / "integration.xml"
    root: Final = ElementTree.Element("testsuite")
    for name in names:
        case = ElementTree.SubElement(root, "testcase", classname="gateway", name=name)
        if status != "passed":
            ElementTree.SubElement(case, status)
    ElementTree.ElementTree(root).write(path)
    return path


@pytest.fixture
def pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(run, "HERE", tmp_path)
    monkeypatch.setitem(run.BASELINE_COUNTS, "integration", 1)
    manifest: Final = {"revision": "example", "passed": {"integration": [run.case_id("gateway::access[member]")]}}
    (tmp_path / "baseline.json").write_text(json.dumps(manifest))
    return tmp_path


def test_replaced_parameter_fails_even_if_both_merge_reports_have_the_same_passing_count(pinned: Path) -> None:
    before: Final = _report(pinned / "before", "access[admin]")
    after: Final = _report(pinned / "after", "access[admin]")
    assert not run.summarize(after, before.parent)


def test_merge_comparison_also_protects_cases_added_after_the_fixed_baseline(pinned: Path) -> None:
    before: Final = _report(pinned / "before", "access[member]", "access[admin]")
    after: Final = _report(pinned / "after", "access[member]")
    assert run.summarize(after, None)
    assert not run.summarize(after, before.parent)


def test_additional_passing_case_is_allowed(pinned: Path) -> None:
    before: Final = _report(pinned / "before", "access[member]")
    after: Final = _report(pinned / "after", "access[admin]", "access[member]")
    assert run.summarize(after, before.parent)


@pytest.mark.parametrize("status", ["failure", "error", "skipped"])
def test_nonpassing_case_fails_without_a_before_report(pinned: Path, status: str) -> None:
    assert not run.summarize(_report(pinned, "access[member]", status=status), None)


def test_independent_receipts_use_the_client_denominator_and_explicit_zero() -> None:
    from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receipt, Receiver, compare

    case: Final = Case(
        request_id="r", primary="primary", backup="backup", origin_sha256="a" * 64, policy_version=2, blocked=False
    )
    blocked: Final = case.model_copy(update={"request_id": "b", "blocked": True})
    first: Final = Attempt(
        attempt_id="a",
        state="headers",
        kind="primary",
        model_group="primary",
        policy_version=2,
        origin_sha256=case.origin_sha256,
        http_status=504,
        provider_request_id_sha256="1" * 64,
        stream=False,
    )
    last: Final = first.model_copy(
        update={
            "attempt_id": "z",
            "kind": "fallback",
            "model_group": "backup",
            "http_status": 200,
            "provider_request_id_sha256": None,
            "upstream_gateway_call_id_sha256": "2" * 64,
        }
    )
    audit: Final = Audit(request_id="r", status="settled", outbound_attempts=(first, last))
    denied: Final = Audit(request_id="b", status="blocked", outbound_attempts=())
    first_receipt: Final = Receipt(
        source="provider",
        model_group="primary",
        http_status=504,
        origin_sha256="a" * 64,
        receipt_sha256="1" * 64,
        restricted_marker_seen=False,
    )
    last_receipt: Final = Receipt(
        source="gateway",
        model_group="backup",
        http_status=200,
        origin_sha256="a" * 64,
        receipt_sha256="2" * 64,
        restricted_marker_seen=False,
    )
    actual: Final = Receiver(request_id="r", complete=True, receipts=(first_receipt, last_receipt))
    empty: Final = Receiver(request_id="b", complete=True, receipts=())
    assert compare((case, blocked), (audit, denied), (actual, empty)) == (2, 2)
    assert compare((case, blocked), (audit, denied), (actual,)) == (1, 2)
    assert compare((blocked,), (Audit(request_id="b", status="blocked"),), (empty,)) == (0, 1)
    assert compare((case,), (audit,), (actual.model_copy(update={"complete": False}),)) == (0, 1)
    assert compare((case,), (audit,), (actual.model_copy(update={"receipts": (last_receipt, first_receipt)}),)) == (
        0,
        1,
    )
    for change in (
        {"restricted_marker_seen": True},
        {"receipt_sha256": "3" * 64},
        {"model_group": "other"},
        {"origin_sha256": "b" * 64},
    ):
        changed = last_receipt.model_copy(update=change)
        assert compare((case,), (audit,), (actual.model_copy(update={"receipts": (first_receipt, changed)}),)) == (0, 1)
    repeated: Final = first_receipt.model_copy(update={"receipt_sha256": "2" * 64})
    with pytest.raises(ValueError, match="Reused"):
        compare((case,), (audit,), (actual.model_copy(update={"receipts": (repeated, last_receipt)}),))


@pytest.mark.parametrize(
    ("status", "reason", "stream", "expected"),
    [
        (200, None, False, 0),
        (403, "http_403", False, 0),
        (429, "http_503", False, 0),
        (502, "http_502", True, 0),
        (503, "http_503", False, 1),
        (504, "http_504", False, 1),
    ],
)
@pytest.mark.parametrize("kind", ["retry", "fallback"])
def test_outbound_receipts_cannot_validate_an_impossible_transition(
    status: int, reason: str | None, stream: bool, expected: int, kind: str
) -> None:
    from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receipt, Receiver, compare

    case: Final = Case(
        request_id="case", primary="main", backup="other", policy_version=3, origin_sha256="c" * 64, blocked=False
    )
    address: Final = {"origin_sha256": case.origin_sha256, "model_group": case.primary, "http_status": status}
    next_route: Final = {**address, "model_group": "other" if kind == "fallback" else "main", "http_status": 200}
    first: Final = Attempt.model_validate(
        {
            **address,
            "attempt_id": "one",
            "stream": False,
            "state": "headers",
            "kind": "primary",
            "policy_version": 3,
            "provider_request_id_sha256": "a" * 64,
        }
    )
    second: Final = Attempt.model_validate(
        {
            **next_route,
            "attempt_id": "two",
            "stream": stream,
            "state": "headers",
            "kind": kind,
            "reason": reason,
            "policy_version": 3,
            "provider_request_id_sha256": "b" * 64,
            "stream_completed": True if stream else None,
        }
    )
    audit: Final = Audit(request_id="case", status="settled", outbound_attempts=(first, second))
    metadata: Final = {"source": "provider", "restricted_marker_seen": False}
    receipts: Final = (
        Receipt.model_validate({**metadata, **address, "receipt_sha256": "a" * 64}),
        Receipt.model_validate(
            {**metadata, **next_route, "receipt_sha256": "b" * 64, "stream_completed": True if stream else None}
        ),
    )
    assert compare((case,), (audit,), (Receiver(request_id="case", complete=True, receipts=receipts),)) == (expected, 1)


def test_outbound_details_distinguish_gateway_receipts_from_provider_proof() -> None:
    from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receipt, Receiver, Result, reconcile

    case: Final = Case(request_id="r", primary="main", policy_version=1, origin_sha256="a" * 64, blocked=False)
    attempt: Final = Attempt(
        attempt_id="one",
        state="headers",
        kind="primary",
        model_group="main",
        policy_version=1,
        stream=True,
        http_status=200,
        origin_sha256=case.origin_sha256,
        upstream_gateway_call_id_sha256="d" * 64,
        provider_request_id_sha256="e" * 64,
        provider_response_id_sha256="f" * 64,
        stream_completed=False,
    )
    audit: Final = Audit(request_id="r", status="failed", outbound_attempts=(attempt,))
    receipt: Final = Receipt(
        source="gateway",
        receipt_sha256="d" * 64,
        model_group="main",
        http_status=200,
        stream_completed=False,
        origin_sha256=case.origin_sha256,
        restricted_marker_seen=False,
    )
    gateway: Final = Receiver(request_id="r", complete=True, receipts=(receipt,))
    missing: Final = case.model_copy(update={"request_id": "no-export"})
    assert reconcile((missing, case), (audit,), (gateway,)) == (Result(1, "missing_audit"), Result(2, "verified"))
    assert reconcile((case,), (audit,), (gateway,), require_provider=True) == (
        Result(1, "provider_receipt_required", 1),
    )
    provider: Final = receipt.model_copy(update={"source": "provider", "receipt_sha256": "e" * 64})
    received: Final = Receiver(request_id="r", complete=True, receipts=(provider,))
    assert reconcile((case,), (audit,), (received,), require_provider=True) == (Result(1, "verified"),)
    response: Final = receipt.model_copy(update={"source": "provider_response", "receipt_sha256": "f" * 64})
    body: Final = Receiver(request_id="r", complete=True, receipts=(response,))
    assert reconcile((case,), (audit,), (body,), require_provider=True) == (Result(1, "verified"),)
    for source, other_digest in (
        ("provider_response", "d"),
        ("provider_response", "e"),
        ("provider", "f"),
        ("gateway", "f"),
    ):
        wrong = receipt.model_copy(update={"source": source, "receipt_sha256": other_digest * 64})
        mismatch = Receiver(request_id="r", complete=True, receipts=(wrong,))
        assert reconcile((case,), (audit,), (mismatch,)) == (Result(1, "receipt_mismatch", 1),)
    assert reconcile((case,), (audit,), ()) == (Result(1, "missing_receiver"),)
    for change, reason in (
        ({"restricted_marker_seen": True}, "restricted_marker"),
        ({"stream_completed": None}, "receipt_mismatch"),
        ({"stream_completed": True}, "receipt_mismatch"),
    ):
        changed = Receiver(request_id="r", complete=True, receipts=(provider.model_copy(update=change),))
        assert reconcile((case,), (audit,), (changed,)) == (Result(1, reason, 1),)


@pytest.mark.parametrize(
    ("status", "backup", "first", "kind", "last", "expected_code"),
    [
        ("settled", "other", 504, "fallback", 200, 0),
        ("unknown", "other", 504, "fallback", 200, 1),
        ("settled", "main", 504, "fallback", 200, 1),
        ("failed", "other", 504, "fallback", 0, 1),
        ("settled", "other", 403, "retry", 200, 1),
        ("settled", "other", 401, "fallback", 200, 1),
        ("settled", "other", 200, "fallback", 200, 1),
    ],
)
def test_outbound_cli_rejects_matching_receipts_for_invalid_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str,
    backup: str,
    first: int,
    kind: str,
    last: int,
    expected_code: int,
) -> None:
    from tests.nexus.reconcile_outbound import main

    case: Final = {
        "request_id": "one",
        "primary": "main",
        "backup": backup,
        "origin_sha256": "f" * 64,
        "policy_version": 1,
        "blocked": False,
    }
    target: Final = backup if kind == "fallback" else "main"
    route: Final = (("primary", "main", first, "a"), (kind, target, last, "b"))
    attempts: Final = tuple(
        {
            "attempt_id": digest,
            "state": "headers",
            "kind": step,
            "policy_version": 1,
            "stream": True,
            "stream_completed": True if code == 200 else None,
            "model_group": model,
            "origin_sha256": "f" * 64,
            "http_status": code,
            "provider_request_id_sha256": digest * 64,
        }
        for step, model, code, digest in route
    )
    receipts: Final = tuple(
        {
            "source": "provider",
            "receipt_sha256": digest * 64,
            "model_group": model,
            "origin_sha256": "f" * 64,
            "http_status": code,
            "stream_completed": True if code == 200 else None,
            "restricted_marker_seen": False,
        }
        for _, model, code, digest in route
    )
    audit: Final = {"request_id": "one", "status": status, "outbound_attempts": attempts}
    receiver: Final = {"request_id": "one", "complete": True, "receipts": receipts}
    paths: Final = tuple(tmp_path / name for name in ("cases.json", "audits.json", "receivers.json"))
    for path, record in zip(paths, (case, audit, receiver), strict=True):
        path.write_text(json.dumps([record]))
    monkeypatch.setattr(sys, "argv", ["reconcile_outbound.py", *map(str, paths)])
    assert main() == expected_code
    assert json.loads(capsys.readouterr().out) == {"verified": 1 - expected_code, "client_requests": 1}


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("provider", "provider_request_id_sha256"),
        ("provider_response", "provider_response_id_sha256"),
        ("gateway", "upstream_gateway_call_id_sha256"),
    ],
)
def test_only_a_receipt_claimed_by_multiple_attempts_loses_proof(source: str, field: str) -> None:
    from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receipt, Receiver, Result, reconcile

    case: Final = Case(request_id="one", primary="main", policy_version=1, origin_sha256="a" * 64, blocked=False)
    address: Final = {"model_group": "main", "origin_sha256": case.origin_sha256, "http_status": 200}
    first: Final = Attempt.model_validate(
        {
            **address,
            "attempt_id": "first",
            "kind": "primary",
            "state": "headers",
            "stream": False,
            "policy_version": 1,
            field: "b" * 64,
        }
    )
    alternate: Final = "provider" if source == "provider_response" else "provider_response"
    other_field: Final = "provider_request_id_sha256" if alternate == "provider" else "provider_response_id_sha256"
    second: Final = first.model_copy(update={"attempt_id": "second", other_field: "c" * 64})
    cases: Final = (case, case.model_copy(update={"request_id": "two"}))
    audits: Final = (
        Audit(request_id="one", status="settled", outbound_attempts=(first,)),
        Audit(request_id="two", status="settled", outbound_attempts=(second,)),
    )
    receipt: Final = Receipt.model_validate(
        {**address, "source": source, "receipt_sha256": "b" * 64, "restricted_marker_seen": False}
    )
    other: Final = receipt.model_copy(update={"source": alternate, "receipt_sha256": "c" * 64})
    received: Final = (
        Receiver(request_id="one", complete=True, receipts=(receipt,)),
        Receiver(request_id="two", complete=True, receipts=(other,)),
    )
    assert reconcile(cases, audits, received, require_provider=source != "gateway") == (
        Result(1, "ambiguous_receipt", 1),
        Result(2, "verified"),
    )
    independent: Final = first.model_copy(update={other_field: "d" * 64})
    proven: Final = audits[0].model_copy(update={"outbound_attempts": (independent,)})
    evidence: Final = other.model_copy(update={"receipt_sha256": "d" * 64})
    unique: Final = received[0].model_copy(update={"receipts": (evidence,)})
    assert reconcile(cases, (proven, audits[1]), (unique, received[1]), require_provider=True) == (
        Result(1, "verified"),
        Result(2, "verified"),
    )


@pytest.mark.parametrize(
    ("state", "status", "stream", "digest", "expected"),
    [
        (None, None, None, None, "unknown_attempt_state"),
        ("reserved", None, True, None, "dispatch_unconfirmed"),
        ("dispatched", None, True, None, "missing_headers"),
        ("headers", None, True, None, "missing_http_status"),
        ("headers", 200, True, None, "missing_receipt_id"),
        ("headers", 200, None, "b" * 64, "unknown_stream_mode"),
        ("headers", 200, True, "b" * 64, "unknown_stream_completion"),
    ],
)
def test_missing_dispatch_evidence_identifies_the_attempt_even_without_a_receiver_id(
    state: str | None, status: int | None, stream: bool | None, digest: str | None, expected: str
) -> None:
    from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receiver, Result, reconcile

    case: Final = Case(request_id="r", primary="main", policy_version=1, origin_sha256="a" * 64, blocked=False)
    attempt: Final = Attempt(
        attempt_id="a",
        state=state,
        kind="primary",
        model_group="main",
        policy_version=1,
        stream=stream,
        http_status=status,
        origin_sha256=case.origin_sha256,
        provider_request_id_sha256=digest,
    )
    audit: Final = Audit(request_id="r", status="failed", outbound_attempts=(attempt,))
    receiver: Final = Receiver(request_id="r", complete=True, receipts=())
    assert reconcile((case,), (audit,), (receiver,)) == (Result(1, expected, 1),)
