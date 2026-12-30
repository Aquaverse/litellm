import json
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
