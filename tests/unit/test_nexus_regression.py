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
