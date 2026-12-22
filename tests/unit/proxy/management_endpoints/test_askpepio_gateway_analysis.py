"""Managed chat remote recognition, isolation, and policy enforcement."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Final

import httpx
import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RemotePresidioOnnxAnalyzer
from litellm.proxy.management_endpoints.askpepio import gateway_policy, gateway_runtime
from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Identity, Settings
from litellm.proxy.management_endpoints.askpepio.gateway_policy import Keyword, Privacy
from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat

_URL: Final = "https://analyzer.example.org"
_LABEL: Final = "Alice Woods"
_PROMPT: Final = "Runtime: name=Demo | agent=main | session=agent:main:qa | channel=webchat"


class _Payload(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str


@pytest.fixture()
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    calls: Final[list[str]] = []  # mutable-ok: capture the remote API inputs

    def respond(request: httpx.Request) -> httpx.Response:
        text: Final = _Payload.model_validate_json(request.content).text
        calls.append(text)
        if text == "fail once" and calls.count(text) == 1:
            return httpx.Response(503)
        if "crossing\n\nquery" in text:
            pos: Final = text.index("crossing")
            return httpx.Response(200, json=[dict(start=pos, end=pos + 15, entity_type="PERSON", score=1.0)])
        start: Final = text.find(_LABEL)
        hit: Final = dict(start=start, end=start + len(_LABEL), entity_type="PERSON", score=1.0)
        return httpx.Response(200, json=[hit] if start >= 0 else [])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(
            base_url=_URL,
            http_client=HTTPHandler(client=client),
            max_chunk_chars=256,
            max_retries=0,
        )
        detector: Final = PiiDetector(
            LocalPresidioConfig(
                remote_analyzer_url=_URL, remote_analyzer_chunk_chars=256, scope_hash_key=os.urandom(32)
            ),
            analyzer=remote,
        )
        monkeypatch.setattr(gateway_policy, "gateway_detector", lambda: detector)
        yield calls


def _run(
    question: str,
    *,
    org: str = "org",
    member: str = "member",
    instance: str = "device",
    session: str = "chat",
    revision: int = 1,
    policy: Privacy | None = None,
    enabled: bool = True,
    no_retention: bool = False,
    system: str = "answer briefly",
    descriptions: tuple[str, ...] = (),
) -> gateway_runtime._Checked:
    metadata: Final = {"pii_replace": enabled, "session_id": session, "no_retention": no_retention}
    chat: Final = Chat.model_validate(
        {
            "metadata": metadata,
            "model": "demo",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": f"demo_{i}",
                        "description": desc,
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                    },
                }
                for i, desc in enumerate(descriptions)
            ]
            or None,
        }
    )
    access: Final = gateway_runtime._Access(
        Identity(member_id=member, instance_id=instance),
        None,
        Settings(version=revision, payload=(policy or Privacy()).model_dump()),
        Settings(),
    )
    return gateway_runtime._check(chat, None, access, org)


def test_only_new_fields_reach_remote_and_cached_person_is_still_hidden(sent: list[str]) -> None:
    descriptions: Final = ("Look for " + _LABEL, "List notes", "Search by date")
    first: Final = _run("first question", descriptions=descriptions)
    assert first.tools and _LABEL not in str(first.tools[0].function.description)
    assert _LABEL in first.protected.restore.values()
    assert len(sent) == 3 and not {"type", "object", "string"}.intersection(sent)
    sent.clear()
    second: Final = _run("next question", descriptions=descriptions)
    assert sent == ["next question"]
    assert second.tools and _LABEL not in str(second.tools[0].function.description)
    assert _LABEL in second.protected.restore.values()


def test_changed_long_prompt_resends_only_changed_chunks(sent: list[str]) -> None:
    prefix: Final = "first section. " * 45
    _run("same question", system=prefix + "original")
    assert any("original" in s for s in sent)
    sent.clear()
    _run("same question", system=prefix + "modified")
    assert len(sent) == 1 and "modified" in sent[0]


def test_isolation_and_missing_session(sent: list[str]) -> None:
    _run("same")
    sent.clear()
    _run("same")
    assert not sent
    _run("same", org="elsewhere")
    _run("same", member="different")
    _run("same", instance="mobile")
    _run("same", session="other")
    _run("same", revision=2)
    for _ in range(2):
        _run("same", no_retention=True)
        _run("same", session="")
    assert sent.count("same") == 9


def test_desktop_runtime_session_scopes_history(sent: list[str]) -> None:
    _run("repeat", session="", system=_PROMPT)
    _run("repeat", session="", system=_PROMPT)
    _run("repeat", session="", system=_PROMPT.replace(":qa", ":other"))
    assert sent.count("repeat") == 2


def test_cached_results_obey_new_actions_with_opt_out(sent: list[str]) -> None:
    text: Final = "Please contact " + _LABEL
    _run(text)
    sent.clear()
    forced: Final = _run(text, enabled=False, policy=Privacy(scope="all", rules={"PERSON": "mask"}))
    assert forced.messages[-1].content == "Please contact [REDACTED]"
    assert not forced.protected.restore
    denied: Final = _run(text, enabled=False, policy=Privacy(rules={"PERSON": "block"}))
    assert denied.protected.blocked
    assert not sent


def test_block_scans_tool_fields_separately_and_mandatory_keywords_run_on_hits(sent: list[str]) -> None:
    policy: Final = Privacy(rules={"PERSON": "block"})
    desc: Final = "Please contact " + _LABEL
    denied: Final = _run("test", enabled=False, policy=policy, descriptions=(desc,))
    assert denied.protected.blocked and desc in sent
    sent.clear()
    keyword: Final = Keyword(term="query", rule_id="term", action="block")
    result: Final = _run("test", enabled=False, policy=Privacy(keywords=(keyword,)), descriptions=(desc,))
    assert result.protected.blocked and not sent


def test_remote_failures_do_not_poison_cache(sent: list[str]) -> None:
    with pytest.raises(HTTPException, match="privacy_detector_unavailable"):
        _run("fail once")
    assert _run("fail once").messages[-1].content == "fail once"
    assert sent.count("fail once") == 2


def test_disabled_skips_analyzer_and_credentials_are_not_sent(sent: list[str]) -> None:
    _run("test", enabled=False, descriptions=("test",))
    assert not sent
    result: Final = _run("test", descriptions=("sample password=synthetic",))
    assert result.tools and "synthetic" not in str(result.tools[0].function.description)
    assert all("synthetic" not in s for s in sent)


def test_spans_crossing_field_boundaries_are_rechecked_separately(sent: list[str]) -> None:
    result: Final = _run("test", descriptions=("crossing",))
    assert "crossing" in sent and "query" in sent
    assert result.tools and result.tools[0].function.description == "crossing"


def test_tool_definition_cannot_suppress_a_matching_message(sent: list[str]) -> None:
    result: Final = _run("string", descriptions=("string",))
    assert "string" in sent and result.messages[-1].content == "string"


def test_changed_mandatory_keyword_still_matches_with_no_pii_opt_in(sent: list[str]) -> None:
    _run("project skyline")
    sent.clear()
    policy: Final = Privacy(keywords=(Keyword(term="skyline", rule_id="mandatory", mandatory=True, action="mask"),))
    result: Final = _run("project skyline", enabled=False, policy=policy)
    assert result.messages[-1].content == "project [REDACTED]" and not sent


def test_shared_chunks_expire_and_reject_modified_or_replayed_values(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from types import SimpleNamespace

    from litellm.proxy.common_utils.state_cache import StateCache
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import analysis_cache
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import DetectedEntity

    store: Final = StateCache()
    config: Final = LocalPresidioConfig(session_map_ttl_seconds=60)
    producer: Final = analysis_cache.AnalysisCache(store, config, "session")
    consumer: Final = analysis_cache.AnalysisCache(store, config, "session")
    key: Final = producer.cache_key(_LABEL)
    rows: Final = (DetectedEntity(0, len(_LABEL), "PERSON", 1.0),)
    monkeypatch.setattr(analysis_cache, "time", SimpleNamespace(time=lambda: 100.0))
    producer.save_chunk(key, rows)
    stored: Final = store.get_cache(key=key)
    assert _LABEL not in key and _LABEL not in json.dumps(stored)
    assert consumer.load_chunk(key) == rows
    other: Final = consumer.cache_key("different text")
    store.set_cache(key=other, value=stored)
    assert consumer.load_chunk(other) is None
    store.set_cache(key=key, value={"signed": "invalid"})
    assert consumer.load_chunk(key) is None
    producer.save_chunk(key, ())
    assert consumer.load_chunk(key) == ()
    monkeypatch.setattr(analysis_cache, "time", SimpleNamespace(time=lambda: 161.0))
    assert consumer.load_chunk(key) is None
