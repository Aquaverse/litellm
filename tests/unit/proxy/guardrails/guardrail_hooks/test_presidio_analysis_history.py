from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Final
from unittest.mock import patch

import httpx
import pytest

from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.core_helpers import loads_json_object
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import AnalysisCache, OnnxAnalysis
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.errors import DetectorExecutionError
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import DetectedEntity, SpanTuple
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RemotePresidioOnnxAnalyzer

_CONFIG: Final = LocalPresidioConfig(
    remote_analyzer_url="https://analyzer.example.org", remote_analyzer_chunk_chars=256
)


def _analyze(
    text: str,
    send: Callable[[httpx.Request], httpx.Response],
    analysis: OnnxAnalysis | None = None,
    *,
    api_key: str = "",
) -> tuple[SpanTuple, ...]:
    with httpx.Client(transport=httpx.MockTransport(send)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url=_CONFIG.remote_analyzer_url,
            api_key=api_key,
            max_chunk_chars=_CONFIG.remote_analyzer_chunk_chars,
            http_client=HTTPHandler(client=client),
        )
        rows: Final = analyzer.analyze(
            text=text, language="auto", score_threshold=0.35, entities=["PERSON"], analysis=analysis
        )
    return tuple((r.start, r.end, r.entity_type, r.score) for r in rows)


def test_batch_reads_once_and_keeps_only_signed_hits_for_the_requested_chunk_and_scope() -> None:
    backend: Final = DualCache()
    cache: Final = AnalysisCache(backend, _CONFIG, "session")
    other: Final = AnalysisCache(backend, _CONFIG, "another-session")
    hit, empty, missing, forged, replay = (cache.cache_key(text) for text in ("John", "none", "new", "Alex", "Mary"))
    rows: Final = (DetectedEntity(0, 4, "PERSON", 0.9),)
    cache.save_chunk(hit, rows)
    cache.save_chunk(empty, ())
    cache.save_chunk(forged, rows)
    backend.set_cache(key=missing, value={"signed": None})
    saved: Final = backend.get_cache(key=forged)
    assert isinstance(saved, dict)
    backend.set_cache(key=forged, value={"signed": saved["signed"].replace("PERSON", "SECRET")})
    backend.set_cache(key=replay, value=backend.get_cache(key=empty))
    with patch.object(backend, "batch_get_cache", wraps=backend.batch_get_cache) as read:
        assert cache.load_chunks((hit, empty, missing, forged, replay, hit)) == {hit: rows, empty: ()}
        read.assert_called_once_with(keys=[hit, empty, missing, forged, replay])
    assert other.load_chunks((hit, empty)) == {}


def test_expired_signed_results_are_rejected_even_when_backend_replays_them(monkeypatch: pytest.MonkeyPatch) -> None:
    backend: Final = DualCache()
    cache: Final = AnalysisCache(backend, replace(_CONFIG, session_map_ttl_seconds=30), "session")
    hit, empty = cache.cache_key("John"), cache.cache_key("none")
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000.0)
    cache.save_chunk(hit, (DetectedEntity(0, 4, "PERSON", 0.9),))
    cache.save_chunk(empty, ())
    entries: Final = {key: backend.get_cache(key=key) for key in (hit, empty)}
    monkeypatch.setattr(time, "time", lambda: 1_700_000_030.0)
    for key, value in entries.items():
        backend.set_cache(key=key, value=value, ttl=300)
        assert value is not None and backend.get_cache(key=key) == value
    assert cache.load_chunks((hit, empty)) == {}


@pytest.mark.parametrize(
    ("api_key", "scope", "ttl", "private", "expected_ttl"),
    (
        ("", "team/session", 45, False, None),
        ("<API_KEY>", None, 45, False, None),
        ("<API_KEY>", "", 45, False, None),
        ("<API_KEY>", "team/session", 0, False, None),
        ("<API_KEY>", "team/session", 45, True, None),
        ("<API_KEY>", "team/session", 45, False, "45"),
        ("<API_KEY>", "team/session", 86400, False, "600"),
    ),
)
def test_window_headers_require_authentication_and_a_retained_scope(
    api_key: str, scope: str | None, ttl: int, private: bool, expected_ttl: str | None
) -> None:
    config: Final = replace(
        _CONFIG, remote_analyzer_api_key=api_key, session_map_ttl_seconds=ttl, default_no_retention=private
    )
    text: Final = "John contacted Alex"
    analysis: Final = (
        AnalysisCache(DualCache(), config, scope).for_field(text, OnnxAnalysis()) if scope is not None else None
    )
    headers: Final[list[httpx.Headers]] = []  # mutable-ok: record headers sent to the mock analyzer

    def accept(request: httpx.Request) -> httpx.Response:
        headers.append(request.headers)
        return httpx.Response(200, json=[])

    assert _analyze(text, accept, analysis, api_key=api_key) == ()
    (sent,) = headers
    assert sent.get("Authorization") == (f"Bearer {api_key}" if api_key else None)
    assert sent.get("X-Presidio-Cache-TTL") == expected_ttl
    token: Final = sent.get("X-Presidio-Cache-Scope")
    assert (token is not None) == (expected_ttl is not None)
    assert all(text not in value and "team/session" not in value for value in sent.values())
    if expected_ttl is not None:
        assert token is not None and re.fullmatch("[0-9a-f]{64}", token)
        assert token != AnalysisCache(DualCache(), config, "other").window_headers["X-Presidio-Cache-Scope"]


def test_identical_overlapping_chunks_issue_one_request_but_map_both_positions() -> None:
    chunk: Final = "x" * 100 + "John" + "x" * 152
    sent: Final[list[str]] = []  # mutable-ok: record chunk calls

    def find_john(request: httpx.Request) -> httpx.Response:
        body: Final = loads_json_object(request.content)
        assert body is not None
        sent.append(str(body["text"]))
        return httpx.Response(200, json=[{"start": 100, "end": 104, "entity_type": "PERSON", "score": 0.9}])

    assert _analyze(chunk + chunk[32:], find_john) == ((100, 104, "PERSON", 0.9), (324, 328, "PERSON", 0.9))
    assert sent == [chunk]


def _unexpected_request(request: httpx.Request) -> httpx.Response:
    pytest.fail(f"Unexpected analyzer request on a cache hit: {request.url.path}")


def _cached_overlap(second: DetectedEntity) -> tuple[SpanTuple, ...]:
    text: Final = "x" * 251 + "AliceWoods" + "y" * 80
    history: Final = AnalysisCache(DualCache(), _CONFIG, "session")
    history.save_chunk(history.cache_key(text[:256]), (DetectedEntity(251, 256, "PERSON", 0.95),))
    history.save_chunk(history.cache_key(text[224:]), (second,))
    return _analyze(text, _unexpected_request, OnnxAnalysis(chunks=history))


def test_cached_overlaps_prefer_a_complete_span_over_a_truncated_higher_score() -> None:
    assert _cached_overlap(DetectedEntity(27, 37, "PERSON", 0.9)) == ((251, 261, "PERSON", 0.9),)


@pytest.mark.parametrize(
    "second",
    (
        DetectedEntity(27, 118, "PERSON", 0.9),
        DetectedEntity(27, 37, "ORGANIZATION", 0.9),
        DetectedEntity(27, 37, "PERSON", 1.1),
    ),
)
def test_cached_overlaps_revalidate_rows_before_merging_boundary_spans(second: DetectedEntity) -> None:
    with pytest.raises(DetectorExecutionError, match="Invalid analyzer result"):
        _cached_overlap(second)


def test_cached_span_crossing_a_packed_separator_still_rescans_both_slices() -> None:
    history: Final = AnalysisCache(DualCache(), _CONFIG, "session")
    history.save_chunk(history.cache_key("John\n\nAlex"), (DetectedEntity(0, 10, "PERSON", 0.95),))
    sent: Final[list[str]] = []  # mutable-ok: record individual rescans

    def mark_whole(request: httpx.Request) -> httpx.Response:
        body: Final = loads_json_object(request.content)
        assert body is not None
        text: Final = str(body["text"])
        sent.append(text)
        return httpx.Response(200, json=[{"start": 0, "end": len(text), "entity_type": "PERSON", "score": 0.9}])

    analysis: Final = OnnxAnalysis(chunks=history, excluded=((4, 10),))
    assert _analyze("John[skip]Alex", mark_whole, analysis) == ((0, 4, "PERSON", 0.9), (10, 14, "PERSON", 0.9))
    assert sent == ["John", "Alex"]
