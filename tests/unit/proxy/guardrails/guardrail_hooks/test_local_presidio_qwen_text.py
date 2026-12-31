from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Mapping
from dataclasses import replace
from threading import Event
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import guardrail_log_entries
from litellm.proxy.guardrails.guardrail_hooks.local_presidio import _extract_config_overrides
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ManagedSession, ScanContext
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.detector_metrics import collect_metrics
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.dual_check import DualCheckEngine
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import LocalPresidioGuardrail
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import TextSegment
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import (
    Preferences,
    Privacy,
    mask_spend_texts,
    protect,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector
from litellm.proxy.spend_tracking.spend_tracking_utils import _get_spend_logs_metadata
from litellm.types.guardrails import LitellmParams
from litellm.types.utils import GenericGuardrailAPIInputs

_ONNX: Final = "http://127.0.0.1:5001"
_QWEN: Final = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
_DATE: Final = "1990年5月12日"
_TEXT: Final = "他出生于" + _DATE + "。"
_POLICY: Final = Privacy(scope="all", rules={"DATE_OF_BIRTH": "mask"})
_LLM: Final = "https://detector.example.org/v1"
_MODEL: Final = "private/recognizer"


def _config(**settings: object) -> LocalPresidioConfig:
    return LocalPresidioConfig.from_env(
        {
            "remote_analyzer_url": _ONNX,
            "qwen_text_enabled": True,
            "attachment_vision": {
                "enabled": True,
                "base_url": _QWEN,
                "api_key": "<API_KEY>",
                "endpoint_scope": "external",
                "allow_external_pages": True,
            },
            **settings,
        }
    )


def _reply(*items: tuple[str, str], finish: str = "stop", model: str = "qwen3.8-27b") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps({"items": items})}}],
        },
    )


def _external(**options: object) -> Mapping[str, object]:
    return {
        "enabled": True,
        "allow_external_text": True,
        "base_url": _LLM,
        "model": _MODEL,
        "region": "test-region",
        "api_key": secrets.token_hex(),
        **options,
    }


@pytest.mark.parametrize(
    "options",
    [
        {"allow_external_text": False},
        {"api_key": ""},
        {"base_url": "http://detector.example.org"},
        {"base_url": _LLM + "?unsafe"},
        {"model": "model\nspoofed"},
        {"min_chars": 0},
    ],
)
def test_external_text_requires_a_valid_authorized_route(options: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        LocalPresidioConfig.from_env({"text_llm": _external(**options)})


def test_disabled_text_llm_keeps_onnx_without_requiring_llm_credentials() -> None:
    config: Final = LocalPresidioConfig.from_env({"remote_analyzer_url": _ONNX, "text_llm": {"enabled": False}})
    with respx.mock as provider:
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        protect((("body", _TEXT),), _POLICY, Preferences(), detector=PiiDetector(config))
        assert onnx.call_count == 1


@pytest.mark.asyncio
async def test_external_text_without_vision_or_onnx_restores_and_reports_only_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key: Final = secrets.token_hex()
    monkeypatch.setenv("PII_TEXT_KEY", key)
    params: Final = LitellmParams.model_validate(
        {"guardrail": "local_presidio", "mode": "pre_call", "text_llm": _external(api_key="os.environ/PII_TEXT_KEY")}
    )
    config: Final = LocalPresidioConfig.from_env(_extract_config_overrides(params))
    guard: Final = LocalPresidioGuardrail(config=config)
    data: Final = {"metadata": {"turn_off_message_logging": True}}
    name: Final = "Alice Woods"
    source: Final = GenericGuardrailAPIInputs(texts=[f"Call {name} today."])
    response: Final = _reply(("PERSON", name), model=_MODEL).json()
    usage: Final = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": True, "debug": name}
    with respx.mock as provider:
        route: Final = provider.post(_LLM + "/chat/completions").respond(json={**response, "usage": usage})
        hidden: Final = await guard.apply_guardrail(source, data, "request")
        assert name not in str(hidden)
        assert await guard.apply_guardrail(hidden, data, "response") == source
        sent: Final = route.calls[0].request
        assert sent.headers["Authorization"].endswith(key)
        assert json.loads(sent.content)["model"] == _MODEL
        assert "enable_thinking" not in json.loads(sent.content)
    stored: Final = _get_spend_logs_metadata(
        metadata={}, guardrail_information=list(guardrail_log_entries(data)), no_log=True
    )
    (entry,) = stored["guardrail_information"] or ()
    assert entry["detection_method"] == "llm:" + _MODEL
    counters: Final = entry["guardrail_usage"] or {}
    assert counters == {
        "llm_calls": 1,
        "llm_failures": 0,
        "llm_latency_ms": counters["llm_latency_ms"],
        "llm_prompt_tokens": 11,
        "llm_completion_tokens": 3,
        "llm_total_tokens": 14,
    }
    assert counters["llm_latency_ms"] >= 0
    assert all(value not in str(entry) for value in (name, key, _LLM))


@pytest.mark.asyncio
async def test_hybrid_usage_counts_real_attempts_separately_from_cache_hits() -> None:
    config: Final = LocalPresidioConfig.from_env(
        {
            "remote_analyzer_url": _ONNX,
            "remote_analyzer_max_retries": 1,
            "text_llm": _external(min_chars=6),
            "pii_replace_enable": True,
            "dual_check_enabled": False,
        }
    )
    guard: Final = LocalPresidioGuardrail(config=config)

    async def run() -> Mapping[str, int]:
        data: Final = {"messages": [{"role": "user", "content": text} for text in ("short", "longer", "longer")]}
        await guard.async_pre_call_hook(data=data, call_type="acompletion")
        return guardrail_log_entries(data)[0]["guardrail_usage"] or {}

    with respx.mock as provider:
        onnx: Final = provider.post(_ONNX + "/analyze").mock(
            side_effect=[httpx.Response(503), httpx.Response(200, json=[])]
        )
        llm: Final = provider.post(_LLM + "/chat/completions").mock(return_value=_reply(model=_MODEL))
        first: Final = await run()
        assert await run() == {"llm_cache_hits": 1, "onnx_cache_hits": 1}
        assert first["onnx_calls"] == onnx.call_count == 2
        assert first["onnx_failures"] == 1
        assert first["llm_calls"] == llm.call_count == 1
        assert json.loads(llm.calls[0].request.content)["messages"][-1]["content"] == "longer"
        assert json.loads(onnx.calls[0].request.content)["text"] == "short"


@pytest.mark.asyncio
async def test_concurrent_requests_cannot_share_authorization_or_counters() -> None:
    config: Final = LocalPresidioConfig.from_env({"remote_analyzer_url": _ONNX, "text_llm": _external()})
    guard: Final = LocalPresidioGuardrail(config=config)

    async def run(metadata: Mapping[str, object]) -> Mapping[str, int]:
        data: Final = {"metadata": dict(metadata)}
        await guard.apply_guardrail(GenericGuardrailAPIInputs(texts=[_TEXT]), data, "request")
        return guardrail_log_entries(data)[0]["guardrail_usage"] or {}

    with respx.mock as provider:
        provider.post(_ONNX + "/analyze").respond(json=[])
        provider.post(_LLM + "/chat/completions").mock(return_value=_reply(model=_MODEL))
        accepted, *restricted = await asyncio.gather(
            run({"allowed_recipients": [_MODEL], "allowed_regions": ["test-region"]}),
            run({"local_only": True}),
            run({"privacy_policy": {"retention_policy": "no_retention"}}),
            run({"allowed_recipients": ["another"]}),
            run({"allowed_regions": ["elsewhere"]}),
        )
        assert accepted["llm_calls"] == 1 and "onnx_calls" not in accepted
        assert all(row["onnx_calls"] == 1 and "llm_calls" not in row for row in restricted)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["stop", "length"])
async def test_invalid_external_result_logs_failure_without_retrying_with_onnx(finish: str) -> None:
    config: Final = LocalPresidioConfig.from_env(
        {"remote_analyzer_url": _ONNX, "text_llm": _external(), "pii_replace_enable": True}
    )
    data: Final = {"messages": [{"role": "user", "content": _TEXT}]}
    with respx.mock as provider:
        value: Final = "absent" if finish == "stop" else _DATE
        response: Final = _reply(("PERSON", value), model=_MODEL, finish=finish).json()
        provider.post(_LLM + "/chat/completions").respond(json={**response, "usage": {"total_tokens": 37}})
        with pytest.raises(HTTPException):
            await LocalPresidioGuardrail(config=config).async_pre_call_hook(data=data, call_type="acompletion")
    entry: Final = guardrail_log_entries(data)[0]
    assert entry["guardrail_status"] == "guardrail_failed_to_respond"
    assert (entry["guardrail_usage"] or {})["llm_failures"] == 1
    assert (entry["guardrail_usage"] or {})["llm_total_tokens"] == 37
    assert _TEXT not in str(entry) and "absent" not in str(entry)


@pytest.mark.parametrize(
    ("text", "qwen"),
    (
        ("交" * 1199, False),
        ("交" * 1200, True),
        ("交" * 3200, True),
        ("验收发生于" + _DATE, False),
        ("生产日期为" + _DATE, False),
        ("学生于" + _DATE + "报到。", False),
        ("陈先生于" + _DATE + "签收。", False),
        ("产生日志：" + _DATE, False),
        ("故障发生日期：" + _DATE, False),
        ("出生日期：2025年2月29日", True),
        ("她的生日为" + _DATE, True),
        (_TEXT, True),
    ),
)
def test_individual_fields_use_only_the_selected_service(text: str, qwen: bool) -> None:
    with respx.mock as provider:
        if qwen:
            route = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply())
        else:
            route = provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect((("body", text),), _POLICY, Preferences(), detector=PiiDetector(_config()))
        if qwen and _DATE in text:
            assert _DATE not in result.texts[0]
        else:
            assert result.texts == (text,)
        assert route.call_count == 1


def test_threshold_override_and_environment_are_used_before_packing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_QWEN_TEXT_MIN_CHARS", "7")
    ctx: Final = ScanContext(instructions=frozenset({0}), local_fields=frozenset({0}), dialogue=frozenset({1, 2}))
    with respx.mock as provider:
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply())
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        for config in (_config(), _config(qwen_text_min_chars=8)):
            result = protect(
                (("body", _TEXT), ("body", "甲" * 7), ("body", "乙" * 6)),
                Privacy(),
                Preferences(body_opt_in=True),
                detector=PiiDetector(config),
                context=ctx,
            )
            assert result.texts[1:] == ("甲" * 7, "乙" * 6)
        assert qwen.call_count == 1
        assert json.loads(qwen.calls[0].request.content)["messages"][-1]["content"] == "甲" * 7
        assert onnx.call_count == 2


@pytest.mark.parametrize(
    "metadata",
    [
        {"local_only": True},
        {"no_retention": True},
        {"allowed_regions": ["elsewhere"]},
        {"allowed_recipients": ["another"]},
        {"privacy_policy": {"no_retention": True}},
        {"require_privacy_authorization": True},
    ],
)
def test_restricted_requests_never_use_qwen(metadata: Mapping[str, object]) -> None:
    with respx.mock as provider:
        provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect(
            (("body", _TEXT),), _POLICY, Preferences(), detector=PiiDetector(_config()), metadata=metadata
        )
        assert _DATE not in result.texts[0]


@pytest.mark.parametrize(
    ("label", "value"),
    (("他生于", "1993年7月16日"), ("生日为", "1990-05-12"), ("出生日期：", "2000/2/29"), ("DOB: ", "1989-11-07")),
)
def test_restricted_birthdate_matches_only_the_labeled_date(label: str, value: str) -> None:
    text: Final = f"验收发生于2025年5月12日。{label}{value}。交付日期为2026-03-07。"
    with respx.mock as provider:
        provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect(
            (("body", text),), _POLICY, Preferences(), detector=PiiDetector(_config()), metadata={"no_retention": True}
        )
        assert tuple(text[start:end] for start, end, _ in result.edits[0]) == (value,)


def test_qwen_reuses_signed_offsets_without_reusing_onnx_or_logging_results() -> None:
    context: Final = ScanContext(session=ManagedSession("example", DualCache()))
    text: Final = _TEXT + _DATE
    cfg: Final = _config()
    with respx.mock as provider:
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        original: Final = protect(
            (("body", text),),
            _POLICY,
            Preferences(),
            detector=PiiDetector(replace(cfg, qwen_text_enabled=False)),
            context=context,
        )
        assert original.texts == (text,)
        for _ in range(2):
            result = protect((("body", text),), _POLICY, Preferences(), detector=PiiDetector(cfg), context=context)
            assert _DATE not in result.texts[0]
            assert tuple(text[start:end] for start, end, _ in result.edits[0]) == (_DATE, _DATE)
        assert _DATE not in mask_spend_texts((text,), _POLICY, PiiDetector(cfg))[0]
        assert qwen.call_count == 1
        assert onnx.call_count == 2


@pytest.mark.parametrize(
    "response",
    [
        _reply(("DATE_OF_BIRTH", "absent")),
        _reply(("UNKNOWN", _DATE)),
        _reply(finish="length"),
        _reply(model="wrong"),
        httpx.Response(200, text="invalid"),
        httpx.Response(503),
    ],
)
def test_failed_qwen_does_not_pass_or_use_a_weaker_fallback(response: httpx.Response) -> None:
    with respx.mock as provider:
        provider.post(_QWEN + "/chat/completions").mock(return_value=response)
        with pytest.raises(HTTPException) as exc:
            protect(
                (("body", _TEXT),),
                _POLICY,
                Preferences(),
                detector=PiiDetector(_config(remote_analyzer_fallback_to_local=True)),
            )
        assert (exc.value.status_code, exc.value.detail) == (503, "privacy_detector_unavailable")


def test_qwen_text_receives_no_execution_secrets_and_offsets_survive() -> None:
    secret: Final = "fake" + "PrivateValue123"
    text: Final = "密码：" + secret + "。" + _TEXT
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask", "DATE_OF_BIRTH": "mask"})
    with respx.mock as provider:
        route: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        result: Final = protect((("body", text),), policy, Preferences(), detector=PiiDetector(_config()))
        assert secret not in json.loads(route.calls[0].request.content)["messages"][-1]["content"]
        assert secret not in result.texts[0]
        assert _DATE not in result.texts[0]


def test_qwen_timeout_fails_closed() -> None:
    with respx.mock as provider:
        provider.post(_QWEN + "/chat/completions").mock(side_effect=httpx.ReadTimeout("timeout"))
        with pytest.raises(HTTPException, match="privacy_detector_unavailable"):
            protect((("body", _TEXT),), _POLICY, Preferences(), detector=PiiDetector(_config()))


@pytest.mark.asyncio
async def test_apply_endpoint_obeys_request_restrictions_on_identical_text() -> None:
    guard: Final = LocalPresidioGuardrail(config=_config())
    inputs: Final = GenericGuardrailAPIInputs(texts=[_TEXT])
    with respx.mock as provider:
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        masked: Final = await guard.apply_guardrail(inputs, {}, "request")
        assert _DATE not in str(masked["texts"])
        restricted: Final = await guard.apply_guardrail(inputs, {"metadata": {"no_retention": True}}, "request")
        assert _DATE not in str(restricted["texts"])
        assert qwen.call_count == onnx.call_count == 1


@pytest.mark.asyncio
async def test_proxy_route_replaces_birthdates_but_keeps_the_system_prompt_local() -> None:
    guard: Final = LocalPresidioGuardrail(config=_config(pii_replace_enable=True, dual_check_enabled=False))
    data: Final = {"messages": [{"role": "system", "content": "生日提醒"}, {"role": "user", "content": _TEXT}]}
    with respx.mock as provider:
        route: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        await guard.async_pre_call_hook(user_api_key_dict=None, cache=DualCache(), data=data, call_type="acompletion")
        assert route.call_count == 1
        assert _DATE not in data["messages"][1]["content"]
        assert json.loads(route.calls[0].request.content)["messages"][-1]["content"] == _TEXT


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [True, False])
async def test_new_fields_start_before_a_slow_peer_finishes_and_results_stay_in_order(managed: bool) -> None:
    cfg: Final = _config()
    detector: Final = PiiDetector(cfg)
    texts: Final = tuple(f"记录{i}，出生日期为1990年5月{i}日。" for i in range(1, 7))
    fifth: Final = Event()

    def reply(request: httpx.Request) -> httpx.Response:
        text: Final = json.loads(request.content)["messages"][-1]["content"]
        if text == texts[0]:
            assert fifth.wait(5), "A slow field held up unrelated work"
        if text == texts[4]:
            fifth.set()
        return _reply(("DATE_OF_BIRTH", text.split("为")[1][:-1]))

    with respx.mock as provider, collect_metrics() as metrics:
        route: Final = provider.post(_QWEN + "/chat/completions").mock(side_effect=reply)
        if managed:
            output: Final = protect(tuple(("body", t) for t in texts), _POLICY, Preferences(), detector=detector)
            matches = tuple(tuple(t[a:b] for a, b, _ in edits) for t, edits in zip(texts, output.edits, strict=True))
        else:
            segments: Final = tuple(TextSegment("user", t, None, True) for t in texts)
            await DualCheckEngine(cfg, detector).inspect_segments(
                segments=segments, payload_version="test", is_internal_call=False, endpoint=cfg.attachment_vision
            )
            matches = tuple(tuple(s.text[a:b] for a, b, _, _ in s.spans) for s in segments)
        assert matches == tuple((f"1990年5月{i}日",) for i in range(1, 7))
        assert route.call_count == metrics._usage["llm_calls"] == len(texts)
        assert {"llm_preprocess_ms", "llm_queue_ms", "llm_http_ms", "llm_parse_ms"} <= metrics._usage.keys()
